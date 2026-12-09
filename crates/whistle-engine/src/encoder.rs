//! Convolutional stem, 8-block macaron encoder, and decoder cross-attention K/V pre-projection.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::attn_simd::{
    axpy_f32_i8, axpy_f32_i8_4q, dot_i8_i8, dot_i8_i8_4q, quantize_symmetric_i8,
};
use crate::audio::MEL_BINS;
use crate::cact::{CactModel, QMat};
use crate::kernels::{
    HadaMlpScratch, MhcStep, QuantizedActivation, axpy_f32, compute_rope_inv_freq, fill_rope_trig,
    fma_slice_f32, hada_mlp, mhc_finish, mhc_step_from_raw, mul_sigmoid_slice, qmat_mat_serial,
    rms_norm_unscaled, rope_inplace_with_trig, sigmoid, silu_slice, softmax_inplace, zc_rms_norm,
    zc_rms_norm_inplace,
};
use crate::{Result, WhistleError};

/// Minimum number of frames to enable Rayon frame-level parallelism in the encoder.
const ENCODER_PARALLEL_MIN_FRAMES: usize = 4;

/// Number of frames (or stem frequency bins) batched per `qmat_mat_serial` call.
const ENCODER_MAT_BATCH: usize = 4;

/// Standard 8-layer index array to avoid heap allocation in `prepare_cross_attention*`.
const ALL_LAYERS_8: [usize; 8] = [0, 1, 2, 3, 4, 5, 6, 7];

#[inline]
fn use_encoder_parallel(frames: usize) -> bool {
    frames >= ENCODER_PARALLEL_MIN_FRAMES && rayon::current_num_threads() > 1
}

#[inline]
fn check_cancelled(cancel: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
        return Err(WhistleError::Cancelled);
    }
    Ok(())
}

/// Computes `(chunk_items, actual_chunks)` so that `chunks_mut(chunk_items * stride)`
/// yields exactly `actual_chunks` chunks for `total_items`.
#[inline]
fn chunk_layout(total_items: usize, parallel: bool) -> (usize, usize) {
    if !parallel || total_items <= 1 {
        return (total_items.max(1), usize::from(total_items > 0));
    }
    let workers = rayon::current_num_threads().min(total_items).max(1);
    let chunk_items = total_items.div_ceil(workers);
    let actual_chunks = total_items.div_ceil(chunk_items);
    (chunk_items, actual_chunks)
}

/// Reusable per-worker scratch buffers for parallel and serial encoder passes.
#[derive(Debug, Default)]
pub struct EncoderThreadScratch {
    /// Depthwise conv scratch for stem stages 1 and 2 (`[stem_width]`).
    pub dw_buf: Vec<f32>,
    /// Channel-major flattened stem frame (`[stem_width * f3]`).
    pub stem_flat: Vec<f32>,
    /// mHC normalized lane buffer (`[lanes * d_model]`).
    pub nx: Vec<f32>,
    /// Normalized frame buffer (`[d_model]`).
    pub norm_buf: Vec<f32>,
    /// Hadamard MLP output buffer (`[d_model]`).
    pub mlp_out: Vec<f32>,
    /// Self-attention score buffer (`[t_enc]`).
    pub scores: Vec<f32>,
    /// Self-attention output buffer (`[d_model]`).
    pub attn_out: Vec<f32>,
    /// Batched output projection / `pw2` buffer (`[ENCODER_MAT_BATCH * d_model]`).
    pub proj_out: Vec<f32>,
    /// Batched fused QKVG output buffer (`[ENCODER_MAT_BATCH * qkvg_stride]`).
    pub qkvg_out: Vec<f32>,
    /// Batched convolution `pw1` output buffer (`[ENCODER_MAT_BATCH * 2 * d_model]`).
    pub pw1_out: Vec<f32>,
    /// Depthwise conv9 output buffer (`[d_model]`).
    pub cv_buf: Vec<f32>,
    /// Batched quantized activation scratch (`[ENCODER_MAT_BATCH]`).
    pub quants: [QuantizedActivation; ENCODER_MAT_BATCH],
    /// Monarch Hadamard MLP scratch.
    pub hada_scratch: HadaMlpScratch,
}

impl EncoderThreadScratch {
    fn ensure_stem_dw(&mut self, channels: usize) {
        if self.dw_buf.len() < channels {
            self.dw_buf.resize(channels, 0.0);
        }
    }

    fn ensure_encoder(
        &mut self,
        flat_dim: usize,
        lanes: usize,
        d_model: usize,
        qkvg_stride: usize,
        t_enc: usize,
    ) {
        if self.stem_flat.len() != flat_dim {
            self.stem_flat.resize(flat_dim, 0.0);
        }
        if self.nx.len() != lanes * d_model {
            self.nx.resize(lanes * d_model, 0.0);
        }
        if self.norm_buf.len() != d_model {
            self.norm_buf.resize(d_model, 0.0);
        }
        if self.mlp_out.len() != d_model {
            self.mlp_out.resize(d_model, 0.0);
        }
        if self.scores.len() < 4 * t_enc {
            self.scores.resize(4 * t_enc, 0.0);
        }
        if self.attn_out.len() != d_model {
            self.attn_out.resize(d_model, 0.0);
        }
        if self.proj_out.len() != ENCODER_MAT_BATCH * d_model {
            self.proj_out.resize(ENCODER_MAT_BATCH * d_model, 0.0);
        }
        if self.qkvg_out.len() != ENCODER_MAT_BATCH * qkvg_stride {
            self.qkvg_out.resize(ENCODER_MAT_BATCH * qkvg_stride, 0.0);
        }
        if self.pw1_out.len() != ENCODER_MAT_BATCH * 2 * d_model {
            self.pw1_out.resize(ENCODER_MAT_BATCH * 2 * d_model, 0.0);
        }
        if self.cv_buf.len() != d_model {
            self.cv_buf.resize(d_model, 0.0);
        }
    }

    fn ensure_cross_mem(&mut self, d_model: usize) {
        if self.norm_buf.len() < d_model {
            self.norm_buf.resize(d_model, 0.0);
        }
    }
}

/// Reusable scratch buffers for the convolutional stem, 8-block encoder,
/// and cross-attention K/V preparation.
#[derive(Debug, Default)]
pub struct EncoderWorkspace {
    // Stem stage ping-pong buffers
    pub stem_a: Vec<f32>,
    pub stem_b: Vec<f32>,
    // Encoder sequence buffers
    pub stream: Vec<f32>,
    pub u: Vec<f32>,
    pub h: Vec<f32>,
    pub steps: Vec<MhcStep>,
    pub q: Vec<i8>,
    pub q_scales: Vec<f32>,
    pub k: Vec<i8>,
    pub k_scales: Vec<f32>,
    pub v: Vec<i8>,
    pub v_scales: Vec<f32>,
    pub gate: Vec<f32>,
    pub glu: Vec<f32>,
    // Reusable per-worker scratch pool (eliminates per-barrier heap allocations)
    pub thread_scratches: Vec<EncoderThreadScratch>,
    // Precomputed RoPE tables for encoder frames (monotonically grown up to max_t_enc seen)
    pub rope_inv_freq: Vec<f64>,
    pub rope_cos: Vec<f64>,
    pub rope_sin: Vec<f64>,
    pub rope_frames: usize,
    pub rope_theta: f32,
    // Precomputed sinusoidal positional encoding tables for cross-attention
    // (shape [pe_frames, pe_half], monotonically grown up to max_t_enc seen)
    pub pe_inv_freq: Vec<f64>,
    pub pe_sin: Vec<f32>,
    pub pe_cos: Vec<f32>,
    pub pe_frames: usize,
    pub pe_half: usize,
    // Reusable cross-attention preparation buffers
    pub cross_quants: Vec<QuantizedActivation>,
    pub cross_layer_kv_tmp: Vec<Vec<f32>>,
    pub layer_active: Vec<bool>,
    /// Reusable cross-attention cache for callers using `prepare_cross_attention_into*`.
    pub cross_cache: CrossAttentionCache,
}

impl EncoderWorkspace {
    /// Ensures `RoPE` `(cos, sin)` tables are precomputed up to `t_enc` frames.
    fn ensure_rope_table(&mut self, t_enc: usize, qk_dim: usize, rope_theta: f32) {
        let half_qk = qk_dim / 2;
        if self.rope_inv_freq.len() != half_qk || self.rope_theta.to_bits() != rope_theta.to_bits()
        {
            self.rope_inv_freq = compute_rope_inv_freq(qk_dim, rope_theta);
            self.rope_theta = rope_theta;
            self.rope_frames = 0;
            self.rope_cos.clear();
            self.rope_sin.clear();
        }
        if self.rope_frames < t_enc {
            let old_frames = self.rope_frames;
            self.rope_cos.resize(t_enc * half_qk, 0.0);
            self.rope_sin.resize(t_enc * half_qk, 0.0);
            for t in old_frames..t_enc {
                fill_rope_trig(
                    t,
                    &self.rope_inv_freq,
                    &mut self.rope_cos[t * half_qk..(t + 1) * half_qk],
                    &mut self.rope_sin[t * half_qk..(t + 1) * half_qk],
                );
            }
            self.rope_frames = t_enc;
        }
    }

    /// Ensures sinusoidal positional encoding `sin`/`cos` tables are precomputed up to `t_enc`.
    pub fn ensure_pe_table(&mut self, t_enc: usize, d_model: usize) {
        let half = d_model / 2;
        if half == 0 {
            return;
        }
        if self.pe_half != half {
            self.pe_inv_freq.resize(half, 0.0);
            let log_10000 = 10_000.0_f64.ln();
            let denom = (half - 1) as f64;
            for (i, dst) in self.pe_inv_freq.iter_mut().enumerate() {
                *dst = if half == 1 {
                    1.0
                } else {
                    (-(i as f64) * log_10000 / denom).exp()
                };
            }
            self.pe_half = half;
            self.pe_frames = 0;
            self.pe_sin.clear();
            self.pe_cos.clear();
        }
        if self.pe_frames < t_enc {
            let old_frames = self.pe_frames;
            self.pe_sin.resize(t_enc * half, 0.0);
            self.pe_cos.resize(t_enc * half, 0.0);
            for t in old_frames..t_enc {
                let tf = t as f64;
                let sin_row = &mut self.pe_sin[t * half..(t + 1) * half];
                let cos_row = &mut self.pe_cos[t * half..(t + 1) * half];
                for i in 0..half {
                    let (s, c) = (tf * self.pe_inv_freq[i]).sin_cos();
                    sin_row[i] = s as f32;
                    cos_row[i] = c as f32;
                }
            }
            self.pe_frames = t_enc;
        }
    }
}

/// Pre-projected decoder cross-attention K/V cache computed once per clip.
#[derive(Debug, Clone, Default)]
pub struct CrossAttentionCache {
    /// Number of encoder frames `T_enc`.
    pub frames: usize,
    /// Per-layer symmetric int8 cross-attention keys in head-major layout:
    /// `k[layer]` has shape `[num_heads, frames, qk_head_dim]` (`[8, T_enc, 48]`).
    pub k: Vec<Vec<i8>>,
    /// Per-layer cross-attention key quantization scales in head-major layout:
    /// `k_scales[layer]` has shape `[num_heads, frames]` (`[8, T_enc]`).
    pub k_scales: Vec<Vec<f32>>,
    /// Per-layer symmetric int8 cross-attention values in head-major layout:
    /// `v[layer]` has shape `[num_heads, frames, v_head_dim]` (`[8, T_enc, 64]`).
    pub v: Vec<Vec<i8>>,
    /// Per-layer cross-attention value quantization scales in head-major layout:
    /// `v_scales[layer]` has shape `[num_heads, frames]` (`[8, T_enc]`).
    pub v_scales: Vec<Vec<f32>>,
}

/// Runs the 3-stage convolutional stem and 8-block macaron encoder on CMVN log-mel features.
///
/// Returns `(embeddings, t_enc)` where `embeddings` has length `t_enc * d_model`.
#[must_use]
pub fn encode_mel(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
) -> (Vec<f32>, usize) {
    encode_mel_cancellable(model, mel, mel_frames, ws, None)
        .expect("uncancellable encode_mel cannot be cancelled")
}

/// Runs the 3-stage convolutional stem and 8-block macaron encoder on CMVN log-mel features,
/// checking `cancel` between encoder passes and returning [`WhistleError::Cancelled`] if set.
pub fn encode_mel_cancellable(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<f32>, usize)> {
    check_cancelled(cancel)?;

    let (t_enc, f3) = run_stem_conv_stages(model, mel, mel_frames, ws, cancel)?;
    check_cancelled(cancel)?;

    if t_enc == 0 {
        return Ok((Vec::new(), 0));
    }

    let out = run_stem_out_and_encoder_blocks(model, t_enc, f3, ws, cancel)?;
    Ok((out, t_enc))
}

/// Pre-projects decoder cross-attention K and V for all 8 decoder layers once per clip.
#[must_use]
pub fn prepare_cross_attention(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    ws: &mut EncoderWorkspace,
) -> CrossAttentionCache {
    prepare_cross_attention_cancellable(model, enc_out, t_enc, ws, None)
        .expect("uncancellable prepare_cross_attention cannot be cancelled")
}

/// Pre-projects decoder cross-attention K and V for all 8 decoder layers once per clip,
/// checking `cancel` periodically and returning [`WhistleError::Cancelled`] if set.
pub fn prepare_cross_attention_cancellable(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<CrossAttentionCache> {
    if model.header.num_layers <= ALL_LAYERS_8.len() {
        prepare_cross_attention_for_layers(
            model,
            enc_out,
            t_enc,
            &ALL_LAYERS_8[..model.header.num_layers],
            ws,
            cancel,
        )
    } else {
        let all_layers: Vec<usize> = (0..model.header.num_layers).collect();
        prepare_cross_attention_for_layers(model, enc_out, t_enc, &all_layers, ws, cancel)
    }
}

/// Pre-projects decoder cross-attention K and V for all decoder layers into a reusable `cache`.
pub fn prepare_cross_attention_into(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    cache: &mut CrossAttentionCache,
    ws: &mut EncoderWorkspace,
) {
    prepare_cross_attention_into_cancellable(model, enc_out, t_enc, cache, ws, None)
        .expect("uncancellable prepare_cross_attention_into cannot be cancelled");
}

/// Pre-projects decoder cross-attention K and V for all decoder layers into a reusable `cache`,
/// checking `cancel` periodically and returning [`WhistleError::Cancelled`] if set.
pub fn prepare_cross_attention_into_cancellable(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    cache: &mut CrossAttentionCache,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    if model.header.num_layers <= ALL_LAYERS_8.len() {
        prepare_cross_attention_for_layers_into(
            model,
            enc_out,
            t_enc,
            &ALL_LAYERS_8[..model.header.num_layers],
            cache,
            ws,
            cancel,
        )
    } else {
        let all_layers: Vec<usize> = (0..model.header.num_layers).collect();
        prepare_cross_attention_for_layers_into(
            model,
            enc_out,
            t_enc,
            &all_layers,
            cache,
            ws,
            cancel,
        )
    }
}

/// Pre-projects decoder cross-attention K and V only for `active_layers`, skipping inactive
/// layers when dynamic decoder depth `L < 8`.
pub(crate) fn prepare_cross_attention_for_layers(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    active_layers: &[usize],
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<CrossAttentionCache> {
    let mut cache = CrossAttentionCache::default();
    prepare_cross_attention_for_layers_into(
        model,
        enc_out,
        t_enc,
        active_layers,
        &mut cache,
        ws,
        cancel,
    )?;
    Ok(cache)
}

/// Pre-projects decoder cross-attention K and V only for `active_layers` into a reusable `cache`,
/// clearing inactive layers while preserving their heap capacities for future reuse.
pub(crate) fn prepare_cross_attention_for_layers_into(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    active_layers: &[usize],
    cache: &mut CrossAttentionCache,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let num_layers = model.header.num_layers;
    cache.frames = t_enc;
    if cache.k.len() != num_layers {
        cache.k.resize_with(num_layers, Vec::new);
    }
    if cache.k_scales.len() != num_layers {
        cache.k_scales.resize_with(num_layers, Vec::new);
    }
    if cache.v.len() != num_layers {
        cache.v.resize_with(num_layers, Vec::new);
    }
    if cache.v_scales.len() != num_layers {
        cache.v_scales.resize_with(num_layers, Vec::new);
    }
    for l in 0..num_layers {
        if !active_layers.contains(&l) {
            cache.k[l].clear();
            cache.k_scales[l].clear();
            cache.v[l].clear();
            cache.v_scales[l].clear();
        }
    }
    extend_cross_attention_for_layers(model, enc_out, t_enc, active_layers, cache, ws, cancel)
}

/// Projects decoder cross-attention K and V for `additional_layers` into an existing
/// [`CrossAttentionCache`] in head-major `[head, t_enc, dim]` layout, leaving already-projected
/// layers untouched.
#[allow(clippy::too_many_lines)]
pub(crate) fn extend_cross_attention_for_layers(
    model: &CactModel,
    enc_out: &[f32],
    t_enc: usize,
    additional_layers: &[usize],
    cache: &mut CrossAttentionCache,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    check_cancelled(cancel)?;
    if additional_layers.is_empty() {
        return Ok(());
    }

    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let num_heads = model.header.num_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let num_layers = model.header.num_layers;
    let half = d_model / 2;

    cache.frames = t_enc;
    if cache.k.len() != num_layers {
        cache.k.resize_with(num_layers, Vec::new);
    }
    if cache.k_scales.len() != num_layers {
        cache.k_scales.resize_with(num_layers, Vec::new);
    }
    if cache.v.len() != num_layers {
        cache.v.resize_with(num_layers, Vec::new);
    }
    if cache.v_scales.len() != num_layers {
        cache.v_scales.resize_with(num_layers, Vec::new);
    }

    let k_stride = num_heads * qk_dim;
    let v_stride = num_heads * v_dim;
    ws.layer_active.resize(num_layers, false);
    ws.layer_active.fill(false);
    for &l in additional_layers {
        ws.layer_active[l] = true;
        cache.k[l].resize(t_enc * k_stride, 0);
        cache.k_scales[l].resize(t_enc * num_heads, 0.0);
        cache.v[l].resize(t_enc * v_stride, 0);
        cache.v_scales[l].resize(t_enc * num_heads, 0.0);
    }

    if t_enc == 0 {
        return Ok(());
    }

    // 1. Ensure precomputed sinusoidal positional encoding sin/cos table up to t_enc.
    ws.ensure_pe_table(t_enc, d_model);
    let g = sigmoid(model.pe_gate);
    let group_size = model.cross_attn_blocks[additional_layers[0]]
        .k_proj
        .group_size;

    // 2. Fused PE addition + activation quantization into reusable ws.cross_quants[..t_enc].
    if ws.cross_quants.len() < t_enc {
        ws.cross_quants
            .resize_with(t_enc, QuantizedActivation::default);
    }
    let parallel = use_encoder_parallel(t_enc);
    let (chunk_frames, num_chunks) = chunk_layout(t_enc, parallel);
    if ws.thread_scratches.len() < num_chunks {
        ws.thread_scratches
            .resize_with(num_chunks, EncoderThreadScratch::default);
    }
    for scratch in &mut ws.thread_scratches[..num_chunks] {
        scratch.ensure_cross_mem(d_model);
    }

    let pe_sin = &ws.pe_sin;
    let pe_cos = &ws.pe_cos;
    let quantize_chunk = |chunk_idx: usize,
                          q_chunk: &mut [QuantizedActivation],
                          scratch: &mut EncoderThreadScratch|
     -> Result<()> {
        let t_start = chunk_idx * chunk_frames;
        let mem_buf = &mut scratch.norm_buf[..d_model];
        for (local_t, q_t) in q_chunk.iter_mut().enumerate() {
            let t = t_start + local_t;
            if t % 32 == 0 {
                check_cancelled(cancel)?;
            }
            let src = &enc_out[t * d_model..(t + 1) * d_model];
            let sin_t = &pe_sin[t * half..(t + 1) * half];
            let cos_t = &pe_cos[t * half..(t + 1) * half];
            for i in 0..half {
                mem_buf[i] = src[i] + g * sin_t[i];
                mem_buf[half + i] = src[half + i] + g * cos_t[i];
            }
            q_t.set(mem_buf, group_size);
        }
        Ok(())
    };

    if parallel {
        (
            ws.cross_quants[..t_enc].par_chunks_mut(chunk_frames),
            ws.thread_scratches[..num_chunks].par_iter_mut(),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(|(chunk_idx, (q_chunk, scratch))| {
                quantize_chunk(chunk_idx, q_chunk, scratch)
            })?;
    } else {
        quantize_chunk(
            0,
            &mut ws.cross_quants[..t_enc],
            &mut ws.thread_scratches[0],
        )?;
    }

    check_cancelled(cancel)?;

    // 3. Project K and V for the requested layers into contiguous [head, t_enc, dim] layout
    //    via the fused per-layer `cross_kv_proj` (`[k_stride + v_stride, d_model]`).
    let cross_kv_stride = k_stride + v_stride;
    if ws.cross_layer_kv_tmp.len() < num_layers {
        ws.cross_layer_kv_tmp.resize_with(num_layers, Vec::new);
    }
    for &l in additional_layers {
        if ws.cross_layer_kv_tmp[l].len() != ENCODER_MAT_BATCH * cross_kv_stride {
            ws.cross_layer_kv_tmp[l].resize(ENCODER_MAT_BATCH * cross_kv_stride, 0.0);
        }
    }

    let quants = &ws.cross_quants[..t_enc];
    let project_layer = |l: usize,
                         k_layer: &mut [i8],
                         k_scales_layer: &mut [f32],
                         v_layer: &mut [i8],
                         v_scales_layer: &mut [f32],
                         kv_tmp: &mut [f32]|
     -> Result<()> {
        let ca = &model.cross_attn_blocks[l];
        for (batch_idx, q_batch) in quants.chunks(ENCODER_MAT_BATCH).enumerate() {
            let t_base = batch_idx * ENCODER_MAT_BATCH;
            if t_base % 32 == 0 {
                check_cancelled(cancel)?;
            }
            let m = q_batch.len();
            let kv_batch = &mut kv_tmp[..m * cross_kv_stride];
            qmat_mat_serial(mmap, &ca.cross_kv_proj, q_batch, kv_batch);

            for b in 0..m {
                let t = t_base + b;
                let (k_t, v_t) =
                    kv_batch[b * cross_kv_stride..(b + 1) * cross_kv_stride].split_at_mut(k_stride);
                for h in 0..num_heads {
                    let kh = &mut k_t[h * qk_dim..(h + 1) * qk_dim];
                    zc_rms_norm_inplace(kh, &ca.cross_k_norm);
                    let k_off = (h * t_enc + t) * qk_dim;
                    k_scales_layer[h * t_enc + t] =
                        quantize_symmetric_i8(kh, &mut k_layer[k_off..k_off + qk_dim]);

                    let vh = &mut v_t[h * v_dim..(h + 1) * v_dim];
                    let v_off = (h * t_enc + t) * v_dim;
                    v_scales_layer[h * t_enc + t] =
                        quantize_symmetric_i8(vh, &mut v_layer[v_off..v_off + v_dim]);
                }
            }
        }
        Ok(())
    };

    if parallel {
        let layer_active = &ws.layer_active;
        (
            cache.k.par_iter_mut(),
            cache.k_scales.par_iter_mut(),
            cache.v.par_iter_mut(),
            cache.v_scales.par_iter_mut(),
            ws.cross_layer_kv_tmp[..num_layers].par_iter_mut(),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(
                |(l, (k_layer, k_scales_layer, v_layer, v_scales_layer, kv_tmp))| -> Result<()> {
                    if !layer_active[l] {
                        return Ok(());
                    }
                    project_layer(l, k_layer, k_scales_layer, v_layer, v_scales_layer, kv_tmp)
                },
            )?;
    } else {
        for &l in additional_layers {
            project_layer(
                l,
                &mut cache.k[l],
                &mut cache.k_scales[l],
                &mut cache.v[l],
                &mut cache.v_scales[l],
                &mut ws.cross_layer_kv_tmp[l],
            )?;
        }
    }

    Ok(())
}

/// Runs the 3 convolutional stem stages and writes `[t_enc, f3, stem_width]` into `ws.stem_a`.
fn run_stem_conv_stages(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<(usize, usize)> {
    let mmap = model.raw_bytes();
    let sw = model.manifest.stem_width; // 128

    // Stage 0: conv3s2(in_c=1 -> 128, w) -> SiLU -> [t1, 40, 128]
    let t1 = mel_frames.div_ceil(2);
    let f1 = MEL_BINS.div_ceil(2); // 40
    ws.stem_a.resize(t1 * f1 * sw, 0.0);
    let run_stage0_frame = |ot: usize, out_frame: &mut [f32]| {
        for of in 0..f1 {
            let out_slice = &mut out_frame[of * sw..(of + 1) * sw];
            out_slice.fill(0.0);
            for kt in 0..3usize {
                let time_p1 = 2 * ot + kt;
                if time_p1 == 0 || time_p1 > mel_frames {
                    continue;
                }
                let src_t = time_p1 - 1;
                for kf in 0..3usize {
                    let freq_p1 = 2 * of + kf;
                    if freq_p1 == 0 || freq_p1 > MEL_BINS {
                        continue;
                    }
                    let x = mel[src_t * MEL_BINS + (freq_p1 - 1)];
                    let k_row = &model.stem.w[(3 * kt + kf) * sw..(3 * kt + kf + 1) * sw];
                    axpy_f32(out_slice, k_row, x);
                }
            }
            silu_slice(out_slice);
        }
    };
    if use_encoder_parallel(t1) {
        ws.stem_a
            .par_chunks_exact_mut(f1 * sw)
            .enumerate()
            .try_for_each(|(ot, out_frame)| -> Result<()> {
                if ot % 16 == 0 {
                    check_cancelled(cancel)?;
                }
                run_stage0_frame(ot, out_frame);
                Ok(())
            })?;
    } else {
        for (ot, out_frame) in ws.stem_a.chunks_exact_mut(f1 * sw).enumerate() {
            if ot % 16 == 0 {
                check_cancelled(cancel)?;
            }
            run_stage0_frame(ot, out_frame);
        }
    }
    check_cancelled(cancel)?;

    // Stage 1: depthwise conv3s2(128, dw_1) -> pw_1 (CQ2) -> SiLU -> [t2, 20, 128]
    let t2 = t1.div_ceil(2);
    let f2 = f1.div_ceil(2); // 20
    run_stem_dw_pw(
        mmap,
        &ws.stem_a,
        t1,
        f1,
        &model.stem.dw_1,
        &model.stem.pw_1,
        sw,
        &mut ws.stem_b,
        &mut ws.thread_scratches,
        cancel,
    )?;
    check_cancelled(cancel)?;

    // Stage 2: depthwise conv3s2(128, dw_2) -> pw_2 (CQ2) -> SiLU -> [t3, 10, 128]
    let t3 = t2.div_ceil(2);
    let f3 = f2.div_ceil(2); // 10
    run_stem_dw_pw(
        mmap,
        &ws.stem_b,
        t2,
        f2,
        &model.stem.dw_2,
        &model.stem.pw_2,
        sw,
        &mut ws.stem_a,
        &mut ws.thread_scratches,
        cancel,
    )?;

    Ok((t3, f3))
}

#[allow(clippy::too_many_arguments)]
fn run_stem_dw_pw(
    mmap: &[u8],
    input: &[f32],
    in_t: usize,
    in_f: usize,
    dw: &[f32],
    pw: &QMat,
    channels: usize,
    output: &mut Vec<f32>,
    thread_scratches: &mut Vec<EncoderThreadScratch>,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let out_t = in_t.div_ceil(2);
    let out_f = in_f.div_ceil(2);
    let frame_stride = out_f * channels;
    output.resize(out_t * frame_stride, 0.0);
    if out_t == 0 {
        return Ok(());
    }

    let parallel = use_encoder_parallel(out_t);
    let (chunk_frames, num_chunks) = chunk_layout(out_t, parallel);
    if thread_scratches.len() < num_chunks {
        thread_scratches.resize_with(num_chunks, EncoderThreadScratch::default);
    }
    for scratch in &mut thread_scratches[..num_chunks] {
        scratch.ensure_stem_dw(channels);
    }

    let run_chunk = |chunk_idx: usize,
                     out_chunk: &mut [f32],
                     scratch: &mut EncoderThreadScratch|
     -> Result<()> {
        let t_start = chunk_idx * chunk_frames;
        let dw_buf = &mut scratch.dw_buf[..channels];
        for (local_t, out_frame) in out_chunk.chunks_exact_mut(frame_stride).enumerate() {
            let ot = t_start + local_t;
            if ot % 16 == 0 {
                check_cancelled(cancel)?;
            }
            for of_base in (0..out_f).step_by(ENCODER_MAT_BATCH) {
                let m = (out_f - of_base).min(ENCODER_MAT_BATCH);
                for (b, q_slot) in scratch.quants[..m].iter_mut().enumerate() {
                    let of = of_base + b;
                    dw_buf.fill(0.0);
                    for kt in 0..3usize {
                        let time_p1 = 2 * ot + kt;
                        if time_p1 == 0 || time_p1 > in_t {
                            continue;
                        }
                        let src_t = time_p1 - 1;
                        for kf in 0..3usize {
                            let freq_p1 = 2 * of + kf;
                            if freq_p1 == 0 || freq_p1 > in_f {
                                continue;
                            }
                            let src_f = freq_p1 - 1;
                            let src = &input[(src_t * in_f + src_f) * channels
                                ..(src_t * in_f + src_f + 1) * channels];
                            let k_row = &dw[(3 * kt + kf) * channels..(3 * kt + kf + 1) * channels];
                            fma_slice_f32(dw_buf, src, k_row);
                        }
                    }

                    q_slot.set(dw_buf, pw.group_size);
                }

                let out_batch = &mut out_frame[of_base * channels..(of_base + m) * channels];
                qmat_mat_serial(mmap, pw, &scratch.quants[..m], out_batch);
                silu_slice(out_batch);
            }
        }
        Ok(())
    };

    if parallel {
        (
            output.par_chunks_mut(chunk_frames * frame_stride),
            thread_scratches[..num_chunks].par_iter_mut(),
        )
            .into_par_iter()
            .enumerate()
            .try_for_each(|(chunk_idx, (out_chunk, scratch))| {
                run_chunk(chunk_idx, out_chunk, scratch)
            })?;
    } else {
        run_chunk(0, output, &mut thread_scratches[0])?;
    }
    Ok(())
}

/// Fused batched stem output projection (`stem.out`) + replicate into all `lanes` of `stream_batch`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_stem_out_batch(
    model: &CactModel,
    stem_a: &[f32],
    t_base: usize,
    m: usize,
    f3: usize,
    sw: usize,
    u_batch: &mut [f32],
    stream_batch: &mut [f32],
    scratch: &mut EncoderThreadScratch,
) {
    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let stream_stride = lanes * d_model;
    for b in 0..m {
        let frame_base = (t_base + b) * f3 * sw;
        for f in 0..f3 {
            let src = &stem_a[frame_base + f * sw..frame_base + (f + 1) * sw];
            for (c, &v) in src.iter().enumerate() {
                scratch.stem_flat[c * f3 + f] = v;
            }
        }
        scratch.quants[b].set(&scratch.stem_flat, model.stem.out.group_size);
    }
    qmat_mat_serial(
        model.raw_bytes(),
        &model.stem.out,
        &scratch.quants[..m],
        u_batch,
    );
    for b in 0..m {
        let u_t = &u_batch[b * d_model..(b + 1) * d_model];
        let stream_t = &mut stream_batch[b * stream_stride..(b + 1) * stream_stride];
        for lane in 0..lanes {
            stream_t[lane * d_model..(lane + 1) * d_model].copy_from_slice(u_t);
        }
    }
}

/// Fused batched block entry: `mhc_begin(l) -> hada_0 -> qkv/gate + RoPE + symmetric int8 quant`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_block_entry_batch(
    model: &CactModel,
    l: usize,
    t_base: usize,
    m: usize,
    stream_batch: &[f32],
    rope_cos: &[f64],
    rope_sin: &[f64],
    u_batch: &mut [f32],
    h_batch: &mut [f32],
    steps_batch: &mut [MhcStep],
    q_batch: &mut [i8],
    q_scales_batch: &mut [f32],
    k_batch: &mut [i8],
    k_scales_batch: &mut [f32],
    v_batch: &mut [i8],
    v_scales_batch: &mut [f32],
    g_batch: &mut [f32],
    scratch: &mut EncoderThreadScratch,
) {
    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let stream_stride = lanes * d_model;
    let num_heads = model.header.num_heads;
    let num_kv_heads = model.header.num_kv_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let half_qk = qk_dim / 2;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let qkvg_stride = q_stride + k_stride + v_stride + d_model;
    let blk = &model.encoder_blocks[l];
    let mhc_phi = &model.encoder_mhc_projs[l];

    // Batched fused mHC projection: [m, 24] in a single qmat_mat_serial call.
    for b in 0..m {
        let stream_t = &stream_batch[b * stream_stride..(b + 1) * stream_stride];
        rms_norm_unscaled(stream_t, &mut scratch.nx);
        scratch.quants[b].set(&scratch.nx, mhc_phi.group_size);
    }
    let mut mhc_raw = [0.0f32; ENCODER_MAT_BATCH * 24];
    qmat_mat_serial(mmap, mhc_phi, &scratch.quants[..m], &mut mhc_raw[..m * 24]);

    for b in 0..m {
        let stream_t = &stream_batch[b * stream_stride..(b + 1) * stream_stride];
        let u_t = &mut u_batch[b * d_model..(b + 1) * d_model];
        let h_t = &mut h_batch[b * d_model..(b + 1) * d_model];
        let raw_b: &[f32; 24] = mhc_raw[b * 24..(b + 1) * 24]
            .try_into()
            .expect("24-element mHC raw slice");
        steps_batch[b] =
            mhc_step_from_raw(&model.encoder_mhc, l, l % 4, raw_b, stream_t, d_model, u_t);
        h_t.copy_from_slice(u_t);

        zc_rms_norm(h_t, &blk.pre_hada_norm_0, &mut scratch.norm_buf);
        hada_mlp(
            &scratch.norm_buf,
            &blk.hada_0,
            &model.hada_p1,
            &model.hada_p2,
            &mut scratch.hada_scratch,
            &mut scratch.mlp_out,
        );
        axpy_f32(h_t, &scratch.mlp_out, 0.5);

        zc_rms_norm(h_t, &blk.norm_0, &mut scratch.norm_buf);
        scratch.quants[b].set(&scratch.norm_buf, blk.qkvg_proj.group_size);
    }

    let qkvg_batch = &mut scratch.qkvg_out[..m * qkvg_stride];
    qmat_mat_serial(mmap, &blk.qkvg_proj, &scratch.quants[..m], qkvg_batch);

    for b in 0..m {
        let t = t_base + b;
        let cos_t = &rope_cos[t * half_qk..(t + 1) * half_qk];
        let sin_t = &rope_sin[t * half_qk..(t + 1) * half_qk];
        let row = &mut qkvg_batch[b * qkvg_stride..(b + 1) * qkvg_stride];
        let (q_src, rest) = row.split_at_mut(q_stride);
        let (k_src, rest) = rest.split_at_mut(k_stride);
        let (v_src, g_src) = rest.split_at_mut(v_stride);

        let q_t = &mut q_batch[b * q_stride..(b + 1) * q_stride];
        let q_scales_t = &mut q_scales_batch[b * num_heads..(b + 1) * num_heads];
        let k_t = &mut k_batch[b * k_stride..(b + 1) * k_stride];
        let k_scales_t = &mut k_scales_batch[b * num_kv_heads..(b + 1) * num_kv_heads];
        let v_t = &mut v_batch[b * v_stride..(b + 1) * v_stride];
        let v_scales_t = &mut v_scales_batch[b * num_kv_heads..(b + 1) * num_kv_heads];
        let g_t = &mut g_batch[b * d_model..(b + 1) * d_model];
        g_t.copy_from_slice(g_src);

        for qh in 0..num_heads {
            let slice = &mut q_src[qh * qk_dim..(qh + 1) * qk_dim];
            zc_rms_norm_inplace(slice, &blk.q_norm);
            rope_inplace_with_trig(slice, cos_t, sin_t);
            q_scales_t[qh] = quantize_symmetric_i8(slice, &mut q_t[qh * qk_dim..(qh + 1) * qk_dim]);
        }
        for kh in 0..num_kv_heads {
            let k_slice = &mut k_src[kh * qk_dim..(kh + 1) * qk_dim];
            zc_rms_norm_inplace(k_slice, &blk.k_norm);
            rope_inplace_with_trig(k_slice, cos_t, sin_t);
            k_scales_t[kh] =
                quantize_symmetric_i8(k_slice, &mut k_t[kh * qk_dim..(kh + 1) * qk_dim]);

            let v_slice = &mut v_src[kh * v_dim..(kh + 1) * v_dim];
            v_scales_t[kh] = quantize_symmetric_i8(v_slice, &mut v_t[kh * v_dim..(kh + 1) * v_dim]);
        }
    }
}

/// Fused batched bidirectional GQA self-attention (int8 4:1 GQA) + `out_proj` + `post_attn_norm`
/// + `pw1/glu`.
#[inline]
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn run_block_attn_and_pw1_batch(
    model: &CactModel,
    l: usize,
    t_base: usize,
    m: usize,
    t_enc: usize,
    attn_scale: f32,
    attn_gate: f32,
    q_all: &[i8],
    q_scales_all: &[f32],
    k_all: &[i8],
    k_scales_all: &[f32],
    v_all: &[i8],
    v_scales_all: &[f32],
    gate_all: &[f32],
    h_batch: &mut [f32],
    glu_batch: &mut [f32],
    scratch: &mut EncoderThreadScratch,
) {
    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let num_heads = model.header.num_heads;
    let num_kv_heads = model.header.num_kv_heads;
    let group_rep = num_heads / num_kv_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let blk = &model.encoder_blocks[l];

    for b in 0..m {
        let t = t_base + b;
        scratch.attn_out.fill(0.0);
        if group_rep == 4 {
            let q_group_stride = 4 * qk_dim;
            let out_group_stride = 4 * v_dim;
            let (s0, rest) = scratch.scores[..4 * t_enc].split_at_mut(t_enc);
            let (s1, rest) = rest.split_at_mut(t_enc);
            let (s2, s3) = rest.split_at_mut(t_enc);

            for kh in 0..num_kv_heads {
                let q_base = t * q_stride + kh * q_group_stride;
                let q4 = &q_all[q_base..q_base + q_group_stride];
                let q_scale_base = t * num_heads + kh * 4;
                let q_scale_attn = [
                    q_scales_all[q_scale_base] * attn_scale,
                    q_scales_all[q_scale_base + 1] * attn_scale,
                    q_scales_all[q_scale_base + 2] * attn_scale,
                    q_scales_all[q_scale_base + 3] * attn_scale,
                ];

                for s in 0..t_enc {
                    let k_off = s * k_stride + kh * qk_dim;
                    let k_vec = &k_all[k_off..k_off + qk_dim];
                    let k_scale = k_scales_all[s * num_kv_heads + kh];
                    let dots = dot_i8_i8_4q(q4, k_vec);
                    s0[s] = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                    s1[s] = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                    s2[s] = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                    s3[s] = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
                }

                softmax_inplace(s0);
                softmax_inplace(s1);
                softmax_inplace(s2);
                softmax_inplace(s3);

                let out_group =
                    &mut scratch.attn_out[kh * out_group_stride..(kh + 1) * out_group_stride];
                for s in 0..t_enc {
                    let v_off = s * v_stride + kh * v_dim;
                    let v_vec = &v_all[v_off..v_off + v_dim];
                    let v_scale = v_scales_all[s * num_kv_heads + kh];
                    axpy_f32_i8_4q(
                        out_group,
                        v_vec,
                        [
                            s0[s] * v_scale,
                            s1[s] * v_scale,
                            s2[s] * v_scale,
                            s3[s] * v_scale,
                        ],
                    );
                }
            }
        } else {
            let scores = &mut scratch.scores[..t_enc];
            for qh in 0..num_heads {
                let kh = qh / group_rep;
                let q_vec = &q_all[t * q_stride + qh * qk_dim..t * q_stride + (qh + 1) * qk_dim];
                let q_scale_attn = q_scales_all[t * num_heads + qh] * attn_scale;
                for (s, score) in scores.iter_mut().enumerate() {
                    let k_vec =
                        &k_all[s * k_stride + kh * qk_dim..s * k_stride + (kh + 1) * qk_dim];
                    let k_scale = k_scales_all[s * num_kv_heads + kh];
                    *score = (dot_i8_i8(q_vec, k_vec) as f32) * (q_scale_attn * k_scale);
                }
                softmax_inplace(scores);

                let out_head = &mut scratch.attn_out[qh * v_dim..(qh + 1) * v_dim];
                for (s, &w) in scores.iter().enumerate() {
                    let v_vec = &v_all[s * v_stride + kh * v_dim..s * v_stride + (kh + 1) * v_dim];
                    let v_scale = v_scales_all[s * num_kv_heads + kh];
                    axpy_f32_i8(out_head, v_vec, w * v_scale);
                }
            }
        }

        let g_t = &gate_all[t * d_model..(t + 1) * d_model];
        mul_sigmoid_slice(&mut scratch.attn_out, g_t);
        scratch.quants[b].set(&scratch.attn_out, blk.out_proj.group_size);
    }

    let proj_batch = &mut scratch.proj_out[..m * d_model];
    qmat_mat_serial(mmap, &blk.out_proj, &scratch.quants[..m], proj_batch);

    for b in 0..m {
        let proj_t = &mut proj_batch[b * d_model..(b + 1) * d_model];
        let h_t = &mut h_batch[b * d_model..(b + 1) * d_model];
        zc_rms_norm_inplace(proj_t, &blk.post_attn_norm);
        axpy_f32(h_t, proj_t, attn_gate);

        // Fused Convolution Module pw1 + GLU (frame-local on h_t)
        zc_rms_norm(h_t, &blk.conv_norm, &mut scratch.norm_buf);
        scratch.quants[b].set(&scratch.norm_buf, blk.pw1.group_size);
    }

    let pw1_stride = 2 * d_model;
    let pw1_batch = &mut scratch.pw1_out[..m * pw1_stride];
    qmat_mat_serial(mmap, &blk.pw1, &scratch.quants[..m], pw1_batch);

    for b in 0..m {
        let pw1_t = &pw1_batch[b * pw1_stride..(b + 1) * pw1_stride];
        let glu_t = &mut glu_batch[b * d_model..(b + 1) * d_model];
        glu_t.copy_from_slice(&pw1_t[..d_model]);
        mul_sigmoid_slice(glu_t, &pw1_t[d_model..]);
    }
}

/// Fused batched depthwise conv9 + `pw2` + second half-step Hadamard MLP + `mhc_finish(l)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn run_block_conv_and_finish_batch(
    model: &CactModel,
    l: usize,
    t_base: usize,
    m: usize,
    t_enc: usize,
    glu_all: &[f32],
    h_batch: &mut [f32],
    u_batch: &[f32],
    steps_batch: &[MhcStep],
    stream_batch: &mut [f32],
    scratch: &mut EncoderThreadScratch,
) {
    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let stream_stride = lanes * d_model;
    let conv_k = model.manifest.conv_kernel; // 9
    let conv_pad = conv_k / 2; // 4
    let blk = &model.encoder_blocks[l];

    for b in 0..m {
        let t = t_base + b;
        scratch.cv_buf.fill(0.0);
        for kx in 0..conv_k {
            let idx_pad = t + kx;
            if idx_pad < conv_pad || idx_pad - conv_pad >= t_enc {
                continue;
            }
            let src_t = idx_pad - conv_pad;
            let src = &glu_all[src_t * d_model..(src_t + 1) * d_model];
            let dw_row = &blk.dw[kx * d_model..(kx + 1) * d_model];
            fma_slice_f32(&mut scratch.cv_buf, src, dw_row);
        }
        zc_rms_norm_inplace(&mut scratch.cv_buf, &blk.conv_out_norm);
        silu_slice(&mut scratch.cv_buf);
        scratch.quants[b].set(&scratch.cv_buf, blk.pw2.group_size);
    }

    let proj_batch = &mut scratch.proj_out[..m * d_model];
    qmat_mat_serial(mmap, &blk.pw2, &scratch.quants[..m], proj_batch);

    for b in 0..m {
        let proj_t = &proj_batch[b * d_model..(b + 1) * d_model];
        let h_t = &mut h_batch[b * d_model..(b + 1) * d_model];
        let u_t = &u_batch[b * d_model..(b + 1) * d_model];
        let stream_t = &mut stream_batch[b * stream_stride..(b + 1) * stream_stride];

        for (hv, &yv) in h_t.iter_mut().zip(proj_t.iter()) {
            *hv += yv;
        }

        zc_rms_norm(h_t, &blk.pre_hada_norm, &mut scratch.norm_buf);
        hada_mlp(
            &scratch.norm_buf,
            &blk.hada,
            &model.hada_p1,
            &model.hada_p2,
            &mut scratch.hada_scratch,
            &mut scratch.mlp_out,
        );
        axpy_f32(h_t, &scratch.mlp_out, 0.5);

        mhc_finish(stream_t, h_t, u_t, &steps_batch[b], d_model);
    }
}

/// Fused stack exit: mean across `lanes` of `stream_t` -> `ZCRMSNorm(..., encoder.final_norm)`.
#[inline]
fn run_stack_exit_frame(model: &CactModel, stream_t: &[f32], out_t: &mut [f32]) {
    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let inv_lanes = 1.0 / (lanes as f32);
    for (c, dst) in out_t.iter_mut().enumerate().take(d_model) {
        let mut sum = 0.0f32;
        for lane in 0..lanes {
            sum += stream_t[lane * d_model + c];
        }
        *dst = sum * inv_lanes;
    }
    zc_rms_norm_inplace(out_t, &model.encoder_final_norm);
}

/// Runs fused `stem.out`, all 8 encoder blocks (16 Rayon barriers total), and stack exit,
/// reusing per-worker scratch buffers in `ws.thread_scratches`.
#[allow(clippy::too_many_lines)]
fn run_stem_out_and_encoder_blocks(
    model: &CactModel,
    t_enc: usize,
    f3: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<Vec<f32>> {
    let d_model = model.header.d_model;
    let sw = model.manifest.stem_width;
    let flat_dim = sw * f3;
    let lanes = model.manifest.enc_lanes;
    let stream_stride = lanes * d_model;
    let num_heads = model.header.num_heads;
    let num_kv_heads = model.header.num_kv_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let qkvg_stride = q_stride + k_stride + v_stride + d_model;
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();
    let num_blocks = model.encoder_blocks.len();

    ws.stream.resize(t_enc * stream_stride, 0.0);
    ws.u.resize(t_enc * d_model, 0.0);
    ws.h.resize(t_enc * d_model, 0.0);
    ws.steps.resize(t_enc, MhcStep::default());
    ws.q.resize(t_enc * q_stride, 0);
    ws.q_scales.resize(t_enc * num_heads, 0.0);
    ws.k.resize(t_enc * k_stride, 0);
    ws.k_scales.resize(t_enc * num_kv_heads, 0.0);
    ws.v.resize(t_enc * v_stride, 0);
    ws.v_scales.resize(t_enc * num_kv_heads, 0.0);
    ws.gate.resize(t_enc * d_model, 0.0);
    ws.glu.resize(t_enc * d_model, 0.0);

    ws.ensure_rope_table(t_enc, qk_dim, model.header.rope_theta);

    let parallel = use_encoder_parallel(t_enc);
    let (chunk_frames, num_chunks) = chunk_layout(t_enc, parallel);
    if ws.thread_scratches.len() < num_chunks {
        ws.thread_scratches
            .resize_with(num_chunks, EncoderThreadScratch::default);
    }
    for scratch in &mut ws.thread_scratches[..num_chunks] {
        scratch.ensure_encoder(flat_dim, lanes, d_model, qkvg_stride, t_enc);
    }

    let mut out = vec![0.0f32; t_enc * d_model];

    // Degenerate 0-block guard.
    if num_blocks == 0 {
        for t_base in (0..t_enc).step_by(ENCODER_MAT_BATCH) {
            if t_base % 16 == 0 {
                check_cancelled(cancel)?;
            }
            let m = (t_enc - t_base).min(ENCODER_MAT_BATCH);
            let u_batch = &mut ws.u[t_base * d_model..(t_base + m) * d_model];
            let stream_batch = &mut ws.stream[t_base * stream_stride..(t_base + m) * stream_stride];
            run_stem_out_batch(
                model,
                &ws.stem_a,
                t_base,
                m,
                f3,
                sw,
                u_batch,
                stream_batch,
                &mut ws.thread_scratches[0],
            );
            for b in 0..m {
                let stream_t = &stream_batch[b * stream_stride..(b + 1) * stream_stride];
                let out_t = &mut out[(t_base + b) * d_model..(t_base + b + 1) * d_model];
                run_stack_exit_frame(model, stream_t, out_t);
            }
        }
        return Ok(out);
    }

    // Prologue: stem.out -> replicate into stream -> block 0 (mhc_begin -> hada_0 -> qkv/gate).
    {
        let stem_a = &ws.stem_a;
        let rope_cos = &ws.rope_cos;
        let rope_sin = &ws.rope_sin;

        #[allow(clippy::too_many_arguments)]
        let run_prologue_chunk = |chunk_idx: usize,
                                  stream_chunk: &mut [f32],
                                  u_chunk: &mut [f32],
                                  h_chunk: &mut [f32],
                                  steps_chunk: &mut [MhcStep],
                                  q_chunk: &mut [i8],
                                  qs_chunk: &mut [f32],
                                  k_chunk: &mut [i8],
                                  ks_chunk: &mut [f32],
                                  v_chunk: &mut [i8],
                                  vs_chunk: &mut [f32],
                                  g_chunk: &mut [f32],
                                  scratch: &mut EncoderThreadScratch|
         -> Result<()> {
            let t_start = chunk_idx * chunk_frames;
            let n = steps_chunk.len();
            for local_t in (0..n).step_by(ENCODER_MAT_BATCH) {
                if local_t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                let m = (n - local_t).min(ENCODER_MAT_BATCH);
                let t_base = t_start + local_t;
                let stream_batch =
                    &mut stream_chunk[local_t * stream_stride..(local_t + m) * stream_stride];
                let u_batch = &mut u_chunk[local_t * d_model..(local_t + m) * d_model];
                let h_batch = &mut h_chunk[local_t * d_model..(local_t + m) * d_model];
                let steps_batch = &mut steps_chunk[local_t..local_t + m];
                let q_batch = &mut q_chunk[local_t * q_stride..(local_t + m) * q_stride];
                let q_scales_batch = &mut qs_chunk[local_t * num_heads..(local_t + m) * num_heads];
                let k_batch = &mut k_chunk[local_t * k_stride..(local_t + m) * k_stride];
                let k_scales_batch =
                    &mut ks_chunk[local_t * num_kv_heads..(local_t + m) * num_kv_heads];
                let v_batch = &mut v_chunk[local_t * v_stride..(local_t + m) * v_stride];
                let v_scales_batch =
                    &mut vs_chunk[local_t * num_kv_heads..(local_t + m) * num_kv_heads];
                let g_batch = &mut g_chunk[local_t * d_model..(local_t + m) * d_model];

                run_stem_out_batch(
                    model,
                    stem_a,
                    t_base,
                    m,
                    f3,
                    sw,
                    u_batch,
                    stream_batch,
                    scratch,
                );
                run_block_entry_batch(
                    model,
                    0,
                    t_base,
                    m,
                    stream_batch,
                    rope_cos,
                    rope_sin,
                    u_batch,
                    h_batch,
                    steps_batch,
                    q_batch,
                    q_scales_batch,
                    k_batch,
                    k_scales_batch,
                    v_batch,
                    v_scales_batch,
                    g_batch,
                    scratch,
                );
            }
            Ok(())
        };

        if parallel {
            (
                (
                    ws.stream.par_chunks_mut(chunk_frames * stream_stride),
                    ws.u.par_chunks_mut(chunk_frames * d_model),
                    ws.h.par_chunks_mut(chunk_frames * d_model),
                    ws.steps.par_chunks_mut(chunk_frames),
                ),
                (
                    ws.q.par_chunks_mut(chunk_frames * q_stride),
                    ws.q_scales.par_chunks_mut(chunk_frames * num_heads),
                    ws.k.par_chunks_mut(chunk_frames * k_stride),
                    ws.k_scales.par_chunks_mut(chunk_frames * num_kv_heads),
                ),
                (
                    ws.v.par_chunks_mut(chunk_frames * v_stride),
                    ws.v_scales.par_chunks_mut(chunk_frames * num_kv_heads),
                    ws.gate.par_chunks_mut(chunk_frames * d_model),
                    ws.thread_scratches[..num_chunks].par_iter_mut(),
                ),
            )
                .into_par_iter()
                .enumerate()
                .try_for_each(
                    |(
                        chunk_idx,
                        ((st_c, u_c, h_c, sp_c), (q_c, qs_c, k_c, ks_c), (v_c, vs_c, g_c, scratch)),
                    )| {
                        run_prologue_chunk(
                            chunk_idx, st_c, u_c, h_c, sp_c, q_c, qs_c, k_c, ks_c, v_c, vs_c, g_c,
                            scratch,
                        )
                    },
                )?;
        } else {
            run_prologue_chunk(
                0,
                &mut ws.stream,
                &mut ws.u,
                &mut ws.h,
                &mut ws.steps,
                &mut ws.q,
                &mut ws.q_scales,
                &mut ws.k,
                &mut ws.k_scales,
                &mut ws.v,
                &mut ws.v_scales,
                &mut ws.gate,
                &mut ws.thread_scratches[0],
            )?;
        }
    }

    // 8 encoder blocks: 2 barriers per block (16 barriers total).
    for l in 0..num_blocks {
        // Barrier A: bidirectional GQA attention -> out_proj -> pw1/glu.
        check_cancelled(cancel)?;
        let attn_gate = sigmoid(model.encoder_blocks[l].attn_gate);
        {
            let q_all = &ws.q;
            let q_scales_all = &ws.q_scales;
            let k_all = &ws.k;
            let k_scales_all = &ws.k_scales;
            let v_all = &ws.v;
            let v_scales_all = &ws.v_scales;
            let gate_all = &ws.gate;

            let run_attn_chunk = |chunk_idx: usize,
                                  h_chunk: &mut [f32],
                                  glu_chunk: &mut [f32],
                                  scratch: &mut EncoderThreadScratch|
             -> Result<()> {
                let t_start = chunk_idx * chunk_frames;
                let n = h_chunk.len() / d_model;
                for local_t in (0..n).step_by(ENCODER_MAT_BATCH) {
                    if local_t % 8 == 0 {
                        check_cancelled(cancel)?;
                    }
                    let m = (n - local_t).min(ENCODER_MAT_BATCH);
                    let t_base = t_start + local_t;
                    let h_batch = &mut h_chunk[local_t * d_model..(local_t + m) * d_model];
                    let glu_batch = &mut glu_chunk[local_t * d_model..(local_t + m) * d_model];
                    run_block_attn_and_pw1_batch(
                        model,
                        l,
                        t_base,
                        m,
                        t_enc,
                        attn_scale,
                        attn_gate,
                        q_all,
                        q_scales_all,
                        k_all,
                        k_scales_all,
                        v_all,
                        v_scales_all,
                        gate_all,
                        h_batch,
                        glu_batch,
                        scratch,
                    );
                }
                Ok(())
            };

            if parallel {
                (
                    ws.h.par_chunks_mut(chunk_frames * d_model),
                    ws.glu.par_chunks_mut(chunk_frames * d_model),
                    ws.thread_scratches[..num_chunks].par_iter_mut(),
                )
                    .into_par_iter()
                    .enumerate()
                    .try_for_each(|(chunk_idx, (h_c, glu_c, scratch))| {
                        run_attn_chunk(chunk_idx, h_c, glu_c, scratch)
                    })?;
            } else {
                run_attn_chunk(0, &mut ws.h, &mut ws.glu, &mut ws.thread_scratches[0])?;
            }
        }

        // Barrier B: conv9 -> pw2 -> hada_1 -> mhc_finish(l)
        //            fused with next block entry (mhc_begin(l+1) -> hada_0 -> qkv/gate)
        //            or stack exit on the final block.
        check_cancelled(cancel)?;
        if l + 1 < num_blocks {
            let next_l = l + 1;
            let glu_all = &ws.glu;
            let rope_cos = &ws.rope_cos;
            let rope_sin = &ws.rope_sin;

            #[allow(clippy::too_many_arguments)]
            let run_conv_and_next_chunk = |chunk_idx: usize,
                                           stream_chunk: &mut [f32],
                                           u_chunk: &mut [f32],
                                           h_chunk: &mut [f32],
                                           steps_chunk: &mut [MhcStep],
                                           q_chunk: &mut [i8],
                                           qs_chunk: &mut [f32],
                                           k_chunk: &mut [i8],
                                           ks_chunk: &mut [f32],
                                           v_chunk: &mut [i8],
                                           vs_chunk: &mut [f32],
                                           g_chunk: &mut [f32],
                                           scratch: &mut EncoderThreadScratch|
             -> Result<()> {
                let t_start = chunk_idx * chunk_frames;
                let n = steps_chunk.len();
                for local_t in (0..n).step_by(ENCODER_MAT_BATCH) {
                    if local_t % 8 == 0 {
                        check_cancelled(cancel)?;
                    }
                    let m = (n - local_t).min(ENCODER_MAT_BATCH);
                    let t_base = t_start + local_t;
                    let stream_batch =
                        &mut stream_chunk[local_t * stream_stride..(local_t + m) * stream_stride];
                    let u_batch = &mut u_chunk[local_t * d_model..(local_t + m) * d_model];
                    let h_batch = &mut h_chunk[local_t * d_model..(local_t + m) * d_model];
                    let steps_batch = &mut steps_chunk[local_t..local_t + m];
                    let q_batch = &mut q_chunk[local_t * q_stride..(local_t + m) * q_stride];
                    let q_scales_batch =
                        &mut qs_chunk[local_t * num_heads..(local_t + m) * num_heads];
                    let k_batch = &mut k_chunk[local_t * k_stride..(local_t + m) * k_stride];
                    let k_scales_batch =
                        &mut ks_chunk[local_t * num_kv_heads..(local_t + m) * num_kv_heads];
                    let v_batch = &mut v_chunk[local_t * v_stride..(local_t + m) * v_stride];
                    let v_scales_batch =
                        &mut vs_chunk[local_t * num_kv_heads..(local_t + m) * num_kv_heads];
                    let g_batch = &mut g_chunk[local_t * d_model..(local_t + m) * d_model];

                    run_block_conv_and_finish_batch(
                        model,
                        l,
                        t_base,
                        m,
                        t_enc,
                        glu_all,
                        h_batch,
                        u_batch,
                        steps_batch,
                        stream_batch,
                        scratch,
                    );
                    run_block_entry_batch(
                        model,
                        next_l,
                        t_base,
                        m,
                        stream_batch,
                        rope_cos,
                        rope_sin,
                        u_batch,
                        h_batch,
                        steps_batch,
                        q_batch,
                        q_scales_batch,
                        k_batch,
                        k_scales_batch,
                        v_batch,
                        v_scales_batch,
                        g_batch,
                        scratch,
                    );
                }
                Ok(())
            };

            if parallel {
                (
                    (
                        ws.stream.par_chunks_mut(chunk_frames * stream_stride),
                        ws.u.par_chunks_mut(chunk_frames * d_model),
                        ws.h.par_chunks_mut(chunk_frames * d_model),
                        ws.steps.par_chunks_mut(chunk_frames),
                    ),
                    (
                        ws.q.par_chunks_mut(chunk_frames * q_stride),
                        ws.q_scales.par_chunks_mut(chunk_frames * num_heads),
                        ws.k.par_chunks_mut(chunk_frames * k_stride),
                        ws.k_scales.par_chunks_mut(chunk_frames * num_kv_heads),
                    ),
                    (
                        ws.v.par_chunks_mut(chunk_frames * v_stride),
                        ws.v_scales.par_chunks_mut(chunk_frames * num_kv_heads),
                        ws.gate.par_chunks_mut(chunk_frames * d_model),
                        ws.thread_scratches[..num_chunks].par_iter_mut(),
                    ),
                )
                    .into_par_iter()
                    .enumerate()
                    .try_for_each(
                        |(
                            chunk_idx,
                            (
                                (st_c, u_c, h_c, sp_c),
                                (q_c, qs_c, k_c, ks_c),
                                (v_c, vs_c, g_c, scratch),
                            ),
                        )| {
                            run_conv_and_next_chunk(
                                chunk_idx, st_c, u_c, h_c, sp_c, q_c, qs_c, k_c, ks_c, v_c, vs_c,
                                g_c, scratch,
                            )
                        },
                    )?;
            } else {
                run_conv_and_next_chunk(
                    0,
                    &mut ws.stream,
                    &mut ws.u,
                    &mut ws.h,
                    &mut ws.steps,
                    &mut ws.q,
                    &mut ws.q_scales,
                    &mut ws.k,
                    &mut ws.k_scales,
                    &mut ws.v,
                    &mut ws.v_scales,
                    &mut ws.gate,
                    &mut ws.thread_scratches[0],
                )?;
            }
        } else {
            let glu_all = &ws.glu;
            let u_all = &ws.u;
            let steps_all = &ws.steps;

            let run_conv_and_exit_chunk = |chunk_idx: usize,
                                           stream_chunk: &mut [f32],
                                           h_chunk: &mut [f32],
                                           out_chunk: &mut [f32],
                                           scratch: &mut EncoderThreadScratch|
             -> Result<()> {
                let t_start = chunk_idx * chunk_frames;
                let n = h_chunk.len() / d_model;
                for local_t in (0..n).step_by(ENCODER_MAT_BATCH) {
                    if local_t % 8 == 0 {
                        check_cancelled(cancel)?;
                    }
                    let m = (n - local_t).min(ENCODER_MAT_BATCH);
                    let t_base = t_start + local_t;
                    let stream_batch =
                        &mut stream_chunk[local_t * stream_stride..(local_t + m) * stream_stride];
                    let h_batch = &mut h_chunk[local_t * d_model..(local_t + m) * d_model];
                    let out_batch = &mut out_chunk[local_t * d_model..(local_t + m) * d_model];
                    let u_batch = &u_all[t_base * d_model..(t_base + m) * d_model];

                    run_block_conv_and_finish_batch(
                        model,
                        l,
                        t_base,
                        m,
                        t_enc,
                        glu_all,
                        h_batch,
                        u_batch,
                        &steps_all[t_base..t_base + m],
                        stream_batch,
                        scratch,
                    );
                    for b in 0..m {
                        let stream_t = &stream_batch[b * stream_stride..(b + 1) * stream_stride];
                        let out_t = &mut out_batch[b * d_model..(b + 1) * d_model];
                        run_stack_exit_frame(model, stream_t, out_t);
                    }
                }
                Ok(())
            };

            if parallel {
                (
                    ws.stream.par_chunks_mut(chunk_frames * stream_stride),
                    ws.h.par_chunks_mut(chunk_frames * d_model),
                    out.par_chunks_mut(chunk_frames * d_model),
                    ws.thread_scratches[..num_chunks].par_iter_mut(),
                )
                    .into_par_iter()
                    .enumerate()
                    .try_for_each(|(chunk_idx, (st_c, h_c, out_c, scratch))| {
                        run_conv_and_exit_chunk(chunk_idx, st_c, h_c, out_c, scratch)
                    })?;
            } else {
                run_conv_and_exit_chunk(
                    0,
                    &mut ws.stream,
                    &mut ws.h,
                    &mut out,
                    &mut ws.thread_scratches[0],
                )?;
            }
        }
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_layout_matches_chunks_mut_count_across_sizes() {
        for parallel in [false, true] {
            let (_, zero_chunks) = chunk_layout(0, parallel);
            assert_eq!(zero_chunks, 0);

            for total in 1..=65usize {
                let (chunk_items, actual_chunks) = chunk_layout(total, parallel);
                assert!(chunk_items >= 1);
                assert!(actual_chunks >= 1);
                let mut buf = vec![0u8; total];
                assert_eq!(
                    buf.chunks_mut(chunk_items).count(),
                    actual_chunks,
                    "parallel={parallel} total={total} chunk_items={chunk_items}"
                );
            }
        }
    }

    #[test]
    fn pe_table_precomputation_is_bit_exact_and_reused_monotonically() {
        let d_model = 512usize;
        let half = d_model / 2;
        let log_10000 = 10_000.0_f64.ln();
        let ref_inv_freq: Vec<f64> = (0..half)
            .map(|i| (-(i as f64) * log_10000 / ((half - 1) as f64)).exp())
            .collect();

        let mut ws = EncoderWorkspace::default();
        ws.ensure_pe_table(47, d_model);
        assert_eq!(ws.pe_frames, 47);
        assert_eq!(ws.pe_half, half);

        let sin_ptr = ws.pe_sin.as_ptr();
        let cos_ptr = ws.pe_cos.as_ptr();

        // Smaller request must not shrink or reallocate.
        ws.ensure_pe_table(19, d_model);
        assert_eq!(ws.pe_frames, 47);
        assert_eq!(ws.pe_sin.as_ptr(), sin_ptr);
        assert_eq!(ws.pe_cos.as_ptr(), cos_ptr);

        // Larger request extends monotonically and matches direct sin_cos bit-for-bit.
        ws.ensure_pe_table(138, d_model);
        assert_eq!(ws.pe_frames, 138);
        for t in 0..138usize {
            let tf = t as f64;
            for (i, &inv_f) in ref_inv_freq.iter().enumerate() {
                let (s, c) = (tf * inv_f).sin_cos();
                assert_eq!(
                    ws.pe_sin[t * half + i].to_bits(),
                    (s as f32).to_bits(),
                    "pe_sin mismatch at t={t}, i={i}"
                );
                assert_eq!(
                    ws.pe_cos[t * half + i].to_bits(),
                    (c as f32).to_bits(),
                    "pe_cos mismatch at t={t}, i={i}"
                );
            }
        }
    }

    #[test]
    fn rope_table_precomputation_is_bit_exact_and_reused_monotonically() {
        let qk_dim = 48usize;
        let half_qk = qk_dim / 2;
        let rope_theta = 10_000.0f32;
        let ref_inv = compute_rope_inv_freq(qk_dim, rope_theta);

        let mut ws = EncoderWorkspace::default();
        ws.ensure_rope_table(47, qk_dim, rope_theta);
        assert_eq!(ws.rope_frames, 47);
        let cos_ptr = ws.rope_cos.as_ptr();
        let sin_ptr = ws.rope_sin.as_ptr();

        // Smaller request must not shrink or reallocate.
        ws.ensure_rope_table(12, qk_dim, rope_theta);
        assert_eq!(ws.rope_frames, 47);
        assert_eq!(ws.rope_cos.as_ptr(), cos_ptr);
        assert_eq!(ws.rope_sin.as_ptr(), sin_ptr);

        // Larger request extends monotonically and matches fill_rope_trig bit-for-bit.
        ws.ensure_rope_table(100, qk_dim, rope_theta);
        assert_eq!(ws.rope_frames, 100);
        let mut ref_cos = vec![0.0f64; half_qk];
        let mut ref_sin = vec![0.0f64; half_qk];
        for t in 0..100usize {
            fill_rope_trig(t, &ref_inv, &mut ref_cos, &mut ref_sin);
            for i in 0..half_qk {
                assert_eq!(
                    ws.rope_cos[t * half_qk + i].to_bits(),
                    ref_cos[i].to_bits(),
                    "rope_cos mismatch at t={t}, i={i}"
                );
                assert_eq!(
                    ws.rope_sin[t * half_qk + i].to_bits(),
                    ref_sin[i].to_bits(),
                    "rope_sin mismatch at t={t}, i={i}"
                );
            }
        }
    }

    #[test]
    fn thread_scratch_reuses_allocations_across_clips() {
        let mut scratch = EncoderThreadScratch::default();
        scratch.ensure_stem_dw(128);
        scratch.ensure_encoder(1280, 4, 512, 1120, 138);

        let dw_ptr = scratch.dw_buf.as_ptr();
        let flat_ptr = scratch.stem_flat.as_ptr();
        let nx_ptr = scratch.nx.as_ptr();
        let norm_ptr = scratch.norm_buf.as_ptr();
        let scores_ptr = scratch.scores.as_ptr();
        let proj_ptr = scratch.proj_out.as_ptr();
        let qkvg_ptr = scratch.qkvg_out.as_ptr();
        let pw1_ptr = scratch.pw1_out.as_ptr();
        assert_eq!(scratch.proj_out.len(), ENCODER_MAT_BATCH * 512);
        assert_eq!(scratch.qkvg_out.len(), ENCODER_MAT_BATCH * 1120);
        assert_eq!(scratch.pw1_out.len(), ENCODER_MAT_BATCH * 1024);

        // Shorter clip and equal-length clip must reuse existing backing allocations.
        scratch.ensure_stem_dw(128);
        scratch.ensure_encoder(1280, 4, 512, 1120, 47);
        scratch.ensure_encoder(1280, 4, 512, 1120, 138);

        assert_eq!(scratch.dw_buf.as_ptr(), dw_ptr);
        assert_eq!(scratch.stem_flat.as_ptr(), flat_ptr);
        assert_eq!(scratch.nx.as_ptr(), nx_ptr);
        assert_eq!(scratch.norm_buf.as_ptr(), norm_ptr);
        assert_eq!(scratch.scores.as_ptr(), scores_ptr);
        assert_eq!(scratch.proj_out.as_ptr(), proj_ptr);
        assert_eq!(scratch.qkvg_out.as_ptr(), qkvg_ptr);
        assert_eq!(scratch.pw1_out.as_ptr(), pw1_ptr);
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn encoder_self_attention_4q_int8_matches_fake_quant8_f32_reference() {
        use crate::kernels::{dot_f32, fake_quant8};

        let t_enc = 29usize;
        let num_heads = 8usize;
        let num_kv_heads = 2usize;
        let group_rep = num_heads / num_kv_heads;
        let qk_dim = 48usize;
        let v_dim = 64usize;
        let d_model = num_heads * v_dim;
        let q_stride = num_heads * qk_dim;
        let k_stride = num_kv_heads * qk_dim;
        let v_stride = num_kv_heads * v_dim;
        let attn_scale = 1.0 / (qk_dim as f32).sqrt();

        let mut q_f32 = vec![0.0f32; t_enc * q_stride];
        let mut k_f32 = vec![0.0f32; t_enc * k_stride];
        let mut v_f32 = vec![0.0f32; t_enc * v_stride];

        let mut q_i8 = vec![0i8; t_enc * q_stride];
        let mut q_scales = vec![0.0f32; t_enc * num_heads];
        let mut k_i8 = vec![0i8; t_enc * k_stride];
        let mut k_scales = vec![0.0f32; t_enc * num_kv_heads];
        let mut v_i8 = vec![0i8; t_enc * v_stride];
        let mut v_scales = vec![0.0f32; t_enc * num_kv_heads];

        for t in 0..t_enc {
            for qh in 0..num_heads {
                let off = t * q_stride + qh * qk_dim;
                for i in 0..qk_dim {
                    q_f32[off + i] = ((t * 17 + qh * 5 + i) as f32 * 0.131).sin() * 0.7;
                }
                q_scales[t * num_heads + qh] =
                    quantize_symmetric_i8(&q_f32[off..off + qk_dim], &mut q_i8[off..off + qk_dim]);
                fake_quant8(&mut q_f32[off..off + qk_dim]);
            }
            for kh in 0..num_kv_heads {
                let k_off = t * k_stride + kh * qk_dim;
                for i in 0..qk_dim {
                    k_f32[k_off + i] = ((t * 23 + kh * 11 + i) as f32 * 0.097).cos() * 0.6;
                }
                k_scales[t * num_kv_heads + kh] = quantize_symmetric_i8(
                    &k_f32[k_off..k_off + qk_dim],
                    &mut k_i8[k_off..k_off + qk_dim],
                );
                fake_quant8(&mut k_f32[k_off..k_off + qk_dim]);

                let v_off = t * v_stride + kh * v_dim;
                for i in 0..v_dim {
                    v_f32[v_off + i] = ((t * 29 + kh * 13 + i) as f32 * 0.071).sin() * 0.8;
                }
                v_scales[t * num_kv_heads + kh] = quantize_symmetric_i8(
                    &v_f32[v_off..v_off + v_dim],
                    &mut v_i8[v_off..v_off + v_dim],
                );
                fake_quant8(&mut v_f32[v_off..v_off + v_dim]);
            }
        }

        let mut scores_4q = vec![0.0f32; 4 * t_enc];
        let mut out_4q = vec![0.0f32; d_model];
        let mut scores_1q = vec![0.0f32; t_enc];
        let mut out_1q = vec![0.0f32; d_model];
        let mut scores_ref = vec![0.0f32; t_enc];
        let mut out_ref = vec![0.0f32; d_model];

        for t in [0usize, 13, t_enc - 1] {
            // 4:1 GQA int8 path
            out_4q.fill(0.0);
            let q_group_stride = 4 * qk_dim;
            let out_group_stride = 4 * v_dim;
            let (s0, rest) = scores_4q.split_at_mut(t_enc);
            let (s1, rest) = rest.split_at_mut(t_enc);
            let (s2, s3) = rest.split_at_mut(t_enc);
            for kh in 0..num_kv_heads {
                let q_base = t * q_stride + kh * q_group_stride;
                let q4 = &q_i8[q_base..q_base + q_group_stride];
                let q_scale_base = t * num_heads + kh * 4;
                let q_scale_attn = [
                    q_scales[q_scale_base] * attn_scale,
                    q_scales[q_scale_base + 1] * attn_scale,
                    q_scales[q_scale_base + 2] * attn_scale,
                    q_scales[q_scale_base + 3] * attn_scale,
                ];
                for s in 0..t_enc {
                    let k_off = s * k_stride + kh * qk_dim;
                    let k_scale = k_scales[s * num_kv_heads + kh];
                    let dots = dot_i8_i8_4q(q4, &k_i8[k_off..k_off + qk_dim]);
                    s0[s] = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                    s1[s] = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                    s2[s] = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                    s3[s] = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
                }
                softmax_inplace(s0);
                softmax_inplace(s1);
                softmax_inplace(s2);
                softmax_inplace(s3);
                let out_group = &mut out_4q[kh * out_group_stride..(kh + 1) * out_group_stride];
                for s in 0..t_enc {
                    let v_off = s * v_stride + kh * v_dim;
                    let v_scale = v_scales[s * num_kv_heads + kh];
                    axpy_f32_i8_4q(
                        out_group,
                        &v_i8[v_off..v_off + v_dim],
                        [
                            s0[s] * v_scale,
                            s1[s] * v_scale,
                            s2[s] * v_scale,
                            s3[s] * v_scale,
                        ],
                    );
                }
            }

            // Single-head int8 path (must be bit-exact with 4:1 GQA path)
            out_1q.fill(0.0);
            for qh in 0..num_heads {
                let kh = qh / group_rep;
                let q_vec = &q_i8[t * q_stride + qh * qk_dim..t * q_stride + (qh + 1) * qk_dim];
                let q_scale_attn = q_scales[t * num_heads + qh] * attn_scale;
                for (s, sc) in scores_1q.iter_mut().enumerate() {
                    let k_vec = &k_i8[s * k_stride + kh * qk_dim..s * k_stride + (kh + 1) * qk_dim];
                    *sc = (dot_i8_i8(q_vec, k_vec) as f32)
                        * (q_scale_attn * k_scales[s * num_kv_heads + kh]);
                }
                softmax_inplace(&mut scores_1q);
                let oh = &mut out_1q[qh * v_dim..(qh + 1) * v_dim];
                for (s, &w) in scores_1q.iter().enumerate() {
                    let v_vec = &v_i8[s * v_stride + kh * v_dim..s * v_stride + (kh + 1) * v_dim];
                    axpy_f32_i8(oh, v_vec, w * v_scales[s * num_kv_heads + kh]);
                }
            }

            for (i, (&a, &b)) in out_4q.iter().zip(out_1q.iter()).enumerate() {
                assert_eq!(a.to_bits(), b.to_bits(), "t={t} idx={i}: 4q={a} != 1q={b}");
            }

            // Reference fake_quant8 f32 path
            out_ref.fill(0.0);
            for qh in 0..num_heads {
                let kh = qh / group_rep;
                let q_vec = &q_f32[t * q_stride + qh * qk_dim..t * q_stride + (qh + 1) * qk_dim];
                for (s, sc) in scores_ref.iter_mut().enumerate() {
                    let k_vec =
                        &k_f32[s * k_stride + kh * qk_dim..s * k_stride + (kh + 1) * qk_dim];
                    *sc = dot_f32(q_vec, k_vec) * attn_scale;
                }
                softmax_inplace(&mut scores_ref);
                let oh = &mut out_ref[qh * v_dim..(qh + 1) * v_dim];
                for (s, &w) in scores_ref.iter().enumerate() {
                    let v_vec = &v_f32[s * v_stride + kh * v_dim..s * v_stride + (kh + 1) * v_dim];
                    axpy_f32(oh, v_vec, w);
                }
            }

            let max_diff = out_4q
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "t={t}: encoder 4:1 GQA int8 vs fake_quant8 f32 max_diff={max_diff}"
            );
        }
    }
}
