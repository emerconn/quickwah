//! Convolutional stem, 8-block macaron encoder, and decoder cross-attention K/V pre-projection.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::audio::MEL_BINS;
use crate::cact::{CactModel, QMat};
use crate::kernels::{
    HadaMlpScratch, MhcStep, QuantizedActivation, axpy_f32, compute_rope_inv_freq, dot_f32,
    fake_quant8, fill_rope_trig, fma_slice_f32, hada_mlp, mhc_begin, mhc_finish, qmat_vec_serial,
    rope_inplace_with_trig, sigmoid, silu, softmax_inplace, zc_rms_norm, zc_rms_norm_inplace,
};
use crate::{Result, WhistleError};

/// Minimum number of frames to enable Rayon frame-level parallelism in the encoder.
const ENCODER_PARALLEL_MIN_FRAMES: usize = 4;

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

/// Reusable scratch buffers for the convolutional stem and 8-block encoder.
#[derive(Debug, Default)]
pub struct EncoderWorkspace {
    // Stem stage ping-pong buffers
    pub stem_a: Vec<f32>,
    pub stem_b: Vec<f32>,
    pub stem_flat: Vec<f32>,
    // Encoder sequence buffers
    pub stream: Vec<f32>,
    pub u: Vec<f32>,
    pub h: Vec<f32>,
    pub steps: Vec<MhcStep>,
    pub q: Vec<f32>,
    pub k: Vec<f32>,
    pub v: Vec<f32>,
    pub gate: Vec<f32>,
    pub scores: Vec<f32>,
    pub glu: Vec<f32>,
    // Per-frame scratch
    pub nx: Vec<f32>,
    pub norm_buf: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub pw1_out: Vec<f32>,
    pub cv_buf: Vec<f32>,
    pub quant: QuantizedActivation,
    pub hada_scratch: HadaMlpScratch,
    // Precomputed RoPE tables for encoder frames
    pub rope_inv_freq: Vec<f64>,
    pub rope_cos: Vec<f64>,
    pub rope_sin: Vec<f64>,
    // Cross-attention mem scratch
    pub cross_mem: Vec<f32>,
}

/// Pre-projected decoder cross-attention K/V cache computed once per clip.
#[derive(Debug, Clone, Default)]
pub struct CrossAttentionCache {
    /// Number of encoder frames `T_enc`.
    pub frames: usize,
    /// Per-layer cross-attention keys: `k[layer]` has shape `[frames, num_heads * qk_head_dim]` (`[T_enc, 384]`).
    pub k: Vec<Vec<f32>>,
    /// Per-layer cross-attention values: `v[layer]` has shape `[frames, num_heads * v_head_dim]` (`[T_enc, 512]`).
    pub v: Vec<Vec<f32>>,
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
/// checking `cancel` between encoder blocks and returning [`WhistleError::Cancelled`] if set.
pub fn encode_mel_cancellable(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<(Vec<f32>, usize)> {
    check_cancelled(cancel)?;

    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let t_enc = run_stem(model, mel, mel_frames, ws, cancel)?;
    check_cancelled(cancel)?;

    // Replicate stem output (in ws.u[0..t_enc * d_model]) into all 4 mHC lanes.
    ws.stream.resize(t_enc * lanes * d_model, 0.0);
    for t in 0..t_enc {
        let src = &ws.u[t * d_model..(t + 1) * d_model];
        let base = t * lanes * d_model;
        for lane in 0..lanes {
            ws.stream[base + lane * d_model..base + (lane + 1) * d_model].copy_from_slice(src);
        }
    }

    run_encoder_blocks(model, t_enc, ws, cancel)?;

    // Stack exit: mean across 4 lanes -> ZCRMSNorm(..., encoder.final_norm)
    let mut out = vec![0.0f32; t_enc * d_model];
    let inv_lanes = 1.0 / (lanes as f32);
    for t in 0..t_enc {
        let s_base = t * lanes * d_model;
        let dst = &mut out[t * d_model..(t + 1) * d_model];
        for c in 0..d_model {
            let mut sum = 0.0f32;
            for lane in 0..lanes {
                sum += ws.stream[s_base + lane * d_model + c];
            }
            dst[c] = sum * inv_lanes;
        }
        zc_rms_norm_inplace(dst, &model.encoder_final_norm);
    }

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
    let all_layers: Vec<usize> = (0..model.header.num_layers).collect();
    prepare_cross_attention_for_layers(model, enc_out, t_enc, &all_layers, ws, cancel)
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
    let num_layers = model.header.num_layers;
    let mut cache = CrossAttentionCache {
        frames: t_enc,
        k: vec![Vec::new(); num_layers],
        v: vec![Vec::new(); num_layers],
    };
    extend_cross_attention_for_layers(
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

/// Projects decoder cross-attention K and V for `additional_layers` into an existing
/// [`CrossAttentionCache`], leaving already-projected layers untouched.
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
    if cache.v.len() != num_layers {
        cache.v.resize_with(num_layers, Vec::new);
    }

    // 1. Add gated sinusoidal positional encoding to encoder output.
    let g = sigmoid(model.pe_gate);
    let mut inv_freq = vec![0.0f64; half];
    let log_10000 = 10_000.0_f64.ln();
    for (i, dst) in inv_freq.iter_mut().enumerate() {
        *dst = (-(i as f64) * log_10000 / ((half - 1) as f64)).exp();
    }

    ws.cross_mem.resize(t_enc * d_model, 0.0);
    if use_encoder_parallel(t_enc) {
        ws.cross_mem
            .par_chunks_exact_mut(d_model)
            .enumerate()
            .try_for_each(|(t, dst)| -> Result<()> {
                if t % 32 == 0 {
                    check_cancelled(cancel)?;
                }
                let tf = t as f64;
                let src = &enc_out[t * d_model..(t + 1) * d_model];
                for i in 0..half {
                    let (s, c) = (tf * inv_freq[i]).sin_cos();
                    dst[i] = src[i] + g * (s as f32);
                    dst[half + i] = src[half + i] + g * (c as f32);
                }
                Ok(())
            })?;
    } else {
        for t in 0..t_enc {
            if t % 32 == 0 {
                check_cancelled(cancel)?;
            }
            let tf = t as f64;
            let src = &enc_out[t * d_model..(t + 1) * d_model];
            let dst = &mut ws.cross_mem[t * d_model..(t + 1) * d_model];
            for i in 0..half {
                let (s, c) = (tf * inv_freq[i]).sin_cos();
                dst[i] = src[i] + g * (s as f32);
                dst[half + i] = src[half + i] + g * (c as f32);
            }
        }
    }

    // 2. Project K and V for the requested layers and all frames.
    let k_stride = num_heads * qk_dim;
    let v_stride = num_heads * v_dim;
    let mut layer_active = vec![false; num_layers];
    for &l in additional_layers {
        layer_active[l] = true;
        cache.k[l].resize(t_enc * k_stride, 0.0);
        cache.v[l].resize(t_enc * v_stride, 0.0);
    }

    if use_encoder_parallel(t_enc) {
        let group_size = model.cross_attn_blocks[0].k_proj.group_size;
        let quants: Vec<QuantizedActivation> = ws
            .cross_mem
            .par_chunks_exact(d_model)
            .map(|mem_t| {
                let mut q = QuantizedActivation::default();
                q.set(mem_t, group_size);
                q
            })
            .collect();

        check_cancelled(cancel)?;

        cache
            .k
            .par_iter_mut()
            .zip(cache.v.par_iter_mut())
            .enumerate()
            .try_for_each(|(l, (k_layer, v_layer))| -> Result<()> {
                if !layer_active[l] {
                    return Ok(());
                }
                let ca = &model.cross_attn_blocks[l];
                for (t, q_t) in quants.iter().enumerate() {
                    if t % 32 == 0 {
                        check_cancelled(cancel)?;
                    }
                    let ck = &mut k_layer[t * k_stride..(t + 1) * k_stride];
                    let cv = &mut v_layer[t * v_stride..(t + 1) * v_stride];

                    qmat_vec_serial(mmap, &ca.k_proj, q_t, ck);
                    qmat_vec_serial(mmap, &ca.v_proj, q_t, cv);

                    for h in 0..num_heads {
                        let kh = &mut ck[h * qk_dim..(h + 1) * qk_dim];
                        zc_rms_norm_inplace(kh, &ca.cross_k_norm);
                        fake_quant8(kh);

                        let vh = &mut cv[h * v_dim..(h + 1) * v_dim];
                        fake_quant8(vh);
                    }
                }
                Ok(())
            })?;
    } else {
        for t in 0..t_enc {
            if t % 32 == 0 {
                check_cancelled(cancel)?;
            }
            let mem_t = &ws.cross_mem[t * d_model..(t + 1) * d_model];
            ws.quant
                .set(mem_t, model.cross_attn_blocks[0].k_proj.group_size);

            for &l in additional_layers {
                let ca = &model.cross_attn_blocks[l];
                let ck = &mut cache.k[l][t * k_stride..(t + 1) * k_stride];
                let cv = &mut cache.v[l][t * v_stride..(t + 1) * v_stride];

                qmat_vec_serial(mmap, &ca.k_proj, &ws.quant, ck);
                qmat_vec_serial(mmap, &ca.v_proj, &ws.quant, cv);

                for h in 0..num_heads {
                    let kh = &mut ck[h * qk_dim..(h + 1) * qk_dim];
                    zc_rms_norm_inplace(kh, &ca.cross_k_norm);
                    fake_quant8(kh);

                    let vh = &mut cv[h * v_dim..(h + 1) * v_dim];
                    fake_quant8(vh);
                }
            }
        }
    }

    Ok(())
}

/// Runs the 3-stage convolutional stem and writes `[t_enc, d_model]` into `ws.u`.
#[allow(clippy::too_many_lines)]
fn run_stem(
    model: &CactModel,
    mel: &[f32],
    mel_frames: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<usize> {
    let mmap = model.raw_bytes();
    let sw = model.manifest.stem_width; // 128
    let d_model = model.header.d_model; // 512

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
            for v in out_slice.iter_mut() {
                *v = silu(*v);
            }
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
        &mut ws.quant,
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
        &mut ws.quant,
        cancel,
    )?;
    check_cancelled(cancel)?;

    // Flatten channel-major: flat[f3 * c + f] = x[t, f, c] -> out (CQ2 [512, 1280])
    let flat_dim = sw * f3; // 1280
    ws.stem_flat.resize(flat_dim, 0.0);
    ws.u.resize(t3 * d_model, 0.0);
    if use_encoder_parallel(t3) {
        let stem_a = &ws.stem_a;
        ws.u.par_chunks_exact_mut(d_model)
            .enumerate()
            .try_for_each_init(
                || (vec![0.0f32; flat_dim], QuantizedActivation::default()),
                |(stem_flat, quant), (t, dst)| -> Result<()> {
                    if t % 16 == 0 {
                        check_cancelled(cancel)?;
                    }
                    let frame_base = t * f3 * sw;
                    for f in 0..f3 {
                        let src = &stem_a[frame_base + f * sw..frame_base + (f + 1) * sw];
                        for (c, &v) in src.iter().enumerate() {
                            stem_flat[c * f3 + f] = v;
                        }
                    }
                    quant.set(stem_flat, model.stem.out.group_size);
                    qmat_vec_serial(mmap, &model.stem.out, quant, dst);
                    Ok(())
                },
            )?;
    } else {
        for t in 0..t3 {
            if t % 16 == 0 {
                check_cancelled(cancel)?;
            }
            let frame_base = t * f3 * sw;
            for f in 0..f3 {
                let src = &ws.stem_a[frame_base + f * sw..frame_base + (f + 1) * sw];
                for (c, &v) in src.iter().enumerate() {
                    ws.stem_flat[c * f3 + f] = v;
                }
            }
            ws.quant.set(&ws.stem_flat, model.stem.out.group_size);
            let dst = &mut ws.u[t * d_model..(t + 1) * d_model];
            qmat_vec_serial(mmap, &model.stem.out, &ws.quant, dst);
        }
    }

    Ok(t3)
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
    quant: &mut QuantizedActivation,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let out_t = in_t.div_ceil(2);
    let out_f = in_f.div_ceil(2);
    output.resize(out_t * out_f * channels, 0.0);

    let run_frame =
        |ot: usize, out_frame: &mut [f32], dw_buf: &mut [f32], q: &mut QuantizedActivation| {
            for of in 0..out_f {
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

                q.set(dw_buf, pw.group_size);
                let out_slice = &mut out_frame[of * channels..(of + 1) * channels];
                qmat_vec_serial(mmap, pw, q, out_slice);
                for v in out_slice.iter_mut() {
                    *v = silu(*v);
                }
            }
        };

    if use_encoder_parallel(out_t) {
        output
            .par_chunks_exact_mut(out_f * channels)
            .enumerate()
            .try_for_each_init(
                || (vec![0.0f32; channels], QuantizedActivation::default()),
                |(dw_buf, q), (ot, out_frame)| -> Result<()> {
                    if ot % 16 == 0 {
                        check_cancelled(cancel)?;
                    }
                    run_frame(ot, out_frame, dw_buf, q);
                    Ok(())
                },
            )?;
    } else {
        let mut dw_buf = vec![0.0f32; channels];
        for (ot, out_frame) in output.chunks_exact_mut(out_f * channels).enumerate() {
            if ot % 16 == 0 {
                check_cancelled(cancel)?;
            }
            run_frame(ot, out_frame, &mut dw_buf, quant);
        }
    }
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn run_encoder_blocks(
    model: &CactModel,
    t_enc: usize,
    ws: &mut EncoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<()> {
    let mmap = model.raw_bytes();
    let d_model = model.header.d_model;
    let lanes = model.manifest.enc_lanes;
    let num_heads = model.header.num_heads;
    let num_kv_heads = model.header.num_kv_heads;
    let group_rep = num_heads / num_kv_heads;
    let qk_dim = model.header.qk_head_dim;
    let v_dim = model.header.v_head_dim;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let rope_theta = model.header.rope_theta;
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();
    let conv_k = model.manifest.conv_kernel; // 9
    let conv_pad = conv_k / 2; // 4

    ws.u.resize(t_enc * d_model, 0.0);
    ws.h.resize(t_enc * d_model, 0.0);
    ws.steps.resize(t_enc, MhcStep::default());
    ws.q.resize(t_enc * q_stride, 0.0);
    ws.k.resize(t_enc * k_stride, 0.0);
    ws.v.resize(t_enc * v_stride, 0.0);
    ws.gate.resize(t_enc * d_model, 0.0);
    ws.scores.resize(t_enc, 0.0);
    ws.glu.resize(t_enc * d_model, 0.0);
    ws.nx.resize(lanes * d_model, 0.0);
    ws.norm_buf.resize(d_model, 0.0);
    ws.mlp_out.resize(d_model, 0.0);
    ws.attn_out.resize(d_model, 0.0);
    ws.proj_out.resize(d_model, 0.0);
    ws.pw1_out.resize(2 * d_model, 0.0);
    ws.cv_buf.resize(d_model, 0.0);

    // Precompute RoPE (cos, sin) tables once across all 8 encoder blocks and 10 heads.
    let half_qk = qk_dim / 2;
    if ws.rope_inv_freq.len() != half_qk {
        ws.rope_inv_freq = compute_rope_inv_freq(qk_dim, rope_theta);
    }
    ws.rope_cos.resize(t_enc * half_qk, 0.0);
    ws.rope_sin.resize(t_enc * half_qk, 0.0);
    for t in 0..t_enc {
        fill_rope_trig(
            t,
            &ws.rope_inv_freq,
            &mut ws.rope_cos[t * half_qk..(t + 1) * half_qk],
            &mut ws.rope_sin[t * half_qk..(t + 1) * half_qk],
        );
    }

    let parallel = use_encoder_parallel(t_enc);

    for (l, blk) in model.encoder_blocks.iter().enumerate() {
        check_cancelled(cancel)?;

        // 1. mhc.begin(l) + 2. half-step Hadamard MLP 0
        if parallel {
            let stream = &ws.stream;
            (
                ws.u.par_chunks_exact_mut(d_model),
                ws.h.par_chunks_exact_mut(d_model),
                ws.steps.par_iter_mut(),
            )
                .into_par_iter()
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![0.0f32; lanes * d_model],
                            vec![0.0f32; d_model],
                            vec![0.0f32; d_model],
                            QuantizedActivation::default(),
                            HadaMlpScratch::default(),
                        )
                    },
                    |(nx, norm_buf, mlp_out, quant, hada_scratch),
                     (t, (u_t, h_t, step_t))|
                     -> Result<()> {
                        if t % 8 == 0 {
                            check_cancelled(cancel)?;
                        }
                        let stream_t = &stream[t * lanes * d_model..(t + 1) * lanes * d_model];
                        *step_t = mhc_begin(
                            mmap,
                            &model.encoder_mhc,
                            l,
                            stream_t,
                            d_model,
                            nx,
                            quant,
                            u_t,
                        );
                        h_t.copy_from_slice(u_t);

                        zc_rms_norm(h_t, &blk.pre_hada_norm_0, norm_buf);
                        hada_mlp(
                            norm_buf,
                            &blk.hada_0,
                            &model.hada_p1,
                            &model.hada_p2,
                            hada_scratch,
                            mlp_out,
                        );
                        axpy_f32(h_t, mlp_out, 0.5);
                        Ok(())
                    },
                )?;
        } else {
            for t in 0..t_enc {
                if t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                let stream_t = &ws.stream[t * lanes * d_model..(t + 1) * lanes * d_model];
                let u_t = &mut ws.u[t * d_model..(t + 1) * d_model];
                ws.steps[t] = mhc_begin(
                    mmap,
                    &model.encoder_mhc,
                    l,
                    stream_t,
                    d_model,
                    &mut ws.nx,
                    &mut ws.quant,
                    u_t,
                );
                let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
                h_t.copy_from_slice(u_t);

                zc_rms_norm(h_t, &blk.pre_hada_norm_0, &mut ws.norm_buf);
                hada_mlp(
                    &ws.norm_buf,
                    &blk.hada_0,
                    &model.hada_p1,
                    &model.hada_p2,
                    &mut ws.hada_scratch,
                    &mut ws.mlp_out,
                );
                axpy_f32(h_t, &ws.mlp_out, 0.5);
            }
        }

        // 3. Bidirectional GQA Self-Attention (8q:2kv, qk=48, v=64)
        check_cancelled(cancel)?;
        if parallel {
            let h_all = &ws.h;
            let rope_cos = &ws.rope_cos;
            let rope_sin = &ws.rope_sin;
            (
                ws.q.par_chunks_exact_mut(q_stride),
                ws.k.par_chunks_exact_mut(k_stride),
                ws.v.par_chunks_exact_mut(v_stride),
                ws.gate.par_chunks_exact_mut(d_model),
            )
                .into_par_iter()
                .enumerate()
                .try_for_each_init(
                    || (vec![0.0f32; d_model], QuantizedActivation::default()),
                    |(norm_buf, quant), (t, (q_t, k_t, v_t, g_t))| -> Result<()> {
                        if t % 8 == 0 {
                            check_cancelled(cancel)?;
                        }
                        let h_t = &h_all[t * d_model..(t + 1) * d_model];
                        zc_rms_norm(h_t, &blk.norm_0, norm_buf);
                        quant.set(norm_buf, blk.q_proj.group_size);

                        qmat_vec_serial(mmap, &blk.q_proj, quant, q_t);
                        qmat_vec_serial(mmap, &blk.k_proj, quant, k_t);
                        qmat_vec_serial(mmap, &blk.v_proj, quant, v_t);
                        qmat_vec_serial(mmap, &blk.gate_proj, quant, g_t);

                        let cos_t = &rope_cos[t * half_qk..(t + 1) * half_qk];
                        let sin_t = &rope_sin[t * half_qk..(t + 1) * half_qk];
                        for qh in 0..num_heads {
                            let slice = &mut q_t[qh * qk_dim..(qh + 1) * qk_dim];
                            zc_rms_norm_inplace(slice, &blk.q_norm);
                            rope_inplace_with_trig(slice, cos_t, sin_t);
                            fake_quant8(slice);
                        }
                        for kh in 0..num_kv_heads {
                            let k_slice = &mut k_t[kh * qk_dim..(kh + 1) * qk_dim];
                            zc_rms_norm_inplace(k_slice, &blk.k_norm);
                            rope_inplace_with_trig(k_slice, cos_t, sin_t);
                            fake_quant8(k_slice);

                            let v_slice = &mut v_t[kh * v_dim..(kh + 1) * v_dim];
                            fake_quant8(v_slice);
                        }
                        Ok(())
                    },
                )?;
        } else {
            for t in 0..t_enc {
                if t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                let h_t = &ws.h[t * d_model..(t + 1) * d_model];
                zc_rms_norm(h_t, &blk.norm_0, &mut ws.norm_buf);
                ws.quant.set(&ws.norm_buf, blk.q_proj.group_size);

                let q_t = &mut ws.q[t * q_stride..(t + 1) * q_stride];
                let k_t = &mut ws.k[t * k_stride..(t + 1) * k_stride];
                let v_t = &mut ws.v[t * v_stride..(t + 1) * v_stride];
                let g_t = &mut ws.gate[t * d_model..(t + 1) * d_model];

                qmat_vec_serial(mmap, &blk.q_proj, &ws.quant, q_t);
                qmat_vec_serial(mmap, &blk.k_proj, &ws.quant, k_t);
                qmat_vec_serial(mmap, &blk.v_proj, &ws.quant, v_t);
                qmat_vec_serial(mmap, &blk.gate_proj, &ws.quant, g_t);

                let cos_t = &ws.rope_cos[t * half_qk..(t + 1) * half_qk];
                let sin_t = &ws.rope_sin[t * half_qk..(t + 1) * half_qk];
                for qh in 0..num_heads {
                    let slice = &mut q_t[qh * qk_dim..(qh + 1) * qk_dim];
                    zc_rms_norm_inplace(slice, &blk.q_norm);
                    rope_inplace_with_trig(slice, cos_t, sin_t);
                    fake_quant8(slice);
                }
                for kh in 0..num_kv_heads {
                    let k_slice = &mut k_t[kh * qk_dim..(kh + 1) * qk_dim];
                    zc_rms_norm_inplace(k_slice, &blk.k_norm);
                    rope_inplace_with_trig(k_slice, cos_t, sin_t);
                    fake_quant8(k_slice);

                    let v_slice = &mut v_t[kh * v_dim..(kh + 1) * v_dim];
                    fake_quant8(v_slice);
                }
            }
        }

        check_cancelled(cancel)?;
        let attn_gate = sigmoid(blk.attn_gate);
        if parallel {
            let q_all = &ws.q;
            let k_all = &ws.k;
            let v_all = &ws.v;
            let gate_all = &ws.gate;
            ws.h.par_chunks_exact_mut(d_model)
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![0.0f32; t_enc],
                            vec![0.0f32; d_model],
                            vec![0.0f32; d_model],
                            QuantizedActivation::default(),
                        )
                    },
                    |(scores, attn_out, proj_out, quant), (t, h_t)| -> Result<()> {
                        if t % 8 == 0 {
                            check_cancelled(cancel)?;
                        }
                        attn_out.fill(0.0);
                        for qh in 0..num_heads {
                            let kh = qh / group_rep;
                            let q_vec = &q_all
                                [t * q_stride + qh * qk_dim..t * q_stride + (qh + 1) * qk_dim];
                            for (s, score) in scores.iter_mut().enumerate() {
                                let k_vec = &k_all
                                    [s * k_stride + kh * qk_dim..s * k_stride + (kh + 1) * qk_dim];
                                *score = dot_f32(q_vec, k_vec) * attn_scale;
                            }
                            softmax_inplace(scores);

                            let out_head = &mut attn_out[qh * v_dim..(qh + 1) * v_dim];
                            for (s, &w) in scores.iter().enumerate() {
                                let v_vec = &v_all
                                    [s * v_stride + kh * v_dim..s * v_stride + (kh + 1) * v_dim];
                                axpy_f32(out_head, v_vec, w);
                            }
                        }

                        let g_t = &gate_all[t * d_model..(t + 1) * d_model];
                        for (dst, &gv) in attn_out.iter_mut().zip(g_t.iter()) {
                            *dst *= sigmoid(gv);
                        }

                        quant.set(attn_out, blk.out_proj.group_size);
                        qmat_vec_serial(mmap, &blk.out_proj, quant, proj_out);
                        zc_rms_norm_inplace(proj_out, &blk.post_attn_norm);

                        axpy_f32(h_t, proj_out, attn_gate);
                        Ok(())
                    },
                )?;
        } else {
            for t in 0..t_enc {
                if t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                ws.attn_out.fill(0.0);
                for qh in 0..num_heads {
                    let kh = qh / group_rep;
                    let q_vec = &ws.q[t * q_stride + qh * qk_dim..t * q_stride + (qh + 1) * qk_dim];
                    for s in 0..t_enc {
                        let k_vec =
                            &ws.k[s * k_stride + kh * qk_dim..s * k_stride + (kh + 1) * qk_dim];
                        ws.scores[s] = dot_f32(q_vec, k_vec) * attn_scale;
                    }
                    softmax_inplace(&mut ws.scores[..t_enc]);

                    let out_head = &mut ws.attn_out[qh * v_dim..(qh + 1) * v_dim];
                    for s in 0..t_enc {
                        let w = ws.scores[s];
                        let v_vec =
                            &ws.v[s * v_stride + kh * v_dim..s * v_stride + (kh + 1) * v_dim];
                        axpy_f32(out_head, v_vec, w);
                    }
                }

                let g_t = &ws.gate[t * d_model..(t + 1) * d_model];
                for (dst, &gv) in ws.attn_out.iter_mut().zip(g_t.iter()) {
                    *dst *= sigmoid(gv);
                }

                ws.quant.set(&ws.attn_out, blk.out_proj.group_size);
                qmat_vec_serial(mmap, &blk.out_proj, &ws.quant, &mut ws.proj_out);
                zc_rms_norm_inplace(&mut ws.proj_out, &blk.post_attn_norm);

                let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
                axpy_f32(h_t, &ws.proj_out, attn_gate);
            }
        }

        // 4. Convolution Module
        check_cancelled(cancel)?;
        if parallel {
            let h_all = &ws.h;
            ws.glu
                .par_chunks_exact_mut(d_model)
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![0.0f32; d_model],
                            vec![0.0f32; 2 * d_model],
                            QuantizedActivation::default(),
                        )
                    },
                    |(norm_buf, pw1_out, quant), (t, glu_t)| -> Result<()> {
                        if t % 8 == 0 {
                            check_cancelled(cancel)?;
                        }
                        let h_t = &h_all[t * d_model..(t + 1) * d_model];
                        zc_rms_norm(h_t, &blk.conv_norm, norm_buf);
                        quant.set(norm_buf, blk.pw1.group_size);
                        qmat_vec_serial(mmap, &blk.pw1, quant, pw1_out);

                        for c in 0..d_model {
                            glu_t[c] = pw1_out[c] * sigmoid(pw1_out[d_model + c]);
                        }
                        Ok(())
                    },
                )?;
        } else {
            for t in 0..t_enc {
                if t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                let h_t = &ws.h[t * d_model..(t + 1) * d_model];
                zc_rms_norm(h_t, &blk.conv_norm, &mut ws.norm_buf);
                ws.quant.set(&ws.norm_buf, blk.pw1.group_size);
                qmat_vec_serial(mmap, &blk.pw1, &ws.quant, &mut ws.pw1_out);

                let glu_t = &mut ws.glu[t * d_model..(t + 1) * d_model];
                for c in 0..d_model {
                    glu_t[c] = ws.pw1_out[c] * sigmoid(ws.pw1_out[d_model + c]);
                }
            }
        }

        check_cancelled(cancel)?;
        if parallel {
            let glu_all = &ws.glu;
            ws.h.par_chunks_exact_mut(d_model)
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![0.0f32; d_model],
                            vec![0.0f32; d_model],
                            QuantizedActivation::default(),
                        )
                    },
                    |(cv_buf, proj_out, quant), (t, h_t)| -> Result<()> {
                        if t % 8 == 0 {
                            check_cancelled(cancel)?;
                        }
                        cv_buf.fill(0.0);
                        for kx in 0..conv_k {
                            let idx_pad = t + kx;
                            if idx_pad < conv_pad || idx_pad - conv_pad >= t_enc {
                                continue;
                            }
                            let src_t = idx_pad - conv_pad;
                            let src = &glu_all[src_t * d_model..(src_t + 1) * d_model];
                            let dw_row = &blk.dw[kx * d_model..(kx + 1) * d_model];
                            fma_slice_f32(cv_buf, src, dw_row);
                        }
                        zc_rms_norm_inplace(cv_buf, &blk.conv_out_norm);
                        for v in cv_buf.iter_mut() {
                            *v = silu(*v);
                        }
                        quant.set(cv_buf, blk.pw2.group_size);
                        qmat_vec_serial(mmap, &blk.pw2, quant, proj_out);

                        for (hv, &yv) in h_t.iter_mut().zip(proj_out.iter()) {
                            *hv += yv;
                        }
                        Ok(())
                    },
                )?;
        } else {
            for t in 0..t_enc {
                if t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                ws.cv_buf.fill(0.0);
                for kx in 0..conv_k {
                    let idx_pad = t + kx;
                    if idx_pad < conv_pad || idx_pad - conv_pad >= t_enc {
                        continue;
                    }
                    let src_t = idx_pad - conv_pad;
                    let src = &ws.glu[src_t * d_model..(src_t + 1) * d_model];
                    let dw_row = &blk.dw[kx * d_model..(kx + 1) * d_model];
                    fma_slice_f32(&mut ws.cv_buf, src, dw_row);
                }
                zc_rms_norm_inplace(&mut ws.cv_buf, &blk.conv_out_norm);
                for v in &mut ws.cv_buf {
                    *v = silu(*v);
                }
                ws.quant.set(&ws.cv_buf, blk.pw2.group_size);
                qmat_vec_serial(mmap, &blk.pw2, &ws.quant, &mut ws.proj_out);

                let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
                for (hv, &yv) in h_t.iter_mut().zip(ws.proj_out.iter()) {
                    *hv += yv;
                }
            }
        }

        // 5. Second half-step Hadamard MLP + 6. mhc.finish
        check_cancelled(cancel)?;
        if parallel {
            let u_all = &ws.u;
            let steps = &ws.steps;
            (
                ws.h.par_chunks_exact_mut(d_model),
                ws.stream.par_chunks_exact_mut(lanes * d_model),
            )
                .into_par_iter()
                .enumerate()
                .try_for_each_init(
                    || {
                        (
                            vec![0.0f32; d_model],
                            vec![0.0f32; d_model],
                            HadaMlpScratch::default(),
                        )
                    },
                    |(norm_buf, mlp_out, hada_scratch), (t, (h_t, stream_t))| -> Result<()> {
                        if t % 8 == 0 {
                            check_cancelled(cancel)?;
                        }
                        zc_rms_norm(h_t, &blk.pre_hada_norm, norm_buf);
                        hada_mlp(
                            norm_buf,
                            &blk.hada,
                            &model.hada_p1,
                            &model.hada_p2,
                            hada_scratch,
                            mlp_out,
                        );
                        axpy_f32(h_t, mlp_out, 0.5);

                        let u_t = &u_all[t * d_model..(t + 1) * d_model];
                        mhc_finish(stream_t, h_t, u_t, &steps[t], d_model);
                        Ok(())
                    },
                )?;
        } else {
            for t in 0..t_enc {
                if t % 8 == 0 {
                    check_cancelled(cancel)?;
                }
                let h_t = &mut ws.h[t * d_model..(t + 1) * d_model];
                zc_rms_norm(h_t, &blk.pre_hada_norm, &mut ws.norm_buf);
                hada_mlp(
                    &ws.norm_buf,
                    &blk.hada,
                    &model.hada_p1,
                    &model.hada_p2,
                    &mut ws.hada_scratch,
                    &mut ws.mlp_out,
                );
                axpy_f32(h_t, &ws.mlp_out, 0.5);

                let stream_t = &mut ws.stream[t * lanes * d_model..(t + 1) * lanes * d_model];
                let u_t = &ws.u[t * d_model..(t + 1) * d_model];
                mhc_finish(stream_t, h_t, u_t, &ws.steps[t], d_model);
            }
        }
    }

    Ok(())
}
