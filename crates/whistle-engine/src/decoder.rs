//! Whistle autoregressive decoder (Laddered Simple Attention, GQA, `RoPE`, engrams, dynamic depth).

use rayon::prelude::*;

use crate::attn_simd::{
    axpy_f32_i8, axpy_f32_i8_4q, dot_i8_i8, dot_i8_i8_4q, quantize_symmetric_i8,
};
use crate::cact::{CactModel, TEXT_VOCAB_SIZE};
use crate::encoder::CrossAttentionCache;
use crate::kernels::{
    HadaMlpScratch, MhcStep, QuantizedActivation, axpy_f32, compute_rope_inv_freq, engram_hash_row,
    fake_quant8, fill_rope_trig, fma_slice_f32, hada_mlp, mhc_begin_fused, mhc_finish,
    mhc_step_from_raw, mul_sigmoid_slice, qmat_mat, qmat_row_float, qmat_vec, qmat_vec_slice,
    rms_norm_unscaled, rope_inplace_with_trig, sigmoid, softmax_inplace, zc_rms_norm,
    zc_rms_norm_inplace,
};
use crate::{MAX_DECODER_LAYERS, MIN_DECODER_LAYERS};

/// Endpoint-preserving bisection priority order for Whistle's 8-layer intelligence ladder.
pub const LADDER_ORDER: [usize; MAX_DECODER_LAYERS] = [0, 7, 3, 5, 1, 2, 4, 6];

/// Returns the sorted active decoder layer indices for a requested `depth` (`2..=8`).
///
/// Each surviving layer retains its original layer index for `mHC` routing,
/// cross-attention cache lookup, and engram site matching.
#[must_use]
pub fn active_layers_for_depth(depth: usize) -> Vec<usize> {
    let clamped = depth.clamp(MIN_DECODER_LAYERS, MAX_DECODER_LAYERS);
    let mut layers = LADDER_ORDER[..clamped].to_vec();
    layers.sort_unstable();
    layers
}

/// Output logit slice to compute at the end of a decoder step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitMode {
    /// Skip the tied output head projection (e.g., `<s>` step when language is forced).
    None,
    /// Compute only the language-tag logits (`8192..vocab`).
    LanguageOnly,
    /// Compute only the text-vocabulary logits (`0..8192`).
    TextOnly,
}

/// Per-layer KV cache and 3-tap causal Q/K/V conv ring buffers for one beam.
#[derive(Debug, Clone, Default)]
pub struct LayerBeamCache {
    /// Cached post-RoPE, symmetric int8 keys: `[max_seq_len, num_kv_heads * qk_head_dim]`.
    pub k: Vec<i8>,
    /// Per-head key quantization scales: `[max_seq_len, num_kv_heads]`.
    pub k_scales: Vec<f32>,
    /// Cached symmetric int8 values: `[max_seq_len, num_kv_heads * v_head_dim]`.
    pub v: Vec<i8>,
    /// Per-head value quantization scales: `[max_seq_len, num_kv_heads]`.
    pub v_scales: Vec<f32>,
    /// Ring buffer of raw pre-conv Q projections: `[qkv_conv_taps, num_heads * qk_head_dim]`.
    pub raw_q: Vec<f32>,
    /// Ring buffer of raw pre-conv K projections: `[qkv_conv_taps, num_kv_heads * qk_head_dim]`.
    pub raw_k: Vec<f32>,
    /// Ring buffer of raw pre-conv V projections: `[qkv_conv_taps, num_kv_heads * v_head_dim]`.
    pub raw_v: Vec<f32>,
}

impl LayerBeamCache {
    fn ensure_sized(
        &mut self,
        max_seq_len: usize,
        num_kv_heads: usize,
        q_stride: usize,
        k_stride: usize,
        v_stride: usize,
        qkv_taps: usize,
    ) {
        if self.k.len() != max_seq_len * k_stride {
            self.k.resize(max_seq_len * k_stride, 0);
        }
        if self.k_scales.len() != max_seq_len * num_kv_heads {
            self.k_scales.resize(max_seq_len * num_kv_heads, 0.0);
        }
        if self.v.len() != max_seq_len * v_stride {
            self.v.resize(max_seq_len * v_stride, 0);
        }
        if self.v_scales.len() != max_seq_len * num_kv_heads {
            self.v_scales.resize(max_seq_len * num_kv_heads, 0.0);
        }
        if self.raw_q.len() != qkv_taps * q_stride {
            self.raw_q.resize(qkv_taps * q_stride, 0.0);
        }
        if self.raw_k.len() != qkv_taps * k_stride {
            self.raw_k.resize(qkv_taps * k_stride, 0.0);
        }
        if self.raw_v.len() != qkv_taps * v_stride {
            self.raw_v.resize(qkv_taps * v_stride, 0.0);
        }
    }

    fn copy_prefix_from(
        &mut self,
        src: &Self,
        steps: usize,
        num_kv_heads: usize,
        k_stride: usize,
        v_stride: usize,
    ) {
        let k_len = steps * k_stride;
        let v_len = steps * v_stride;
        let s_len = steps * num_kv_heads;
        self.k[..k_len].copy_from_slice(&src.k[..k_len]);
        self.k_scales[..s_len].copy_from_slice(&src.k_scales[..s_len]);
        self.v[..v_len].copy_from_slice(&src.v[..v_len]);
        self.v_scales[..s_len].copy_from_slice(&src.v_scales[..s_len]);
        self.raw_q.copy_from_slice(&src.raw_q);
        self.raw_k.copy_from_slice(&src.raw_k);
        self.raw_v.copy_from_slice(&src.raw_v);
    }
}

/// Per-site dilated causal conv ring buffer for decoder engram values.
#[derive(Debug, Clone, Default)]
pub struct EngramSiteCache {
    /// Ring buffer of fake-quantized engram values: `[ring_len, d_model]`.
    pub val_ring: Vec<f32>,
}

/// Complete autoregressive KV, conv, and engram state for a single beam.
#[derive(Debug, Clone, Default)]
pub struct BeamCache {
    /// Token history fed to the decoder at positions `0..=pos` (needed for n-gram engram hashing).
    pub tokens: Vec<u32>,
    /// Per-layer self-attention KV + causal conv caches (indexed by original layer `0..num_layers`).
    pub layers: Vec<LayerBeamCache>,
    /// Per-engram-site value ring buffers (indexed by `model.engrams` index).
    pub engrams: Vec<EngramSiteCache>,
}

impl BeamCache {
    /// Ensures all backing buffers are pre-sized for `model` (zero allocations once initialized).
    pub fn ensure_sized(&mut self, model: &CactModel) {
        let h = &model.header;
        let q_stride = h.num_heads * h.qk_head_dim;
        let k_stride = h.num_kv_heads * h.qk_head_dim;
        let v_stride = h.num_kv_heads * h.v_head_dim;

        if self.tokens.len() != h.max_seq_len {
            self.tokens.resize(h.max_seq_len, 0);
        }
        if self.layers.len() != h.num_layers {
            self.layers
                .resize_with(h.num_layers, LayerBeamCache::default);
        }
        for layer in &mut self.layers {
            layer.ensure_sized(
                h.max_seq_len,
                h.num_kv_heads,
                q_stride,
                k_stride,
                v_stride,
                h.qkv_conv_taps,
            );
        }

        let engram_ring_len = engram_ring_len(model);
        if self.engrams.len() != model.engrams.len() {
            self.engrams
                .resize_with(model.engrams.len(), EngramSiteCache::default);
        }
        for site in &mut self.engrams {
            if site.val_ring.len() != engram_ring_len * h.d_model {
                site.val_ring.resize(engram_ring_len * h.d_model, 0.0);
            }
        }
    }

    /// Copies the valid prefix (`0..steps`) of active layers and engram state from `src`.
    pub fn copy_prefix_from(
        &mut self,
        src: &Self,
        model: &CactModel,
        active_layers: &[usize],
        steps: usize,
    ) {
        let h = &model.header;
        let k_stride = h.num_kv_heads * h.qk_head_dim;
        let v_stride = h.num_kv_heads * h.v_head_dim;

        self.tokens[..steps].copy_from_slice(&src.tokens[..steps]);
        for &l in active_layers {
            self.layers[l].copy_prefix_from(
                &src.layers[l],
                steps,
                h.num_kv_heads,
                k_stride,
                v_stride,
            );
        }
        for (site_idx, site) in model.engrams.iter().enumerate() {
            if active_layers.contains(&site.layer) {
                self.engrams[site_idx]
                    .val_ring
                    .copy_from_slice(&src.engrams[site_idx].val_ring);
            }
        }
    }
}

/// Single-step scratch buffers reused across all beams and decoder calls.
#[derive(Debug, Default)]
pub struct DecoderScratch {
    pub stream: Vec<f32>,
    pub nx: Vec<f32>,
    pub u: Vec<f32>,
    pub x: Vec<f32>,
    pub h_norm: Vec<f32>,
    pub raw_q: Vec<f32>,
    pub raw_k: Vec<f32>,
    pub raw_v: Vec<f32>,
    pub qkvg: Vec<f32>,
    pub cross_qg: Vec<f32>,
    pub engram_kv: Vec<f32>,
    pub qv: Vec<f32>,
    pub kv: Vec<f32>,
    pub vv: Vec<f32>,
    pub q_i8: Vec<i8>,
    pub q_scales: Vec<f32>,
    pub gate: Vec<f32>,
    pub attn_out: Vec<f32>,
    pub proj_out: Vec<f32>,
    pub mlp_out: Vec<f32>,
    pub scores: Vec<f32>,
    pub engram_embed: Vec<f32>,
    pub engram_keys: Vec<Vec<f32>>,
    pub engram_vals_tapped: Vec<Vec<f32>>,
    pub engram_val_tmp: Vec<f32>,
    pub logits: Vec<f32>,
    pub quant: QuantizedActivation,
    pub hada_scratch: HadaMlpScratch,
    pub rope_inv_freq: Vec<f64>,
    pub rope_cos: Vec<f64>,
    pub rope_sin: Vec<f64>,
}

impl DecoderScratch {
    /// Ensures all scratch vectors are sized for `model`.
    pub fn ensure_sized(&mut self, model: &CactModel) {
        let h = &model.header;
        let d_model = h.d_model;
        let q_stride = h.num_heads * h.qk_head_dim;
        let k_stride = h.num_kv_heads * h.qk_head_dim;
        let v_stride = h.num_kv_heads * h.v_head_dim;

        self.stream.resize(h.mhc_lanes * d_model, 0.0);
        self.nx.resize(h.mhc_lanes * d_model, 0.0);
        self.u.resize(d_model, 0.0);
        self.x.resize(d_model, 0.0);
        self.h_norm.resize(d_model, 0.0);
        self.raw_q.resize(q_stride, 0.0);
        self.raw_k.resize(k_stride, 0.0);
        self.raw_v.resize(v_stride, 0.0);
        self.qkvg
            .resize(q_stride + k_stride + v_stride + d_model, 0.0);
        self.cross_qg.resize(q_stride + d_model, 0.0);
        self.engram_kv.resize(2 * d_model, 0.0);
        self.qv.resize(q_stride, 0.0);
        self.kv.resize(k_stride, 0.0);
        self.vv.resize(v_stride, 0.0);
        self.q_i8.resize(q_stride, 0);
        self.q_scales.resize(h.num_heads, 0.0);
        self.gate.resize(d_model, 0.0);
        self.attn_out.resize(d_model, 0.0);
        self.proj_out.resize(d_model, 0.0);
        self.mlp_out.resize(d_model, 0.0);
        self.engram_embed.resize(d_model, 0.0);
        self.engram_val_tmp.resize(d_model, 0.0);

        if self.engram_keys.len() != model.engrams.len() {
            self.engram_keys
                .resize_with(model.engrams.len(), || vec![0.0; d_model]);
        }
        for k in &mut self.engram_keys {
            k.resize(d_model, 0.0);
        }
        if self.engram_vals_tapped.len() != model.engrams.len() {
            self.engram_vals_tapped
                .resize_with(model.engrams.len(), || vec![0.0; d_model]);
        }
        for v in &mut self.engram_vals_tapped {
            v.resize(d_model, 0.0);
        }
        if self.logits.len() < h.vocab {
            self.logits.resize(h.vocab, 0.0);
        }
        let half_qk = h.qk_head_dim / 2;
        if self.rope_inv_freq.len() != half_qk {
            self.rope_inv_freq = compute_rope_inv_freq(h.qk_head_dim, h.rope_theta);
        }
        self.rope_cos.resize(half_qk, 0.0);
        self.rope_sin.resize(half_qk, 0.0);
    }
}

/// Lockstep multi-beam scratch buffers (`M = B` batched decoder step).
#[derive(Debug, Default)]
pub(crate) struct BatchedDecoderScratch {
    max_beams: usize,
    streams: Vec<f32>,
    nx: Vec<f32>,
    u: Vec<f32>,
    x: Vec<f32>,
    h_norm: Vec<f32>,
    mhc_out: Vec<f32>,
    mhc_steps: Vec<MhcStep>,
    qkvg: Vec<f32>,
    cross_qg: Vec<f32>,
    qv: Vec<f32>,
    kv: Vec<f32>,
    vv: Vec<f32>,
    self_q_i8: Vec<i8>,
    self_q_scales: Vec<f32>,
    cross_q_i8: Vec<i8>,
    cross_q_scales: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    mlp_out: Vec<f32>,
    self_scores: Vec<f32>,
    cross_scores: Vec<f32>,
    cross_attn_head_out: Vec<f32>,
    engram_embed: Vec<f32>,
    engram_kv: Vec<f32>,
    engram_keys: Vec<Vec<f32>>,
    engram_vals_tapped: Vec<Vec<f32>>,
    acts: Vec<QuantizedActivation>,
    hada_scratches: Vec<HadaMlpScratch>,
    rope_inv_freq: Vec<f64>,
    rope_cos: Vec<f64>,
    rope_sin: Vec<f64>,
}

impl BatchedDecoderScratch {
    pub(crate) fn ensure_sized(&mut self, model: &CactModel, beam_width: usize) {
        let h = &model.header;
        let max_b = beam_width.max(1);
        let d_model = h.d_model;
        let stream_dim = h.mhc_lanes * d_model;
        let q_stride = h.num_heads * h.qk_head_dim;
        let k_stride = h.num_kv_heads * h.qk_head_dim;
        let v_stride = h.num_kv_heads * h.v_head_dim;
        let qkvg_stride = q_stride + k_stride + v_stride + d_model;
        let cross_qg_stride = q_stride + d_model;
        let mhc_out_dim = 24;

        self.max_beams = self.max_beams.max(max_b);
        let b_cap = self.max_beams;

        self.streams.resize(b_cap * stream_dim, 0.0);
        self.nx.resize(b_cap * stream_dim, 0.0);
        self.u.resize(b_cap * d_model, 0.0);
        self.x.resize(b_cap * d_model, 0.0);
        self.h_norm.resize(b_cap * d_model, 0.0);
        self.mhc_out.resize(b_cap * mhc_out_dim, 0.0);
        self.mhc_steps.resize(b_cap, MhcStep::default());
        self.qkvg.resize(b_cap * qkvg_stride, 0.0);
        self.cross_qg.resize(b_cap * cross_qg_stride, 0.0);
        self.qv.resize(b_cap * q_stride, 0.0);
        self.kv.resize(b_cap * k_stride, 0.0);
        self.vv.resize(b_cap * v_stride, 0.0);
        self.self_q_i8.resize(q_stride, 0);
        self.self_q_scales.resize(h.num_heads, 0.0);
        self.cross_q_i8
            .resize(h.num_heads * b_cap * h.qk_head_dim, 0);
        self.cross_q_scales.resize(h.num_heads * b_cap, 0.0);
        self.attn_out.resize(b_cap * d_model, 0.0);
        self.proj_out.resize(b_cap * d_model, 0.0);
        self.mlp_out.resize(b_cap * d_model, 0.0);
        self.cross_attn_head_out
            .resize(h.num_heads * b_cap * h.v_head_dim, 0.0);
        self.engram_embed.resize(b_cap * d_model, 0.0);
        self.engram_kv.resize(b_cap * 2 * d_model, 0.0);

        if self.engram_keys.len() != model.engrams.len() {
            self.engram_keys
                .resize_with(model.engrams.len(), || vec![0.0; b_cap * d_model]);
        }
        for k in &mut self.engram_keys {
            k.resize(b_cap * d_model, 0.0);
        }
        if self.engram_vals_tapped.len() != model.engrams.len() {
            self.engram_vals_tapped
                .resize_with(model.engrams.len(), || vec![0.0; b_cap * d_model]);
        }
        for v in &mut self.engram_vals_tapped {
            v.resize(b_cap * d_model, 0.0);
        }
        if self.acts.len() < b_cap {
            self.acts.resize_with(b_cap, QuantizedActivation::default);
        }
        if self.hada_scratches.len() < b_cap {
            self.hada_scratches
                .resize_with(b_cap, HadaMlpScratch::default);
        }
        let half_qk = h.qk_head_dim / 2;
        if self.rope_inv_freq.len() != half_qk {
            self.rope_inv_freq = compute_rope_inv_freq(h.qk_head_dim, h.rope_theta);
        }
        self.rope_cos.resize(half_qk, 0.0);
        self.rope_sin.resize(half_qk, 0.0);
    }
}

/// Reusable scratch buffers and ping-pong beam cache pools for the Whistle decoder.
#[derive(Debug, Default)]
pub struct DecoderWorkspace {
    /// Ping-pong beam cache pool A (`beam_width` slots).
    pub caches_a: Vec<BeamCache>,
    /// Ping-pong beam cache pool B (`beam_width` slots).
    pub caches_b: Vec<BeamCache>,
    /// Per-beam scratch buffers (`beam_width` slots, separate from cache pools for
    /// clean disjoint borrowing across parallel beam evaluation).
    pub scratches: Vec<DecoderScratch>,
    /// Lockstep multi-beam scratch buffers (`M = B` batched decoder step).
    pub(crate) batch: BatchedDecoderScratch,
}

impl DecoderWorkspace {
    /// Pre-sizes all per-beam scratch buffers and `beam_width` ping-pong cache slots.
    pub fn ensure_sized(&mut self, model: &CactModel, beam_width: usize) {
        let slots = beam_width.max(1);
        if self.caches_a.len() < slots {
            self.caches_a.resize_with(slots, BeamCache::default);
        }
        if self.caches_b.len() < slots {
            self.caches_b.resize_with(slots, BeamCache::default);
        }
        if self.scratches.len() < slots {
            self.scratches.resize_with(slots, DecoderScratch::default);
        }
        for cache in self.caches_a.iter_mut().take(slots) {
            cache.ensure_sized(model);
        }
        for cache in self.caches_b.iter_mut().take(slots) {
            cache.ensure_sized(model);
        }
        for scratch in self.scratches.iter_mut().take(slots) {
            scratch.ensure_sized(model);
        }
        if slots > 1 {
            self.batch.ensure_sized(model, slots);
        }
    }
}

#[inline]
const fn engram_ring_len(model: &CactModel) -> usize {
    let taps = model.header.engram_conv_taps;
    let dilation = model.header.engram_conv_dilation;
    if taps == 0 {
        1
    } else {
        (taps - 1) * dilation + 1
    }
}

/// Internal output target for [`decoder_step_inner`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepOutput {
    /// Skip stack exit and output head projection.
    None,
    /// Run stack exit (`mean -> ZCRMSNorm -> quant.set`), leaving `ws.quant` ready for a
    /// batched `lm_head` call across multiple live beams.
    PrepareQuant,
    /// Compute only the language-tag logits (`8192..vocab`).
    LanguageOnly,
    /// Compute only the text-vocabulary logits (`0..8192`).
    TextOnly,
}

/// Executes a single autoregressive decoder step for `token` at position `pos`.
///
/// Updates `cache` in-place (KV cache, causal conv ring buffers, engram value ring buffers,
/// and token history). Writes requested logits into `ws.logits`:
/// - [`LogitMode::None`]: output head is skipped.
/// - [`LogitMode::LanguageOnly`]: `ws.logits[0..(vocab - 8192)]` holds logits for `8192..vocab`.
/// - [`LogitMode::TextOnly`]: `ws.logits[0..8192]` holds logits for `0..8192`.
#[allow(clippy::too_many_arguments)]
pub fn decoder_step(
    model: &CactModel,
    active_layers: &[usize],
    cross: &CrossAttentionCache,
    cache: &mut BeamCache,
    token: u32,
    pos: usize,
    logit_mode: LogitMode,
    ws: &mut DecoderScratch,
) {
    let output = match logit_mode {
        LogitMode::None => StepOutput::None,
        LogitMode::LanguageOnly => StepOutput::LanguageOnly,
        LogitMode::TextOnly => StepOutput::TextOnly,
    };
    decoder_step_inner(model, active_layers, cross, cache, token, pos, output, ws);
}

/// Inputs and output targets for a single beam in [`decoder_step_batch_prepare_logits`].
pub(crate) struct BeamStepTarget<'a> {
    pub cache: &'a mut BeamCache,
    pub token: u32,
    pub out_quant: &'a mut QuantizedActivation,
}

/// Runs the decoder body and stack exit (`mean -> ZCRMSNorm -> quant.set`) in lockstep
/// across `B` active beams (`targets.len()`).
///
/// All `QMat` projections execute as `M = B` batched `qmat_mat` GEMMs (reading weights once
/// across all live beams and sharding output rows evenly across Rayon threads with zero `4 + 1`
/// wave stall), and cross-attention sweeps `cross.k[l]` / `cross.v[l]` once per layer across
/// all `B` beams (parallelized across the 8 attention heads).
///
/// Produces bit-exact results relative to `B` independent [`decoder_step_prepare_logits`] calls.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub(crate) fn decoder_step_batch_prepare_logits(
    model: &CactModel,
    active_layers: &[usize],
    cross: &CrossAttentionCache,
    targets: &mut [BeamStepTarget<'_>],
    pos: usize,
    batch: &mut BatchedDecoderScratch,
) {
    let b_len = targets.len();
    if b_len == 0 {
        return;
    }

    let mmap = model.raw_bytes();
    let h = &model.header;
    let d_model = h.d_model;
    let lanes = h.mhc_lanes;
    let stream_dim = lanes * d_model;
    let num_heads = h.num_heads;
    let num_kv_heads = h.num_kv_heads;
    let group_rep = num_heads / num_kv_heads;
    let qk_dim = h.qk_head_dim;
    let v_dim = h.v_head_dim;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let qkvg_stride = q_stride + k_stride + v_stride + d_model;
    let cross_qg_stride = q_stride + d_model;
    let qkv_taps = h.qkv_conv_taps;
    let rope_theta = h.rope_theta;
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();
    let t_enc = cross.frames;
    let use_parallel = rayon::current_num_threads() > 1;

    debug_assert!(pos < h.max_seq_len);
    if batch.max_beams < b_len || batch.streams.len() < b_len * stream_dim {
        batch.ensure_sized(model, b_len);
    }

    let self_score_stride = 4 * (pos + 1);
    if batch.self_scores.len() < self_score_stride {
        batch.self_scores.resize(self_score_stride, 0.0);
    }
    let cross_score_stride = b_len * t_enc;
    if batch.cross_scores.len() < num_heads * cross_score_stride {
        batch
            .cross_scores
            .resize(num_heads * cross_score_stride, 0.0);
    }
    let cross_out_stride = b_len * v_dim;
    if batch.cross_attn_head_out.len() < num_heads * cross_out_stride {
        batch
            .cross_attn_head_out
            .resize(num_heads * cross_out_stride, 0.0);
    }

    // Precompute RoPE (cos, sin) once for `pos`, shared across all beams, layers, and heads.
    let half_qk = qk_dim / 2;
    if batch.rope_inv_freq.len() != half_qk {
        batch.rope_inv_freq = compute_rope_inv_freq(qk_dim, rope_theta);
    }
    if batch.rope_cos.len() != half_qk {
        batch.rope_cos.resize(half_qk, 0.0);
        batch.rope_sin.resize(half_qk, 0.0);
    }
    fill_rope_trig(
        pos,
        &batch.rope_inv_freq,
        &mut batch.rope_cos,
        &mut batch.rope_sin,
    );

    // 1. Token embeddings scaled by sqrt(d_model), replicated into all 4 mHC lanes per beam.
    let emb_scale = (d_model as f32).sqrt();
    for (b, target) in targets.iter_mut().enumerate() {
        target.cache.tokens[pos] = target.token;
        let x_b = &mut batch.x[b * d_model..(b + 1) * d_model];
        qmat_row_float(mmap, &model.embedding, target.token as usize, x_b);
        for v in x_b.iter_mut() {
            *v *= emb_scale;
        }
        let stream_b = &mut batch.streams[b * stream_dim..(b + 1) * stream_dim];
        for lane in 0..lanes {
            stream_b[lane * d_model..(lane + 1) * d_model].copy_from_slice(x_b);
        }
    }

    // 2. Batched engram pre-computation for active engram sites.
    if !model.engrams.is_empty() && h.num_engram_orders > 0 {
        let num_orders = h.num_engram_orders;
        let n_tables = h.num_engram_tables;
        let heads = n_tables / num_orders;
        let stride = if h.engram_seed_heads == 0 {
            heads
        } else {
            h.engram_seed_heads
        };
        let slots = h.engram_slots;
        let sub = h.engram_sub_dim;
        let eng_taps = h.engram_conv_taps;
        let eng_dilation = h.engram_conv_dilation;
        let ring_len = engram_ring_len(model);
        let ring_slot = pos % ring_len;

        for (site_idx, site) in model.engrams.iter().enumerate() {
            if !active_layers.contains(&site.layer) {
                continue;
            }
            let engram_kv_proj = &model.engram_kv_projs[site_idx];

            for (b, target) in targets.iter().enumerate() {
                let embed_b = &mut batch.engram_embed[b * d_model..(b + 1) * d_model];
                for k in 0..n_tables {
                    let oi = k / heads;
                    let head = k % heads;
                    let order = h.engram_orders[oi];
                    let dst = &mut embed_b[k * sub..(k + 1) * sub];
                    if let Some(row) = engram_hash_row(
                        &target.cache.tokens,
                        pos,
                        k,
                        oi,
                        head,
                        order,
                        stride,
                        slots,
                    ) {
                        qmat_row_float(mmap, &site.tables, row, dst);
                    } else {
                        dst.fill(0.0);
                    }
                }
                batch.acts[b].set(embed_b, engram_kv_proj.group_size);
            }

            qmat_mat(
                mmap,
                engram_kv_proj,
                &batch.acts[..b_len],
                &mut batch.engram_kv[..b_len * 2 * d_model],
            );

            for (b, target) in targets.iter_mut().enumerate() {
                let kv_b = &mut batch.engram_kv[b * 2 * d_model..(b + 1) * 2 * d_model];
                let (key_src, val_src) = kv_b.split_at_mut(d_model);
                batch.engram_keys[site_idx][b * d_model..(b + 1) * d_model]
                    .copy_from_slice(key_src);

                for chunk in val_src.chunks_exact_mut(32) {
                    fake_quant8(chunk);
                }

                let val_ring = &mut target.cache.engrams[site_idx].val_ring;
                val_ring[ring_slot * d_model..(ring_slot + 1) * d_model].copy_from_slice(val_src);

                let tapped =
                    &mut batch.engram_vals_tapped[site_idx][b * d_model..(b + 1) * d_model];
                tapped.fill(0.0);
                for p in 0..eng_taps {
                    let lag = p * eng_dilation;
                    if pos < lag {
                        break;
                    }
                    let src_slot = (pos - lag) % ring_len;
                    let src = &val_ring[src_slot * d_model..(src_slot + 1) * d_model];
                    let tap = &site.taps[p * d_model..(p + 1) * d_model];
                    fma_slice_f32(tapped, src, tap);
                }
            }
        }
    }

    // 3. Active decoder blocks in lockstep across all `b_len` beams.
    let inv_sqrt_d = 1.0 / (d_model as f64).sqrt();
    let d_model_f64 = d_model as f64;
    let k_off = q_stride;
    let v_off = k_off + k_stride;
    let g_off = v_off + v_stride;
    let tap_slot = pos % qkv_taps;
    let active_taps = qkv_taps.min(pos + 1);

    for &l in active_layers {
        let blk = &model.decoder_blocks[l];
        let ca = &model.cross_attn_blocks[l];
        let mhc_proj = &model.decoder_mhc_projs[l];
        let qkvg_proj = &model.decoder_qkvg_projs[l];

        // 3a. Batched mHC begin + optional engram injection.
        for b in 0..b_len {
            let stream_b = &batch.streams[b * stream_dim..(b + 1) * stream_dim];
            let nx_b = &mut batch.nx[b * stream_dim..(b + 1) * stream_dim];
            rms_norm_unscaled(stream_b, nx_b);
            batch.acts[b].set(nx_b, mhc_proj.group_size);
        }
        qmat_mat(
            mmap,
            mhc_proj,
            &batch.acts[..b_len],
            &mut batch.mhc_out[..b_len * 24],
        );

        let engram_site = model.engrams.iter().position(|s| s.layer == l);
        for b in 0..b_len {
            let raw: &[f32; 24] = batch.mhc_out[b * 24..(b + 1) * 24]
                .try_into()
                .expect("24 mHC outputs");
            let stream_b = &batch.streams[b * stream_dim..(b + 1) * stream_dim];
            let u_b = &mut batch.u[b * d_model..(b + 1) * d_model];
            batch.mhc_steps[b] =
                mhc_step_from_raw(&model.decoder_mhc, l, l % 4, raw, stream_b, d_model, u_b);
            let x_b = &mut batch.x[b * d_model..(b + 1) * d_model];
            x_b.copy_from_slice(u_b);

            if let Some(site_idx) = engram_site {
                let key = &batch.engram_keys[site_idx][b * d_model..(b + 1) * d_model];
                let val_tapped =
                    &batch.engram_vals_tapped[site_idx][b * d_model..(b + 1) * d_model];
                let mut dot = 0.0f64;
                let mut ss_u = 0.0f64;
                let mut ss_k = 0.0f64;
                for (&uv, &kv) in u_b.iter().zip(key.iter()) {
                    let uf = f64::from(uv);
                    let kf = f64::from(kv);
                    dot += uf * kf;
                    ss_u += uf * uf;
                    ss_k += kf * kf;
                }
                let denom = (ss_u / d_model_f64 + 1e-6).sqrt() * (ss_k / d_model_f64 + 1e-6).sqrt();
                let alpha = sigmoid(((dot / denom) * inv_sqrt_d) as f32);
                axpy_f32(x_b, val_tapped, alpha);
            }
        }

        // 3b. Causal GQA Self-Attention (batched fused QKVG + per-beam KV/attn + batched out_proj).
        for b in 0..b_len {
            let x_b = &batch.x[b * d_model..(b + 1) * d_model];
            let h_norm_b = &mut batch.h_norm[b * d_model..(b + 1) * d_model];
            zc_rms_norm(x_b, &blk.norm_in, h_norm_b);
            batch.acts[b].set(h_norm_b, qkvg_proj.group_size);
        }
        qmat_mat(
            mmap,
            qkvg_proj,
            &batch.acts[..b_len],
            &mut batch.qkvg[..b_len * qkvg_stride],
        );

        for (b, target) in targets.iter_mut().enumerate() {
            let qkvg_b = &batch.qkvg[b * qkvg_stride..(b + 1) * qkvg_stride];
            let lcache = &mut target.cache.layers[l];
            lcache.raw_q[tap_slot * q_stride..(tap_slot + 1) * q_stride]
                .copy_from_slice(&qkvg_b[..k_off]);
            lcache.raw_k[tap_slot * k_stride..(tap_slot + 1) * k_stride]
                .copy_from_slice(&qkvg_b[k_off..v_off]);
            lcache.raw_v[tap_slot * v_stride..(tap_slot + 1) * v_stride]
                .copy_from_slice(&qkvg_b[v_off..g_off]);

            let qv_b = &mut batch.qv[b * q_stride..(b + 1) * q_stride];
            let kv_b = &mut batch.kv[b * k_stride..(b + 1) * k_stride];
            let vv_b = &mut batch.vv[b * v_stride..(b + 1) * v_stride];

            apply_ring_taps(
                &lcache.raw_q,
                &blk.q_taps,
                pos,
                qkv_taps,
                active_taps,
                q_stride,
                qv_b,
            );
            apply_ring_taps(
                &lcache.raw_k,
                &blk.k_taps,
                pos,
                qkv_taps,
                active_taps,
                k_stride,
                kv_b,
            );
            apply_ring_taps(
                &lcache.raw_v,
                &blk.v_taps,
                pos,
                qkv_taps,
                active_taps,
                v_stride,
                vv_b,
            );

            for qh in 0..num_heads {
                let slice = &mut qv_b[qh * qk_dim..(qh + 1) * qk_dim];
                zc_rms_norm_inplace(slice, &blk.q_norm);
                rope_inplace_with_trig(slice, &batch.rope_cos, &batch.rope_sin);
                batch.self_q_scales[qh] = quantize_symmetric_i8(
                    slice,
                    &mut batch.self_q_i8[qh * qk_dim..(qh + 1) * qk_dim],
                );
            }
            for kh in 0..num_kv_heads {
                let k_slice = &mut kv_b[kh * qk_dim..(kh + 1) * qk_dim];
                zc_rms_norm_inplace(k_slice, &blk.k_norm);
                rope_inplace_with_trig(k_slice, &batch.rope_cos, &batch.rope_sin);
                let k_off = pos * k_stride + kh * qk_dim;
                lcache.k_scales[pos * num_kv_heads + kh] =
                    quantize_symmetric_i8(k_slice, &mut lcache.k[k_off..k_off + qk_dim]);

                let v_slice = &mut vv_b[kh * v_dim..(kh + 1) * v_dim];
                let v_off = pos * v_stride + kh * v_dim;
                lcache.v_scales[pos * num_kv_heads + kh] =
                    quantize_symmetric_i8(v_slice, &mut lcache.v[v_off..v_off + v_dim]);
            }

            let attn_b = &mut batch.attn_out[b * d_model..(b + 1) * d_model];
            attend_self_causal(
                lcache,
                &batch.self_q_i8,
                &batch.self_q_scales,
                num_heads,
                num_kv_heads,
                group_rep,
                qk_dim,
                v_dim,
                pos,
                attn_scale,
                &mut batch.self_scores[..self_score_stride],
                attn_b,
            );

            mul_sigmoid_slice(attn_b, &qkvg_b[g_off..g_off + d_model]);
            batch.acts[b].set(attn_b, blk.out_proj.group_size);
        }

        qmat_mat(
            mmap,
            &blk.out_proj,
            &batch.acts[..b_len],
            &mut batch.proj_out[..b_len * d_model],
        );
        let self_gate = sigmoid(blk.attn_gate);
        for b in 0..b_len {
            let proj_b = &mut batch.proj_out[b * d_model..(b + 1) * d_model];
            zc_rms_norm_inplace(proj_b, &blk.post_norm);
            let x_b = &mut batch.x[b * d_model..(b + 1) * d_model];
            axpy_f32(x_b, proj_b, self_gate);
        }

        // 3c. Gated Cross-Attention: batched fused (Q, gate), single-sweep cross.k/v across all
        //     `b_len` beams (parallelized across `num_heads = 8`), and batched out_proj.
        for b in 0..b_len {
            let x_b = &batch.x[b * d_model..(b + 1) * d_model];
            let h_norm_b = &mut batch.h_norm[b * d_model..(b + 1) * d_model];
            zc_rms_norm(x_b, &ca.cross_norm, h_norm_b);
            batch.acts[b].set(h_norm_b, ca.cross_qg_proj.group_size);
        }
        qmat_mat(
            mmap,
            &ca.cross_qg_proj,
            &batch.acts[..b_len],
            &mut batch.cross_qg[..b_len * cross_qg_stride],
        );

        for b in 0..b_len {
            let qg_b = &mut batch.cross_qg[b * cross_qg_stride..(b + 1) * cross_qg_stride];
            for head in 0..num_heads {
                let slice = &mut qg_b[head * qk_dim..(head + 1) * qk_dim];
                zc_rms_norm_inplace(slice, &ca.cross_q_norm);
                let q_dst_off = (head * b_len + b) * qk_dim;
                batch.cross_q_scales[head * b_len + b] = quantize_symmetric_i8(
                    slice,
                    &mut batch.cross_q_i8[q_dst_off..q_dst_off + qk_dim],
                );
            }
        }

        let cross_keys = &cross.k[l];
        let cross_key_scales = &cross.k_scales[l];
        let cross_vals = &cross.v[l];
        let cross_val_scales = &cross.v_scales[l];
        let head_key_stride = t_enc * qk_dim;
        let head_val_stride = t_enc * v_dim;

        if t_enc > 0 {
            let cross_q_i8_ref = &batch.cross_q_i8[..num_heads * b_len * qk_dim];
            let cross_q_scales_ref = &batch.cross_q_scales[..num_heads * b_len];
            let head_q_stride = b_len * qk_dim;
            if use_parallel && t_enc * b_len >= 64 {
                batch.cross_scores[..num_heads * cross_score_stride]
                    .par_chunks_mut(cross_score_stride)
                    .zip(
                        batch.cross_attn_head_out[..num_heads * cross_out_stride]
                            .par_chunks_mut(cross_out_stride),
                    )
                    .enumerate()
                    .for_each(|(head, (head_scores, head_out))| {
                        run_cross_attention_head_batch(
                            b_len,
                            t_enc,
                            qk_dim,
                            v_dim,
                            attn_scale,
                            &cross_q_i8_ref[head * head_q_stride..(head + 1) * head_q_stride],
                            &cross_q_scales_ref[head * b_len..(head + 1) * b_len],
                            &cross_keys[head * head_key_stride..(head + 1) * head_key_stride],
                            &cross_key_scales[head * t_enc..(head + 1) * t_enc],
                            &cross_vals[head * head_val_stride..(head + 1) * head_val_stride],
                            &cross_val_scales[head * t_enc..(head + 1) * t_enc],
                            head_scores,
                            head_out,
                        );
                    });
            } else {
                for head in 0..num_heads {
                    let head_scores = &mut batch.cross_scores
                        [head * cross_score_stride..(head + 1) * cross_score_stride];
                    let head_out = &mut batch.cross_attn_head_out
                        [head * cross_out_stride..(head + 1) * cross_out_stride];
                    run_cross_attention_head_batch(
                        b_len,
                        t_enc,
                        qk_dim,
                        v_dim,
                        attn_scale,
                        &cross_q_i8_ref[head * head_q_stride..(head + 1) * head_q_stride],
                        &cross_q_scales_ref[head * b_len..(head + 1) * b_len],
                        &cross_keys[head * head_key_stride..(head + 1) * head_key_stride],
                        &cross_key_scales[head * t_enc..(head + 1) * t_enc],
                        &cross_vals[head * head_val_stride..(head + 1) * head_val_stride],
                        &cross_val_scales[head * t_enc..(head + 1) * t_enc],
                        head_scores,
                        head_out,
                    );
                }
            }

            for b in 0..b_len {
                let attn_b = &mut batch.attn_out[b * d_model..(b + 1) * d_model];
                for head in 0..num_heads {
                    let src = &batch.cross_attn_head_out
                        [(head * b_len + b) * v_dim..(head * b_len + b + 1) * v_dim];
                    attn_b[head * v_dim..(head + 1) * v_dim].copy_from_slice(src);
                }
                let gate_b = &batch.cross_qg
                    [b * cross_qg_stride + q_stride..b * cross_qg_stride + q_stride + d_model];
                mul_sigmoid_slice(attn_b, gate_b);
                batch.acts[b].set(attn_b, ca.out_proj.group_size);
            }
        } else {
            batch.attn_out[..b_len * d_model].fill(0.0);
            for b in 0..b_len {
                let attn_b = &batch.attn_out[b * d_model..(b + 1) * d_model];
                batch.acts[b].set(attn_b, ca.out_proj.group_size);
            }
        }

        qmat_mat(
            mmap,
            &ca.out_proj,
            &batch.acts[..b_len],
            &mut batch.proj_out[..b_len * d_model],
        );
        let cross_gate = sigmoid(ca.cross_gate);
        for b in 0..b_len {
            let proj_b = &mut batch.proj_out[b * d_model..(b + 1) * d_model];
            zc_rms_norm_inplace(proj_b, &ca.post_cross_norm);
            let x_b = &mut batch.x[b * d_model..(b + 1) * d_model];
            axpy_f32(x_b, proj_b, cross_gate);
        }

        // 3d. Monarch Hadamard MLP + 3e. mHC residual finish.
        if use_parallel && b_len > 1 {
            batch.x[..b_len * d_model]
                .par_chunks_mut(d_model)
                .zip(batch.h_norm[..b_len * d_model].par_chunks_mut(d_model))
                .zip(batch.mlp_out[..b_len * d_model].par_chunks_mut(d_model))
                .zip(batch.streams[..b_len * stream_dim].par_chunks_mut(stream_dim))
                .zip(batch.u[..b_len * d_model].par_chunks(d_model))
                .zip(batch.mhc_steps[..b_len].par_iter())
                .zip(batch.hada_scratches[..b_len].par_iter_mut())
                .for_each(
                    |((((((x_b, h_norm_b), mlp_out_b), stream_b), u_b), step_b), hada_s)| {
                        zc_rms_norm(x_b, &blk.pre_hada, h_norm_b);
                        hada_mlp(
                            h_norm_b,
                            &blk.hada,
                            &model.hada_p1,
                            &model.hada_p2,
                            hada_s,
                            mlp_out_b,
                        );
                        for (xv, &mv) in x_b.iter_mut().zip(mlp_out_b.iter()) {
                            *xv += mv;
                        }
                        mhc_finish(stream_b, x_b, u_b, step_b, d_model);
                    },
                );
        } else {
            for b in 0..b_len {
                let x_b = &mut batch.x[b * d_model..(b + 1) * d_model];
                let h_norm_b = &mut batch.h_norm[b * d_model..(b + 1) * d_model];
                let mlp_out_b = &mut batch.mlp_out[b * d_model..(b + 1) * d_model];
                zc_rms_norm(x_b, &blk.pre_hada, h_norm_b);
                hada_mlp(
                    h_norm_b,
                    &blk.hada,
                    &model.hada_p1,
                    &model.hada_p2,
                    &mut batch.hada_scratches[b],
                    mlp_out_b,
                );
                for (xv, &mv) in x_b.iter_mut().zip(mlp_out_b.iter()) {
                    *xv += mv;
                }
                let stream_b = &mut batch.streams[b * stream_dim..(b + 1) * stream_dim];
                let u_b = &batch.u[b * d_model..(b + 1) * d_model];
                mhc_finish(stream_b, x_b, u_b, &batch.mhc_steps[b], d_model);
            }
        }
    }

    // 4. Stack exit: mean across 4 lanes -> ZCRMSNorm(..., decoder_final_norm) -> quantize
    //    into each beam's `out_quant` for the shared batched `lm_head` call.
    let inv_lanes = 1.0 / (lanes as f32);
    for (b, target) in targets.iter_mut().enumerate() {
        let stream_b = &batch.streams[b * stream_dim..(b + 1) * stream_dim];
        let x_b = &mut batch.x[b * d_model..(b + 1) * d_model];
        for (c, dst) in x_b.iter_mut().enumerate() {
            let mut sum = 0.0f32;
            for lane in 0..lanes {
                sum += stream_b[lane * d_model + c];
            }
            *dst = sum * inv_lanes;
        }
        zc_rms_norm_inplace(x_b, &model.decoder_final_norm);
        target.out_quant.set(x_b, model.embedding.group_size);
    }
}

/// Computes causal GQA self-attention (grouped 4:1 when `group_rep == 4`) over symmetric int8
/// KV cache entries, producing bit-exact results across single-beam and batched-beam paths.
#[allow(clippy::too_many_arguments)]
#[inline]
fn attend_self_causal(
    lcache: &LayerBeamCache,
    q_i8: &[i8],
    q_scales: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    group_rep: usize,
    qk_dim: usize,
    v_dim: usize,
    pos: usize,
    attn_scale: f32,
    scores: &mut [f32],
    attn_out: &mut [f32],
) {
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let seq_len = pos + 1;

    attn_out.fill(0.0);
    if group_rep == 4 {
        let q_group_stride = 4 * qk_dim;
        let out_group_stride = 4 * v_dim;
        let (s0, rest) = scores[..4 * seq_len].split_at_mut(seq_len);
        let (s1, rest) = rest.split_at_mut(seq_len);
        let (s2, s3) = rest.split_at_mut(seq_len);

        for kh in 0..num_kv_heads {
            let q4 = &q_i8[kh * q_group_stride..(kh + 1) * q_group_stride];
            let qs_base = kh * 4;
            let q_scale_attn = [
                q_scales[qs_base] * attn_scale,
                q_scales[qs_base + 1] * attn_scale,
                q_scales[qs_base + 2] * attn_scale,
                q_scales[qs_base + 3] * attn_scale,
            ];

            for t in 0..seq_len {
                let k_off = t * k_stride + kh * qk_dim;
                let k_head = &lcache.k[k_off..k_off + qk_dim];
                let k_scale = lcache.k_scales[t * num_kv_heads + kh];
                let dots = dot_i8_i8_4q(q4, k_head);
                s0[t] = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
                s1[t] = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
                s2[t] = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
                s3[t] = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
            }

            softmax_inplace(s0);
            softmax_inplace(s1);
            softmax_inplace(s2);
            softmax_inplace(s3);

            let out_group = &mut attn_out[kh * out_group_stride..(kh + 1) * out_group_stride];
            for t in 0..seq_len {
                let v_off = t * v_stride + kh * v_dim;
                let v_head = &lcache.v[v_off..v_off + v_dim];
                let v_scale = lcache.v_scales[t * num_kv_heads + kh];
                axpy_f32_i8_4q(
                    out_group,
                    v_head,
                    [
                        s0[t] * v_scale,
                        s1[t] * v_scale,
                        s2[t] * v_scale,
                        s3[t] * v_scale,
                    ],
                );
            }
        }
        return;
    }

    let sc = &mut scores[..seq_len];
    for qh in 0..num_heads {
        let kh = qh / group_rep;
        let q_head = &q_i8[qh * qk_dim..(qh + 1) * qk_dim];
        let q_scale_attn = q_scales[qh] * attn_scale;
        for (t, score) in sc.iter_mut().enumerate() {
            let k_head = &lcache.k[t * k_stride + kh * qk_dim..t * k_stride + (kh + 1) * qk_dim];
            let k_scale = lcache.k_scales[t * num_kv_heads + kh];
            *score = (dot_i8_i8(q_head, k_head) as f32) * (q_scale_attn * k_scale);
        }
        softmax_inplace(sc);
        let out_head = &mut attn_out[qh * v_dim..(qh + 1) * v_dim];
        for (t, &w) in sc.iter().enumerate() {
            let v_head = &lcache.v[t * v_stride + kh * v_dim..t * v_stride + (kh + 1) * v_dim];
            let v_scale = lcache.v_scales[t * num_kv_heads + kh];
            axpy_f32_i8(out_head, v_head, w * v_scale);
        }
    }
}

/// Sweeps int8 `k_head_all` and `v_head_all` once across all `b_len` beams for a single
/// cross-attention head (grouping 4 beams at a time via `dot_i8_i8_4q` / `axpy_f32_i8_4q`),
/// producing bit-exact results relative to `b_len` independent single-beam passes.
#[allow(clippy::too_many_arguments)]
#[inline]
fn run_cross_attention_head_batch(
    b_len: usize,
    t_enc: usize,
    qk_dim: usize,
    v_dim: usize,
    attn_scale: f32,
    q_head_beams: &[i8],
    q_scales_beams: &[f32],
    k_head_all: &[i8],
    k_scales_all: &[f32],
    v_head_all: &[i8],
    v_scales_all: &[f32],
    head_scores: &mut [f32],
    head_out: &mut [f32],
) {
    let mut b_base = 0usize;
    while b_base + 4 <= b_len {
        let q4 = &q_head_beams[b_base * qk_dim..(b_base + 4) * qk_dim];
        let q_scale_attn = [
            q_scales_beams[b_base] * attn_scale,
            q_scales_beams[b_base + 1] * attn_scale,
            q_scales_beams[b_base + 2] * attn_scale,
            q_scales_beams[b_base + 3] * attn_scale,
        ];
        let (s0, rest) = head_scores[b_base * t_enc..(b_base + 4) * t_enc].split_at_mut(t_enc);
        let (s1, rest) = rest.split_at_mut(t_enc);
        let (s2, s3) = rest.split_at_mut(t_enc);
        for (t, (k_frame, &k_scale)) in k_head_all
            .chunks_exact(qk_dim)
            .zip(k_scales_all.iter())
            .enumerate()
        {
            let dots = dot_i8_i8_4q(q4, k_frame);
            s0[t] = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
            s1[t] = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
            s2[t] = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
            s3[t] = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
        }
        b_base += 4;
    }
    for b in b_base..b_len {
        let q_head = &q_head_beams[b * qk_dim..(b + 1) * qk_dim];
        let q_scale_attn = q_scales_beams[b] * attn_scale;
        let sb = &mut head_scores[b * t_enc..(b + 1) * t_enc];
        for (t, (k_frame, &k_scale)) in k_head_all
            .chunks_exact(qk_dim)
            .zip(k_scales_all.iter())
            .enumerate()
        {
            sb[t] = (dot_i8_i8(q_head, k_frame) as f32) * (q_scale_attn * k_scale);
        }
    }

    for b in 0..b_len {
        softmax_inplace(&mut head_scores[b * t_enc..(b + 1) * t_enc]);
    }

    head_out.fill(0.0);
    let mut b_base = 0usize;
    while b_base + 4 <= b_len {
        let out4 = &mut head_out[b_base * v_dim..(b_base + 4) * v_dim];
        let s0 = &head_scores[b_base * t_enc..(b_base + 1) * t_enc];
        let s1 = &head_scores[(b_base + 1) * t_enc..(b_base + 2) * t_enc];
        let s2 = &head_scores[(b_base + 2) * t_enc..(b_base + 3) * t_enc];
        let s3 = &head_scores[(b_base + 3) * t_enc..(b_base + 4) * t_enc];
        for (t, (v_frame, &v_scale)) in v_head_all
            .chunks_exact(v_dim)
            .zip(v_scales_all.iter())
            .enumerate()
        {
            axpy_f32_i8_4q(
                out4,
                v_frame,
                [
                    s0[t] * v_scale,
                    s1[t] * v_scale,
                    s2[t] * v_scale,
                    s3[t] * v_scale,
                ],
            );
        }
        b_base += 4;
    }
    for b in b_base..b_len {
        let out_b = &mut head_out[b * v_dim..(b + 1) * v_dim];
        let sb = &head_scores[b * t_enc..(b + 1) * t_enc];
        for (t, (v_frame, &v_scale)) in v_head_all
            .chunks_exact(v_dim)
            .zip(v_scales_all.iter())
            .enumerate()
        {
            axpy_f32_i8(out_b, v_frame, sb[t] * v_scale);
        }
    }
}

/// Runs the decoder body and stack exit (`mean -> ZCRMSNorm -> quant.set`) without executing
/// the tied `lm_head` projection.
///
/// Used by multi-beam search when `rayon::current_num_threads() >= active_beams` (no `4 + 1`
/// wave stall, 1 Rayon barrier per token) so all live beams run their fused decoder bodies in
/// parallel before sharing a single batched `lm_head` projection.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decoder_step_prepare_logits(
    model: &CactModel,
    active_layers: &[usize],
    cross: &CrossAttentionCache,
    cache: &mut BeamCache,
    token: u32,
    pos: usize,
    ws: &mut DecoderScratch,
) {
    decoder_step_inner(
        model,
        active_layers,
        cross,
        cache,
        token,
        pos,
        StepOutput::PrepareQuant,
        ws,
    );
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn decoder_step_inner(
    model: &CactModel,
    active_layers: &[usize],
    cross: &CrossAttentionCache,
    cache: &mut BeamCache,
    token: u32,
    pos: usize,
    output: StepOutput,
    ws: &mut DecoderScratch,
) {
    let mmap = model.raw_bytes();
    let h = &model.header;
    let d_model = h.d_model;
    let lanes = h.mhc_lanes;
    let num_heads = h.num_heads;
    let num_kv_heads = h.num_kv_heads;
    let group_rep = num_heads / num_kv_heads;
    let qk_dim = h.qk_head_dim;
    let v_dim = h.v_head_dim;
    let q_stride = num_heads * qk_dim;
    let k_stride = num_kv_heads * qk_dim;
    let v_stride = num_kv_heads * v_dim;
    let qkv_taps = h.qkv_conv_taps;
    let rope_theta = h.rope_theta;
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();
    let t_enc = cross.frames;

    debug_assert!(pos < h.max_seq_len);
    cache.tokens[pos] = token;

    let min_scores = (4 * (pos + 1)).max(t_enc);
    if ws.scores.len() < min_scores {
        ws.scores.resize(min_scores, 0.0);
    }

    // Precompute RoPE (cos, sin) once for `pos`, shared across all active layers and heads.
    let half_qk = qk_dim / 2;
    if ws.rope_inv_freq.len() != half_qk {
        ws.rope_inv_freq = compute_rope_inv_freq(qk_dim, rope_theta);
    }
    if ws.rope_cos.len() != half_qk {
        ws.rope_cos.resize(half_qk, 0.0);
        ws.rope_sin.resize(half_qk, 0.0);
    }
    fill_rope_trig(pos, &ws.rope_inv_freq, &mut ws.rope_cos, &mut ws.rope_sin);

    // 1. Token embedding scaled by sqrt(d_model), replicated into all 4 mHC lanes.
    qmat_row_float(mmap, &model.embedding, token as usize, &mut ws.x);
    let emb_scale = (d_model as f32).sqrt();
    for v in &mut ws.x {
        *v *= emb_scale;
    }
    for lane in 0..lanes {
        ws.stream[lane * d_model..(lane + 1) * d_model].copy_from_slice(&ws.x);
    }

    // 2. Engram pre-computation for active engram sites (layers 3 and 7 in Whistle).
    if !model.engrams.is_empty() && h.num_engram_orders > 0 {
        let num_orders = h.num_engram_orders;
        let n_tables = h.num_engram_tables;
        let heads = n_tables / num_orders;
        let stride = if h.engram_seed_heads == 0 {
            heads
        } else {
            h.engram_seed_heads
        };
        let slots = h.engram_slots;
        let sub = h.engram_sub_dim;
        let eng_taps = h.engram_conv_taps;
        let eng_dilation = h.engram_conv_dilation;
        let ring_len = engram_ring_len(model);
        let ring_slot = pos % ring_len;

        for (site_idx, site) in model.engrams.iter().enumerate() {
            if !active_layers.contains(&site.layer) {
                continue;
            }

            // Hash n-grams across all tables and dequantize sub-vectors into ws.engram_embed.
            for k in 0..n_tables {
                let oi = k / heads;
                let head = k % heads;
                let order = h.engram_orders[oi];
                let dst = &mut ws.engram_embed[k * sub..(k + 1) * sub];
                if let Some(row) =
                    engram_hash_row(&cache.tokens, pos, k, oi, head, order, stride, slots)
                {
                    qmat_row_float(mmap, &site.tables, row, dst);
                } else {
                    dst.fill(0.0);
                }
            }

            let engram_kv_proj = &model.engram_kv_projs[site_idx];
            ws.quant.set(&ws.engram_embed, engram_kv_proj.group_size);
            qmat_vec(mmap, engram_kv_proj, &ws.quant, &mut ws.engram_kv);
            ws.engram_keys[site_idx].copy_from_slice(&ws.engram_kv[..d_model]);
            ws.engram_val_tmp
                .copy_from_slice(&ws.engram_kv[d_model..2 * d_model]);

            // Fake-quantize engram values in 32-element chunks before caching.
            for chunk in ws.engram_val_tmp.chunks_exact_mut(32) {
                fake_quant8(chunk);
            }

            let val_ring = &mut cache.engrams[site_idx].val_ring;
            val_ring[ring_slot * d_model..(ring_slot + 1) * d_model]
                .copy_from_slice(&ws.engram_val_tmp);

            // Dilated causal conv over cached engram values.
            let tapped = &mut ws.engram_vals_tapped[site_idx];
            tapped.fill(0.0);
            for p in 0..eng_taps {
                let lag = p * eng_dilation;
                if pos < lag {
                    break;
                }
                let src_slot = (pos - lag) % ring_len;
                let src = &val_ring[src_slot * d_model..(src_slot + 1) * d_model];
                let tap = &site.taps[p * d_model..(p + 1) * d_model];
                fma_slice_f32(tapped, src, tap);
            }
        }
    }

    // 3. Active decoder blocks (preserving original layer indices).
    let inv_sqrt_d = 1.0 / (d_model as f64).sqrt();
    let d_model_f64 = d_model as f64;

    for &l in active_layers {
        let blk = &model.decoder_blocks[l];
        let ca = &model.cross_attn_blocks[l];

        let mhc_step = mhc_begin_fused(
            mmap,
            &model.decoder_mhc,
            &model.decoder_mhc_projs[l],
            l,
            l % 4,
            &ws.stream,
            d_model,
            &mut ws.nx,
            &mut ws.quant,
            &mut ws.u,
        );
        ws.x.copy_from_slice(&ws.u);

        // 3a. Engram injection if layer `l` is an engram site.
        if let Some(site_idx) = model.engrams.iter().position(|s| s.layer == l) {
            let key = &ws.engram_keys[site_idx];
            let val_tapped = &ws.engram_vals_tapped[site_idx];
            let mut dot = 0.0f64;
            let mut ss_u = 0.0f64;
            let mut ss_k = 0.0f64;
            for (&uv, &kv) in ws.u.iter().zip(key.iter()) {
                let uf = f64::from(uv);
                let kf = f64::from(kv);
                dot += uf * kf;
                ss_u += uf * uf;
                ss_k += kf * kf;
            }
            let denom = (ss_u / d_model_f64 + 1e-6).sqrt() * (ss_k / d_model_f64 + 1e-6).sqrt();
            let alpha = sigmoid(((dot / denom) * inv_sqrt_d) as f32);
            axpy_f32(&mut ws.x, val_tapped, alpha);
        }

        // 3b. Causal GQA Self-Attention (8q:2kv, qk=48, v=64, 3-tap causal conv).
        zc_rms_norm(&ws.x, &blk.norm_in, &mut ws.h_norm);
        let qkvg_proj = &model.decoder_qkvg_projs[l];
        ws.quant.set(&ws.h_norm, qkvg_proj.group_size);
        qmat_vec(mmap, qkvg_proj, &ws.quant, &mut ws.qkvg);

        let k_off = q_stride;
        let v_off = k_off + k_stride;
        let g_off = v_off + v_stride;

        let lcache = &mut cache.layers[l];
        let tap_slot = pos % qkv_taps;
        lcache.raw_q[tap_slot * q_stride..(tap_slot + 1) * q_stride]
            .copy_from_slice(&ws.qkvg[..k_off]);
        lcache.raw_k[tap_slot * k_stride..(tap_slot + 1) * k_stride]
            .copy_from_slice(&ws.qkvg[k_off..v_off]);
        lcache.raw_v[tap_slot * v_stride..(tap_slot + 1) * v_stride]
            .copy_from_slice(&ws.qkvg[v_off..g_off]);

        let active_taps = qkv_taps.min(pos + 1);
        apply_ring_taps(
            &lcache.raw_q,
            &blk.q_taps,
            pos,
            qkv_taps,
            active_taps,
            q_stride,
            &mut ws.qv,
        );
        apply_ring_taps(
            &lcache.raw_k,
            &blk.k_taps,
            pos,
            qkv_taps,
            active_taps,
            k_stride,
            &mut ws.kv,
        );
        apply_ring_taps(
            &lcache.raw_v,
            &blk.v_taps,
            pos,
            qkv_taps,
            active_taps,
            v_stride,
            &mut ws.vv,
        );

        for qh in 0..num_heads {
            let slice = &mut ws.qv[qh * qk_dim..(qh + 1) * qk_dim];
            zc_rms_norm_inplace(slice, &blk.q_norm);
            rope_inplace_with_trig(slice, &ws.rope_cos, &ws.rope_sin);
            ws.q_scales[qh] =
                quantize_symmetric_i8(slice, &mut ws.q_i8[qh * qk_dim..(qh + 1) * qk_dim]);
        }
        for kh in 0..num_kv_heads {
            let k_slice = &mut ws.kv[kh * qk_dim..(kh + 1) * qk_dim];
            zc_rms_norm_inplace(k_slice, &blk.k_norm);
            rope_inplace_with_trig(k_slice, &ws.rope_cos, &ws.rope_sin);
            let k_off = pos * k_stride + kh * qk_dim;
            lcache.k_scales[pos * num_kv_heads + kh] =
                quantize_symmetric_i8(k_slice, &mut lcache.k[k_off..k_off + qk_dim]);

            let v_slice = &mut ws.vv[kh * v_dim..(kh + 1) * v_dim];
            let v_off = pos * v_stride + kh * v_dim;
            lcache.v_scales[pos * num_kv_heads + kh] =
                quantize_symmetric_i8(v_slice, &mut lcache.v[v_off..v_off + v_dim]);
        }

        attend_self_causal(
            lcache,
            &ws.q_i8,
            &ws.q_scales,
            num_heads,
            num_kv_heads,
            group_rep,
            qk_dim,
            v_dim,
            pos,
            attn_scale,
            &mut ws.scores,
            &mut ws.attn_out,
        );

        mul_sigmoid_slice(&mut ws.attn_out, &ws.qkvg[g_off..g_off + d_model]);
        ws.quant.set(&ws.attn_out, blk.out_proj.group_size);
        qmat_vec(mmap, &blk.out_proj, &ws.quant, &mut ws.proj_out);
        zc_rms_norm_inplace(&mut ws.proj_out, &blk.post_norm);
        let self_gate = sigmoid(blk.attn_gate);
        axpy_f32(&mut ws.x, &ws.proj_out, self_gate);

        // 3c. Gated Cross-Attention (8q:8kv, qk=48, v=64, no RoPE).
        zc_rms_norm(&ws.x, &ca.cross_norm, &mut ws.h_norm);
        ws.quant.set(&ws.h_norm, ca.cross_qg_proj.group_size);
        qmat_vec(mmap, &ca.cross_qg_proj, &ws.quant, &mut ws.cross_qg);

        for head in 0..num_heads {
            let slice = &mut ws.cross_qg[head * qk_dim..(head + 1) * qk_dim];
            zc_rms_norm_inplace(slice, &ca.cross_q_norm);
            ws.q_scales[head] =
                quantize_symmetric_i8(slice, &mut ws.q_i8[head * qk_dim..(head + 1) * qk_dim]);
        }

        let cross_keys = &cross.k[l];
        let cross_key_scales = &cross.k_scales[l];
        let cross_vals = &cross.v[l];
        let cross_val_scales = &cross.v_scales[l];
        let head_key_stride = t_enc * qk_dim;
        let head_val_stride = t_enc * v_dim;

        ws.attn_out.fill(0.0);
        for head in 0..num_heads {
            let q_head = &ws.q_i8[head * qk_dim..(head + 1) * qk_dim];
            let q_scale_attn = ws.q_scales[head] * attn_scale;
            let k_base = head * head_key_stride;
            let k_head_all = &cross_keys[k_base..k_base + head_key_stride];
            let k_scales_head = &cross_key_scales[head * t_enc..(head + 1) * t_enc];
            for (t, (k_frame, &k_scale)) in k_head_all
                .chunks_exact(qk_dim)
                .zip(k_scales_head.iter())
                .enumerate()
            {
                ws.scores[t] = (dot_i8_i8(q_head, k_frame) as f32) * (q_scale_attn * k_scale);
            }
            softmax_inplace(&mut ws.scores[..t_enc]);
            let out_head = &mut ws.attn_out[head * v_dim..(head + 1) * v_dim];
            let v_base = head * head_val_stride;
            let v_head_all = &cross_vals[v_base..v_base + head_val_stride];
            let v_scales_head = &cross_val_scales[head * t_enc..(head + 1) * t_enc];
            for ((&w, v_frame), &v_scale) in ws.scores[..t_enc]
                .iter()
                .zip(v_head_all.chunks_exact(v_dim))
                .zip(v_scales_head.iter())
            {
                axpy_f32_i8(out_head, v_frame, w * v_scale);
            }
        }

        mul_sigmoid_slice(&mut ws.attn_out, &ws.cross_qg[q_stride..q_stride + d_model]);
        ws.quant.set(&ws.attn_out, ca.out_proj.group_size);
        qmat_vec(mmap, &ca.out_proj, &ws.quant, &mut ws.proj_out);
        zc_rms_norm_inplace(&mut ws.proj_out, &ca.post_cross_norm);
        let cross_gate = sigmoid(ca.cross_gate);
        axpy_f32(&mut ws.x, &ws.proj_out, cross_gate);

        // 3d. Monarch Hadamard MLP (full step).
        zc_rms_norm(&ws.x, &blk.pre_hada, &mut ws.h_norm);
        hada_mlp(
            &ws.h_norm,
            &blk.hada,
            &model.hada_p1,
            &model.hada_p2,
            &mut ws.hada_scratch,
            &mut ws.mlp_out,
        );
        for (xv, &mv) in ws.x.iter_mut().zip(ws.mlp_out.iter()) {
            *xv += mv;
        }

        // 3e. mHC residual finish.
        mhc_finish(&mut ws.stream, &ws.x, &ws.u, &mhc_step, d_model);
    }

    if output == StepOutput::None {
        return;
    }

    // 4. Stack exit: mean across 4 lanes -> ZCRMSNorm(..., decoder_final_norm) -> tied embedding head.
    let inv_lanes = 1.0 / (lanes as f32);
    for c in 0..d_model {
        let mut sum = 0.0f32;
        for lane in 0..lanes {
            sum += ws.stream[lane * d_model + c];
        }
        ws.x[c] = sum * inv_lanes;
    }
    zc_rms_norm_inplace(&mut ws.x, &model.decoder_final_norm);
    ws.quant.set(&ws.x, model.embedding.group_size);

    match output {
        StepOutput::None | StepOutput::PrepareQuant => {}
        StepOutput::LanguageOnly => {
            let lang_count = h.vocab - TEXT_VOCAB_SIZE;
            qmat_vec_slice(
                mmap,
                &model.embedding,
                TEXT_VOCAB_SIZE,
                lang_count,
                &ws.quant,
                &mut ws.logits[..lang_count],
            );
        }
        StepOutput::TextOnly => {
            qmat_vec_slice(
                mmap,
                &model.embedding,
                0,
                TEXT_VOCAB_SIZE,
                &ws.quant,
                &mut ws.logits[..TEXT_VOCAB_SIZE],
            );
        }
    }
}

#[inline]
fn apply_ring_taps(
    ring: &[f32],
    taps: &[f32],
    pos: usize,
    ring_len: usize,
    active_taps: usize,
    dim: usize,
    out: &mut [f32],
) {
    out.fill(0.0);
    for j in 0..active_taps {
        let src_slot = (pos - j) % ring_len;
        let src = &ring[src_slot * dim..(src_slot + 1) * dim];
        let tap = &taps[j * dim..(j + 1) * dim];
        fma_slice_f32(out, src, tap);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::dot_f32;

    #[test]
    fn ladder_depth_selection_matches_spec() {
        assert_eq!(active_layers_for_depth(8), vec![0, 1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(active_layers_for_depth(6), vec![0, 1, 2, 3, 5, 7]);
        assert_eq!(active_layers_for_depth(4), vec![0, 3, 5, 7]);
        assert_eq!(active_layers_for_depth(2), vec![0, 7]);
    }

    #[test]
    fn cross_attention_head_major_indexing_matches_strided_bit_exact() {
        let num_heads = 8usize;
        let t_enc = 47usize;
        let qk_dim = 48usize;
        let v_dim = 64usize;
        let attn_scale = 1.0 / (qk_dim as f32).sqrt();

        let qv: Vec<f32> = (0..num_heads * qk_dim)
            .map(|i| ((i as f32) * 0.137).sin() * 0.5)
            .collect();
        let k_strided: Vec<f32> = (0..t_enc * num_heads * qk_dim)
            .map(|i| ((i as f32) * 0.073).cos() * 0.4)
            .collect();
        let v_strided: Vec<f32> = (0..t_enc * num_heads * v_dim)
            .map(|i| ((i as f32) * 0.051).sin() * 0.6)
            .collect();

        // Transpose [t_enc, num_heads, dim] -> [num_heads, t_enc, dim].
        let mut k_head_major = vec![0.0f32; num_heads * t_enc * qk_dim];
        let mut v_head_major = vec![0.0f32; num_heads * t_enc * v_dim];
        for t in 0..t_enc {
            for h in 0..num_heads {
                let k_src = (t * num_heads + h) * qk_dim;
                let k_dst = (h * t_enc + t) * qk_dim;
                k_head_major[k_dst..k_dst + qk_dim]
                    .copy_from_slice(&k_strided[k_src..k_src + qk_dim]);

                let v_src = (t * num_heads + h) * v_dim;
                let v_dst = (h * t_enc + t) * v_dim;
                v_head_major[v_dst..v_dst + v_dim]
                    .copy_from_slice(&v_strided[v_src..v_src + v_dim]);
            }
        }

        // Reference strided cross-attention.
        let mut out_strided = vec![0.0f32; num_heads * v_dim];
        let mut scores_ref = vec![0.0f32; t_enc];
        let key_stride = num_heads * qk_dim;
        let val_stride = num_heads * v_dim;
        for head in 0..num_heads {
            let q_head = &qv[head * qk_dim..(head + 1) * qk_dim];
            for (t, score) in scores_ref.iter_mut().enumerate() {
                let k_head = &k_strided
                    [t * key_stride + head * qk_dim..t * key_stride + (head + 1) * qk_dim];
                *score = dot_f32(q_head, k_head) * attn_scale;
            }
            softmax_inplace(&mut scores_ref);
            let out_head = &mut out_strided[head * v_dim..(head + 1) * v_dim];
            for (t, &w) in scores_ref.iter().enumerate() {
                let v_head =
                    &v_strided[t * val_stride + head * v_dim..t * val_stride + (head + 1) * v_dim];
                axpy_f32(out_head, v_head, w);
            }
        }

        // Contiguous head-major cross-attention (as in decoder_step_inner).
        let mut out_head_major = vec![0.0f32; num_heads * v_dim];
        let mut scores_new = vec![0.0f32; t_enc];
        let head_key_stride = t_enc * qk_dim;
        let head_val_stride = t_enc * v_dim;
        for head in 0..num_heads {
            let q_head = &qv[head * qk_dim..(head + 1) * qk_dim];
            let k_base = head * head_key_stride;
            let k_head_all = &k_head_major[k_base..k_base + head_key_stride];
            for (t, k_frame) in k_head_all.chunks_exact(qk_dim).enumerate() {
                scores_new[t] = dot_f32(q_head, k_frame) * attn_scale;
            }
            softmax_inplace(&mut scores_new);
            let out_head = &mut out_head_major[head * v_dim..(head + 1) * v_dim];
            let v_base = head * head_val_stride;
            let v_head_all = &v_head_major[v_base..v_base + head_val_stride];
            for (&w, v_frame) in scores_new.iter().zip(v_head_all.chunks_exact(v_dim)) {
                axpy_f32(out_head, v_frame, w);
            }
        }

        for (i, (&a, &b)) in out_strided.iter().zip(out_head_major.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "bit mismatch at index {i}: strided={a}, head_major={b}"
            );
        }
    }

    #[test]
    fn cross_attention_head_batch_matches_single_beam_bit_exact() {
        let num_heads = 8usize;
        let t_enc = 37usize;
        let qk_dim = 48usize;
        let v_dim = 64usize;
        let attn_scale = 1.0 / (qk_dim as f32).sqrt();

        let mut k_head_major = vec![0i8; num_heads * t_enc * qk_dim];
        let mut k_scales_major = vec![0.0f32; num_heads * t_enc];
        let mut v_head_major = vec![0i8; num_heads * t_enc * v_dim];
        let mut v_scales_major = vec![0.0f32; num_heads * t_enc];
        for h in 0..num_heads {
            for t in 0..t_enc {
                let k_f32: Vec<f32> = (0..qk_dim)
                    .map(|i| (((h * t_enc + t) * qk_dim + i) as f32 * 0.073).cos() * 0.4)
                    .collect();
                let k_off = (h * t_enc + t) * qk_dim;
                k_scales_major[h * t_enc + t] =
                    quantize_symmetric_i8(&k_f32, &mut k_head_major[k_off..k_off + qk_dim]);

                let v_f32: Vec<f32> = (0..v_dim)
                    .map(|i| (((h * t_enc + t) * v_dim + i) as f32 * 0.051).sin() * 0.6)
                    .collect();
                let v_off = (h * t_enc + t) * v_dim;
                v_scales_major[h * t_enc + t] =
                    quantize_symmetric_i8(&v_f32, &mut v_head_major[v_off..v_off + v_dim]);
            }
        }

        for b_len in 1..=5 {
            let mut q_head_major = vec![0i8; num_heads * b_len * qk_dim];
            let mut q_scales_major = vec![0.0f32; num_heads * b_len];
            for h in 0..num_heads {
                for b in 0..b_len {
                    let q_f32: Vec<f32> = (0..qk_dim)
                        .map(|i| {
                            (((b * num_heads + h) * qk_dim + i) as f32 * 0.137 + 0.25).sin() * 0.5
                        })
                        .collect();
                    let q_off = (h * b_len + b) * qk_dim;
                    q_scales_major[h * b_len + b] =
                        quantize_symmetric_i8(&q_f32, &mut q_head_major[q_off..q_off + qk_dim]);
                }
            }

            let mut head_scores = vec![0.0f32; b_len * t_enc];
            let mut head_out = vec![0.0f32; b_len * v_dim];
            let mut ref_scores = vec![0.0f32; t_enc];
            let mut ref_out = vec![0.0f32; v_dim];

            for head in 0..num_heads {
                let q_head_beams =
                    &q_head_major[head * b_len * qk_dim..(head + 1) * b_len * qk_dim];
                let q_scales_beams = &q_scales_major[head * b_len..(head + 1) * b_len];
                let k_head_all = &k_head_major[head * t_enc * qk_dim..(head + 1) * t_enc * qk_dim];
                let k_scales_all = &k_scales_major[head * t_enc..(head + 1) * t_enc];
                let v_head_all = &v_head_major[head * t_enc * v_dim..(head + 1) * t_enc * v_dim];
                let v_scales_all = &v_scales_major[head * t_enc..(head + 1) * t_enc];

                run_cross_attention_head_batch(
                    b_len,
                    t_enc,
                    qk_dim,
                    v_dim,
                    attn_scale,
                    q_head_beams,
                    q_scales_beams,
                    k_head_all,
                    k_scales_all,
                    v_head_all,
                    v_scales_all,
                    &mut head_scores,
                    &mut head_out,
                );

                for b in 0..b_len {
                    let q_head = &q_head_beams[b * qk_dim..(b + 1) * qk_dim];
                    let q_scale_attn = q_scales_beams[b] * attn_scale;
                    for (t, (k_frame, &k_scale)) in k_head_all
                        .chunks_exact(qk_dim)
                        .zip(k_scales_all.iter())
                        .enumerate()
                    {
                        ref_scores[t] =
                            (dot_i8_i8(q_head, k_frame) as f32) * (q_scale_attn * k_scale);
                    }
                    softmax_inplace(&mut ref_scores);
                    ref_out.fill(0.0);
                    for ((&w, v_frame), &v_scale) in ref_scores
                        .iter()
                        .zip(v_head_all.chunks_exact(v_dim))
                        .zip(v_scales_all.iter())
                    {
                        axpy_f32_i8(&mut ref_out, v_frame, w * v_scale);
                    }
                    let got = &head_out[b * v_dim..(b + 1) * v_dim];
                    for (i, (&g, &r)) in got.iter().zip(ref_out.iter()).enumerate() {
                        assert_eq!(
                            g.to_bits(),
                            r.to_bits(),
                            "b_len={b_len} head={head} beam={b} idx={i}: got={g} ref={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn self_attention_4q_int8_matches_fake_quant8_f32_reference() {
        let num_heads = 8usize;
        let num_kv_heads = 2usize;
        let group_rep = num_heads / num_kv_heads;
        let qk_dim = 48usize;
        let v_dim = 64usize;
        let seq_len = 25usize;
        let k_stride = num_kv_heads * qk_dim;
        let v_stride = num_kv_heads * v_dim;
        let attn_scale = 1.0 / (qk_dim as f32).sqrt();

        let mut lcache = LayerBeamCache::default();
        lcache.ensure_sized(
            seq_len,
            num_kv_heads,
            num_heads * qk_dim,
            k_stride,
            v_stride,
            3,
        );

        let mut k_f32 = vec![0.0f32; seq_len * k_stride];
        let mut v_f32 = vec![0.0f32; seq_len * v_stride];
        for t in 0..seq_len {
            for kh in 0..num_kv_heads {
                let k_off = t * k_stride + kh * qk_dim;
                for i in 0..qk_dim {
                    k_f32[k_off + i] = ((t * 19 + kh * 7 + i) as f32 * 0.113).sin() * 0.8;
                }
                lcache.k_scales[t * num_kv_heads + kh] = quantize_symmetric_i8(
                    &k_f32[k_off..k_off + qk_dim],
                    &mut lcache.k[k_off..k_off + qk_dim],
                );
                fake_quant8(&mut k_f32[k_off..k_off + qk_dim]);

                let v_off = t * v_stride + kh * v_dim;
                for i in 0..v_dim {
                    v_f32[v_off + i] = ((t * 23 + kh * 11 + i) as f32 * 0.089).cos() * 0.9;
                }
                lcache.v_scales[t * num_kv_heads + kh] = quantize_symmetric_i8(
                    &v_f32[v_off..v_off + v_dim],
                    &mut lcache.v[v_off..v_off + v_dim],
                );
                fake_quant8(&mut v_f32[v_off..v_off + v_dim]);
            }
        }

        let mut q_f32: Vec<f32> = (0..num_heads * qk_dim)
            .map(|i| ((i as f32) * 0.173 + 0.4).sin() * 0.7)
            .collect();
        let mut q_i8 = vec![0i8; num_heads * qk_dim];
        let mut q_scales = vec![0.0f32; num_heads];
        for qh in 0..num_heads {
            let sl = &mut q_f32[qh * qk_dim..(qh + 1) * qk_dim];
            q_scales[qh] = quantize_symmetric_i8(sl, &mut q_i8[qh * qk_dim..(qh + 1) * qk_dim]);
            fake_quant8(sl);
        }

        let mut scores_4q = vec![0.0f32; 4 * seq_len];
        let mut out_4q = vec![0.0f32; num_heads * v_dim];
        let mut out_ref = vec![0.0f32; num_heads * v_dim];
        let mut scores_ref = vec![0.0f32; seq_len];

        for pos in [0usize, 1, 7, 24] {
            attend_self_causal(
                &lcache,
                &q_i8,
                &q_scales,
                num_heads,
                num_kv_heads,
                group_rep,
                qk_dim,
                v_dim,
                pos,
                attn_scale,
                &mut scores_4q,
                &mut out_4q,
            );

            // Reference fake_quant8 f32 attention.
            out_ref.fill(0.0);
            for qh in 0..num_heads {
                let kh = qh / group_rep;
                let qh_f = &q_f32[qh * qk_dim..(qh + 1) * qk_dim];
                for t in 0..=pos {
                    let kh_f = &k_f32[t * k_stride + kh * qk_dim..t * k_stride + (kh + 1) * qk_dim];
                    scores_ref[t] = dot_f32(qh_f, kh_f) * attn_scale;
                }
                softmax_inplace(&mut scores_ref[..=pos]);
                let oh = &mut out_ref[qh * v_dim..(qh + 1) * v_dim];
                for t in 0..=pos {
                    let vh_f = &v_f32[t * v_stride + kh * v_dim..t * v_stride + (kh + 1) * v_dim];
                    axpy_f32(oh, vh_f, scores_ref[t]);
                }
            }

            let max_diff = out_4q
                .iter()
                .zip(out_ref.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_diff < 1e-5,
                "pos={pos}: 4:1 GQA int8 vs fake_quant8 f32 max_diff={max_diff}"
            );
        }

        // Verify copy_prefix_from preserves int8 K/V and scales.
        let mut cloned = LayerBeamCache::default();
        cloned.ensure_sized(
            seq_len,
            num_kv_heads,
            num_heads * qk_dim,
            k_stride,
            v_stride,
            3,
        );
        cloned.copy_prefix_from(&lcache, 10, num_kv_heads, k_stride, v_stride);
        assert_eq!(cloned.k[..10 * k_stride], lcache.k[..10 * k_stride]);
        assert_eq!(
            cloned.k_scales[..10 * num_kv_heads],
            lcache.k_scales[..10 * num_kv_heads]
        );
        assert_eq!(cloned.v[..10 * v_stride], lcache.v[..10 * v_stride]);
        assert_eq!(
            cloned.v_scales[..10 * num_kv_heads],
            lcache.v_scales[..10 * num_kv_heads]
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn batched_decoder_step_matches_single_beam_bit_exact() {
        let model_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(std::path::Path::parent)
            .expect("crate lives under <repo>/crates/whistle-engine")
            .join("models/whistle.cact");
        if !model_path.is_file() {
            eprintln!("skipping: {} not present", model_path.display());
            return;
        }

        let model = CactModel::from_file(&model_path).expect("load whistle.cact");
        let h = &model.header;
        let t_enc = 37usize;
        let k_len = h.num_heads * t_enc * h.qk_head_dim;
        let v_len = h.num_heads * t_enc * h.v_head_dim;
        let scale_len = h.num_heads * t_enc;
        let cross = CrossAttentionCache {
            frames: t_enc,
            k: (0..h.num_layers)
                .map(|l| {
                    (0..k_len)
                        .map(|i| (i32::try_from((l * 997 + i) % 255).unwrap() - 127) as i8)
                        .collect()
                })
                .collect(),
            k_scales: (0..h.num_layers)
                .map(|l| {
                    (0..scale_len)
                        .map(|i| 0.002 + (((l * 31 + i) % 17) as f32) * 0.0005)
                        .collect()
                })
                .collect(),
            v: (0..h.num_layers)
                .map(|l| {
                    (0..v_len)
                        .map(|i| (i32::try_from((l * 613 + i) % 255).unwrap() - 127) as i8)
                        .collect()
                })
                .collect(),
            v_scales: (0..h.num_layers)
                .map(|l| {
                    (0..scale_len)
                        .map(|i| 0.002 + (((l * 29 + i) % 19) as f32) * 0.0004)
                        .collect()
                })
                .collect(),
        };

        // Token sequences per beam across 4 steps (exercises BOS, lang tag, 3-tap conv, and engrams).
        let beam_tokens: [[u32; 4]; 5] = [
            [1, 8192, 42, 137],
            [1, 8192, 99, 512],
            [1, 8193, 7, 1024],
            [1, 8192, 42, 2048],
            [1, 8194, 333, 4095],
        ];

        for depth in [8usize, 4usize] {
            let active_layers = active_layers_for_depth(depth);
            for b_len in 1..=5 {
                let mut ref_caches = vec![BeamCache::default(); b_len];
                let mut batch_caches = vec![BeamCache::default(); b_len];
                let mut ref_scratches: Vec<DecoderScratch> =
                    (0..b_len).map(|_| DecoderScratch::default()).collect();
                let mut batch_quants = vec![QuantizedActivation::default(); b_len];
                let mut batch_scratch = BatchedDecoderScratch::default();
                batch_scratch.ensure_sized(&model, b_len);

                for b in 0..b_len {
                    ref_caches[b].ensure_sized(&model);
                    batch_caches[b].ensure_sized(&model);
                    ref_scratches[b].ensure_sized(&model);
                }

                for pos in 0..4 {
                    for b in 0..b_len {
                        decoder_step_prepare_logits(
                            &model,
                            &active_layers,
                            &cross,
                            &mut ref_caches[b],
                            beam_tokens[b][pos],
                            pos,
                            &mut ref_scratches[b],
                        );
                    }

                    let mut targets: Vec<BeamStepTarget<'_>> = batch_caches
                        .iter_mut()
                        .zip(batch_quants.iter_mut())
                        .enumerate()
                        .map(|(b, (cache, out_quant))| BeamStepTarget {
                            cache,
                            token: beam_tokens[b][pos],
                            out_quant,
                        })
                        .collect();

                    decoder_step_batch_prepare_logits(
                        &model,
                        &active_layers,
                        &cross,
                        &mut targets,
                        pos,
                        &mut batch_scratch,
                    );

                    for b in 0..b_len {
                        assert_eq!(
                            batch_quants[b].q, ref_scratches[b].quant.q,
                            "depth={depth} b_len={b_len} pos={pos} beam={b} quant.q mismatch"
                        );
                        assert_eq!(
                            batch_quants[b].scales.len(),
                            ref_scratches[b].quant.scales.len()
                        );
                        for (gi, (&gs, &rs)) in batch_quants[b]
                            .scales
                            .iter()
                            .zip(ref_scratches[b].quant.scales.iter())
                            .enumerate()
                        {
                            assert_eq!(
                                gs.to_bits(),
                                rs.to_bits(),
                                "depth={depth} b_len={b_len} pos={pos} beam={b} scale[{gi}] mismatch"
                            );
                        }
                        for &l in &active_layers {
                            assert_eq!(
                                batch_caches[b].layers[l].k, ref_caches[b].layers[l].k,
                                "depth={depth} b_len={b_len} pos={pos} beam={b} layer={l} k mismatch"
                            );
                            assert_eq!(
                                batch_caches[b].layers[l].k_scales,
                                ref_caches[b].layers[l].k_scales,
                                "depth={depth} b_len={b_len} pos={pos} beam={b} layer={l} k_scales mismatch"
                            );
                            assert_eq!(
                                batch_caches[b].layers[l].v, ref_caches[b].layers[l].v,
                                "depth={depth} b_len={b_len} pos={pos} beam={b} layer={l} v mismatch"
                            );
                            assert_eq!(
                                batch_caches[b].layers[l].v_scales,
                                ref_caches[b].layers[l].v_scales,
                                "depth={depth} b_len={b_len} pos={pos} beam={b} layer={l} v_scales mismatch"
                            );
                        }
                    }
                }
            }
        }
    }
}
