//! Whistle autoregressive decoder (Laddered Simple Attention, GQA, `RoPE`, engrams, dynamic depth).

use crate::cact::{CactModel, TEXT_VOCAB_SIZE};
use crate::encoder::CrossAttentionCache;
use crate::kernels::{
    HadaMlpScratch, QuantizedActivation, axpy_f32, compute_rope_inv_freq, dot_f32, engram_hash_row,
    fake_quant8, fill_rope_trig, fma_slice_f32, hada_mlp, mhc_begin, mhc_finish, mul_sigmoid_slice,
    qmat_row_float, qmat_vec, qmat_vec_slice, qmat_vec_slice_serial, rope_inplace_with_trig,
    sigmoid, softmax_inplace, zc_rms_norm, zc_rms_norm_inplace,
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
    /// Cached post-RoPE, fake-quantized keys: `[max_seq_len, num_kv_heads * qk_head_dim]`.
    pub k: Vec<f32>,
    /// Cached fake-quantized values: `[max_seq_len, num_kv_heads * v_head_dim]`.
    pub v: Vec<f32>,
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
        q_stride: usize,
        k_stride: usize,
        v_stride: usize,
        qkv_taps: usize,
    ) {
        if self.k.len() != max_seq_len * k_stride {
            self.k.resize(max_seq_len * k_stride, 0.0);
        }
        if self.v.len() != max_seq_len * v_stride {
            self.v.resize(max_seq_len * v_stride, 0.0);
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

    fn copy_prefix_from(&mut self, src: &Self, steps: usize, k_stride: usize, v_stride: usize) {
        let k_len = steps * k_stride;
        let v_len = steps * v_stride;
        self.k[..k_len].copy_from_slice(&src.k[..k_len]);
        self.v[..v_len].copy_from_slice(&src.v[..v_len]);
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
            layer.ensure_sized(h.max_seq_len, q_stride, k_stride, v_stride, h.qkv_conv_taps);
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
            self.layers[l].copy_prefix_from(&src.layers[l], steps, k_stride, v_stride);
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
    pub qv: Vec<f32>,
    pub kv: Vec<f32>,
    pub vv: Vec<f32>,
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
        self.qv.resize(q_stride, 0.0);
        self.kv.resize(k_stride, 0.0);
        self.vv.resize(v_stride, 0.0);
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
    decoder_step_inner(
        model,
        active_layers,
        cross,
        cache,
        token,
        pos,
        logit_mode,
        ws,
        true,
    );
}

/// Single-threaded variant of [`decoder_step`] that executes the `lm_head` projection serially.
///
/// Used when multiple beams are evaluated in parallel across Rayon worker threads so each
/// beam avoids nested Rayon work-stealing overhead.
#[allow(clippy::too_many_arguments)]
pub(crate) fn decoder_step_serial(
    model: &CactModel,
    active_layers: &[usize],
    cross: &CrossAttentionCache,
    cache: &mut BeamCache,
    token: u32,
    pos: usize,
    logit_mode: LogitMode,
    ws: &mut DecoderScratch,
) {
    decoder_step_inner(
        model,
        active_layers,
        cross,
        cache,
        token,
        pos,
        logit_mode,
        ws,
        false,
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
    logit_mode: LogitMode,
    ws: &mut DecoderScratch,
    parallel_lm_head: bool,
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

    let min_scores = (pos + 1).max(t_enc);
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

            ws.quant.set(&ws.engram_embed, site.key_proj.group_size);
            qmat_vec(
                mmap,
                &site.key_proj,
                &ws.quant,
                &mut ws.engram_keys[site_idx],
            );
            qmat_vec(mmap, &site.value_proj, &ws.quant, &mut ws.engram_val_tmp);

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

        let mhc_step = mhc_begin(
            mmap,
            &model.decoder_mhc,
            l,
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
        ws.quant.set(&ws.h_norm, blk.q_proj.group_size);

        qmat_vec(mmap, &blk.q_proj, &ws.quant, &mut ws.raw_q);
        qmat_vec(mmap, &blk.k_proj, &ws.quant, &mut ws.raw_k);
        qmat_vec(mmap, &blk.v_proj, &ws.quant, &mut ws.raw_v);
        qmat_vec(mmap, &blk.gate_proj, &ws.quant, &mut ws.gate);

        let lcache = &mut cache.layers[l];
        let tap_slot = pos % qkv_taps;
        lcache.raw_q[tap_slot * q_stride..(tap_slot + 1) * q_stride].copy_from_slice(&ws.raw_q);
        lcache.raw_k[tap_slot * k_stride..(tap_slot + 1) * k_stride].copy_from_slice(&ws.raw_k);
        lcache.raw_v[tap_slot * v_stride..(tap_slot + 1) * v_stride].copy_from_slice(&ws.raw_v);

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
            fake_quant8(slice);
        }
        for kh in 0..num_kv_heads {
            let k_slice = &mut ws.kv[kh * qk_dim..(kh + 1) * qk_dim];
            zc_rms_norm_inplace(k_slice, &blk.k_norm);
            rope_inplace_with_trig(k_slice, &ws.rope_cos, &ws.rope_sin);
            fake_quant8(k_slice);

            let v_slice = &mut ws.vv[kh * v_dim..(kh + 1) * v_dim];
            fake_quant8(v_slice);
        }

        lcache.k[pos * k_stride..(pos + 1) * k_stride].copy_from_slice(&ws.kv);
        lcache.v[pos * v_stride..(pos + 1) * v_stride].copy_from_slice(&ws.vv);

        ws.attn_out.fill(0.0);
        for qh in 0..num_heads {
            let kh = qh / group_rep;
            let q_head = &ws.qv[qh * qk_dim..(qh + 1) * qk_dim];
            for t in 0..=pos {
                let k_head =
                    &lcache.k[t * k_stride + kh * qk_dim..t * k_stride + (kh + 1) * qk_dim];
                ws.scores[t] = dot_f32(q_head, k_head) * attn_scale;
            }
            softmax_inplace(&mut ws.scores[..=pos]);
            let out_head = &mut ws.attn_out[qh * v_dim..(qh + 1) * v_dim];
            for t in 0..=pos {
                let w = ws.scores[t];
                let v_head = &lcache.v[t * v_stride + kh * v_dim..t * v_stride + (kh + 1) * v_dim];
                axpy_f32(out_head, v_head, w);
            }
        }

        mul_sigmoid_slice(&mut ws.attn_out, &ws.gate);
        ws.quant.set(&ws.attn_out, blk.out_proj.group_size);
        qmat_vec(mmap, &blk.out_proj, &ws.quant, &mut ws.proj_out);
        zc_rms_norm_inplace(&mut ws.proj_out, &blk.post_norm);
        let self_gate = sigmoid(blk.attn_gate);
        axpy_f32(&mut ws.x, &ws.proj_out, self_gate);

        // 3c. Gated Cross-Attention (8q:8kv, qk=48, v=64, no RoPE).
        zc_rms_norm(&ws.x, &ca.cross_norm, &mut ws.h_norm);
        ws.quant.set(&ws.h_norm, ca.q_proj.group_size);
        qmat_vec(mmap, &ca.q_proj, &ws.quant, &mut ws.qv);
        qmat_vec(mmap, &ca.gate_proj, &ws.quant, &mut ws.gate);

        for head in 0..num_heads {
            let slice = &mut ws.qv[head * qk_dim..(head + 1) * qk_dim];
            zc_rms_norm_inplace(slice, &ca.cross_q_norm);
            fake_quant8(slice);
        }

        let cross_keys = &cross.k[l];
        let cross_vals = &cross.v[l];
        let head_key_stride = t_enc * qk_dim;
        let head_val_stride = t_enc * v_dim;

        ws.attn_out.fill(0.0);
        for head in 0..num_heads {
            let q_head = &ws.qv[head * qk_dim..(head + 1) * qk_dim];
            let k_base = head * head_key_stride;
            let k_head_all = &cross_keys[k_base..k_base + head_key_stride];
            for (t, k_frame) in k_head_all.chunks_exact(qk_dim).enumerate() {
                ws.scores[t] = dot_f32(q_head, k_frame) * attn_scale;
            }
            softmax_inplace(&mut ws.scores[..t_enc]);
            let out_head = &mut ws.attn_out[head * v_dim..(head + 1) * v_dim];
            let v_base = head * head_val_stride;
            let v_head_all = &cross_vals[v_base..v_base + head_val_stride];
            for (&w, v_frame) in ws.scores[..t_enc]
                .iter()
                .zip(v_head_all.chunks_exact(v_dim))
            {
                axpy_f32(out_head, v_frame, w);
            }
        }

        mul_sigmoid_slice(&mut ws.attn_out, &ws.gate);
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

    if logit_mode == LogitMode::None {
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

    match logit_mode {
        LogitMode::None => {}
        LogitMode::LanguageOnly => {
            let lang_count = h.vocab - TEXT_VOCAB_SIZE;
            if parallel_lm_head {
                qmat_vec_slice(
                    mmap,
                    &model.embedding,
                    TEXT_VOCAB_SIZE,
                    lang_count,
                    &ws.quant,
                    &mut ws.logits[..lang_count],
                );
            } else {
                qmat_vec_slice_serial(
                    mmap,
                    &model.embedding,
                    TEXT_VOCAB_SIZE,
                    lang_count,
                    &ws.quant,
                    &mut ws.logits[..lang_count],
                );
            }
        }
        LogitMode::TextOnly => {
            if parallel_lm_head {
                qmat_vec_slice(
                    mmap,
                    &model.embedding,
                    0,
                    TEXT_VOCAB_SIZE,
                    &ws.quant,
                    &mut ws.logits[..TEXT_VOCAB_SIZE],
                );
            } else {
                qmat_vec_slice_serial(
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
}
