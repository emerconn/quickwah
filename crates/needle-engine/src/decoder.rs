//! Cactus Needle 3 decoder-only Laddered Simple Attention Network forward pass.
//!
//! Supports:
//! - Batched prompt prefill via `cact_core::kernels::qmat_mat_serial` / `qmat_mat_slice_serial`.
//! - Single-token autoregressive greedy decode (with optional forced first token `<think>` = `6`
//!   and configurable stop tokens).
//! - Dynamic 20-layer intelligence ladder (`depth` in `2..=20`) with subnetwork `mHC` lane bias
//!   (`lane = sub_pos % 4` while reading weights at original layer `l`) and inactive engram skipping.
//! - Hybrid symmetric int8 KV cache (`sliding_window = 1024` on local layers, full causal on
//!   global layers `4, 9, 14, 19`).
//! - Padded Monarch Hadamard MLP (`768 -> 1024`, `32 × 32`) via `cact_core::hada_1024`.

use cact_core::hada_1024::{HadaMlp1024Scratch, hada_mlp_768_1024};
use cact_core::kernels::{
    MhcStep, QuantizedActivation, axpy_f32, compute_rope_inv_freq, engram_hash_row, fake_quant8,
    fill_rope_trig, fma_slice_f32, mhc_begin, mhc_finish, mul_sigmoid_slice, qmat_mat,
    qmat_mat_slice_serial, qmat_row_float, qmat_vec, qmat_vec_slice, rms_norm_unscaled,
    rope_inplace_with_trig, sigmoid, softmax_inplace, zc_rms_norm, zc_rms_norm_inplace,
};
use rayon::prelude::*;

use crate::kv_cache::{KvCache, axpy_f32_i8, dot_f32_i8};
use crate::model::{MAX_LAYERS, NeedleModel};
use crate::probe::ProbeAccumulator;
use crate::tokenizer::{STOP_TOKEN_IDS, THINK_OPEN_ID};
use crate::{NeedleError, Result};

/// Maximum batch width for `mHC` `qmat_mat_slice_serial` calls during prefill.
const PREFILL_MHC_BATCH: usize = 8;

/// Maximum tokens processed per prefill chunk, keeping [`PrefillScratch`] bounded to ~12 MiB
/// regardless of total prompt length.
const PREFILL_CHUNK_TOKENS: usize = 128;

/// Minimum attention window length to parallelize query heads across Rayon threads during prefill.
const PARALLEL_ATTN_WINDOW_THRESHOLD: usize = 128;

/// Configuration for greedy autoregressive generation.
#[derive(Debug, Clone)]
pub struct GenerateOptions {
    /// Active ladder depth (`2..=num_layers`, default `20`).
    pub depth: usize,
    /// Maximum number of new tokens to generate (including `forced_first_token`).
    pub max_new_tokens: usize,
    /// Optional forced first generated token (default `Some(6)` = `<think>`).
    pub forced_first_token: Option<u32>,
    /// Token IDs that terminate generation when emitted (default `[1, 5]` = `</s>`, `<|im_end|>`).
    pub stop_tokens: Vec<u32>,
    /// Optional maximum number of tokens allowed inside `<think>...</think>` before forcing `</think>`
    /// (default `None` = unlimited, preserving exact greedy parity).
    pub max_think_tokens: Option<usize>,
    /// Repetition penalty (`> 1.0`) applied to recently generated unconstrained tokens
    /// (inside `<think>...</think>` and plain-text replies, never penalizing control/stop tokens)
    /// (default `1.0` = disabled, preserving exact greedy parity).
    pub think_repetition_penalty: f32,
    /// When `true` and a [`crate::TokenGrammarMask`] is active, forces `<tool_call>` immediately
    /// after `</think>` and terminates immediately upon `</tool_call>` so tool-calling turns never
    /// drift into unconstrained plain-text repetition loops (default `false`, preserving exact
    /// greedy parity). Refusals remain supported via `<tool_call>[]</tool_call>`.
    pub force_tool_call_after_think: bool,
}

impl Default for GenerateOptions {
    fn default() -> Self {
        Self {
            depth: MAX_LAYERS,
            max_new_tokens: 256,
            forced_first_token: Some(THINK_OPEN_ID),
            stop_tokens: STOP_TOKEN_IDS.to_vec(),
            max_think_tokens: None,
            think_repetition_penalty: 1.0,
            force_tool_call_after_think: false,
        }
    }
}

/// Result of greedy autoregressive generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenerateOutput {
    /// Generated token IDs (excluding any terminating stop token).
    pub tokens: Vec<u32>,
    /// The stop token that terminated generation, if generation stopped before `max_new_tokens`.
    pub stop_token: Option<u32>,
}

/// Reusable scratch buffers for batched prompt prefill.
#[derive(Debug, Default)]
struct PrefillScratch {
    streams: Vec<f32>,
    u: Vec<f32>,
    x: Vec<f32>,
    nx: Vec<f32>,
    h_norm: Vec<f32>,
    raw_q: Vec<f32>,
    raw_k: Vec<f32>,
    raw_v: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    acts: Vec<QuantizedActivation>,
    mhc_steps: Vec<MhcStep>,
    engram_keys: Vec<Vec<f32>>,
    engram_vals_raw: Vec<f32>,
    engram_vals_tapped: Vec<Vec<f32>>,
}

impl PrefillScratch {
    fn ensure_sized(&mut self, model: &NeedleModel, t_len: usize) {
        let h = model.header();
        let d_model = h.d_model;
        let lanes = h.mhc_lanes;
        let q_stride = h.num_heads * h.qk_head_dim;
        let k_stride = h.num_kv_heads * h.qk_head_dim;
        let v_stride = h.num_kv_heads * h.v_head_dim;
        let num_engrams = model.archive().engrams.len();
        self.streams.resize(t_len * lanes * d_model, 0.0);
        self.u.resize(t_len * d_model, 0.0);
        self.x.resize(t_len * d_model, 0.0);
        self.nx.resize(lanes * d_model, 0.0);
        self.h_norm.resize(d_model, 0.0);
        self.raw_q.resize(t_len * q_stride, 0.0);
        self.raw_k.resize(t_len * k_stride, 0.0);
        self.raw_v.resize(t_len * v_stride, 0.0);
        self.gate.resize(t_len * d_model, 0.0);
        self.attn_out.resize(t_len * d_model, 0.0);
        self.proj_out.resize(t_len * d_model, 0.0);
        if self.acts.len() < t_len {
            self.acts.resize_with(t_len, QuantizedActivation::default);
        }
        self.mhc_steps.resize(
            t_len,
            MhcStep {
                h_pre: [0.0; 4],
                h_post: [0.0; 4],
                h_res: [[0.0; 4]; 4],
            },
        );
        self.engram_vals_raw.resize(t_len * d_model, 0.0);
        if self.engram_keys.len() != num_engrams {
            self.engram_keys.resize_with(num_engrams, Vec::new);
        }
        if self.engram_vals_tapped.len() != num_engrams {
            self.engram_vals_tapped.resize_with(num_engrams, Vec::new);
        }
    }
}

/// Reusable scratch buffers for zero-allocation steady-state Needle 3 decoding and prefill.
#[derive(Debug, Default)]
pub struct DecoderWorkspace {
    stream: Vec<f32>,
    nx: Vec<f32>,
    u: Vec<f32>,
    x: Vec<f32>,
    h_norm: Vec<f32>,
    raw_q: Vec<f32>,
    raw_k: Vec<f32>,
    raw_v: Vec<f32>,
    qv: Vec<f32>,
    kv: Vec<f32>,
    vv: Vec<f32>,
    gate: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    mlp_out: Vec<f32>,
    scores: Vec<f32>,
    engram_embed: Vec<f32>,
    engram_keys: Vec<Vec<f32>>,
    engram_vals_tapped: Vec<Vec<f32>>,
    engram_val_tmp: Vec<f32>,
    logits: Vec<f32>,
    out_vocab: usize,
    quant: QuantizedActivation,
    hada_scratch: HadaMlp1024Scratch,
    rope_inv_freq: Vec<f64>,
    rope_cos: Vec<f64>,
    rope_sin: Vec<f64>,
    prefill: PrefillScratch,
}

impl DecoderWorkspace {
    /// Pre-sizes all single-step scratch buffers for `model`.
    pub fn ensure_sized(&mut self, model: &NeedleModel) {
        let h = model.header();
        let d_model = h.d_model;
        let q_stride = h.num_heads * h.qk_head_dim;
        let k_stride = h.num_kv_heads * h.qk_head_dim;
        let v_stride = h.num_kv_heads * h.v_head_dim;
        let num_engrams = model.archive().engrams.len();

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

        if self.engram_keys.len() != num_engrams {
            self.engram_keys
                .resize_with(num_engrams, || vec![0.0; d_model]);
        }
        for k in &mut self.engram_keys {
            k.resize(d_model, 0.0);
        }
        if self.engram_vals_tapped.len() != num_engrams {
            self.engram_vals_tapped
                .resize_with(num_engrams, || vec![0.0; d_model]);
        }
        for v in &mut self.engram_vals_tapped {
            v.resize(d_model, 0.0);
        }

        let out_vocab = model.out_vocab();
        self.out_vocab = out_vocab;
        if self.logits.len() < out_vocab {
            self.logits.resize(out_vocab, 0.0);
        }

        let half_qk = h.qk_head_dim / 2;
        if self.rope_inv_freq.len() != half_qk {
            self.rope_inv_freq = compute_rope_inv_freq(h.qk_head_dim, h.rope_theta);
        }
        self.rope_cos.resize(half_qk, 0.0);
        self.rope_sin.resize(half_qk, 0.0);
    }

    /// Returns the most recently computed output logits (`[out_vocab]`).
    #[inline]
    #[must_use]
    pub fn logits(&self) -> &[f32] {
        &self.logits[..self.out_vocab]
    }
}

/// Returns the token ID with the largest logit (ties broken to the lowest ID).
#[inline]
#[must_use]
pub fn argmax(logits: &[f32]) -> u32 {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_idx as u32
}

/// Runs a single autoregressive decoder step for `token` at `pos = cache.seq_len()`.
///
/// Updates `cache` in-place. When `compute_logits` is `true`, computes the `out_vocab`-way
/// output logits into `ws.logits()` and returns `Ok(Some(ws.logits()))`.
pub fn decode_step<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    token: u32,
    compute_logits: bool,
    ws: &'ws mut DecoderWorkspace,
) -> Result<Option<&'ws [f32]>> {
    decode_step_inner(model, active_layers, cache, token, compute_logits, None, ws)
}

/// Runs a single autoregressive decoder step for `token`, optionally updating a streaming
/// [`ProbeAccumulator`] inline with zero extra forward passes.
pub fn decode_step_with_probe<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    token: u32,
    compute_logits: bool,
    probe_acc: Option<&mut ProbeAccumulator>,
    ws: &'ws mut DecoderWorkspace,
) -> Result<Option<&'ws [f32]>> {
    decode_step_inner(
        model,
        active_layers,
        cache,
        token,
        compute_logits,
        probe_acc,
        ws,
    )
}

#[allow(clippy::too_many_lines)]
fn decode_step_inner<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    token: u32,
    compute_logits: bool,
    mut probe_acc: Option<&mut ProbeAccumulator>,
    ws: &'ws mut DecoderWorkspace,
) -> Result<Option<&'ws [f32]>> {
    let archive = model.archive();
    let mmap = model.raw_bytes();
    let h = model.header();

    if (token as usize) >= h.vocab {
        return Err(NeedleError::InvalidTokenId {
            token,
            vocab_size: h.vocab,
        });
    }
    let pos = cache.seq_len;
    if pos >= cache.max_seq_len() {
        return Err(NeedleError::ContextLengthExceeded {
            requested: pos + 1,
            max_seq_len: cache.max_seq_len(),
        });
    }

    ws.ensure_sized(model);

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
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();

    cache.tokens.push(token);
    cache.seq_len = pos + 1;

    if ws.scores.len() < pos + 1 {
        ws.scores.resize(pos + 1, 0.0);
    }

    fill_rope_trig(pos, &ws.rope_inv_freq, &mut ws.rope_cos, &mut ws.rope_sin);

    // 1. Input embedding scaled by sqrt(d_model), broadcast across all 4 mHC lanes.
    qmat_row_float(mmap, &archive.embedding, token as usize, &mut ws.x);
    let emb_scale = (d_model as f32).sqrt();
    for v in &mut ws.x {
        *v *= emb_scale;
    }
    for lane in 0..lanes {
        ws.stream[lane * d_model..(lane + 1) * d_model].copy_from_slice(&ws.x);
    }
    if let Some(acc) = probe_acc.as_deref_mut() {
        acc.update_row(0, &ws.x);
    }

    // 2. Engram pre-computation for active engram sites only.
    if !archive.engrams.is_empty() && h.num_engram_orders > 0 {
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

        for (site_idx, site) in archive.engrams.iter().enumerate() {
            if !active_layers.contains(&site.layer) {
                continue;
            }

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

            for chunk in ws.engram_val_tmp.chunks_exact_mut(32) {
                fake_quant8(chunk);
            }

            let site_cache = &mut cache.engrams[site_idx];
            let ring_len = site_cache.ring_len;
            let ring_slot = pos % ring_len;
            site_cache.val_ring[ring_slot * d_model..(ring_slot + 1) * d_model]
                .copy_from_slice(&ws.engram_val_tmp);

            let tapped = &mut ws.engram_vals_tapped[site_idx];
            tapped.fill(0.0);
            for p in 0..eng_taps {
                let lag = p * eng_dilation;
                if pos < lag {
                    break;
                }
                let src_slot = (pos - lag) % ring_len;
                let src = &site_cache.val_ring[src_slot * d_model..(src_slot + 1) * d_model];
                let tap = &site.taps[p * d_model..(p + 1) * d_model];
                fma_slice_f32(tapped, src, tap);
            }
        }
    }

    // 3. Active decoder blocks (weights indexed by original layer `l`, mHC lane by `sub_pos % 4`).
    let inv_sqrt_d = 1.0 / (d_model as f64).sqrt();
    let d_model_f64 = d_model as f64;

    for (sub_pos, &l) in active_layers.iter().enumerate() {
        let blk = &archive.decoder_blocks[l];

        let mhc_step = mhc_begin(
            mmap,
            &archive.decoder_mhc,
            l,
            sub_pos,
            &ws.stream,
            d_model,
            &mut ws.nx,
            &mut ws.quant,
            &mut ws.u,
        );
        ws.x.copy_from_slice(&ws.u);

        // 3a. Engram injection if layer `l` is an engram site.
        if let Some(site_idx) = model.engram_site_for_layer(l) {
            let key = &ws.engram_keys[site_idx];
            let val_tapped = &ws.engram_vals_tapped[site_idx];
            let alpha = engram_gate_alpha(&ws.u, key, d_model_f64, inv_sqrt_d);
            axpy_f32(&mut ws.x, val_tapped, alpha);
        }

        // 3b. Causal GQA Self-Attention (12q:2kv, qk=48, v=64, 3-tap causal conv, hybrid int8 KV).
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
        }

        // Quantizes each K head (48) and V head (64) symmetrically to int8 + f32 scale.
        lcache.write_kv(pos, &ws.kv, &ws.vv);

        let win_range = lcache.window_range(pos);
        let win_start = *win_range.start();
        let win_len = pos - win_start + 1;

        ws.attn_out.fill(0.0);
        for qh in 0..num_heads {
            let kh = qh / group_rep;
            let q_head = &ws.qv[qh * qk_dim..(qh + 1) * qk_dim];
            for (idx, t) in win_range.clone().enumerate() {
                let slot = lcache.slot_for(t);
                let (k_q, k_scale) = lcache.k_head(slot, kh);
                ws.scores[idx] = dot_f32_i8(q_head, k_q, k_scale) * attn_scale;
            }
            softmax_inplace(&mut ws.scores[..win_len]);
            let out_head = &mut ws.attn_out[qh * v_dim..(qh + 1) * v_dim];
            for (idx, t) in win_range.clone().enumerate() {
                let slot = lcache.slot_for(t);
                let (v_q, v_scale) = lcache.v_head(slot, kh);
                axpy_f32_i8(out_head, v_q, ws.scores[idx] * v_scale);
            }
        }

        mul_sigmoid_slice(&mut ws.attn_out, &ws.gate);
        ws.quant.set(&ws.attn_out, blk.out_proj.group_size);
        qmat_vec(mmap, &blk.out_proj, &ws.quant, &mut ws.proj_out);
        zc_rms_norm_inplace(&mut ws.proj_out, &blk.post_norm);
        axpy_f32(&mut ws.x, &ws.proj_out, sigmoid(blk.attn_gate));

        // 3c. Monarch Hadamard MLP (768 -> 1024 -> 768).
        zc_rms_norm(&ws.x, &blk.pre_hada, &mut ws.h_norm);
        hada_mlp_768_1024(
            &ws.h_norm,
            &blk.hada,
            &archive.hada_p1,
            &archive.hada_p2,
            &mut ws.hada_scratch,
            &mut ws.mlp_out,
        );
        for (xv, &mv) in ws.x.iter_mut().zip(ws.mlp_out.iter()) {
            *xv += mv;
        }

        // 3d. mHC residual finish.
        mhc_finish(&mut ws.stream, &ws.x, &ws.u, &mhc_step, d_model);
        if let Some(acc) = probe_acc.as_deref_mut() {
            lane_mean(&ws.stream, lanes, d_model, &mut ws.h_norm);
            acc.update_row(l + 1, &ws.h_norm);
        }
    }

    if !compute_logits {
        return Ok(None);
    }

    // 4. Stack exit: mean across 4 lanes -> ZCRMSNorm(final_norm) -> fake-quant -> tied embedding head.
    let out_vocab = model.out_vocab();
    stack_exit_logits(
        model,
        &ws.stream,
        &mut ws.x,
        &mut ws.quant,
        &mut ws.logits[..out_vocab],
    );
    Ok(Some(&ws.logits[..out_vocab]))
}

/// Runs batched prompt prefill for `tokens` starting at `cache.seq_len()`, updating `cache`
/// in-place and returning final-position `out_vocab`-way logits.
pub fn prefill<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    tokens: &[u32],
    ws: &'ws mut DecoderWorkspace,
) -> Result<&'ws [f32]> {
    prefill_inner(model, active_layers, cache, tokens, true, ws)?.ok_or(NeedleError::EmptyPrompt)
}

/// Runs batched prompt prefill for `tokens` starting at `cache.seq_len()`, optionally skipping
/// the final-position `lm_head` projection (e.g., when a forced `<think>` token immediately follows).
pub fn prefill_inner<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    tokens: &[u32],
    compute_logits: bool,
    ws: &'ws mut DecoderWorkspace,
) -> Result<Option<&'ws [f32]>> {
    prefill_inner_with_probe(
        model,
        active_layers,
        cache,
        tokens,
        compute_logits,
        None,
        ws,
    )
}

/// Runs chunked, Rayon-parallel prompt prefill for `tokens` starting at `cache.seq_len()`,
/// optionally streaming per-token residual cells into `probe_acc` in constant `O(1)` memory.
pub(crate) fn prefill_inner_with_probe<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    tokens: &[u32],
    compute_logits: bool,
    mut probe_acc: Option<&mut ProbeAccumulator>,
    ws: &'ws mut DecoderWorkspace,
) -> Result<Option<&'ws [f32]>> {
    if tokens.is_empty() {
        return Err(NeedleError::EmptyPrompt);
    }
    let h = model.header();
    let end_pos = cache.seq_len + tokens.len();
    if end_pos > cache.max_seq_len() {
        return Err(NeedleError::ContextLengthExceeded {
            requested: end_pos,
            max_seq_len: cache.max_seq_len(),
        });
    }
    for &tok in tokens {
        if (tok as usize) >= h.vocab {
            return Err(NeedleError::InvalidTokenId {
                token: tok,
                vocab_size: h.vocab,
            });
        }
    }

    let mut offset = 0usize;
    while offset + PREFILL_CHUNK_TOKENS < tokens.len() {
        let chunk = &tokens[offset..offset + PREFILL_CHUNK_TOKENS];
        prefill_chunk(
            model,
            active_layers,
            cache,
            chunk,
            false,
            probe_acc.as_deref_mut(),
            ws,
        )?;
        offset += PREFILL_CHUNK_TOKENS;
    }

    let last_chunk = &tokens[offset..];
    prefill_chunk(
        model,
        active_layers,
        cache,
        last_chunk,
        compute_logits,
        probe_acc,
        ws,
    )
}

#[allow(clippy::too_many_lines)]
fn prefill_chunk<'ws>(
    model: &NeedleModel,
    active_layers: &[usize],
    cache: &mut KvCache,
    tokens: &[u32],
    compute_logits: bool,
    mut probe_acc: Option<&mut ProbeAccumulator>,
    ws: &'ws mut DecoderWorkspace,
) -> Result<Option<&'ws [f32]>> {
    if tokens.is_empty() {
        return Err(NeedleError::EmptyPrompt);
    }
    if tokens.len() == 1 {
        return decode_step_inner(
            model,
            active_layers,
            cache,
            tokens[0],
            compute_logits,
            probe_acc,
            ws,
        );
    }

    let archive = model.archive();
    let mmap = model.raw_bytes();
    let h = model.header();
    let t_len = tokens.len();
    let start_pos = cache.seq_len;
    let end_pos = start_pos + t_len;

    ws.ensure_sized(model);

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
    let qkv_taps = h.qkv_conv_taps;
    let attn_scale = 1.0 / (qk_dim as f32).sqrt();

    cache.tokens.extend_from_slice(tokens);
    cache.seq_len = end_pos;

    if ws.scores.len() < end_pos {
        ws.scores.resize(end_pos, 0.0);
    }

    ws.prefill.ensure_sized(model, t_len);

    // 1. Token embeddings scaled by sqrt(d_model), broadcast across all 4 mHC lanes.
    let emb_scale = (d_model as f32).sqrt();
    for (ti, &tok) in tokens.iter().enumerate() {
        qmat_row_float(mmap, &archive.embedding, tok as usize, &mut ws.x);
        for v in &mut ws.x {
            *v *= emb_scale;
        }
        let s_base = ti * stream_dim;
        for lane in 0..lanes {
            ws.prefill.streams[s_base + lane * d_model..s_base + (lane + 1) * d_model]
                .copy_from_slice(&ws.x);
        }
        if let Some(acc) = probe_acc.as_deref_mut() {
            acc.update_row(0, &ws.x);
        }
    }

    // 2. Batched engram pre-computation for active engram sites only.
    if !archive.engrams.is_empty() && h.num_engram_orders > 0 {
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

        for (site_idx, site) in archive.engrams.iter().enumerate() {
            if !active_layers.contains(&site.layer) {
                continue;
            }

            ws.prefill.engram_keys[site_idx].resize(t_len * d_model, 0.0);
            ws.prefill.engram_vals_tapped[site_idx].resize(t_len * d_model, 0.0);

            for ti in 0..t_len {
                let pos = start_pos + ti;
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
                ws.prefill.acts[ti].set(&ws.engram_embed, site.key_proj.group_size);
            }

            qmat_mat(
                mmap,
                &site.key_proj,
                &ws.prefill.acts[..t_len],
                &mut ws.prefill.engram_keys[site_idx],
            );
            qmat_mat(
                mmap,
                &site.value_proj,
                &ws.prefill.acts[..t_len],
                &mut ws.prefill.engram_vals_raw[..t_len * d_model],
            );

            let site_cache = &mut cache.engrams[site_idx];
            let ring_len = site_cache.ring_len;
            let tapped_all = &mut ws.prefill.engram_vals_tapped[site_idx];

            for ti in 0..t_len {
                let pos = start_pos + ti;
                let val_slice = &mut ws.prefill.engram_vals_raw[ti * d_model..(ti + 1) * d_model];
                for chunk in val_slice.chunks_exact_mut(32) {
                    fake_quant8(chunk);
                }

                let ring_slot = pos % ring_len;
                site_cache.val_ring[ring_slot * d_model..(ring_slot + 1) * d_model]
                    .copy_from_slice(val_slice);

                let tapped = &mut tapped_all[ti * d_model..(ti + 1) * d_model];
                tapped.fill(0.0);
                for p in 0..eng_taps {
                    let lag = p * eng_dilation;
                    if pos < lag {
                        break;
                    }
                    let src_slot = (pos - lag) % ring_len;
                    let src = &site_cache.val_ring[src_slot * d_model..(src_slot + 1) * d_model];
                    let tap = &site.taps[p * d_model..(p + 1) * d_model];
                    fma_slice_f32(tapped, src, tap);
                }
            }
        }
    }

    // 3. Active decoder blocks.
    let inv_sqrt_d = 1.0 / (d_model as f64).sqrt();
    let d_model_f64 = d_model as f64;

    for (sub_pos, &l) in active_layers.iter().enumerate() {
        let blk = &archive.decoder_blocks[l];
        let mhc = &archive.decoder_mhc;

        // 3a. Batched mHC begin (lane bias from `sub_pos % 4`, weights from original layer `l`).
        for ti in 0..t_len {
            let s = &ws.prefill.streams[ti * stream_dim..(ti + 1) * stream_dim];
            rms_norm_unscaled(s, &mut ws.prefill.nx);
            ws.prefill.acts[ti].set(&ws.prefill.nx, mhc.phi_pre.group_size);
        }
        batched_mhc_begin(
            mmap,
            mhc,
            l,
            sub_pos,
            &ws.prefill.streams[..t_len * stream_dim],
            &ws.prefill.acts[..t_len],
            d_model,
            &mut ws.prefill.u[..t_len * d_model],
            &mut ws.prefill.mhc_steps[..t_len],
        );
        ws.prefill.x[..t_len * d_model].copy_from_slice(&ws.prefill.u[..t_len * d_model]);

        // 3b. Engram injection if layer `l` is an engram site.
        if let Some(site_idx) = model.engram_site_for_layer(l) {
            let keys_all = &ws.prefill.engram_keys[site_idx];
            let vals_all = &ws.prefill.engram_vals_tapped[site_idx];
            for ti in 0..t_len {
                let u_t = &ws.prefill.u[ti * d_model..(ti + 1) * d_model];
                let k_t = &keys_all[ti * d_model..(ti + 1) * d_model];
                let v_t = &vals_all[ti * d_model..(ti + 1) * d_model];
                let alpha = engram_gate_alpha(u_t, k_t, d_model_f64, inv_sqrt_d);
                let x_t = &mut ws.prefill.x[ti * d_model..(ti + 1) * d_model];
                axpy_f32(x_t, v_t, alpha);
            }
        }

        // 3c. Batched Q, K, V, gate projections via Rayon-parallel qmat_mat.
        for ti in 0..t_len {
            let x_t = &ws.prefill.x[ti * d_model..(ti + 1) * d_model];
            zc_rms_norm(x_t, &blk.norm_in, &mut ws.prefill.h_norm);
            ws.prefill.acts[ti].set(&ws.prefill.h_norm, blk.q_proj.group_size);
        }
        qmat_mat(
            mmap,
            &blk.q_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.raw_q[..t_len * q_stride],
        );
        qmat_mat(
            mmap,
            &blk.k_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.raw_k[..t_len * k_stride],
        );
        qmat_mat(
            mmap,
            &blk.v_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.raw_v[..t_len * v_stride],
        );
        qmat_mat(
            mmap,
            &blk.gate_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.gate[..t_len * d_model],
        );

        // 3d. Per-token causal conv, norm, RoPE, int8 KV write, causal GQA attention, gate multiply.
        // Writing each token's K/V right before its own attention guarantees sliding-window ring
        // buffers never overwrite unread keys even if `start_pos + t_len > sliding_window`.
        let lcache = &mut cache.layers[l];
        for ti in 0..t_len {
            let pos = start_pos + ti;
            let tap_slot = pos % qkv_taps;
            lcache.raw_q[tap_slot * q_stride..(tap_slot + 1) * q_stride]
                .copy_from_slice(&ws.prefill.raw_q[ti * q_stride..(ti + 1) * q_stride]);
            lcache.raw_k[tap_slot * k_stride..(tap_slot + 1) * k_stride]
                .copy_from_slice(&ws.prefill.raw_k[ti * k_stride..(ti + 1) * k_stride]);
            lcache.raw_v[tap_slot * v_stride..(tap_slot + 1) * v_stride]
                .copy_from_slice(&ws.prefill.raw_v[ti * v_stride..(ti + 1) * v_stride]);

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

            fill_rope_trig(pos, &ws.rope_inv_freq, &mut ws.rope_cos, &mut ws.rope_sin);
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
            }

            lcache.write_kv(pos, &ws.kv, &ws.vv);

            let win_range = lcache.window_range(pos);
            let win_start = *win_range.start();
            let win_len = pos - win_start + 1;

            let attn_out_t = &mut ws.prefill.attn_out[ti * d_model..(ti + 1) * d_model];
            attn_out_t.fill(0.0);
            if win_len >= PARALLEL_ATTN_WINDOW_THRESHOLD && rayon::current_num_threads() > 1 {
                let qv = &ws.qv;
                let lcache_ref: &crate::kv_cache::LayerKvCache = lcache;
                attn_out_t.par_chunks_mut(v_dim).enumerate().for_each_init(
                    || vec![0.0f32; win_len],
                    |scores, (qh, out_head)| {
                        let kh = qh / group_rep;
                        let q_head = &qv[qh * qk_dim..(qh + 1) * qk_dim];
                        for (idx, t) in win_range.clone().enumerate() {
                            let slot = lcache_ref.slot_for(t);
                            let (k_q, k_scale) = lcache_ref.k_head(slot, kh);
                            scores[idx] = dot_f32_i8(q_head, k_q, k_scale) * attn_scale;
                        }
                        softmax_inplace(&mut scores[..win_len]);
                        for (idx, t) in win_range.clone().enumerate() {
                            let slot = lcache_ref.slot_for(t);
                            let (v_q, v_scale) = lcache_ref.v_head(slot, kh);
                            axpy_f32_i8(out_head, v_q, scores[idx] * v_scale);
                        }
                    },
                );
            } else {
                for qh in 0..num_heads {
                    let kh = qh / group_rep;
                    let q_head = &ws.qv[qh * qk_dim..(qh + 1) * qk_dim];
                    for (idx, t) in win_range.clone().enumerate() {
                        let slot = lcache.slot_for(t);
                        let (k_q, k_scale) = lcache.k_head(slot, kh);
                        ws.scores[idx] = dot_f32_i8(q_head, k_q, k_scale) * attn_scale;
                    }
                    softmax_inplace(&mut ws.scores[..win_len]);
                    let out_head = &mut attn_out_t[qh * v_dim..(qh + 1) * v_dim];
                    for (idx, t) in win_range.clone().enumerate() {
                        let slot = lcache.slot_for(t);
                        let (v_q, v_scale) = lcache.v_head(slot, kh);
                        axpy_f32_i8(out_head, v_q, ws.scores[idx] * v_scale);
                    }
                }
            }

            let gate_t = &ws.prefill.gate[ti * d_model..(ti + 1) * d_model];
            mul_sigmoid_slice(attn_out_t, gate_t);
            ws.prefill.acts[ti].set(attn_out_t, blk.out_proj.group_size);
        }

        // 3e. Batched out_proj, post_norm + attn_gate residual, Hadamard MLP, mHC finish.
        qmat_mat(
            mmap,
            &blk.out_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.proj_out[..t_len * d_model],
        );

        let self_gate = sigmoid(blk.attn_gate);
        if t_len >= 8 && rayon::current_num_threads() > 1 {
            ws.prefill.proj_out[..t_len * d_model]
                .par_chunks_mut(d_model)
                .zip(ws.prefill.x[..t_len * d_model].par_chunks_mut(d_model))
                .zip(ws.prefill.u[..t_len * d_model].par_chunks(d_model))
                .zip(ws.prefill.streams[..t_len * stream_dim].par_chunks_mut(stream_dim))
                .zip(ws.prefill.mhc_steps[..t_len].par_iter())
                .for_each_init(
                    || {
                        (
                            HadaMlp1024Scratch::default(),
                            vec![0.0f32; d_model],
                            vec![0.0f32; d_model],
                        )
                    },
                    |(hada_scratch, h_norm, mlp_out),
                     ((((proj_t, x_t), u_t), stream_t), mhc_step)| {
                        zc_rms_norm_inplace(proj_t, &blk.post_norm);
                        axpy_f32(x_t, proj_t, self_gate);

                        zc_rms_norm(x_t, &blk.pre_hada, h_norm);
                        hada_mlp_768_1024(
                            h_norm,
                            &blk.hada,
                            &archive.hada_p1,
                            &archive.hada_p2,
                            hada_scratch,
                            mlp_out,
                        );
                        for (xv, &mv) in x_t.iter_mut().zip(mlp_out.iter()) {
                            *xv += mv;
                        }

                        mhc_finish(stream_t, x_t, u_t, mhc_step, d_model);
                    },
                );
        } else {
            for ti in 0..t_len {
                let proj_t = &mut ws.prefill.proj_out[ti * d_model..(ti + 1) * d_model];
                zc_rms_norm_inplace(proj_t, &blk.post_norm);

                let x_t = &mut ws.prefill.x[ti * d_model..(ti + 1) * d_model];
                axpy_f32(x_t, proj_t, self_gate);

                zc_rms_norm(x_t, &blk.pre_hada, &mut ws.prefill.h_norm);
                hada_mlp_768_1024(
                    &ws.prefill.h_norm,
                    &blk.hada,
                    &archive.hada_p1,
                    &archive.hada_p2,
                    &mut ws.hada_scratch,
                    &mut ws.mlp_out,
                );
                for (xv, &mv) in x_t.iter_mut().zip(ws.mlp_out.iter()) {
                    *xv += mv;
                }

                let u_t = &ws.prefill.u[ti * d_model..(ti + 1) * d_model];
                let stream_t = &mut ws.prefill.streams[ti * stream_dim..(ti + 1) * stream_dim];
                mhc_finish(stream_t, x_t, u_t, &ws.prefill.mhc_steps[ti], d_model);
            }
        }
        if let Some(acc) = probe_acc.as_deref_mut() {
            for ti in 0..t_len {
                let stream_t = &ws.prefill.streams[ti * stream_dim..(ti + 1) * stream_dim];
                lane_mean(stream_t, lanes, d_model, &mut ws.h_norm);
                acc.update_row(l + 1, &ws.h_norm);
            }
        }
    }

    if !compute_logits {
        return Ok(None);
    }

    // 4. Stack exit for the final prompt position `t_len - 1`.
    let last_stream = &ws.prefill.streams[(t_len - 1) * stream_dim..t_len * stream_dim];
    let out_vocab = model.out_vocab();
    stack_exit_logits(
        model,
        last_stream,
        &mut ws.x,
        &mut ws.quant,
        &mut ws.logits[..out_vocab],
    );
    Ok(Some(&ws.logits[..out_vocab]))
}

/// Runs batched prompt prefill followed by single-token greedy decoding using `cache` and `ws`.
///
/// Appends `prompt_tokens` starting at `cache.seq_len()` (call `cache.reset()` before starting
/// a fresh conversation, or pass a pre-warmed prefix cache to continue from a cached prefix).
pub fn generate_greedy(
    model: &NeedleModel,
    prompt_tokens: &[u32],
    opts: &GenerateOptions,
    cache: &mut KvCache,
    ws: &mut DecoderWorkspace,
) -> Result<GenerateOutput> {
    let active_layers = model.active_layers(opts.depth)?;
    if opts.max_new_tokens == 0 {
        prefill_inner(model, &active_layers, cache, prompt_tokens, false, ws)?;
        return Ok(GenerateOutput {
            tokens: Vec::new(),
            stop_token: None,
        });
    }

    let mut generated = Vec::with_capacity(opts.max_new_tokens.min(256));

    let mut next_token = if let Some(first) = opts.forced_first_token {
        prefill_inner(model, &active_layers, cache, prompt_tokens, false, ws)?;
        if opts.stop_tokens.contains(&first) {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: Some(first),
            });
        }
        generated.push(first);
        if generated.len() >= opts.max_new_tokens {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: None,
            });
        }
        let logits = decode_step(model, &active_layers, cache, first, true, ws)?
            .ok_or(NeedleError::EmptyPrompt)?;
        argmax(logits)
    } else {
        let logits = prefill(model, &active_layers, cache, prompt_tokens, ws)?;
        argmax(logits)
    };

    loop {
        if opts.stop_tokens.contains(&next_token) {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: Some(next_token),
            });
        }
        generated.push(next_token);
        if generated.len() >= opts.max_new_tokens {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: None,
            });
        }
        let logits = decode_step(model, &active_layers, cache, next_token, true, ws)?
            .ok_or(NeedleError::EmptyPrompt)?;
        next_token = argmax(logits);
    }
}

#[inline]
fn lane_mean(stream: &[f32], lanes: usize, d_model: usize, out: &mut [f32]) {
    let inv_lanes = 1.0 / (lanes as f32);
    for (c, dst) in out.iter_mut().enumerate().take(d_model) {
        let mut sum = 0.0f32;
        for lane in 0..lanes {
            sum += stream[lane * d_model + c];
        }
        *dst = sum * inv_lanes;
    }
}

#[inline]
fn stack_exit_logits(
    model: &NeedleModel,
    stream: &[f32],
    x_buf: &mut [f32],
    quant: &mut QuantizedActivation,
    logits_out: &mut [f32],
) {
    let archive = model.archive();
    let h = model.header();
    let d_model = h.d_model;
    let lanes = h.mhc_lanes;

    lane_mean(stream, lanes, d_model, &mut x_buf[..d_model]);
    zc_rms_norm_inplace(x_buf, &archive.decoder_final_norm);
    quant.set(x_buf, archive.embedding.group_size);
    qmat_vec_slice(
        model.raw_bytes(),
        &archive.embedding,
        0,
        logits_out.len(),
        quant,
        logits_out,
    );
}

#[inline]
fn engram_gate_alpha(u: &[f32], key: &[f32], d_model_f64: f64, inv_sqrt_d: f64) -> f32 {
    let mut dot = 0.0f64;
    let mut ss_u = 0.0f64;
    let mut ss_k = 0.0f64;
    for (&uv, &kv) in u.iter().zip(key.iter()) {
        let uf = f64::from(uv);
        let kf = f64::from(kv);
        dot += uf * kf;
        ss_u += uf * uf;
        ss_k += kf * kf;
    }
    let denom = (ss_u / d_model_f64 + 1e-6).sqrt() * (ss_k / d_model_f64 + 1e-6).sqrt();
    sigmoid(((dot / denom) * inv_sqrt_d) as f32)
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

#[allow(clippy::too_many_arguments)]
fn batched_mhc_begin(
    mmap: &[u8],
    mhc: &cact_core::cact::MhcWeights,
    layer: usize,
    lane_idx: usize,
    streams: &[f32],
    acts: &[QuantizedActivation],
    d_model: usize,
    u_out: &mut [f32],
    steps_out: &mut [MhcStep],
) {
    const LANES: usize = 4;
    let t_len = acts.len();
    let stream_dim = LANES * d_model;
    let lane = lane_idx % LANES;
    let a_pre = mhc.a_pre[layer];
    let a_post = mhc.a_post[layer];
    let a_res = mhc.a_res[layer];
    let b_res_base = layer * LANES * LANES;

    let mut pre_buf = [[0.0f32; LANES]; PREFILL_MHC_BATCH];
    let mut post_buf = [[0.0f32; LANES]; PREFILL_MHC_BATCH];
    let mut res_buf = [[0.0f32; LANES * LANES]; PREFILL_MHC_BATCH];

    let mut batch_start = 0usize;
    while batch_start < t_len {
        let batch_end = (batch_start + PREFILL_MHC_BATCH).min(t_len);
        let batch_len = batch_end - batch_start;

        let mut act_refs: [&QuantizedActivation; PREFILL_MHC_BATCH] =
            [&acts[batch_start]; PREFILL_MHC_BATCH];
        for i in 0..batch_len {
            act_refs[i] = &acts[batch_start + i];
        }

        {
            let mut pre_outs: [&mut [f32]; PREFILL_MHC_BATCH] =
                pre_buf.each_mut().map(<[f32; LANES]>::as_mut_slice);
            qmat_mat_slice_serial(
                mmap,
                &mhc.phi_pre,
                layer * LANES,
                LANES,
                &act_refs[..batch_len],
                &mut pre_outs[..batch_len],
            );
        }
        {
            let mut post_outs: [&mut [f32]; PREFILL_MHC_BATCH] =
                post_buf.each_mut().map(<[f32; LANES]>::as_mut_slice);
            qmat_mat_slice_serial(
                mmap,
                &mhc.phi_post,
                layer * LANES,
                LANES,
                &act_refs[..batch_len],
                &mut post_outs[..batch_len],
            );
        }
        {
            let mut res_outs: [&mut [f32]; PREFILL_MHC_BATCH] =
                res_buf.each_mut().map(<[f32; LANES * LANES]>::as_mut_slice);
            qmat_mat_slice_serial(
                mmap,
                &mhc.phi_res,
                layer * LANES * LANES,
                LANES * LANES,
                &act_refs[..batch_len],
                &mut res_outs[..batch_len],
            );
        }

        for bi in 0..batch_len {
            let ti = batch_start + bi;
            let mut h_pre = [0.0f32; LANES];
            let mut h_post = [0.0f32; LANES];
            for i in 0..LANES {
                let pre_bias = if i == lane { 4.0 } else { -4.0 };
                let post_bias = if i == lane { 0.0 } else { -4.0 };
                h_pre[i] =
                    sigmoid(a_pre * pre_buf[bi][i] + mhc.b_pre[layer * LANES + i] + pre_bias);
                h_post[i] = 2.0
                    * sigmoid(a_post * post_buf[bi][i] + mhc.b_post[layer * LANES + i] + post_bias);
            }

            let u_t = &mut u_out[ti * d_model..(ti + 1) * d_model];
            u_t.fill(0.0);
            let s_t = &streams[ti * stream_dim..(ti + 1) * stream_dim];
            for (i, &w) in h_pre.iter().enumerate() {
                let lane_slice = &s_t[i * d_model..(i + 1) * d_model];
                axpy_f32(u_t, lane_slice, w);
            }

            let mut k = [[0.0f32; LANES]; LANES];
            for (i, row) in k.iter_mut().enumerate() {
                for (j, cell) in row.iter_mut().enumerate() {
                    let idx = i * LANES + j;
                    *cell = a_res * res_buf[bi][idx] + mhc.b_res[b_res_base + idx];
                }
            }
            let h_res = sinkhorn_4x4(k);
            steps_out[ti] = MhcStep {
                h_pre,
                h_post,
                h_res,
            };
        }

        batch_start = batch_end;
    }
}

/// 20-round Sinkhorn-Knopp normalization for doubly-stochastic 4×4 `H_res`.
///
/// Mirrors `cact_core::kernels::mhc_begin`'s Sinkhorn normalization (exp-domain with
/// log-domain fallback when `max(K) - min(K) > 60`).
fn sinkhorn_4x4(k: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    let mut mx = f32::NEG_INFINITY;
    let mut mn = f32::INFINITY;
    for row in &k {
        for &v in row {
            if v > mx {
                mx = v;
            }
            if v < mn {
                mn = v;
            }
        }
    }
    let span = mx - mn;
    if !span.is_finite() || span > 60.0 {
        let mut p = k;
        for _ in 0..20 {
            for row in &mut p {
                let lse = log_sum_exp_4(*row);
                for v in row.iter_mut() {
                    *v -= lse;
                }
            }
            for j in 0..4 {
                let col = [p[0][j], p[1][j], p[2][j], p[3][j]];
                let lse = log_sum_exp_4(col);
                for row in &mut p {
                    row[j] -= lse;
                }
            }
        }
        for row in &mut p {
            for v in row.iter_mut() {
                *v = v.exp();
            }
        }
        return p;
    }

    let mut p = [[0.0f32; 4]; 4];
    for i in 0..4 {
        for j in 0..4 {
            p[i][j] = (k[i][j] - mx).exp();
        }
    }
    for _ in 0..20 {
        for row in &mut p {
            let inv = 1.0 / (row[0] + row[1] + row[2] + row[3]);
            row[0] *= inv;
            row[1] *= inv;
            row[2] *= inv;
            row[3] *= inv;
        }
        for j in 0..4 {
            let inv = 1.0 / (p[0][j] + p[1][j] + p[2][j] + p[3][j]);
            p[0][j] *= inv;
            p[1][j] *= inv;
            p[2][j] *= inv;
            p[3][j] *= inv;
        }
    }
    p
}

#[inline]
fn log_sum_exp_4(v: [f32; 4]) -> f32 {
    let m = v[0].max(v[1]).max(v[2]).max(v[3]);
    let s = (v[0] - m).exp() + (v[1] - m).exp() + (v[2] - m).exp() + (v[3] - m).exp();
    m + s.ln()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn argmax_breaks_ties_to_lowest_index() {
        assert_eq!(argmax(&[1.0, 3.5, 3.5, 2.0]), 1);
        assert_eq!(argmax(&[-5.0, -1.0, -2.0]), 1);
    }

    #[test]
    fn sinkhorn_4x4_is_doubly_stochastic() {
        let k = [
            [0.3, -0.5, 1.2, 0.1],
            [-0.8, 0.4, 0.2, -0.3],
            [0.9, -0.1, -0.4, 0.7],
            [-0.2, 0.6, 0.5, -0.9],
        ];
        let p = sinkhorn_4x4(k);
        for row in &p {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "row sum {sum}");
        }
        for j in 0..4 {
            let sum = p[0][j] + p[1][j] + p[2][j] + p[3][j];
            assert!((sum - 1.0).abs() < 1e-5, "col sum {sum}");
        }
    }

    #[test]
    fn default_generate_options_forces_think_and_stops_on_eos_or_im_end() {
        let opts = GenerateOptions::default();
        assert_eq!(opts.depth, 20);
        assert_eq!(opts.forced_first_token, Some(THINK_OPEN_ID));
        assert_eq!(opts.stop_tokens, vec![1, 5]);
    }

    #[test]
    fn batched_prefill_matches_sequential_decode_if_model_present() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
        if !path.exists() {
            return;
        }

        let model = NeedleModel::from_file(&path).expect("load needle3.cact");
        assert_eq!(
            model.header().num_tensors,
            crate::model::NEEDLE3_NUM_TENSORS
        );
        assert!(
            model
                .probe_heads()
                .and_then(|h| h.confidence.as_ref())
                .is_some()
        );

        let tokens = model
            .tokenizer()
            .encode_prompt("<s><|im_start|>user\nturn on the kitchen lights<|im_end|>\n");
        let mut ws = model.new_workspace();

        // Check batched prefill == sequential decode_step at L=4 (fast in debug mode,
        // exercises both local layer 0 and global layers 9, 14, 19 + engram site 19).
        let layers = model.active_layers(4).expect("active layers");

        let mut cache_batch = model.new_kv_cache_with_max_seq(tokens.len() + 4);
        let logits_batch = prefill(&model, &layers, &mut cache_batch, &tokens, &mut ws)
            .expect("batched prefill")
            .to_vec();

        let mut cache_seq = model.new_kv_cache_with_max_seq(tokens.len() + 4);
        for &tok in &tokens[..tokens.len() - 1] {
            decode_step(&model, &layers, &mut cache_seq, tok, false, &mut ws).expect("seq step");
        }
        let logits_seq = decode_step(
            &model,
            &layers,
            &mut cache_seq,
            *tokens.last().unwrap(),
            true,
            &mut ws,
        )
        .expect("seq last step")
        .expect("seq logits")
        .to_vec();

        let mut dot = 0.0f64;
        let mut n1 = 0.0f64;
        let mut n2 = 0.0f64;
        let mut max_diff = 0.0f32;
        for (&a, &b) in logits_batch.iter().zip(logits_seq.iter()) {
            dot += f64::from(a) * f64::from(b);
            n1 += f64::from(a) * f64::from(a);
            n2 += f64::from(b) * f64::from(b);
            max_diff = max_diff.max((a - b).abs());
        }
        let cos = dot / (n1.sqrt() * n2.sqrt());
        assert!(
            cos > 0.999_99,
            "batched vs seq cosine={cos}, max_diff={max_diff}"
        );
        assert_eq!(
            argmax(&logits_batch),
            argmax(&logits_seq),
            "batched vs seq top-1 mismatch"
        );
    }
}
