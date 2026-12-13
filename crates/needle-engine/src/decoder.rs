//! Cactus Needle 3 decoder-only Laddered Simple Attention Network forward pass.
//!
//! Supports:
//! - Batched prompt prefill via `cact_core::kernels::qmat_mat`.
//! - Single-token autoregressive greedy decode (with optional forced first token `<think>` = `6`
//!   and configurable stop tokens).
//! - Dynamic 20-layer intelligence ladder (`depth` in `2..=20`) with subnetwork `mHC` lane bias
//!   (`lane = sub_pos % 4` while reading weights at original layer `l`) and inactive engram skipping.
//! - Hybrid symmetric int8 KV cache (`sliding_window = 1024` on local layers, full causal on
//!   global layers `4, 9, 14, 19`).
//! - Padded Monarch Hadamard MLP (`768 -> 1024`, `32 × 32`) via `cact_core::hada_1024`.

use cact_core::cact::{MhcWeights, QMat};
use cact_core::hada_1024::{HadaMlp1024Scratch, hada_mlp_768_1024};
use cact_core::kernels::{
    MhcStep, QuantizedActivation, RopeTableF32, axpy_f32, engram_hash_row, fake_quant8,
    fma_slice_f32, mhc_finish, mul_sigmoid_slice, qmat_mat, qmat_row_float, qmat_vec,
    qmat_vec_slice, rms_norm_unscaled, rope_inplace_with_trig_f32, sigmoid, softmax_inplace,
    zc_rms_norm, zc_rms_norm_inplace,
};
use rayon::prelude::*;

use crate::kv_cache::{
    KvCache, LayerKvCache, axpy_f32_i8, axpy_f32_i8_6q, dot_i8_i8, dot_i8_i8_6q,
    quantize_symmetric_i8,
};
use crate::model::{MAX_LAYERS, NeedleModel};
use crate::probe::ProbeAccumulator;
use crate::tokenizer::{STOP_TOKEN_IDS, THINK_CLOSE_ID, THINK_OPEN_ID};
use crate::{NeedleError, Result};

/// Maximum tokens processed per prefill chunk, keeping [`PrefillScratch`] bounded to ~12 MiB
/// regardless of total prompt length.
const PREFILL_CHUNK_TOKENS: usize = 128;

/// Minimum attention window length to parallelize query heads across Rayon threads during prefill.
const PARALLEL_ATTN_WINDOW_THRESHOLD: usize = 128;

/// Minimum token batch length to parallelize per-token prefill stages across Rayon threads.
const PARALLEL_PREFILL_TOKEN_THRESHOLD: usize = 4;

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
    /// When `true` and a [`crate::TokenGrammarMask`] is active, forces `\n<tool_call>` (matching
    /// Needle 3's trained `</think>\n<tool_call>` wire format, or `<tool_call>` directly if the
    /// tokenizer has no single `\n` token) immediately after `</think>` and terminates immediately
    /// upon `</tool_call>` so tool-calling turns never drift into unconstrained plain-text
    /// repetition loops (default `false`, preserving exact greedy parity). Refusals remain
    /// supported via `<tool_call>[]</tool_call>`.
    pub force_tool_call_after_think: bool,
    /// When `true` (default), detects runaway periodic/n-gram repetition loops across all ladder
    /// depths (including full depth `L = 20`) and breaks them cleanly without distorting non-looping
    /// greedy traces:
    /// - Inside `<think>...</think>`: forces `</think>` so generation transitions to `<tool_call>`.
    /// - Inside grammar-constrained `<tool_call>` strings/arrays: closes the runaway string (`"`) or
    ///   array (`]`/`</tool_call>`) cleanly while preserving valid JSON.
    /// - In unconstrained plain text: terminates generation cleanly with a stop token.
    pub guard_repetition_loops: bool,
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
            guard_repetition_loops: true,
        }
    }
}

/// Result of greedy autoregressive generation.
#[derive(Debug, Clone, PartialEq)]
pub struct GenerateOutput {
    /// Generated token IDs (excluding any terminating stop token).
    pub tokens: Vec<u32>,
    /// The stop token that terminated generation, if generation stopped before `max_new_tokens`.
    pub stop_token: Option<u32>,
    /// Minimum grammar-masked softmax probability observed across non-forced token choices
    /// inside `<tool_call>...</tool_call>`, or `None` if no non-forced choice occurred.
    pub min_call_token_prob: Option<f32>,
}

/// Reusable scratch buffers for batched prompt prefill.
#[derive(Debug, Default)]
struct PrefillScratch {
    streams: Vec<f32>,
    u: Vec<f32>,
    x: Vec<f32>,
    nx: Vec<f32>,
    qkvg: Vec<f32>,
    mhc_out: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    acts: Vec<QuantizedActivation>,
    mhc_steps: Vec<MhcStep>,
    engram_keys: Vec<Vec<f32>>,
    engram_kv_raw: Vec<f32>,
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
        let qkvg_stride = q_stride + k_stride + v_stride + d_model;
        let mhc_stride = lanes + lanes + lanes * lanes;
        let num_engrams = model.archive().engrams.len();
        let engram_dim = h.num_engram_tables * h.engram_sub_dim;
        let nx_stride = (lanes * d_model).max(engram_dim).max(d_model);
        self.streams.resize(t_len * lanes * d_model, 0.0);
        self.u.resize(t_len * d_model, 0.0);
        self.x.resize(t_len * d_model, 0.0);
        self.nx.resize(t_len * nx_stride, 0.0);
        self.qkvg.resize(t_len * qkvg_stride, 0.0);
        self.mhc_out.resize(t_len * mhc_stride, 0.0);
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
        self.engram_kv_raw.resize(t_len * 2 * d_model, 0.0);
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
    qkvg: Vec<f32>,
    qv: Vec<f32>,
    q_i8: Vec<i8>,
    q_scales: Vec<f32>,
    kv: Vec<f32>,
    vv: Vec<f32>,
    attn_out: Vec<f32>,
    proj_out: Vec<f32>,
    mlp_out: Vec<f32>,
    scores: Vec<f32>,
    engram_embed: Vec<f32>,
    engram_keys: Vec<Vec<f32>>,
    engram_vals_tapped: Vec<Vec<f32>>,
    engram_kv: Vec<f32>,
    logits: Vec<f32>,
    out_vocab: usize,
    quant: QuantizedActivation,
    hada_scratch: HadaMlp1024Scratch,
    rope: RopeTableF32,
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
        let qkvg_stride = q_stride + k_stride + v_stride + d_model;
        let num_engrams = model.archive().engrams.len();

        self.stream.resize(h.mhc_lanes * d_model, 0.0);
        self.nx.resize(h.mhc_lanes * d_model, 0.0);
        self.u.resize(d_model, 0.0);
        self.x.resize(d_model, 0.0);
        self.h_norm.resize(d_model, 0.0);
        self.qkvg.resize(qkvg_stride, 0.0);
        self.qv.resize(q_stride, 0.0);
        self.q_i8.resize(q_stride, 0);
        self.q_scales.resize(h.num_heads, 0.0);
        self.kv.resize(k_stride, 0.0);
        self.vv.resize(v_stride, 0.0);
        self.attn_out.resize(d_model, 0.0);
        self.proj_out.resize(d_model, 0.0);
        self.mlp_out.resize(d_model, 0.0);
        self.engram_embed.resize(d_model, 0.0);
        self.engram_kv.resize(2 * d_model, 0.0);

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

        self.rope.ensure_configured(h.qk_head_dim, h.rope_theta);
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

    let scores_needed = group_rep * (pos + 1);
    if ws.scores.len() < scores_needed {
        ws.scores.resize(scores_needed, 0.0);
    }

    ws.rope.ensure_len(pos + 1);
    let (rope_cos, rope_sin) = ws.rope.trig_at(pos);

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

            let engram_kv_proj = model.fused_engram_kv_proj(site_idx);
            ws.quant.set(&ws.engram_embed, engram_kv_proj.group_size);
            qmat_vec(mmap, engram_kv_proj, &ws.quant, &mut ws.engram_kv);
            ws.engram_keys[site_idx].copy_from_slice(&ws.engram_kv[..d_model]);

            let engram_val = &mut ws.engram_kv[d_model..2 * d_model];
            for chunk in engram_val.chunks_exact_mut(32) {
                fake_quant8(chunk);
            }

            let site_cache = &mut cache.engrams[site_idx];
            let ring_len = site_cache.ring_len;
            let ring_slot = pos % ring_len;
            site_cache.val_ring[ring_slot * d_model..(ring_slot + 1) * d_model]
                .copy_from_slice(engram_val);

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

        let mhc_step = fused_mhc_begin(
            mmap,
            &archive.decoder_mhc,
            model.fused_mhc_proj(l),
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
        let qkvg_proj = model.fused_qkvg_proj(l);
        zc_rms_norm(&ws.x, &blk.norm_in, &mut ws.h_norm);
        ws.quant.set(&ws.h_norm, qkvg_proj.group_size);
        qmat_vec(mmap, qkvg_proj, &ws.quant, &mut ws.qkvg);

        let k_off = q_stride;
        let v_off = k_off + k_stride;
        let g_off = v_off + v_stride;
        let raw_q = &ws.qkvg[..k_off];
        let raw_k = &ws.qkvg[k_off..v_off];
        let raw_v = &ws.qkvg[v_off..g_off];
        let gate = &ws.qkvg[g_off..g_off + d_model];

        let lcache = &mut cache.layers[l];
        let tap_slot = pos % qkv_taps;
        lcache.raw_q[tap_slot * q_stride..(tap_slot + 1) * q_stride].copy_from_slice(raw_q);
        lcache.raw_k[tap_slot * k_stride..(tap_slot + 1) * k_stride].copy_from_slice(raw_k);
        lcache.raw_v[tap_slot * v_stride..(tap_slot + 1) * v_stride].copy_from_slice(raw_v);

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
            rope_inplace_with_trig_f32(slice, rope_cos, rope_sin);
            ws.q_scales[qh] =
                quantize_symmetric_i8(slice, &mut ws.q_i8[qh * qk_dim..(qh + 1) * qk_dim]);
        }
        for kh in 0..num_kv_heads {
            let k_slice = &mut ws.kv[kh * qk_dim..(kh + 1) * qk_dim];
            zc_rms_norm_inplace(k_slice, &blk.k_norm);
            rope_inplace_with_trig_f32(k_slice, rope_cos, rope_sin);
        }

        // Quantizes each K head (48) and V head (64) symmetrically to int8 + f32 scale.
        lcache.write_kv(pos, &ws.kv, &ws.vv);

        let win_range = lcache.window_range(pos);
        let win_start = *win_range.start();
        let win_len = pos - win_start + 1;

        ws.attn_out.fill(0.0);
        attend_heads_serial(
            lcache,
            &ws.q_i8,
            &ws.q_scales,
            num_heads,
            num_kv_heads,
            group_rep,
            qk_dim,
            v_dim,
            attn_scale,
            win_range,
            win_len,
            &mut ws.scores,
            &mut ws.attn_out,
        );

        mul_sigmoid_slice(&mut ws.attn_out, gate);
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

    let scores_needed = group_rep * end_pos;
    if ws.scores.len() < scores_needed {
        ws.scores.resize(scores_needed, 0.0);
    }

    // Hoist f32 (cos, sin) RoPE table precomputation outside the 20-layer loop.
    ws.rope.ensure_len(end_pos);

    ws.prefill.ensure_sized(model, t_len);
    let parallel_tokens =
        t_len >= PARALLEL_PREFILL_TOKEN_THRESHOLD && rayon::current_num_threads() > 1;

    // 1. Token embeddings scaled by sqrt(d_model), broadcast across all 4 mHC lanes.
    let emb_scale = (d_model as f32).sqrt();
    if parallel_tokens {
        tokens
            .par_iter()
            .zip(ws.prefill.streams[..t_len * stream_dim].par_chunks_mut(stream_dim))
            .for_each(|(&tok, stream_t)| {
                let (first_lane, rest) = stream_t.split_at_mut(d_model);
                qmat_row_float(mmap, &archive.embedding, tok as usize, first_lane);
                for v in first_lane.iter_mut() {
                    *v *= emb_scale;
                }
                for lane_dst in rest.chunks_exact_mut(d_model) {
                    lane_dst.copy_from_slice(first_lane);
                }
            });
        if let Some(acc) = probe_acc.as_deref_mut() {
            for ti in 0..t_len {
                let first_lane = &ws.prefill.streams[ti * stream_dim..ti * stream_dim + d_model];
                acc.update_row(0, first_lane);
            }
        }
    } else {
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

            let engram_kv_proj = model.fused_engram_kv_proj(site_idx);
            let engram_kv_stride = 2 * d_model;
            ws.prefill.engram_keys[site_idx].resize(t_len * d_model, 0.0);
            ws.prefill.engram_vals_tapped[site_idx].resize(t_len * d_model, 0.0);

            let engram_dim = n_tables * sub;
            if parallel_tokens {
                ws.prefill.acts[..t_len]
                    .par_iter_mut()
                    .zip(ws.prefill.nx[..t_len * engram_dim].par_chunks_mut(engram_dim))
                    .enumerate()
                    .for_each(|(ti, (act, embed_t))| {
                        let pos = start_pos + ti;
                        for k in 0..n_tables {
                            let oi = k / heads;
                            let head = k % heads;
                            let order = h.engram_orders[oi];
                            let dst = &mut embed_t[k * sub..(k + 1) * sub];
                            if let Some(row) = engram_hash_row(
                                &cache.tokens,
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
                        act.set(embed_t, engram_kv_proj.group_size);
                    });
            } else {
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
                    ws.prefill.acts[ti].set(&ws.engram_embed, engram_kv_proj.group_size);
                }
            }

            qmat_mat(
                mmap,
                engram_kv_proj,
                &ws.prefill.acts[..t_len],
                &mut ws.prefill.engram_kv_raw[..t_len * engram_kv_stride],
            );

            let site_cache = &mut cache.engrams[site_idx];
            let ring_len = site_cache.ring_len;
            let tapped_all = &mut ws.prefill.engram_vals_tapped[site_idx];
            let keys_all = &mut ws.prefill.engram_keys[site_idx];

            for ti in 0..t_len {
                let pos = start_pos + ti;
                let kv_t = &mut ws.prefill.engram_kv_raw
                    [ti * engram_kv_stride..(ti + 1) * engram_kv_stride];
                let (key_slice, val_slice) = kv_t.split_at_mut(d_model);
                keys_all[ti * d_model..(ti + 1) * d_model].copy_from_slice(key_slice);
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
        let mhc_proj = model.fused_mhc_proj(l);
        if parallel_tokens {
            ws.prefill.streams[..t_len * stream_dim]
                .par_chunks(stream_dim)
                .zip(ws.prefill.nx[..t_len * stream_dim].par_chunks_mut(stream_dim))
                .zip(ws.prefill.acts[..t_len].par_iter_mut())
                .for_each(|((s_t, nx_t), act)| {
                    rms_norm_unscaled(s_t, nx_t);
                    act.set(nx_t, mhc_proj.group_size);
                });
        } else {
            let nx_buf = &mut ws.prefill.nx[..stream_dim];
            for ti in 0..t_len {
                let s = &ws.prefill.streams[ti * stream_dim..(ti + 1) * stream_dim];
                rms_norm_unscaled(s, nx_buf);
                ws.prefill.acts[ti].set(nx_buf, mhc_proj.group_size);
            }
        }
        batched_mhc_begin(
            mmap,
            mhc,
            mhc_proj,
            l,
            sub_pos,
            &ws.prefill.streams[..t_len * stream_dim],
            &ws.prefill.acts[..t_len],
            d_model,
            &mut ws.prefill.mhc_out[..t_len * mhc_proj.rows],
            &mut ws.prefill.u[..t_len * d_model],
            &mut ws.prefill.mhc_steps[..t_len],
        );
        ws.prefill.x[..t_len * d_model].copy_from_slice(&ws.prefill.u[..t_len * d_model]);

        // 3b & 3c. Optional engram injection + QKVG pre-norm & activation quantization,
        // followed by fused batched Q, K, V, gate projection via Rayon-parallel qmat_mat.
        let qkvg_proj = model.fused_qkvg_proj(l);
        let qkvg_stride = q_stride + k_stride + v_stride + d_model;
        let k_off = q_stride;
        let v_off = k_off + k_stride;
        let g_off = v_off + v_stride;
        if parallel_tokens {
            if let Some(site_idx) = model.engram_site_for_layer(l) {
                let keys_all = &ws.prefill.engram_keys[site_idx];
                let vals_all = &ws.prefill.engram_vals_tapped[site_idx];
                ws.prefill.x[..t_len * d_model]
                    .par_chunks_mut(d_model)
                    .zip(ws.prefill.u[..t_len * d_model].par_chunks(d_model))
                    .zip(keys_all[..t_len * d_model].par_chunks(d_model))
                    .zip(vals_all[..t_len * d_model].par_chunks(d_model))
                    .zip(ws.prefill.nx[..t_len * d_model].par_chunks_mut(d_model))
                    .zip(ws.prefill.acts[..t_len].par_iter_mut())
                    .for_each(|(((((x_t, u_t), k_t), v_t), h_norm_t), act)| {
                        let alpha = engram_gate_alpha(u_t, k_t, d_model_f64, inv_sqrt_d);
                        axpy_f32(x_t, v_t, alpha);
                        zc_rms_norm(x_t, &blk.norm_in, h_norm_t);
                        act.set(h_norm_t, qkvg_proj.group_size);
                    });
            } else {
                ws.prefill.x[..t_len * d_model]
                    .par_chunks(d_model)
                    .zip(ws.prefill.nx[..t_len * d_model].par_chunks_mut(d_model))
                    .zip(ws.prefill.acts[..t_len].par_iter_mut())
                    .for_each(|((x_t, h_norm_t), act)| {
                        zc_rms_norm(x_t, &blk.norm_in, h_norm_t);
                        act.set(h_norm_t, qkvg_proj.group_size);
                    });
            }
        } else {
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
            let h_norm_buf = &mut ws.prefill.nx[..d_model];
            for ti in 0..t_len {
                let x_t = &ws.prefill.x[ti * d_model..(ti + 1) * d_model];
                zc_rms_norm(x_t, &blk.norm_in, h_norm_buf);
                ws.prefill.acts[ti].set(h_norm_buf, qkvg_proj.group_size);
            }
        }
        qmat_mat(
            mmap,
            qkvg_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.qkvg[..t_len * qkvg_stride],
        );

        // 3d. Per-token causal conv, norm, RoPE, int8 KV write, causal GQA attention, gate multiply.
        // Writing each token's K/V right before its own attention guarantees sliding-window ring
        // buffers never overwrite unread keys even if `start_pos + t_len > sliding_window`.
        let lcache = &mut cache.layers[l];
        for ti in 0..t_len {
            let pos = start_pos + ti;
            let tap_slot = pos % qkv_taps;
            let qkvg_t = &ws.prefill.qkvg[ti * qkvg_stride..(ti + 1) * qkvg_stride];
            lcache.raw_q[tap_slot * q_stride..(tap_slot + 1) * q_stride]
                .copy_from_slice(&qkvg_t[..k_off]);
            lcache.raw_k[tap_slot * k_stride..(tap_slot + 1) * k_stride]
                .copy_from_slice(&qkvg_t[k_off..v_off]);
            lcache.raw_v[tap_slot * v_stride..(tap_slot + 1) * v_stride]
                .copy_from_slice(&qkvg_t[v_off..g_off]);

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

            let (rope_cos, rope_sin) = ws.rope.trig_at(pos);
            for qh in 0..num_heads {
                let slice = &mut ws.qv[qh * qk_dim..(qh + 1) * qk_dim];
                zc_rms_norm_inplace(slice, &blk.q_norm);
                rope_inplace_with_trig_f32(slice, rope_cos, rope_sin);
                ws.q_scales[qh] =
                    quantize_symmetric_i8(slice, &mut ws.q_i8[qh * qk_dim..(qh + 1) * qk_dim]);
            }
            for kh in 0..num_kv_heads {
                let k_slice = &mut ws.kv[kh * qk_dim..(kh + 1) * qk_dim];
                zc_rms_norm_inplace(k_slice, &blk.k_norm);
                rope_inplace_with_trig_f32(k_slice, rope_cos, rope_sin);
            }

            lcache.write_kv(pos, &ws.kv, &ws.vv);

            let win_range = lcache.window_range(pos);
            let win_start = *win_range.start();
            let win_len = pos - win_start + 1;

            let attn_out_t = &mut ws.prefill.attn_out[ti * d_model..(ti + 1) * d_model];
            attn_out_t.fill(0.0);
            if win_len >= PARALLEL_ATTN_WINDOW_THRESHOLD
                && rayon::current_num_threads() > 1
                && group_rep == 6
            {
                let q_i8 = &ws.q_i8;
                let q_scales = &ws.q_scales;
                let lcache_ref: &LayerKvCache = lcache;
                attn_out_t
                    .par_chunks_mut(6 * v_dim)
                    .enumerate()
                    .for_each_init(
                        || vec![0.0f32; 6 * win_len],
                        |scores, (kv_h, out_group)| {
                            attend_kv_group_6q(
                                lcache_ref,
                                kv_h,
                                &q_i8[kv_h * 6 * qk_dim..(kv_h + 1) * 6 * qk_dim],
                                &q_scales[kv_h * 6..(kv_h + 1) * 6],
                                attn_scale,
                                win_range.clone(),
                                win_len,
                                scores,
                                out_group,
                            );
                        },
                    );
            } else if win_len >= PARALLEL_ATTN_WINDOW_THRESHOLD && rayon::current_num_threads() > 1
            {
                let q_i8 = &ws.q_i8;
                let q_scales = &ws.q_scales;
                let lcache_ref: &LayerKvCache = lcache;
                attn_out_t.par_chunks_mut(v_dim).enumerate().for_each_init(
                    || vec![0.0f32; win_len],
                    |scores, (qh, out_head)| {
                        let kh = qh / group_rep;
                        let q_head = &q_i8[qh * qk_dim..(qh + 1) * qk_dim];
                        let q_scale_attn = q_scales[qh] * attn_scale;
                        for (idx, t) in win_range.clone().enumerate() {
                            let slot = lcache_ref.slot_for(t);
                            let (k_q, k_scale) = lcache_ref.k_head(slot, kh);
                            scores[idx] =
                                (dot_i8_i8(q_head, k_q) as f32) * (q_scale_attn * k_scale);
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
                attend_heads_serial(
                    lcache,
                    &ws.q_i8,
                    &ws.q_scales,
                    num_heads,
                    num_kv_heads,
                    group_rep,
                    qk_dim,
                    v_dim,
                    attn_scale,
                    win_range,
                    win_len,
                    &mut ws.scores,
                    attn_out_t,
                );
            }
        }

        // Per-token attention output gating + FWHT activation quantization for `out_proj`.
        if parallel_tokens {
            ws.prefill.attn_out[..t_len * d_model]
                .par_chunks_mut(d_model)
                .zip(ws.prefill.qkvg[..t_len * qkvg_stride].par_chunks(qkvg_stride))
                .zip(ws.prefill.acts[..t_len].par_iter_mut())
                .for_each(|((attn_out_t, qkvg_t), act)| {
                    let gate_t = &qkvg_t[g_off..g_off + d_model];
                    mul_sigmoid_slice(attn_out_t, gate_t);
                    act.set(attn_out_t, blk.out_proj.group_size);
                });
        } else {
            for ti in 0..t_len {
                let attn_out_t = &mut ws.prefill.attn_out[ti * d_model..(ti + 1) * d_model];
                let gate_t =
                    &ws.prefill.qkvg[ti * qkvg_stride + g_off..ti * qkvg_stride + g_off + d_model];
                mul_sigmoid_slice(attn_out_t, gate_t);
                ws.prefill.acts[ti].set(attn_out_t, blk.out_proj.group_size);
            }
        }

        // 3e. Batched out_proj, post_norm + attn_gate residual, Hadamard MLP, mHC finish.
        qmat_mat(
            mmap,
            &blk.out_proj,
            &ws.prefill.acts[..t_len],
            &mut ws.prefill.proj_out[..t_len * d_model],
        );

        let self_gate = sigmoid(blk.attn_gate);
        if parallel_tokens {
            ws.prefill.proj_out[..t_len * d_model]
                .par_chunks_mut(d_model)
                .zip(ws.prefill.x[..t_len * d_model].par_chunks_mut(d_model))
                .zip(ws.prefill.u[..t_len * d_model].par_chunks(d_model))
                .zip(ws.prefill.streams[..t_len * stream_dim].par_chunks_mut(stream_dim))
                .zip(ws.prefill.mhc_steps[..t_len].par_iter())
                .zip(ws.prefill.nx[..t_len * d_model].par_chunks_mut(d_model))
                .for_each_init(
                    HadaMlp1024Scratch::default,
                    |hada_scratch, (((((proj_t, x_t), u_t), stream_t), mhc_step), h_norm)| {
                        zc_rms_norm_inplace(proj_t, &blk.post_norm);
                        axpy_f32(x_t, proj_t, self_gate);

                        zc_rms_norm(x_t, &blk.pre_hada, h_norm);
                        // `proj_t` is dead after the residual axpy; reuse it for `mlp_out`.
                        hada_mlp_768_1024(
                            h_norm,
                            &blk.hada,
                            &archive.hada_p1,
                            &archive.hada_p2,
                            hada_scratch,
                            proj_t,
                        );
                        for (xv, &mv) in x_t.iter_mut().zip(proj_t.iter()) {
                            *xv += mv;
                        }

                        mhc_finish(stream_t, x_t, u_t, mhc_step, d_model);
                    },
                );
        } else {
            let h_norm_buf = &mut ws.prefill.nx[..d_model];
            for ti in 0..t_len {
                let proj_t = &mut ws.prefill.proj_out[ti * d_model..(ti + 1) * d_model];
                zc_rms_norm_inplace(proj_t, &blk.post_norm);

                let x_t = &mut ws.prefill.x[ti * d_model..(ti + 1) * d_model];
                axpy_f32(x_t, proj_t, self_gate);

                zc_rms_norm(x_t, &blk.pre_hada, h_norm_buf);
                hada_mlp_768_1024(
                    h_norm_buf,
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
#[allow(clippy::too_many_lines)]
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
            min_call_token_prob: None,
        });
    }

    let mut generated = Vec::with_capacity(opts.max_new_tokens.min(256));
    let mut in_think = false;
    let mut think_tokens = 0usize;
    let mut segment_start = 0usize;

    let update_think = |tok: u32,
                        gen_len: usize,
                        in_think_now: &mut bool,
                        think_count: &mut usize,
                        seg_start: &mut usize| {
        if tok == THINK_OPEN_ID && !*in_think_now {
            *in_think_now = true;
            *think_count = 0;
            *seg_start = gen_len;
        } else if tok == THINK_CLOSE_ID {
            *in_think_now = false;
            *seg_start = gen_len;
        } else if *in_think_now {
            *think_count += 1;
        }
    };

    let mut next_token = if let Some(first) = opts.forced_first_token {
        prefill_inner(model, &active_layers, cache, prompt_tokens, false, ws)?;
        if opts.stop_tokens.contains(&first) {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: Some(first),
                min_call_token_prob: None,
            });
        }
        generated.push(first);
        update_think(
            first,
            generated.len(),
            &mut in_think,
            &mut think_tokens,
            &mut segment_start,
        );
        if generated.len() >= opts.max_new_tokens {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: None,
                min_call_token_prob: None,
            });
        }
        if in_think && opts.max_think_tokens.is_some_and(|cap| think_tokens >= cap) {
            decode_step(model, &active_layers, cache, first, false, ws)?;
            THINK_CLOSE_ID
        } else {
            let logits = decode_step(model, &active_layers, cache, first, true, ws)?
                .ok_or(NeedleError::EmptyPrompt)?;
            argmax(logits)
        }
    } else {
        let logits = prefill(model, &active_layers, cache, prompt_tokens, ws)?;
        argmax(logits)
    };

    loop {
        if opts.stop_tokens.contains(&next_token) {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: Some(next_token),
                min_call_token_prob: None,
            });
        }
        generated.push(next_token);
        update_think(
            next_token,
            generated.len(),
            &mut in_think,
            &mut think_tokens,
            &mut segment_start,
        );
        if generated.len() >= opts.max_new_tokens {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: None,
                min_call_token_prob: None,
            });
        }
        let seg = &generated[segment_start..];
        let think_budget_hit =
            in_think && opts.max_think_tokens.is_some_and(|cap| think_tokens >= cap);
        let think_loop_hit = opts.guard_repetition_loops && in_think && is_unconstrained_loop(seg);
        let text_loop_hit = opts.guard_repetition_loops && !in_think && is_unconstrained_loop(seg);
        if think_budget_hit || think_loop_hit {
            decode_step(model, &active_layers, cache, next_token, false, ws)?;
            next_token = THINK_CLOSE_ID;
        } else if text_loop_hit {
            return Ok(GenerateOutput {
                tokens: generated,
                stop_token: opts.stop_tokens.first().copied(),
                min_call_token_prob: None,
            });
        } else {
            let logits = decode_step(model, &active_layers, cache, next_token, true, ws)?
                .ok_or(NeedleError::EmptyPrompt)?;
            next_token = argmax(logits);
        }
    }
}

/// Returns `Some(period)` when `segment` ends with a consecutive periodic repetition cycle:
/// - `period == 1`: requires at least `max(min_repeats, 6)` identical trailing tokens
///   (avoids false positives on ellipses, dashes, or repeated digits).
/// - `2 <= period <= max_period`: requires `min_repeats` consecutive identical copies of the
///   `period`-token pattern at the tail of `segment`.
#[inline]
pub(crate) fn detect_repeating_tail(
    segment: &[u32],
    min_repeats: usize,
    max_period: usize,
) -> Option<usize> {
    let n = segment.len();
    if min_repeats < 2 || n < min_repeats {
        return None;
    }
    let single_reps = min_repeats.max(6);
    if n >= single_reps {
        let last = segment[n - 1];
        if segment[n - single_reps..].iter().all(|&t| t == last) {
            return Some(1);
        }
    }
    let max_p = max_period.min(n / min_repeats);
    for period in 2..=max_p {
        let total = period * min_repeats;
        let tail = &segment[n - total..];
        let pat = &tail[total - period..];
        let mut all_match = true;
        for rep in 0..(min_repeats - 1) {
            if &tail[rep * period..(rep + 1) * period] != pat {
                all_match = false;
                break;
            }
        }
        if all_match {
            return Some(period);
        }
    }
    None
}

/// Returns `true` when the trailing `ngram_len`-token slice appears at least `min_occurrences`
/// times (non-overlapping) within the last `window` tokens of `segment`.
///
/// Catches near-periodic/alternating loops (e.g. `A B A C A B A B`) that do not align to a single
/// strict period right away.
#[inline]
pub(crate) fn detect_ngram_loop(
    segment: &[u32],
    ngram_len: usize,
    min_occurrences: usize,
    window: usize,
) -> bool {
    if ngram_len == 0 || min_occurrences < 2 || segment.len() < ngram_len * min_occurrences {
        return false;
    }
    let start = segment.len().saturating_sub(window);
    let win = &segment[start..];
    if win.len() < ngram_len * min_occurrences {
        return false;
    }
    let pat = &win[win.len() - ngram_len..];
    let mut count = 0usize;
    let mut i = 0usize;
    while i + ngram_len <= win.len() {
        if &win[i..i + ngram_len] == pat {
            count += 1;
            if count >= min_occurrences {
                return true;
            }
            i += ngram_len;
        } else {
            i += 1;
        }
    }
    false
}

/// Returns `true` when an unconstrained text segment (`<think>` or plain text) has entered a
/// runaway periodic or n-gram repetition loop.
#[inline]
pub(crate) fn is_unconstrained_loop(segment: &[u32]) -> bool {
    detect_repeating_tail(segment, 3, 32).is_some() || detect_ngram_loop(segment, 4, 4, 64)
}

/// Computes 6:1 GQA causal attention for one KV head (`kv_h`) and its 6 grouped query heads:
/// single pass over `k_q` (1 K load -> 6 exact `i8 × i8 -> i32` dot products), 6 softmaxes,
/// and single pass over `v_q` (1 SIMD `i8 -> f32` V load -> 6 `f32` accumulators).
#[allow(clippy::too_many_arguments)]
#[inline]
fn attend_kv_group_6q(
    lcache: &LayerKvCache,
    kv_h: usize,
    q6: &[i8],
    q6_scales: &[f32],
    attn_scale: f32,
    win_range: std::ops::RangeInclusive<usize>,
    win_len: usize,
    scores: &mut [f32],
    out_group: &mut [f32],
) {
    let q_scale_attn = [
        q6_scales[0] * attn_scale,
        q6_scales[1] * attn_scale,
        q6_scales[2] * attn_scale,
        q6_scales[3] * attn_scale,
        q6_scales[4] * attn_scale,
        q6_scales[5] * attn_scale,
    ];

    let (s0, rest) = scores[..6 * win_len].split_at_mut(win_len);
    let (s1, rest) = rest.split_at_mut(win_len);
    let (s2, rest) = rest.split_at_mut(win_len);
    let (s3, rest) = rest.split_at_mut(win_len);
    let (s4, s5) = rest.split_at_mut(win_len);

    for (idx, t) in win_range.clone().enumerate() {
        let slot = lcache.slot_for(t);
        let (k_q, k_scale) = lcache.k_head(slot, kv_h);
        let dots = dot_i8_i8_6q(q6, k_q);
        s0[idx] = (dots[0] as f32) * (q_scale_attn[0] * k_scale);
        s1[idx] = (dots[1] as f32) * (q_scale_attn[1] * k_scale);
        s2[idx] = (dots[2] as f32) * (q_scale_attn[2] * k_scale);
        s3[idx] = (dots[3] as f32) * (q_scale_attn[3] * k_scale);
        s4[idx] = (dots[4] as f32) * (q_scale_attn[4] * k_scale);
        s5[idx] = (dots[5] as f32) * (q_scale_attn[5] * k_scale);
    }

    softmax_inplace(s0);
    softmax_inplace(s1);
    softmax_inplace(s2);
    softmax_inplace(s3);
    softmax_inplace(s4);
    softmax_inplace(s5);

    for (idx, t) in win_range.enumerate() {
        let slot = lcache.slot_for(t);
        let (v_q, v_scale) = lcache.v_head(slot, kv_h);
        axpy_f32_i8_6q(
            out_group,
            v_q,
            [
                s0[idx] * v_scale,
                s1[idx] * v_scale,
                s2[idx] * v_scale,
                s3[idx] * v_scale,
                s4[idx] * v_scale,
                s5[idx] * v_scale,
            ],
        );
    }
}

/// Computes causal GQA attention across all query heads serially (grouped 6:1 when `group_rep == 6`).
#[allow(clippy::too_many_arguments)]
#[inline]
fn attend_heads_serial(
    lcache: &LayerKvCache,
    q_i8: &[i8],
    q_scales: &[f32],
    num_heads: usize,
    num_kv_heads: usize,
    group_rep: usize,
    qk_dim: usize,
    v_dim: usize,
    attn_scale: f32,
    win_range: std::ops::RangeInclusive<usize>,
    win_len: usize,
    scores: &mut [f32],
    attn_out: &mut [f32],
) {
    if group_rep == 6 {
        let q_group_stride = 6 * qk_dim;
        let out_group_stride = 6 * v_dim;
        for kv_h in 0..num_kv_heads {
            attend_kv_group_6q(
                lcache,
                kv_h,
                &q_i8[kv_h * q_group_stride..(kv_h + 1) * q_group_stride],
                &q_scales[kv_h * 6..(kv_h + 1) * 6],
                attn_scale,
                win_range.clone(),
                win_len,
                scores,
                &mut attn_out[kv_h * out_group_stride..(kv_h + 1) * out_group_stride],
            );
        }
        return;
    }

    for qh in 0..num_heads {
        let kh = qh / group_rep;
        let q_head = &q_i8[qh * qk_dim..(qh + 1) * qk_dim];
        let q_scale_attn = q_scales[qh] * attn_scale;
        let sc = &mut scores[..win_len];
        for (idx, t) in win_range.clone().enumerate() {
            let slot = lcache.slot_for(t);
            let (k_q, k_scale) = lcache.k_head(slot, kh);
            sc[idx] = (dot_i8_i8(q_head, k_q) as f32) * (q_scale_attn * k_scale);
        }
        softmax_inplace(sc);
        let out_head = &mut attn_out[qh * v_dim..(qh + 1) * v_dim];
        for (idx, t) in win_range.clone().enumerate() {
            let slot = lcache.slot_for(t);
            let (v_q, v_scale) = lcache.v_head(slot, kh);
            axpy_f32_i8(out_head, v_q, sc[idx] * v_scale);
        }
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
fn fused_mhc_begin(
    mmap: &[u8],
    mhc: &MhcWeights,
    mhc_proj: &QMat,
    layer: usize,
    lane_idx: usize,
    stream: &[f32],
    d_model: usize,
    nx_scratch: &mut [f32],
    quant: &mut QuantizedActivation,
    u_out: &mut [f32],
) -> MhcStep {
    const LANES: usize = 4;
    const MHC_OUT: usize = LANES + LANES + LANES * LANES;
    debug_assert_eq!(stream.len(), LANES * d_model);
    debug_assert_eq!(nx_scratch.len(), LANES * d_model);
    debug_assert_eq!(u_out.len(), d_model);
    debug_assert_eq!(mhc_proj.rows, MHC_OUT);

    rms_norm_unscaled(stream, nx_scratch);
    quant.set(nx_scratch, mhc_proj.group_size);

    let mut out = [0.0f32; MHC_OUT];
    qmat_vec(mmap, mhc_proj, quant, &mut out);
    let pre = &out[..LANES];
    let post = &out[LANES..2 * LANES];
    let res = &out[2 * LANES..MHC_OUT];

    let lane = lane_idx % LANES;
    let a_pre = mhc.a_pre[layer];
    let a_post = mhc.a_post[layer];
    let a_res = mhc.a_res[layer];

    let mut h_pre = [0.0f32; LANES];
    let mut h_post = [0.0f32; LANES];
    for i in 0..LANES {
        let pre_bias = if i == lane { 4.0 } else { -4.0 };
        let post_bias = if i == lane { 0.0 } else { -4.0 };
        h_pre[i] = sigmoid(a_pre * pre[i] + mhc.b_pre[layer * LANES + i] + pre_bias);
        h_post[i] = 2.0 * sigmoid(a_post * post[i] + mhc.b_post[layer * LANES + i] + post_bias);
    }

    u_out.fill(0.0);
    for (i, &w) in h_pre.iter().enumerate() {
        let lane_slice = &stream[i * d_model..(i + 1) * d_model];
        axpy_f32(u_out, lane_slice, w);
    }

    let mut k = [[0.0f32; LANES]; LANES];
    let b_res_base = layer * LANES * LANES;
    for (i, row) in k.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            let idx = i * LANES + j;
            *cell = a_res * res[idx] + mhc.b_res[b_res_base + idx];
        }
    }
    let h_res = sinkhorn_4x4(k);

    MhcStep {
        h_pre,
        h_post,
        h_res,
    }
}

#[allow(clippy::too_many_arguments)]
fn batched_mhc_begin(
    mmap: &[u8],
    mhc: &MhcWeights,
    mhc_proj: &QMat,
    layer: usize,
    lane_idx: usize,
    streams: &[f32],
    acts: &[QuantizedActivation],
    d_model: usize,
    mhc_out: &mut [f32],
    u_out: &mut [f32],
    steps_out: &mut [MhcStep],
) {
    const LANES: usize = 4;
    const MHC_OUT: usize = LANES + LANES + LANES * LANES;
    let t_len = acts.len();
    let stream_dim = LANES * d_model;
    let lane = lane_idx % LANES;
    let a_pre = mhc.a_pre[layer];
    let a_post = mhc.a_post[layer];
    let a_res = mhc.a_res[layer];
    let b_res_base = layer * LANES * LANES;
    debug_assert_eq!(mhc_proj.rows, MHC_OUT);
    debug_assert!(mhc_out.len() >= t_len * MHC_OUT);

    qmat_mat(mmap, mhc_proj, acts, &mut mhc_out[..t_len * MHC_OUT]);

    let apply_token = |out_t: &[f32], s_t: &[f32], u_t: &mut [f32], step_out: &mut MhcStep| {
        let pre = &out_t[..LANES];
        let post = &out_t[LANES..2 * LANES];
        let res = &out_t[2 * LANES..MHC_OUT];

        let mut h_pre = [0.0f32; LANES];
        let mut h_post = [0.0f32; LANES];
        for i in 0..LANES {
            let pre_bias = if i == lane { 4.0 } else { -4.0 };
            let post_bias = if i == lane { 0.0 } else { -4.0 };
            h_pre[i] = sigmoid(a_pre * pre[i] + mhc.b_pre[layer * LANES + i] + pre_bias);
            h_post[i] = 2.0 * sigmoid(a_post * post[i] + mhc.b_post[layer * LANES + i] + post_bias);
        }

        u_t.fill(0.0);
        for (i, &w) in h_pre.iter().enumerate() {
            let lane_slice = &s_t[i * d_model..(i + 1) * d_model];
            axpy_f32(u_t, lane_slice, w);
        }

        let mut k = [[0.0f32; LANES]; LANES];
        for (i, row) in k.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let idx = i * LANES + j;
                *cell = a_res * res[idx] + mhc.b_res[b_res_base + idx];
            }
        }
        let h_res = sinkhorn_4x4(k);
        *step_out = MhcStep {
            h_pre,
            h_post,
            h_res,
        };
    };

    if t_len >= PARALLEL_PREFILL_TOKEN_THRESHOLD && rayon::current_num_threads() > 1 {
        mhc_out[..t_len * MHC_OUT]
            .par_chunks(MHC_OUT)
            .zip(streams[..t_len * stream_dim].par_chunks(stream_dim))
            .zip(u_out[..t_len * d_model].par_chunks_mut(d_model))
            .zip(steps_out[..t_len].par_iter_mut())
            .for_each(|(((out_t, s_t), u_t), step_out)| {
                apply_token(out_t, s_t, u_t, step_out);
            });
    } else {
        for ti in 0..t_len {
            apply_token(
                &mhc_out[ti * MHC_OUT..(ti + 1) * MHC_OUT],
                &streams[ti * stream_dim..(ti + 1) * stream_dim],
                &mut u_out[ti * d_model..(ti + 1) * d_model],
                &mut steps_out[ti],
            );
        }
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
    #[cfg_attr(miri, ignore = "requires local model file and mmap")]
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

    fn make_test_qmat(mmap: &mut Vec<u8>, rows: usize, cols: usize, bits: u8, seed: usize) -> QMat {
        let group_size = 128usize;
        let n_groups = cols.div_ceil(group_size);
        let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
        // Insert a non-zero gap between matrices to exercise non-contiguous fusion.
        mmap.extend_from_slice(&[0xA5, 0x5A, 0xC3, 0x3C]);
        let data_offset = mmap.len();
        for r in 0..rows {
            for b in 0..row_bytes {
                let v = ((r.wrapping_mul(37) ^ b.wrapping_mul(19) ^ seed.wrapping_mul(13)) & 0xFF)
                    as u8;
                mmap.push(v);
            }
        }
        let mut table = [0i8; 16];
        let entries = 1usize << bits;
        for (i, slot) in table.iter_mut().enumerate().take(entries) {
            let val = i32::from(i as u8) * 17 - 60;
            *slot = val.clamp(-127, 127) as i8;
        }
        let mut nf = Vec::with_capacity(rows * n_groups);
        for r in 0..rows {
            for g in 0..n_groups {
                let scale = 0.01 + (((r * 7 + g * 13 + seed) % 29) as f32) * 0.0025;
                nf.push(scale);
            }
        }
        let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);
        QMat {
            rows,
            cols,
            group_size,
            bits,
            n_groups,
            row_bytes,
            data_offset,
            owned_indices: None,
            table,
            nf,
            nf_tiled4,
        }
    }

    fn assert_bits_eq(actual: &[f32], expected: &[f32], label: &str) {
        assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
        for (i, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
            assert_eq!(
                a.to_bits(),
                b.to_bits(),
                "{label}: bit mismatch at index {i} ({a} vs {b})"
            );
        }
    }

    #[test]
    #[allow(clippy::similar_names, clippy::too_many_lines)]
    fn fused_qkvg_and_engram_kv_match_unfused_bit_identically() {
        #[cfg(miri)]
        let (cols, q_rows, k_rows, v_rows, g_rows, t_len) = (128usize, 24, 8, 16, 32, 5);
        #[cfg(not(miri))]
        let (cols, q_rows, k_rows, v_rows, g_rows, t_len) = (768usize, 576, 96, 128, 768, 20);
        let k_end = q_rows + k_rows;
        let v_end = k_end + v_rows;
        let qkvg_rows = v_end + g_rows;
        let ekv_rows = 2 * cols;

        let mut mmap = Vec::new();
        let q_proj = make_test_qmat(&mut mmap, q_rows, cols, 2, 1);
        let k_proj = make_test_qmat(&mut mmap, k_rows, cols, 2, 2);
        let v_proj = make_test_qmat(&mut mmap, v_rows, cols, 2, 3);
        let gate_proj = make_test_qmat(&mut mmap, g_rows, cols, 2, 4);
        let qkvg_proj = QMat::concat_rows(&mmap, &[&q_proj, &k_proj, &v_proj, &gate_proj])
            .expect("fuse qkvg_proj");
        assert_eq!(qkvg_proj.rows, qkvg_rows);
        assert_eq!(qkvg_proj.cols, cols);

        let key_proj = make_test_qmat(&mut mmap, cols, cols, 2, 5);
        let val_proj = make_test_qmat(&mut mmap, cols, cols, 2, 6);
        let engram_kv_proj =
            QMat::concat_rows(&mmap, &[&key_proj, &val_proj]).expect("fuse engram_kv_proj");
        assert_eq!(engram_kv_proj.rows, ekv_rows);
        assert_eq!(engram_kv_proj.cols, cols);

        // Prepare activation frames (> 16 in non-Miri to exercise parallel qmat_mat as well as qmat_vec).
        let mut acts = Vec::with_capacity(t_len);
        for ti in 0..t_len {
            let input: Vec<f32> = (0..cols)
                .map(|c| (((ti * 23 + c * 11) % 97) as f32 - 48.0) * 0.03)
                .collect();
            let mut act = QuantizedActivation::default();
            act.set(&input, 128);
            acts.push(act);
        }

        // Decode (M=1 qmat_vec) parity for qkvg_proj.
        let mut fused_qkvg_vec = vec![0.0f32; qkvg_rows];
        let mut ref_q = vec![0.0f32; q_rows];
        let mut ref_k = vec![0.0f32; k_rows];
        let mut ref_v = vec![0.0f32; v_rows];
        let mut ref_g = vec![0.0f32; g_rows];
        qmat_vec(&mmap, &qkvg_proj, &acts[0], &mut fused_qkvg_vec);
        qmat_vec(&mmap, &q_proj, &acts[0], &mut ref_q);
        qmat_vec(&mmap, &k_proj, &acts[0], &mut ref_k);
        qmat_vec(&mmap, &v_proj, &acts[0], &mut ref_v);
        qmat_vec(&mmap, &gate_proj, &acts[0], &mut ref_g);
        assert_bits_eq(&fused_qkvg_vec[..q_rows], &ref_q, "decode qkvg q");
        assert_bits_eq(&fused_qkvg_vec[q_rows..k_end], &ref_k, "decode qkvg k");
        assert_bits_eq(&fused_qkvg_vec[k_end..v_end], &ref_v, "decode qkvg v");
        assert_bits_eq(
            &fused_qkvg_vec[v_end..qkvg_rows],
            &ref_g,
            "decode qkvg gate",
        );

        // Prefill (qmat_mat) parity for qkvg_proj.
        let mut fused_qkvg_mat = vec![0.0f32; t_len * qkvg_rows];
        let mut ref_q_mat = vec![0.0f32; t_len * q_rows];
        let mut ref_k_mat = vec![0.0f32; t_len * k_rows];
        let mut ref_v_mat = vec![0.0f32; t_len * v_rows];
        let mut ref_g_mat = vec![0.0f32; t_len * g_rows];
        qmat_mat(&mmap, &qkvg_proj, &acts, &mut fused_qkvg_mat);
        qmat_mat(&mmap, &q_proj, &acts, &mut ref_q_mat);
        qmat_mat(&mmap, &k_proj, &acts, &mut ref_k_mat);
        qmat_mat(&mmap, &v_proj, &acts, &mut ref_v_mat);
        qmat_mat(&mmap, &gate_proj, &acts, &mut ref_g_mat);
        for ti in 0..t_len {
            let row = &fused_qkvg_mat[ti * qkvg_rows..(ti + 1) * qkvg_rows];
            assert_bits_eq(
                &row[..q_rows],
                &ref_q_mat[ti * q_rows..(ti + 1) * q_rows],
                "prefill q",
            );
            assert_bits_eq(
                &row[q_rows..k_end],
                &ref_k_mat[ti * k_rows..(ti + 1) * k_rows],
                "prefill k",
            );
            assert_bits_eq(
                &row[k_end..v_end],
                &ref_v_mat[ti * v_rows..(ti + 1) * v_rows],
                "prefill v",
            );
            assert_bits_eq(
                &row[v_end..qkvg_rows],
                &ref_g_mat[ti * g_rows..(ti + 1) * g_rows],
                "prefill gate",
            );
        }

        // Decode & Prefill parity for engram_kv_proj.
        let mut fused_ekv_vec = vec![0.0f32; ekv_rows];
        let mut ref_ek = vec![0.0f32; cols];
        let mut ref_ev = vec![0.0f32; cols];
        qmat_vec(&mmap, &engram_kv_proj, &acts[0], &mut fused_ekv_vec);
        qmat_vec(&mmap, &key_proj, &acts[0], &mut ref_ek);
        qmat_vec(&mmap, &val_proj, &acts[0], &mut ref_ev);
        assert_bits_eq(&fused_ekv_vec[..cols], &ref_ek, "decode engram key");
        assert_bits_eq(&fused_ekv_vec[cols..ekv_rows], &ref_ev, "decode engram val");

        let mut fused_ekv_mat = vec![0.0f32; t_len * ekv_rows];
        let mut ref_ek_mat = vec![0.0f32; t_len * cols];
        let mut ref_ev_mat = vec![0.0f32; t_len * cols];
        qmat_mat(&mmap, &engram_kv_proj, &acts, &mut fused_ekv_mat);
        qmat_mat(&mmap, &key_proj, &acts, &mut ref_ek_mat);
        qmat_mat(&mmap, &val_proj, &acts, &mut ref_ev_mat);
        for ti in 0..t_len {
            let row = &fused_ekv_mat[ti * ekv_rows..(ti + 1) * ekv_rows];
            assert_bits_eq(
                &row[..cols],
                &ref_ek_mat[ti * cols..(ti + 1) * cols],
                "prefill engram key",
            );
            assert_bits_eq(
                &row[cols..ekv_rows],
                &ref_ev_mat[ti * cols..(ti + 1) * cols],
                "prefill engram val",
            );
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn fused_mhc_begin_and_batched_match_unfused_bit_identically() {
        #[cfg(miri)]
        let (num_layers, d_model, t_len) = (2usize, 32usize, 5usize);
        #[cfg(not(miri))]
        let (num_layers, d_model, t_len) = (4usize, 768usize, 20usize);
        let lanes = 4usize;
        let stream_dim = lanes * d_model;

        let mut mmap = Vec::new();
        let phi_pre = make_test_qmat(&mut mmap, num_layers * lanes, stream_dim, 4, 10);
        let phi_post = make_test_qmat(&mut mmap, num_layers * lanes, stream_dim, 4, 20);
        let phi_res = make_test_qmat(&mut mmap, num_layers * lanes * lanes, stream_dim, 4, 30);

        let mhc = MhcWeights {
            a_pre: [0.15, 0.25, 0.35, 0.45][..num_layers].to_vec(),
            a_post: [0.20, 0.30, 0.40, 0.50][..num_layers].to_vec(),
            a_res: [0.10, 0.20, 0.30, 0.40][..num_layers].to_vec(),
            b_pre: (0..num_layers * lanes)
                .map(|i| (i as f32 - 7.5) * 0.05)
                .collect(),
            b_post: (0..num_layers * lanes)
                .map(|i| (i as f32 - 6.5) * 0.04)
                .collect(),
            b_res: (0..num_layers * lanes * lanes)
                .map(|i| ((i % 13) as f32 - 6.0) * 0.08)
                .collect(),
            phi_pre,
            phi_post,
            phi_res,
        };

        let mut streams = vec![0.0f32; t_len * stream_dim];
        for (i, v) in streams.iter_mut().enumerate() {
            *v = (((i * 19) % 89) as f32 - 44.0) * 0.02;
        }

        for layer in 0..num_layers {
            let mhc_proj = QMat::concat_row_slices(
                &mmap,
                &[
                    (&mhc.phi_pre, layer * lanes, lanes),
                    (&mhc.phi_post, layer * lanes, lanes),
                    (&mhc.phi_res, layer * lanes * lanes, lanes * lanes),
                ],
            )
            .expect("fuse mhc_proj");
            assert_eq!(mhc_proj.rows, 24);
            assert_eq!(mhc_proj.cols, stream_dim);

            let lane_idx = layer + 1;
            let mut acts = vec![QuantizedActivation::default(); t_len];
            let mut nx = vec![0.0f32; stream_dim];
            for ti in 0..t_len {
                let s = &streams[ti * stream_dim..(ti + 1) * stream_dim];
                rms_norm_unscaled(s, &mut nx);
                acts[ti].set(&nx, mhc_proj.group_size);
            }

            let mut mhc_out = vec![0.0f32; t_len * 24];
            let mut u_batched = vec![0.0f32; t_len * d_model];
            let mut steps_batched = vec![
                MhcStep {
                    h_pre: [0.0; 4],
                    h_post: [0.0; 4],
                    h_res: [[0.0; 4]; 4],
                };
                t_len
            ];
            batched_mhc_begin(
                &mmap,
                &mhc,
                &mhc_proj,
                layer,
                lane_idx,
                &streams,
                &acts,
                d_model,
                &mut mhc_out,
                &mut u_batched,
                &mut steps_batched,
            );

            let mut quant = QuantizedActivation::default();
            let mut u_ref = vec![0.0f32; d_model];
            let mut u_fused = vec![0.0f32; d_model];
            let mut mhc_vec = [0.0f32; 24];
            let mut ref_pre = [0.0f32; 4];
            let mut ref_post = [0.0f32; 4];
            let mut ref_res = [0.0f32; 16];
            for ti in 0..t_len {
                // Verify raw fused mhc_proj projection is bit-identical to unfused slices.
                qmat_vec(&mmap, &mhc_proj, &acts[ti], &mut mhc_vec);
                qmat_vec_slice(
                    &mmap,
                    &mhc.phi_pre,
                    layer * lanes,
                    lanes,
                    &acts[ti],
                    &mut ref_pre,
                );
                qmat_vec_slice(
                    &mmap,
                    &mhc.phi_post,
                    layer * lanes,
                    lanes,
                    &acts[ti],
                    &mut ref_post,
                );
                qmat_vec_slice(
                    &mmap,
                    &mhc.phi_res,
                    layer * lanes * lanes,
                    lanes * lanes,
                    &acts[ti],
                    &mut ref_res,
                );
                assert_bits_eq(&mhc_vec[..4], &ref_pre, "decode mhc_proj pre");
                assert_bits_eq(&mhc_vec[4..8], &ref_post, "decode mhc_proj post");
                assert_bits_eq(&mhc_vec[8..24], &ref_res, "decode mhc_proj res");
                assert_bits_eq(
                    &mhc_out[ti * 24..ti * 24 + 4],
                    &ref_pre,
                    "prefill mhc_proj pre",
                );
                assert_bits_eq(
                    &mhc_out[ti * 24 + 4..ti * 24 + 8],
                    &ref_post,
                    "prefill mhc_proj post",
                );
                assert_bits_eq(
                    &mhc_out[ti * 24 + 8..(ti + 1) * 24],
                    &ref_res,
                    "prefill mhc_proj res",
                );

                let s = &streams[ti * stream_dim..(ti + 1) * stream_dim];
                let step_ref = cact_core::kernels::mhc_begin(
                    &mmap, &mhc, layer, lane_idx, s, d_model, &mut nx, &mut quant, &mut u_ref,
                );
                let step_fused = fused_mhc_begin(
                    &mmap,
                    &mhc,
                    &mhc_proj,
                    layer,
                    lane_idx,
                    s,
                    d_model,
                    &mut nx,
                    &mut quant,
                    &mut u_fused,
                );

                assert_bits_eq(&u_fused, &u_ref, "fused_mhc_begin u");
                assert_bits_eq(
                    &u_batched[ti * d_model..(ti + 1) * d_model],
                    &u_ref,
                    "batched_mhc_begin u",
                );
                assert_bits_eq(&step_fused.h_pre, &step_ref.h_pre, "fused h_pre");
                assert_bits_eq(&step_fused.h_post, &step_ref.h_post, "fused h_post");
                assert_bits_eq(&steps_batched[ti].h_pre, &step_ref.h_pre, "batched h_pre");
                assert_bits_eq(
                    &steps_batched[ti].h_post,
                    &step_ref.h_post,
                    "batched h_post",
                );
                for r in 0..lanes {
                    assert_bits_eq(
                        &step_fused.h_res[r],
                        &steps_batched[ti].h_res[r],
                        "fused vs batched h_res",
                    );
                    for c in 0..lanes {
                        let diff = (step_fused.h_res[r][c] - step_ref.h_res[r][c]).abs();
                        assert!(
                            diff <= 1e-6,
                            "fused vs cact_core mhc_begin h_res[{r}][{c}] diff={diff}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires local model file and mmap")]
    #[allow(clippy::similar_names)]
    fn fused_model_projections_match_archive_weights_bit_identically_if_model_present() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
        if !path.exists() {
            return;
        }

        let model = NeedleModel::from_file(&path).expect("load needle3.cact");
        let archive = model.archive();
        let mmap = model.raw_bytes();
        let h = model.header();

        let input_768: Vec<f32> = (0..h.d_model)
            .map(|c| ((c * 17) % 61) as f32 * 0.02 - 0.6)
            .collect();
        let mut act_768 = QuantizedActivation::default();
        act_768.set(&input_768, 128);

        let stream_3072: Vec<f32> = (0..h.mhc_lanes * h.d_model)
            .map(|c| ((c * 13) % 73) as f32 * 0.015 - 0.5)
            .collect();
        let mut act_3072 = QuantizedActivation::default();
        act_3072.set(&stream_3072, 128);

        // Verify all 20 decoder layers' qkvg_proj [1568, 768] and mhc_proj [24, 3072].
        let mut fused_qkvg = vec![0.0f32; 1568];
        let mut ref_q = vec![0.0f32; 576];
        let mut ref_k = vec![0.0f32; 96];
        let mut ref_v = vec![0.0f32; 128];
        let mut ref_g = vec![0.0f32; 768];
        let mut fused_mhc = vec![0.0f32; 24];
        let mut ref_pre = [0.0f32; 4];
        let mut ref_post = [0.0f32; 4];
        let mut ref_res = [0.0f32; 16];

        for l in 0..h.num_layers {
            let blk = &archive.decoder_blocks[l];
            let qkvg_proj = model.fused_qkvg_proj(l);
            assert_eq!((qkvg_proj.rows, qkvg_proj.cols), (1568, 768));
            qmat_vec(mmap, qkvg_proj, &act_768, &mut fused_qkvg);
            qmat_vec(mmap, &blk.q_proj, &act_768, &mut ref_q);
            qmat_vec(mmap, &blk.k_proj, &act_768, &mut ref_k);
            qmat_vec(mmap, &blk.v_proj, &act_768, &mut ref_v);
            qmat_vec(mmap, &blk.gate_proj, &act_768, &mut ref_g);
            assert_bits_eq(&fused_qkvg[..576], &ref_q, "model qkvg q");
            assert_bits_eq(&fused_qkvg[576..672], &ref_k, "model qkvg k");
            assert_bits_eq(&fused_qkvg[672..800], &ref_v, "model qkvg v");
            assert_bits_eq(&fused_qkvg[800..1568], &ref_g, "model qkvg gate");

            let mhc_proj = model.fused_mhc_proj(l);
            assert_eq!((mhc_proj.rows, mhc_proj.cols), (24, 3072));
            qmat_vec(mmap, mhc_proj, &act_3072, &mut fused_mhc);
            qmat_vec_slice(
                mmap,
                &archive.decoder_mhc.phi_pre,
                l * 4,
                4,
                &act_3072,
                &mut ref_pre,
            );
            qmat_vec_slice(
                mmap,
                &archive.decoder_mhc.phi_post,
                l * 4,
                4,
                &act_3072,
                &mut ref_post,
            );
            qmat_vec_slice(
                mmap,
                &archive.decoder_mhc.phi_res,
                l * 16,
                16,
                &act_3072,
                &mut ref_res,
            );
            assert_bits_eq(&fused_mhc[..4], &ref_pre, "model mhc pre");
            assert_bits_eq(&fused_mhc[4..8], &ref_post, "model mhc post");
            assert_bits_eq(&fused_mhc[8..24], &ref_res, "model mhc res");
        }

        // Verify all 5 engram sites' engram_kv_proj [1536, 768].
        let mut fused_ekv = vec![0.0f32; 1536];
        let mut ref_ek = vec![0.0f32; 768];
        let mut ref_ev = vec![0.0f32; 768];
        for (site_idx, site) in archive.engrams.iter().enumerate() {
            let ekv_proj = model.fused_engram_kv_proj(site_idx);
            assert_eq!((ekv_proj.rows, ekv_proj.cols), (1536, 768));
            qmat_vec(mmap, ekv_proj, &act_768, &mut fused_ekv);
            qmat_vec(mmap, &site.key_proj, &act_768, &mut ref_ek);
            qmat_vec(mmap, &site.value_proj, &act_768, &mut ref_ev);
            assert_bits_eq(&fused_ekv[..768], &ref_ek, "model engram key");
            assert_bits_eq(&fused_ekv[768..1536], &ref_ev, "model engram val");
        }
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn parallel_prefill_stages_match_serial_across_batch_sizes_1_to_65() {
        #[cfg(miri)]
        let d_model = 128usize;
        #[cfg(not(miri))]
        let d_model = 768usize;
        let lanes = 4usize;
        let stream_dim = lanes * d_model;
        #[cfg(miri)]
        let batch_sizes: Vec<usize> = vec![1, 2, 3, 4, 8, 17];
        #[cfg(not(miri))]
        let batch_sizes: Vec<usize> = (1..=65).collect();
        let max_t = *batch_sizes.last().expect("non-empty batch_sizes");

        let mut mmap = Vec::new();
        let phi_pre = make_test_qmat(&mut mmap, lanes, stream_dim, 4, 41);
        let phi_post = make_test_qmat(&mut mmap, lanes, stream_dim, 4, 42);
        let phi_res = make_test_qmat(&mut mmap, lanes * lanes, stream_dim, 4, 43);
        let mhc = MhcWeights {
            a_pre: vec![0.22],
            a_post: vec![0.31],
            a_res: vec![0.17],
            b_pre: vec![-0.1, 0.05, 0.12, -0.04],
            b_post: vec![0.08, -0.11, 0.03, 0.09],
            b_res: (0..lanes * lanes)
                .map(|i| ((i % 7) as f32 - 3.0) * 0.06)
                .collect(),
            phi_pre,
            phi_post,
            phi_res,
        };
        let mhc_proj = QMat::concat_row_slices(
            &mmap,
            &[
                (&mhc.phi_pre, 0, lanes),
                (&mhc.phi_post, 0, lanes),
                (&mhc.phi_res, 0, lanes * lanes),
            ],
        )
        .expect("fuse mhc_proj");

        let norm_in: Vec<f32> = (0..d_model)
            .map(|c| (((c * 13) % 41) as f32 - 20.0) * 0.01)
            .collect();
        let streams_all: Vec<f32> = (0..max_t * stream_dim)
            .map(|i| (((i * 29 + 7) % 101) as f32 - 50.0) * 0.015)
            .collect();
        let keys_all: Vec<f32> = (0..max_t * d_model)
            .map(|i| (((i * 17 + 3) % 83) as f32 - 41.0) * 0.02)
            .collect();
        let vals_all: Vec<f32> = (0..max_t * d_model)
            .map(|i| (((i * 11 + 5) % 79) as f32 - 39.0) * 0.02)
            .collect();
        let gates_all: Vec<f32> = (0..max_t * d_model)
            .map(|i| (((i * 19 + 1) % 71) as f32 - 35.0) * 0.03)
            .collect();

        // Precompute single-token reference outputs for all 65 tokens.
        let inv_sqrt_d = 1.0 / (d_model as f64).sqrt();
        let d_model_f64 = d_model as f64;
        let mut ref_u = vec![0.0f32; max_t * d_model];
        let mut ref_steps = Vec::with_capacity(max_t);
        let mut ref_x = vec![0.0f32; max_t * d_model];
        let mut ref_qkvg_acts = vec![QuantizedActivation::default(); max_t];
        let mut ref_attn_out = vec![0.0f32; max_t * d_model];
        let mut ref_out_acts = vec![QuantizedActivation::default(); max_t];
        let mut nx_one = vec![0.0f32; stream_dim];
        let mut h_norm_one = vec![0.0f32; d_model];
        let mut q_one = QuantizedActivation::default();

        for ti in 0..max_t {
            let s_t = &streams_all[ti * stream_dim..(ti + 1) * stream_dim];
            let u_t = &mut ref_u[ti * d_model..(ti + 1) * d_model];
            let step = fused_mhc_begin(
                &mmap,
                &mhc,
                &mhc_proj,
                0,
                1,
                s_t,
                d_model,
                &mut nx_one,
                &mut q_one,
                u_t,
            );
            ref_steps.push(step);

            let x_t = &mut ref_x[ti * d_model..(ti + 1) * d_model];
            x_t.copy_from_slice(u_t);
            let k_t = &keys_all[ti * d_model..(ti + 1) * d_model];
            let v_t = &vals_all[ti * d_model..(ti + 1) * d_model];
            let alpha = engram_gate_alpha(u_t, k_t, d_model_f64, inv_sqrt_d);
            axpy_f32(x_t, v_t, alpha);
            zc_rms_norm(x_t, &norm_in, &mut h_norm_one);
            ref_qkvg_acts[ti].set(&h_norm_one, 128);

            let attn_t = &mut ref_attn_out[ti * d_model..(ti + 1) * d_model];
            attn_t.copy_from_slice(x_t);
            let gate_t = &gates_all[ti * d_model..(ti + 1) * d_model];
            mul_sigmoid_slice(attn_t, gate_t);
            ref_out_acts[ti].set(attn_t, 128);
        }

        // Verify every batch size 1..=65 (covering 1,2,3,4,7,8,12,18,31,32,64,65).
        let mut nx_buf = vec![0.0f32; max_t * stream_dim];
        let mut acts = vec![QuantizedActivation::default(); max_t];
        let mut mhc_out = vec![0.0f32; max_t * 24];
        let mut u_buf = vec![0.0f32; max_t * d_model];
        let mut x_buf = vec![0.0f32; max_t * d_model];
        let mut attn_buf = vec![0.0f32; max_t * d_model];
        let mut steps_buf = vec![
            MhcStep {
                h_pre: [0.0; 4],
                h_post: [0.0; 4],
                h_res: [[0.0; 4]; 4],
            };
            max_t
        ];

        for &t_len in &batch_sizes {
            // Parallel mHC norm + act.set
            streams_all[..t_len * stream_dim]
                .par_chunks(stream_dim)
                .zip(nx_buf[..t_len * stream_dim].par_chunks_mut(stream_dim))
                .zip(acts[..t_len].par_iter_mut())
                .for_each(|((s_t, nx_t), act)| {
                    rms_norm_unscaled(s_t, nx_t);
                    act.set(nx_t, mhc_proj.group_size);
                });

            batched_mhc_begin(
                &mmap,
                &mhc,
                &mhc_proj,
                0,
                1,
                &streams_all[..t_len * stream_dim],
                &acts[..t_len],
                d_model,
                &mut mhc_out[..t_len * 24],
                &mut u_buf[..t_len * d_model],
                &mut steps_buf[..t_len],
            );

            assert_bits_eq(
                &u_buf[..t_len * d_model],
                &ref_u[..t_len * d_model],
                "batched_mhc_begin u",
            );
            for ti in 0..t_len {
                assert_bits_eq(&steps_buf[ti].h_pre, &ref_steps[ti].h_pre, "h_pre");
                assert_bits_eq(&steps_buf[ti].h_post, &ref_steps[ti].h_post, "h_post");
                for r in 0..lanes {
                    assert_bits_eq(&steps_buf[ti].h_res[r], &ref_steps[ti].h_res[r], "h_res");
                }
            }

            // Parallel fused engram gate + QKVG zc_rms_norm + act.set
            x_buf[..t_len * d_model].copy_from_slice(&u_buf[..t_len * d_model]);
            x_buf[..t_len * d_model]
                .par_chunks_mut(d_model)
                .zip(u_buf[..t_len * d_model].par_chunks(d_model))
                .zip(keys_all[..t_len * d_model].par_chunks(d_model))
                .zip(vals_all[..t_len * d_model].par_chunks(d_model))
                .zip(nx_buf[..t_len * d_model].par_chunks_mut(d_model))
                .zip(acts[..t_len].par_iter_mut())
                .for_each(|(((((x_t, u_t), k_t), v_t), h_norm_t), act)| {
                    let alpha = engram_gate_alpha(u_t, k_t, d_model_f64, inv_sqrt_d);
                    axpy_f32(x_t, v_t, alpha);
                    zc_rms_norm(x_t, &norm_in, h_norm_t);
                    act.set(h_norm_t, 128);
                });
            assert_bits_eq(&x_buf[..t_len * d_model], &ref_x[..t_len * d_model], "x");
            for ti in 0..t_len {
                assert_eq!(acts[ti].q, ref_qkvg_acts[ti].q, "qkvg act q t={t_len}");
                assert_bits_eq(
                    &acts[ti].scales,
                    &ref_qkvg_acts[ti].scales,
                    "qkvg act scales",
                );
            }

            // Parallel attention gate multiply + out_proj act.set
            attn_buf[..t_len * d_model].copy_from_slice(&x_buf[..t_len * d_model]);
            attn_buf[..t_len * d_model]
                .par_chunks_mut(d_model)
                .zip(gates_all[..t_len * d_model].par_chunks(d_model))
                .zip(acts[..t_len].par_iter_mut())
                .for_each(|((attn_t, gate_t), act)| {
                    mul_sigmoid_slice(attn_t, gate_t);
                    act.set(attn_t, 128);
                });
            assert_bits_eq(
                &attn_buf[..t_len * d_model],
                &ref_attn_out[..t_len * d_model],
                "attn_out",
            );
            for ti in 0..t_len {
                assert_eq!(acts[ti].q, ref_out_acts[ti].q, "out act q t={t_len}");
                assert_bits_eq(&acts[ti].scales, &ref_out_acts[ti].scales, "out act scales");
            }
        }
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires local model file and mmap")]
    fn batched_prefill_matches_sequential_across_batch_sizes_and_438_tokens_if_model_present() {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
        if !path.exists() {
            return;
        }

        let model = NeedleModel::from_file(&path).expect("load needle3.cact");
        let layers = model.active_layers(4).expect("active layers");
        let base_prompt = "<s><|im_start|>system\nYou are a helpful Home Assistant voice assistant.<|im_end|>\n\
            <|im_start|>user\nTurn on the kitchen lights, set the living room thermostat to 72 degrees, \
            and check whether the garage door and front door are closed.<|im_end|>\n";
        let base_tokens = model.tokenizer().encode_prompt(base_prompt);
        let mut full_438 = Vec::with_capacity(438);
        while full_438.len() < 438 {
            let take = (438 - full_438.len()).min(base_tokens.len());
            full_438.extend_from_slice(&base_tokens[..take]);
        }
        assert_eq!(full_438.len(), 438);

        let serial_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(1)
            .build()
            .expect("single-thread rayon pool");
        let mut ws = model.new_workspace();

        // Check representative batch sizes across 1..=65 plus full 438-token prompt.
        let batch_sizes = [1usize, 2, 3, 4, 7, 8, 12, 18, 31, 32, 64, 65, 438];
        for &t_len in &batch_sizes {
            let tokens = &full_438[..t_len];

            // Multi-threaded batched prefill.
            let mut cache_par = model.new_kv_cache_with_max_seq(t_len + 4);
            let logits_par = prefill(&model, &layers, &mut cache_par, tokens, &mut ws)
                .expect("parallel prefill")
                .to_vec();

            // Single-threaded batched prefill: must be bit-for-bit identical.
            let logits_1t = serial_pool.install(|| {
                let mut cache_1t = model.new_kv_cache_with_max_seq(t_len + 4);
                prefill(&model, &layers, &mut cache_1t, tokens, &mut ws)
                    .expect("1-thread prefill")
                    .to_vec()
            });
            assert_bits_eq(
                &logits_par,
                &logits_1t,
                &format!("parallel vs 1-thread prefill t_len={t_len}"),
            );

            // Single-token sequential decode_step reference.
            let mut cache_seq = model.new_kv_cache_with_max_seq(t_len + 4);
            for &tok in &tokens[..t_len - 1] {
                decode_step(&model, &layers, &mut cache_seq, tok, false, &mut ws)
                    .expect("seq step");
            }
            let logits_seq = decode_step(
                &model,
                &layers,
                &mut cache_seq,
                tokens[t_len - 1],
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
            for (&a, &b) in logits_par.iter().zip(logits_seq.iter()) {
                dot += f64::from(a) * f64::from(b);
                n1 += f64::from(a) * f64::from(a);
                n2 += f64::from(b) * f64::from(b);
                max_diff = max_diff.max((a - b).abs());
            }
            let cos = dot / (n1.sqrt() * n2.sqrt());
            assert!(
                cos > 0.999_99,
                "t_len={t_len}: batched vs seq cosine={cos}, max_diff={max_diff}"
            );
            assert_eq!(
                argmax(&logits_par),
                argmax(&logits_seq),
                "t_len={t_len}: batched vs seq top-1 mismatch"
            );
        }
    }

    #[test]
    fn detect_repeating_tail_catches_periodic_cycles_without_false_positives() {
        // Normal non-repeating sequence.
        assert_eq!(
            detect_repeating_tail(&[10, 20, 30, 40, 50, 60], 3, 32),
            None
        );

        // Short single-token runs (< 6) do not trigger (e.g. "...", "0000").
        assert_eq!(detect_repeating_tail(&[42, 42, 42, 42, 42], 3, 32), None);
        assert_eq!(
            detect_repeating_tail(&[1, 2, 42, 42, 42, 42, 42, 42], 3, 32),
            Some(1)
        );

        // Two repeats of a multi-token cycle do not trigger (requires 3).
        assert_eq!(
            detect_repeating_tail(&[10, 11, 12, 10, 11, 12], 3, 32),
            None
        );

        // Three consecutive repeats of a period-3 cycle trigger.
        assert_eq!(
            detect_repeating_tail(&[99, 10, 11, 12, 10, 11, 12, 10, 11, 12], 3, 32),
            Some(3)
        );

        // Three consecutive repeats of a period-6 cycle (e.g. `, area 'Hallway'`) trigger.
        let mut seq = vec![1, 2, 3];
        for _ in 0..3 {
            seq.extend_from_slice(&[10, 20, 30, 40, 50, 60]);
        }
        assert_eq!(detect_repeating_tail(&seq, 3, 32), Some(6));
    }

    #[test]
    fn detect_ngram_loop_catches_jittery_alternating_loops() {
        // Normal reasoning trace has no 4-gram repeated 4 times in 64 tokens.
        let normal: Vec<u32> = (100..150).collect();
        assert!(!detect_ngram_loop(&normal, 4, 4, 64));

        // Alternating jittery loop: A B A C A D A (same 4-gram appears 4 times in window).
        let mut jittery = Vec::new();
        jittery.extend_from_slice(&[10, 20, 30, 40, 50, 51]);
        jittery.extend_from_slice(&[10, 20, 30, 40, 60, 61]);
        jittery.extend_from_slice(&[10, 20, 30, 40, 70, 71]);
        jittery.extend_from_slice(&[10, 20, 30, 40]);
        assert!(detect_ngram_loop(&jittery, 4, 4, 64));
        assert!(is_unconstrained_loop(&jittery));
    }
}
