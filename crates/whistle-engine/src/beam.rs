//! 5-beam search decoder with loop braking, length normalization, and keyword biasing.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::cact::{CactModel, LANG_TOKEN_BASE, TEXT_VOCAB_SIZE};
use crate::decoder::{
    BeamCache, BeamStepTarget, DecoderScratch, DecoderWorkspace, LogitMode,
    active_layers_for_depth, decoder_step, decoder_step_batch_prepare_logits,
    decoder_step_prepare_logits,
};
use crate::encoder::CrossAttentionCache;
use crate::kernels::{QuantizedActivation, log_sum_exp, qmat_mat_slice, qmat_mat_slice_serial};
use crate::keywords::{KeywordAutomaton, KeywordState};
use crate::trace::{BeamHypothesisTrace, KeywordHit};
use crate::{Language, Result, Transcript, WhistleError};

/// Opt-in trace captured from a single beam search run.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct BeamSearchTrace {
    /// Ranked final beam hypotheses (best hypothesis first).
    pub beams: Vec<BeamHypothesisTrace>,
    /// Exact [`KeywordAutomaton`] matches and bonuses on the winning hypothesis.
    pub keyword_hits: Vec<KeywordHit>,
}

#[derive(Debug, Clone)]
struct FinishedBeam {
    tokens: Vec<u32>,
    raw_score: f64,
    norm_score: f64,
    ended_with_eos: bool,
}

#[inline]
fn check_stop(cancel: Option<&AtomicBool>, early_stop: Option<&AtomicBool>) -> Result<()> {
    if cancel.is_some_and(|c| c.load(Ordering::Relaxed))
        || early_stop.is_some_and(|s| s.load(Ordering::Relaxed))
    {
        return Err(WhistleError::Cancelled);
    }
    Ok(())
}

/// Number of live hypotheses maintained by Whistle's beam search.
pub const BEAM_WIDTH: usize = 5;

/// Number of top text-token continuations proposed per live beam at each step.
pub const PER_BEAM: usize = 6;

/// Maximum n-gram period checked by the loop brake (`1..=8` tokens repeated 4 times).
const LOOP_MAX_PERIOD: usize = 8;

/// Repetition threshold for the loop brake (4 consecutive identical copies at the tail).
const LOOP_REPEATS: usize = 4;

#[derive(Debug, Clone)]
struct Beam {
    cache_slot: usize,
    next_input: u32,
    score: f64,
    tokens: Vec<u32>,
    kw_state: KeywordState,
}

#[derive(Debug, Clone, Copy)]
struct Proposal {
    beam_idx: usize,
    token: u32,
    score: f64,
    kw_state: KeywordState,
}

/// Checks whether the tail of `tokens` repeats any sequence of `1..=8` tokens 4 times.
///
/// If a loop of period `p` is found, returns `Some(tokens.len() - 3 * p)` so the caller
/// can truncate back to a single copy of the repeated unit.
#[must_use]
pub fn detect_loop(tokens: &[u32]) -> Option<usize> {
    let n = tokens.len();
    for p in 1..=LOOP_MAX_PERIOD {
        let span = LOOP_REPEATS * p;
        if n < span {
            continue;
        }
        let start = n - span;
        let end = n - p;
        if tokens[start..end] == tokens[start + p..n] {
            return Some(n - (LOOP_REPEATS - 1) * p);
        }
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SlotAssignment {
    /// Destination cache slot for this surviving beam.
    dst_slot: usize,
    /// `Some(src_slot)` when a parent beam forked into multiple surviving children
    /// and this child must copy the parent's KV prefix; `None` when this child
    /// reuses its parent's cache slot in place.
    copy_from: Option<usize>,
}

/// Plans in-place KV cache slot reuse for surviving beams.
///
/// Each parent's first surviving child reuses `parent_slot` directly (`copy_from: None`).
/// Additional forked children from the same parent are assigned unclaimed slots in
/// `0..width` (`copy_from: Some(parent_slot)`). Because every `src_slot` is claimed by
/// its first child and every `dst_slot` is unclaimed, all copies are strictly disjoint
/// and order-independent within a single `caches` pool.
fn plan_cache_slots_into(
    parent_slots: &[usize],
    width: usize,
    claimed: &mut [bool],
    out: &mut Vec<SlotAssignment>,
) {
    debug_assert_eq!(claimed.len(), width);
    debug_assert!(parent_slots.len() <= width);

    claimed.fill(false);
    out.clear();

    for &p_slot in parent_slots {
        if claimed[p_slot] {
            out.push(SlotAssignment {
                dst_slot: usize::MAX,
                copy_from: Some(p_slot),
            });
        } else {
            claimed[p_slot] = true;
            out.push(SlotAssignment {
                dst_slot: p_slot,
                copy_from: None,
            });
        }
    }

    let mut next_free = 0usize;
    for assign in out.iter_mut() {
        if assign.copy_from.is_some() {
            while claimed[next_free] {
                next_free += 1;
            }
            assign.dst_slot = next_free;
            claimed[next_free] = true;
            next_free += 1;
        }
    }
}

#[inline]
fn copy_cache_slot(
    caches: &mut [BeamCache],
    src_slot: usize,
    dst_slot: usize,
    model: &CactModel,
    active_layers: &[usize],
    steps: usize,
) {
    debug_assert_ne!(src_slot, dst_slot);
    if src_slot < dst_slot {
        let (left, right) = caches.split_at_mut(dst_slot);
        right[0].copy_prefix_from(&left[src_slot], model, active_layers, steps);
    } else {
        let (left, right) = caches.split_at_mut(src_slot);
        left[dst_slot].copy_prefix_from(&right[0], model, active_layers, steps);
    }
}

/// Returns `(token_id, logit)` of the maximum finite logit (first index wins ties).
#[inline]
fn argmax_f32(logits: &[f32]) -> Option<(u32, f32)> {
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i;
        }
    }
    best_val.is_finite().then_some((best_idx as u32, best_val))
}

/// Selects the top `PER_BEAM` text token continuations (`0..TEXT_VOCAB_SIZE`) for one beam
/// directly from raw `logits` and their log-sum-exp `lse`.
///
/// - Without active keywords, scans raw `f32` logits for the top `PER_BEAM` winners and
///   subtracts `lse` only from those `PER_BEAM` values (skipping all 8,192 writebacks).
/// - With active keywords, prunes `KeywordAutomaton::step` whenever
///   `base_score + f64::from(logit - lse) + max_bonus <= top[PER_BEAM - 1].0`.
#[inline]
fn top_k_candidates_from_logits(
    logits: &[f32],
    lse: f32,
    base_score: f64,
    kw: Option<&KeywordAutomaton>,
    kw_state: KeywordState,
) -> [(f64, u32, KeywordState); PER_BEAM] {
    let mut top = [(f64::NEG_INFINITY, 0u32, KeywordState::default()); PER_BEAM];

    if let Some(automaton) = kw.filter(|a| !a.is_empty()) {
        let max_bonus = f64::from(automaton.max_step_delta(kw_state));
        for (tok_idx, &logit) in logits.iter().enumerate() {
            let lp = logit - lse;
            let base_lp = base_score + f64::from(lp);
            if base_lp + max_bonus <= top[PER_BEAM - 1].0 {
                continue;
            }
            let tok = tok_idx as u32;
            let (next_kw, delta) = automaton.step(kw_state, tok);
            let score = base_lp + f64::from(delta);
            if score > top[PER_BEAM - 1].0 {
                insert_top_k(&mut top, (score, tok, next_kw));
            }
        }
    } else {
        let mut top_raw = [(f32::NEG_INFINITY, 0u32); PER_BEAM];
        for (tok_idx, &logit) in logits.iter().enumerate() {
            if logit > top_raw[PER_BEAM - 1].0 {
                insert_top_k_raw(&mut top_raw, (logit, tok_idx as u32));
            }
        }
        for (dst, &(logit, tok)) in top.iter_mut().zip(top_raw.iter()) {
            if logit > f32::NEG_INFINITY {
                let score = base_score + f64::from(logit - lse);
                *dst = (score, tok, kw_state);
            }
        }
    }

    top
}

#[inline]
fn insert_top_k(top: &mut [(f64, u32, KeywordState); PER_BEAM], cand: (f64, u32, KeywordState)) {
    let mut i = PER_BEAM - 1;
    top[i] = cand;
    while i > 0 && top[i].0 > top[i - 1].0 {
        top.swap(i, i - 1);
        i -= 1;
    }
}

#[inline]
fn insert_top_k_raw(top: &mut [(f32, u32); PER_BEAM], cand: (f32, u32)) {
    let mut i = PER_BEAM - 1;
    top[i] = cand;
    while i > 0 && top[i].0 > top[i - 1].0 {
        top.swap(i, i - 1);
        i -= 1;
    }
}

/// Executes the tied `lm_head` projection (`0..TEXT_VOCAB_SIZE`) for all active beam slots
/// in a single batched `qmat_mat_slice` call, reading and unpacking the `8192x512` CQ4
/// embedding weights once across all live beams.
fn run_batched_lm_head(
    model: &CactModel,
    slot_to_beam: &[Option<usize>],
    scratches: &mut [DecoderScratch],
    parallel: bool,
) {
    const MAX_STACK_BEAMS: usize = 8;
    let width = slot_to_beam.len();
    let mmap = model.raw_bytes();

    if width <= MAX_STACK_BEAMS {
        let dummy = QuantizedActivation::default();
        let mut acts = [&dummy; MAX_STACK_BEAMS];
        let mut outs: [&mut [f32]; MAX_STACK_BEAMS] = Default::default();
        let mut count = 0usize;
        for (&maybe_beam_idx, scratch) in slot_to_beam.iter().zip(scratches.iter_mut()) {
            if maybe_beam_idx.is_some() {
                acts[count] = &scratch.quant;
                outs[count] = &mut scratch.logits[..TEXT_VOCAB_SIZE];
                count += 1;
            }
        }
        if parallel {
            qmat_mat_slice(
                mmap,
                &model.embedding,
                0,
                TEXT_VOCAB_SIZE,
                &acts[..count],
                &mut outs[..count],
            );
        } else {
            qmat_mat_slice_serial(
                mmap,
                &model.embedding,
                0,
                TEXT_VOCAB_SIZE,
                &acts[..count],
                &mut outs[..count],
            );
        }
    } else {
        let mut acts = Vec::with_capacity(width);
        let mut outs = Vec::with_capacity(width);
        for (&maybe_beam_idx, scratch) in slot_to_beam.iter().zip(scratches.iter_mut()) {
            if maybe_beam_idx.is_some() {
                acts.push(&scratch.quant);
                outs.push(&mut scratch.logits[..TEXT_VOCAB_SIZE]);
            }
        }
        if parallel {
            qmat_mat_slice(mmap, &model.embedding, 0, TEXT_VOCAB_SIZE, &acts, &mut outs);
        } else {
            qmat_mat_slice_serial(mmap, &model.embedding, 0, TEXT_VOCAB_SIZE, &acts, &mut outs);
        }
    }
}

/// Runs Whistle's 5-beam autoregressive search over pre-projected cross-attention memory.
#[must_use]
pub fn beam_search(
    model: &CactModel,
    cross: &CrossAttentionCache,
    forced_language: Option<Language>,
    layers: usize,
    keywords: Option<&KeywordAutomaton>,
    ws: &mut DecoderWorkspace,
) -> Transcript {
    beam_search_with_config(
        model,
        cross,
        forced_language,
        layers,
        BEAM_WIDTH,
        keywords,
        ws,
        None,
    )
    .expect("uncancellable beam_search cannot be cancelled")
}

/// Runs autoregressive beam search with configurable `beam_size` (`1` = fast greedy decode)
/// and optional cooperative cancellation checked between decoder steps.
#[allow(clippy::too_many_arguments)]
pub fn beam_search_with_config(
    model: &CactModel,
    cross: &CrossAttentionCache,
    forced_language: Option<Language>,
    layers: usize,
    beam_size: usize,
    keywords: Option<&KeywordAutomaton>,
    ws: &mut DecoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<Transcript> {
    beam_search_with_signals_and_trace(
        model,
        cross,
        forced_language,
        layers,
        beam_size,
        keywords,
        ws,
        cancel,
        None,
        None,
    )
}

/// Runs autoregressive beam search while capturing top beam hypotheses and exact
/// [`KeywordAutomaton`] hits into [`BeamSearchTrace`].
#[allow(clippy::too_many_arguments)]
pub fn beam_search_traced(
    model: &CactModel,
    cross: &CrossAttentionCache,
    forced_language: Option<Language>,
    layers: usize,
    beam_size: usize,
    keywords: Option<&KeywordAutomaton>,
    ws: &mut DecoderWorkspace,
    cancel: Option<&AtomicBool>,
) -> Result<(Transcript, BeamSearchTrace)> {
    let mut trace = BeamSearchTrace::default();
    let transcript = beam_search_with_signals_and_trace(
        model,
        cross,
        forced_language,
        layers,
        beam_size,
        keywords,
        ws,
        cancel,
        None,
        Some(&mut trace),
    )?;
    Ok((transcript, trace))
}

/// Internal beam search entry point supporting both `cancel` and an optional `early_stop`
/// flag (used to interrupt an interim greedy decode immediately when upgraded to final).
#[allow(clippy::too_many_arguments)]
pub(crate) fn beam_search_with_signals(
    model: &CactModel,
    cross: &CrossAttentionCache,
    forced_language: Option<Language>,
    layers: usize,
    beam_size: usize,
    keywords: Option<&KeywordAutomaton>,
    ws: &mut DecoderWorkspace,
    cancel: Option<&AtomicBool>,
    early_stop: Option<&AtomicBool>,
) -> Result<Transcript> {
    beam_search_with_signals_and_trace(
        model,
        cross,
        forced_language,
        layers,
        beam_size,
        keywords,
        ws,
        cancel,
        early_stop,
        None,
    )
}

#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn beam_search_with_signals_and_trace(
    model: &CactModel,
    cross: &CrossAttentionCache,
    forced_language: Option<Language>,
    layers: usize,
    beam_size: usize,
    keywords: Option<&KeywordAutomaton>,
    ws: &mut DecoderWorkspace,
    cancel: Option<&AtomicBool>,
    early_stop: Option<&AtomicBool>,
    trace_out: Option<&mut BeamSearchTrace>,
) -> Result<Transcript> {
    check_stop(cancel, early_stop)?;

    let width = beam_size.max(1);
    ws.ensure_sized(model, width);

    let active_layers = active_layers_for_depth(layers);
    let max_len = model.header.max_seq_len.saturating_sub(1);
    let bos_id = model.tokenizer.bos_id;
    let eos_id = model.tokenizer.eos_id;

    // Step 0: feed `<s>` at pos = 0 into cache pool A slot 0.
    let (language, lang_idx) = if let Some(lang) = forced_language {
        decoder_step(
            model,
            &active_layers,
            cross,
            &mut ws.caches_a[0],
            bos_id,
            0,
            LogitMode::None,
            &mut ws.scratches[0],
        );
        let idx = Language::ALL
            .iter()
            .position(|&l| l == lang)
            .expect("Language variant exists in Language::ALL");
        (lang, idx)
    } else {
        decoder_step(
            model,
            &active_layers,
            cross,
            &mut ws.caches_a[0],
            bos_id,
            0,
            LogitMode::LanguageOnly,
            &mut ws.scratches[0],
        );
        let lang_count = Language::ALL
            .len()
            .min(model.header.vocab - TEXT_VOCAB_SIZE);
        let mut best_idx = 0usize;
        let mut best_val = f32::NEG_INFINITY;
        for (i, &v) in ws.scratches[0].logits[..lang_count].iter().enumerate() {
            if v > best_val {
                best_val = v;
                best_idx = i;
            }
        }
        (Language::ALL[best_idx], best_idx)
    };

    let lang_token = LANG_TOKEN_BASE + (lang_idx as u32);
    let active_keywords = keywords.filter(|a| !a.is_empty());
    let greedy_no_kw = width == 1 && active_keywords.is_none() && trace_out.is_none();
    let initial_kw =
        active_keywords.map_or_else(KeywordState::default, KeywordAutomaton::initial_state);

    let mut beams = Vec::with_capacity(width);
    beams.push(Beam {
        cache_slot: 0,
        next_input: lang_token,
        score: 0.0,
        tokens: Vec::new(),
        kw_state: initial_kw,
    });
    let mut next_beams = Vec::with_capacity(width);
    let mut proposals = Vec::with_capacity(width * PER_BEAM);
    let mut slot_to_beam = vec![None; width];
    let mut slot_tops = vec![[(f64::NEG_INFINITY, 0u32, KeywordState::default()); PER_BEAM]; width];
    let mut survivor_parents = Vec::with_capacity(width);
    let mut claimed_slots = vec![false; width];
    let mut slot_assignments = Vec::with_capacity(width);

    let mut finished = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_tokens: Vec<u32> = Vec::new();
    let mut has_best = false;
    let mut best_ended_with_eos = false;
    let mut finished_candidates: Option<Vec<FinishedBeam>> =
        trace_out.is_some().then(|| Vec::with_capacity(width));

    let caches = &mut ws.caches_a;
    let mut pos = 1usize;

    while !beams.is_empty() && finished < width && pos < model.header.max_seq_len {
        check_stop(cancel, early_stop)?;
        proposals.clear();

        // 1. Advance each live beam by one step and collect text-token proposals.
        let n = beams.len();
        if n > 1 {
            let threads = rayon::current_num_threads();
            let use_parallel = threads > 1;
            slot_to_beam.fill(None);
            for (beam_idx, beam) in beams.iter().enumerate() {
                slot_to_beam[beam.cache_slot] = Some(beam_idx);
            }

            // 1a. Decoder stack + final norm + activation quantization across all live beams.
            //     - When `threads < n` (1-thread or 2..4-core edge CPUs with B=5), step all live
            //       beams in lockstep via `M = B` batched `qmat_mat` GEMMs and single-sweep
            //       cross-attention to eliminate the `4 + 1` wave stall and 5x weight reads.
            //     - When `threads >= n` (many-core CPUs with no wave stall), run all live beams
            //       concurrently in a single `par_iter` barrier using the fused projections.
            if threads < n {
                let mut targets = Vec::with_capacity(n);
                for ((&maybe_beam_idx, cache), scratch) in slot_to_beam[..width]
                    .iter()
                    .zip(caches[..width].iter_mut())
                    .zip(ws.scratches[..width].iter_mut())
                {
                    if let Some(beam_idx) = maybe_beam_idx {
                        targets.push(BeamStepTarget {
                            cache,
                            token: beams[beam_idx].next_input,
                            out_quant: &mut scratch.quant,
                        });
                    }
                }
                decoder_step_batch_prepare_logits(
                    model,
                    &active_layers,
                    cross,
                    &mut targets,
                    pos,
                    &mut ws.batch,
                );
            } else {
                slot_to_beam[..width]
                    .par_iter()
                    .zip(caches[..width].par_iter_mut())
                    .zip(ws.scratches[..width].par_iter_mut())
                    .try_for_each(|((&maybe_beam_idx, cache), scratch)| -> Result<()> {
                        let Some(beam_idx) = maybe_beam_idx else {
                            return Ok(());
                        };
                        let beam = &beams[beam_idx];
                        check_stop(cancel, early_stop)?;
                        decoder_step_prepare_logits(
                            model,
                            &active_layers,
                            cross,
                            cache,
                            beam.next_input,
                            pos,
                            scratch,
                        );
                        Ok(())
                    })?;
            }

            check_stop(cancel, early_stop)?;

            // 1b. Batched tied `lm_head` across all live beams (row-sharded across all Rayon
            //     threads when parallel, reading and unpacking the 8192x512 CQ4 weights once).
            run_batched_lm_head(
                model,
                &slot_to_beam[..width],
                &mut ws.scratches[..width],
                use_parallel,
            );

            // 1c. Per-beam log-sum-exp and top-K text-token selection.
            if use_parallel {
                slot_to_beam[..width]
                    .par_iter()
                    .zip(ws.scratches[..width].par_iter())
                    .zip(slot_tops[..width].par_iter_mut())
                    .for_each(|((&maybe_beam_idx, scratch), top_out)| {
                        let Some(beam_idx) = maybe_beam_idx else {
                            return;
                        };
                        let beam = &beams[beam_idx];
                        let text_logits = &scratch.logits[..TEXT_VOCAB_SIZE];
                        let lse = log_sum_exp(text_logits);
                        *top_out = top_k_candidates_from_logits(
                            text_logits,
                            lse,
                            beam.score,
                            active_keywords,
                            beam.kw_state,
                        );
                    });

                // Merge in deterministic `0..n` beam order for bit-exact parity with serial.
                for (beam_idx, beam) in beams.iter().enumerate() {
                    for &(score, token, kw_state) in &slot_tops[beam.cache_slot] {
                        if score.is_finite() {
                            proposals.push(Proposal {
                                beam_idx,
                                token,
                                score,
                                kw_state,
                            });
                        }
                    }
                }
            } else {
                for (beam_idx, beam) in beams.iter().enumerate() {
                    let text_logits = &ws.scratches[beam.cache_slot].logits[..TEXT_VOCAB_SIZE];
                    let lse = log_sum_exp(text_logits);
                    let top = top_k_candidates_from_logits(
                        text_logits,
                        lse,
                        beam.score,
                        active_keywords,
                        beam.kw_state,
                    );
                    for (score, token, kw_state) in top {
                        if score.is_finite() {
                            proposals.push(Proposal {
                                beam_idx,
                                token,
                                score,
                                kw_state,
                            });
                        }
                    }
                }
            }
        } else {
            let beam = &beams[0];
            let scratch = &mut ws.scratches[0];
            check_stop(cancel, early_stop)?;
            decoder_step(
                model,
                &active_layers,
                cross,
                &mut caches[beam.cache_slot],
                beam.next_input,
                pos,
                LogitMode::TextOnly,
                scratch,
            );
            let text_logits = &scratch.logits[..TEXT_VOCAB_SIZE];

            if greedy_no_kw {
                if let Some((token, _logit)) = argmax_f32(text_logits) {
                    proposals.push(Proposal {
                        beam_idx: 0,
                        token,
                        score: 0.0,
                        kw_state: beam.kw_state,
                    });
                }
            } else {
                let lse = log_sum_exp(text_logits);
                let top = top_k_candidates_from_logits(
                    text_logits,
                    lse,
                    beam.score,
                    active_keywords,
                    beam.kw_state,
                );
                for (score, token, kw_state) in top {
                    if score.is_finite() {
                        proposals.push(Proposal {
                            beam_idx: 0,
                            token,
                            score,
                            kw_state,
                        });
                    }
                }
            }
        }

        // 2. Rank all proposals descending by cumulative score.
        if proposals.len() > 1 {
            proposals.sort_by(|a, b| b.score.total_cmp(&a.score));
        }

        // 3. Walk proposals in rank order until `width` live beams are collected.
        next_beams.clear();
        survivor_parents.clear();
        let steps_to_copy = pos + 1;

        for prop in &proposals {
            if next_beams.len() >= width || finished >= width {
                break;
            }

            let parent = &beams[prop.beam_idx];
            if prop.token == eos_id {
                let norm = prop.score / (parent.tokens.len().max(1) as f64);
                if let Some(cands) = finished_candidates.as_mut() {
                    cands.push(FinishedBeam {
                        tokens: parent.tokens.clone(),
                        raw_score: prop.score,
                        norm_score: norm,
                        ended_with_eos: true,
                    });
                }
                if norm > best_score {
                    best_score = norm;
                    best_tokens.clone_from(&parent.tokens);
                    has_best = true;
                    best_ended_with_eos = true;
                }
                finished += 1;
                continue;
            }

            let mut cand_tokens = Vec::with_capacity(parent.tokens.len() + 1);
            cand_tokens.extend_from_slice(&parent.tokens);
            cand_tokens.push(prop.token);

            let loop_trunc = detect_loop(&cand_tokens);
            let hit_max = cand_tokens.len() >= max_len;

            if loop_trunc.is_some() || hit_max {
                let norm = prop.score / (cand_tokens.len().max(1) as f64);
                if let Some(trunc_len) = loop_trunc {
                    cand_tokens.truncate(trunc_len);
                }
                if let Some(cands) = finished_candidates.as_mut() {
                    cands.push(FinishedBeam {
                        tokens: cand_tokens.clone(),
                        raw_score: prop.score,
                        norm_score: norm,
                        ended_with_eos: false,
                    });
                }
                if norm > best_score {
                    best_score = norm;
                    best_tokens = cand_tokens;
                    has_best = true;
                    best_ended_with_eos = false;
                }
                finished += 1;
            } else {
                survivor_parents.push(parent.cache_slot);
                next_beams.push(Beam {
                    cache_slot: parent.cache_slot,
                    next_input: prop.token,
                    score: prop.score,
                    tokens: cand_tokens,
                    kw_state: prop.kw_state,
                });
            }
        }

        // 4. Reuse each parent's KV cache slot in place for its first surviving child;
        //    only call `copy_prefix_from` when a parent forks into >= 2 surviving children.
        if !next_beams.is_empty() {
            plan_cache_slots_into(
                &survivor_parents,
                width,
                &mut claimed_slots,
                &mut slot_assignments,
            );
            for (beam, &assign) in next_beams.iter_mut().zip(slot_assignments.iter()) {
                beam.cache_slot = assign.dst_slot;
                if let Some(src_slot) = assign.copy_from {
                    copy_cache_slot(
                        caches,
                        src_slot,
                        assign.dst_slot,
                        model,
                        &active_layers,
                        steps_to_copy,
                    );
                }
            }
        }

        std::mem::swap(&mut beams, &mut next_beams);
        pos += 1;
    }

    // Fallback if beam search exited before any beam formally finished.
    if !has_best {
        for beam in &beams {
            let norm = beam.score / (beam.tokens.len().max(1) as f64);
            if norm > best_score {
                best_score = norm;
                best_tokens.clone_from(&beam.tokens);
                best_ended_with_eos = false;
            }
        }
    }

    if let Some(trace) = trace_out {
        let mut cands = finished_candidates.unwrap_or_default();
        if cands.is_empty() {
            for beam in &beams {
                let norm = beam.score / (beam.tokens.len().max(1) as f64);
                cands.push(FinishedBeam {
                    tokens: beam.tokens.clone(),
                    raw_score: beam.score,
                    norm_score: norm,
                    ended_with_eos: false,
                });
            }
        }
        cands.sort_by(|a, b| b.norm_score.total_cmp(&a.norm_score));
        cands.truncate(width);

        trace.beams = cands
            .into_iter()
            .map(|cand| {
                let kw_bonus = active_keywords.map_or(0.0, |kw| {
                    kw.trace_matches(
                        &cand.tokens,
                        cand.ended_with_eos.then_some(eos_id),
                        |toks| model.tokenizer.decode(toks),
                    )
                    .0
                });
                BeamHypothesisTrace {
                    text: model.tokenizer.decode(&cand.tokens),
                    score: cand.norm_score,
                    acoustic_logprob: cand.raw_score - kw_bonus,
                    keyword_bonus: kw_bonus,
                    token_count: cand.tokens.len(),
                }
            })
            .collect();

        trace.keyword_hits = active_keywords.map_or_else(Vec::new, |kw| {
            kw.trace_matches(
                &best_tokens,
                best_ended_with_eos.then_some(eos_id),
                |toks| model.tokenizer.decode(toks),
            )
            .1
        });
    }

    let text = model.tokenizer.decode(&best_tokens);
    Ok(Transcript {
        text,
        language,
        tokens: best_tokens,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kernels::log_softmax_inplace;

    /// Reference unpruned brute-force top-K selection over full `log_softmax_inplace` output.
    fn reference_top_k_bruteforce(
        logits: &[f32],
        base_score: f64,
        kw: Option<&KeywordAutomaton>,
        kw_state: KeywordState,
    ) -> [(f64, u32, KeywordState); PER_BEAM] {
        let mut log_probs = logits.to_vec();
        log_softmax_inplace(&mut log_probs);

        let mut top = [(f64::NEG_INFINITY, 0u32, KeywordState::default()); PER_BEAM];
        if let Some(automaton) = kw.filter(|a| !a.is_empty()) {
            for (tok_idx, &lp) in log_probs.iter().enumerate() {
                let tok = tok_idx as u32;
                let (next_kw, delta) = automaton.step(kw_state, tok);
                let score = base_score + f64::from(lp) + f64::from(delta);
                if score > top[PER_BEAM - 1].0 {
                    insert_top_k(&mut top, (score, tok, next_kw));
                }
            }
        } else {
            for (tok_idx, &lp) in log_probs.iter().enumerate() {
                let score = base_score + f64::from(lp);
                if score > top[PER_BEAM - 1].0 {
                    insert_top_k(&mut top, (score, tok_idx as u32, kw_state));
                }
            }
        }
        top
    }

    /// Deterministic pseudo-random logit generator spanning realistic decoder ranges.
    fn synth_logits(len: usize, seed: u64) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(len);
        for _ in 0..len {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let u = ((s >> 33) as f32) / ((1u32 << 31) as f32);
            // Range roughly [-12.0, 8.0]
            out.push(u * 20.0 - 12.0);
        }
        out
    }

    #[test]
    fn loop_brake_ignores_three_repeats_and_cuts_four() {
        // 3 repeats of period 1 -> no trigger
        assert_eq!(detect_loop(&[10, 5, 5, 5]), None);
        // 4 repeats of period 1 -> truncate to 1 copy ([10, 5])
        assert_eq!(detect_loop(&[10, 5, 5, 5, 5]), Some(2));

        // 4 repeats of period 3 -> truncate 9 tokens back to 1 copy
        let mut seq = vec![99, 100];
        for _ in 0..4 {
            seq.extend_from_slice(&[1, 2, 3]);
        }
        assert_eq!(detect_loop(&seq), Some(5));

        // Period 8 repeated 4 times
        let mut seq8 = vec![42];
        for _ in 0..4 {
            seq8.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
        }
        assert_eq!(detect_loop(&seq8), Some(9));

        // Period 9 repeated 4 times -> outside 1..=8 range
        let mut seq9 = Vec::new();
        for _ in 0..4 {
            seq9.extend_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8, 9]);
        }
        assert_eq!(detect_loop(&seq9), None);
    }

    #[test]
    fn top_k_selects_six_highest_descending() {
        let mut logits = vec![-10.0f32; 32];
        logits[3] = -1.0;
        logits[7] = -0.5;
        logits[11] = -2.0;
        logits[15] = -0.25;
        logits[19] = -3.0;
        logits[23] = -1.5;
        logits[27] = -4.0;

        let lse = log_sum_exp(&logits);
        let top = top_k_candidates_from_logits(&logits, lse, 0.0, None, KeywordState::default());
        let ids: Vec<u32> = top.iter().map(|&(_, id, _)| id).collect();
        assert_eq!(ids, vec![15, 7, 3, 23, 11, 19]);
    }

    #[test]
    fn cache_slot_plan_single_child_reuses_in_place_with_zero_copies() {
        let mut claimed = vec![false; BEAM_WIDTH];
        let mut assignments = Vec::with_capacity(BEAM_WIDTH);

        // Permuted surviving parents: each beam has exactly 1 surviving child -> 0 copies.
        let parents = [3, 0, 4, 1, 2];
        plan_cache_slots_into(&parents, BEAM_WIDTH, &mut claimed, &mut assignments);

        assert_eq!(assignments.len(), BEAM_WIDTH);
        for (&p, &a) in parents.iter().zip(assignments.iter()) {
            assert_eq!(a.dst_slot, p);
            assert_eq!(a.copy_from, None);
        }

        // Greedy (width == 1): single child reuses slot 0 with 0 copies.
        let mut claimed_1 = vec![false; 1];
        plan_cache_slots_into(&[0], 1, &mut claimed_1, &mut assignments);
        assert_eq!(
            assignments,
            vec![SlotAssignment {
                dst_slot: 0,
                copy_from: None,
            }]
        );
    }

    #[test]
    fn cache_slot_plan_multi_child_fork_copies_only_extra_children_and_preserves_state() {
        // Simulate a 5-slot cache pool across multiple steps with forks and deaths,
        // verifying that in-place reuse + copies always produce bit-identical state
        // to out-of-place ping-pong copying.
        let mut pool: Vec<Vec<u32>> = vec![Vec::new(); BEAM_WIDTH];
        pool[0].push(100); // Step 0: BOS in slot 0
        let mut beam_slots = vec![0usize];

        let steps: &[&[(usize, u32)]] = &[
            // Step 1: slot 0 forks into all 5 beams (1 reuse + 4 copies)
            &[(0, 10), (0, 11), (0, 12), (0, 13), (0, 14)],
            // Step 2: parent 2 forks x3, parent 0 has 1 child, parent 4 has 1 child; 1 & 3 die (3 reuses + 2 copies)
            &[(2, 20), (0, 21), (2, 22), (4, 23), (2, 24)],
            // Step 3: all 5 surviving beams produce 1 child each in reversed order (5 reuses + 0 copies)
            &[(4, 30), (3, 31), (2, 32), (1, 33), (0, 34)],
            // Step 4: only 3 beams survive, parent 1 forks x2 and parent 3 has 1 child (2 reuses + 1 copy)
            &[(1, 40), (3, 41), (1, 42)],
        ];
        let expected_copies = [4usize, 2, 0, 1];

        let mut claimed = vec![false; BEAM_WIDTH];
        let mut assignments = Vec::with_capacity(BEAM_WIDTH);

        for (step_idx, &survivors) in steps.iter().enumerate() {
            // Reference out-of-place histories before mutating `pool`.
            let expected_histories: Vec<Vec<u32>> = survivors
                .iter()
                .map(|&(beam_idx, tok)| {
                    let mut h = pool[beam_slots[beam_idx]].clone();
                    h.push(tok);
                    h
                })
                .collect();

            let parent_slots: Vec<usize> = survivors
                .iter()
                .map(|&(beam_idx, _)| beam_slots[beam_idx])
                .collect();
            plan_cache_slots_into(&parent_slots, BEAM_WIDTH, &mut claimed, &mut assignments);

            let copy_count = assignments.iter().filter(|a| a.copy_from.is_some()).count();
            assert_eq!(
                copy_count, expected_copies[step_idx],
                "step {step_idx} copy count"
            );

            // Verify all dst_slots are distinct and disjoint from every copy_from source.
            let mut seen_dst = [false; BEAM_WIDTH];
            let mut is_src = [false; BEAM_WIDTH];
            for a in &assignments {
                assert!(!seen_dst[a.dst_slot], "duplicate dst_slot {}", a.dst_slot);
                seen_dst[a.dst_slot] = true;
                if let Some(src) = a.copy_from {
                    is_src[src] = true;
                }
            }
            for a in &assignments {
                if a.copy_from.is_some() {
                    assert!(
                        !is_src[a.dst_slot],
                        "dst_slot {} overwrites a copy source",
                        a.dst_slot
                    );
                }
            }

            // Execute copies in-place, then append each child's new token.
            for a in &assignments {
                if let Some(src) = a.copy_from {
                    let cloned = pool[src].clone();
                    pool[a.dst_slot] = cloned;
                }
            }
            beam_slots = assignments.iter().map(|a| a.dst_slot).collect();
            for (&slot, &(_, tok)) in beam_slots.iter().zip(survivors.iter()) {
                pool[slot].push(tok);
            }

            for (&slot, expected) in beam_slots.iter().zip(expected_histories.iter()) {
                assert_eq!(
                    &pool[slot], expected,
                    "step {step_idx} slot {slot} mismatch"
                );
            }
        }
    }

    #[test]
    fn greedy_argmax_matches_log_softmax_top1_parity() {
        for seed in [1u64, 42, 1337, 9999] {
            let logits = synth_logits(TEXT_VOCAB_SIZE, seed);
            let (argmax_tok, _) = argmax_f32(&logits).expect("finite logits have argmax");
            let ref_top = reference_top_k_bruteforce(&logits, 0.0, None, KeywordState::default());
            assert_eq!(argmax_tok, ref_top[0].1, "seed={seed}");
        }

        // Ties: first index wins, matching `top_k` strict `>` ordering.
        let tied = vec![-5.0f32, 3.25, 3.25, 1.0];
        assert_eq!(argmax_f32(&tied), Some((1, 3.25)));
        let ref_tied = reference_top_k_bruteforce(&tied, 0.0, None, KeywordState::default());
        assert_eq!(ref_tied[0].1, 1);

        // Empty or all -inf returns None.
        assert_eq!(argmax_f32(&[]), None);
        assert_eq!(argmax_f32(&[f32::NEG_INFINITY; 4]), None);
    }

    #[test]
    fn top_k_from_logits_matches_full_log_softmax_without_mutating_logits() {
        for (seed, base_score) in [(7u64, 0.0f64), (123, -14.75), (4096, -120.5)] {
            let logits = synth_logits(TEXT_VOCAB_SIZE, seed);
            let logits_before = logits.clone();

            let lse = log_sum_exp(&logits);
            let fast = top_k_candidates_from_logits(
                &logits,
                lse,
                base_score,
                None,
                KeywordState::default(),
            );
            let reference =
                reference_top_k_bruteforce(&logits, base_score, None, KeywordState::default());

            // Input logits slice was never mutated.
            assert_eq!(logits, logits_before);

            for k in 0..PER_BEAM {
                assert_eq!(
                    fast[k].1, reference[k].1,
                    "seed={seed} rank={k} token mismatch"
                );
                // `log_softmax_inplace` uses SIMD polynomial exp (~1-2 ULP on lse),
                // while `log_sum_exp` uses scalar `f32::exp`; verify tight parity (< 1e-5).
                assert!(
                    (fast[k].0 - reference[k].0).abs() < 1e-5,
                    "seed={seed} rank={k} score mismatch: fast={} ref={}",
                    fast[k].0,
                    reference[k].0
                );
            }
        }
    }

    #[test]
    fn keyword_pruning_matches_unpruned_full_vocab_scan_exact() {
        let patterns = vec![
            vec![10, 20, 30],
            vec![20, 30, 40],
            vec![10, 20],
            vec![500, 600],
            vec![7777],
            vec![8191],
        ];

        #[cfg(not(miri))]
        let bonuses: &[f32] = &[crate::keywords::DEFAULT_BONUS, 0.3, 4.0];
        #[cfg(miri)]
        let bonuses: &[f32] = &[crate::keywords::DEFAULT_BONUS];
        for &bonus in bonuses {
            let ac = KeywordAutomaton::from_token_sequences_with_bonus(&patterns, bonus);
            // Collect several distinct automaton states: root, partial match, completed match, fallback.
            let s0 = ac.initial_state();
            let (s1, _) = ac.step(s0, 10);
            let (s2, _) = ac.step(s1, 20);
            let (s3, _) = ac.step(s0, 500);

            for (state_idx, state) in [s0, s1, s2, s3].into_iter().enumerate() {
                let mut logits = synth_logits(TEXT_VOCAB_SIZE, 100 + state_idx as u64);
                // Place keyword tokens near the top so both bonus-boosted winners and
                // pruned non-winners are exercised simultaneously.
                logits[10] = 6.5;
                logits[20] = 6.1;
                logits[30] = 5.9;
                logits[600] = 6.2;
                logits[7777] = 5.8;

                let base_score = -18.25f64;
                let lse = log_sum_exp(&logits);
                let pruned =
                    top_k_candidates_from_logits(&logits, lse, base_score, Some(&ac), state);

                // Unpruned scan using the exact same `lse` must be 100% bit-exact.
                let mut unpruned = [(f64::NEG_INFINITY, 0u32, KeywordState::default()); PER_BEAM];
                for (tok_idx, &logit) in logits.iter().enumerate() {
                    let tok = tok_idx as u32;
                    let (next_kw, delta) = ac.step(state, tok);
                    let score = base_score + f64::from(logit - lse) + f64::from(delta);
                    if score > unpruned[PER_BEAM - 1].0 {
                        insert_top_k(&mut unpruned, (score, tok, next_kw));
                    }
                }

                for k in 0..PER_BEAM {
                    assert_eq!(
                        pruned[k].0.to_bits(),
                        unpruned[k].0.to_bits(),
                        "bonus={bonus} state={state_idx} rank={k} score bits differ"
                    );
                    assert_eq!(
                        pruned[k].1, unpruned[k].1,
                        "bonus={bonus} state={state_idx} rank={k} token differs"
                    );
                    assert_eq!(
                        pruned[k].2, unpruned[k].2,
                        "bonus={bonus} state={state_idx} rank={k} kw_state differs"
                    );
                }
            }
        }
    }
}
