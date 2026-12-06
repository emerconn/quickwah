//! 5-beam search decoder with loop braking, length normalization, and keyword biasing.

use std::sync::atomic::{AtomicBool, Ordering};

use rayon::prelude::*;

use crate::cact::{CactModel, LANG_TOKEN_BASE, TEXT_VOCAB_SIZE};
use crate::decoder::{
    DecoderWorkspace, LogitMode, active_layers_for_depth, decoder_step, decoder_step_serial,
};
use crate::encoder::CrossAttentionCache;
use crate::kernels::log_softmax_inplace;
use crate::keywords::{KeywordAutomaton, KeywordState};
use crate::{Language, Result, Transcript, WhistleError};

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

/// Selects the top `PER_BEAM` text token continuations (`0..TEXT_VOCAB_SIZE`) for one beam.
#[inline]
fn top_k_candidates(
    log_probs: &[f32],
    base_score: f64,
    kw: Option<&KeywordAutomaton>,
    kw_state: KeywordState,
) -> [(f64, u32, KeywordState); PER_BEAM] {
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

#[inline]
fn insert_top_k(top: &mut [(f64, u32, KeywordState); PER_BEAM], cand: (f64, u32, KeywordState)) {
    let mut i = PER_BEAM - 1;
    top[i] = cand;
    while i > 0 && top[i].0 > top[i - 1].0 {
        top.swap(i, i - 1);
        i -= 1;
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
    beam_search_with_signals(
        model,
        cross,
        forced_language,
        layers,
        beam_size,
        keywords,
        ws,
        cancel,
        None,
    )
}

/// Internal beam search entry point supporting both `cancel` and an optional `early_stop`
/// flag (used to interrupt an interim greedy decode immediately when upgraded to final).
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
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
    let initial_kw = keywords.map_or_else(KeywordState::default, KeywordAutomaton::initial_state);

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
    let mut beam_tops = vec![[(f64::NEG_INFINITY, 0u32, KeywordState::default()); PER_BEAM]; width];

    let mut finished = 0usize;
    let mut best_score = f64::NEG_INFINITY;
    let mut best_tokens: Vec<u32> = Vec::new();
    let mut has_best = false;

    // `use_a == true` means live beams read from `ws.caches_a` and copy survivors to `ws.caches_b`.
    let mut use_a = true;
    let mut pos = 1usize;

    while !beams.is_empty() && finished < width && pos < model.header.max_seq_len {
        check_stop(cancel, early_stop)?;
        proposals.clear();

        let (cur_caches, next_caches) = if use_a {
            (&mut ws.caches_a, &mut ws.caches_b)
        } else {
            (&mut ws.caches_b, &mut ws.caches_a)
        };

        // 1. Advance each live beam by one step and collect top-6 text-token proposals.
        let n = beams.len();
        if n > 1 && rayon::current_num_threads() > 1 {
            for (beam_idx, beam) in beams.iter().enumerate() {
                debug_assert_eq!(beam.cache_slot, beam_idx);
            }
            beams
                .par_iter()
                .zip(cur_caches[..n].par_iter_mut())
                .zip(ws.scratches[..n].par_iter_mut())
                .zip(beam_tops[..n].par_iter_mut())
                .try_for_each(|(((beam, cache), scratch), top_out)| -> Result<()> {
                    check_stop(cancel, early_stop)?;
                    decoder_step_serial(
                        model,
                        &active_layers,
                        cross,
                        cache,
                        beam.next_input,
                        pos,
                        LogitMode::TextOnly,
                        scratch,
                    );
                    let text_logits = &mut scratch.logits[..TEXT_VOCAB_SIZE];
                    log_softmax_inplace(text_logits);
                    *top_out = top_k_candidates(text_logits, beam.score, keywords, beam.kw_state);
                    Ok(())
                })?;

            // Merge in deterministic `0..n` beam order for bit-exact parity with serial.
            for (beam_idx, top) in beam_tops[..n].iter().enumerate() {
                for &(score, token, kw_state) in top {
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
            let scratch = &mut ws.scratches[0];
            for (beam_idx, beam) in beams.iter().enumerate() {
                check_stop(cancel, early_stop)?;
                decoder_step(
                    model,
                    &active_layers,
                    cross,
                    &mut cur_caches[beam.cache_slot],
                    beam.next_input,
                    pos,
                    LogitMode::TextOnly,
                    scratch,
                );
                let text_logits = &mut scratch.logits[..TEXT_VOCAB_SIZE];
                log_softmax_inplace(text_logits);

                let top = top_k_candidates(text_logits, beam.score, keywords, beam.kw_state);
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

        // 2. Rank all proposals descending by cumulative score.
        proposals.sort_by(|a, b| b.score.total_cmp(&a.score));

        // 3. Walk proposals in rank order until `width` live beams are collected.
        next_beams.clear();
        let steps_to_copy = pos + 1;

        for prop in &proposals {
            if next_beams.len() >= width || finished >= width {
                break;
            }

            let parent = &beams[prop.beam_idx];
            if prop.token == eos_id {
                let norm = prop.score / (parent.tokens.len().max(1) as f64);
                if norm > best_score {
                    best_score = norm;
                    best_tokens.clone_from(&parent.tokens);
                    has_best = true;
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
                if norm > best_score {
                    if let Some(trunc_len) = loop_trunc {
                        cand_tokens.truncate(trunc_len);
                    }
                    best_score = norm;
                    best_tokens = cand_tokens;
                    has_best = true;
                }
                finished += 1;
            } else if width == 1 {
                // Greedy decoding keeps the single beam's cache in place (zero KV copies).
                next_beams.push(Beam {
                    cache_slot: parent.cache_slot,
                    next_input: prop.token,
                    score: prop.score,
                    tokens: cand_tokens,
                    kw_state: prop.kw_state,
                });
            } else {
                let dst_slot = next_beams.len();
                next_caches[dst_slot].copy_prefix_from(
                    &cur_caches[parent.cache_slot],
                    model,
                    &active_layers,
                    steps_to_copy,
                );
                next_beams.push(Beam {
                    cache_slot: dst_slot,
                    next_input: prop.token,
                    score: prop.score,
                    tokens: cand_tokens,
                    kw_state: prop.kw_state,
                });
            }
        }

        std::mem::swap(&mut beams, &mut next_beams);
        if width > 1 {
            use_a = !use_a;
        }
        pos += 1;
    }

    // Fallback if beam search exited before any beam formally finished.
    if !has_best {
        for beam in &beams {
            let norm = beam.score / (beam.tokens.len().max(1) as f64);
            if norm > best_score {
                best_score = norm;
                best_tokens.clone_from(&beam.tokens);
            }
        }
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
        let mut log_probs = vec![-10.0f32; 32];
        log_probs[3] = -1.0;
        log_probs[7] = -0.5;
        log_probs[11] = -2.0;
        log_probs[15] = -0.25;
        log_probs[19] = -3.0;
        log_probs[23] = -1.5;
        log_probs[27] = -4.0;

        let top = top_k_candidates(&log_probs, 0.0, None, KeywordState::default());
        let ids: Vec<u32> = top.iter().map(|&(_, id, _)| id).collect();
        assert_eq!(ids, vec![15, 7, 3, 23, 11, 19]);
    }
}
