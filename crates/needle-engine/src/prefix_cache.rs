//! Reusable prefix KV cache snapshots for Cactus Needle 3 (`docs/NEEDLE_SPEC.md` §6.2).
//!
//! Static prompt prefixes (optional `system` turn plus the minified `<tools>[...]</tools>` array)
//! can be prefilled once into a [`PrefixKvCache`] and restored into a fresh per-utterance
//! [`KvCache`] before prefilling the user turn suffix. Restoring preserves:
//! - Hybrid symmetric int8 KV slots (sliding-window ring buffers on local layers, full causal
//!   history on global layers `4, 9, 14, 19`),
//! - Per-layer 3-tap causal Q/K/V convolution ring buffers,
//! - Per-engram-site dilated causal convolution ring buffers, and
//! - Prefix token history needed for bigram/trigram engram hashing across the prefix boundary.

use crate::decoder::{DecoderWorkspace, prefill, prefill_inner_with_probe};
use crate::kv_cache::KvCache;
use crate::model::NeedleModel;
use crate::probe::ProbeAccumulator;
use crate::{NeedleError, Result};

/// Prefilled KV-cache snapshot for a static prompt prefix at a fixed intelligence-ladder depth.
///
/// Immutable once built and safe to share across threads (`Send + Sync`). Call [`Self::clone_kv`]
/// or [`Self::restore_into`] to initialize a per-utterance [`KvCache`] without re-prefilling the
/// prefix tokens, or call [`Self::prefill_from_prefix`] to restore and prefill a suffix in one step.
#[derive(Debug, Clone)]
pub struct PrefixKvCache {
    cache: KvCache,
    depth: usize,
    active_layers: Vec<usize>,
    probe_acc: Option<ProbeAccumulator>,
}

impl PrefixKvCache {
    /// Prefills `prefix_tokens` at ladder `depth` into a reusable snapshot supporting total
    /// sequences up to `max_seq_len` tokens (clamped to `model.header().max_seq_len`).
    ///
    /// Skips the final `lm_head` logit projection since only the cached KV / conv / engram state
    /// is needed for prefix reuse, and simultaneously populates a streaming [`ProbeAccumulator`]
    /// snapshot (`~160–258 KiB`) when probe heads are present so downstream confidence scoring
    /// requires zero re-prefill.
    ///
    /// # Errors
    /// Returns [`NeedleError::EmptyPrompt`] if `prefix_tokens` is empty,
    /// [`NeedleError::InvalidDepth`] if `depth` is outside `2..=num_layers`,
    /// [`NeedleError::InvalidTokenId`] if any token ID is out of vocabulary range, or
    /// [`NeedleError::ContextLengthExceeded`] if `prefix_tokens.len() > max_seq_len`.
    pub fn build(
        model: &NeedleModel,
        prefix_tokens: &[u32],
        depth: usize,
        max_seq_len: usize,
        ws: &mut DecoderWorkspace,
    ) -> Result<Self> {
        Self::build_with_probe(model, prefix_tokens, depth, max_seq_len, true, ws)
    }

    /// Prefills `prefix_tokens` at ladder `depth` into a reusable snapshot supporting total
    /// sequences up to `max_seq_len` tokens (clamped to `model.header().max_seq_len`),
    /// optionally skipping [`ProbeAccumulator`] creation and accumulation when `with_probe` is
    /// `false`.
    ///
    /// # Errors
    /// Returns [`NeedleError::EmptyPrompt`] if `prefix_tokens` is empty,
    /// [`NeedleError::InvalidDepth`] if `depth` is outside `2..=num_layers`,
    /// [`NeedleError::InvalidTokenId`] if any token ID is out of vocabulary range, or
    /// [`NeedleError::ContextLengthExceeded`] if `prefix_tokens.len() > max_seq_len`.
    pub fn build_with_probe(
        model: &NeedleModel,
        prefix_tokens: &[u32],
        depth: usize,
        max_seq_len: usize,
        with_probe: bool,
        ws: &mut DecoderWorkspace,
    ) -> Result<Self> {
        if prefix_tokens.is_empty() {
            return Err(NeedleError::EmptyPrompt);
        }
        let active_layers = model.active_layers(depth)?;
        let mut cache = model.new_kv_cache_with_max_seq(max_seq_len);
        let mut probe_acc = if with_probe {
            ProbeAccumulator::new(model, depth)?
        } else {
            None
        };
        prefill_inner_with_probe(
            model,
            &active_layers,
            &mut cache,
            prefix_tokens,
            false,
            probe_acc.as_mut(),
            ws,
        )?;
        Ok(Self {
            cache,
            depth,
            active_layers,
            probe_acc,
        })
    }

    /// Number of tokens stored in this cached prefix.
    #[inline]
    #[must_use]
    pub const fn prefix_len(&self) -> usize {
        self.cache.seq_len()
    }

    /// Intelligence-ladder depth at which this prefix was prefilled.
    #[inline]
    #[must_use]
    pub const fn depth(&self) -> usize {
        self.depth
    }

    /// Sorted active layer indices corresponding to [`Self::depth`].
    #[inline]
    #[must_use]
    pub fn active_layers(&self) -> &[usize] {
        &self.active_layers
    }

    /// Maximum total sequence length (prefix + suffix + generated tokens) supported by this cache.
    #[inline]
    #[must_use]
    pub const fn max_seq_len(&self) -> usize {
        self.cache.max_seq_len()
    }

    /// Exact token IDs prefilled into this prefix snapshot.
    #[inline]
    #[must_use]
    pub fn tokens(&self) -> &[u32] {
        self.cache.tokens()
    }

    /// Total heap memory currently allocated by this prefix snapshot, in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.cache.memory_bytes()
            + self.active_layers.capacity() * size_of::<usize>()
            + self
                .probe_acc
                .as_ref()
                .map_or(0, ProbeAccumulator::memory_bytes)
    }

    /// Returns `true` if this prefix snapshot contains a populated [`ProbeAccumulator`].
    #[inline]
    #[must_use]
    pub const fn has_probe(&self) -> bool {
        self.probe_acc.is_some()
    }

    /// Clones the cached [`ProbeAccumulator`] snapshot, if probe heads are present in the model
    /// and probe accumulation was enabled when building this prefix.
    #[must_use]
    pub fn clone_probe_accumulator(&self) -> Option<ProbeAccumulator> {
        self.probe_acc.clone()
    }

    /// Restores the cached [`ProbeAccumulator`] snapshot into `dst`, reusing existing heap
    /// allocations when shapes match. Sets `*dst = None` if this prefix has no probe snapshot.
    pub fn restore_probe_into(&self, dst: &mut Option<ProbeAccumulator>) {
        match (&self.probe_acc, dst.as_mut()) {
            (Some(src), Some(existing)) => existing.copy_from(src),
            (Some(src), None) => *dst = Some(src.clone()),
            (None, _) => *dst = None,
        }
    }

    /// Clones the cached prefix state into a fresh [`KvCache`] ready to resume at [`Self::prefix_len`].
    #[must_use]
    pub fn clone_kv(&self) -> KvCache {
        self.cache.clone()
    }

    /// Restores the cached prefix state into an existing [`KvCache`], reusing heap allocations
    /// when shapes match.
    pub fn restore_into(&self, dst: &mut KvCache) {
        dst.copy_from(&self.cache);
    }

    /// Restores this prefix into `cache` and prefills only `suffix_tokens` starting at
    /// [`Self::prefix_len`], returning the final-position `out_vocab`-way logits.
    ///
    /// # Errors
    /// Returns an error if `suffix_tokens` is empty, contains an invalid token ID, or
    /// `self.prefix_len() + suffix_tokens.len() > self.max_seq_len()`.
    pub fn prefill_from_prefix<'ws>(
        &self,
        model: &NeedleModel,
        suffix_tokens: &[u32],
        cache: &mut KvCache,
        ws: &'ws mut DecoderWorkspace,
    ) -> Result<&'ws [f32]> {
        self.restore_into(cache);
        prefill(model, &self.active_layers, cache, suffix_tokens, ws)
    }
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<PrefixKvCache>();
};

#[cfg(test)]
mod tests {
    use std::path::Path;

    use serde_json::json;

    use super::*;
    use crate::decoder::{GenerateOptions, argmax, generate_greedy};
    use crate::prompt::{format_first_user_turn, format_prefix, format_single_turn_prompt};

    fn load_model_if_present() -> Option<NeedleModel> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
        if !path.is_file() {
            return None;
        }
        Some(NeedleModel::from_file(&path).expect("load models/needle3.cact"))
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires local model file and mmap")]
    fn prefix_cache_matches_cold_prefill_and_decode_if_model_present() {
        let Some(model) = load_model_if_present() else {
            return;
        };

        let tools = vec![json!({
            "name": "set_lights",
            "description": "Turn lights on or off in a room",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": { "type": "string" },
                    "state": { "type": "string", "enum": ["on", "off"] }
                },
                "required": ["room", "state"]
            }
        })];
        let system = Some("date: 2026-09-18 Fri 09:41");
        let prefix_str = format_prefix(system, &tools).expect("format prefix");
        let prefix_tokens = model.tokenizer().encode_prompt(&prefix_str);

        let mut ws = model.new_workspace();

        // Reject empty prefix or invalid depth.
        assert!(matches!(
            PrefixKvCache::build(&model, &[], 4, 256, &mut ws),
            Err(NeedleError::EmptyPrompt)
        ));
        assert!(matches!(
            PrefixKvCache::build(&model, &prefix_tokens, 1, 256, &mut ws),
            Err(NeedleError::InvalidDepth { .. })
        ));

        // Build once at L=4 (exercises both local layer 0, global layers 9/14/19, and engram 19).
        let depth = 4;
        let max_seq = prefix_tokens.len() + 128;
        let prefix_cache = PrefixKvCache::build(&model, &prefix_tokens, depth, max_seq, &mut ws)
            .expect("build prefix cache");
        assert_eq!(prefix_cache.prefix_len(), prefix_tokens.len());
        assert_eq!(prefix_cache.depth(), depth);
        assert_eq!(prefix_cache.tokens(), prefix_tokens.as_slice());
        assert!(prefix_cache.memory_bytes() > 0);

        let mut reusable_kv = prefix_cache.clone_kv();
        assert_eq!(reusable_kv.seq_len(), prefix_tokens.len());

        // Test two distinct utterances reusing the exact same cached prefix.
        for utterance in ["turn on the kitchen lights", "turn off the bedroom lights"] {
            let suffix_str = format_first_user_turn(utterance);
            let full_str =
                format_single_turn_prompt(system, &tools, utterance).expect("format full prompt");
            let full_tokens = model.tokenizer().encode_prompt(&full_str);

            // Split full_tokens at prefix_tokens.len() to guarantee identical token boundary.
            assert_eq!(
                &full_tokens[..prefix_tokens.len()],
                prefix_tokens.as_slice()
            );
            let suffix_tokens = &full_tokens[prefix_tokens.len()..];
            assert_ne!(suffix_tokens, [0u32; 0]);
            assert_ne!(suffix_str, "");

            // 1. Cached-prefix prefill logits vs cold full-prompt prefill logits.
            let cached_logits = prefix_cache
                .prefill_from_prefix(&model, suffix_tokens, &mut reusable_kv, &mut ws)
                .expect("prefill from prefix")
                .to_vec();
            assert_eq!(reusable_kv.seq_len(), full_tokens.len());
            assert_eq!(reusable_kv.tokens(), full_tokens.as_slice());

            let cold_logits = model
                .forward_logits(&full_tokens, depth, &mut ws)
                .expect("cold forward_logits");

            assert_eq!(cached_logits.len(), cold_logits.len());
            let mut max_diff = 0.0f32;
            for (&a, &b) in cached_logits.iter().zip(cold_logits.iter()) {
                max_diff = max_diff.max((a - b).abs());
            }
            assert!(
                max_diff < 1e-4,
                "cached vs cold logit drift too large for {utterance:?}: max_diff={max_diff}"
            );
            assert_eq!(
                argmax(&cached_logits),
                argmax(&cold_logits),
                "cached vs cold top-1 mismatch for {utterance:?}"
            );

            // 2. Greedy generation from restored prefix matches cold greedy generation.
            let opts = GenerateOptions {
                depth,
                max_new_tokens: 32,
                ..GenerateOptions::default()
            };
            prefix_cache.restore_into(&mut reusable_kv);
            assert_eq!(reusable_kv.seq_len(), prefix_tokens.len());
            let gen_cached =
                generate_greedy(&model, suffix_tokens, &opts, &mut reusable_kv, &mut ws)
                    .expect("cached generate_greedy");
            let gen_cold = model
                .generate_greedy(&full_tokens, &opts, &mut ws)
                .expect("cold generate_greedy");
            assert_eq!(
                gen_cached, gen_cold,
                "cached vs cold generation mismatch for {utterance:?}"
            );
        }
    }
}
