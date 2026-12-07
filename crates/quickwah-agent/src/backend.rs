//! Inference backend abstraction and `needle-engine` implementation with prefix KV caching.
//!
//! Keeping inference behind [`AgentBackend`] lets HTTP, protocol, normalization, gating,
//! shortlisting, and templating tests run fast in CI without requiring `needle3.cact`,
//! while [`NeedleBackend`] executes real Needle 3 inference when weights are present.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};

use needle_engine::tokenizer::THINK_OPEN_ID;
use needle_engine::{
    DecoderWorkspace, GenerateOptions, NeedleModel, ParsedResponse, PrefixKvCache,
    TokenGrammarMask, ToolCallGrammar, cactus_embed, generate_constrained, parse_response,
    score_confidence,
};
use serde_json::Value;

use crate::AgentError;

/// Deterministic cache key identifying a static `(system, normalized_tools, depth)` prefix.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct PrefixKey {
    /// FNV-1a 64-bit hash of the canonical prefix bytes + depth.
    pub hash: u64,
    /// Active ladder depth.
    pub depth: usize,
    /// Exact canonical prefix text (guards against hash collisions).
    pub prefix_text: String,
}

impl PrefixKey {
    /// Computes a deterministic [`PrefixKey`] for `(prefix_text, depth)`.
    #[must_use]
    pub fn compute(prefix_text: &str, depth: usize) -> Self {
        let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
        for &b in prefix_text.as_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        for b in (depth as u64).to_le_bytes() {
            hash ^= u64::from(b);
            hash = hash.wrapping_mul(0x0100_0000_01b3);
        }
        Self {
            hash,
            depth,
            prefix_text: prefix_text.to_owned(),
        }
    }
}

/// Telemetry counters for prefix KV cache reuse.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrefixCacheStats {
    /// Number of utterances that reused a cached tool-schema KV prefix.
    pub hits: u64,
    /// Number of utterances that prefilled a fresh tool-schema KV prefix.
    pub misses: u64,
}

/// Complete inference request passed from [`crate::agent::ConversationAgent`] to [`AgentBackend`].
#[derive(Debug, Clone)]
pub struct InferenceRequest {
    /// Optional system prompt text (already rendered into `prefix_text`).
    pub system: Option<String>,
    /// Normalized `snake_case` tool schemas (used to compile byte-level JSON grammar constraints).
    pub normalized_tools: Vec<Value>,
    /// Deterministic key for prefix KV caching.
    pub prefix_key: PrefixKey,
    /// Static wire prompt prefix (`<s>...<tools>[...]</tools>`).
    pub prefix_text: String,
    /// Dynamic turn suffix (`\n<utterance><|im_end|>\n<|im_start|>assistant\n` or tool result turn).
    pub turn_suffix: String,
    /// Active Needle 3 ladder depth (`2..=20`).
    pub depth: usize,
    /// Maximum number of newly generated tokens.
    pub max_new_tokens: usize,
    /// Whether to enforce byte-level JSON grammar masking after `<tool_call>`.
    pub use_grammar: bool,
}

/// Result returned by [`AgentBackend::infer`].
#[derive(Debug, Clone)]
pub struct InferenceResult {
    /// Raw decoded assistant output text.
    pub raw_output: String,
    /// Parsed `<think>` / `<tool_call>` structure.
    pub parsed: ParsedResponse,
    /// Optional calibrated `confidence_head` sigmoid score in `[0.0, 1.0]`.
    pub confidence: Option<f32>,
    /// `true` when the static tool-schema prefix was served from the prefix KV cache.
    pub prefix_cache_hit: bool,
    /// Number of prompt tokens (prefix + suffix).
    pub prompt_tokens: usize,
    /// Number of generated completion tokens.
    pub completion_tokens: usize,
}

/// Abstraction over Needle 3 inference for unit/integration testability and clean separation.
pub trait AgentBackend: Send + Sync + 'static {
    /// Runs prefill (reusing cached prefix KV state when available) + constrained generation.
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError>;

    /// Optionally computes an L2-normalized 3,072-float `probe_pool` embedding (`cactus_embed`)
    /// for hybrid tool/entity shortlisting.
    fn embed(&self, _text: &str, _depth: usize) -> Result<Option<Vec<f32>>, AgentError> {
        Ok(None)
    }

    /// Model identifier advertised via `/v1/models` and echoed in completion responses.
    fn model_id(&self) -> &'static str {
        "needle3"
    }

    /// Returns prefix KV cache hit/miss counters, if tracked by this backend.
    fn prefix_cache_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats::default()
    }
}

struct CachedPrefix {
    prefix: PrefixKvCache,
    grammar_mask: Option<Arc<TokenGrammarMask>>,
}

struct NeedleRuntimeState {
    ws: DecoderWorkspace,
    cache_order: VecDeque<PrefixKey>,
    prefix_caches: HashMap<PrefixKey, CachedPrefix>,
    stats: PrefixCacheStats,
}

/// Production [`AgentBackend`] powered by `needle_engine::NeedleModel` with bounded prefix KV caching.
pub struct NeedleBackend {
    model: Arc<NeedleModel>,
    max_cached_prefixes: usize,
    state: Mutex<NeedleRuntimeState>,
}

impl NeedleBackend {
    /// Creates a new [`NeedleBackend`] wrapping `model` with a bounded prefix KV cache.
    #[must_use]
    pub fn new(model: Arc<NeedleModel>, max_cached_prefixes: usize) -> Self {
        Self {
            model,
            max_cached_prefixes: max_cached_prefixes.max(1),
            state: Mutex::new(NeedleRuntimeState {
                ws: DecoderWorkspace::default(),
                cache_order: VecDeque::new(),
                prefix_caches: HashMap::new(),
                stats: PrefixCacheStats::default(),
            }),
        }
    }

    /// Returns a shared reference to the underlying [`NeedleModel`].
    #[must_use]
    pub fn model(&self) -> &Arc<NeedleModel> {
        &self.model
    }
}

impl AgentBackend for NeedleBackend {
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
        let tokenizer = self.model.tokenizer();
        let suffix_tokens = tokenizer.encode(&req.turn_suffix);

        let mut guard = self
            .state
            .lock()
            .map_err(|_| AgentError::Internal("needle backend mutex poisoned".to_owned()))?;

        // 1. Prefix KV cache lookup or cold prefix prefill (with cached compiled grammar mask).
        let (mut kv, prefix_len, grammar_mask, prefix_cache_hit) =
            if let Some(entry) = guard.prefix_caches.get(&req.prefix_key) {
                let kv = entry.prefix.clone_kv();
                let len = entry.prefix.prefix_len();
                let mask = entry.grammar_mask.clone();
                guard.stats.hits += 1;
                (kv, len, mask, true)
            } else {
                let prefix_tokens = tokenizer.encode_prompt(&req.prefix_text);
                let prefix_cache = PrefixKvCache::build(
                    &self.model,
                    &prefix_tokens,
                    req.depth,
                    self.model.header().max_seq_len,
                    &mut guard.ws,
                )?;
                let prefix_len = prefix_cache.prefix_len();
                let kv_for_turn = prefix_cache.clone_kv();
                let compiled_mask = if req.normalized_tools.is_empty() {
                    None
                } else {
                    let grammar = ToolCallGrammar::from_tools(&req.normalized_tools)?;
                    Some(Arc::new(TokenGrammarMask::new(tokenizer, grammar)))
                };

                // Evict oldest prefix if cache is at capacity.
                while guard.prefix_caches.len() >= self.max_cached_prefixes {
                    if let Some(oldest) = guard.cache_order.pop_front() {
                        guard.prefix_caches.remove(&oldest);
                    } else {
                        break;
                    }
                }
                guard.cache_order.push_back(req.prefix_key.clone());
                guard.prefix_caches.insert(
                    req.prefix_key.clone(),
                    CachedPrefix {
                        prefix: prefix_cache,
                        grammar_mask: compiled_mask.clone(),
                    },
                );
                guard.stats.misses += 1;
                (kv_for_turn, prefix_len, compiled_mask, false)
            };

        // 2. Generation options: force `<think>` (token 6) first and mask `<tool_call>` JSON.
        let opts = GenerateOptions {
            depth: req.depth,
            max_new_tokens: req.max_new_tokens,
            forced_first_token: Some(THINK_OPEN_ID),
            ..GenerateOptions::default()
        };
        let active_mask = if req.use_grammar {
            grammar_mask.as_deref()
        } else {
            None
        };

        let generated = generate_constrained(
            &self.model,
            &suffix_tokens,
            &opts,
            active_mask,
            &mut kv,
            &mut guard.ws,
        )?;
        let raw_output = tokenizer.decode(&generated.tokens);
        let parsed = parse_response(&raw_output)?;

        // 3. Score confidence via `confidence_head` (`code = 2`) when present in the `.cact` archive.
        let confidence = if self
            .model
            .probe_heads()
            .and_then(|heads| heads.confidence.as_ref())
            .is_some()
        {
            let full_tokens = kv.tokens();
            if full_tokens.is_empty() {
                None
            } else {
                Some(score_confidence(
                    &self.model,
                    full_tokens,
                    req.depth,
                    &mut guard.ws,
                )?)
            }
        } else {
            None
        };

        Ok(InferenceResult {
            raw_output,
            parsed,
            confidence,
            prefix_cache_hit,
            prompt_tokens: prefix_len + suffix_tokens.len(),
            completion_tokens: generated.tokens.len(),
        })
    }

    fn embed(&self, text: &str, depth: usize) -> Result<Option<Vec<f32>>, AgentError> {
        let has_probe = self
            .model
            .probe_heads()
            .is_some_and(|heads| heads.confidence.is_some() || heads.embedding.is_some());
        if !has_probe || text.trim().is_empty() {
            return Ok(None);
        }
        let tokens = self.model.tokenizer().encode_with_bos(text);
        let mut guard = self
            .state
            .lock()
            .map_err(|_| AgentError::Internal("needle backend mutex poisoned".to_owned()))?;
        let emb = cactus_embed(&self.model, &tokens, depth, &mut guard.ws)?;
        Ok(Some(emb))
    }

    fn prefix_cache_stats(&self) -> PrefixCacheStats {
        self.state.lock().map(|g| g.stats).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_key_is_deterministic_and_sensitive_to_depth_and_tools() {
        let k1 = PrefixKey::compute("<s><|im_start|>user\n<tools>[{\"name\":\"a\"}]</tools>", 20);
        let k2 = PrefixKey::compute("<s><|im_start|>user\n<tools>[{\"name\":\"a\"}]</tools>", 20);
        let k3 = PrefixKey::compute("<s><|im_start|>user\n<tools>[{\"name\":\"a\"}]</tools>", 12);
        let k4 = PrefixKey::compute("<s><|im_start|>user\n<tools>[{\"name\":\"b\"}]</tools>", 20);

        assert_eq!(k1, k2);
        assert_eq!(k1.hash, k2.hash);
        assert_ne!(k1, k3);
        assert_ne!(k1.hash, k3.hash);
        assert_ne!(k1, k4);
        assert_ne!(k1.hash, k4.hash);
    }
}
