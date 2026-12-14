//! Inference backend abstraction and `needle-engine` implementation with prefix KV caching.
//!
//! Keeping inference behind [`AgentBackend`] lets HTTP, protocol, normalization, gating,
//! shortlisting, and templating tests run fast in CI without requiring `needle3.cact`,
//! while [`NeedleBackend`] executes real Needle 3 inference when weights are present.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use needle_engine::prompt::{EOS_TAG, IM_END, TOOL_CALL_OPEN};
use needle_engine::tokenizer::THINK_OPEN_ID;
use needle_engine::{
    DecoderWorkspace, GenerateOptions, KvCache, MAX_LAYERS, NeedleModel, NeedleModelIntrospection,
    ParsedResponse, PrefixKvCache, ProbeAccumulator, TokenDecodeStep, TokenGrammarMask, ToolCall,
    ToolCallGrammar, ToolCallGrammarOptions, ValidationOptions, cactus_embed,
    generate_constrained_with_probe, generate_constrained_with_trace, is_negated_request_for_tools,
    match_triggered_tools, parse_response, validate_and_ground_calls,
};
use serde::Serialize;
use serde_json::Value;
use tracing::{debug, info, warn};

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
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct PrefixCacheStats {
    /// Number of utterances that reused a cached tool-schema KV prefix.
    pub hits: u64,
    /// Number of utterances that prefilled a fresh tool-schema KV prefix.
    pub misses: u64,
    /// Total prefix tokens currently resident across cached KV prefix entries.
    pub cached_tokens: usize,
}

impl PrefixCacheStats {
    /// Returns the cache hit ratio in `0.0..=1.0` (`0.0` if no turns have run yet).
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        let total = self.hits.saturating_add(self.misses);
        if total == 0 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            {
                self.hits as f64 / total as f64
            }
        }
    }
}

/// Complete inference request passed from [`crate::agent::ConversationAgent`] to [`AgentBackend`].
#[derive(Debug, Clone)]
pub struct InferenceRequest {
    /// Optional system prompt text (already rendered into `prefix_text`).
    pub system: Option<String>,
    /// Normalized `snake_case` tool schemas (used to compile byte-level JSON grammar constraints).
    pub normalized_tools: Vec<Value>,
    /// Extracted per-tool trigger regexes keyed by normalized `snake_case` tool name.
    pub triggers: HashMap<String, Vec<String>>,
    /// Latest raw user utterance for trigger matching, negation gating, and argument grounding.
    pub utterance: String,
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
    /// Optional cap on `<think>` reasoning tokens (`None` = unlimited, `Some(0)` = immediate `</think>`).
    pub max_think_tokens: Option<usize>,
    /// Whether to enforce byte-level JSON grammar masking after `<tool_call>`.
    pub use_grammar: bool,
    /// Whether user-configured confidence thresholds (`act` / `confirm`) are enabled.
    ///
    /// [`NeedleBackend`] accumulates `confidence_head` whenever `compute_confidence` is `true`
    /// and the model ships a confidence probe head; when `false` (default `0.0 / 0.0`),
    /// `validate_and_ground_calls` enforces the default `0.10` floor on `min_call_token_prob`
    /// alone (avoiding false suppressions from `confidence_head` on multi-tool smart-home
    /// schemas, truncated `<think>` budgets, or STT mishearings).
    pub compute_confidence: bool,
    /// When `true`, captures detailed per-token decode traces and stage timings (zero overhead
    /// when `false`).
    pub capture_trace: bool,
}

/// Opt-in X-Ray trace details captured during a single [`AgentBackend::infer`] call.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct InferenceTraceDetails {
    /// Elapsed milliseconds spent in prompt prefill (prefix build on miss + turn suffix).
    pub prefill_ms: f64,
    /// Elapsed milliseconds spent in autoregressive constrained decoding.
    pub decode_ms: f64,
    /// Number of prompt tokens served from the prefix KV cache (`0` on miss).
    pub cached_prefix_tokens: usize,
    /// Number of prompt tokens freshly prefilled on this turn.
    pub prefilled_tokens: usize,
    /// Normalized tool names matched by `"triggers"` regexes.
    pub matched_triggers: Vec<String>,
    /// Whether grammar narrowing with `min_calls = 1` was activated by trigger matches.
    pub min_calls_forced: bool,
    /// Per-token grammar-constrained decode trace steps.
    pub token_steps: Vec<TokenDecodeStep>,
    /// Probe `confidence_head` sigmoid score (if model carries one).
    pub head_confidence: Option<f32>,
    /// Minimum grammar-masked softmax probability observed across non-forced tool-call tokens.
    pub min_call_token_prob: Option<f32>,
    /// Whether the utterance was flagged as negated/prohibited/reported speech.
    pub negated: bool,
    /// Fully-qualified `<tool>.<property>` names flagged ungrounded during validation.
    pub ungrounded: Vec<String>,
    /// Validation/grounding gate rule identifiers applied.
    pub rules_applied: Vec<String>,
    /// Number of tool calls suppressed by validation gates.
    pub suppressed_calls: usize,
}

/// Result returned by [`AgentBackend::infer`].
#[derive(Debug, Clone)]
pub struct InferenceResult {
    /// Raw decoded assistant output text.
    pub raw_output: String,
    /// Parsed `<think>` / `<tool_call>` structure (post-validation/grounding).
    pub parsed: ParsedResponse,
    /// Optional dual-signal confidence score (`min(head_confidence, min_call_token_prob)`).
    pub confidence: Option<f32>,
    /// `true` when a tool `"triggers"` regex matched this non-negated utterance.
    pub triggered: bool,
    /// `true` when the static tool-schema prefix was served from the prefix KV cache.
    pub prefix_cache_hit: bool,
    /// Number of prompt tokens (prefix + suffix).
    pub prompt_tokens: usize,
    /// Number of generated completion tokens.
    pub completion_tokens: usize,
    /// Opt-in X-Ray trace details (always `None` when `req.capture_trace == false`).
    pub trace: Option<InferenceTraceDetails>,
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
        "quickwah-agent"
    }

    /// Returns prefix KV cache hit/miss counters, if tracked by this backend.
    fn prefix_cache_stats(&self) -> PrefixCacheStats {
        PrefixCacheStats::default()
    }

    /// Returns full read-only `.cact` model introspection at `depth`, if backed by a [`NeedleModel`].
    fn model_introspection(&self, _depth: usize) -> Option<NeedleModelIntrospection> {
        None
    }

    /// Returns the exact bytes of skipped decoder blocks + Engram tables left unpaged in `mmap`
    /// at `depth`.
    fn unpaged_bytes_saved(&self, _depth: usize) -> usize {
        0
    }

    /// Returns the Engram site layer indices active at `depth`.
    fn active_engram_sites(&self, _depth: usize) -> Vec<usize> {
        Vec::new()
    }

    /// Returns the global-attention layer indices (`[4, 9, 14, 19]` for full Needle 3).
    fn global_attention_layers(&self) -> Vec<usize> {
        vec![4, 9, 14, 19]
    }

    /// Returns the local attention sliding window in tokens (`1024` for Needle 3).
    fn sliding_window(&self) -> usize {
        1024
    }

    /// Returns the maximum ladder depth (`num_layers`) supported by this backend.
    fn max_layers(&self) -> usize {
        MAX_LAYERS
    }
}

struct CachedPrefix {
    prefix: PrefixKvCache,
    grammar_mask: Option<Arc<TokenGrammarMask>>,
}

struct NeedleRuntimeState {
    ws: DecoderWorkspace,
    working_kv: KvCache,
    working_probe: Option<ProbeAccumulator>,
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
    /// Creates a new [`NeedleBackend`] wrapping `model` with a bounded prefix KV cache
    /// and a pre-allocated working [`KvCache`] reused across turns via in-place restore.
    #[must_use]
    pub fn new(model: Arc<NeedleModel>, max_cached_prefixes: usize) -> Self {
        let working_kv = model.new_kv_cache_with_max_seq(model.header().max_seq_len);
        Self {
            model,
            max_cached_prefixes: max_cached_prefixes.max(1),
            state: Mutex::new(NeedleRuntimeState {
                ws: DecoderWorkspace::default(),
                working_kv,
                working_probe: None,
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

    /// Looks up or builds the cached prefix KV state, restoring it in-place into `rt.working_kv`
    /// (and `rt.working_probe` when `use_probe` is enabled).
    fn prepare_prefix_state(
        &self,
        rt: &mut NeedleRuntimeState,
        req: &InferenceRequest,
        use_probe: bool,
    ) -> Result<(usize, Option<Arc<TokenGrammarMask>>, bool), AgentError> {
        let cache_hit = rt
            .prefix_caches
            .get(&req.prefix_key)
            .is_some_and(|entry| !use_probe || entry.prefix.has_probe());

        if cache_hit {
            let entry = &rt.prefix_caches[&req.prefix_key];
            entry.prefix.restore_into(&mut rt.working_kv);
            if use_probe {
                entry.prefix.restore_probe_into(&mut rt.working_probe);
            }
            let len = entry.prefix.prefix_len();
            let mask = entry.grammar_mask.clone();
            rt.stats.hits += 1;
            return Ok((len, mask, true));
        }

        let tokenizer = self.model.tokenizer();
        let prefix_tokens = tokenizer.encode_prompt(&req.prefix_text);
        let prefix_cache = PrefixKvCache::build_with_probe(
            &self.model,
            &prefix_tokens,
            req.depth,
            self.model.header().max_seq_len,
            use_probe,
            &mut rt.ws,
        )?;
        let prefix_len = prefix_cache.prefix_len();
        prefix_cache.restore_into(&mut rt.working_kv);
        if use_probe {
            prefix_cache.restore_probe_into(&mut rt.working_probe);
        }
        let compiled_mask = if req.normalized_tools.is_empty() {
            None
        } else {
            let grammar = ToolCallGrammar::from_tools(&req.normalized_tools)?;
            Some(Arc::new(TokenGrammarMask::new(tokenizer, grammar)))
        };

        // If replacing an existing key (e.g. upgrading a probe-less entry), keep cache_order deduplicated.
        if rt.prefix_caches.contains_key(&req.prefix_key) {
            rt.cache_order.retain(|k| k != &req.prefix_key);
        } else {
            while rt.prefix_caches.len() >= self.max_cached_prefixes {
                if let Some(oldest) = rt.cache_order.pop_front() {
                    rt.prefix_caches.remove(&oldest);
                } else {
                    break;
                }
            }
        }
        rt.cache_order.push_back(req.prefix_key.clone());
        rt.prefix_caches.insert(
            req.prefix_key.clone(),
            CachedPrefix {
                prefix: prefix_cache,
                grammar_mask: compiled_mask.clone(),
            },
        );
        rt.stats.misses += 1;
        rt.stats.cached_tokens = rt
            .prefix_caches
            .values()
            .map(|entry| entry.prefix.prefix_len())
            .sum();
        Ok((prefix_len, compiled_mask, false))
    }
}

impl AgentBackend for NeedleBackend {
    #[allow(clippy::too_many_lines)]
    fn infer(&self, req: &InferenceRequest) -> Result<InferenceResult, AgentError> {
        let tokenizer = self.model.tokenizer();
        let suffix_tokens = tokenizer.encode(&req.turn_suffix);
        let has_confidence_head = self
            .model
            .probe_heads()
            .is_some_and(|h| h.confidence.is_some());
        let use_probe_for_gating = req.compute_confidence && has_confidence_head;
        let use_probe_for_run = use_probe_for_gating || (req.capture_trace && has_confidence_head);

        let mut guard = self
            .state
            .lock()
            .map_err(|_| AgentError::Internal("needle backend mutex poisoned".to_owned()))?;
        let rt = &mut *guard;

        // 1. Always reuse the full-toolset PrefixKvCache (100% KV cache hit rate even when
        //    per-turn triggers fire) and restore probe state into persistent `working_probe`.
        let prefix_start = req.capture_trace.then(Instant::now);
        let (prefix_len, cached_mask, prefix_cache_hit) =
            self.prepare_prefix_state(rt, req, use_probe_for_run)?;
        let prefix_prepare_ms = prefix_start.map_or(0.0, |t| t.elapsed().as_secs_f64() * 1000.0);

        // 2. Match per-tool trigger regexes (skipped on negated utterances) and build a narrowed
        //    per-turn grammar mask (`min_calls: 1`) when triggers fire without busting KV cache.
        let matched = if is_negated_request_for_tools(&req.utterance, &req.normalized_tools) {
            Vec::new()
        } else {
            match_triggered_tools(&req.triggers, &req.utterance)
        };
        let triggered = !matched.is_empty();

        let triggered_mask = if triggered && req.use_grammar && !req.normalized_tools.is_empty() {
            let allowed_tools: HashSet<String> = matched.iter().cloned().collect();
            let grammar = ToolCallGrammar::from_tools_with_options(
                &req.normalized_tools,
                &ToolCallGrammarOptions {
                    allowed_tools: Some(allowed_tools),
                    min_calls: 1,
                    max_calls: None,
                },
            )?;
            Some(TokenGrammarMask::new(tokenizer, grammar))
        } else {
            None
        };

        let active_mask = if req.use_grammar {
            triggered_mask.as_ref().or(cached_mask.as_deref())
        } else {
            None
        };
        let opts = GenerateOptions {
            depth: req.depth,
            max_new_tokens: req.max_new_tokens,
            forced_first_token: Some(THINK_OPEN_ID),
            max_think_tokens: req.max_think_tokens,
            think_repetition_penalty: think_repetition_penalty_for_depth(req.depth),
            force_tool_call_after_think: active_mask.is_some(),
            ..GenerateOptions::default()
        };

        let active_probe = if use_probe_for_run {
            rt.working_probe.as_mut()
        } else {
            None
        };

        let (generated, token_steps, suffix_prefill_ms, decode_ms) = if req.capture_trace {
            let traced = generate_constrained_with_trace(
                &self.model,
                &suffix_tokens,
                &opts,
                active_mask,
                &mut rt.working_kv,
                active_probe,
                &mut rt.ws,
            )?;
            (
                traced.output,
                Some(traced.token_steps),
                traced.prefill_ms,
                traced.decode_ms,
            )
        } else {
            let out = generate_constrained_with_probe(
                &self.model,
                &suffix_tokens,
                &opts,
                active_mask,
                &mut rt.working_kv,
                active_probe,
                &mut rt.ws,
            )?;
            (out, None, 0.0, 0.0)
        };
        let prompt_tokens = prefix_len + suffix_tokens.len();
        let completion_tokens = generated.tokens.len();
        let raw_output = tokenizer.decode(&generated.tokens);
        let mut parsed =
            parse_response_with_recovery(&raw_output, prompt_tokens, completion_tokens);

        // 3. Finalize `confidence_head` (`code = 2`) whenever accumulated for gating or tracing.
        let head_confidence = if use_probe_for_run {
            rt.working_probe
                .as_ref()
                .map(|acc| acc.finalize_confidence(&self.model))
                .transpose()?
                .flatten()
        } else {
            None
        };
        let gating_head_confidence = if use_probe_for_gating {
            head_confidence
        } else {
            None
        };

        // 4. Run `needle-engine` post-decode validation & grounding BEFORE alias restoration.
        let validated = validate_and_ground_calls(
            parsed.tool_calls,
            &req.normalized_tools,
            &req.utterance,
            req.system.as_deref(),
            gating_head_confidence,
            generated.min_call_token_prob,
            ValidationOptions {
                triggered,
                ..ValidationOptions::default()
            },
        );
        if !validated.suppressed_calls.is_empty() || validated.negation {
            info!(
                utterance = %req.utterance,
                triggered,
                negation = validated.negation,
                suppressed_calls = validated.suppressed_calls.len(),
                ungrounded = ?validated.ungrounded,
                rules_applied = ?validated.rules_applied,
                confidence = ?validated.confidence,
                "withheld or modified tool calls during post-decode validation"
            );
        } else if !validated.ungrounded.is_empty() || !validated.rules_applied.is_empty() {
            debug!(
                utterance = %req.utterance,
                triggered,
                ungrounded = ?validated.ungrounded,
                rules_applied = ?validated.rules_applied,
                head_confidence = ?gating_head_confidence,
                min_call_token_prob = ?generated.min_call_token_prob,
                combined_confidence = ?validated.confidence,
                "applied post-decode grounding rules"
            );
        }
        parsed.tool_calls = validated.function_calls;
        if parsed.tool_calls.is_empty() && !validated.suppressed_calls.is_empty() {
            parsed.has_tool_call_block = true;
            parsed.text = None;
        }

        let trace = if req.capture_trace {
            let cached_prefix_tokens = if prefix_cache_hit { prefix_len } else { 0 };
            let prefilled_tokens = if prefix_cache_hit {
                suffix_tokens.len()
            } else {
                prompt_tokens
            };
            Some(InferenceTraceDetails {
                prefill_ms: prefix_prepare_ms + suffix_prefill_ms,
                decode_ms,
                cached_prefix_tokens,
                prefilled_tokens,
                matched_triggers: matched,
                min_calls_forced: triggered_mask.is_some(),
                token_steps: token_steps.unwrap_or_default(),
                head_confidence,
                min_call_token_prob: generated.min_call_token_prob,
                negated: validated.negation,
                ungrounded: validated.ungrounded,
                rules_applied: validated
                    .rules_applied
                    .into_iter()
                    .map(str::to_owned)
                    .collect(),
                suppressed_calls: validated.suppressed_calls.len(),
            })
        } else {
            None
        };

        Ok(InferenceResult {
            raw_output,
            parsed,
            confidence: validated.confidence,
            triggered,
            prefix_cache_hit,
            prompt_tokens,
            completion_tokens,
            trace,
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

    fn model_introspection(&self, depth: usize) -> Option<NeedleModelIntrospection> {
        self.model.introspect(depth).ok()
    }

    fn unpaged_bytes_saved(&self, depth: usize) -> usize {
        self.model.unpaged_bytes_saved(depth).unwrap_or(0)
    }

    fn active_engram_sites(&self, depth: usize) -> Vec<usize> {
        self.model.active_engram_sites(depth).unwrap_or_default()
    }

    fn global_attention_layers(&self) -> Vec<usize> {
        self.model.global_attention_layers()
    }

    fn sliding_window(&self) -> usize {
        self.model.header().sliding_window
    }

    fn max_layers(&self) -> usize {
        self.model.header().num_layers
    }
}

/// Parses raw Needle 3 output, recovering complete JSON arrays when `</tool_call>` is missing
/// and falling back to an explicit refusal (HTTP 200) instead of HTTP 500 when generation was
/// truncated mid-`<tool_call>` (preventing upstream `OpenAI` clients like Home Assistant `LiteLLM`
/// from retrying deterministic decodes 3× and surfacing `"Error talking to API"`).
fn parse_response_with_recovery(
    raw_output: &str,
    prompt_tokens: usize,
    completion_tokens: usize,
) -> ParsedResponse {
    match parse_response(raw_output) {
        Ok(parsed) => parsed,
        Err(err) => {
            if let Some(open_pos) = raw_output.find(TOOL_CALL_OPEN) {
                let after_open = raw_output[open_pos + TOOL_CALL_OPEN.len()..].trim();
                let candidate = after_open
                    .strip_suffix(EOS_TAG)
                    .unwrap_or(after_open)
                    .trim_end();
                let candidate = candidate.strip_suffix(IM_END).unwrap_or(candidate).trim();
                if let Ok(calls) = serde_json::from_str::<Vec<ToolCall>>(candidate) {
                    warn!(
                        prompt_tokens,
                        completion_tokens,
                        recovered_calls = calls.len(),
                        "recovered valid JSON from unclosed <tool_call> tag"
                    );
                    return ParsedResponse {
                        thinking: None,
                        tool_calls: calls,
                        has_tool_call_block: true,
                        text: None,
                    };
                }
                let salvaged = salvage_leading_tool_calls(candidate);
                if !salvaged.is_empty() {
                    warn!(
                        prompt_tokens,
                        completion_tokens,
                        recovered_calls = salvaged.len(),
                        "salvaged complete leading tool call(s) from truncated <tool_call> array"
                    );
                    return ParsedResponse {
                        thinking: None,
                        tool_calls: salvaged,
                        has_tool_call_block: true,
                        text: None,
                    };
                }
            }

            let preview_src = raw_output
                .find(TOOL_CALL_OPEN)
                .map_or(raw_output, |pos| &raw_output[pos..]);
            let preview: String = preview_src.chars().take(600).collect();
            warn!(
                error = %err,
                prompt_tokens,
                completion_tokens,
                raw_preview = %preview,
                "failed to parse model <tool_call> output; returning graceful refusal"
            );
            debug!(
                error = %err,
                prompt_tokens,
                completion_tokens,
                raw_output = %raw_output,
                "full raw model output on <tool_call> parse failure"
            );
            ParsedResponse {
                thinking: None,
                tool_calls: Vec::new(),
                has_tool_call_block: true,
                text: None,
            }
        }
    }
}

/// Extracts and deduplicates any complete leading `{...}` [`ToolCall`] objects from a truncated
/// `<tool_call>[{...}, {...` JSON array.
fn salvage_leading_tool_calls(candidate: &str) -> Vec<ToolCall> {
    let trimmed = candidate.trim_start();
    let Some(rest) = trimmed.strip_prefix('[') else {
        return Vec::new();
    };
    let mut calls = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    let mut depth = 0usize;
    let mut obj_start: Option<usize> = None;

    for (idx, ch) in rest.char_indices() {
        if in_string {
            if escaped {
                escaped = false;
            } else if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_string = false;
            }
            continue;
        }
        match ch {
            '"' => in_string = true,
            '{' => {
                if depth == 0 {
                    obj_start = Some(idx);
                }
                depth += 1;
            }
            '}' => {
                if depth == 0 {
                    break;
                }
                depth -= 1;
                if depth == 0 {
                    if let Some(start) = obj_start.take() {
                        if let Ok(call) = serde_json::from_str::<ToolCall>(&rest[start..=idx]) {
                            if !calls.contains(&call) {
                                calls.push(call);
                            }
                        }
                    }
                }
            }
            ']' if depth == 0 => break,
            _ => {}
        }
    }
    calls
}

/// Mild repetition penalty applied at reduced ladder depths (`L < MAX_LAYERS`) to break greedy
/// `<think>` repetition loops without stretching full-depth (`L = 20`) reasoning traces.
const fn think_repetition_penalty_for_depth(depth: usize) -> f32 {
    if depth < MAX_LAYERS { 1.15 } else { 1.0 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn think_repetition_penalty_is_gated_below_full_depth() {
        assert!((think_repetition_penalty_for_depth(8) - 1.15).abs() < f32::EPSILON);
        assert!((think_repetition_penalty_for_depth(12) - 1.15).abs() < f32::EPSILON);
        assert!((think_repetition_penalty_for_depth(16) - 1.15).abs() < f32::EPSILON);
        assert!((think_repetition_penalty_for_depth(MAX_LAYERS) - 1.0).abs() < f32::EPSILON);
    }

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

    #[test]
    fn recovery_parses_complete_json_missing_closing_tool_call_tag() {
        let raw = r#"<think>Set thermostat.</think>
<tool_call>[{"name":"hass_climate_set_temperature","arguments":{"temperature":70}}]<|im_end|>"#;
        let parsed = parse_response_with_recovery(raw, 400, 50);
        assert!(parsed.has_tool_call_block);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(parsed.tool_calls[0].name, "hass_climate_set_temperature");
    }

    #[test]
    fn recovery_returns_graceful_refusal_on_truncated_tool_call() {
        let raw = r#"<think>Long reasoning...</think>
<tool_call>[{"name":"hass_climate_set_temperature","arguments":{"temp"#;
        let parsed = parse_response_with_recovery(raw, 400, 384);
        assert!(parsed.is_refusal());
        assert_eq!(parsed.tool_calls.len(), 0);
    }

    #[test]
    fn recovery_salvages_and_deduplicates_complete_leading_calls_from_truncated_array() {
        let raw = r#"<think>Set thermostat.</think>
<tool_call>[{"name":"climate_hass_climate_set_temperature","arguments":{"name":"Thermostat","temperature":70}},{"name":"climate_hass_climate_set_temperature","arguments":{"name":"Thermostat","temperature":70}},{"name":"climate_hass_climate_set_temperature","arguments":{"temp"#;
        let parsed = parse_response_with_recovery(raw, 650, 384);
        assert!(parsed.has_tool_call_block);
        assert_eq!(parsed.tool_calls.len(), 1);
        assert_eq!(
            parsed.tool_calls[0].name,
            "climate_hass_climate_set_temperature"
        );
    }
}
