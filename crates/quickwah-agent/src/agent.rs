//! High-level Home Assistant Conversation Agent orchestration.
//!
//! Wires together:
//! - `OpenAI` tool normalization (`snake_case` + alias restoration + stripping untrained keys)
//! - Hybrid lexical + `probe_pool` embedding tool/entity shortlisting (`<= 20–24` items)
//! - Prefix KV cache keying by normalized `(system, tools, depth)`
//! - `confidence_head` sigmoid gating (`act` / `confirm` / `refuse`)
//! - Fast templated confirmations for action tool results (skipping a second model pass)
//! - Natural reply formatting for query/state tool results

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use arc_swap::ArcSwap;
use ha_client::HaRegistry;

use needle_engine::prompt::{NormalizedTools, to_snake_case};
use needle_engine::{
    active_layers_for_num_layers, format_first_user_turn, format_prefix, normalize_openai_tools,
};
use serde_json::Value;
use tracing::{debug, info};

use crate::AgentError;
use crate::backend::{AgentBackend, InferenceRequest, InferenceResult, PrefixKey};
use crate::config::AgentConfig;
use crate::gating::{
    ConfidenceDecision, DEFAULT_REFUSAL_MESSAGE, ENGINE_CONFIDENCE_FLOOR,
    evaluate_confidence_with_trigger,
};
use crate::openai::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, FunctionCallOutput, ToolCallOutput,
    Usage,
};
use crate::shortlist::{
    EntitySummary, HybridShortlister, ShortlistConfig, ToolShortlister, extract_tool_search_text,
    score_entities_detailed, score_tools_detailed,
};
use crate::templates::{
    ExecutedToolCall, FollowupResolution, resolve_tool_followup, safe_query_followup_fallback,
};
use crate::trace::{
    AgentTraceObserver, AgentTurnTimings, AgentTurnTrace, ConfidenceTrace, PrefixCacheTrace,
    ShortlistTrace, TracedToolCall, TriggersTrace, preview_text,
};

/// Maximum cached tool search-text embeddings retained in [`ConversationAgent`].
const MAX_CACHED_TOOL_EMBEDDINGS: usize = 256;

/// Orchestrates OpenAI-compatible `/v1/chat/completions` turns for Home Assistant Assist.
pub struct ConversationAgent {
    backend: Arc<dyn AgentBackend>,
    shortlister: Arc<dyn ToolShortlister>,
    config: AgentConfig,
    entities: Vec<EntitySummary>,
    ha_registry: Option<Arc<ArcSwap<HaRegistry>>>,
    trace_observer: Option<Arc<dyn AgentTraceObserver>>,
    tool_embed_cache: Mutex<HashMap<(String, usize), Vec<f32>>>,
    request_counter: AtomicU64,
}

impl ConversationAgent {
    /// Creates a new [`ConversationAgent`] with the default [`HybridShortlister`].
    #[must_use]
    pub fn new(backend: Arc<dyn AgentBackend>, config: AgentConfig) -> Self {
        Self {
            backend,
            shortlister: Arc::new(HybridShortlister),
            config,
            entities: Vec::new(),
            ha_registry: None,
            trace_observer: None,
            tool_embed_cache: Mutex::new(HashMap::new()),
            request_counter: AtomicU64::new(1),
        }
    }

    /// Attaches a custom [`ToolShortlister`] (e.g. backed by `ha-client`).
    #[must_use]
    pub fn with_shortlister(mut self, shortlister: Arc<dyn ToolShortlister>) -> Self {
        self.shortlister = shortlister;
        self
    }

    /// Attaches an optional Home Assistant entity catalog for entity context shortlisting.
    #[must_use]
    pub fn with_entities(mut self, entities: Vec<EntitySummary>) -> Self {
        self.entities = entities;
        self
    }

    /// Attaches a live hot-swapped [`ha_client::HaRegistry`] synced from Home Assistant WebSocket.
    #[must_use]
    pub fn with_ha_registry(mut self, registry: Arc<ArcSwap<HaRegistry>>) -> Self {
        self.ha_registry = Some(registry);
        self
    }

    /// Attaches an optional X-Ray trace observer hook for live `/v1/chat/completions` turns.
    ///
    /// When `None` (default for standalone `quickwah-agent`) or when
    /// [`AgentTraceObserver::should_capture`] returns `false`, live turns incur zero tracing
    /// overhead.
    #[must_use]
    pub fn with_trace_observer(mut self, observer: Arc<dyn AgentTraceObserver>) -> Self {
        self.trace_observer = Some(observer);
        self
    }

    /// Returns a reference to the live Home Assistant registry handle, if configured.
    #[must_use]
    pub fn ha_registry(&self) -> Option<&Arc<ArcSwap<HaRegistry>>> {
        self.ha_registry.as_ref()
    }

    /// Returns a reference to the agent's [`AgentConfig`].
    #[must_use]
    pub const fn config(&self) -> &AgentConfig {
        &self.config
    }

    /// Returns a reference to the underlying [`AgentBackend`].
    #[must_use]
    pub fn backend(&self) -> &Arc<dyn AgentBackend> {
        &self.backend
    }

    /// Runs a self-contained dry-run turn with full X-Ray tracing enabled and zero external
    /// Home Assistant mutations.
    ///
    /// Uses the live `HaRegistry` when populated, falling back to configured static entities or
    /// `fallback_entities`, and uses `fallback_tools` for schema compilation and shortlisting.
    /// Does not invoke `self.trace_observer` so callers (such as `/api/ui/sandbox/agent`) control
    /// ring-buffer storage directly without duplicate records.
    #[allow(clippy::too_many_lines)]
    pub fn run_sandbox_dry_run(
        &self,
        prompt: &str,
        depth_override: Option<usize>,
        fallback_tools: Option<&[Value]>,
        fallback_entities: Option<&[EntitySummary]>,
    ) -> Result<AgentTurnTrace, AgentError> {
        let utterance = prompt.trim();
        if utterance.is_empty() {
            return Err(AgentError::InvalidRequest(
                "sandbox prompt must not be empty".to_owned(),
            ));
        }

        let max_layers = self.backend.max_layers();
        let depth = depth_override.unwrap_or(self.config.depth);
        let active_layers = active_layers_for_num_layers(depth, max_layers)?;
        let raw_tools = fallback_tools.unwrap_or(&[]);

        let turn_start = Instant::now();
        let live_registry = self.ha_registry.as_ref().map(|reg| reg.load());
        let entity_pool: Vec<EntitySummary> = if let Some(ref reg) = live_registry {
            let from_reg = EntitySummary::from_ha_registry(reg);
            if from_reg.is_empty() {
                if self.entities.is_empty() {
                    fallback_entities.unwrap_or(&[]).to_vec()
                } else {
                    self.entities.clone()
                }
            } else {
                from_reg
            }
        } else if self.entities.is_empty() {
            fallback_entities.unwrap_or(&[]).to_vec()
        } else {
            self.entities.clone()
        };

        let shortlist_start = Instant::now();
        let shortlist_entity_cfg = ShortlistConfig {
            max_items: self.config.effective_max_entities(),
            ..ShortlistConfig::for_entities()
        };
        let query_embedding = if !raw_tools.is_empty() || !entity_pool.is_empty() {
            self.backend.embed(utterance, depth)?
        } else {
            None
        };
        let shortlisted_entities = score_entities_detailed(
            &entity_pool,
            utterance,
            query_embedding.as_deref(),
            None,
            &shortlist_entity_cfg,
        );

        if raw_tools.is_empty() {
            let shortlist_ms = shortlist_start.elapsed().as_secs_f64() * 1000.0;
            let total_ms = turn_start.elapsed().as_secs_f64() * 1000.0;
            return Ok(AgentTurnTrace {
                prompt_user: utterance.to_owned(),
                reply_text: Some(DEFAULT_REFUSAL_MESSAGE.to_owned()),
                thinking: None,
                tool_calls: Vec::new(),
                depth,
                max_layers,
                active_layers,
                active_engram_sites: self.backend.active_engram_sites(depth),
                global_attention_layers: self.backend.global_attention_layers(),
                sliding_window: self.backend.sliding_window(),
                unpaged_bytes_saved: self.backend.unpaged_bytes_saved(depth),
                timings: AgentTurnTimings {
                    shortlist_ms,
                    prefill_ms: 0.0,
                    decode_ms: 0.0,
                    total_ms,
                },
                shortlist: ShortlistTrace {
                    total_entities: entity_pool.len(),
                    shortlisted_entities,
                    total_tools: 0,
                    shortlisted_tools: Vec::new(),
                },
                prefix_cache: PrefixCacheTrace::default(),
                triggers: TriggersTrace::default(),
                token_steps: Vec::new(),
                confidence: ConfidenceTrace {
                    head_score: None,
                    min_call_token_prob: None,
                    combined_score: None,
                    engine_floor: ENGINE_CONFIDENCE_FLOOR,
                    confirm_threshold: self.config.confidence.confirm,
                    act_threshold: self.config.confidence.act,
                    decision: "refuse".to_owned(),
                    negated: false,
                    grounded: true,
                    notes: vec!["no tools provided for dry-run turn".to_owned()],
                },
            });
        }

        let (shortlisted_tools, shortlisted_tool_traces) = self
            .shortlist_request_tools_with_trace(
                raw_tools,
                utterance,
                depth,
                query_embedding.as_deref(),
            )?;
        let shortlist_ms = shortlist_start.elapsed().as_secs_f64() * 1000.0;

        let system = if raw_tools_have_target_enums(raw_tools) {
            None
        } else {
            format_entity_context(&entity_pool, &self.config)
        };

        let mut normalized = normalize_openai_tools(&shortlisted_tools)?;
        simplify_ha_tool_names(&mut normalized);
        compact_normalized_tools(&mut normalized.tools);

        let prefix_text = format_prefix(system.as_deref(), &normalized.tools)?;
        let prefix_key = PrefixKey::compute(&prefix_text, depth);
        let turn_suffix = format_first_user_turn(utterance);

        let infer_req = InferenceRequest {
            system,
            normalized_tools: normalized.tools,
            triggers: normalized.triggers,
            utterance: utterance.to_owned(),
            prefix_key,
            prefix_text: prefix_text.clone(),
            turn_suffix: turn_suffix.clone(),
            depth,
            max_new_tokens: self.config.max_new_tokens.min(1024),
            max_think_tokens: self.config.max_think_tokens,
            use_grammar: self.config.use_grammar,
            compute_confidence: self.config.confidence.is_enabled(),
            capture_trace: true,
        };

        let infer_start = Instant::now();
        let result = self.backend.infer(&infer_req)?;
        let infer_ms = infer_start.elapsed().as_secs_f64() * 1000.0;

        let (decision, reply_text, final_calls) = self.finalize_turn_outcome(
            &result,
            &normalized.aliases,
            live_registry.as_deref().map(Arc::as_ref),
            utterance,
            raw_tools,
        );

        let total_ms = turn_start.elapsed().as_secs_f64() * 1000.0;
        let shortlist = ShortlistTrace {
            total_entities: entity_pool.len(),
            shortlisted_entities,
            total_tools: raw_tools.len(),
            shortlisted_tools: shortlisted_tool_traces,
        };

        Ok(self.build_agent_turn_trace(
            utterance,
            depth,
            max_layers,
            active_layers,
            &prefix_text,
            &turn_suffix,
            &result,
            shortlist,
            shortlist_ms,
            infer_ms,
            total_ms,
            decision,
            reply_text,
            final_calls,
        ))
    }

    /// Handles a single `/v1/chat/completions` request end-to-end.
    pub fn handle_chat_completion(
        &self,
        req: &ChatCompletionRequest,
    ) -> Result<ChatCompletionResponse, AgentError> {
        if req.messages.is_empty() {
            return Err(AgentError::InvalidRequest(
                "messages array must not be empty".to_owned(),
            ));
        }

        let completion_id = self.next_completion_id();
        let model_name = if req.model.trim().is_empty() {
            self.backend.model_id().to_owned()
        } else {
            req.model.clone()
        };

        // 1. Check if this is a post-tool-execution follow-up turn (`role: "tool"` at the tail).
        if let Some(executed) = extract_trailing_tool_results(&req.messages) {
            return Ok(Self::handle_tool_followup(
                &executed,
                completion_id,
                model_name,
            ));
        }

        // 2. Empty tool list `[]` or `tool_choice: "none"` -> refusal / no matching tool call.
        let raw_tools = req.tools.as_deref().unwrap_or(&[]);
        if raw_tools.is_empty() || req.tool_choice_is_none() {
            debug!("empty tool list or tool_choice=none; returning refusal");
            return Ok(ChatCompletionResponse::text_reply(
                completion_id,
                model_name,
                DEFAULT_REFUSAL_MESSAGE.to_owned(),
                Usage::default(),
            ));
        }

        self.run_tool_calling_turn(req, raw_tools, completion_id, model_name)
    }

    fn handle_tool_followup(
        executed: &[ExecutedToolCall],
        completion_id: String,
        model_name: String,
    ) -> ChatCompletionResponse {
        let (kind, reply) = match resolve_tool_followup(executed) {
            FollowupResolution::FastConfirmation(reply) => ("fast_confirmation", reply),
            FollowupResolution::NaturalQueryReply(reply) => ("natural_query_reply", reply),
            FollowupResolution::NeedsModelReply => (
                "deterministic_fallback",
                safe_query_followup_fallback(executed),
            ),
        };
        info!(
            tool_count = executed.len(),
            kind,
            reply = %reply,
            "completed agent tool follow-up"
        );
        ChatCompletionResponse::text_reply(completion_id, model_name, reply, Usage::default())
    }

    #[allow(clippy::too_many_lines)]
    fn run_tool_calling_turn(
        &self,
        req: &ChatCompletionRequest,
        raw_tools: &[Value],
        completion_id: String,
        model_name: String,
    ) -> Result<ChatCompletionResponse, AgentError> {
        let turn_start = Instant::now();
        let capture_trace = self
            .trace_observer
            .as_ref()
            .is_some_and(|obs| obs.should_capture());

        // 3. Extract and normalize the static system prompt and latest user utterance.
        // Move dynamic HA clock lines out of `system` into `turn_suffix` so they never bust
        // `PrefixKey`, and replace HA's giant static/live entity dump with compact shortlisted
        // `<context>` whenever we have a live HA entity catalog.
        let utterance = extract_latest_user_utterance(&req.messages).ok_or_else(|| {
            AgentError::InvalidRequest("no user message found in messages".to_owned())
        })?;
        let live_registry = self.ha_registry.as_ref().map(|reg| reg.load());
        let has_entities = live_registry.as_ref().map_or_else(
            || !self.entities.is_empty(),
            |reg| !reg.entity_summaries_slice().is_empty(),
        );
        let raw_system = extract_system_prompt(&req.messages);
        let normalized_system = raw_system
            .as_deref()
            .map(|s| normalize_system_prompt(s, has_entities));
        let system = normalized_system
            .as_ref()
            .and_then(|ns| ns.static_system.clone());
        let dynamic_context = normalized_system
            .as_ref()
            .and_then(|ns| ns.dynamic_context.as_deref());
        let entity_context = if system.as_deref().is_some_and(system_has_entity_context)
            || raw_tools_have_target_enums(raw_tools)
        {
            None
        } else if let Some(ref reg) = live_registry {
            format_ha_registry_entity_context(reg, &self.config)
        } else {
            format_entity_context(&self.entities, &self.config)
        };
        // Place entity/area `<context>` (and time/date context, only when the utterance is
        // time/date-sensitive) inside the `system` turn — NEVER inside the open `user` turn
        // after `</tools>`. Needle 3 treats everything after `</tools>` in the `user` turn as
        // part of the user's query, so injecting `<context>` or `Current time is 17:13:20` there
        // causes multi-entity hallucinations, stray numeric arguments (e.g. `temperature: 17`),
        // and `<think>` repetition loops.
        let mut system = system;
        if let Some(dyn_ctx) = dynamic_context.filter(|_| utterance_needs_clock(&utterance)) {
            match system {
                Some(ref mut sys) => {
                    if !sys.contains('\n') && !sys.contains("<context>") {
                        *sys = format!("{dyn_ctx}; {sys}");
                    } else {
                        sys.push('\n');
                        sys.push_str(dyn_ctx);
                    }
                }
                None => system = Some(dyn_ctx.to_owned()),
            }
        }
        if let Some(ctx) = entity_context {
            match system {
                Some(ref mut sys) => {
                    sys.push('\n');
                    sys.push_str(&ctx);
                }
                None => system = Some(ctx),
            }
        }

        // 4. Shortlist tools when count exceeds cap (<= 20–24) using lexical + optional probe embeddings.
        let shortlist_start = Instant::now();
        let (shortlisted_tools, shortlist_trace) = if capture_trace {
            let query_embedding = self.backend.embed(&utterance, self.config.depth)?;
            let entity_pool = live_registry.as_deref().map_or_else(
                || self.entities.clone(),
                |reg| EntitySummary::from_ha_registry(reg),
            );
            let entity_cfg = ShortlistConfig {
                max_items: self.config.effective_max_entities(),
                ..ShortlistConfig::for_entities()
            };
            let shortlisted_entities = score_entities_detailed(
                &entity_pool,
                &utterance,
                query_embedding.as_deref(),
                None,
                &entity_cfg,
            );
            let (tools, shortlisted_tools_trace) = self.shortlist_request_tools_with_trace(
                raw_tools,
                &utterance,
                self.config.depth,
                query_embedding.as_deref(),
            )?;
            (
                tools,
                Some(ShortlistTrace {
                    total_entities: entity_pool.len(),
                    shortlisted_entities,
                    total_tools: raw_tools.len(),
                    shortlisted_tools: shortlisted_tools_trace,
                }),
            )
        } else {
            (self.shortlist_request_tools(raw_tools, &utterance)?, None)
        };
        let shortlist_elapsed = shortlist_start.elapsed();

        // 5. Normalize OpenAI tools: unwrap `function`, `snake_case` + alias table, strip `triggers`/untrained keys,
        //    and compact verbose HA parameter schemas to stay well inside Needle 3's 1,024-token sliding window.
        let mut normalized = normalize_openai_tools(&shortlisted_tools)?;
        simplify_ha_tool_names(&mut normalized);
        compact_normalized_tools(&mut normalized.tools);
        let tools_used = normalized.tools.len();
        let shortlisted_names: Vec<&str> = normalized
            .tools
            .iter()
            .filter_map(|t| t.get("name").and_then(Value::as_str))
            .map(|n| normalized.aliases.restore_tool_name(n))
            .collect();
        debug!(
            utterance = %utterance,
            tools_in = raw_tools.len(),
            tools_used,
            shortlisted_tools = ?shortlisted_names,
            "shortlisted tools for agent turn"
        );

        // 6. Format static prefix (`<s>...<tools>[...]</tools>`) and compute deterministic PrefixKey.
        let prefix_text = format_prefix(system.as_deref(), &normalized.tools)?;
        let prefix_key = PrefixKey::compute(&prefix_text, self.config.depth);
        let turn_suffix = format_first_user_turn(&utterance);

        let max_new_tokens = req
            .requested_max_tokens()
            .unwrap_or(self.config.max_new_tokens)
            .min(1024);

        let infer_req = InferenceRequest {
            system,
            normalized_tools: normalized.tools,
            triggers: normalized.triggers,
            utterance: utterance.clone(),
            prefix_key,
            prefix_text: prefix_text.clone(),
            turn_suffix: turn_suffix.clone(),
            depth: self.config.depth,
            max_new_tokens,
            max_think_tokens: self.config.max_think_tokens,
            use_grammar: self.config.use_grammar,
            compute_confidence: self.config.confidence.is_enabled(),
            capture_trace,
        };

        let infer_start = Instant::now();
        let result = self.backend.infer(&infer_req)?;
        let infer_elapsed = infer_start.elapsed();
        let usage = Usage::new(result.prompt_tokens, result.completion_tokens);

        let call_names: Vec<&str> = result
            .parsed
            .tool_calls
            .iter()
            .map(|c| c.name.as_str())
            .collect();
        info!(
            utterance = %utterance,
            prompt_tokens = result.prompt_tokens,
            completion_tokens = result.completion_tokens,
            prefix_cache_hit = result.prefix_cache_hit,
            tools_in = raw_tools.len(),
            tools_used,
            depth = self.config.depth,
            confidence = ?result.confidence,
            tool_calls = result.parsed.tool_calls.len(),
            calls = ?call_names,
            is_refusal = result.parsed.is_refusal(),
            shortlist_ms = format_args!("{:.1}", shortlist_elapsed.as_secs_f64() * 1000.0),
            infer_ms = format_args!("{:.1}", infer_elapsed.as_secs_f64() * 1000.0),
            elapsed_ms = format_args!("{:.1}", turn_start.elapsed().as_secs_f64() * 1000.0),
            "completed agent tool-calling turn"
        );
        if result.completion_tokens >= max_new_tokens || result.parsed.tool_calls.is_empty() {
            debug!(
                utterance = %utterance,
                prompt_tokens = result.prompt_tokens,
                completion_tokens = result.completion_tokens,
                max_new_tokens,
                is_refusal = result.parsed.is_refusal(),
                thinking = ?result.parsed.thinking,
                raw_output = %result.raw_output,
                "agent turn emitted no tool calls or hit max_new_tokens"
            );
        }

        let (decision, reply_text, final_calls) = self.finalize_turn_outcome(
            &result,
            &normalized.aliases,
            live_registry.as_deref().map(Arc::as_ref),
            &utterance,
            raw_tools,
        );

        if let (Some(observer), Some(shortlist)) = (self.trace_observer.as_ref(), shortlist_trace) {
            let max_layers = self.backend.max_layers();
            let active_layers =
                active_layers_for_num_layers(self.config.depth, max_layers).unwrap_or_default();
            let trace = self.build_agent_turn_trace(
                &utterance,
                self.config.depth,
                max_layers,
                active_layers,
                &prefix_text,
                &turn_suffix,
                &result,
                shortlist,
                shortlist_elapsed.as_secs_f64() * 1000.0,
                infer_elapsed.as_secs_f64() * 1000.0,
                turn_start.elapsed().as_secs_f64() * 1000.0,
                decision,
                reply_text.clone(),
                final_calls.clone(),
            );
            observer.on_turn_trace(trace);
        }

        if decision == "act" && !final_calls.is_empty() {
            let mut openai_calls = Vec::with_capacity(final_calls.len());
            let mut logged_calls = Vec::with_capacity(final_calls.len());
            for (idx, call) in final_calls.into_iter().enumerate() {
                let arguments = serde_json::to_string(&call.arguments)?;
                logged_calls.push(format!("{}({arguments})", call.name));
                openai_calls.push(ToolCallOutput {
                    id: format!("call_{completion_id}_{idx}"),
                    kind: "function".to_owned(),
                    function: FunctionCallOutput {
                        name: call.name,
                        arguments,
                    },
                });
            }
            info!(
                utterance = %utterance,
                calls = ?logged_calls,
                "emitted agent tool calls"
            );
            Ok(ChatCompletionResponse::tool_calls_reply(
                completion_id,
                model_name,
                openai_calls,
                usage,
            ))
        } else {
            let reply = reply_text.unwrap_or_else(|| DEFAULT_REFUSAL_MESSAGE.to_owned());
            Ok(ChatCompletionResponse::text_reply(
                completion_id,
                model_name,
                reply,
                usage,
            ))
        }
    }

    fn finalize_turn_outcome(
        &self,
        result: &InferenceResult,
        aliases: &needle_engine::ToolAliasMap,
        live_registry: Option<&HaRegistry>,
        utterance: &str,
        raw_tools: &[Value],
    ) -> (&'static str, Option<String>, Vec<TracedToolCall>) {
        // 7. Handle explicit refusal `<tool_call>[]</tool_call>` or plain text reply.
        if result.parsed.is_refusal() {
            return (
                "refuse",
                Some(DEFAULT_REFUSAL_MESSAGE.to_owned()),
                Vec::new(),
            );
        }

        if result.parsed.tool_calls.is_empty() {
            let reply = result
                .parsed
                .text
                .clone()
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_REFUSAL_MESSAGE.to_owned());
            let decision = if reply == DEFAULT_REFUSAL_MESSAGE {
                "refuse"
            } else {
                "text"
            };
            return (decision, Some(reply), Vec::new());
        }

        // 8. Restore original Home Assistant tool & argument property names, sanitize HA
        //    domain/device_class/placeholder arguments and hallucinated `area`/`floor` values
        //    against the live HA registry, and deduplicate redundant calls.
        let mut restored_calls = result.parsed.tool_calls.clone();
        aliases.restore_calls(&mut restored_calls);
        sanitize_ha_tool_arguments(&mut restored_calls, live_registry, utterance, raw_tools);
        dedupe_tool_calls(&mut restored_calls);

        // 9. Apply confidence_head sigmoid gating (act / confirm / refuse) with trigger bypass.
        match evaluate_confidence_with_trigger(
            result.confidence,
            self.config.confidence,
            &restored_calls,
            result.triggered,
        ) {
            ConfidenceDecision::Act => {
                let traced = restored_calls
                    .into_iter()
                    .map(|c| TracedToolCall {
                        name: c.name,
                        arguments: c.arguments,
                    })
                    .collect();
                ("act", None, traced)
            }
            ConfidenceDecision::Confirm { prompt } => ("confirm", Some(prompt), Vec::new()),
            ConfidenceDecision::Refuse { message } => ("refuse", Some(message), Vec::new()),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_agent_turn_trace(
        &self,
        utterance: &str,
        depth: usize,
        max_layers: usize,
        active_layers: Vec<usize>,
        prefix_text: &str,
        turn_suffix: &str,
        result: &InferenceResult,
        shortlist: ShortlistTrace,
        shortlist_ms: f64,
        infer_ms: f64,
        total_ms: f64,
        decision: &'static str,
        reply_text: Option<String>,
        tool_calls: Vec<TracedToolCall>,
    ) -> AgentTurnTrace {
        let details = result.trace.as_ref();
        let (prefill_ms, decode_ms) =
            details.map_or((0.0, infer_ms), |d| (d.prefill_ms, d.decode_ms));
        let cached_tokens = details.map_or_else(
            || {
                if result.prefix_cache_hit {
                    result.prompt_tokens
                } else {
                    0
                }
            },
            |d| d.cached_prefix_tokens,
        );
        let prefilled_tokens = details.map_or_else(
            || result.prompt_tokens.saturating_sub(cached_tokens),
            |d| d.prefilled_tokens,
        );
        let matched_tools = details.map_or_else(Vec::new, |d| d.matched_triggers.clone());
        let min_calls_forced = details.map_or(result.triggered, |d| d.min_calls_forced);
        let token_steps = details.map_or_else(Vec::new, |d| d.token_steps.clone());

        let mut notes = Vec::new();
        if let Some(d) = details {
            if d.negated {
                notes.push("negated or prohibited utterance detected".to_owned());
            }
            for field in &d.ungrounded {
                notes.push(format!("ungrounded argument: {field}"));
            }
            for rule in &d.rules_applied {
                notes.push(format!("validation rule: {rule}"));
            }
            if d.suppressed_calls > 0 {
                notes.push(format!(
                    "suppressed {} tool call(s) during validation",
                    d.suppressed_calls
                ));
            }
        }
        if result.triggered {
            notes.push("trigger regex matched; grammar narrowed with min_calls=1".to_owned());
        }

        let grounded = details.is_none_or(|d| d.ungrounded.is_empty());

        AgentTurnTrace {
            prompt_user: utterance.to_owned(),
            reply_text,
            thinking: result.parsed.thinking.clone(),
            tool_calls,
            depth,
            max_layers,
            active_layers,
            active_engram_sites: self.backend.active_engram_sites(depth),
            global_attention_layers: self.backend.global_attention_layers(),
            sliding_window: self.backend.sliding_window(),
            unpaged_bytes_saved: self.backend.unpaged_bytes_saved(depth),
            timings: AgentTurnTimings {
                shortlist_ms,
                prefill_ms,
                decode_ms,
                total_ms,
            },
            shortlist,
            prefix_cache: PrefixCacheTrace {
                hit: result.prefix_cache_hit,
                cached_tokens,
                prefilled_tokens,
                total_prompt_tokens: result.prompt_tokens,
                prompt_prefix_preview: preview_text(prefix_text, 1200),
                prompt_suffix_preview: preview_text(turn_suffix, 600),
            },
            triggers: TriggersTrace {
                matched_tools,
                min_calls_forced,
            },
            token_steps,
            confidence: ConfidenceTrace {
                head_score: details.and_then(|d| d.head_confidence),
                min_call_token_prob: details.and_then(|d| d.min_call_token_prob),
                combined_score: result.confidence,
                engine_floor: ENGINE_CONFIDENCE_FLOOR,
                confirm_threshold: self.config.confidence.confirm,
                act_threshold: self.config.confidence.act,
                decision: decision.to_owned(),
                negated: details.is_some_and(|d| d.negated),
                grounded,
                notes,
            },
        }
    }

    fn shortlist_request_tools_with_trace(
        &self,
        raw_tools: &[Value],
        utterance: &str,
        depth: usize,
        query_embedding: Option<&[f32]>,
    ) -> Result<(Vec<Value>, Vec<crate::trace::ShortlistedToolTrace>), AgentError> {
        let cap = self.config.effective_max_tools();
        let has_triggers = raw_tools_have_triggers(raw_tools);
        let raw_bytes = if has_triggers {
            0
        } else {
            estimated_raw_tools_json_bytes(raw_tools)
        };
        let oversized_legacy = !has_triggers && raw_tools.len() > 6 && raw_bytes > 9600;
        let target_cap = if oversized_legacy {
            cap.min(8)
        } else if !has_triggers
            && raw_bytes > 4800
            && self.config.max_tools == crate::config::DEFAULT_MAX_TOOLS
        {
            cap.min(6)
        } else {
            cap
        };

        let tool_embeddings = if query_embedding.is_some() {
            let mut vecs = Vec::with_capacity(raw_tools.len());
            for tool in raw_tools {
                let text = extract_tool_search_text(tool);
                if let Some(emb) = self.cached_tool_embed(&text, depth)? {
                    vecs.push(emb);
                } else {
                    break;
                }
            }
            if vecs.len() == raw_tools.len() {
                Some(vecs)
            } else {
                None
            }
        } else {
            None
        };

        let shortlist_cfg = ShortlistConfig {
            max_items: target_cap,
            ..ShortlistConfig::default()
        };

        let selected_indices: Vec<usize> = if raw_tools.len() <= cap && !oversized_legacy {
            (0..raw_tools.len()).collect()
        } else {
            self.shortlister.shortlist_tools(
                raw_tools,
                utterance,
                query_embedding,
                tool_embeddings.as_deref(),
                &shortlist_cfg,
            )
        };

        let traces = score_tools_detailed(
            raw_tools,
            Some(&selected_indices),
            utterance,
            query_embedding,
            tool_embeddings.as_deref(),
            &shortlist_cfg,
        );
        let retained = selected_indices
            .into_iter()
            .map(|i| raw_tools[i].clone())
            .collect();
        Ok((retained, traces))
    }

    fn shortlist_request_tools(
        &self,
        raw_tools: &[Value],
        utterance: &str,
    ) -> Result<Vec<Value>, AgentError> {
        let cap = self.config.effective_max_tools();
        let has_triggers = raw_tools_have_triggers(raw_tools);
        let raw_bytes = if has_triggers {
            0
        } else {
            estimated_raw_tools_json_bytes(raw_tools)
        };
        let oversized_legacy = !has_triggers && raw_tools.len() > 6 && raw_bytes > 9600;
        if raw_tools.len() <= cap && !oversized_legacy {
            return Ok(raw_tools.to_vec());
        }
        let target_cap = if oversized_legacy {
            cap.min(8)
        } else if !has_triggers
            && raw_bytes > 4800
            && self.config.max_tools == crate::config::DEFAULT_MAX_TOOLS
        {
            cap.min(6)
        } else {
            cap
        };

        let query_embedding = self.backend.embed(utterance, self.config.depth)?;
        let tool_embeddings = if query_embedding.is_some() {
            let mut vecs = Vec::with_capacity(raw_tools.len());
            for tool in raw_tools {
                let text = extract_tool_search_text(tool);
                if let Some(emb) = self.cached_tool_embed(&text, self.config.depth)? {
                    vecs.push(emb);
                } else {
                    break;
                }
            }
            if vecs.len() == raw_tools.len() {
                Some(vecs)
            } else {
                None
            }
        } else {
            None
        };

        let shortlist_cfg = ShortlistConfig {
            max_items: target_cap,
            ..ShortlistConfig::default()
        };
        let indices = self.shortlister.shortlist_tools(
            raw_tools,
            utterance,
            query_embedding.as_deref(),
            tool_embeddings.as_deref(),
            &shortlist_cfg,
        );
        Ok(indices.into_iter().map(|i| raw_tools[i].clone()).collect())
    }

    fn cached_tool_embed(&self, text: &str, depth: usize) -> Result<Option<Vec<f32>>, AgentError> {
        let key = (text.to_owned(), depth);
        if let Ok(cache) = self.tool_embed_cache.lock() {
            if let Some(emb) = cache.get(&key) {
                return Ok(Some(emb.clone()));
            }
        }
        let Some(emb) = self.backend.embed(text, depth)? else {
            return Ok(None);
        };
        if let Ok(mut cache) = self.tool_embed_cache.lock() {
            if cache.len() >= MAX_CACHED_TOOL_EMBEDDINGS {
                cache.clear();
            }
            cache.insert(key, emb.clone());
        }
        Ok(Some(emb))
    }

    fn next_completion_id(&self) -> String {
        let seq = self.request_counter.fetch_add(1, Ordering::Relaxed);
        format!("chatcmpl-needle-{seq}")
    }
}

fn extract_system_prompt(messages: &[ChatMessage]) -> Option<String> {
    let mut parts = Vec::new();
    for msg in messages {
        if msg.role == "system" || msg.role == "developer" {
            let text = msg.text_content();
            let trimmed = text.trim();
            if !trimmed.is_empty() {
                parts.push(trimmed.to_owned());
            }
        }
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n"))
    }
}

/// Maximum characters kept for a tool's top-level `description` after compaction.
const MAX_TOOL_DESCRIPTION_CHARS: usize = 140;

/// Maximum characters kept for a parameter's `description` after compaction.
const MAX_PARAM_DESCRIPTION_CHARS: usize = 96;

/// Maximum `enum` entries retained on a parameter schema before dropping the list to a plain type.
const MAX_ENUM_ITEMS: usize = 12;

/// Noisy/untrained `OpenAPI` metadata keys stripped during tool schema compaction.
///
/// Needle 3 relies on parameter `description`, `default`, `minimum`, `maximum`, `exclusiveMinimum`,
/// `exclusiveMaximum`, `minLength`, `maxLength`, `minItems`, `maxItems`, `pattern`, `format`, and
/// `uniqueItems` for bounded grammar compilation and argument grounding, so those are preserved.
const COMPACT_STRIP_SCHEMA_KEYS: &[&str] = &["examples", "readOnly", "writeOnly"];

fn raw_tools_have_triggers(raw_tools: &[Value]) -> bool {
    raw_tools.iter().any(|tool| {
        let inner = if tool.get("type").and_then(Value::as_str) == Some("function") {
            tool.get("function").unwrap_or(tool)
        } else {
            tool
        };
        inner
            .get("triggers")
            .or_else(|| tool.get("triggers"))
            .and_then(Value::as_array)
            .is_some_and(|arr| !arr.is_empty())
    })
}

fn estimated_raw_tools_json_bytes(raw_tools: &[Value]) -> usize {
    raw_tools
        .iter()
        .map(|tool| serde_json::to_string(tool).map_or(0, |s| s.len()))
        .sum()
}

/// Strips redundant Home Assistant `<domain>__` prefixes from standard `Hass*` intent tools
/// (e.g. `intent__HassTurnOff` -> `hass_turn_off`, `climate__HassClimateSetTemperature` ->
/// `hass_climate_set_temperature`) whenever the shortened name is unique among the active tools,
/// recording the original HA name in `aliases` so `restore_calls` returns the exact name Home
/// Assistant expects. Non-intent tools (e.g. `homeassistant__GetLiveContext`, `todo__get_items`)
/// keep their domain prefix intact.
fn simplify_ha_tool_names(normalized: &mut NormalizedTools) {
    let mut candidates: Vec<Option<(String, String, String)>> =
        Vec::with_capacity(normalized.tools.len());
    let mut name_counts: HashMap<String, usize> = HashMap::with_capacity(normalized.tools.len());

    for tool in &normalized.tools {
        let Some(current_snake) = tool.get("name").and_then(Value::as_str) else {
            candidates.push(None);
            continue;
        };
        let orig = normalized.aliases.restore_tool_name(current_snake);
        let candidate = orig
            .split_once("__")
            .and_then(|(_, suffix)| {
                let snake = to_snake_case(suffix);
                snake.starts_with("hass_").then_some(snake)
            })
            .filter(|s| !s.is_empty() && s != current_snake);
        let final_name = candidate.as_deref().unwrap_or(current_snake);
        *name_counts.entry(final_name.to_owned()).or_insert(0) += 1;
        candidates.push(candidate.map(|short| (current_snake.to_owned(), orig.to_owned(), short)));
    }

    for (tool, cand) in normalized.tools.iter_mut().zip(candidates) {
        let Some((old_snake, orig_name, short_snake)) = cand else {
            continue;
        };
        if name_counts.get(&short_snake).copied().unwrap_or(0) != 1 {
            continue;
        }
        if let Some(obj) = tool.as_object_mut() {
            obj.insert("name".to_owned(), Value::String(short_snake.clone()));
        }
        normalized.aliases.tool_names.remove(&old_snake);
        normalized
            .aliases
            .tool_names
            .insert(short_snake.clone(), orig_name);
        if let Some(props) = normalized.aliases.property_names.remove(&old_snake) {
            normalized
                .aliases
                .property_names
                .insert(short_snake.clone(), props);
        }
        if let Some(patterns) = normalized.triggers.remove(&old_snake) {
            normalized.triggers.insert(short_snake, patterns);
        }
    }
}

/// Compacts normalized Needle 3 tool schemas so verbose Home Assistant parameter descriptions
/// and huge `enum` lists (e.g. 40+ `device_class` values) do not overflow Needle 3's
/// 1,024-token sliding window.
fn compact_normalized_tools(tools: &mut [Value]) {
    let dense = tools.len() >= 10;
    for tool in tools {
        let Some(obj) = tool.as_object_mut() else {
            continue;
        };
        if let Some(Value::String(desc)) = obj.get_mut("description") {
            if dense {
                compact_dense_tool_description(desc);
            }
            truncate_description(desc, MAX_TOOL_DESCRIPTION_CHARS);
        }
        if let Some(params) = obj.get_mut("parameters") {
            compact_schema_value(params, true, None, dense);
        }
    }
}

fn compact_dense_tool_description(desc: &mut String) {
    let mut s = desc.trim().to_owned();
    for marker in [" Not for ", " Never use ", " (e.g."] {
        if let Some(pos) = s.find(marker) {
            let trimmed = s[..pos].trim_end();
            s = if trimmed.ends_with('.') {
                trimmed.to_owned()
            } else {
                format!("{trimmed}.")
            };
        }
    }
    *desc = s;
}

fn truncate_description(desc: &mut String, max_chars: usize) {
    let trimmed = desc.trim();
    if trimmed.chars().count() <= max_chars {
        if trimmed.len() != desc.len() {
            *desc = trimmed.to_owned();
        }
        return;
    }
    let mut end = 0;
    for (idx, (byte_pos, _)) in trimmed.char_indices().enumerate() {
        if idx == max_chars {
            end = byte_pos;
            break;
        }
    }
    let slice = &trimmed[..end];
    let cut = slice.rfind(' ').unwrap_or(end);
    *desc = slice[..cut].trim_end().to_owned();
}

fn compact_schema_value(schema: &mut Value, is_root: bool, prop_name: Option<&str>, dense: bool) {
    let Some(obj) = schema.as_object_mut() else {
        return;
    };
    for &key in COMPACT_STRIP_SCHEMA_KEYS {
        obj.remove(key);
    }
    if let Some(Value::Array(items)) = obj.get("enum") {
        if items.len() > MAX_ENUM_ITEMS {
            obj.remove("enum");
        }
    }
    if !is_root {
        let drop_desc = if dense {
            prop_name != Some("direction")
        } else {
            obj.contains_key("enum") && !matches!(prop_name, Some("direction" | "state"))
        };
        if drop_desc {
            obj.remove("description");
        } else if let Some(Value::String(desc)) = obj.get_mut("description") {
            truncate_description(desc, MAX_PARAM_DESCRIPTION_CHARS);
        }
    }
    if let Some(Value::Object(props)) = obj.get_mut("properties") {
        for (name, prop_schema) in props.iter_mut() {
            compact_schema_value(prop_schema, false, Some(name.as_str()), dense);
        }
    }
    if let Some(items) = obj.get_mut("items") {
        compact_schema_value(items, false, None, dense);
    }
    for combiner in ["anyOf", "oneOf", "allOf"] {
        if let Some(Value::Array(variants)) = obj.get_mut(combiner) {
            for variant in variants {
                compact_schema_value(variant, false, prop_name, dense);
            }
        }
    }
}

/// Result of splitting a raw system prompt into a cacheable static prefix and
/// per-turn dynamic lines (such as Home Assistant's live clock).
struct NormalizedSystemPrompt {
    static_system: Option<String>,
    dynamic_context: Option<String>,
}

/// Normalizes a system prompt into Cactus `key: value` facts so dynamic Home Assistant fields
/// do not bust `PrefixKey` and prose boilerplate never wastes tokens inside Needle 3's window:
///
/// - HA clock lines (`Current time is ...`, `Today's date is ...`, etc.) are parsed into a
///   Cactus-formatted `date: YYYY-MM-DD <Weekday> HH:MM` dynamic fact (injected only when
///   `utterance_needs_clock` is true).
/// - `Current room: <room>` and `location: <room>` are normalized to `location: <room>`.
/// - HA boilerplate prose (`"You are a voice assistant..."`, `"Control the smart home..."`, etc.)
///   is stripped; when `strip_entity_catalog` is `true`, `Static Context:` / `Live Context:` /
///   `Available Devices:` blocks are also stripped.
/// - When no facts or preserved catalog lines remain, `static_system` becomes `None`.
fn normalize_system_prompt(raw: &str, strip_entity_catalog: bool) -> NormalizedSystemPrompt {
    let mut static_lines: Vec<String> = Vec::new();
    let mut dynamic_lines: Vec<&str> = Vec::new();
    let mut skipping_catalog = false;
    let mut in_code_fence = false;

    let is_ha_boilerplate = strip_entity_catalog
        && (raw.contains("You ARE equipped to answer questions about the current state of")
            || raw.contains("Static Context: An overview of the areas")
            || raw.contains("Live Context: An overview of the areas"));

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            if !is_ha_boilerplate && !skipping_catalog && !static_lines.is_empty() {
                static_lines.push(String::new());
            }
            continue;
        }

        if is_dynamic_clock_line(trimmed) {
            dynamic_lines.push(trimmed);
            continue;
        }

        if let Some(loc_fact) = extract_location_fact(trimmed) {
            if !static_lines.contains(&loc_fact) {
                static_lines.push(loc_fact);
            }
            continue;
        }

        if is_ha_boilerplate {
            continue;
        }

        if skipping_catalog {
            if trimmed.starts_with("```") {
                in_code_fence = !in_code_fence;
                continue;
            }
            if in_code_fence || is_catalog_continuation_line(line, trimmed) {
                continue;
            }
            if is_entity_catalog_header(trimmed) {
                continue;
            }
            skipping_catalog = false;
        }

        if strip_entity_catalog && is_entity_catalog_header(trimmed) {
            skipping_catalog = true;
            in_code_fence = false;
            continue;
        }

        if is_ha_prose_boilerplate_line(trimmed) {
            continue;
        }

        static_lines.push(line.to_owned());
    }

    while static_lines.last().is_some_and(|l| l.trim().is_empty()) {
        static_lines.pop();
    }

    let static_system = if static_lines.is_empty() {
        None
    } else if static_lines.iter().all(|l| is_fact_line(l.trim())) {
        Some(
            static_lines
                .iter()
                .map(|l| l.trim())
                .collect::<Vec<_>>()
                .join("; "),
        )
    } else {
        let static_joined = static_lines.join("\n");
        let static_trimmed = static_joined.trim();
        if static_trimmed.is_empty() {
            None
        } else {
            Some(static_trimmed.to_owned())
        }
    };

    let dynamic_context = format_dynamic_clock_facts(&dynamic_lines);

    NormalizedSystemPrompt {
        static_system,
        dynamic_context,
    }
}

fn extract_location_fact(trimmed: &str) -> Option<String> {
    let lower = trimmed.to_ascii_lowercase();
    for prefix in ["current room:", "location:"] {
        if lower.starts_with(prefix) {
            let val = trimmed[prefix.len()..].trim().trim_end_matches('.');
            if !val.is_empty() {
                return Some(format!("location: {val}"));
            }
        }
    }
    None
}

fn is_ha_prose_boilerplate_line(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("you are a voice assistant")
        || lower.starts_with("you are a home assistant voice assistant")
        || lower.starts_with("you are equipped to answer")
        || lower.starts_with("you are not equipped")
        || lower.starts_with("control the smart home")
        || lower.starts_with("answer in plain text")
        || lower.starts_with("keep it simple")
        || lower.starts_with("always answer concisely")
        || lower.starts_with("call the matching tool")
        || lower.starts_with("only use the provided tools")
}

fn is_fact_line(trimmed: &str) -> bool {
    if trimmed.is_empty() || is_entity_catalog_header(trimmed) || trimmed.starts_with("- ") {
        return false;
    }
    let Some((key, val)) = trimmed.split_once(':') else {
        return false;
    };
    let key = key.trim();
    let val = val.trim();
    !key.is_empty()
        && !val.is_empty()
        && key.len() <= 24
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b' ')
}

fn weekday_short(year: i32, month: u32, day: u32) -> &'static str {
    const OFFSETS: [i32; 12] = [0, 3, 2, 5, 0, 3, 5, 1, 4, 6, 2, 4];
    const NAMES: [&str; 7] = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"];
    let y = if month < 3 { year - 1 } else { year };
    let m_idx = usize::try_from(month.clamp(1, 12)).unwrap_or(1) - 1;
    let d = i32::try_from(day.clamp(1, 31)).unwrap_or(1);
    let idx = usize::try_from((y + y / 4 - y / 100 + y / 400 + OFFSETS[m_idx] + d).rem_euclid(7))
        .unwrap_or(0);
    NAMES[idx]
}

fn format_dynamic_clock_facts(dynamic_lines: &[&str]) -> Option<String> {
    if dynamic_lines.is_empty() {
        return None;
    }
    let joined = dynamic_lines.join(" ");
    let mut date_parts: Option<(i32, u32, u32)> = None;
    let mut time_hm: Option<(u32, u32)> = None;

    for raw_tok in joined.split_whitespace() {
        let tok =
            raw_tok.trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '-' && c != ':');
        if date_parts.is_none() {
            let mut segs = tok.split('-');
            if let (Some(ys), Some(ms), Some(ds), None) =
                (segs.next(), segs.next(), segs.next(), segs.next())
            {
                if ys.len() == 4 && ms.len() == 2 && ds.len() == 2 {
                    if let (Ok(y), Ok(m), Ok(d)) =
                        (ys.parse::<i32>(), ms.parse::<u32>(), ds.parse::<u32>())
                    {
                        if (1..=12).contains(&m) && (1..=31).contains(&d) {
                            date_parts = Some((y, m, d));
                        }
                    }
                }
            }
        }
        if time_hm.is_none() {
            let mut segs = tok.split(':');
            if let (Some(hs), Some(mins)) = (segs.next(), segs.next()) {
                let valid_sec = segs
                    .next()
                    .is_none_or(|ss| ss.len() == 2 && ss.parse::<u32>().is_ok())
                    && segs.next().is_none();
                if valid_sec && (1..=2).contains(&hs.len()) && mins.len() == 2 {
                    if let (Ok(h), Ok(min)) = (hs.parse::<u32>(), mins.parse::<u32>()) {
                        if h < 24 && min < 60 {
                            time_hm = Some((h, min));
                        }
                    }
                }
            }
        }
    }

    match (date_parts, time_hm) {
        (Some((y, m, d)), Some((h, min))) => {
            let wd = weekday_short(y, m, d);
            Some(format!("date: {y:04}-{m:02}-{d:02} {wd} {h:02}:{min:02}"))
        }
        (Some((y, m, d)), None) => {
            let wd = weekday_short(y, m, d);
            Some(format!("date: {y:04}-{m:02}-{d:02} {wd}"))
        }
        (None, Some((h, min))) => Some(format!("time: {h:02}:{min:02}")),
        (None, None) => Some(dynamic_lines.join("\n")),
    }
}

fn is_dynamic_clock_line(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("current time is ")
        || lower.starts_with("the current time is ")
        || lower.starts_with("today's date is ")
        || lower.starts_with("current date is ")
}

/// Returns `true` when the user utterance explicitly references time, dates, or scheduling so
/// Home Assistant's live clock line is relevant to include in the `system` turn.
fn utterance_needs_clock(utterance: &str) -> bool {
    let lower = utterance.to_ascii_lowercase();
    lower
        .split(|c: char| !c.is_ascii_alphanumeric())
        .any(|word| {
            matches!(
                word,
                "time"
                    | "clock"
                    | "date"
                    | "today"
                    | "tomorrow"
                    | "yesterday"
                    | "tonight"
                    | "morning"
                    | "afternoon"
                    | "evening"
                    | "night"
                    | "weekday"
                    | "day"
                    | "calendar"
                    | "schedule"
                    | "alarm"
                    | "remind"
                    | "reminder"
                    | "when"
            )
        })
}

fn is_entity_catalog_header(trimmed: &str) -> bool {
    trimmed.starts_with("Static Context:")
        || trimmed.starts_with("Live Context:")
        || trimmed.starts_with("Available Devices:")
}

fn is_catalog_continuation_line(raw_line: &str, trimmed: &str) -> bool {
    trimmed.is_empty()
        || raw_line.starts_with(' ')
        || raw_line.starts_with('\t')
        || trimmed.starts_with("- ")
        || trimmed.starts_with("names:")
        || trimmed.starts_with("domain:")
        || trimmed.starts_with("areas:")
        || trimmed.starts_with("state:")
        || trimmed.starts_with("description:")
        || trimmed.starts_with("aliases:")
}

/// Returns `true` if the incoming system prompt already carries Home Assistant's static/live
/// entity catalog, avoiding duplicate `<context>` injection.
fn system_has_entity_context(system: &str) -> bool {
    system.contains("Static Context:")
        || system.contains("Live Context:")
        || system.contains("Available Devices:")
        || system.contains("<context>")
}

/// Returns `true` when incoming tool schemas already embed explicit `target` enums (within
/// `MAX_ENUM_ITEMS`), making a separate `<context>Areas: ...; Devices: ...</context>` block
/// redundant and avoiding extra prompt tokens / first-device bias.
fn raw_tools_have_target_enums(raw_tools: &[Value]) -> bool {
    !raw_tools.is_empty()
        && raw_tools.iter().any(|tool| {
            let inner = if tool.get("type").and_then(Value::as_str) == Some("function") {
                tool.get("function").unwrap_or(tool)
            } else {
                tool
            };
            inner
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|props| props.get("target").or_else(|| props.get("area")))
                .and_then(|t| t.get("enum"))
                .and_then(Value::as_array)
                .is_some_and(|arr| !arr.is_empty() && arr.len() <= MAX_ENUM_ITEMS)
        })
}

/// Home Assistant domains prioritized when building compact `<context>` device summaries
/// so controllable devices are retained ahead of read-only sensors.
fn is_controllable_domain(domain: &str) -> bool {
    matches!(
        domain,
        "light"
            | "switch"
            | "climate"
            | "fan"
            | "cover"
            | "lock"
            | "media_player"
            | "vacuum"
            | "scene"
            | "script"
            | "input_boolean"
            | "valve"
            | "humidifier"
            | "water_heater"
            | "siren"
            | "button"
            | "select"
            | "number"
    )
}

fn format_compact_context(areas: &[&str], devices: &[&str]) -> Option<String> {
    if areas.is_empty() && devices.is_empty() {
        return None;
    }
    let mut out = String::from("<context>");
    if !areas.is_empty() {
        out.push_str("Areas: ");
        out.push_str(&areas.join(", "));
    }
    if !devices.is_empty() {
        if !areas.is_empty() {
            out.push_str("; ");
        }
        out.push_str("Devices: ");
        out.push_str(&devices.join(", "));
    }
    out.push_str("</context>");
    Some(out)
}

fn format_ha_registry_entity_context(
    registry: &HaRegistry,
    config: &AgentConfig,
) -> Option<String> {
    let summaries = registry.entity_summaries_slice();
    if summaries.is_empty() && registry.areas.is_empty() {
        return None;
    }

    let mut areas: Vec<&str> = Vec::new();
    for area in &registry.areas {
        let name = area.name.trim();
        if !name.is_empty() && !areas.contains(&name) {
            areas.push(name);
        }
    }

    let cap = config.effective_max_entities();
    let mut controllable: Vec<&str> = Vec::new();
    let mut other: Vec<&str> = Vec::new();
    for ent in summaries {
        let name = ent.name.trim();
        if name.is_empty() {
            continue;
        }
        if is_controllable_domain(&ent.domain) {
            if !controllable.contains(&name) {
                controllable.push(name);
            }
        } else if !other.contains(&name) {
            other.push(name);
        }
    }

    let mut devices: Vec<&str> = Vec::with_capacity(cap.min(controllable.len() + other.len()));
    for name in controllable.into_iter().chain(other) {
        if devices.len() >= cap {
            break;
        }
        devices.push(name);
    }

    format_compact_context(&areas, &devices)
}

fn format_entity_context(entities: &[EntitySummary], config: &AgentConfig) -> Option<String> {
    if entities.is_empty() {
        return None;
    }

    let mut areas: Vec<&str> = Vec::new();
    let mut controllable: Vec<&str> = Vec::new();
    let mut other: Vec<&str> = Vec::new();
    for ent in entities {
        if let Some(area) = ent.area.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            if !areas.contains(&area) {
                areas.push(area);
            }
        }
        let name = ent.name.trim();
        if name.is_empty() {
            continue;
        }
        if is_controllable_domain(&ent.domain) {
            if !controllable.contains(&name) {
                controllable.push(name);
            }
        } else if !other.contains(&name) {
            other.push(name);
        }
    }

    let cap = config.effective_max_entities();
    let mut devices: Vec<&str> = Vec::with_capacity(cap.min(controllable.len() + other.len()));
    for name in controllable.into_iter().chain(other) {
        if devices.len() >= cap {
            break;
        }
        devices.push(name);
    }

    format_compact_context(&areas, &devices)
}

/// Normalizes Home Assistant domain names mistakenly emitted in `device_class`, drops
/// hallucinated `area`/`floor` values (including areas never mentioned in the utterance),
/// drops generic whole-home/domain/tool-name/redundant-area placeholder `name` arguments that HA
/// cannot match, fills in `domain` from the utterance if a `HassTurnOn`/`HassTurnOff` call ends up
/// empty, and drops argument keys absent from the tool's JSON schema.
#[allow(clippy::too_many_lines)]
fn sanitize_ha_tool_arguments(
    calls: &mut [needle_engine::ToolCall],
    registry: Option<&HaRegistry>,
    utterance: &str,
    raw_tools: &[Value],
) {
    if let Some(reg) = registry {
        if !reg.entities.is_empty() || !reg.areas.is_empty() {
            sanitize_calls_against_registry(calls, reg);
        }
    }

    let utt_lower = utterance.to_ascii_lowercase();
    let mut valid_entity_names: Vec<String> = Vec::new();
    if let Some(reg) = registry {
        for ent in reg.entity_summaries_slice() {
            let lower = ent.name.trim().to_ascii_lowercase();
            if !lower.is_empty() {
                valid_entity_names.push(lower);
            }
            for alias in &ent.aliases {
                let a = alias.trim().to_ascii_lowercase();
                if !a.is_empty() {
                    valid_entity_names.push(a);
                }
            }
        }
    }

    for call in calls.iter_mut() {
        let Some(map) = call.arguments.as_object_mut() else {
            continue;
        };

        // 1. Drop hallucinated `area` values that were never mentioned in the user utterance
        //    (e.g. Needle 3 copying `"Living Room"` from `<context>` onto `"Turn all lights off."`
        //    or `"Set thermostat to 70 degrees."`). HA's IntentTool already injects satellite
        //    `preferred_area_id` when the user omits an area.
        if !utt_lower.is_empty() {
            for area_key in ["area", "area_name", "areaName"] {
                let unmentioned = map
                    .get(area_key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .is_some_and(|val| {
                        !val.is_empty() && !area_mentioned_in_utterance(val, &utt_lower, registry)
                    });
                if unmentioned {
                    map.remove(area_key);
                }
            }
        }

        // 2. Promote HA domain names mistakenly placed in `device_class` into `domain`,
        //    and drop bogus state/action words (`"on"`, `"off"`, `"turn_off"`, etc.).
        //    In Home Assistant, `light`, `switch`, `fan`, `climate`, etc. are entity domains,
        //    not `device_class` values; passing `device_class: ["light"]` fails matching.
        let mut promoted_domains: Vec<String> = Vec::new();
        if let Some(dc_val) = map.get_mut("device_class") {
            match dc_val {
                Value::Array(items) => {
                    items.retain(|item| {
                        if let Some(s) = item.as_str() {
                            if is_bogus_device_class(s) {
                                return false;
                            }
                            if let Some(dom) = ha_domain_from_misplaced_device_class(s) {
                                if !promoted_domains.iter().any(|d| d == dom) {
                                    promoted_domains.push(dom.to_owned());
                                }
                                return false;
                            }
                        }
                        true
                    });
                    if items.is_empty() {
                        map.remove("device_class");
                    }
                }
                Value::String(s) => {
                    if is_bogus_device_class(s) {
                        map.remove("device_class");
                    } else if let Some(dom) = ha_domain_from_misplaced_device_class(s) {
                        promoted_domains.push(dom.to_owned());
                        map.remove("device_class");
                    }
                }
                _ => {}
            }
        }
        if !promoted_domains.is_empty() {
            merge_domains(map, promoted_domains);
        }

        let canonical = canonical_ha_intent(&call.name);
        let is_light_set = canonical == "hasslightset";

        // 3. Drop placeholder `name` values that HA cannot match:
        //    - echoes of the tool name (`"hass_turn_off"`, `"HassTurnOff"`, etc.)
        //    - generic whole-home placeholders (`"home"`, `"house"`, `"all"`, `"everywhere"`)
        //    - `"all <domain>"` composites (e.g. `"all lights"`) and bare domain nouns
        //      (`"light"`, `"lights"`, etc.) — promoting them into `domain` when appropriate
        //    - `"<area>"` or `"<area> <domain>"` composites (e.g. `"kitchen"` or
        //      `"kitchen lights"`) when `area` is already present and no synced entity has that name.
        if let Some(name_val) = map.get("name").and_then(Value::as_str).map(str::to_owned) {
            let lower = name_val.trim().to_ascii_lowercase();
            let tool_lower = call.name.to_ascii_lowercase();
            let tool_short = call
                .name
                .split_once("__")
                .map_or(call.name.as_str(), |(_, s)| s);
            let tool_snake = to_snake_case(tool_short);
            let is_tool_echo = lower == tool_lower
                || lower == tool_short.to_ascii_lowercase()
                || lower == tool_snake;
            let is_generic_placeholder = matches!(
                lower.as_str(),
                "home" | "house" | "all" | "everywhere" | "everything"
            );
            let bare_domain = ha_domain_from_misplaced_device_class(&lower);
            let all_domain = lower
                .strip_prefix("all ")
                .map(str::trim)
                .and_then(ha_domain_from_misplaced_device_class);
            let has_other_target =
                map.contains_key("domain") || map.contains_key("area") || is_light_set;
            let matches_real_entity = valid_entity_names.iter().any(|n| n == &lower);
            let is_redundant_area_domain = !matches_real_entity
                && map.get("area").and_then(Value::as_str).is_some_and(|area| {
                    let a_lower = area.trim().to_ascii_lowercase();
                    !a_lower.is_empty()
                        && lower
                            .strip_prefix(&a_lower)
                            .map(str::trim)
                            .is_some_and(|rest| {
                                rest.is_empty()
                                    || ha_domain_from_misplaced_device_class(rest).is_some()
                            })
                });

            if is_tool_echo || is_redundant_area_domain {
                map.remove("name");
            } else if let Some(dom) = bare_domain.or(all_domain) {
                if !matches_real_entity {
                    map.remove("name");
                    if !is_light_set {
                        merge_domains(map, vec![dom.to_owned()]);
                    }
                }
            } else if is_generic_placeholder && has_other_target && !matches_real_entity {
                map.remove("name");
            }
        }

        // 4. If a HassTurnOn/HassTurnOff call ended up with no target (`name`, `area`, `floor`,
        //    or `domain` — e.g. `"Turn all lights off."` after dropping a bogus `"home"` area),
        //    infer `domain` from the user utterance so HA can execute the whole-domain command.
        let has_any_target = ["name", "area", "floor", "domain"]
            .iter()
            .any(|k| map.contains_key(*k));
        if !has_any_target && matches!(canonical.as_str(), "hassturnon" | "hassturnoff") {
            if let Some(dom) = infer_domain_from_utterance(utterance) {
                merge_domains(map, vec![dom.to_owned()]);
            }
        }

        // 5. Drop any argument keys not declared in the tool's JSON schema properties so HA
        //    never rejects the call with `Received invalid slot info`.
        if let Some(allowed) = allowed_tool_properties(raw_tools, &call.name) {
            map.retain(|k, _| allowed.iter().any(|a| a == k));
        }
    }
}

fn canonical_ha_intent(tool_name: &str) -> String {
    let trimmed = tool_name.trim();
    let short = trimmed.split_once("__").map_or(trimmed, |(_, s)| s);
    short
        .chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

fn allowed_tool_properties(raw_tools: &[Value], tool_name: &str) -> Option<Vec<String>> {
    let inner = raw_tools.iter().find_map(|tool| {
        let inner = if tool.get("type").and_then(Value::as_str) == Some("function") {
            tool.get("function").unwrap_or(tool)
        } else {
            tool
        };
        (inner.get("name").and_then(Value::as_str) == Some(tool_name)).then_some(inner)
    })?;
    let props = inner
        .get("parameters")
        .and_then(|p| p.get("properties"))
        .and_then(Value::as_object)?;
    if props.is_empty() {
        return None;
    }
    Some(props.keys().cloned().collect())
}

fn merge_domains(map: &mut serde_json::Map<String, Value>, domains: Vec<String>) {
    match map.get_mut("domain") {
        Some(Value::Array(existing)) => {
            for dom in domains {
                if !existing
                    .iter()
                    .any(|v| v.as_str().is_some_and(|s| s.eq_ignore_ascii_case(&dom)))
                {
                    existing.push(Value::String(dom));
                }
            }
        }
        Some(Value::String(existing_s)) => {
            let mut arr = vec![Value::String(existing_s.clone())];
            for dom in domains {
                if !existing_s.eq_ignore_ascii_case(&dom) {
                    arr.push(Value::String(dom));
                }
            }
            map.insert("domain".to_owned(), Value::Array(arr));
        }
        _ => {
            map.insert(
                "domain".to_owned(),
                Value::Array(domains.into_iter().map(Value::String).collect()),
            );
        }
    }
}

fn area_mentioned_in_utterance(
    area_val: &str,
    utt_lower: &str,
    registry: Option<&HaRegistry>,
) -> bool {
    let area_lower = area_val.trim().to_ascii_lowercase();
    if utt_lower.contains(&area_lower) || utt_lower.contains(&area_lower.replace('_', " ")) {
        return true;
    }
    if let Some(reg) = registry {
        for area in &reg.areas {
            let name_l = area.name.to_ascii_lowercase();
            let id_l = area.area_id.to_ascii_lowercase();
            let matches_entry = name_l == area_lower
                || id_l == area_lower
                || area
                    .aliases
                    .iter()
                    .any(|a| a.to_ascii_lowercase() == area_lower);
            if matches_entry
                && (utt_lower.contains(&name_l)
                    || utt_lower.contains(&id_l.replace('_', " "))
                    || area
                        .aliases
                        .iter()
                        .any(|a| utt_lower.contains(&a.to_ascii_lowercase())))
            {
                return true;
            }
        }
    }
    false
}

fn infer_domain_from_utterance(utterance: &str) -> Option<&'static str> {
    let lower = utterance.to_ascii_lowercase();
    for token in lower.split(|c: char| !c.is_alphanumeric()) {
        match token {
            "light" | "lights" | "lamp" | "lamps" | "bulb" | "bulbs" => return Some("light"),
            "fan" | "fans" => return Some("fan"),
            "switch" | "switches" | "plug" | "plugs" | "outlet" | "outlets" => {
                return Some("switch");
            }
            "blind" | "blinds" | "curtain" | "curtains" | "shade" | "shades" | "cover"
            | "covers" => return Some("cover"),
            "lock" | "locks" => return Some("lock"),
            _ => {}
        }
    }
    None
}

fn is_bogus_device_class(raw: &str) -> bool {
    matches!(
        raw.trim().to_ascii_lowercase().as_str(),
        "on" | "off" | "all" | "turn_on" | "turn_off" | ""
    )
}

fn ha_domain_from_misplaced_device_class(raw: &str) -> Option<&'static str> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "light" | "lights" => Some("light"),
        "switch" | "switches" => Some("switch"),
        "fan" | "fans" => Some("fan"),
        "climate" | "thermostat" => Some("climate"),
        "cover" | "covers" => Some("cover"),
        "lock" | "locks" => Some("lock"),
        "media_player" | "media_players" => Some("media_player"),
        "vacuum" | "vacuums" => Some("vacuum"),
        "scene" | "scenes" => Some("scene"),
        "script" | "scripts" => Some("script"),
        "input_boolean" => Some("input_boolean"),
        "valve" | "valves" => Some("valve"),
        "humidifier" | "humidifiers" => Some("humidifier"),
        "water_heater" => Some("water_heater"),
        "siren" | "sirens" => Some("siren"),
        "button" | "buttons" => Some("button"),
        _ => None,
    }
}

/// Removes hallucinated `area`/`floor` arguments that do not exist in the synced Home Assistant
/// registry so HA can match entities cleanly by `name` instead of failing with `MatchFailedError`.
fn sanitize_calls_against_registry(calls: &mut [needle_engine::ToolCall], registry: &HaRegistry) {
    let mut valid_areas: Vec<String> = Vec::new();
    for area in &registry.areas {
        valid_areas.push(area.name.to_ascii_lowercase());
        valid_areas.push(area.area_id.to_ascii_lowercase());
        for alias in &area.aliases {
            valid_areas.push(alias.to_ascii_lowercase());
        }
    }
    let mut valid_floors: Vec<String> = Vec::new();
    for floor in &registry.floors {
        valid_floors.push(floor.name.to_ascii_lowercase());
        valid_floors.push(floor.floor_id.to_ascii_lowercase());
        for alias in &floor.aliases {
            valid_floors.push(alias.to_ascii_lowercase());
        }
    }

    for call in calls {
        let Some(map) = call.arguments.as_object_mut() else {
            continue;
        };

        // Drop invalid or non-existent `floor` (e.g. when the HA instance defines 0 floors).
        if let Some(floor_val) = map.get("floor").and_then(Value::as_str) {
            let lower = floor_val.trim().to_ascii_lowercase();
            if valid_floors.is_empty() || !valid_floors.iter().any(|f| f == &lower) {
                map.remove("floor");
            }
        }

        // Drop hallucinated `area`/`area_name` (promoting it to `name` if `name` is absent).
        if !valid_areas.is_empty() {
            for area_key in ["area", "area_name", "areaName"] {
                let invalid_area = map
                    .get(area_key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|val| {
                        let lower = val.to_ascii_lowercase();
                        !valid_areas.iter().any(|a| a == &lower)
                    })
                    .map(str::to_owned);
                if let Some(bad_area) = invalid_area {
                    map.remove(area_key);
                    let missing_name = map
                        .get("name")
                        .and_then(Value::as_str)
                        .is_none_or(|s| s.trim().is_empty());
                    if missing_name && !bad_area.is_empty() {
                        map.insert("name".to_owned(), Value::String(bad_area));
                    }
                }
            }
        }
    }
}

/// Deduplicates redundant calls to the same `(tool_name, target)` within a single turn,
/// keeping the first emitted call.
fn dedupe_tool_calls(calls: &mut Vec<needle_engine::ToolCall>) {
    let mut seen: Vec<(String, String)> = Vec::with_capacity(calls.len());
    calls.retain(|call| {
        let target = call
            .arguments
            .get("name")
            .or_else(|| call.arguments.get("area"))
            .or_else(|| call.arguments.get("area_name"))
            .and_then(Value::as_str)
            .unwrap_or("")
            .trim()
            .to_ascii_lowercase();
        let key = (call.name.to_ascii_lowercase(), target);
        if seen.contains(&key) {
            false
        } else {
            seen.push(key);
            true
        }
    });
}

fn extract_latest_user_utterance(messages: &[ChatMessage]) -> Option<String> {
    messages
        .iter()
        .rev()
        .find(|m| m.role == "user")
        .map(ChatMessage::text_content)
        .map(|s| s.trim().to_owned())
        .filter(|s| !s.is_empty())
}

/// Extracts trailing `role: "tool"` messages and pairs them with the preceding assistant `tool_calls`.
fn extract_trailing_tool_results(messages: &[ChatMessage]) -> Option<Vec<ExecutedToolCall>> {
    if messages.last().map(|m| m.role.as_str()) != Some("tool") {
        return None;
    }

    let first_tool_idx = messages
        .iter()
        .rposition(|m| m.role != "tool")
        .map_or(0, |idx| idx + 1);

    let tool_msgs = &messages[first_tool_idx..];

    // Index tool calls from the preceding assistant message by `tool_call_id`.
    let mut call_lookup: HashMap<&str, (&str, Value)> = HashMap::new();
    if first_tool_idx > 0 {
        for msg in messages[..first_tool_idx].iter().rev() {
            if msg.role == "assistant" {
                if let Some(calls) = &msg.tool_calls {
                    for tc in calls {
                        let args = serde_json::from_str::<Value>(&tc.function.arguments)
                            .unwrap_or_else(|_| Value::Object(serde_json::Map::new()));
                        call_lookup.insert(tc.id.as_str(), (tc.function.name.as_str(), args));
                    }
                }
                break;
            }
        }
    }

    let mut executed = Vec::with_capacity(tool_msgs.len());
    for tm in tool_msgs {
        let raw = tm.text_content();
        let parsed_json = serde_json::from_str::<Value>(&raw).ok();
        let (name, arguments) = tm
            .tool_call_id
            .as_deref()
            .and_then(|id| call_lookup.get(id).cloned())
            .map_or_else(
                || {
                    (
                        tm.name.clone().unwrap_or_default(),
                        Value::Object(serde_json::Map::new()),
                    )
                },
                |(n, a)| (n.to_owned(), a),
            );
        executed.push(ExecutedToolCall {
            name,
            arguments,
            result_raw: raw,
            result_json: parsed_json,
        });
    }
    Some(executed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE_HA_SYSTEM: &str = "\
You are a voice assistant for Home Assistant.
Answer in plain text. Keep it simple and to the point.
Current time is 17:13:20. Today's date is 2026-12-07.
Static Context: An overview of the areas and the devices in this smart home:
- names: Kitchen Light
  domain: light
  areas: Kitchen
- names: Living Room Vacuum
  domain: vacuum
  areas: Living Room";

    #[test]
    fn normalize_system_strips_ha_clock_and_catalog_when_live_entities_present() {
        let out = normalize_system_prompt(SAMPLE_HA_SYSTEM, true);
        assert_eq!(out.static_system, None);
        assert_eq!(
            out.dynamic_context.as_deref(),
            Some("date: 2026-12-07 Mon 17:13")
        );

        let with_room = "\
Control the smart home using the provided tools.
Current room: kitchen
Today's date is 2026-12-11.
Current time is 19:24:05.";
        let out_room = normalize_system_prompt(with_room, true);
        assert_eq!(out_room.static_system.as_deref(), Some("location: kitchen"));
        assert_eq!(
            out_room.dynamic_context.as_deref(),
            Some("date: 2026-12-11 Fri 19:24")
        );
    }

    #[test]
    fn compact_normalized_tools_preserves_needle_schema_metadata_and_drops_huge_enums() {
        let mut tools = vec![serde_json::json!({
            "name": "hass_turn_on",
            "description": "Turns on/opens a device or entity in Home Assistant. Never use this for timers or alarms. This is a very long multi-sentence description that should be truncated cleanly at a word boundary when it exceeds the top-level character limit for tool descriptions in Needle 3.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The friendly name of the target entity",
                        "minLength": 1,
                        "maxLength": 64,
                        "examples": ["Kitchen Light"],
                        "readOnly": false
                    },
                    "brightness": {
                        "type": "integer",
                        "description": "Brightness percent from 0 to 100",
                        "minimum": 0,
                        "maximum": 100,
                        "default": 50
                    },
                    "state": {
                        "type": "string",
                        "enum": ["on", "off"],
                        "default": "on"
                    },
                    "device_class": {
                        "type": "string",
                        "description": "Device class filter",
                        "enum": [
                            "awning", "blind", "curtain", "damper", "door", "garage",
                            "gate", "shade", "shutter", "window", "outlet", "switch", "light"
                        ]
                    }
                }
            }
        })];

        compact_normalized_tools(&mut tools);
        let desc = tools[0]["description"].as_str().unwrap();
        assert!(desc.chars().count() <= MAX_TOOL_DESCRIPTION_CHARS);
        let props = &tools[0]["parameters"]["properties"];
        // Parameter descriptions and JSON Schema bounds/defaults are preserved for Needle 3.
        assert_eq!(
            props["name"]["description"],
            "The friendly name of the target entity"
        );
        assert_eq!(props["name"]["minLength"], 1);
        assert_eq!(props["name"]["maxLength"], 64);
        // Noisy OpenAPI keys are still stripped.
        assert!(props["name"].get("examples").is_none());
        assert!(props["name"].get("readOnly").is_none());
        assert_eq!(props["brightness"]["minimum"], 0);
        assert_eq!(props["brightness"]["maximum"], 100);
        assert_eq!(props["brightness"]["default"], 50);
        // Small enum (<= 12) and default are preserved.
        assert_eq!(props["state"]["enum"], serde_json::json!(["on", "off"]));
        assert_eq!(props["state"]["default"], "on");
        // Oversized enum (> 12) is dropped, while property description is retained.
        assert!(props["device_class"].get("enum").is_none());
        assert_eq!(props["device_class"]["description"], "Device class filter");
    }

    #[test]
    fn normalize_system_preserves_catalog_when_no_live_entities() {
        let out = normalize_system_prompt(SAMPLE_HA_SYSTEM, false);
        let static_sys = out.static_system.expect("static system should remain");
        assert!(!static_sys.contains("Current time is"));
        assert!(static_sys.contains("Static Context:"));
        assert!(static_sys.contains("Kitchen Light"));
        assert_eq!(
            out.dynamic_context.as_deref(),
            Some("date: 2026-12-07 Mon 17:13")
        );
    }

    #[test]
    fn normalize_system_handles_fenced_available_devices_and_preserves_custom_facts() {
        let prompt = "\
You are a voice assistant.
location: living room
Available Devices:
```csv
entity_id,name,state
light.kitchen,Kitchen Light,off
```
Always answer concisely.
unit: fahrenheit";
        let out = normalize_system_prompt(prompt, true);
        let static_sys = out.static_system.expect("facts should remain");
        assert_eq!(static_sys, "location: living room; unit: fahrenheit");
        assert!(!static_sys.contains("You are a voice assistant."));
        assert!(!static_sys.contains("Available Devices:"));
        assert!(!static_sys.contains("light.kitchen"));
    }

    #[test]
    fn sanitize_calls_drops_hallucinated_area_and_floor_and_dedupes() {
        let registry = HaRegistry::new(
            Vec::new(),
            vec![ha_client::HaArea {
                area_id: "living_room".to_owned(),
                name: "Living Room".to_owned(),
                floor_id: None,
                aliases: Vec::new(),
            }],
            Vec::new(),
        );
        let mut calls = vec![
            needle_engine::ToolCall {
                name: "climate__HassClimateSetTemperature".to_owned(),
                arguments: serde_json::json!({
                    "name": "Thermostat",
                    "area": "thermostat",
                    "floor": "main door",
                    "temperature": 70
                }),
            },
            needle_engine::ToolCall {
                name: "climate__HassClimateSetTemperature".to_owned(),
                arguments: serde_json::json!({
                    "name": "thermostat",
                    "area": "thermostat",
                    "temperature": 20
                }),
            },
            needle_engine::ToolCall {
                name: "HassTurnOn".to_owned(),
                arguments: serde_json::json!({
                    "area": "Living Room"
                }),
            },
        ];

        sanitize_calls_against_registry(&mut calls, &registry);
        dedupe_tool_calls(&mut calls);

        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].arguments["name"], "Thermostat");
        assert_eq!(calls[0].arguments["temperature"], 70);
        assert!(calls[0].arguments.get("area").is_none());
        assert!(calls[0].arguments.get("floor").is_none());
        // Valid area is preserved.
        assert_eq!(calls[1].arguments["area"], "Living Room");
    }

    #[test]
    fn simplify_ha_tool_names_strips_domain_prefix_from_hass_intents_and_restores() {
        let raw_tools = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "intent__HassTurnOff",
                    "description": "Turns off a device",
                    "parameters": {"type": "object", "properties": {}}
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "climate__HassClimateSetTemperature",
                    "description": "Sets target temperature",
                    "parameters": {"type": "object", "properties": {}}
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "homeassistant__GetLiveContext",
                    "description": "Gets live context",
                    "parameters": {"type": "object", "properties": {}}
                }
            }),
        ];
        let mut normalized = normalize_openai_tools(&raw_tools).unwrap();
        simplify_ha_tool_names(&mut normalized);

        assert_eq!(normalized.tools[0]["name"], "hass_turn_off");
        assert_eq!(normalized.tools[1]["name"], "hass_climate_set_temperature");
        // Non-Hass tools keep their domain prefix intact.
        assert_eq!(
            normalized.tools[2]["name"],
            "homeassistant_get_live_context"
        );

        let mut calls = vec![
            needle_engine::ToolCall {
                name: "hass_turn_off".to_owned(),
                arguments: serde_json::json!({"area": "kitchen"}),
            },
            needle_engine::ToolCall {
                name: "hass_climate_set_temperature".to_owned(),
                arguments: serde_json::json!({"temperature": 70}),
            },
            needle_engine::ToolCall {
                name: "homeassistant_get_live_context".to_owned(),
                arguments: serde_json::json!({}),
            },
        ];
        normalized.aliases.restore_calls(&mut calls);
        assert_eq!(calls[0].name, "intent__HassTurnOff");
        assert_eq!(calls[1].name, "climate__HassClimateSetTemperature");
        assert_eq!(calls[2].name, "homeassistant__GetLiveContext");
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn sanitize_ha_tool_arguments_promotes_domain_and_drops_hallucinations() {
        let registry = HaRegistry::new(
            vec![ha_client::HaEntity {
                entity_id: "light.kitchen_ceiling".to_owned(),
                domain: "light".to_owned(),
                name: Some("Kitchen Ceiling".to_owned()),
                original_name: None,
                friendly_name: Some("Kitchen Ceiling".to_owned()),
                area_id: Some("kitchen".to_owned()),
                aliases: Vec::new(),
                state: Some("on".to_owned()),
            }],
            vec![
                ha_client::HaArea {
                    area_id: "kitchen".to_owned(),
                    name: "Kitchen".to_owned(),
                    floor_id: None,
                    aliases: Vec::new(),
                },
                ha_client::HaArea {
                    area_id: "living_room".to_owned(),
                    name: "Living Room".to_owned(),
                    floor_id: None,
                    aliases: Vec::new(),
                },
            ],
            Vec::new(),
        );

        let raw_tools = vec![
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "intent__HassTurnOn",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "area": {"type": "string"},
                            "floor": {"type": "string"},
                            "domain": {"type": "array", "items": {"type": "string"}},
                            "device_class": {"type": "array", "items": {"type": "string"}}
                        }
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "intent__HassTurnOff",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "area": {"type": "string"},
                            "floor": {"type": "string"},
                            "domain": {"type": "array", "items": {"type": "string"}},
                            "device_class": {"type": "array", "items": {"type": "string"}}
                        }
                    }
                }
            }),
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": "light__HassLightSet",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "name": {"type": "string"},
                            "area": {"type": "string"},
                            "brightness": {"type": "integer"},
                            "color": {"type": "string"}
                        }
                    }
                }
            }),
        ];

        // 1. Misplaced `device_class: ["light"]` + unmentioned `area: "living room"` + bare `name: "lights"`.
        let mut calls = vec![needle_engine::ToolCall {
            name: "intent__HassTurnOff".to_owned(),
            arguments: serde_json::json!({
                "area": "living room",
                "device_class": ["light"],
                "name": "lights"
            }),
        }];
        sanitize_ha_tool_arguments(
            &mut calls,
            Some(&registry),
            "Turn all lights off.",
            &raw_tools,
        );
        assert_eq!(calls[0].arguments, serde_json::json!({"domain": ["light"]}));

        // 2. Mentioned area is preserved, redundant `"kitchen lights"` name is dropped when not an entity.
        let mut calls = vec![needle_engine::ToolCall {
            name: "intent__HassTurnOn".to_owned(),
            arguments: serde_json::json!({
                "area": "kitchen",
                "device_class": ["light"],
                "name": "kitchen lights"
            }),
        }];
        sanitize_ha_tool_arguments(
            &mut calls,
            Some(&registry),
            "Turn kitchen lights on.",
            &raw_tools,
        );
        assert_eq!(
            calls[0].arguments,
            serde_json::json!({"area": "kitchen", "domain": ["light"]})
        );

        // 3. Empty HassTurnOff target infers `domain: ["light"]` from utterance.
        let mut calls = vec![needle_engine::ToolCall {
            name: "intent__HassTurnOff".to_owned(),
            arguments: serde_json::json!({}),
        }];
        sanitize_ha_tool_arguments(
            &mut calls,
            Some(&registry),
            "Turn all lights off.",
            &raw_tools,
        );
        assert_eq!(calls[0].arguments, serde_json::json!({"domain": ["light"]}));

        // 4. `light__HassLightSet` with redundant `name: "kitchen"` alongside `area: "kitchen"` drops `name`.
        let mut calls = vec![needle_engine::ToolCall {
            name: "light__HassLightSet".to_owned(),
            arguments: serde_json::json!({"name": "kitchen", "area": "kitchen", "color": "green"}),
        }];
        sanitize_ha_tool_arguments(
            &mut calls,
            Some(&registry),
            "Turn kitchen lights green.",
            &raw_tools,
        );
        assert_eq!(calls[0].name, "light__HassLightSet");
        assert_eq!(
            calls[0].arguments,
            serde_json::json!({"area": "kitchen", "color": "green"})
        );

        // 5. Generic `"all lights"` name is promoted to `domain: ["light"]` when no entity has that name.
        let mut calls = vec![needle_engine::ToolCall {
            name: "intent__HassTurnOn".to_owned(),
            arguments: serde_json::json!({"name": "all lights"}),
        }];
        sanitize_ha_tool_arguments(
            &mut calls,
            Some(&registry),
            "Turn all lights on.",
            &raw_tools,
        );
        assert_eq!(calls[0].arguments, serde_json::json!({"domain": ["light"]}));

        // 6. Unknown keys absent from the tool's JSON schema properties are stripped.
        let mut calls = vec![needle_engine::ToolCall {
            name: "light__HassLightSet".to_owned(),
            arguments: serde_json::json!({"color": "green", "domain": ["light"], "bogus": 1}),
        }];
        sanitize_ha_tool_arguments(
            &mut calls,
            Some(&registry),
            "Turn all lights green.",
            &raw_tools,
        );
        assert_eq!(calls[0].arguments, serde_json::json!({"color": "green"}));
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn raw_tools_have_target_enums_controls_context_injection() {
        use std::sync::Mutex;

        struct CapturingBackend {
            seen_system: Mutex<Option<String>>,
        }
        impl AgentBackend for CapturingBackend {
            fn infer(
                &self,
                req: &InferenceRequest,
            ) -> Result<crate::backend::InferenceResult, AgentError> {
                *self.seen_system.lock().unwrap() = req.system.clone();
                Ok(crate::backend::InferenceResult {
                    raw_output: String::new(),
                    parsed: needle_engine::ParsedResponse {
                        thinking: None,
                        text: Some("ok".to_owned()),
                        tool_calls: Vec::new(),
                        has_tool_call_block: false,
                    },
                    confidence: Some(1.0),
                    triggered: false,
                    prefix_cache_hit: false,
                    prompt_tokens: 16,
                    completion_tokens: 1,
                    trace: None,
                })
            }
        }

        // Empty tools -> false.
        assert!(!raw_tools_have_target_enums(&[]));

        // Plain string `area`/`target` without `enum` -> false.
        let plain_tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "HassTurnOff",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": {"type": "string"},
                        "name": {"type": "string"}
                    }
                }
            }
        })];
        assert!(!raw_tools_have_target_enums(&plain_tools));

        // Explicit `area` enum within MAX_ENUM_ITEMS -> true.
        let area_enum_tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "set_lights",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": {"type": "string", "enum": ["all", "kitchen", "bedroom"]}
                    }
                }
            }
        })];
        assert!(raw_tools_have_target_enums(&area_enum_tools));

        // Explicit `target` enum within MAX_ENUM_ITEMS (unwrapped shape too) -> true.
        let target_enum_tools = vec![serde_json::json!({
            "name": "get_state",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {"type": "string", "enum": ["thermostat", "weather"]}
                }
            }
        })];
        assert!(raw_tools_have_target_enums(&target_enum_tools));

        // Oversized enum (> MAX_ENUM_ITEMS) -> false.
        let oversized: Vec<String> = (0..=MAX_ENUM_ITEMS).map(|i| format!("area_{i}")).collect();
        let oversized_tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "set_lights",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": {"type": "string", "enum": oversized}
                    }
                }
            }
        })];
        assert!(!raw_tools_have_target_enums(&oversized_tools));

        // Verify ConversationAgent skips `<context>` injection when target enums exist
        // and injects `<context>` when they do not.
        let reg = ha_client::HaRegistry::new(
            vec![ha_client::HaEntity {
                entity_id: "light.kitchen_ceiling".into(),
                domain: "light".into(),
                name: Some("Kitchen Ceiling".into()),
                original_name: None,
                friendly_name: Some("Kitchen Ceiling".into()),
                area_id: Some("kitchen".into()),
                aliases: Vec::new(),
                state: Some("on".into()),
            }],
            vec![ha_client::HaArea {
                area_id: "kitchen".into(),
                name: "Kitchen".into(),
                floor_id: None,
                aliases: Vec::new(),
            }],
            Vec::new(),
        );

        // With target-enum tools -> `<context>` skipped.
        let backend_enum = Arc::new(CapturingBackend {
            seen_system: Mutex::new(None),
        });
        let agent_enum = ConversationAgent::new(
            Arc::clone(&backend_enum) as Arc<dyn AgentBackend>,
            AgentConfig::default(),
        )
        .with_ha_registry(Arc::new(ArcSwap::from_pointee(reg.clone())));
        let req_enum: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "quickwah-agent",
            "messages": [
                {"role": "system", "content": "Control the smart home."},
                {"role": "user", "content": "Turn kitchen lights on."}
            ],
            "tools": area_enum_tools
        }))
        .unwrap();
        agent_enum.handle_chat_completion(&req_enum).unwrap();
        let sys_enum = backend_enum
            .seen_system
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_default();
        assert!(
            !sys_enum.contains("<context>"),
            "expected <context> to be skipped for target-enum tools, got: {sys_enum:?}"
        );

        // With plain tools -> `<context>` injected.
        let backend_plain = Arc::new(CapturingBackend {
            seen_system: Mutex::new(None),
        });
        let agent_plain = ConversationAgent::new(
            Arc::clone(&backend_plain) as Arc<dyn AgentBackend>,
            AgentConfig::default(),
        )
        .with_ha_registry(Arc::new(ArcSwap::from_pointee(reg)));
        let req_plain: ChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "quickwah-agent",
            "messages": [
                {"role": "system", "content": "Control the smart home."},
                {"role": "user", "content": "Turn kitchen lights off."}
            ],
            "tools": plain_tools
        }))
        .unwrap();
        agent_plain.handle_chat_completion(&req_plain).unwrap();
        let sys_plain = backend_plain
            .seen_system
            .lock()
            .unwrap()
            .clone()
            .unwrap_or_default();
        assert!(
            sys_plain.contains("<context>"),
            "expected <context> to be injected for plain tools, got: {sys_plain:?}"
        );
    }

    #[test]
    fn shortlist_request_tools_skips_compact_sets_and_caps_oversized_payloads() {
        struct DummyBackend;
        impl AgentBackend for DummyBackend {
            fn infer(
                &self,
                _req: &InferenceRequest,
            ) -> Result<crate::backend::InferenceResult, AgentError> {
                unreachable!("not called in shortlist unit test")
            }
        }

        let agent = ConversationAgent::new(Arc::new(DummyBackend), AgentConfig::default());
        assert_eq!(agent.config().effective_max_tools(), 16);

        // 13 compact tools (<= 16 and <= 4800 bytes) -> kept untouched without shortlisting.
        let compact_tools: Vec<Value> = (0..13)
            .map(|i| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": format!("tool_{i}"),
                        "description": "Compact smart home tool",
                        "parameters": {"type": "object", "properties": {"area": {"type": "string"}}}
                    }
                })
            })
            .collect();
        assert!(estimated_raw_tools_json_bytes(&compact_tools) <= 4800);
        let kept = agent
            .shortlist_request_tools(&compact_tools, "turn on lights")
            .unwrap();
        assert_eq!(kept.len(), 13);

        // 13 Cactus/Quickwah tools with triggers (> 9600 bytes raw JSON) -> NEVER shortlisted (100% KV cache hit).
        let long_trigger_desc = "Compact smart home tool with detailed triggers ".repeat(18);
        let triggered_tools: Vec<Value> = (0..13)
            .map(|i| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": format!("cactus_tool_{i}"),
                        "description": long_trigger_desc,
                        "triggers": ["^turn on\\b"],
                        "parameters": {"type": "object", "properties": {"area": {"type": "string"}}}
                    }
                })
            })
            .collect();
        assert!(estimated_raw_tools_json_bytes(&triggered_tools) > 9600);
        let kept_triggered = agent
            .shortlist_request_tools(&triggered_tools, "turn on lights")
            .unwrap();
        assert_eq!(kept_triggered.len(), 13);

        // 10 bloated legacy tools without triggers (> 6 and > 9600 bytes) -> shortlisted down to cap.min(8) == 8.
        let long_desc = "Very verbose Home Assistant Assist description ".repeat(25);
        let bloated_tools: Vec<Value> = (0..10)
            .map(|i| {
                serde_json::json!({
                    "type": "function",
                    "function": {
                        "name": format!("HassVerboseTool{i}"),
                        "description": long_desc,
                        "parameters": {"type": "object", "properties": {"name": {"type": "string"}}}
                    }
                })
            })
            .collect();
        assert!(estimated_raw_tools_json_bytes(&bloated_tools) > 9600);
        let trimmed = agent
            .shortlist_request_tools(&bloated_tools, "turn on lights")
            .unwrap();
        assert_eq!(trimmed.len(), 8);
    }
}
