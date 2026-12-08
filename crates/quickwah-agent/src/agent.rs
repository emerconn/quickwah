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

use needle_engine::prompt::format_tool_result_turn_raw;
use needle_engine::{format_first_user_turn, format_prefix, normalize_openai_tools};
use serde_json::Value;
use tracing::{debug, info};

use crate::AgentError;
use crate::backend::{AgentBackend, InferenceRequest, PrefixKey};
use crate::config::AgentConfig;
use crate::gating::{ConfidenceDecision, DEFAULT_REFUSAL_MESSAGE, evaluate_confidence};
use crate::openai::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, FunctionCallOutput, ToolCallOutput,
    Usage,
};
use crate::shortlist::{
    EntitySummary, HybridShortlister, ShortlistConfig, ToolShortlister, extract_tool_search_text,
    shortlist_entities,
};
use crate::templates::{ExecutedToolCall, FollowupResolution, resolve_tool_followup};

/// Maximum cached tool search-text embeddings retained in [`ConversationAgent`].
const MAX_CACHED_TOOL_EMBEDDINGS: usize = 256;

/// Orchestrates OpenAI-compatible `/v1/chat/completions` turns for Home Assistant Assist.
pub struct ConversationAgent {
    backend: Arc<dyn AgentBackend>,
    shortlister: Arc<dyn ToolShortlister>,
    config: AgentConfig,
    entities: Vec<EntitySummary>,
    ha_registry: Option<Arc<ArcSwap<HaRegistry>>>,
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
            return self.handle_tool_followup(req, &executed, completion_id, model_name);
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
        &self,
        req: &ChatCompletionRequest,
        executed: &[ExecutedToolCall],
        completion_id: String,
        model_name: String,
    ) -> Result<ChatCompletionResponse, AgentError> {
        match resolve_tool_followup(executed) {
            FollowupResolution::FastConfirmation(reply) => {
                info!(
                    tool_count = executed.len(),
                    kind = "fast_confirmation",
                    "completed agent tool follow-up"
                );
                Ok(ChatCompletionResponse::text_reply(
                    completion_id,
                    model_name,
                    reply,
                    Usage::default(),
                ))
            }
            FollowupResolution::NaturalQueryReply(reply) => {
                info!(
                    tool_count = executed.len(),
                    kind = "natural_query_reply",
                    "completed agent tool follow-up"
                );
                Ok(ChatCompletionResponse::text_reply(
                    completion_id,
                    model_name,
                    reply,
                    Usage::default(),
                ))
            }
            FollowupResolution::NeedsModelReply => {
                self.run_tool_result_model_pass(req, executed, completion_id, model_name)
            }
        }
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

        // 3. Extract and normalize the static system prompt and latest user utterance.
        // Move dynamic HA clock lines out of `system` into `turn_suffix` so they never bust
        // `PrefixKey`, and replace HA's giant static/live entity dump with compact shortlisted
        // `<context>` whenever we have a live HA entity catalog.
        let utterance = extract_latest_user_utterance(&req.messages).ok_or_else(|| {
            AgentError::InvalidRequest("no user message found in messages".to_owned())
        })?;
        let live_entities = self
            .ha_registry
            .as_ref()
            .map(|reg| EntitySummary::from_ha_registry(&reg.load()));
        let active_entities = live_entities.as_deref().unwrap_or(&self.entities);
        let raw_system = extract_system_prompt(&req.messages);
        let normalized_system = raw_system
            .as_deref()
            .map(|s| normalize_system_prompt(s, !active_entities.is_empty()));
        let system = normalized_system
            .as_ref()
            .and_then(|ns| ns.static_system.clone());
        let dynamic_context = normalized_system
            .as_ref()
            .and_then(|ns| ns.dynamic_context.as_deref());
        let entity_context = if system.as_deref().is_some_and(system_has_entity_context) {
            None
        } else {
            format_entity_context(active_entities, &utterance, &self.config)
        };

        // 4. Shortlist tools when count exceeds cap (<= 20–24) using lexical + optional probe embeddings.
        let shortlist_start = Instant::now();
        let shortlisted_tools = self.shortlist_request_tools(raw_tools, &utterance)?;
        let shortlist_elapsed = shortlist_start.elapsed();

        // 5. Normalize OpenAI tools: unwrap `function`, `snake_case` + alias table, strip `triggers`/untrained keys.
        let normalized = normalize_openai_tools(&shortlisted_tools)?;
        let tools_used = normalized.tools.len();

        // 6. Format static prefix (`<s>...<tools>[...]</tools>`) and compute deterministic PrefixKey.
        let prefix_text = format_prefix(system.as_deref(), &normalized.tools)?;
        let prefix_key = PrefixKey::compute(&prefix_text, self.config.depth);
        let mut turn_suffix = String::new();
        if let Some(dyn_ctx) = dynamic_context {
            turn_suffix.push('\n');
            turn_suffix.push_str(dyn_ctx);
        }
        if let Some(ctx) = entity_context {
            turn_suffix.push('\n');
            turn_suffix.push_str(&ctx);
        }
        turn_suffix.push_str(&format_first_user_turn(&utterance));

        let max_new_tokens = req
            .requested_max_tokens()
            .unwrap_or(self.config.max_new_tokens)
            .min(1024);

        let infer_req = InferenceRequest {
            system,
            normalized_tools: normalized.tools,
            prefix_key,
            prefix_text,
            turn_suffix,
            depth: self.config.depth,
            max_new_tokens,
            use_grammar: self.config.use_grammar,
        };

        let infer_start = Instant::now();
        let result = self.backend.infer(&infer_req)?;
        let infer_elapsed = infer_start.elapsed();
        let usage = Usage::new(result.prompt_tokens, result.completion_tokens);

        info!(
            prompt_tokens = result.prompt_tokens,
            completion_tokens = result.completion_tokens,
            prefix_cache_hit = result.prefix_cache_hit,
            tools_in = raw_tools.len(),
            tools_used,
            depth = self.config.depth,
            confidence = ?result.confidence,
            tool_calls = result.parsed.tool_calls.len(),
            is_refusal = result.parsed.is_refusal(),
            shortlist_ms = format_args!("{:.1}", shortlist_elapsed.as_secs_f64() * 1000.0),
            infer_ms = format_args!("{:.1}", infer_elapsed.as_secs_f64() * 1000.0),
            elapsed_ms = format_args!("{:.1}", turn_start.elapsed().as_secs_f64() * 1000.0),
            "completed agent tool-calling turn"
        );

        // 7. Handle explicit refusal `<tool_call>[]</tool_call>` or plain text reply.
        if result.parsed.is_refusal() {
            return Ok(ChatCompletionResponse::text_reply(
                completion_id,
                model_name,
                DEFAULT_REFUSAL_MESSAGE.to_owned(),
                usage,
            ));
        }

        if result.parsed.tool_calls.is_empty() {
            let reply = result
                .parsed
                .text
                .filter(|t| !t.trim().is_empty())
                .unwrap_or_else(|| DEFAULT_REFUSAL_MESSAGE.to_owned());
            return Ok(ChatCompletionResponse::text_reply(
                completion_id,
                model_name,
                reply,
                usage,
            ));
        }

        // 8. Restore original Home Assistant tool & argument property names.
        let mut restored_calls = result.parsed.tool_calls;
        normalized.aliases.restore_calls(&mut restored_calls);

        // 9. Apply confidence_head sigmoid gating (act / confirm / refuse).
        match evaluate_confidence(result.confidence, self.config.confidence, &restored_calls) {
            ConfidenceDecision::Act => {
                let mut openai_calls = Vec::with_capacity(restored_calls.len());
                for (idx, call) in restored_calls.into_iter().enumerate() {
                    let arguments = serde_json::to_string(&call.arguments)?;
                    openai_calls.push(ToolCallOutput {
                        id: format!("call_{completion_id}_{idx}"),
                        kind: "function".to_owned(),
                        function: FunctionCallOutput {
                            name: call.name,
                            arguments,
                        },
                    });
                }
                Ok(ChatCompletionResponse::tool_calls_reply(
                    completion_id,
                    model_name,
                    openai_calls,
                    usage,
                ))
            }
            ConfidenceDecision::Confirm { prompt } => Ok(ChatCompletionResponse::text_reply(
                completion_id,
                model_name,
                prompt,
                usage,
            )),
            ConfidenceDecision::Refuse { message } => Ok(ChatCompletionResponse::text_reply(
                completion_id,
                model_name,
                message,
                usage,
            )),
        }
    }

    fn shortlist_request_tools(
        &self,
        raw_tools: &[Value],
        utterance: &str,
    ) -> Result<Vec<Value>, AgentError> {
        let cap = self.config.effective_max_tools();
        if raw_tools.len() <= cap {
            return Ok(raw_tools.to_vec());
        }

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
            max_items: cap,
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

    fn run_tool_result_model_pass(
        &self,
        req: &ChatCompletionRequest,
        executed: &[ExecutedToolCall],
        completion_id: String,
        model_name: String,
    ) -> Result<ChatCompletionResponse, AgentError> {
        let turn_start = Instant::now();
        let live_entities = self
            .ha_registry
            .as_ref()
            .map(|reg| EntitySummary::from_ha_registry(&reg.load()));
        let active_entities = live_entities.as_deref().unwrap_or(&self.entities);
        let raw_system = extract_system_prompt(&req.messages);
        let normalized_system = raw_system
            .as_deref()
            .map(|s| normalize_system_prompt(s, !active_entities.is_empty()));
        let system = normalized_system
            .as_ref()
            .and_then(|ns| ns.static_system.clone());
        let dynamic_context = normalized_system
            .as_ref()
            .and_then(|ns| ns.dynamic_context.as_deref());
        let raw_tools = req.tools.as_deref().unwrap_or(&[]);
        let utterance = extract_latest_user_utterance(&req.messages);
        let active_tools = if let Some(ref utt) = utterance {
            self.shortlist_request_tools(raw_tools, utt)?
        } else {
            raw_tools.to_vec()
        };
        let normalized = normalize_openai_tools(&active_tools)?;
        let prefix_text = format_prefix(system.as_deref(), &normalized.tools)?;
        let prefix_key = PrefixKey::compute(&prefix_text, self.config.depth);

        let mut turn_suffix = String::new();
        if let Some(dyn_ctx) = dynamic_context {
            turn_suffix.push('\n');
            turn_suffix.push_str(dyn_ctx);
        }
        if let Some(ref utt) = utterance {
            turn_suffix.push_str(&format_first_user_turn(utt));
        }
        for call in executed {
            turn_suffix.push_str(&format_tool_result_turn_raw(&call.result_raw));
        }

        let infer_req = InferenceRequest {
            system,
            normalized_tools: normalized.tools,
            prefix_key,
            prefix_text,
            turn_suffix,
            depth: self.config.depth,
            max_new_tokens: req
                .requested_max_tokens()
                .unwrap_or(self.config.max_new_tokens)
                .min(512),
            use_grammar: false,
        };

        let result = self.backend.infer(&infer_req)?;
        let usage = Usage::new(result.prompt_tokens, result.completion_tokens);

        info!(
            prompt_tokens = result.prompt_tokens,
            completion_tokens = result.completion_tokens,
            prefix_cache_hit = result.prefix_cache_hit,
            tool_count = executed.len(),
            depth = self.config.depth,
            elapsed_ms = format_args!("{:.1}", turn_start.elapsed().as_secs_f64() * 1000.0),
            "completed agent tool follow-up model pass"
        );
        let reply = result
            .parsed
            .text
            .filter(|t| !t.trim().is_empty())
            .unwrap_or_else(|| {
                executed
                    .iter()
                    .map(|c| c.result_raw.as_str())
                    .collect::<Vec<_>>()
                    .join(" ")
            });

        Ok(ChatCompletionResponse::text_reply(
            completion_id,
            model_name,
            reply,
            usage,
        ))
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

/// Result of splitting a raw system prompt into a cacheable static prefix and
/// per-turn dynamic lines (such as Home Assistant's live clock).
struct NormalizedSystemPrompt {
    static_system: Option<String>,
    dynamic_context: Option<String>,
}

/// Normalizes a system prompt so dynamic Home Assistant fields do not bust `PrefixKey`:
///
/// - Lines starting with `Current time is `, `The current time is `, `Today's date is `,
///   or `Current date is ` (case-insensitive) are moved into `dynamic_context` (placed in
///   `turn_suffix` instead of the cached prefix).
/// - When `strip_entity_catalog` is `true` (a live HA entity registry is available),
///   Home Assistant's full `Static Context:`, `Live Context:`, and `Available Devices:`
///   catalog blocks are stripped so `quickwah-agent` can inject its own compact
///   shortlisted `<context>` in `turn_suffix`.
fn normalize_system_prompt(raw: &str, strip_entity_catalog: bool) -> NormalizedSystemPrompt {
    let mut static_lines: Vec<&str> = Vec::new();
    let mut dynamic_lines: Vec<&str> = Vec::new();
    let mut skipping_catalog = false;
    let mut in_code_fence = false;

    for line in raw.lines() {
        let trimmed = line.trim();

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

        if is_dynamic_clock_line(trimmed) {
            dynamic_lines.push(trimmed);
            continue;
        }

        if strip_entity_catalog && is_entity_catalog_header(trimmed) {
            skipping_catalog = true;
            in_code_fence = false;
            continue;
        }

        static_lines.push(line);
    }

    let static_joined = static_lines.join("\n");
    let static_trimmed = static_joined.trim();
    let static_system = if static_trimmed.is_empty() {
        None
    } else {
        Some(static_trimmed.to_owned())
    };

    let dynamic_context = if dynamic_lines.is_empty() {
        None
    } else {
        Some(dynamic_lines.join("\n"))
    };

    NormalizedSystemPrompt {
        static_system,
        dynamic_context,
    }
}

fn is_dynamic_clock_line(trimmed: &str) -> bool {
    let lower = trimmed.to_ascii_lowercase();
    lower.starts_with("current time is ")
        || lower.starts_with("the current time is ")
        || lower.starts_with("today's date is ")
        || lower.starts_with("current date is ")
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

fn format_entity_context(
    entities: &[EntitySummary],
    utterance: &str,
    config: &AgentConfig,
) -> Option<String> {
    if entities.is_empty() {
        return None;
    }
    let shortlist_cfg = ShortlistConfig {
        max_items: config.effective_max_entities(),
        ..ShortlistConfig::for_entities()
    };
    let selected = shortlist_entities(entities, utterance, None, None, &shortlist_cfg);
    if selected.is_empty() {
        return None;
    }
    let mut out = String::from("<context>");
    for (idx, ent) in selected.iter().enumerate() {
        if idx > 0 {
            out.push_str("; ");
        }
        out.push_str(&ent.name);
        if let Some(area) = &ent.area {
            out.push_str(" (");
            out.push_str(area);
            out.push(')');
        }
    }
    out.push_str("</context>");
    Some(out)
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
        let static_sys = out.static_system.expect("static system should remain");
        assert!(static_sys.contains("You are a voice assistant for Home Assistant."));
        assert!(!static_sys.contains("Current time is"));
        assert!(!static_sys.contains("Static Context:"));
        assert!(!static_sys.contains("Kitchen Light"));
        assert_eq!(
            out.dynamic_context.as_deref(),
            Some("Current time is 17:13:20. Today's date is 2026-12-07.")
        );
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
            Some("Current time is 17:13:20. Today's date is 2026-12-07.")
        );
    }

    #[test]
    fn normalize_system_handles_fenced_available_devices_and_trailing_prose() {
        let prompt = "\
You are a voice assistant.
Available Devices:
```csv
entity_id,name,state
light.kitchen,Kitchen Light,off
```
Always answer concisely.";
        let out = normalize_system_prompt(prompt, true);
        let static_sys = out.static_system.expect("static system should remain");
        assert!(static_sys.contains("You are a voice assistant."));
        assert!(static_sys.contains("Always answer concisely."));
        assert!(!static_sys.contains("Available Devices:"));
        assert!(!static_sys.contains("light.kitchen"));
    }
}
