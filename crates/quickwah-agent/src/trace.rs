//! Opt-in X-Ray tracing types and observer hook for Cactus Needle 3 conversation turns.
//!
//! All trace structs are `Serialize`-able for direct streaming over the all-in-one Web UI
//! (`/api/ui/turns`, `/api/ui/events`, `/api/ui/sandbox/agent`) and intentionally NEVER
//! store `Authorization` headers or `HA_TOKEN`.

use needle_engine::TokenDecodeStep;
use serde::Serialize;
use serde_json::Value;

/// Single emitted tool call recorded in an [`AgentTurnTrace`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TracedToolCall {
    /// Restored tool name (e.g. `"HassTurnOn"` or `"set_lights"`).
    pub name: String,
    /// Validated JSON arguments object.
    pub arguments: Value,
}

/// Stage-level latency breakdown for one Needle 3 agent turn.
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize)]
pub struct AgentTurnTimings {
    /// Time spent shortlisting entities and tools (lexical + optional `cactus_embed`).
    pub shortlist_ms: f64,
    /// Time spent prefilling prompt tokens (prefix build on cache miss + turn suffix prefill).
    pub prefill_ms: f64,
    /// Time spent in autoregressive grammar-constrained decoding.
    pub decode_ms: f64,
    /// Total end-to-end turn latency in milliseconds.
    pub total_ms: f64,
}

/// One shortlisted Home Assistant entity with its hybrid lexical + embedding score breakdown.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShortlistedEntityTrace {
    /// Entity ID (e.g. `"light.kitchen_ceiling"`).
    pub entity_id: String,
    /// Friendly display name.
    pub name: String,
    /// Entity domain (e.g. `"light"`, `"climate"`).
    pub domain: String,
    /// Optional Home Assistant area name.
    pub area: Option<String>,
    /// Lexical relevance score (`0.0..=1.0`).
    pub lexical_score: f32,
    /// Cosine similarity over L2-normalized `cactus_embed` vectors (`0.0..=1.0`).
    pub embedding_score: f32,
    /// Final combined ranking score.
    pub combined_score: f32,
}

/// One shortlisted tool with its hybrid lexical + embedding score breakdown.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ShortlistedToolTrace {
    /// Tool name as exposed to the model / caller.
    pub name: String,
    /// Concise tool description.
    pub description: String,
    /// Lexical relevance score (`0.0..=1.0`).
    pub lexical_score: f32,
    /// Cosine similarity over L2-normalized `cactus_embed` vectors (`0.0..=1.0`).
    pub embedding_score: f32,
    /// Final combined ranking score (including HA intent/priority boosts if applicable).
    pub combined_score: f32,
}

/// Hybrid lexical + embedding shortlisting funnel summary for one turn.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct ShortlistTrace {
    /// Total entities available in the catalog before shortlisting.
    pub total_entities: usize,
    /// Retained shortlisted entities with per-signal scores.
    pub shortlisted_entities: Vec<ShortlistedEntityTrace>,
    /// Total tools available in the request/catalog before shortlisting.
    pub total_tools: usize,
    /// Retained shortlisted tools with per-signal scores.
    pub shortlisted_tools: Vec<ShortlistedToolTrace>,
}

/// Prefix KV cache hit/miss and prompt token split trace for one turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct PrefixCacheTrace {
    /// `true` when the static `(system, tools, depth)` int8 KV prefix was reused.
    pub hit: bool,
    /// Number of prompt tokens served directly from the cached prefix (`0` on cache miss).
    pub cached_tokens: usize,
    /// Number of prompt tokens newly prefilled on this turn (suffix only on hit; prefix + suffix on miss).
    pub prefilled_tokens: usize,
    /// Total prompt tokens (`cached_tokens + prefilled_tokens`).
    pub total_prompt_tokens: usize,
    /// Truncated human-readable preview of the static wire prompt prefix (`<s>...<tools>...</tools>`).
    pub prompt_prefix_preview: String,
    /// Truncated human-readable preview of the dynamic turn suffix (`\n<utterance><|im_end|>...`).
    pub prompt_suffix_preview: String,
}

/// Per-tool `"triggers"` regex match trace for one turn.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
pub struct TriggersTrace {
    /// Normalized tool names whose `"triggers"` regex matched this non-negated utterance.
    pub matched_tools: Vec<String>,
    /// `true` when trigger matching narrowed the grammar and enforced `min_calls = 1`.
    pub min_calls_forced: bool,
}

/// Dual-signal confidence & post-decode validation gate trace for one turn.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct ConfidenceTrace {
    /// Probe `confidence_head` sigmoid score (if computed), in `0.0..=1.0`.
    pub head_score: Option<f32>,
    /// Minimum grammar-masked softmax token probability inside `<tool_call>...</tool_call>`.
    pub min_call_token_prob: Option<f32>,
    /// Combined dual-signal confidence `min(head_score, min_call_token_prob)` used for gating.
    pub combined_score: Option<f32>,
    /// Built-in `needle-engine` confidence floor (`0.10`).
    pub engine_floor: f32,
    /// Configured `confirm` threshold (`0.0` when disabled).
    pub confirm_threshold: f32,
    /// Configured `act` threshold (`0.0` when disabled).
    pub act_threshold: f32,
    /// Final decision label (`"act"`, `"confirm"`, `"refuse"`, or `"text"`).
    pub decision: String,
    /// `true` when the utterance was flagged as a negated/prohibited/reported request.
    pub negated: bool,
    /// `true` when all emitted calls passed argument grounding without ungrounded flags.
    pub grounded: bool,
    /// Human-readable validation, grounding, and sanitization notes.
    pub notes: Vec<String>,
}

/// Complete X-Ray trace for a single Needle 3 conversation turn (live or sandbox dry-run).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AgentTurnTrace {
    /// Latest user utterance text.
    pub prompt_user: String,
    /// Assistant reply text (confirmation/refusal/plain text), or `None` when returning tool calls.
    pub reply_text: Option<String>,
    /// Optional `<think>...</think>` reasoning excerpt emitted by Needle 3.
    pub thinking: Option<String>,
    /// Final validated, alias-restored, and registry-sanitized tool calls.
    pub tool_calls: Vec<TracedToolCall>,
    /// Active Needle 3 intelligence-ladder depth (`2..=max_layers`).
    pub depth: usize,
    /// Total master decoder layers (`20`).
    pub max_layers: usize,
    /// Sorted active decoder layer indices executed at `depth`.
    pub active_layers: Vec<usize>,
    /// Sorted active Engram site layer indices executed at `depth`.
    pub active_engram_sites: Vec<usize>,
    /// Layer indices using full causal global attention (`[4, 9, 14, 19]`).
    pub global_attention_layers: Vec<usize>,
    /// Local sliding-window attention horizon in tokens (`1024`).
    pub sliding_window: usize,
    /// Exact serialized bytes of skipped decoder blocks + Engram tables left cold/unpaged in `mmap`.
    pub unpaged_bytes_saved: usize,
    /// Per-stage latency breakdown in milliseconds.
    pub timings: AgentTurnTimings,
    /// Hybrid entity & tool shortlisting funnel trace.
    pub shortlist: ShortlistTrace,
    /// Prefix KV cache reuse and prompt split trace.
    pub prefix_cache: PrefixCacheTrace,
    /// Schema-declared `"triggers"` regex matching trace.
    pub triggers: TriggersTrace,
    /// Per-token grammar-constrained decode steps with raw pre-mask top-5 candidates.
    pub token_steps: Vec<TokenDecodeStep>,
    /// Dual-signal confidence & validation gate evaluation trace.
    pub confidence: ConfidenceTrace,
}

/// Optional observer hook installed on [`crate::ConversationAgent`] to receive completed
/// [`AgentTurnTrace`] records with zero overhead when disabled.
pub trait AgentTraceObserver: Send + Sync + 'static {
    /// Returns `true` when detailed X-Ray tracing should be captured for the current turn.
    ///
    /// Returning `false` skips token-step tracing and shortlist score breakdowns completely.
    fn should_capture(&self) -> bool {
        true
    }

    /// Invoked after a traced conversation turn completes.
    fn on_turn_trace(&self, trace: AgentTurnTrace);
}

/// Truncates `text` to at most `max_chars` Unicode scalar values for compact JSON previews.
#[must_use]
pub(crate) fn preview_text(text: &str, max_chars: usize) -> String {
    let mut iter = text.char_indices();
    if let Some((byte_idx, _)) = iter.nth(max_chars) {
        let mut out = text[..byte_idx].to_owned();
        out.push('…');
        out
    } else {
        text.to_owned()
    }
}
