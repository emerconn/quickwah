//! Pure-Rust Home Assistant OpenAI-compatible Conversation Agent powered by Cactus Needle 3.
//!
//! Exposes `/v1/chat/completions`, `/v1/models`, and `/healthz` so Home Assistant plugs directly
//! into Cactus Needle 3 with **"Prefer handling commands locally"** (`hassil` fast path ->
//! Needle 3 fallback).

pub mod agent;
pub mod backend;
pub mod config;
pub mod gating;
pub mod http;
pub mod openai;
pub mod shortlist;
pub mod templates;
pub mod trace;

pub use agent::ConversationAgent;
pub use backend::{
    AgentBackend, InferenceRequest, InferenceResult, InferenceTraceDetails, NeedleBackend,
    PrefixCacheStats, PrefixKey,
};
pub use config::{
    AgentConfig, ConfidenceThresholds, DEFAULT_ACT_THRESHOLD, DEFAULT_CONFIRM_THRESHOLD,
    DEFAULT_MAX_ENTITIES, DEFAULT_MAX_NEW_TOKENS, DEFAULT_MAX_TOOLS, DEFAULT_PREFIX_CACHE_CAPACITY,
    HARD_MAX_TOOLS, parse_max_think_tokens,
};
pub use gating::{
    ConfidenceDecision, DEFAULT_REFUSAL_MESSAGE, ENGINE_CONFIDENCE_FLOOR, evaluate_confidence,
    evaluate_confidence_with_trigger,
};
pub use http::{
    BoxRouteFuture, CustomHttpResponse, CustomRouteHandler, HttpServerState, RawHttpRequest,
    run_http_server,
};
pub use openai::{
    AssistantMessage, ChatCompletionRequest, ChatCompletionResponse, ChatMessage, Choice,
    FunctionCallOutput, MessageContent, ModelsResponse, OpenAiErrorResponse, ToolCallOutput, Usage,
};
pub use shortlist::{
    EntitySummary, HybridShortlister, ShortlistConfig, ToolShortlister, cosine_similarity,
    score_entities_detailed, score_tools_detailed, shortlist_entities,
};
pub use templates::{
    ExecutedToolCall, FollowupResolution, IntentKind, classify_intent, format_action_confirmation,
    format_query_reply, looks_like_raw_json_or_markup, resolve_tool_followup,
    safe_query_followup_fallback,
};
pub use trace::{
    AgentTraceObserver, AgentTurnTimings, AgentTurnTrace, ConfidenceTrace, PrefixCacheTrace,
    ShortlistTrace, ShortlistedEntityTrace, ShortlistedToolTrace, TracedToolCall, TriggersTrace,
};

/// Errors produced by `quickwah-agent`.
#[derive(Debug, thiserror::Error)]
pub enum AgentError {
    /// Caller supplied an invalid `OpenAI` chat completion request.
    #[error("invalid request: {0}")]
    InvalidRequest(String),

    /// Prompt formatting, tool normalization, or output parsing error.
    #[error("prompt error: {0}")]
    Prompt(#[from] needle_engine::PromptError),

    /// Underlying Needle 3 inference error.
    #[error("needle inference error: {0}")]
    Needle(#[from] needle_engine::NeedleError),

    /// JSON serialization error.
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),

    /// Unexpected internal error.
    #[error("internal error: {0}")]
    Internal(String),
}
