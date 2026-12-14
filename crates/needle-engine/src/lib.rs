//! Pure-Rust inference engine for Cactus Needle 3 (`needle3.cact`) tool-calling models.
//!
//! This crate intentionally has no async runtime, no networking, and no C/C++ FFI.

pub mod decoder;
pub mod grammar;
pub mod introspect;
pub mod kv_cache;
pub mod model;
pub mod prefix_cache;
pub mod probe;
pub mod prompt;
pub mod tokenizer;
pub mod triggers;
pub mod validation;

pub use decoder::{DecoderWorkspace, GenerateOptions, GenerateOutput, argmax};
pub use grammar::{
    GrammarState, TokenCandidate, TokenDecodeStep, TokenGrammarMask, ToolCallGrammar,
    ToolCallGrammarOptions, TracedGenerateOutput, build_token_decode_step, format_token_piece,
    generate_constrained, generate_constrained_with_probe, generate_constrained_with_trace,
};
pub use introspect::{
    CactHeaderField, LayerStorageInfo, LloydMaxCodebooks, NeedleArchitectureSummary,
    NeedleModelIntrospection, TensorCategoryBreakdown,
};
pub use kv_cache::{KvCache, LayerKvCache};
pub use model::{
    MAX_LAYERS, MIN_LAYERS, NEEDLE3_LADDER_ORDER, NeedleModel, active_layers,
    active_layers_for_num_layers,
};
pub use prefix_cache::PrefixKvCache;
pub use probe::{
    PROBE_EMBED_DIM, ProbeAccumulator, ProbeOutput, cactus_embed, confidence_score,
    forward_with_probe, l2_normalize, probe_pool, score_confidence,
};
pub use prompt::{
    NormalizedTools, ParsedResponse, PromptError, ToolAliasMap, ToolCall, format_first_user_turn,
    format_followup_user_turn, format_prefix, format_single_turn_prompt, format_system_facts,
    format_tool_result_turn, normalize_openai_tools, parse_response,
};
pub use tokenizer::NeedleTokenizer;
pub use triggers::match_triggered_tools;
pub use validation::{
    ENGINE_CONFIDENCE_FLOOR, ValidatedTurn, ValidationOptions, combine_confidence,
    is_negated_request, is_negated_request_for_tools, validate_and_ground_calls,
};

/// Convenience result alias for `needle-engine`.
pub type Result<T> = std::result::Result<T, NeedleError>;

/// Errors produced by `needle-engine`.
#[derive(Debug, thiserror::Error)]
pub enum NeedleError {
    /// Underlying filesystem or mmap I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid or unsupported `.cact` binary model file.
    #[error("invalid model format: {0}")]
    InvalidModelFormat(String),

    /// Requested ladder depth is outside the supported range (`2..=num_layers`).
    #[error("invalid ladder depth {requested}: expected {min}..={max}")]
    InvalidDepth {
        /// Depth requested by the caller.
        requested: usize,
        /// Minimum allowed depth.
        min: usize,
        /// Maximum allowed depth.
        max: usize,
    },

    /// Token ID is out of vocabulary range.
    #[error("token ID {token} out of vocabulary range 0..{vocab_size}")]
    InvalidTokenId {
        /// Out-of-range token ID.
        token: u32,
        /// Model vocabulary size.
        vocab_size: usize,
    },

    /// Sequence length exceeds the KV cache / model `max_seq_len` limit.
    #[error("context length {requested} exceeds max_seq_len {max_seq_len}")]
    ContextLengthExceeded {
        /// Requested total sequence length.
        requested: usize,
        /// Maximum sequence length supported by the cache/model.
        max_seq_len: usize,
    },

    /// Empty prompt token slice passed to prefill or generation.
    #[error("prompt token sequence must not be empty")]
    EmptyPrompt,

    /// Prompt formatting or response parsing error.
    #[error("prompt error: {0}")]
    Prompt(#[from] prompt::PromptError),
}

impl From<cact_core::CactError> for NeedleError {
    fn from(err: cact_core::CactError) -> Self {
        match err {
            cact_core::CactError::Io(e) => Self::Io(e),
            cact_core::CactError::InvalidModelFormat(msg) => Self::InvalidModelFormat(msg),
        }
    }
}
