//! Runtime configuration for the Home Assistant Conversation Agent (`quickwah-agent`).

use std::fmt;

use needle_engine::MAX_LAYERS;

/// Default maximum number of active tools kept in a Needle 3 prompt.
///
/// Set to `16` so compact 6–15 tool catalogs (`custom_components/quickwah` and Cactus's 14-tool
/// Smart Home sandbox) stay at 100% `PrefixKvCache` hit rate with zero extra `embed()` passes,
/// while bloated built-in HA Assist payloads are still shortlisted by byte budget in
/// `ConversationAgent::shortlist_request_tools`.
pub const DEFAULT_MAX_TOOLS: usize = 16;

/// Hard upper bound on active tools in a Needle 3 prompt.
pub const HARD_MAX_TOOLS: usize = 24;

/// Default maximum number of active entities injected into prompt context.
pub const DEFAULT_MAX_ENTITIES: usize = 20;

/// Default confidence threshold at or above which tool calls execute automatically.
///
/// Defaults to `0.0` (opt-in confidence gating) so Needle 3's native `<tool_call>[]</tool_call>`
/// refusal handles out-of-scope utterances without blocking valid tool calls on single-turn
/// Assist pipelines. Set `QUICKWAH_AGENT_ACT_THRESHOLD` / `QUICKWAH_AGENT_CONFIRM_THRESHOLD`
/// to enable threshold gating.
pub const DEFAULT_ACT_THRESHOLD: f32 = 0.0;

/// Default confidence threshold at or above which the agent asks the user to confirm.
///
/// Scores below this threshold are refused. Defaults to `0.0` (opt-in).
pub const DEFAULT_CONFIRM_THRESHOLD: f32 = 0.0;

/// Default maximum number of prefilled tool-schema prefixes kept in the KV cache.
pub const DEFAULT_PREFIX_CACHE_CAPACITY: usize = 4;

/// Default maximum generated tokens per assistant turn.
pub const DEFAULT_MAX_NEW_TOKENS: usize = 384;

/// Confidence thresholds governing act / confirm / refuse gating (`docs/NEEDLE_SPEC.md` §5.1).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConfidenceThresholds {
    /// Minimum sigmoid confidence to execute tool call(s) immediately (`0.0..=1.0`).
    pub act: f32,
    /// Minimum sigmoid confidence to ask for user confirmation (`0.0..=act`).
    ///
    /// Scores below `confirm` result in a polite refusal.
    pub confirm: f32,
}

impl Default for ConfidenceThresholds {
    fn default() -> Self {
        Self {
            act: DEFAULT_ACT_THRESHOLD,
            confirm: DEFAULT_CONFIRM_THRESHOLD,
        }
    }
}

impl ConfidenceThresholds {
    /// Creates validated thresholds, clamping to `[0.0, 1.0]` and ensuring `confirm <= act`.
    #[must_use]
    pub fn new(act: f32, confirm: f32) -> Self {
        let act = act.clamp(0.0, 1.0);
        let confirm = confirm.clamp(0.0, act);
        Self { act, confirm }
    }

    /// Returns `true` when at least one confidence threshold is enabled (`> 0.0`).
    ///
    /// When `false` (the default `0.0 / 0.0`), the backend skips `ProbeAccumulator` work
    /// completely during prefill and decode.
    #[must_use]
    pub const fn is_enabled(&self) -> bool {
        self.act > 0.0 || self.confirm > 0.0
    }
}

/// Parses an optional `QUICKWAH_AGENT_MAX_THINK_TOKENS` value into `Option<usize>`.
///
/// An empty or whitespace-only string maps to `Ok(None)` (unlimited thinking).
/// `"0"` maps to `Ok(Some(0))` (immediate `</think>` low-latency mode).
///
/// # Errors
/// Returns [`std::num::ParseIntError`] if the trimmed value is not a valid non-negative integer.
pub fn parse_max_think_tokens(raw: &str) -> Result<Option<usize>, std::num::ParseIntError> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    trimmed.parse::<usize>().map(Some)
}

/// Configuration for [`crate::agent::ConversationAgent`].
#[derive(Clone)]
pub struct AgentConfig {
    /// Active Needle 3 ladder depth (`2..=20`).
    pub depth: usize,
    /// Maximum newly generated tokens per turn.
    pub max_new_tokens: usize,
    /// Optional cap on `<think>` reasoning tokens (`None` = unlimited, `Some(0)` = immediate `</think>`).
    pub max_think_tokens: Option<usize>,
    /// Whether to apply byte-level JSON grammar constraints during `<tool_call>` decoding.
    pub use_grammar: bool,
    /// Confidence gating thresholds (act / confirm / refuse).
    pub confidence: ConfidenceThresholds,
    /// Maximum number of tools retained after shortlisting (`<= 24`).
    pub max_tools: usize,
    /// Maximum number of Home Assistant entities retained after shortlisting (`<= 24`).
    pub max_entities: usize,
    /// Maximum number of cached tool-prefix KV states.
    pub prefix_cache_capacity: usize,
    /// Optional Home Assistant URL (for optional HA registry shortlisting).
    pub ha_url: Option<String>,
    /// Optional Home Assistant long-lived access token (**never logged**).
    ha_token: Option<String>,
    /// Optional OpenAI-compatible bearer API key expected on incoming HTTP requests (**never logged**).
    api_key: Option<String>,
}

impl Default for AgentConfig {
    fn default() -> Self {
        Self {
            depth: MAX_LAYERS,
            max_new_tokens: DEFAULT_MAX_NEW_TOKENS,
            max_think_tokens: None,
            use_grammar: true,
            confidence: ConfidenceThresholds::default(),
            max_tools: DEFAULT_MAX_TOOLS,
            max_entities: DEFAULT_MAX_ENTITIES,
            prefix_cache_capacity: DEFAULT_PREFIX_CACHE_CAPACITY,
            ha_url: None,
            ha_token: None,
            api_key: None,
        }
    }
}

impl AgentConfig {
    /// Sets the Home Assistant long-lived access token (redacted in `Debug` output and never logged).
    #[must_use]
    pub fn with_ha_token(mut self, token: Option<String>) -> Self {
        self.ha_token = token.filter(|t| !t.trim().is_empty());
        self
    }

    /// Sets the optional incoming bearer API key (redacted in `Debug` output and never logged).
    #[must_use]
    pub fn with_api_key(mut self, key: Option<String>) -> Self {
        self.api_key = key.filter(|k| !k.trim().is_empty());
        self
    }

    /// Returns whether a Home Assistant token is configured without exposing its value.
    #[must_use]
    pub const fn has_ha_token(&self) -> bool {
        self.ha_token.is_some()
    }

    /// Returns the Home Assistant token for authenticated WS handshakes (never log the returned value).
    #[must_use]
    pub fn ha_token(&self) -> Option<&str> {
        self.ha_token.as_deref()
    }

    /// Returns the optional expected HTTP bearer API key (never log the returned value).
    #[must_use]
    pub fn api_key(&self) -> Option<&str> {
        self.api_key.as_deref()
    }

    /// Effective tool shortlist cap, always clamped to `1..=HARD_MAX_TOOLS`.
    #[must_use]
    pub fn effective_max_tools(&self) -> usize {
        self.max_tools.clamp(1, HARD_MAX_TOOLS)
    }

    /// Effective entity shortlist cap, always clamped to `1..=HARD_MAX_TOOLS`.
    #[must_use]
    pub fn effective_max_entities(&self) -> usize {
        self.max_entities.clamp(1, HARD_MAX_TOOLS)
    }
}

impl fmt::Debug for AgentConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AgentConfig")
            .field("depth", &self.depth)
            .field("max_new_tokens", &self.max_new_tokens)
            .field("max_think_tokens", &self.max_think_tokens)
            .field("use_grammar", &self.use_grammar)
            .field("confidence", &self.confidence)
            .field("max_tools", &self.max_tools)
            .field("max_entities", &self.max_entities)
            .field("prefix_cache_capacity", &self.prefix_cache_capacity)
            .field("ha_url", &self.ha_url)
            .field("ha_token", &self.ha_token.as_ref().map(|_| "[REDACTED]"))
            .field("api_key", &self.api_key.as_ref().map(|_| "[REDACTED]"))
            .finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_redacts_ha_token_and_api_key() {
        let cfg = AgentConfig::default()
            .with_ha_token(Some(
                "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.secret".to_owned(),
            ))
            .with_api_key(Some("sk-super-secret-api-key".to_owned()));
        let rendered = format!("{cfg:?}");
        assert!(!rendered.contains("secret"));
        assert!(!rendered.contains("eyJhbGci"));
        assert!(!rendered.contains("sk-super"));
        assert!(rendered.contains("[REDACTED]"));
    }

    #[test]
    fn thresholds_clamp_and_order() {
        let t = ConfidenceThresholds::new(0.4, 0.8);
        assert!((t.act - 0.4).abs() < f32::EPSILON);
        assert!((t.confirm - 0.4).abs() < f32::EPSILON);

        let t2 = ConfidenceThresholds::new(1.5, -0.2);
        assert!((t2.act - 1.0).abs() < f32::EPSILON);
        assert!(t2.confirm.abs() < f32::EPSILON);
    }

    #[test]
    fn effective_caps_never_exceed_24() {
        let cfg = AgentConfig {
            max_tools: 100,
            max_entities: 0,
            ..AgentConfig::default()
        };
        assert_eq!(cfg.effective_max_tools(), HARD_MAX_TOOLS);
        assert_eq!(cfg.effective_max_entities(), 1);
    }

    #[test]
    fn confidence_thresholds_enabled_flag() {
        assert!(!ConfidenceThresholds::default().is_enabled());
        assert!(!ConfidenceThresholds::new(0.0, 0.0).is_enabled());
        assert!(ConfidenceThresholds::new(0.5, 0.0).is_enabled());
        assert!(ConfidenceThresholds::new(0.7, 0.35).is_enabled());
    }

    #[test]
    fn parse_max_think_tokens_handles_unset_zero_positive_and_invalid() {
        assert_eq!(AgentConfig::default().max_think_tokens, None);
        assert_eq!(parse_max_think_tokens("").unwrap(), None);
        assert_eq!(parse_max_think_tokens("   ").unwrap(), None);
        assert_eq!(parse_max_think_tokens("0").unwrap(), Some(0));
        assert_eq!(parse_max_think_tokens("8").unwrap(), Some(8));
        assert_eq!(parse_max_think_tokens(" 32 ").unwrap(), Some(32));
        assert!(parse_max_think_tokens("-1").is_err());
        assert!(parse_max_think_tokens("abc").is_err());
    }
}
