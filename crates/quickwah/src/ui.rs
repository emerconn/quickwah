//! Embedded all-in-one Web UI server (`quickwah` only — NOT compiled into standalone binaries).
//!
//! Serves the compiled Svelte 5 SPA (`ui-dist/{index.html,assets/app.js,assets/app.css}`) and
//! JSON/SSE X-Ray telemetry + safe dry-run sandbox endpoints on the Conversation Agent HTTP
//! listener (`:8080`):
//!
//! - `GET /`, `GET /assets/app.js`, `GET /assets/app.css`
//! - `GET /api/ui/state`
//! - `GET /api/ui/cact`
//! - `GET /api/ui/turns`, `DELETE /api/ui/turns`
//! - `POST /api/ui/capture`
//! - `GET /api/ui/events` (`text/event-stream` SSE)
//! - `POST /api/ui/sandbox/stt`
//! - `POST /api/ui/sandbox/agent`
//! - `POST /api/ui/sandbox/tts`
//! - `POST /api/ui/sandbox/pipeline`
//!
//! Zero-overhead-when-idle guarantee: live Wyoming STT, Conversation Agent, and Wyoming TTS
//! sessions skip tensor trace capture completely whenever `trace_capture_enabled == false` AND
//! `sse_clients == 0`. Never logs or exposes `QUICKWAH_HA_TOKEN` or `Authorization` headers.

use std::collections::{BTreeMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use ha_client::HaRegistry;
use needle_engine::{NeedleModelIntrospection, TokenDecodeStep};
use quickwah_agent::{
    AgentTraceObserver, AgentTurnTimings, AgentTurnTrace, BoxRouteFuture, ConversationAgent,
    CustomHttpResponse, CustomRouteHandler, EntitySummary, ExecutedToolCall, PrefixCacheTrace,
    RawHttpRequest, ShortlistTrace, TracedToolCall, TriggersTrace, format_action_confirmation,
};
use quickwah_stt::{SttTraceObserver, TARGET_SAMPLE_RATE, WhistleTranscriber, normalize_pcm};
use quickwah_tts::{Synthesizer, TtsModelMetadata, TtsTraceObserver, TtsTurnTrace};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::sync::{broadcast, mpsc};
use tracing::warn;
use tts_engine::samples_to_wav_bytes;
use whistle_engine::decoder::active_layers_for_depth;
use whistle_engine::{
    BeamHypothesisTrace, KeywordAutomaton, KeywordHit, Language, MAX_DECODER_LAYERS,
    SttPartialUpdate, SttTurnTrace, TranscribeOptions, WhistleCactInfo, WhistleError,
};

/// Embedded compiled Svelte 5 entry HTML (`crates/quickwah/ui-dist/index.html`).
const INDEX_HTML: &[u8] = include_bytes!("../ui-dist/index.html");

/// Embedded compiled Svelte 5 JS bundle (`crates/quickwah/ui-dist/assets/app.js`).
const APP_JS: &[u8] = include_bytes!("../ui-dist/assets/app.js");

/// Embedded compiled Svelte 5 CSS bundle (`crates/quickwah/ui-dist/assets/app.css`).
const APP_CSS: &[u8] = include_bytes!("../ui-dist/assets/app.css");

/// Maximum completed turns retained in the in-memory UI ring buffer.
pub const MAX_TURN_HISTORY: usize = 24;

/// Maximum correlation window (milliseconds) for pairing live STT -> Agent -> TTS stages
/// into one end-to-end waterfall turn.
const LIVE_TURN_CORRELATION_WINDOW_MS: u64 = 20_000;

/// Broadcast channel capacity for live SSE events.
const SSE_BROADCAST_CAPACITY: usize = 64;

/// Per-client bounded SSE channel capacity.
const SSE_CLIENT_CHANNEL_CAPACITY: usize = 32;

/// Maximum decoded sandbox audio payload bytes (`8 MiB` ~= 4 minutes at 16 kHz mono s16le).
const MAX_SANDBOX_PCM_BYTES: usize = 8 * 1024 * 1024;

// ── Public API Response Structs (1:1 with `web/src/lib/types.ts`) ───────────

/// Runtime CPU/memory hardware telemetry for `/api/ui/state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HardwareTelemetry {
    /// Active runtime SIMD dispatch tier (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON`, `Scalar`).
    pub simd_tier: &'static str,
    /// Target CPU architecture (`x86_64`, `aarch64`, ...).
    pub arch: &'static str,
    /// Target operating system (`linux`, ...).
    pub os: &'static str,
    /// Active `rayon` global worker thread count.
    pub rayon_threads: usize,
    /// Current process resident set size in bytes (pure-Rust Linux `/proc/self/*`, 0 if unavailable).
    pub rss_bytes: u64,
}

/// Summary metadata for the loaded Whistle STT engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SttModelSummary {
    /// Whether the STT model is loaded.
    pub loaded: bool,
    /// Display name.
    pub name: String,
    /// `.cact` archive footprint in bytes.
    pub file_bytes: usize,
    /// Active decoder ladder layer count (`2..=8`).
    pub active_layers: usize,
    /// Maximum decoder layers (`8`).
    pub max_layers: usize,
    /// Embedded tokenizer vocabulary size.
    pub vocab_size: usize,
    /// Supported ISO 639-1 language codes.
    pub languages: Vec<String>,
}

/// Summary metadata for the loaded Needle 3 Conversation Agent engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct AgentModelSummary {
    /// Whether the Needle 3 model is loaded.
    pub loaded: bool,
    /// Display name.
    pub name: String,
    /// `.cact` archive footprint in bytes.
    pub file_bytes: usize,
    /// Active intelligence-ladder depth (`2..=20`).
    pub depth: usize,
    /// Maximum decoder layers (`20`).
    pub max_layers: usize,
    /// Exact bytes of skipped blocks + Engram tables kept cold/unpaged in `mmap`.
    pub unpaged_bytes_saved: usize,
    /// Embedded tokenizer vocabulary size.
    pub vocab_size: usize,
    /// Local sliding-window attention horizon.
    pub sliding_window: usize,
}

/// Summary metadata for the loaded `KittenTTS` 2 engine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TtsModelSummary {
    /// Whether the TTS model is loaded.
    pub loaded: bool,
    /// Display name.
    pub name: String,
    /// Tier label (`"pico"` or `"nano"`).
    pub tier: String,
    /// Weight footprint in bytes.
    pub file_bytes: u64,
    /// Output sample rate in Hz (`24000`).
    pub sample_rate: u32,
    /// Configured default voice name/key.
    pub default_voice: String,
    /// Available voice names.
    pub voices: Vec<String>,
    /// Count of quantized tensors.
    pub quantized_tensors: usize,
    /// Count of FP32 tensors.
    pub fp32_tensors: usize,
}

/// Aggregate loaded-model metadata in `/api/ui/state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UiModelsSummary {
    /// Cactus Whistle STT model summary.
    pub stt: SttModelSummary,
    /// Cactus Needle 3 Conversation Agent summary.
    pub agent: AgentModelSummary,
    /// `KittenTTS` 2 TTS model summary.
    pub tts: TtsModelSummary,
}

/// Prefix KV cache statistics serialized in `/api/ui/state`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiPrefixCacheStats {
    /// Cumulative prefix KV cache hits.
    pub hits: u64,
    /// Cumulative prefix KV cache misses.
    pub misses: u64,
    /// Total cached prefix tokens currently resident across entries.
    pub cached_tokens: usize,
    /// Cache hit rate (`0.0..=1.0`).
    pub hit_rate: f64,
}

/// Per-domain entity count entry for `/api/ui/state`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct DomainCount {
    /// Home Assistant domain (e.g. `"light"`, `"climate"`).
    pub domain: String,
    /// Number of exposed entities in this domain.
    pub count: usize,
}

/// Live Home Assistant cache + STT keyword automaton health summary (no tokens!).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct HaCacheSummary {
    /// `true` when shared HA WebSocket sync is configured and has populated entities/areas/floors.
    pub connected: bool,
    /// Total exposed entities currently cached.
    pub entities_count: usize,
    /// Total Home Assistant areas cached.
    pub areas_count: usize,
    /// Total Home Assistant floors cached.
    pub floors_count: usize,
    /// Sorted entity counts grouped by domain.
    pub domains: Vec<DomainCount>,
    /// Number of compiled STT biasing keywords in the active `KeywordAutomaton`.
    pub keyword_count: usize,
    /// Sample compiled STT keywords for display.
    pub sample_keywords: Vec<String>,
    /// Live Needle 3 int8 `PrefixKvCache` hit/miss stats.
    pub prefix_cache: UiPrefixCacheStats,
}

/// Payload for `GET /api/ui/state` and SSE `event: state`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiStateResponse {
    /// Crate/binary semantic version (`CARGO_PKG_VERSION`).
    pub version: &'static str,
    /// Process uptime in whole seconds.
    pub uptime_secs: u64,
    /// Whether detailed live trace capture is explicitly forced on.
    pub trace_capture_enabled: bool,
    /// Current connected SSE observer count on `/api/ui/events`.
    pub sse_clients: usize,
    /// Hardware & runtime telemetry.
    pub hardware: HardwareTelemetry,
    /// Loaded engine summaries.
    pub models: UiModelsSummary,
    /// Shared Home Assistant cache, keyword automaton, and prefix KV stats.
    pub ha_cache: HaCacheSummary,
}

/// Payload for `POST /api/ui/capture`.
#[derive(Debug, Clone, Deserialize)]
struct CaptureToggleRequest {
    enabled: bool,
}

/// Response for `POST /api/ui/capture`.
#[derive(Debug, Clone, Serialize)]
struct CaptureToggleResponse {
    trace_capture_enabled: bool,
}

/// Single 196-byte `.cact` header field for `/api/ui/cact`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct UiCactHeaderField {
    /// Starting 32-bit word index (`0..49`).
    pub word: usize,
    /// Byte offset (`0..196`).
    pub offset: usize,
    /// Field name.
    pub name: String,
    /// Binary field type.
    pub field_type: String,
    /// Formatted value string.
    pub value: String,
    /// Concise architectural description.
    pub notes: String,
}

/// Tensor storage category row for `/api/ui/cact`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiCactTensorCategory {
    /// Display name.
    pub name: String,
    /// Tensor count.
    pub count: usize,
    /// Total bytes.
    pub bytes: usize,
    /// Percentage of total `.cact` file size.
    pub share_pct: f32,
    /// Optional quantization dtype note.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub quant_note: Option<String>,
}

/// 28 Lloyd-Max centroids split into `cq2`, `cq3`, `cq4`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiCactCodebooks {
    /// 2-bit centroids (4 values).
    pub cq2: Vec<f32>,
    /// 3-bit centroids (8 values).
    pub cq3: Vec<f32>,
    /// 4-bit centroids (16 values).
    pub cq4: Vec<f32>,
}

/// Architecture & depth-slicing summary for `/api/ui/cact`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiCactArchitecture {
    /// Hidden width (`d_model`).
    pub d_model: usize,
    /// Query attention head count.
    pub num_heads: usize,
    /// KV attention head count (GQA).
    pub num_kv_heads: usize,
    /// Total decoder layers.
    pub num_layers: usize,
    /// Active ladder depth.
    pub active_depth: usize,
    /// Sorted active layer indices.
    pub active_layers: Vec<usize>,
    /// `mHC` residual lane count.
    pub mhc_lanes: usize,
    /// Monarch Hadamard MLP internal width.
    pub hada_n: usize,
    /// Symmetric KV cache bit width.
    pub kv_bits: usize,
    /// Local sliding-window attention horizon.
    pub sliding_window: usize,
    /// Layer indices with global attention.
    pub global_attention_layers: Vec<usize>,
    /// All Engram site layer indices.
    pub engram_sites: Vec<usize>,
    /// Active Engram sites at `active_depth`.
    pub active_engram_sites: Vec<usize>,
    /// Engram n-gram orders.
    pub engram_orders: Vec<usize>,
    /// Engram slots per table.
    pub engram_slots: usize,
    /// Engram sub-embedding dimension.
    pub engram_sub_dim: usize,
    /// Engram table count per site.
    pub num_engram_tables: usize,
    /// `RoPE` base frequency (`theta`).
    pub rope_theta: f32,
    /// Exact skipped/unpaged cold `mmap` bytes saved at `active_depth`.
    pub unpaged_bytes_saved: usize,
    /// Active file bytes (`file_bytes - unpaged_bytes_saved`).
    pub active_bytes: usize,
}

/// Unified `.cact` model inspection object matching `CactModelInspection` in `web/src/lib/types.ts`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiCactModelInspection {
    /// Model kind (`"whistle"` or `"needle"`).
    pub model_kind: String,
    /// Total file size in bytes.
    pub file_bytes: usize,
    /// Hex magic tag (`"0x05E12A84"`).
    pub magic_tag_hex: String,
    /// Total tensor count.
    pub num_tensors: usize,
    /// Float32 codebook length (`28`).
    pub codebook_len: usize,
    /// 28 Lloyd-Max centroids.
    pub codebooks: UiCactCodebooks,
    /// 196-byte binary header field breakdown.
    pub header_fields: Vec<UiCactHeaderField>,
    /// Tensor storage categories.
    pub categories: Vec<UiCactTensorCategory>,
    /// Architectural & depth-slicing parameters.
    pub architecture: UiCactArchitecture,
}

/// Response for `GET /api/ui/cact`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CactInspectorResponse {
    /// Cactus Whistle `.cact` archive inspection.
    pub whistle: Option<UiCactModelInspection>,
    /// Cactus Needle 3 `.cact` archive inspection.
    pub needle: Option<UiCactModelInspection>,
}

/// Bin-major `[bins][frames]` mel spectrogram adapted for `SttXray.svelte`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiMelSpectrogram {
    /// Downsampled frame count (`<= 180`).
    pub frames: usize,
    /// Frequency bin count (`80`).
    pub bins: usize,
    /// Minimum dB value.
    pub min_db: f32,
    /// Maximum dB value.
    pub max_db: f32,
    /// Bin-major `[bins][frames]` matrix expected by `SttXray.svelte`.
    pub data: Vec<Vec<f32>>,
}

/// STT X-Ray trace adapted 1:1 to `SttTurnTrace` in `web/src/lib/types.ts`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiSttTurnTrace {
    /// Winning decoded transcript.
    pub transcript: String,
    /// ISO 639-1 language code.
    pub language: String,
    /// Number of active decoder ladder layers executed (`2..=8`).
    pub active_layers: usize,
    /// Maximum decoder layers (`8`).
    pub max_layers: usize,
    /// Input audio duration in milliseconds.
    pub audio_duration_ms: f64,
    /// Log-mel extraction duration in milliseconds.
    pub mel_ms: f64,
    /// Conv stem + 8-layer encoder duration in milliseconds.
    pub encoder_ms: f64,
    /// Beam search decoder duration in milliseconds.
    pub decoder_ms: f64,
    /// Total STT latency in milliseconds.
    pub total_ms: f64,
    /// Real-time factor (`total_ms / audio_duration_ms`).
    pub rtf: f64,
    /// Raw 10 ms mel frame count prior to downsampling.
    pub raw_mel_frames: usize,
    /// 80 ms encoder frames after 3x stride-2 conv stem.
    pub encoder_frames_80ms: usize,
    /// Downsampled peak waveform bins in `[-1.0, 1.0]`.
    pub waveform_peaks: Vec<f32>,
    /// Bin-major log-mel spectrogram heatmap matrix.
    pub mel_spectrogram: Option<UiMelSpectrogram>,
    /// Streaming partial transcript snapshots.
    pub partials: Vec<SttPartialUpdate>,
    /// Ranked final beam hypotheses.
    pub beams: Vec<BeamHypothesisTrace>,
    /// Fired `KeywordAutomaton` matches and bonuses.
    pub keyword_hits: Vec<KeywordHit>,
}

/// Confidence trace adapted 1:1 with non-null numbers for `AgentXray.svelte`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiConfidenceTrace {
    /// Probe `confidence_head` sigmoid score (`0.0` when unavailable).
    pub head_score: f32,
    /// Minimum call token probability (`0.0` when unavailable).
    pub min_call_token_prob: f32,
    /// Combined dual-signal confidence (`0.0` when unavailable).
    pub combined_score: f32,
    /// Built-in engine floor (`0.10`).
    pub engine_floor: f32,
    /// Configured confirm threshold.
    pub confirm_threshold: f32,
    /// Configured act threshold.
    pub act_threshold: f32,
    /// Decision label (`"act"`, `"confirm"`, `"refuse"`, `"text"`).
    pub decision: String,
    /// Negation flag.
    pub negated: bool,
    /// Grounding validation flag.
    pub grounded: bool,
    /// Human-readable validation notes.
    pub notes: Vec<String>,
}

/// Token decode step adapted with `vocab_size` for `AgentXray.svelte`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiTokenDecodeStep {
    /// Zero-based decode step index.
    pub step: usize,
    /// Chosen token ID.
    pub chosen_id: u32,
    /// Formatted token piece.
    pub chosen_piece: String,
    /// Post-mask softmax probability of chosen token.
    pub chosen_prob: f32,
    /// `ToolCallGrammar` FSM state label.
    pub grammar_state: String,
    /// Number of allowed tokens under the grammar mask.
    pub allowed_vocab_count: usize,
    /// Total output vocabulary size (`8192`).
    pub vocab_size: usize,
    /// Top pre-mask raw model candidates with `allowed: bool`.
    pub top_candidates: Vec<needle_engine::TokenCandidate>,
}

/// Agent X-Ray trace adapted 1:1 to `AgentTurnTrace` in `web/src/lib/types.ts`.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct UiAgentTurnTrace {
    /// User utterance.
    pub prompt_user: String,
    /// Assistant reply text (empty string when returning tool calls).
    pub reply_text: String,
    /// Validated emitted tool calls.
    pub tool_calls: Vec<TracedToolCall>,
    /// Active ladder depth.
    pub depth: usize,
    /// Maximum layers (`20`).
    pub max_layers: usize,
    /// Sorted active layer indices.
    pub active_layers: Vec<usize>,
    /// Sorted active Engram sites.
    pub active_engram_sites: Vec<usize>,
    /// Global attention layer indices.
    pub global_attention_layers: Vec<usize>,
    /// Sliding window horizon.
    pub sliding_window: usize,
    /// Cold `mmap` bytes skipped at `depth`.
    pub unpaged_bytes_saved: usize,
    /// Stage timings.
    pub timings: AgentTurnTimings,
    /// Entity & tool shortlisting funnel.
    pub shortlist: ShortlistTrace,
    /// Int8 prefix KV cache trace.
    pub prefix_cache: PrefixCacheTrace,
    /// Schema `"triggers"` match trace.
    pub triggers: TriggersTrace,
    /// Per-step grammar-constrained decode trace.
    pub token_steps: Vec<UiTokenDecodeStep>,
    /// Dual-signal confidence & validation gate trace.
    pub confidence: UiConfidenceTrace,
}

/// Unified pipeline turn record stored in the 24-turn ring buffer and pushed via SSE `event: turn`.
#[derive(Debug, Clone, Serialize)]
pub struct PipelineTurnRecord {
    /// Monotonic turn identifier (e.g. `"turn-1"`).
    pub id: String,
    /// Unix epoch timestamp in milliseconds.
    pub timestamp_ms: u64,
    /// Origin label (`"live"`, `"sandbox_pipeline"`, `"sandbox_stt"`, `"sandbox_agent"`, `"sandbox_tts"`).
    pub source: &'static str,
    /// Short display label (transcript, prompt, or spoken text).
    pub label: String,
    /// Total end-to-end processing time in milliseconds.
    pub total_ms: f64,
    /// Optional audio framing/input overhead in milliseconds.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub audio_in_ms: Option<f64>,
    /// Optional end-to-end or stage real-time factor.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub rtf: Option<f64>,
    /// Optional Whistle STT X-Ray trace.
    pub stt: Option<UiSttTurnTrace>,
    /// Optional Needle 3 Agent X-Ray trace.
    pub agent: Option<UiAgentTurnTrace>,
    /// Optional `KittenTTS` 2 TTS X-Ray trace.
    pub tts: Option<TtsTurnTrace>,
    /// Optional base64-encoded 24 kHz mono PCM16 WAV for browser playback.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub wav_base64: Option<String>,
}

/// Response for `GET /api/ui/turns`.
#[derive(Debug, Clone, Serialize)]
struct UiTurnsResponse {
    turns: Vec<PipelineTurnRecord>,
}

/// SSE `event: stt_partial` payload.
#[derive(Debug, Clone, Serialize)]
struct UiSttPartialEvent {
    #[serde(skip_serializing_if = "Option::is_none")]
    turn_id: Option<String>,
    text: String,
    at_ms: u64,
}

/// Request payload for `POST /api/ui/sandbox/stt`.
#[derive(Debug, Clone, Deserialize)]
struct SandboxSttRequest {
    pcm16_base64: String,
    sample_rate: Option<u32>,
    language: Option<String>,
    label: Option<String>,
}

/// Request payload for `POST /api/ui/sandbox/agent`.
#[derive(Debug, Clone, Deserialize)]
struct SandboxAgentRequest {
    prompt: String,
    depth: Option<usize>,
    use_demo_tools: Option<bool>,
}

/// Request payload for `POST /api/ui/sandbox/tts`.
#[derive(Debug, Clone, Deserialize)]
struct SandboxTtsRequest {
    text: String,
    voice: Option<String>,
    speed: Option<f32>,
}

/// Request payload for `POST /api/ui/sandbox/pipeline`.
#[derive(Debug, Clone, Deserialize)]
struct SandboxPipelineRequest {
    pcm16_base64: Option<String>,
    sample_rate: Option<u32>,
    text: Option<String>,
    depth: Option<usize>,
    voice: Option<String>,
    speed: Option<f32>,
    use_demo_tools: Option<bool>,
}

/// Response payload for all `POST /api/ui/sandbox/*` endpoints.
#[derive(Debug, Clone, Serialize)]
struct SandboxTurnResponse {
    turn: PipelineTurnRecord,
    #[serde(skip_serializing_if = "Option::is_none")]
    wav_base64: Option<String>,
}

// ── STT UI Source Abstraction (real Whistle + mockable in integration tests) ─

/// Read-only + sandbox-traced interface to the STT engine for the all-in-one Web UI.
pub trait SttUiSource: Send + Sync + 'static {
    /// Returns static model summary metadata for `/api/ui/state`.
    fn model_summary(&self) -> SttModelSummary;

    /// Returns `.cact` archive introspection metadata for `/api/ui/cact`, if backed by a `.cact` model.
    fn cact_inspection(&self) -> Option<UiCactModelInspection>;

    /// Runs a traced 16 kHz mono f32 transcription for `/api/ui/sandbox/{stt,pipeline}`.
    fn transcribe_traced(
        &self,
        pcm_16k_f32: &[f32],
        language_override: Option<Language>,
        keywords: Option<Arc<KeywordAutomaton>>,
    ) -> Result<SttTurnTrace, WhistleError>;
}

/// Production [`SttUiSource`] backed by [`WhistleTranscriber`].
pub struct WhistleUiSource {
    transcriber: Arc<WhistleTranscriber>,
    default_language: Option<Language>,
    active_layers: usize,
}

impl WhistleUiSource {
    /// Creates a new [`WhistleUiSource`] from a loaded [`WhistleTranscriber`].
    #[must_use]
    pub const fn new(
        transcriber: Arc<WhistleTranscriber>,
        default_language: Option<Language>,
        active_layers: usize,
    ) -> Self {
        Self {
            transcriber,
            default_language,
            active_layers,
        }
    }
}

impl SttUiSource for WhistleUiSource {
    fn model_summary(&self) -> SttModelSummary {
        let info = self.transcriber.model().cact_info();
        SttModelSummary {
            loaded: true,
            name: "Cactus Whistle".to_owned(),
            file_bytes: info.file_bytes,
            active_layers: self.active_layers.clamp(2, MAX_DECODER_LAYERS),
            max_layers: MAX_DECODER_LAYERS,
            vocab_size: info.tokenizer_vocab_size,
            languages: info.supported_languages,
        }
    }

    fn cact_inspection(&self) -> Option<UiCactModelInspection> {
        let info = self.transcriber.model().cact_info();
        Some(adapt_whistle_cact_info(&info, self.active_layers))
    }

    fn transcribe_traced(
        &self,
        pcm_16k_f32: &[f32],
        language_override: Option<Language>,
        keywords: Option<Arc<KeywordAutomaton>>,
    ) -> Result<SttTurnTrace, WhistleError> {
        let opts = TranscribeOptions {
            language: language_override.or(self.default_language),
            layers: self.active_layers,
            keywords,
        };
        let (_transcript, trace) = self.transcriber.transcribe_traced(pcm_16k_f32, &opts)?;
        Ok(trace)
    }
}

// ── Shared Event Bus, Ring Buffer, and Live Engine Observers ────────────────

#[derive(Debug, Clone)]
enum UiSseFrame {
    State(String),
    Turn(String),
    TurnsCleared,
    SttPartial(String),
}

impl UiSseFrame {
    fn format_sse(&self) -> String {
        match self {
            Self::State(json) => format!("event: state\ndata: {json}\n\n"),
            Self::Turn(json) => format!("event: turn\ndata: {json}\n\n"),
            Self::TurnsCleared => "event: turns_cleared\ndata: {}\n\n".to_owned(),
            Self::SttPartial(json) => format!("event: stt_partial\ndata: {json}\n\n"),
        }
    }
}

/// Shared lock-free capture gate, 24-turn ring buffer, and SSE broadcast bus.
///
/// Created before constructing `SttServerState`, `ConversationAgent`, and `TtsServerState`
/// so all three live observers hold `Arc<UiEventBus>` with zero circular `Arc` references.
pub struct UiEventBus {
    started_at: Instant,
    trace_capture_enabled: AtomicBool,
    sse_clients: AtomicUsize,
    turn_seq: AtomicU64,
    turns: Mutex<VecDeque<PipelineTurnRecord>>,
    events_tx: broadcast::Sender<UiSseFrame>,
}

impl UiEventBus {
    /// Creates a new [`UiEventBus`] with detailed live capture disabled by default.
    #[must_use]
    pub fn new() -> Self {
        let (events_tx, _) = broadcast::channel(SSE_BROADCAST_CAPACITY);
        Self {
            started_at: Instant::now(),
            trace_capture_enabled: AtomicBool::new(false),
            sse_clients: AtomicUsize::new(0),
            turn_seq: AtomicU64::new(1),
            turns: Mutex::new(VecDeque::with_capacity(MAX_TURN_HISTORY)),
            events_tx,
        }
    }

    /// Returns `true` when detailed live tracing should run (`trace_capture_enabled || sse_clients > 0`).
    #[must_use]
    pub fn should_capture(&self) -> bool {
        self.trace_capture_enabled.load(Ordering::Relaxed)
            || self.sse_clients.load(Ordering::Relaxed) > 0
    }

    /// Returns whether explicit live trace capture toggle is enabled.
    #[must_use]
    pub fn is_capture_enabled(&self) -> bool {
        self.trace_capture_enabled.load(Ordering::Relaxed)
    }

    /// Sets explicit live trace capture toggle and returns the updated state.
    pub fn set_capture_enabled(&self, enabled: bool) -> bool {
        self.trace_capture_enabled.store(enabled, Ordering::Relaxed);
        enabled
    }

    /// Returns current connected SSE client count.
    #[must_use]
    pub fn sse_client_count(&self) -> usize {
        self.sse_clients.load(Ordering::Relaxed)
    }

    /// Returns uptime in whole seconds since bus creation.
    #[must_use]
    pub fn uptime_secs(&self) -> u64 {
        self.started_at.elapsed().as_secs()
    }

    /// Returns a snapshot of recent turns (newest first, up to [`MAX_TURN_HISTORY`]).
    #[must_use]
    pub fn snapshot_turns(&self) -> Vec<PipelineTurnRecord> {
        let guard = self
            .turns
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.iter().cloned().collect()
    }

    /// Clears all stored turns from the ring buffer and notifies connected SSE clients.
    pub fn clear_turns(&self) {
        {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.clear();
        }
        if self.sse_clients.load(Ordering::Relaxed) > 0 {
            let _ = self.events_tx.send(UiSseFrame::TurnsCleared);
        }
    }

    /// Allocates the next monotonic turn ID (`"turn-1"`, `"turn-2"`, ...).
    fn next_turn_id(&self) -> String {
        let id = self.turn_seq.fetch_add(1, Ordering::Relaxed);
        format!("turn-{id}")
    }

    /// Records a completed turn in the ring buffer (newest first) and broadcasts `event: turn`.
    pub fn push_turn(&self, turn: PipelineTurnRecord) {
        let serialized = (self.sse_clients.load(Ordering::Relaxed) > 0)
            .then(|| serde_json::to_string(&turn).ok())
            .flatten();
        {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push_front(turn);
            guard.truncate(MAX_TURN_HISTORY);
        }
        if let Some(json) = serialized {
            let _ = self.events_tx.send(UiSseFrame::Turn(json));
        }
    }

    /// Broadcasts a formatted `event: turn` frame to all connected SSE clients.
    fn broadcast_turn(&self, turn: &PipelineTurnRecord) {
        if self.sse_clients.load(Ordering::Relaxed) == 0 {
            return;
        }
        if let Ok(json) = serde_json::to_string(turn) {
            let _ = self.events_tx.send(UiSseFrame::Turn(json));
        }
    }

    /// Broadcasts a formatted `event: state` frame to all connected SSE clients.
    pub fn broadcast_state(&self, state: &UiStateResponse) {
        if self.sse_clients.load(Ordering::Relaxed) == 0 {
            return;
        }
        if let Ok(json) = serde_json::to_string(state) {
            let _ = self.events_tx.send(UiSseFrame::State(json));
        }
    }

    /// Broadcasts a live streaming `event: stt_partial` frame.
    pub fn broadcast_stt_partial(&self, partial: &SttPartialUpdate) {
        if self.sse_clients.load(Ordering::Relaxed) == 0 {
            return;
        }
        let payload = UiSttPartialEvent {
            turn_id: None,
            text: partial.text.clone(),
            at_ms: partial.at_ms,
        };
        if let Ok(json) = serde_json::to_string(&payload) {
            let _ = self.events_tx.send(UiSseFrame::SttPartial(json));
        }
    }

    /// Correlates a live STT turn into the ring buffer.
    fn record_live_stt(&self, trace: &SttTurnTrace) {
        let ui_stt = adapt_stt_trace(trace);
        let label = if ui_stt.transcript.trim().is_empty() {
            "(silence)".to_owned()
        } else {
            ui_stt.transcript.clone()
        };
        let record = PipelineTurnRecord {
            id: self.next_turn_id(),
            timestamp_ms: unix_timestamp_ms(),
            source: "live",
            label,
            total_ms: ui_stt.total_ms,
            audio_in_ms: None,
            rtf: Some(ui_stt.rtf),
            stt: Some(ui_stt),
            agent: None,
            tts: None,
            wav_base64: None,
        };
        self.push_turn(record);
    }

    /// Correlates a live Agent turn with the most recent live STT turn (within 20s) or pushes new.
    fn record_live_agent(&self, trace: &AgentTurnTrace, vocab_size: usize) {
        let now_ms = unix_timestamp_ms();
        let ui_agent = adapt_agent_trace(trace, vocab_size);
        let updated = {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let correlate = guard.front().is_some_and(|front| {
                front.source == "live"
                    && front.agent.is_none()
                    && front.stt.is_some()
                    && now_ms.saturating_sub(front.timestamp_ms) <= LIVE_TURN_CORRELATION_WINDOW_MS
            });
            if correlate {
                if let Some(front) = guard.front_mut() {
                    if !ui_agent.prompt_user.trim().is_empty() {
                        front.label.clone_from(&ui_agent.prompt_user);
                    }
                    front.total_ms += ui_agent.timings.total_ms;
                    front.agent = Some(ui_agent);
                    front.clone()
                } else {
                    unreachable!("front verified present")
                }
            } else {
                let label = if ui_agent.prompt_user.trim().is_empty() {
                    "Agent turn".to_owned()
                } else {
                    ui_agent.prompt_user.clone()
                };
                let rec = PipelineTurnRecord {
                    id: self.next_turn_id(),
                    timestamp_ms: now_ms,
                    source: "live",
                    label,
                    total_ms: ui_agent.timings.total_ms,
                    audio_in_ms: None,
                    rtf: None,
                    stt: None,
                    agent: Some(ui_agent),
                    tts: None,
                    wav_base64: None,
                };
                guard.push_front(rec.clone());
                guard.truncate(MAX_TURN_HISTORY);
                rec
            }
        };
        self.broadcast_turn(&updated);
    }

    /// Correlates a live TTS turn with the most recent live turn (within 20s) or pushes new.
    fn record_live_tts(&self, trace: TtsTurnTrace, wav_bytes: &[u8]) {
        let now_ms = unix_timestamp_ms();
        let wav_b64 = if wav_bytes.is_empty() {
            None
        } else {
            Some(base64_encode(wav_bytes))
        };
        let updated = {
            let mut guard = self
                .turns
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            let correlate = guard.front().is_some_and(|front| {
                front.source == "live"
                    && front.tts.is_none()
                    && (front.agent.is_some() || front.stt.is_some())
                    && now_ms.saturating_sub(front.timestamp_ms) <= LIVE_TURN_CORRELATION_WINDOW_MS
            });
            if correlate {
                if let Some(front) = guard.front_mut() {
                    front.total_ms += trace.timings.total_ms;
                    front.tts = Some(trace);
                    front.wav_base64 = wav_b64;
                    front.clone()
                } else {
                    unreachable!("front verified present")
                }
            } else {
                let label = if trace.text.trim().is_empty() {
                    "TTS synthesis".to_owned()
                } else {
                    trace.text.clone()
                };
                let rtf = Some(trace.timings.rtf);
                let total_ms = trace.timings.total_ms;
                let rec = PipelineTurnRecord {
                    id: self.next_turn_id(),
                    timestamp_ms: now_ms,
                    source: "live",
                    label,
                    total_ms,
                    audio_in_ms: None,
                    rtf,
                    stt: None,
                    agent: None,
                    tts: Some(trace),
                    wav_base64: wav_b64,
                };
                guard.push_front(rec.clone());
                guard.truncate(MAX_TURN_HISTORY);
                rec
            }
        };
        self.broadcast_turn(&updated);
    }

    /// Creates the live Wyoming STT observer wired to this bus.
    #[must_use]
    pub fn stt_observer(self: &Arc<Self>) -> Arc<dyn SttTraceObserver> {
        Arc::new(UiSttObserver {
            bus: Arc::clone(self),
        })
    }

    /// Creates the live Conversation Agent observer wired to this bus.
    #[must_use]
    pub fn agent_observer(self: &Arc<Self>, vocab_size: usize) -> Arc<dyn AgentTraceObserver> {
        Arc::new(UiAgentObserver {
            bus: Arc::clone(self),
            vocab_size,
        })
    }

    /// Creates the live Wyoming TTS observer wired to this bus.
    #[must_use]
    pub fn tts_observer(self: &Arc<Self>) -> Arc<dyn TtsTraceObserver> {
        Arc::new(UiTtsObserver {
            bus: Arc::clone(self),
        })
    }
}

impl Default for UiEventBus {
    fn default() -> Self {
        Self::new()
    }
}

struct UiSttObserver {
    bus: Arc<UiEventBus>,
}

impl SttTraceObserver for UiSttObserver {
    fn should_capture_detailed(&self) -> bool {
        self.bus.should_capture()
    }

    fn on_partial(&self, partial: SttPartialUpdate) {
        self.bus.broadcast_stt_partial(&partial);
    }

    fn on_turn_complete(&self, trace: SttTurnTrace) {
        if self.bus.should_capture() {
            self.bus.record_live_stt(&trace);
        }
    }
}

struct UiAgentObserver {
    bus: Arc<UiEventBus>,
    vocab_size: usize,
}

impl AgentTraceObserver for UiAgentObserver {
    fn should_capture(&self) -> bool {
        self.bus.should_capture()
    }

    fn on_turn_trace(&self, trace: AgentTurnTrace) {
        self.bus.record_live_agent(&trace, self.vocab_size);
    }
}

struct UiTtsObserver {
    bus: Arc<UiEventBus>,
}

impl TtsTraceObserver for UiTtsObserver {
    fn is_enabled(&self) -> bool {
        self.bus.should_capture()
    }

    fn on_tts_turn(&self, trace: TtsTurnTrace, wav_bytes: Vec<u8>) {
        self.bus.record_live_tts(trace, &wav_bytes);
    }
}

// ── All-in-One HTTP Route Handler ───────────────────────────────────────────

/// Configuration and live engine handles backing [`AllInOneUiHandler`].
pub struct AllInOneUiConfig {
    /// Shared event bus & ring buffer.
    pub bus: Arc<UiEventBus>,
    /// Whistle STT UI source.
    pub stt: Arc<dyn SttUiSource>,
    /// Needle 3 Conversation Agent.
    pub agent: Arc<ConversationAgent>,
    /// `KittenTTS` 2 synthesizer.
    pub tts: Arc<dyn Synthesizer>,
    /// Optional configured default TTS voice.
    pub tts_default_voice: Option<String>,
    /// Default TTS speaking rate multiplier.
    pub tts_default_speed: f32,
    /// Optional live Home Assistant registry handle.
    pub ha_registry: Option<Arc<ArcSwap<HaRegistry>>>,
    /// Live STT `KeywordAutomaton` handle.
    pub keywords: Arc<ArcSwap<KeywordAutomaton>>,
}

/// Custom HTTP route handler mounted on `quickwah`'s `:8080` listener to serve the
/// embedded Svelte 5 SPA, live SSE telemetry, `.cact` explorer, and safe dry-run sandbox.
pub struct AllInOneUiHandler {
    bus: Arc<UiEventBus>,
    stt: Arc<dyn SttUiSource>,
    agent: Arc<ConversationAgent>,
    tts: Arc<dyn Synthesizer>,
    tts_default_voice: Option<String>,
    tts_default_speed: f32,
    ha_registry: Option<Arc<ArcSwap<HaRegistry>>>,
    keywords: Arc<ArcSwap<KeywordAutomaton>>,
}

impl AllInOneUiHandler {
    /// Constructs a new [`AllInOneUiHandler`] from live all-in-one engine handles.
    #[must_use]
    pub fn new(cfg: AllInOneUiConfig) -> Self {
        Self {
            bus: cfg.bus,
            stt: cfg.stt,
            agent: cfg.agent,
            tts: cfg.tts,
            tts_default_voice: cfg.tts_default_voice,
            tts_default_speed: cfg.tts_default_speed,
            ha_registry: cfg.ha_registry,
            keywords: cfg.keywords,
        }
    }

    /// Builds the current `/api/ui/state` telemetry snapshot (never exposing secrets/tokens).
    #[must_use]
    pub fn build_state(&self) -> UiStateResponse {
        let stt_summary = self.stt.model_summary();
        let agent_cfg = self.agent.config();
        let agent_backend = self.agent.backend();
        let agent_introspect = agent_backend.model_introspection(agent_cfg.depth);
        let agent_summary = AgentModelSummary {
            loaded: true,
            name: "Cactus Needle 3".to_owned(),
            file_bytes: agent_introspect.as_ref().map_or(0, |info| info.file_bytes),
            depth: agent_cfg.depth,
            max_layers: agent_backend.max_layers(),
            unpaged_bytes_saved: agent_backend.unpaged_bytes_saved(agent_cfg.depth),
            vocab_size: agent_introspect
                .as_ref()
                .map_or(8192, |info| info.architecture.vocab_size),
            sliding_window: agent_backend.sliding_window(),
        };

        let tts_meta = self.tts.metadata();
        let tts_summary = build_tts_summary(
            self.tts.as_ref(),
            tts_meta.as_ref(),
            self.tts_default_voice.as_deref(),
        );

        let ha_cache = self.build_ha_cache_summary();

        UiStateResponse {
            version: env!("CARGO_PKG_VERSION"),
            uptime_secs: self.bus.uptime_secs(),
            trace_capture_enabled: self.bus.is_capture_enabled(),
            sse_clients: self.bus.sse_client_count(),
            hardware: HardwareTelemetry {
                simd_tier: detect_simd_tier(),
                arch: std::env::consts::ARCH,
                os: std::env::consts::OS,
                rayon_threads: rayon::current_num_threads(),
                rss_bytes: read_process_rss_bytes(),
            },
            models: UiModelsSummary {
                stt: stt_summary,
                agent: agent_summary,
                tts: tts_summary,
            },
            ha_cache,
        }
    }

    /// Builds the `/api/ui/cact` inspection snapshot for both Whistle and Needle 3.
    #[must_use]
    pub fn build_cact_inspection(&self) -> CactInspectorResponse {
        let whistle = self.stt.cact_inspection();
        let depth = self.agent.config().depth;
        let needle = self
            .agent
            .backend()
            .model_introspection(depth)
            .map(|info| adapt_needle_cact_info(&info));
        CactInspectorResponse { whistle, needle }
    }

    fn build_ha_cache_summary(&self) -> HaCacheSummary {
        let mut domain_counts: BTreeMap<String, usize> = BTreeMap::new();
        let (connected, entities_count, areas_count, floors_count) =
            if let Some(ref reg_swap) = self.ha_registry {
                let reg = reg_swap.load();
                for ent in &reg.entities {
                    *domain_counts.entry(ent.domain.clone()).or_insert(0) += 1;
                }
                let populated =
                    !reg.entities.is_empty() || !reg.areas.is_empty() || !reg.floors.is_empty();
                (
                    populated,
                    reg.entities.len(),
                    reg.areas.len(),
                    reg.floors.len(),
                )
            } else {
                (false, 0, 0, 0)
            };

        let mut domains: Vec<DomainCount> = domain_counts
            .into_iter()
            .map(|(domain, count)| DomainCount { domain, count })
            .collect();
        domains.sort_by(|a, b| b.count.cmp(&a.count).then_with(|| a.domain.cmp(&b.domain)));

        let kw = self.keywords.load();
        let stats = self.agent.backend().prefix_cache_stats();

        HaCacheSummary {
            connected,
            entities_count,
            areas_count,
            floors_count,
            domains,
            keyword_count: kw.keyword_count(),
            sample_keywords: kw.sample_keywords(16),
            prefix_cache: UiPrefixCacheStats {
                hits: stats.hits,
                misses: stats.misses,
                cached_tokens: stats.cached_tokens,
                hit_rate: stats.hit_rate(),
            },
        }
    }

    fn agent_vocab_size(&self) -> usize {
        self.agent
            .backend()
            .model_introspection(self.agent.config().depth)
            .map_or(8192, |info| info.architecture.vocab_size)
    }

    fn handle_sse(&self) -> CustomHttpResponse {
        let (tx, rx) = mpsc::channel::<String>(SSE_CLIENT_CHANNEL_CAPACITY);
        let mut broadcast_rx = self.bus.events_tx.subscribe();
        self.bus.sse_clients.fetch_add(1, Ordering::Relaxed);

        let initial_state = self.build_state();
        if let Ok(json) = serde_json::to_string(&initial_state) {
            let _ = tx.try_send(UiSseFrame::State(json).format_sse());
            self.bus.broadcast_state(&initial_state);
        }

        let bus = Arc::clone(&self.bus);
        tokio::spawn(async move {
            struct SseGuard(Arc<UiEventBus>);
            impl Drop for SseGuard {
                fn drop(&mut self) {
                    self.0.sse_clients.fetch_sub(1, Ordering::Relaxed);
                }
            }
            let _guard = SseGuard(bus);

            loop {
                tokio::select! {
                    biased;
                    () = tx.closed() => break,
                    event = broadcast_rx.recv() => {
                        match event {
                            Ok(frame) => {
                                if tx.send(frame.format_sse()).await.is_err() {
                                    break;
                                }
                            }
                            Err(broadcast::error::RecvError::Lagged(_)) => {}
                            Err(broadcast::error::RecvError::Closed) => break,
                        }
                    }
                }
            }
        });

        CustomHttpResponse::sse(rx)
    }

    async fn handle_sandbox_stt(&self, body: &[u8]) -> CustomHttpResponse {
        let req: SandboxSttRequest = match serde_json::from_slice(body) {
            Ok(req) => req,
            Err(err) => {
                return json_error(400, "Bad Request", &format!("invalid JSON body: {err}"));
            }
        };

        let pcm_bytes = match decode_sandbox_pcm(&req.pcm16_base64) {
            Ok(bytes) => bytes,
            Err(msg) => return json_error(400, "Bad Request", &msg),
        };

        let lang_override = match parse_optional_language(req.language.as_deref()) {
            Ok(lang) => lang,
            Err(msg) => return json_error(400, "Bad Request", &msg),
        };

        let sample_rate = req.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
        if sample_rate == 0 {
            return json_error(400, "Bad Request", "sample_rate must be > 0");
        }

        let stt = Arc::clone(&self.stt);
        let keywords = self.keywords.load_full();
        let audio_in_start = Instant::now();
        let result = tokio::task::spawn_blocking(move || {
            let pcm_f32 =
                normalize_pcm(&pcm_bytes, sample_rate, 2, 1).map_err(|e| e.to_string())?;
            let audio_in_ms = audio_in_start.elapsed().as_secs_f64() * 1000.0;
            let trace = stt
                .transcribe_traced(&pcm_f32, lang_override, Some(keywords))
                .map_err(|e| e.to_string())?;
            Ok::<(SttTurnTrace, f64), String>((trace, audio_in_ms))
        })
        .await;

        let (raw_trace, audio_in_ms) = match result {
            Ok(Ok(pair)) => pair,
            Ok(Err(msg)) => return json_error(500, "Internal Server Error", &msg),
            Err(err) => {
                return json_error(
                    500,
                    "Internal Server Error",
                    &format!("STT worker panicked: {err}"),
                );
            }
        };

        let ui_stt = adapt_stt_trace(&raw_trace);
        let label = req
            .label
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                let t = ui_stt.transcript.trim();
                (!t.is_empty()).then(|| t.to_owned())
            })
            .unwrap_or_else(|| "Sandbox STT".to_owned());
        let total_ms = audio_in_ms + ui_stt.total_ms;
        let rtf = Some(ui_stt.rtf);

        let turn = PipelineTurnRecord {
            id: self.bus.next_turn_id(),
            timestamp_ms: unix_timestamp_ms(),
            source: "sandbox_stt",
            label,
            total_ms,
            audio_in_ms: Some(audio_in_ms),
            rtf,
            stt: Some(ui_stt),
            agent: None,
            tts: None,
            wav_base64: None,
        };

        self.bus.push_turn(turn.clone());
        json_ok(&SandboxTurnResponse {
            turn,
            wav_base64: None,
        })
    }

    async fn handle_sandbox_agent(&self, body: &[u8]) -> CustomHttpResponse {
        let req: SandboxAgentRequest = match serde_json::from_slice(body) {
            Ok(req) => req,
            Err(err) => {
                return json_error(400, "Bad Request", &format!("invalid JSON body: {err}"));
            }
        };

        if req.prompt.trim().is_empty() {
            return json_error(400, "Bad Request", "prompt must not be empty");
        }

        let use_demo = req.use_demo_tools.unwrap_or(false) || !self.has_live_entities();
        let (tools, entities) = self.sandbox_catalog(use_demo);
        let agent = Arc::clone(&self.agent);
        let prompt = req.prompt.clone();
        let depth = req.depth;
        let vocab_size = self.agent_vocab_size();

        let result = tokio::task::spawn_blocking(move || {
            agent.run_sandbox_dry_run(&prompt, depth, Some(&tools), Some(&entities))
        })
        .await;

        let raw_trace = match result {
            Ok(Ok(trace)) => trace,
            Ok(Err(err)) => return json_error(400, "Bad Request", &err.to_string()),
            Err(err) => {
                return json_error(
                    500,
                    "Internal Server Error",
                    &format!("Agent worker panicked: {err}"),
                );
            }
        };

        let ui_agent = adapt_agent_trace(&raw_trace, vocab_size);
        let total_ms = ui_agent.timings.total_ms;
        let turn = PipelineTurnRecord {
            id: self.bus.next_turn_id(),
            timestamp_ms: unix_timestamp_ms(),
            source: "sandbox_agent",
            label: ui_agent.prompt_user.clone(),
            total_ms,
            audio_in_ms: None,
            rtf: None,
            stt: None,
            agent: Some(ui_agent),
            tts: None,
            wav_base64: None,
        };

        self.bus.push_turn(turn.clone());
        json_ok(&SandboxTurnResponse {
            turn,
            wav_base64: None,
        })
    }

    async fn handle_sandbox_tts(&self, body: &[u8]) -> CustomHttpResponse {
        let req: SandboxTtsRequest = match serde_json::from_slice(body) {
            Ok(req) => req,
            Err(err) => {
                return json_error(400, "Bad Request", &format!("invalid JSON body: {err}"));
            }
        };

        let text = req.text.trim().to_owned();
        if text.is_empty() {
            return json_error(400, "Bad Request", "text must not be empty");
        }

        let speed = req.speed.unwrap_or(self.tts_default_speed);
        if !speed.is_finite() || speed <= 0.0 || speed > 3.0 {
            return json_error(400, "Bad Request", "speed must be finite and in (0.0, 3.0]");
        }

        let voice = req
            .voice
            .filter(|v| !v.trim().is_empty())
            .or_else(|| self.tts_default_voice.clone());
        let tts = Arc::clone(&self.tts);

        let result = tokio::task::spawn_blocking(move || {
            let (output, trace) = tts.synthesize_with_trace(&text, voice.as_deref(), speed)?;
            let wav_bytes = samples_to_wav_bytes(&output.samples, output.sample_rate);
            Ok::<(TtsTurnTrace, Vec<u8>), tts_engine::TtsError>((trace, wav_bytes))
        })
        .await;

        let (tts_trace, wav_bytes) = match result {
            Ok(Ok(pair)) => pair,
            Ok(Err(err)) => return json_error(400, "Bad Request", &err.to_string()),
            Err(err) => {
                return json_error(
                    500,
                    "Internal Server Error",
                    &format!("TTS worker panicked: {err}"),
                );
            }
        };

        let wav_b64 = base64_encode(&wav_bytes);
        let total_ms = tts_trace.timings.total_ms;
        let rtf = Some(tts_trace.timings.rtf);
        let label = tts_trace.text.clone();

        let turn = PipelineTurnRecord {
            id: self.bus.next_turn_id(),
            timestamp_ms: unix_timestamp_ms(),
            source: "sandbox_tts",
            label,
            total_ms,
            audio_in_ms: None,
            rtf,
            stt: None,
            agent: None,
            tts: Some(tts_trace),
            wav_base64: Some(wav_b64.clone()),
        };

        self.bus.push_turn(turn.clone());
        json_ok(&SandboxTurnResponse {
            turn,
            wav_base64: Some(wav_b64),
        })
    }

    #[allow(clippy::too_many_lines)]
    async fn handle_sandbox_pipeline(&self, body: &[u8]) -> CustomHttpResponse {
        let req: SandboxPipelineRequest = match serde_json::from_slice(body) {
            Ok(req) => req,
            Err(err) => {
                return json_error(400, "Bad Request", &format!("invalid JSON body: {err}"));
            }
        };

        let pcm_opt = match req.pcm16_base64.as_deref().filter(|s| !s.trim().is_empty()) {
            Some(b64) => match decode_sandbox_pcm(b64) {
                Ok(bytes) => Some(bytes),
                Err(msg) => return json_error(400, "Bad Request", &msg),
            },
            None => None,
        };

        let text_fallback = req
            .text
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_owned);

        if pcm_opt.is_none() && text_fallback.is_none() {
            return json_error(
                400,
                "Bad Request",
                "pipeline sandbox requires either pcm16_base64 or text",
            );
        }

        let speed = req.speed.unwrap_or(self.tts_default_speed);
        if !speed.is_finite() || speed <= 0.0 || speed > 3.0 {
            return json_error(400, "Bad Request", "speed must be finite and in (0.0, 3.0]");
        }

        let sample_rate = req.sample_rate.unwrap_or(TARGET_SAMPLE_RATE);
        if sample_rate == 0 {
            return json_error(400, "Bad Request", "sample_rate must be > 0");
        }

        let use_demo = req.use_demo_tools.unwrap_or(false) || !self.has_live_entities();
        let (tools, entities) = self.sandbox_catalog(use_demo);
        let stt = Arc::clone(&self.stt);
        let keywords = self.keywords.load_full();
        let agent = Arc::clone(&self.agent);
        let tts = Arc::clone(&self.tts);
        let depth = req.depth;
        let voice = req
            .voice
            .filter(|v| !v.trim().is_empty())
            .or_else(|| self.tts_default_voice.clone());
        let vocab_size = self.agent_vocab_size();

        let result = tokio::task::spawn_blocking(move || {
            let mut audio_in_ms: Option<f64> = None;
            let mut ui_stt: Option<UiSttTurnTrace> = None;
            let mut utterance = text_fallback.unwrap_or_default();

            if let Some(pcm_bytes) = pcm_opt {
                let t0 = Instant::now();
                let pcm_f32 =
                    normalize_pcm(&pcm_bytes, sample_rate, 2, 1).map_err(|e| e.to_string())?;
                audio_in_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                let raw_stt = stt
                    .transcribe_traced(&pcm_f32, None, Some(keywords))
                    .map_err(|e| e.to_string())?;
                if !raw_stt.transcript.trim().is_empty() {
                    utterance.clone_from(&raw_stt.transcript);
                }
                ui_stt = Some(adapt_stt_trace(&raw_stt));
            }

            if utterance.trim().is_empty() {
                "Turn off the kitchen pendant lights".clone_into(&mut utterance);
            }

            let raw_agent = agent
                .run_sandbox_dry_run(&utterance, depth, Some(&tools), Some(&entities))
                .map_err(|e| e.to_string())?;
            let spoken_reply = build_sandbox_spoken_reply(&raw_agent);
            let mut ui_agent = adapt_agent_trace(&raw_agent, vocab_size);
            if ui_agent.reply_text.trim().is_empty() {
                ui_agent.reply_text.clone_from(&spoken_reply);
            }

            let (tts_out, tts_trace) = tts
                .synthesize_with_trace(&spoken_reply, voice.as_deref(), speed)
                .map_err(|e| e.to_string())?;
            let wav_bytes = samples_to_wav_bytes(&tts_out.samples, tts_out.sample_rate);
            let wav_b64 = base64_encode(&wav_bytes);

            Ok::<
                (
                    Option<f64>,
                    Option<UiSttTurnTrace>,
                    UiAgentTurnTrace,
                    TtsTurnTrace,
                    String,
                ),
                String,
            >((audio_in_ms, ui_stt, ui_agent, tts_trace, wav_b64))
        })
        .await;

        let (audio_in_ms, ui_stt, ui_agent, tts_trace, wav_b64) = match result {
            Ok(Ok(tuple)) => tuple,
            Ok(Err(msg)) => return json_error(500, "Internal Server Error", &msg),
            Err(err) => {
                return json_error(
                    500,
                    "Internal Server Error",
                    &format!("Pipeline sandbox worker panicked: {err}"),
                );
            }
        };

        let total_ms = audio_in_ms.unwrap_or(0.0)
            + ui_stt.as_ref().map_or(0.0, |s| s.total_ms)
            + ui_agent.timings.total_ms
            + tts_trace.timings.total_ms;

        let denom_audio_ms = ui_stt
            .as_ref()
            .map(|s| s.audio_duration_ms)
            .filter(|&ms| ms > 0.0)
            .or_else(|| (tts_trace.audio_duration_ms > 0.0).then_some(tts_trace.audio_duration_ms));
        let rtf = denom_audio_ms.map(|ms| total_ms / ms);

        let label = ui_stt
            .as_ref()
            .map(|s| s.transcript.trim())
            .filter(|s| !s.is_empty())
            .map_or_else(|| ui_agent.prompt_user.clone(), str::to_owned);

        let turn = PipelineTurnRecord {
            id: self.bus.next_turn_id(),
            timestamp_ms: unix_timestamp_ms(),
            source: "sandbox_pipeline",
            label,
            total_ms,
            audio_in_ms,
            rtf,
            stt: ui_stt,
            agent: Some(ui_agent),
            tts: Some(tts_trace),
            wav_base64: Some(wav_b64.clone()),
        };

        self.bus.push_turn(turn.clone());
        json_ok(&SandboxTurnResponse {
            turn,
            wav_base64: Some(wav_b64),
        })
    }

    fn has_live_entities(&self) -> bool {
        self.ha_registry
            .as_ref()
            .is_some_and(|reg| !reg.load().entities.is_empty())
    }

    fn sandbox_catalog(&self, use_demo: bool) -> (Vec<Value>, Vec<EntitySummary>) {
        if !use_demo && let Some(ref reg_swap) = self.ha_registry {
            let reg = reg_swap.load();
            if !reg.entities.is_empty() {
                let entities = EntitySummary::from_ha_registry(&reg);
                let mut areas: Vec<String> = reg
                    .areas
                    .iter()
                    .map(|a| a.name.clone())
                    .filter(|s| !s.trim().is_empty())
                    .collect();
                areas.sort();
                areas.dedup();
                areas.truncate(12);
                let tools = build_compact_smart_home_tools(&areas);
                return (tools, entities);
            }
        }
        (demo_smart_home_tools(), demo_smart_home_entities())
    }
}

impl CustomRouteHandler for AllInOneUiHandler {
    fn handle(&self, req: RawHttpRequest) -> BoxRouteFuture<'_> {
        Box::pin(async move {
            match (req.method.as_str(), req.path.as_str()) {
                ("GET", "/" | "/index.html") => Some(CustomHttpResponse::buffered_with_cache(
                    200,
                    "OK",
                    "text/html; charset=utf-8",
                    "no-cache",
                    INDEX_HTML.to_vec(),
                )),
                ("GET", "/assets/app.js") => Some(CustomHttpResponse::buffered_with_cache(
                    200,
                    "OK",
                    "application/javascript; charset=utf-8",
                    "public, max-age=300",
                    APP_JS.to_vec(),
                )),
                ("GET", "/assets/app.css") => Some(CustomHttpResponse::buffered_with_cache(
                    200,
                    "OK",
                    "text/css; charset=utf-8",
                    "public, max-age=300",
                    APP_CSS.to_vec(),
                )),
                ("GET", "/favicon.ico") => Some(CustomHttpResponse::buffered_with_cache(
                    204,
                    "No Content",
                    "image/x-icon",
                    "public, max-age=86400",
                    Vec::new(),
                )),
                ("GET", "/api/ui/state") => Some(json_ok(&self.build_state())),
                ("GET", "/api/ui/cact") => Some(json_ok(&self.build_cact_inspection())),
                ("GET", "/api/ui/turns") => {
                    let resp = UiTurnsResponse {
                        turns: self.bus.snapshot_turns(),
                    };
                    Some(json_ok(&resp))
                }
                ("DELETE", "/api/ui/turns") => {
                    self.bus.clear_turns();
                    Some(json_ok(&UiTurnsResponse { turns: Vec::new() }))
                }
                ("POST", "/api/ui/capture") => {
                    match serde_json::from_slice::<CaptureToggleRequest>(&req.body) {
                        Ok(body) => {
                            let enabled = self.bus.set_capture_enabled(body.enabled);
                            let state = self.build_state();
                            self.bus.broadcast_state(&state);
                            Some(json_ok(&CaptureToggleResponse {
                                trace_capture_enabled: enabled,
                            }))
                        }
                        Err(err) => Some(json_error(
                            400,
                            "Bad Request",
                            &format!("invalid capture payload: {err}"),
                        )),
                    }
                }
                ("GET", "/api/ui/events") => Some(self.handle_sse()),
                ("POST", "/api/ui/sandbox/stt") => Some(self.handle_sandbox_stt(&req.body).await),
                ("POST", "/api/ui/sandbox/agent") => {
                    Some(self.handle_sandbox_agent(&req.body).await)
                }
                ("POST", "/api/ui/sandbox/tts") => Some(self.handle_sandbox_tts(&req.body).await),
                ("POST", "/api/ui/sandbox/pipeline") => {
                    Some(self.handle_sandbox_pipeline(&req.body).await)
                }
                ("GET", path)
                    if !path.starts_with("/api/")
                        && !path.starts_with("/v1/")
                        && !path.starts_with("/assets/") =>
                {
                    // SPA fallback for client-side navigation paths while preserving 404 for unknown API paths.
                    Some(CustomHttpResponse::buffered_with_cache(
                        200,
                        "OK",
                        "text/html; charset=utf-8",
                        "no-cache",
                        INDEX_HTML.to_vec(),
                    ))
                }
                _ => None,
            }
        })
    }
}

// ── Trace & Introspection Adapters ──────────────────────────────────────────

fn build_tts_summary(
    synth: &dyn Synthesizer,
    meta: Option<&TtsModelMetadata>,
    configured_default_voice: Option<&str>,
) -> TtsModelSummary {
    let voices: Vec<String> = synth
        .available_voices()
        .iter()
        .map(|v| v.name.clone())
        .collect();
    let default_voice =
        configured_default_voice.map_or_else(|| synth.default_voice().to_owned(), str::to_owned);
    let (tier, file_bytes, quantized_tensors, fp32_tensors) = meta.map_or_else(
        || ("pico".to_owned(), 0, 0, 0),
        |m| {
            (
                m.tier.clone(),
                m.total_weight_bytes,
                m.quantized_tensors,
                m.fp32_tensors,
            )
        },
    );

    TtsModelSummary {
        loaded: true,
        name: synth.model_name().to_owned(),
        tier,
        file_bytes,
        sample_rate: synth.sample_rate(),
        default_voice,
        voices,
        quantized_tensors,
        fp32_tensors,
    }
}

/// Adapts [`whistle_engine::SttTurnTrace`] to the 1:1 `web/src/lib/types.ts` shape,
/// transposing `mel_spectrogram.data` from `[frames][bins]` to `[bins][frames]`.
#[must_use]
pub fn adapt_stt_trace(trace: &SttTurnTrace) -> UiSttTurnTrace {
    let mel = &trace.mel_spectrogram;
    let bins = mel.bins;
    let frames = mel.frames;
    let mut bin_major = vec![vec![mel.min_db; frames]; bins];
    for (f, frame_vals) in mel.data.iter().enumerate().take(frames) {
        for (b, &val) in frame_vals.iter().enumerate().take(bins) {
            bin_major[b][f] = val;
        }
    }

    UiSttTurnTrace {
        transcript: trace.transcript.clone(),
        language: trace.language.clone(),
        active_layers: trace.active_layers.len().max(1),
        max_layers: trace.max_layers,
        audio_duration_ms: trace.audio_duration_ms,
        mel_ms: trace.mel_ms,
        encoder_ms: trace.encoder_ms,
        decoder_ms: trace.decoder_ms,
        total_ms: trace.total_ms,
        rtf: trace.rtf,
        raw_mel_frames: mel.raw_frames,
        encoder_frames_80ms: mel.encoder_frames_80ms,
        waveform_peaks: trace.waveform_peaks.clone(),
        mel_spectrogram: Some(UiMelSpectrogram {
            frames,
            bins,
            min_db: mel.min_db,
            max_db: mel.max_db,
            data: bin_major,
        }),
        partials: trace.partials.clone(),
        beams: trace.beams.clone(),
        keyword_hits: trace.keyword_hits.clone(),
    }
}

/// Adapts [`quickwah_agent::AgentTurnTrace`] to the 1:1 `web/src/lib/types.ts` shape.
#[must_use]
pub fn adapt_agent_trace(trace: &AgentTurnTrace, vocab_size: usize) -> UiAgentTurnTrace {
    let token_steps = trace
        .token_steps
        .iter()
        .map(|s: &TokenDecodeStep| UiTokenDecodeStep {
            step: s.step,
            chosen_id: s.chosen_id,
            chosen_piece: s.chosen_piece.clone(),
            chosen_prob: s.chosen_prob,
            grammar_state: s.grammar_state.clone(),
            allowed_vocab_count: s.allowed_vocab_count,
            vocab_size,
            top_candidates: s.top_candidates.clone(),
        })
        .collect();

    UiAgentTurnTrace {
        prompt_user: trace.prompt_user.clone(),
        reply_text: trace.reply_text.clone().unwrap_or_default(),
        tool_calls: trace.tool_calls.clone(),
        depth: trace.depth,
        max_layers: trace.max_layers,
        active_layers: trace.active_layers.clone(),
        active_engram_sites: trace.active_engram_sites.clone(),
        global_attention_layers: trace.global_attention_layers.clone(),
        sliding_window: trace.sliding_window,
        unpaged_bytes_saved: trace.unpaged_bytes_saved,
        timings: trace.timings,
        shortlist: trace.shortlist.clone(),
        prefix_cache: trace.prefix_cache.clone(),
        triggers: trace.triggers.clone(),
        token_steps,
        confidence: UiConfidenceTrace {
            head_score: trace.confidence.head_score.unwrap_or(0.0),
            min_call_token_prob: trace.confidence.min_call_token_prob.unwrap_or(0.0),
            combined_score: trace.confidence.combined_score.unwrap_or(0.0),
            engine_floor: trace.confidence.engine_floor,
            confirm_threshold: trace.confidence.confirm_threshold,
            act_threshold: trace.confidence.act_threshold,
            decision: trace.confidence.decision.clone(),
            negated: trace.confidence.negated,
            grounded: trace.confidence.grounded,
            notes: trace.confidence.notes.clone(),
        },
    }
}

/// Adapts [`NeedleModelIntrospection`] to [`UiCactModelInspection`].
#[must_use]
pub fn adapt_needle_cact_info(info: &NeedleModelIntrospection) -> UiCactModelInspection {
    UiCactModelInspection {
        model_kind: "needle".to_owned(),
        file_bytes: info.file_bytes,
        magic_tag_hex: info.magic_tag_hex.clone(),
        num_tensors: info.num_tensors,
        codebook_len: info.codebook_len,
        codebooks: UiCactCodebooks {
            cq2: info.codebooks.cq2.to_vec(),
            cq3: info.codebooks.cq3.to_vec(),
            cq4: info.codebooks.cq4.to_vec(),
        },
        header_fields: info
            .header_fields
            .iter()
            .map(|f| UiCactHeaderField {
                word: f.word,
                offset: f.offset,
                name: f.name.to_owned(),
                field_type: f.field_type.to_owned(),
                value: f.value.clone(),
                notes: f.notes.to_owned(),
            })
            .collect(),
        categories: info
            .categories
            .iter()
            .map(|c| UiCactTensorCategory {
                name: c.name.to_owned(),
                count: c.count,
                bytes: c.bytes,
                share_pct: c.share_pct,
                quant_note: Some(c.quant_note.to_owned()),
            })
            .collect(),
        architecture: UiCactArchitecture {
            d_model: info.architecture.d_model,
            num_heads: info.architecture.num_heads,
            num_kv_heads: info.architecture.num_kv_heads,
            num_layers: info.architecture.num_layers,
            active_depth: info.architecture.active_depth,
            active_layers: info.architecture.active_layers.clone(),
            mhc_lanes: info.architecture.mhc_lanes,
            hada_n: info.architecture.hada_n,
            kv_bits: info.architecture.kv_bits,
            sliding_window: info.architecture.sliding_window,
            global_attention_layers: info.architecture.global_attention_layers.clone(),
            engram_sites: info.architecture.engram_sites.clone(),
            active_engram_sites: info.architecture.active_engram_sites.clone(),
            engram_orders: info.architecture.engram_orders.clone(),
            engram_slots: info.architecture.engram_slots,
            engram_sub_dim: info.architecture.engram_sub_dim,
            num_engram_tables: info.architecture.num_engram_tables,
            rope_theta: info.architecture.rope_theta,
            unpaged_bytes_saved: info.architecture.unpaged_bytes_saved,
            active_bytes: info.architecture.active_bytes,
        },
    }
}

/// Adapts [`WhistleCactInfo`] to [`UiCactModelInspection`].
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn adapt_whistle_cact_info(
    info: &WhistleCactInfo,
    active_depth: usize,
) -> UiCactModelInspection {
    let h = &info.header;
    let clamped_depth = active_depth.clamp(2, h.num_layers.max(2));
    let active_layers = active_layers_for_depth(clamped_depth);
    let active_engram_sites: Vec<usize> = info
        .engram_sites
        .iter()
        .copied()
        .filter(|site| active_layers.contains(site))
        .collect();

    let decoder_bytes = info
        .categories
        .iter()
        .find(|c| c.name == "decoder_blocks")
        .map_or(0, |c| c.bytes);
    let skipped_layers = h.num_layers.saturating_sub(active_layers.len());
    let unpaged_bytes_saved = (decoder_bytes * skipped_layers)
        .checked_div(h.num_layers)
        .unwrap_or(0);
    let active_bytes = info.file_bytes.saturating_sub(unpaged_bytes_saved);

    let global_attention_layers = decode_global_attention_mask(
        h.global_mask_lo,
        h.global_mask_hi,
        h.num_layers,
        h.sliding_window,
    );

    let header_fields = vec![
        hdr_field(
            0,
            0,
            "tag",
            "u32",
            info.magic_tag.clone(),
            "Archive magic tag (CACT v1)",
        ),
        hdr_field(
            1,
            4,
            "num_tensors",
            "u32",
            h.num_tensors.to_string(),
            "Nameless positional tensor directory entries",
        ),
        hdr_field(
            2,
            8,
            "codebook_len",
            "u32",
            h.codebook_len.to_string(),
            "28 Lloyd-Max centroids (CQ2/CQ3/CQ4)",
        ),
        hdr_field(
            3,
            12,
            "kv_window",
            "u32",
            h.kv_window.to_string(),
            "KV-cache context window",
        ),
        hdr_field(
            4,
            16,
            "kv_bits",
            "u32",
            h.kv_bits.to_string(),
            "Symmetric int8 KV cache quantization bits",
        ),
        hdr_field(
            5,
            20,
            "vocab",
            "u32",
            h.vocab.to_string(),
            "Full Whistle vocab (8192 BPE + 7 lang tags)",
        ),
        hdr_field(
            6,
            24,
            "out_vocab",
            "u32",
            h.out_vocab.to_string(),
            "Output LM-head vocabulary size",
        ),
        hdr_field(
            7,
            28,
            "d_model",
            "u32",
            h.d_model.to_string(),
            "Hidden state width",
        ),
        hdr_field(
            8,
            32,
            "num_heads",
            "u32",
            h.num_heads.to_string(),
            "Attention query head count",
        ),
        hdr_field(
            9,
            36,
            "num_kv_heads",
            "u32",
            h.num_kv_heads.to_string(),
            "Grouped-query attention KV head count",
        ),
        hdr_field(
            10,
            40,
            "num_layers",
            "u32",
            h.num_layers.to_string(),
            "Decoder ladder layer count (encoder = 8L)",
        ),
        hdr_field(
            11,
            44,
            "qk_head_dim",
            "u32",
            h.qk_head_dim.to_string(),
            "Per-head Q/K projection width",
        ),
        hdr_field(
            12,
            48,
            "v_head_dim",
            "u32",
            h.v_head_dim.to_string(),
            "Per-head V projection width",
        ),
        hdr_field(
            13,
            52,
            "max_seq_len",
            "u32",
            h.max_seq_len.to_string(),
            "Maximum decoder token sequence length",
        ),
        hdr_field(
            14,
            56,
            "hada_n",
            "u32",
            h.hada_n.to_string(),
            "Monarch Hadamard MLP internal width",
        ),
        hdr_field(
            15,
            60,
            "mhc_lanes",
            "u32",
            h.mhc_lanes.to_string(),
            "Multi-lane residual (mHC) stream count",
        ),
        hdr_field(
            16,
            64,
            "sliding_window",
            "u32",
            h.sliding_window.to_string(),
            "Local attention sliding window (0 = full)",
        ),
        hdr_field(
            20,
            80,
            "engram_slots",
            "u32",
            h.engram_slots.to_string(),
            "Engram hash slots per table",
        ),
        hdr_field(
            21,
            84,
            "engram_sub_dim",
            "u32",
            h.engram_sub_dim.to_string(),
            "Engram sub-embedding width",
        ),
        hdr_field(
            22,
            88,
            "num_engram_tables",
            "u32",
            h.num_engram_tables.to_string(),
            "Engram hash tables per site",
        ),
        hdr_field(
            48,
            192,
            "rope_theta",
            "f32",
            format!("{:.1}", h.rope_theta),
            "RoPE base frequency",
        ),
    ];

    let categories = info
        .categories
        .iter()
        .map(|c| {
            let quant_note = if c.cq_tensors > 0 && c.fp16_tensors > 0 {
                "CQ + FP16"
            } else if c.cq_tensors > 0 {
                "CQ2/CQ3/CQ4"
            } else if c.fp16_tensors > 0 {
                "FP16"
            } else if c.fp32_tensors > 0 {
                "FP32"
            } else {
                "RAW"
            };
            UiCactTensorCategory {
                name: c.label.clone(),
                count: c.tensor_count,
                bytes: c.bytes,
                share_pct: c.share_pct,
                quant_note: Some(quant_note.to_owned()),
            }
        })
        .collect();

    UiCactModelInspection {
        model_kind: "whistle".to_owned(),
        file_bytes: info.file_bytes,
        magic_tag_hex: info.magic_tag.clone(),
        num_tensors: info.num_tensors,
        codebook_len: h.codebook_len,
        codebooks: UiCactCodebooks {
            cq2: info.codebooks.cq2.to_vec(),
            cq3: info.codebooks.cq3.to_vec(),
            cq4: info.codebooks.cq4.to_vec(),
        },
        header_fields,
        categories,
        architecture: UiCactArchitecture {
            d_model: h.d_model,
            num_heads: h.num_heads,
            num_kv_heads: h.num_kv_heads,
            num_layers: h.num_layers,
            active_depth: clamped_depth,
            active_layers,
            mhc_lanes: info.mhc_lanes,
            hada_n: info.hada_n,
            kv_bits: info.kv_bits,
            sliding_window: h.sliding_window,
            global_attention_layers,
            engram_sites: info.engram_sites.clone(),
            active_engram_sites,
            engram_orders: info.engram_orders.clone(),
            engram_slots: h.engram_slots,
            engram_sub_dim: h.engram_sub_dim,
            num_engram_tables: h.num_engram_tables,
            rope_theta: h.rope_theta,
            unpaged_bytes_saved,
            active_bytes,
        },
    }
}

fn hdr_field(
    word: usize,
    offset: usize,
    name: &str,
    field_type: &str,
    value: String,
    notes: &str,
) -> UiCactHeaderField {
    UiCactHeaderField {
        word,
        offset,
        name: name.to_owned(),
        field_type: field_type.to_owned(),
        value,
        notes: notes.to_owned(),
    }
}

fn decode_global_attention_mask(
    lo: u32,
    hi: u32,
    num_layers: usize,
    sliding_window: usize,
) -> Vec<usize> {
    if sliding_window == 0 {
        return (0..num_layers).collect();
    }
    let mask = u64::from(lo) | (u64::from(hi) << 32);
    (0..num_layers)
        .filter(|&i| i < 64 && ((mask >> i) & 1) != 0)
        .collect()
}

// ── Sandbox Spoken Reply & Demo Smart-Home Catalog ──────────────────────────

fn build_sandbox_spoken_reply(trace: &AgentTurnTrace) -> String {
    if let Some(ref reply) = trace.reply_text
        && !reply.trim().is_empty()
    {
        return reply.clone();
    }

    if !trace.tool_calls.is_empty() {
        let mut parts = Vec::with_capacity(trace.tool_calls.len());
        for tc in &trace.tool_calls {
            let call = ExecutedToolCall {
                name: tc.name.clone(),
                arguments: tc.arguments.clone(),
                result_raw: "{\"ok\":true}".to_owned(),
                result_json: Some(json!({"ok": true})),
            };
            let conf = format_action_confirmation(&call);
            if conf.trim().is_empty() || conf.eq_ignore_ascii_case("Done.") {
                parts.push(format_tool_call_sentence(&tc.name, &tc.arguments));
            } else {
                parts.push(conf);
            }
        }
        return parts.join(" ");
    }

    "I did not match a smart home command for that request.".to_owned()
}

fn format_tool_call_sentence(name: &str, args: &Value) -> String {
    if let Some(obj) = args.as_object() {
        let area = obj.get("area").and_then(Value::as_str);
        let target = obj
            .get("name")
            .and_then(Value::as_str)
            .or_else(|| obj.get("target").and_then(Value::as_str))
            .or(area);
        if let Some(target_name) = target {
            if let Some(temp) = obj.get("temperature").and_then(Value::as_f64) {
                return format!("Dry run: set the {target_name} thermostat to {temp:.0} degrees.");
            }
            if let Some(brightness) = obj.get("brightness").and_then(Value::as_u64) {
                return format!("Dry run: set {target_name} brightness to {brightness} percent.");
            }
            if let Some(state) = obj.get("state").and_then(Value::as_str) {
                return format!("Dry run: turned {state} {target_name}.");
            }
            return format!("Dry run: called {name} for {target_name}.");
        }
    }
    format!("Dry run: called {name}.")
}

/// Rich 16-entity smart-home demo catalog used by `/api/ui/sandbox/{agent,pipeline}` when
/// Home Assistant is not connected or `use_demo_tools` is enabled.
#[must_use]
#[allow(clippy::too_many_lines)]
pub fn demo_smart_home_entities() -> Vec<EntitySummary> {
    type DemoEntitySpec<'a> = (&'a str, &'a str, &'a str, Option<&'a str>, &'a [&'a str]);
    let entries: &[DemoEntitySpec<'_>] = &[
        (
            "light.kitchen_pendant",
            "Kitchen Pendant Lights",
            "light",
            Some("Kitchen"),
            &["kitchen lights", "island lights"],
        ),
        (
            "light.kitchen_under_cabinet",
            "Under Cabinet Strip",
            "light",
            Some("Kitchen"),
            &["counter lights"],
        ),
        (
            "light.living_room_floor_lamp",
            "Living Room Floor Lamp",
            "light",
            Some("Living Room"),
            &["couch lamp"],
        ),
        (
            "light.living_room_ceiling",
            "Living Room Ceiling",
            "light",
            Some("Living Room"),
            &["main lights"],
        ),
        (
            "light.bedroom_lamp",
            "Bedroom Lamp",
            "light",
            Some("Bedroom"),
            &["bedside lamp", "nightstand"],
        ),
        (
            "light.office_desk",
            "Office Desk Lamp",
            "light",
            Some("Office"),
            &["desk light"],
        ),
        (
            "light.porch_sconce",
            "Front Porch Light",
            "light",
            Some("Porch"),
            &["outside light"],
        ),
        (
            "climate.living_room",
            "Living Room Thermostat",
            "climate",
            Some("Living Room"),
            &["main thermostat", "hvac", "ac"],
        ),
        (
            "climate.bedroom",
            "Bedroom Thermostat",
            "climate",
            Some("Bedroom"),
            &["upstairs thermostat"],
        ),
        (
            "cover.garage_door",
            "Garage Door",
            "cover",
            Some("Garage"),
            &["main garage"],
        ),
        (
            "cover.living_room_blinds",
            "Living Room Blinds",
            "cover",
            Some("Living Room"),
            &["window shades"],
        ),
        (
            "lock.front_door",
            "Front Door Lock",
            "lock",
            Some("Entryway"),
            &["front lock"],
        ),
        (
            "switch.coffee_maker",
            "Coffee Maker",
            "switch",
            Some("Kitchen"),
            &["espresso machine"],
        ),
        (
            "fan.bedroom_ceiling",
            "Bedroom Ceiling Fan",
            "fan",
            Some("Bedroom"),
            &["bedroom fan"],
        ),
        (
            "media_player.living_room_tv",
            "Living Room TV",
            "media_player",
            Some("Living Room"),
            &["television"],
        ),
        (
            "sensor.outdoor_temp",
            "Outdoor Temperature",
            "sensor",
            Some("Porch"),
            &["outside temperature"],
        ),
    ];

    entries
        .iter()
        .map(|&(entity_id, name, domain, area, aliases)| EntitySummary {
            entity_id: entity_id.to_owned(),
            name: name.to_owned(),
            domain: domain.to_owned(),
            area: area.map(str::to_owned),
            aliases: aliases.iter().map(|s| (*s).to_owned()).collect(),
        })
        .collect()
}

/// Rich 6-tool compact enum-constrained smart-home demo catalog (`<= 12` enum items per field,
/// with Needle 3 `"triggers"` regexes and numeric bounds).
#[must_use]
pub fn demo_smart_home_tools() -> Vec<Value> {
    let default_areas = vec![
        "Kitchen".to_owned(),
        "Living Room".to_owned(),
        "Bedroom".to_owned(),
        "Office".to_owned(),
        "Garage".to_owned(),
        "Porch".to_owned(),
        "Entryway".to_owned(),
    ];
    build_compact_smart_home_tools(&default_areas)
}

#[allow(clippy::too_many_lines)]
fn build_compact_smart_home_tools(areas: &[String]) -> Vec<Value> {
    const WRITE_PREFIX: &str = r"^(?![\s\S]*\b(and|then|also)\b)(?![\s\S]*\?\s*$)(?!\s*(?:is|are|check|what|what's|whats|how)\b)";

    let area_names: Vec<&str> = if areas.is_empty() {
        vec!["Kitchen", "Living Room", "Bedroom", "Office", "Garage"]
    } else {
        areas.iter().take(12).map(String::as_str).collect()
    };
    let area_enum: Vec<Value> = area_names.iter().map(|a| json!(a)).collect();

    let mut state_targets: Vec<String> = vec![
        "garage door".to_owned(),
        "living room blinds".to_owned(),
        "front door lock".to_owned(),
        "thermostat".to_owned(),
        "weather".to_owned(),
    ];
    for area in &area_names {
        if state_targets.len() >= 12 {
            break;
        }
        let lower = area.trim().to_ascii_lowercase();
        if !lower.is_empty() && !state_targets.iter().any(|existing| existing == &lower) {
            state_targets.push(lower);
        }
    }
    let state_target_enum: Vec<Value> = state_targets.into_iter().map(Value::String).collect();

    vec![
        json!({
            "type": "function",
            "function": {
                "name": "set_lights",
                "description": "Turn lights on or off, or adjust brightness or color in an area or by light name.",
                "triggers": [
                    format!(r"{WRITE_PREFIX}[\s\S]*\b(lights?|lamps?|pendant|dim|brighten|brightness)\b")
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": { "type": "string", "enum": area_enum },
                        "name": { "type": "string", "maxLength": 40 },
                        "state": { "type": "string", "enum": ["on", "off"] },
                        "brightness": { "type": "integer", "minimum": 1, "maximum": 100 },
                        "color": {
                            "type": "string",
                            "enum": ["warm white", "cool white", "red", "blue", "green", "orange", "purple"]
                        }
                    },
                    "required": ["state"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_thermostat",
                "description": "Set thermostat target temperature or HVAC mode.",
                "triggers": [
                    format!(r"{WRITE_PREFIX}[\s\S]*\b(thermostat|temperature|degrees|heat|cool|hvac|ac)\b")
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "area": { "type": "string", "enum": area_enum },
                        "temperature": { "type": "integer", "minimum": 55, "maximum": 85 },
                        "mode": { "type": "string", "enum": ["heat", "cool", "auto", "off"] }
                    },
                    "required": ["temperature"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_cover",
                "description": "Open or close doors, blinds, shades, or the garage door.",
                "triggers": [
                    format!(r"{WRITE_PREFIX}[\s\S]*\b(open|close|stop|raise|lower)\b[\s\S]*\b(garage|blinds|shades|curtains|cover)\b")
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "enum": ["Garage Door", "Living Room Blinds"] },
                        "action": { "type": "string", "enum": ["open", "close"] }
                    },
                    "required": ["name", "action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_lock",
                "description": "Lock or unlock a smart door lock.",
                "triggers": [format!(r"{WRITE_PREFIX}[\s\S]*\b(lock|unlock|deadbolt)\b")],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": { "type": "string", "enum": ["Front Door Lock"] },
                        "action": { "type": "string", "enum": ["lock", "unlock"] }
                    },
                    "required": ["name", "action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "set_switch",
                "description": "Turn a switch, fan, or appliance on or off.",
                "triggers": [
                    format!(r"{WRITE_PREFIX}[\s\S]*\b(coffee|fan|switch|tv|television)\b")
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "name": {
                            "type": "string",
                            "enum": ["Coffee Maker", "Bedroom Ceiling Fan", "Living Room TV"]
                        },
                        "state": { "type": "string", "enum": ["on", "off"] }
                    },
                    "required": ["name", "state"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "get_state",
                "description": "Check current device status, temperature, lock state, or weather (e.g. 'is the garage door closed?'). Never use to control devices.",
                "triggers": [
                    r"^(?![\s\S]*\b(and|then|also)\b)\s*(?:is|are|check|what's|what is|whats|how)\b"
                ],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {
                            "type": "string",
                            "description": "The device, room, or weather to check.",
                            "enum": state_target_enum
                        }
                    },
                    "required": ["target"]
                }
            }
        }),
    ]
}

// ── Hardware Telemetry, Base64, & Small Utilities (Pure Rust, Zero FFI) ─────

/// Detects the active runtime CPU SIMD dispatch tier using baseline-safe runtime feature checks.
#[must_use]
pub fn detect_simd_tier() -> &'static str {
    #[cfg(target_arch = "x86_64")]
    {
        if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
        {
            return "AVX2+FMA";
        }
        if std::arch::is_x86_feature_detected!("sse4.1") {
            return "SSSE3/SSE4.1";
        }
        if std::arch::is_x86_feature_detected!("ssse3") {
            return "SSSE3";
        }
        "Scalar"
    }
    #[cfg(target_arch = "aarch64")]
    {
        if std::arch::is_aarch64_feature_detected!("dotprod") {
            return "ARM64 NEON+dotprod";
        }
        "ARM64 NEON"
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        "Scalar"
    }
}

/// Reads current process resident memory (RSS) in bytes using pure-Rust Linux `/proc/self/*`
/// (zero C FFI). Returns `0` on non-Linux hosts or if `/proc` is unavailable.
#[must_use]
pub fn read_process_rss_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(status) = std::fs::read_to_string("/proc/self/status")
            && let Some(bytes) = parse_proc_status_vmrss_bytes(&status)
        {
            return bytes;
        }
        if let Ok(statm) = std::fs::read_to_string("/proc/self/statm")
            && let Some(bytes) = parse_proc_statm_rss_bytes(&statm)
        {
            return bytes;
        }
        0
    }
    #[cfg(not(target_os = "linux"))]
    {
        0
    }
}

/// Parses `VmRSS: <kB>` from Linux `/proc/self/status` into bytes.
#[must_use]
pub fn parse_proc_status_vmrss_bytes(contents: &str) -> Option<u64> {
    for line in contents.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return kb.checked_mul(1024);
        }
    }
    None
}

/// Parses the 2nd field (resident pages) from Linux `/proc/self/statm` into bytes (4 KiB page fallback).
#[must_use]
pub fn parse_proc_statm_rss_bytes(contents: &str) -> Option<u64> {
    let resident_pages: u64 = contents.split_whitespace().nth(1)?.parse().ok()?;
    resident_pages.checked_mul(4096)
}

const B64_ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

/// Pure-Rust standard RFC 4648 Base64 encoder (zero extra dependencies).
#[must_use]
pub fn base64_encode(input: &[u8]) -> String {
    if input.is_empty() {
        return String::new();
    }
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = if chunk.len() > 1 {
            u32::from(chunk[1])
        } else {
            0
        };
        let b2 = if chunk.len() > 2 {
            u32::from(chunk[2])
        } else {
            0
        };
        let triple = (b0 << 16) | (b1 << 8) | b2;
        out.push(B64_ALPHABET[((triple >> 18) & 0x3F) as usize] as char);
        out.push(B64_ALPHABET[((triple >> 12) & 0x3F) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_ALPHABET[((triple >> 6) & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_ALPHABET[(triple & 0x3F) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Pure-Rust standard RFC 4648 Base64 decoder (ignores ASCII whitespace, validates padding).
pub fn base64_decode(input: &str) -> Result<Vec<u8>, String> {
    let mut cleaned = Vec::with_capacity(input.len());
    for &b in input.as_bytes() {
        if !b.is_ascii_whitespace() {
            cleaned.push(b);
        }
    }
    if cleaned.is_empty() {
        return Ok(Vec::new());
    }
    if cleaned.len() % 4 != 0 {
        return Err("invalid base64 length".to_owned());
    }

    let mut out = Vec::with_capacity((cleaned.len() / 4) * 3);
    for (idx, chunk) in cleaned.chunks_exact(4).enumerate() {
        let is_last = (idx + 1) * 4 == cleaned.len();
        let v0 = b64_val(chunk[0])?;
        let v1 = b64_val(chunk[1])?;
        let pad2 = chunk[2] == b'=';
        let pad3 = chunk[3] == b'=';

        if (pad2 || pad3) && !is_last {
            return Err("unexpected base64 padding before end of input".to_owned());
        }
        if pad2 && !pad3 {
            return Err("invalid base64 padding sequence".to_owned());
        }

        out.push((v0 << 2) | (v1 >> 4));
        if !pad2 {
            let v2 = b64_val(chunk[2])?;
            out.push((v1 << 4) | (v2 >> 2));
            if !pad3 {
                let v3 = b64_val(chunk[3])?;
                out.push((v2 << 6) | v3);
            }
        }
    }
    Ok(out)
}

fn b64_val(b: u8) -> Result<u8, String> {
    match b {
        b'A'..=b'Z' => Ok(b - b'A'),
        b'a'..=b'z' => Ok(b - b'a' + 26),
        b'0'..=b'9' => Ok(b - b'0' + 52),
        b'+' => Ok(62),
        b'/' => Ok(63),
        _ => Err(format!("invalid base64 byte: 0x{b:02X}")),
    }
}

fn decode_sandbox_pcm(encoded: &str) -> Result<Vec<u8>, String> {
    let raw = base64_decode(encoded)?;
    if raw.is_empty() {
        return Err("pcm16_base64 decoded to 0 bytes".to_owned());
    }
    if raw.len() > MAX_SANDBOX_PCM_BYTES {
        return Err(format!(
            "sandbox audio payload ({} bytes) exceeds limit ({MAX_SANDBOX_PCM_BYTES} bytes)",
            raw.len()
        ));
    }
    if raw.len() % 2 != 0 {
        return Err("PCM16LE audio byte length must be even".to_owned());
    }
    Ok(raw)
}

fn parse_optional_language(lang: Option<&str>) -> Result<Option<Language>, String> {
    match lang.map(str::trim).filter(|s| !s.is_empty()) {
        None | Some("auto") => Ok(None),
        Some(code) => code
            .parse::<Language>()
            .map(Some)
            .map_err(|_| format!("unsupported STT language code '{code}'")),
    }
}

fn unix_timestamp_ms() -> u64 {
    let millis = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis();
    u64::try_from(millis).unwrap_or(u64::MAX)
}

fn json_ok<T: Serialize>(value: &T) -> CustomHttpResponse {
    match serde_json::to_vec(value) {
        Ok(body) => CustomHttpResponse::json(200, "OK", body),
        Err(err) => {
            warn!(error = %err, "failed to serialize UI JSON response");
            json_error(500, "Internal Server Error", "failed to serialize response")
        }
    }
}

fn json_error(status: u16, reason: &'static str, message: &str) -> CustomHttpResponse {
    let body = serde_json::to_vec(&json!({ "error": message })).unwrap_or_default();
    CustomHttpResponse::json(status, reason, body)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn base64_roundtrip_and_errors() {
        for input in [
            b"".as_slice(),
            b"f",
            b"fo",
            b"foo",
            b"foob",
            b"fooba",
            b"foobar",
            &[0x00, 0xFF, 0x7F, 0x80, 0x55, 0xAA, 0x12],
        ] {
            let enc = base64_encode(input);
            let dec = base64_decode(&enc).expect("valid base64");
            assert_eq!(dec, input);
        }
        assert_eq!(base64_encode(b"foobar"), "Zm9vYmFy");
        assert_eq!(base64_decode("Zm9v\nYmFy").unwrap(), b"foobar");
        assert!(base64_decode("abc").is_err());
        assert!(base64_decode("ab=c").is_err());
        assert!(base64_decode("@@@@").is_err());
    }

    #[test]
    fn proc_rss_parsers() {
        let status = "Name:\tquickwah\nVmPeak:\t100000 kB\nVmRSS:\t45056 kB\nThreads:\t8\n";
        assert_eq!(parse_proc_status_vmrss_bytes(status), Some(45_056 * 1024));
        assert_eq!(
            parse_proc_statm_rss_bytes("12000 1024 500 10 0 800 0"),
            Some(1024 * 4096)
        );
    }

    #[test]
    fn adapt_stt_trace_transposes_mel_to_bin_major() {
        let raw = SttTurnTrace {
            transcript: "turn off kitchen lights".to_owned(),
            language: "en".to_owned(),
            active_layers: vec![0, 3, 5, 7],
            max_layers: 8,
            audio_duration_ms: 1500.0,
            is_silence: false,
            band_db_range: 32.0,
            mel_ms: 1.5,
            encoder_ms: 18.0,
            decoder_ms: 24.0,
            total_ms: 43.5,
            rtf: 0.029,
            waveform_peaks: vec![0.2, -0.5],
            mel_spectrogram: whistle_engine::MelSpectrogramTrace {
                frames: 3,
                raw_frames: 150,
                encoder_frames_80ms: 19,
                bins: 2,
                min_db: -4.0,
                max_db: 2.0,
                data: vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]],
            },
            beams: Vec::new(),
            keyword_hits: Vec::new(),
            partials: Vec::new(),
        };

        let adapted = adapt_stt_trace(&raw);
        assert_eq!(adapted.active_layers, 4);
        assert_eq!(adapted.raw_mel_frames, 150);
        assert_eq!(adapted.encoder_frames_80ms, 19);
        let mel = adapted.mel_spectrogram.expect("mel present");
        assert_eq!(mel.bins, 2);
        assert_eq!(mel.frames, 3);
        assert_eq!(mel.data, vec![vec![1.0, 3.0, 5.0], vec![2.0, 4.0, 6.0]]);
    }

    #[test]
    fn demo_catalog_obeys_enum_cap() {
        let entities = demo_smart_home_entities();
        assert_eq!(entities.len(), 16);
        let tools = demo_smart_home_tools();
        assert_eq!(tools.len(), 6);
        for tool in &tools {
            let props = tool["function"]["parameters"]["properties"]
                .as_object()
                .expect("properties object");
            for prop in props.values() {
                if let Some(arr) = prop.get("enum").and_then(Value::as_array) {
                    assert!(arr.len() <= 12, "enum exceeded 12 items: {arr:?}");
                }
            }
        }

        let get_state = tools
            .iter()
            .find(|t| t["function"]["name"] == "get_state")
            .expect("get_state tool present");
        let params = &get_state["function"]["parameters"];
        assert_eq!(params["required"], json!(["target"]));
        let props = params["properties"].as_object().expect("properties");
        assert_eq!(props.len(), 1);
        assert!(props.contains_key("target"));
        let targets: Vec<&str> = props["target"]["enum"]
            .as_array()
            .expect("target enum array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(targets.len() <= 12);
        assert!(targets.contains(&"garage door"));
        assert!(targets.contains(&"thermostat"));
        assert!(targets.contains(&"weather"));
        assert!(targets.contains(&"kitchen"));
    }

    #[test]
    fn demo_smart_home_sandbox_dry_run_real_model() {
        let model_path = [
            std::env::var("QUICKWAH_AGENT_TEST_MODEL")
                .ok()
                .map(std::path::PathBuf::from),
            Some(std::path::PathBuf::from("models/needle3.cact")),
            Some(std::path::PathBuf::from("../../models/needle3.cact")),
            Some(std::path::PathBuf::from(
                "/home/emerconn/workspace/gh/emerconn/quickwah/models/needle3.cact",
            )),
        ]
        .into_iter()
        .flatten()
        .find(|p| p.exists());

        let Some(path) = model_path else {
            return;
        };

        let model = Arc::new(
            needle_engine::NeedleModel::from_file(&path)
                .expect("load needle3.cact for sandbox test"),
        );
        let backend = Arc::new(quickwah_agent::NeedleBackend::new(model, 4));
        let agent = ConversationAgent::new(backend, quickwah_agent::AgentConfig::default());
        let tools = demo_smart_home_tools();
        let entities = demo_smart_home_entities();

        let state_trace = agent
            .run_sandbox_dry_run(
                "Is the garage door closed?",
                None,
                Some(&tools),
                Some(&entities),
            )
            .expect("sandbox dry run for garage door query");
        assert_eq!(state_trace.tool_calls.len(), 1, "trace: {state_trace:?}");
        assert_eq!(state_trace.tool_calls[0].name, "get_state");
        assert_eq!(
            state_trace.tool_calls[0].arguments,
            json!({"target": "garage door"})
        );
        assert!(
            state_trace.confidence.grounded,
            "expected grounded=true, notes={:?}",
            state_trace.confidence.notes
        );

        let thermo_trace = agent
            .run_sandbox_dry_run(
                "Set the living room thermostat to 71 degrees",
                None,
                Some(&tools),
                Some(&entities),
            )
            .expect("sandbox dry run for thermostat command");
        assert_eq!(thermo_trace.tool_calls.len(), 1, "trace: {thermo_trace:?}");
        assert_eq!(thermo_trace.tool_calls[0].name, "set_thermostat");
        assert_eq!(
            thermo_trace.tool_calls[0].arguments["temperature"],
            json!(71)
        );
        assert!(
            thermo_trace.tool_calls[0].arguments.get("mode").is_none(),
            "unspoken optional mode should not be emitted: {:?}",
            thermo_trace.tool_calls[0].arguments
        );
    }

    #[test]
    fn ring_buffer_caps_at_max_and_orders_newest_first() {
        let bus = UiEventBus::new();
        for i in 0..(MAX_TURN_HISTORY + 5) {
            bus.push_turn(PipelineTurnRecord {
                id: bus.next_turn_id(),
                timestamp_ms: i as u64,
                source: "live",
                label: format!("turn {i}"),
                total_ms: 10.0,
                audio_in_ms: None,
                rtf: None,
                stt: None,
                agent: None,
                tts: None,
                wav_base64: None,
            });
        }
        let turns = bus.snapshot_turns();
        assert_eq!(turns.len(), MAX_TURN_HISTORY);
        assert_eq!(turns[0].label, format!("turn {}", MAX_TURN_HISTORY + 4));

        bus.clear_turns();
        assert_eq!(bus.snapshot_turns().len(), 0);
    }
}
