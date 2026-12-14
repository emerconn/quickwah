//! Wyoming Protocol framing, PCM audio normalization/resampling, and TCP server loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use arc_swap::ArcSwap;
use serde_json::{Map, Value};
use tokio::io::{AsyncWrite, BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc, watch};
use tracing::{debug, info, warn};
use whistle_engine::{
    InferenceWorkspace, KeywordAutomaton, Language, MAX_DECODER_LAYERS, StreamConfig, StreamDelta,
    StreamSession, SttPartialUpdate, SttTurnTrace, TranscribeOptions, Transcript, WhistleError,
    WhistleModel,
};
use wyoming::{AsrModel, AsrProgram, Attribution, Info};
pub use wyoming::{
    AudioFormat, WyomingEvent, WyomingEventHeader, parse_wyoming_uri, read_event, read_event_into,
    write_event,
};

/// Target audio sample rate expected by Cactus Whistle (16 kHz).
pub const TARGET_SAMPLE_RATE: u32 = 16_000;

/// Maximum buffered audio duration per utterance (60 seconds) to prevent OOM.
pub const MAX_AUDIO_SECONDS: u64 = 60;

/// Hard upper bound on raw PCM bytes buffered for a single utterance (64 MiB).
pub const MAX_AUDIO_BUFFER_BYTES: usize = 64 * 1024 * 1024;

/// Minimum normalized audio length (100 ms at 16 kHz = 1,600 samples).
/// Shorter clips return an empty transcript without invoking the model.
pub const MIN_AUDIO_SAMPLES: usize = 1_600;

/// Builds the Wyoming `info` response event advertising the Cactus Whistle ASR service.
#[must_use]
pub fn build_info_event(supports_transcript_streaming: bool) -> WyomingEvent {
    let languages: Vec<String> = Language::ALL
        .iter()
        .map(|lang| lang.code().to_owned())
        .collect();
    let version = env!("CARGO_PKG_VERSION").to_owned();
    let attribution = Attribution {
        name: "Cactus Compute".to_owned(),
        url: "https://huggingface.co/Cactus-Compute/whistle".to_owned(),
    };

    let info = Info {
        asr: vec![AsrProgram {
            name: "quickwah-stt".to_owned(),
            description: "Cactus Whistle pure-Rust speech-to-text".to_owned(),
            attribution: attribution.clone(),
            installed: true,
            version: Some(version.clone()),
            models: vec![AsrModel {
                name: "whistle".to_owned(),
                description: "Cactus Whistle multilingual ASR (whistle.cact)".to_owned(),
                attribution,
                installed: true,
                languages,
                version: Some(version),
            }],
            supports_transcript_streaming,
        }],
        tts: Vec::new(),
    };

    info.to_event()
}

fn insert_optional_metadata(
    data: &mut Map<String, Value>,
    language: Option<&str>,
    context: Option<&Value>,
) {
    if let Some(lang) = language.filter(|s| !s.is_empty()) {
        data.insert("language".to_owned(), Value::String(lang.to_owned()));
    }
    if let Some(ctx) = context.filter(|v| !v.is_null()) {
        data.insert("context".to_owned(), ctx.clone());
    }
}

/// Builds a Wyoming `transcript-start` streaming event.
///
/// Omits empty `data` cleanly when neither `language` nor `context` is present.
#[must_use]
pub fn build_transcript_start_event(
    language: Option<&str>,
    context: Option<&Value>,
) -> WyomingEvent {
    let mut data = Map::new();
    insert_optional_metadata(&mut data, language, context);
    WyomingEvent::with_data("transcript-start", data)
}

/// Builds a Wyoming `transcript-chunk` streaming event carrying cumulative confirmed text.
#[must_use]
pub fn build_transcript_chunk_event(
    text: &str,
    language: Option<&str>,
    context: Option<&Value>,
) -> WyomingEvent {
    let mut data = Map::with_capacity(3);
    data.insert("text".to_owned(), Value::String(text.to_owned()));
    insert_optional_metadata(&mut data, language, context);
    WyomingEvent::with_data("transcript-chunk", data)
}

/// Builds a Wyoming `transcript` response event with final authoritative text.
#[must_use]
pub fn build_transcript_event(
    text: &str,
    language: Option<&str>,
    context: Option<&Value>,
) -> WyomingEvent {
    let mut data = Map::with_capacity(3);
    data.insert("text".to_owned(), Value::String(text.to_owned()));
    insert_optional_metadata(&mut data, language, context);
    WyomingEvent::with_data("transcript", data)
}

/// Builds a Wyoming `transcript-stop` streaming event with empty `data`.
#[must_use]
pub fn build_transcript_stop_event() -> WyomingEvent {
    WyomingEvent::new("transcript-stop")
}

/// Normalizes raw little-endian PCM bytes (`i16` or `i32`, mono or multi-channel,
/// any sample rate) into 16 kHz mono `f32` samples in `[-1.0, 1.0]`.
///
/// Uses a single-pass fast path with no intermediate buffers when the input is
/// already 16 kHz, 16-bit (`width == 2`), mono (`channels == 1`).
pub fn normalize_pcm(raw: &[u8], rate: u32, width: u16, channels: u16) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    normalize_pcm_into(raw, rate, width, channels, &mut out)?;
    Ok(out)
}

/// Normalizes raw little-endian PCM bytes (`i16` or `i32`, mono or multi-channel,
/// any sample rate) into 16 kHz mono `f32` samples in `[-1.0, 1.0]` and appends
/// them directly into `dst`, returning the number of samples appended.
///
/// Uses a single-pass fast path with no intermediate buffers when the input is
/// already 16 kHz, 16-bit (`width == 2`), mono (`channels == 1`).
pub fn normalize_pcm_into(
    raw: &[u8],
    rate: u32,
    width: u16,
    channels: u16,
    dst: &mut Vec<f32>,
) -> Result<usize> {
    let (written, _truncated) =
        normalize_pcm_into_capped(raw, rate, width, channels, dst, usize::MAX)?;
    Ok(written)
}

/// Normalizes raw PCM bytes and appends up to `max_samples` normalized 16 kHz
/// mono `f32` samples directly into `dst`.
///
/// Returns `(written, truncated)` where `truncated` is `true` if the decoded
/// chunk contained more than `max_samples` output samples.
fn normalize_pcm_into_capped(
    raw: &[u8],
    rate: u32,
    width: u16,
    channels: u16,
    dst: &mut Vec<f32>,
    max_samples: usize,
) -> Result<(usize, bool)> {
    if rate == 0 {
        bail!("audio sample rate must be greater than 0");
    }
    if channels == 0 {
        bail!("audio channel count must be at least 1");
    }
    if width != 2 && width != 4 {
        bail!("unsupported PCM sample width {width}: expected 2 (i16) or 4 (i32)");
    }

    let frame_bytes = usize::from(width) * usize::from(channels);
    let num_frames = raw.len() / frame_bytes;
    if num_frames == 0 {
        return Ok((0, false));
    }

    // Fast path: 16 kHz, 16-bit signed LE, mono -> SIMD bulk append, zero intermediate allocation.
    if rate == TARGET_SAMPLE_RATE && width == 2 && channels == 1 {
        let take = num_frames.min(max_samples);
        let truncated = take < num_frames;
        whistle_engine::audio::extend_pcm_i16_le_bytes_as_f32(&raw[..take * 2], dst);
        return Ok((take, truncated));
    }

    // General path at 16 kHz: decode & downmix directly into `dst` without intermediate Vec.
    if rate == TARGET_SAMPLE_RATE {
        let take = num_frames.min(max_samples);
        let truncated = take < num_frames;
        let usable = &raw[..take * frame_bytes];
        dst.reserve(take);
        decode_to_mono_into(usable, width, channels, frame_bytes, dst);
        return Ok((take, truncated));
    }

    // Resampling path: decode & downmix to temporary mono buffer, then resample directly into `dst`.
    let mut mono = Vec::with_capacity(num_frames);
    let usable = &raw[..num_frames * frame_bytes];
    decode_to_mono_into(usable, width, channels, frame_bytes, &mut mono);

    Ok(resample_linear_into(
        &mono,
        rate,
        TARGET_SAMPLE_RATE,
        dst,
        max_samples,
    ))
}

fn decode_to_mono_into(
    usable: &[u8],
    width: u16,
    channels: u16,
    frame_bytes: usize,
    dst: &mut Vec<f32>,
) {
    let inv_channels = 1.0_f32 / f32::from(channels);
    match width {
        2 => {
            for frame in usable.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for sample_bytes in frame.chunks_exact(2) {
                    let s = i16::from_le_bytes([sample_bytes[0], sample_bytes[1]]);
                    sum += f32::from(s) / 32_768.0;
                }
                dst.push(sum * inv_channels);
            }
        }
        4 => {
            for frame in usable.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f64;
                for sample_bytes in frame.chunks_exact(4) {
                    let s = i32::from_le_bytes([
                        sample_bytes[0],
                        sample_bytes[1],
                        sample_bytes[2],
                        sample_bytes[3],
                    ]);
                    sum += f64::from(s) / 2_147_483_648.0;
                }
                dst.push((sum * f64::from(inv_channels)) as f32);
            }
        }
        _ => unreachable!("width already validated to be 2 or 4"),
    }
}

fn resample_linear_into(
    input: &[f32],
    src_rate: u32,
    dst_rate: u32,
    dst: &mut Vec<f32>,
    max_samples: usize,
) -> (usize, bool) {
    if input.is_empty() {
        return (0, false);
    }
    if src_rate == dst_rate {
        let take = input.len().min(max_samples);
        dst.extend_from_slice(&input[..take]);
        return (take, take < input.len());
    }

    let out_len = ((input.len() as u128 * u128::from(dst_rate)) / u128::from(src_rate)) as usize;
    if out_len == 0 {
        return (0, false);
    }

    let take = out_len.min(max_samples);
    let truncated = take < out_len;
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let last_idx = input.len() - 1;
    dst.reserve(take);

    for i in 0..take {
        let src_pos = (i as f64) * ratio;
        let idx0 = (src_pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (src_pos - (idx0 as f64)) as f32;
        let sample = input[idx0] + (input[idx1] - input[idx0]) * frac;
        dst.push(sample);
    }

    (take, truncated)
}

/// Optional zero-overhead-when-absent observer for live Wyoming STT sessions.
///
/// Standalone `quickwah-stt` leaves [`ServerState::trace_observer`] set to `None`,
/// incurring zero extra allocations or trace capture. The all-in-one `quickwah` binary
/// attaches an observer backed by its UI capture toggle and live SSE subscriber count.
pub trait SttTraceObserver: Send + Sync + 'static {
    /// Returns `true` when detailed X-ray tracing (waveform peaks, log-mel spectrogram,
    /// final beam hypotheses, and keyword hits) should be captured for the active turn.
    ///
    /// When `false`, live STT executes the standard zero-overhead inference path and
    /// emits only a lightweight summary trace without tensor buffers.
    fn should_capture_detailed(&self) -> bool {
        true
    }

    /// Called when a live streaming session produces a new partial transcript update.
    fn on_partial(&self, _partial: SttPartialUpdate) {}

    /// Called after a live Wyoming utterance completes and its response has been written.
    fn on_turn_complete(&self, trace: SttTurnTrace);
}

/// Active streaming transcription session for a single utterance.
pub trait StreamingSession: Send + 'static {
    /// Pushes 16 kHz mono `f32` PCM samples and runs any due interim decode passes,
    /// cooperatively aborting with [`WhistleError::Cancelled`] if `cancel` is set,
    /// or promoting directly to a full-quality final decode if `upgrade_to_final` is set.
    fn push_pcm_f32(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
        upgrade_to_final: &AtomicBool,
    ) -> std::result::Result<Vec<StreamDelta>, WhistleError>;

    /// Appends 16 kHz mono `f32` PCM samples into the session buffer without
    /// triggering an interim decode pass (used to flush tail audio before `finish`).
    fn buffer_pcm_f32(&mut self, samples: &[f32]);

    /// Returns `true` when the session already holds a full-quality final pass
    /// covering all buffered audio (e.g. after an in-flight interim pass was
    /// upgraded to final), so [`Self::finish`] can return immediately without
    /// running additional inference.
    fn is_final_ready(&self) -> bool {
        false
    }

    /// Returns the cumulative confirmed transcript so far.
    fn confirmed_text(&self) -> &str;

    /// Returns the detected or forced language, if known.
    fn language(&self) -> Option<Language>;

    /// Finalizes the utterance, decoding any remaining tail audio.
    fn finish(self: Box<Self>) -> std::result::Result<Transcript, WhistleError>;

    /// Finalizes the utterance while capturing an opt-in [`SttTurnTrace`].
    ///
    /// Production sessions backed by [`StreamSession`] override this to capture full
    /// waveform, mel-spectrogram, beam, and keyword traces.
    fn finish_traced(
        self: Box<Self>,
    ) -> std::result::Result<(Transcript, SttTurnTrace), WhistleError> {
        let started = Instant::now();
        let transcript = self.finish()?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let trace =
            SttTurnTrace::minimal_from_transcript(&[], &transcript, MAX_DECODER_LAYERS, total_ms);
        Ok((transcript, trace))
    }
}

/// Abstraction over speech-to-text inference so the Wyoming server can be
/// tested with a mock runner without loading model weights.
pub trait Transcriber: Send + Sync + 'static {
    /// Runs synchronous batch transcription on 16 kHz mono `f32` PCM audio.
    fn transcribe(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> std::result::Result<Transcript, WhistleError>;

    /// Runs synchronous batch transcription while capturing an opt-in [`SttTurnTrace`].
    fn transcribe_traced(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> std::result::Result<(Transcript, SttTurnTrace), WhistleError> {
        let started = Instant::now();
        let transcript = self.transcribe(pcm_16k_f32, opts)?;
        let total_ms = started.elapsed().as_secs_f64() * 1000.0;
        let trace =
            SttTurnTrace::minimal_from_transcript(pcm_16k_f32, &transcript, opts.layers, total_ms);
        Ok((transcript, trace))
    }

    /// Starts a streaming transcription session for a single utterance.
    fn start_stream(
        &self,
        opts: TranscribeOptions,
        config: StreamConfig,
    ) -> std::result::Result<Box<dyn StreamingSession>, WhistleError>;
}

/// Production [`Transcriber`] backed by [`WhistleModel`] with a pre-allocated
/// pool of reusable [`InferenceWorkspace`] instances (one per concurrency slot).
pub struct WhistleTranscriber {
    model: Arc<WhistleModel>,
    workspaces: Arc<Mutex<Vec<InferenceWorkspace>>>,
}

impl WhistleTranscriber {
    /// Creates a new transcriber with `pool_size` pre-allocated inference workspaces.
    #[must_use]
    pub fn new(model: Arc<WhistleModel>, pool_size: usize) -> Self {
        let count = pool_size.max(1);
        let mut workspaces = Vec::with_capacity(count);
        for _ in 0..count {
            workspaces.push(model.new_workspace());
        }
        Self {
            model,
            workspaces: Arc::new(Mutex::new(workspaces)),
        }
    }

    /// Returns the underlying loaded [`WhistleModel`] (e.g. for `.cact` introspection).
    #[must_use]
    pub const fn model(&self) -> &Arc<WhistleModel> {
        &self.model
    }

    /// Runs synchronous transcription using a pooled workspace while capturing a full
    /// [`SttTurnTrace`] for X-ray visualization or dry-run sandbox requests.
    pub fn transcribe_traced(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> std::result::Result<(Transcript, SttTurnTrace), WhistleError> {
        let ws = self.take_workspace();
        let mut ws_guard = WorkspaceGuard {
            pool: &self.workspaces,
            workspace: Some(ws),
        };

        let ws_ref = ws_guard
            .workspace
            .as_mut()
            .expect("workspace is always present until Drop");
        self.model
            .transcribe_pcm_with_trace(pcm_16k_f32, opts, ws_ref)
    }

    fn take_workspace(&self) -> InferenceWorkspace {
        let mut guard = self
            .workspaces
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.pop().unwrap_or_else(|| self.model.new_workspace())
    }
}

struct WorkspaceGuard<'a> {
    pool: &'a Mutex<Vec<InferenceWorkspace>>,
    workspace: Option<InferenceWorkspace>,
}

impl Drop for WorkspaceGuard<'_> {
    fn drop(&mut self) {
        if let Some(ws) = self.workspace.take() {
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(ws);
        }
    }
}

struct WhistleStreamSession {
    session: Option<StreamSession>,
    pool: Arc<Mutex<Vec<InferenceWorkspace>>>,
}

impl Drop for WhistleStreamSession {
    fn drop(&mut self) {
        if let Some(session) = self.session.take() {
            let ws = session.into_workspace();
            let mut guard = self
                .pool
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.push(ws);
        }
    }
}

impl StreamingSession for WhistleStreamSession {
    fn push_pcm_f32(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
        upgrade_to_final: &AtomicBool,
    ) -> std::result::Result<Vec<StreamDelta>, WhistleError> {
        self.session
            .as_mut()
            .expect("stream session is always present until finish or drop")
            .push_pcm_f32_with_signals(samples, cancel, upgrade_to_final)
    }

    fn buffer_pcm_f32(&mut self, samples: &[f32]) {
        self.session
            .as_mut()
            .expect("stream session is always present until finish or drop")
            .buffer_pcm_f32(samples);
    }

    fn is_final_ready(&self) -> bool {
        self.session
            .as_ref()
            .expect("stream session is always present until finish or drop")
            .is_final_ready()
    }

    fn confirmed_text(&self) -> &str {
        self.session
            .as_ref()
            .expect("stream session is always present until finish or drop")
            .confirmed_text()
    }

    fn language(&self) -> Option<Language> {
        self.session
            .as_ref()
            .expect("stream session is always present until finish or drop")
            .language()
    }

    fn finish(mut self: Box<Self>) -> std::result::Result<Transcript, WhistleError> {
        let session = self
            .session
            .take()
            .expect("stream session is always present until finish or drop");
        let (transcript, ws) = session.finish_with_workspace()?;
        let mut guard = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(ws);
        Ok(transcript)
    }

    fn finish_traced(
        mut self: Box<Self>,
    ) -> std::result::Result<(Transcript, SttTurnTrace), WhistleError> {
        let session = self
            .session
            .take()
            .expect("stream session is always present until finish or drop");
        let (transcript, trace, ws) = session.finish_with_workspace_traced()?;
        let mut guard = self
            .pool
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.push(ws);
        Ok((transcript, trace))
    }
}

impl Transcriber for WhistleTranscriber {
    fn transcribe(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> std::result::Result<Transcript, WhistleError> {
        let ws = self.take_workspace();
        let mut ws_guard = WorkspaceGuard {
            pool: &self.workspaces,
            workspace: Some(ws),
        };

        let ws_ref = ws_guard
            .workspace
            .as_mut()
            .expect("workspace is always present until Drop");
        self.model.transcribe(pcm_16k_f32, opts, ws_ref)
    }

    fn transcribe_traced(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
    ) -> std::result::Result<(Transcript, SttTurnTrace), WhistleError> {
        Self::transcribe_traced(self, pcm_16k_f32, opts)
    }

    fn start_stream(
        &self,
        opts: TranscribeOptions,
        config: StreamConfig,
    ) -> std::result::Result<Box<dyn StreamingSession>, WhistleError> {
        let ws = self.take_workspace();
        let session = StreamSession::new(Arc::clone(&self.model), opts, config, ws)?;
        Ok(Box::new(WhistleStreamSession {
            session: Some(session),
            pool: Arc::clone(&self.workspaces),
        }))
    }
}

/// Streaming configuration for the Wyoming TCP server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ServerStreamConfig {
    /// Whether Wyoming transcript streaming is enabled (`true` by default).
    pub enabled: bool,
    /// Engine streaming configuration (cadence, window size, overlap).
    pub engine: StreamConfig,
}

impl Default for ServerStreamConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            engine: StreamConfig::default(),
        }
    }
}

/// Shared state for the Wyoming TCP server.
pub struct ServerState<T: Transcriber> {
    /// Speech-to-text backend.
    pub transcriber: Arc<T>,
    /// Optional default language when a request does not specify one.
    pub default_language: Option<Language>,
    /// Decoder layer count (`2..=8`).
    pub layers: usize,
    /// Hot-swappable compiled keyword-biasing automaton.
    pub keywords: Arc<ArcSwap<KeywordAutomaton>>,
    /// Bounded concurrency semaphore protecting CPU inference slots.
    pub semaphore: Arc<Semaphore>,
    /// Transcript streaming settings.
    pub streaming: ServerStreamConfig,
    /// Optional live STT X-ray trace observer (`None` for standalone `quickwah-stt`).
    pub trace_observer: Option<Arc<dyn SttTraceObserver>>,
}

impl<T: Transcriber> ServerState<T> {
    /// Creates a new shared server state with bounded inference concurrency
    /// and streaming enabled with default settings.
    #[must_use]
    pub fn new(
        transcriber: Arc<T>,
        default_language: Option<Language>,
        layers: usize,
        keywords: Arc<ArcSwap<KeywordAutomaton>>,
        max_concurrent: usize,
    ) -> Self {
        Self {
            transcriber,
            default_language,
            layers,
            keywords,
            semaphore: Arc::new(Semaphore::new(max_concurrent.max(1))),
            streaming: ServerStreamConfig::default(),
            trace_observer: None,
        }
    }

    /// Overrides the server's streaming configuration.
    #[must_use]
    pub const fn with_streaming(mut self, streaming: ServerStreamConfig) -> Self {
        self.streaming = streaming;
        self
    }

    /// Attaches an optional live STT trace observer.
    #[must_use]
    pub fn with_trace_observer(mut self, observer: Arc<dyn SttTraceObserver>) -> Self {
        self.trace_observer = Some(observer);
        self
    }

    fn build_transcribe_options(&self, effective_language: Option<Language>) -> TranscribeOptions {
        let keywords_snapshot = self.keywords.load_full();
        let keywords = (!keywords_snapshot.is_empty()).then_some(keywords_snapshot);
        TranscribeOptions {
            language: effective_language,
            layers: self.layers,
            keywords,
        }
    }
}

/// Runs the Wyoming TCP accept loop until `shutdown` signals `true`.
pub async fn run_server<T: Transcriber>(
    listener: TcpListener,
    state: Arc<ServerState<T>>,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    wyoming::run_tcp_server(listener, shutdown, move |stream, _peer| {
        handle_connection(stream, Arc::clone(&state))
    })
    .await
}

/// Maximum number of normalized 16 kHz samples buffered in `pending_pcm` while
/// an interim streaming pass is in flight (60 s safety cap).
const MAX_STREAM_PENDING_SAMPLES: usize =
    (MAX_AUDIO_SECONDS as usize) * (TARGET_SAMPLE_RATE as usize);

type InterimOutput = (
    Box<dyn StreamingSession>,
    std::result::Result<Vec<StreamDelta>, WhistleError>,
);
type InterimTask = tokio::task::JoinHandle<InterimOutput>;

/// Target maximum CPU duty cycle divisor for interim streaming passes (`1/4` = 25%).
///
/// When a completed interim pass takes longer than 25% of `step_interval_ms`, the next
/// interim interval is stretched to `pass_ms * 4` (capped at [`MAX_ADAPTIVE_STEP_MULTIPLIER`]
/// times `step_interval_ms`) to preserve CPU turbo headroom on low-power CPUs.
const INTERIM_DUTY_CYCLE_DIVISOR: u64 = 4;

/// Maximum stretch multiplier applied to `step_interval_ms` by adaptive cadence.
const MAX_ADAPTIVE_STEP_MULTIPLIER: u64 = 4;

/// Computes the effective interim step interval in milliseconds, stretching beyond
/// `base_step_ms` when the previous interim pass exceeded 25% of `base_step_ms`.
#[must_use]
const fn adaptive_step_interval_ms(base_step_ms: u64, last_pass_ms: Option<u64>) -> u64 {
    let Some(pass_ms) = last_pass_ms else {
        return base_step_ms;
    };
    let stretched = pass_ms.saturating_mul(INTERIM_DUTY_CYCLE_DIVISOR);
    let max_step = base_step_ms.saturating_mul(MAX_ADAPTIVE_STEP_MULTIPLIER);
    if stretched <= base_step_ms {
        base_step_ms
    } else if stretched >= max_step {
        max_step
    } else {
        stretched
    }
}

/// Returns `true` when both buffered audio length and real wall-clock elapsed time
/// satisfy the streaming cadence thresholds, preventing wasted interim passes on
/// fast bursts of pre-recorded or buffered audio.
fn interim_pass_due(
    pending_samples: usize,
    has_run_pass: bool,
    audio_started_at: Instant,
    last_interim_started_at: Option<Instant>,
    now: Instant,
    config: &StreamConfig,
    effective_step_interval_ms: u64,
) -> bool {
    let threshold_ms = if has_run_pass {
        effective_step_interval_ms
    } else {
        config.min_audio_ms
    };
    let threshold_samples = ((threshold_ms * u64::from(TARGET_SAMPLE_RATE)) / 1000) as usize;
    if pending_samples < threshold_samples {
        return false;
    }

    let min_audio = Duration::from_millis(config.min_audio_ms);
    if now.saturating_duration_since(audio_started_at) < min_audio {
        return false;
    }

    if let Some(last_started) = last_interim_started_at {
        let step_interval = Duration::from_millis(effective_step_interval_ms);
        if now.saturating_duration_since(last_started) < step_interval {
            return false;
        }
    }

    true
}

struct ActiveStream {
    session: Option<Box<dyn StreamingSession>>,
    in_flight: Option<InterimTask>,
    interim_cancel: Arc<AtomicBool>,
    interim_upgrade: Arc<AtomicBool>,
    pending_pcm: Vec<f32>,
    remainder_bytes: Vec<u8>,
    total_samples: usize,
    audio_started_at: Instant,
    last_interim_started_at: Option<Instant>,
    last_interim_pass_ms: Option<u64>,
    has_run_pass: bool,
    started_emitted: bool,
    last_emitted_text: String,
    last_observed_partial: String,
    partials: Vec<SttPartialUpdate>,
    language: Option<Language>,
    context: Option<Value>,
    truncated_warned: bool,
}

impl ActiveStream {
    fn start<T: Transcriber>(
        state: &ServerState<T>,
        effective_language: Option<Language>,
        context: Option<Value>,
    ) -> Self {
        let opts = state.build_transcribe_options(effective_language);
        let session = match state.transcriber.start_stream(opts, state.streaming.engine) {
            Ok(session) => Some(session),
            Err(err) => {
                warn!(error = %err, "failed to initialize streaming session");
                None
            }
        };

        Self {
            session,
            in_flight: None,
            interim_cancel: Arc::new(AtomicBool::new(false)),
            interim_upgrade: Arc::new(AtomicBool::new(false)),
            pending_pcm: Vec::new(),
            remainder_bytes: Vec::new(),
            total_samples: 0,
            audio_started_at: Instant::now(),
            last_interim_started_at: None,
            last_interim_pass_ms: None,
            has_run_pass: false,
            started_emitted: false,
            last_emitted_text: String::new(),
            last_observed_partial: String::new(),
            partials: Vec::new(),
            language: effective_language,
            context,
            truncated_warned: false,
        }
    }

    fn ingest_chunk(&mut self, payload: &[u8], fmt: AudioFormat) {
        if payload.is_empty() {
            return;
        }
        if fmt.rate == 0 || fmt.channels == 0 || (fmt.width != 2 && fmt.width != 4) {
            warn!(
                rate = fmt.rate,
                width = fmt.width,
                channels = fmt.channels,
                "ignoring streaming audio-chunk with unsupported PCM format"
            );
            return;
        }

        let remaining = MAX_STREAM_PENDING_SAMPLES.saturating_sub(self.pending_pcm.len());
        if remaining == 0 {
            if !self.truncated_warned {
                warn!(
                    max_samples = MAX_STREAM_PENDING_SAMPLES,
                    "streaming pending buffer reached cap; dropping excess audio"
                );
                self.truncated_warned = true;
            }
            return;
        }

        let frame_bytes = usize::from(fmt.width) * usize::from(fmt.channels);
        let normalized = if self.remainder_bytes.is_empty() && payload.len() % frame_bytes == 0 {
            normalize_pcm_into_capped(
                payload,
                fmt.rate,
                fmt.width,
                fmt.channels,
                &mut self.pending_pcm,
                remaining,
            )
        } else {
            self.remainder_bytes.extend_from_slice(payload);
            let usable_len = (self.remainder_bytes.len() / frame_bytes) * frame_bytes;
            if usable_len == 0 {
                return;
            }
            let res = normalize_pcm_into_capped(
                &self.remainder_bytes[..usable_len],
                fmt.rate,
                fmt.width,
                fmt.channels,
                &mut self.pending_pcm,
                remaining,
            );
            self.remainder_bytes.drain(..usable_len);
            res
        };

        let (written, truncated) = match normalized {
            Ok(res) => res,
            Err(err) => {
                warn!(error = %err, "failed to normalize streaming PCM chunk");
                return;
            }
        };

        self.total_samples = self.total_samples.saturating_add(written);
        if truncated && !self.truncated_warned {
            warn!(
                max_samples = MAX_STREAM_PENDING_SAMPLES,
                "streaming pending buffer reached cap; truncating chunk"
            );
            self.truncated_warned = true;
        }
    }

    fn maybe_spawn_interim<T: Transcriber>(&mut self, state: &ServerState<T>) {
        if self.in_flight.is_some() || self.session.is_none() {
            return;
        }

        let now = Instant::now();
        let effective_step_ms = adaptive_step_interval_ms(
            state.streaming.engine.step_interval_ms,
            self.last_interim_pass_ms,
        );
        if !interim_pass_due(
            self.pending_pcm.len(),
            self.has_run_pass,
            self.audio_started_at,
            self.last_interim_started_at,
            now,
            &state.streaming.engine,
            effective_step_ms,
        ) {
            return;
        }

        let Ok(permit) = state.semaphore.clone().try_acquire_owned() else {
            debug!(
                pending_samples = self.pending_pcm.len(),
                "skipping interim streaming pass because inference slot is busy"
            );
            return;
        };

        if effective_step_ms > state.streaming.engine.step_interval_ms {
            debug!(
                base_step_ms = state.streaming.engine.step_interval_ms,
                effective_step_ms,
                last_pass_ms = ?self.last_interim_pass_ms,
                "spawning interim streaming pass with adaptive cadence"
            );
        }

        let mut session = self
            .session
            .take()
            .expect("session checked to be Some before taking");
        let chunk = std::mem::take(&mut self.pending_pcm);
        self.interim_cancel.store(false, Ordering::Relaxed);
        self.interim_upgrade.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.interim_cancel);
        let upgrade = Arc::clone(&self.interim_upgrade);
        self.has_run_pass = true;
        self.last_interim_started_at = Some(now);

        self.in_flight = Some(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let res = session.push_pcm_f32(&chunk, &cancel, &upgrade);
            (session, res)
        }));
    }

    async fn handle_interim_result<W: AsyncWrite + Unpin>(
        &mut self,
        result: std::result::Result<InterimOutput, tokio::task::JoinError>,
        observer: Option<&Arc<dyn SttTraceObserver>>,
        writer: &mut W,
    ) -> Result<()> {
        self.in_flight = None;

        let (session, push_res) = match result {
            Ok(pair) => pair,
            Err(err) => {
                warn!(error = %err, "interim streaming task panicked");
                return Ok(());
            }
        };

        if let Some(lang) = session.language() {
            self.language = Some(lang);
        }
        self.session = Some(session);

        let deltas = match push_res {
            Ok(deltas) => {
                let pass_ms = deltas
                    .iter()
                    .fold(0u64, |acc, delta| acc.saturating_add(delta.pass_ms));
                self.last_interim_pass_ms = Some(pass_ms);
                deltas
            }
            Err(WhistleError::Cancelled) => {
                debug!("interim streaming pass cancelled");
                return Ok(());
            }
            Err(err) => {
                warn!(error = %err, "interim streaming pass failed");
                return Ok(());
            }
        };

        for delta in deltas {
            if let Some(lang) = delta.language {
                self.language = Some(lang);
            }
            if let Some(obs) = observer {
                let partial_text = delta.full_text();
                if !partial_text.is_empty() && partial_text != self.last_observed_partial {
                    let update = SttPartialUpdate {
                        text: partial_text.clone(),
                        at_ms: self.audio_started_at.elapsed().as_millis() as u64,
                    };
                    self.partials.push(update.clone());
                    obs.on_partial(update);
                    self.last_observed_partial = partial_text;
                }
            }
            if delta.confirmed_text.is_empty() || delta.confirmed_text == self.last_emitted_text {
                continue;
            }
            let lang_code = self.language.map(Language::code);
            if !self.started_emitted {
                write_event(
                    writer,
                    &build_transcript_start_event(lang_code, self.context.as_ref()),
                )
                .await?;
                self.started_emitted = true;
            }
            write_event(
                writer,
                &build_transcript_chunk_event(
                    &delta.confirmed_text,
                    lang_code,
                    self.context.as_ref(),
                ),
            )
            .await?;
            self.last_emitted_text = delta.confirmed_text;
        }

        Ok(())
    }

    async fn settle_in_flight(&mut self) {
        if let Some(handle) = self.in_flight.take() {
            if self.pending_pcm.is_empty() {
                debug!("upgrading in-flight interim streaming pass to final on audio-stop");
                self.interim_upgrade.store(true, Ordering::Relaxed);
            } else {
                self.interim_cancel.store(true, Ordering::Relaxed);
            }
            match handle.await {
                Ok((session, push_res)) => {
                    match push_res {
                        Ok(deltas) => {
                            for delta in deltas {
                                if let Some(lang) = delta.language {
                                    self.language = Some(lang);
                                }
                            }
                        }
                        Err(WhistleError::Cancelled) => {
                            debug!("cancelled in-flight interim streaming pass on audio-stop");
                        }
                        Err(err) => {
                            warn!(error = %err, "in-flight interim streaming pass failed during audio-stop");
                        }
                    }
                    if let Some(lang) = session.language() {
                        self.language = Some(lang);
                    }
                    self.session = Some(session);
                }
                Err(err) => {
                    warn!(error = %err, "in-flight interim streaming task failed during audio-stop");
                }
            }
        }
        self.interim_cancel.store(false, Ordering::Relaxed);
        self.interim_upgrade.store(false, Ordering::Relaxed);
    }

    async fn run_finish_session<T: Transcriber>(
        session: Box<dyn StreamingSession>,
        tail: Vec<f32>,
        capture_detailed: bool,
        state: &ServerState<T>,
    ) -> Result<std::result::Result<(Transcript, Option<SttTurnTrace>), WhistleError>> {
        if !capture_detailed && tail.is_empty() && session.is_final_ready() {
            debug!("reusing upgraded final pass directly without re-running inference");
            return Ok(session.finish().map(|t| (t, None)));
        }
        let permit = state
            .semaphore
            .clone()
            .acquire_owned()
            .await
            .context("inference semaphore closed")?;

        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let mut session = session;
            if !tail.is_empty() {
                session.buffer_pcm_f32(&tail);
            }
            if capture_detailed {
                session.finish_traced().map(|(t, tr)| (t, Some(tr)))
            } else {
                session.finish().map(|t| (t, None))
            }
        })
        .await
        .context("streaming finish task panicked")
    }

    async fn finish<T: Transcriber, W: AsyncWrite + Unpin>(
        mut self,
        state: &ServerState<T>,
        writer: &mut W,
    ) -> Result<()> {
        self.settle_in_flight().await;

        let observer = state.trace_observer.as_ref();
        let capture_detailed = observer.is_some_and(|obs| obs.should_capture_detailed());
        let finish_started = Instant::now();

        let (final_text, final_lang, completed_trace) = if self.total_samples < MIN_AUDIO_SAMPLES
            && !self.has_run_pass
        {
            debug!(
                samples = self.total_samples,
                min_samples = MIN_AUDIO_SAMPLES,
                "streaming audio shorter than 100ms; returning empty transcript"
            );
            drop(self.session.take());
            (String::new(), self.language, None)
        } else if let Some(session) = self.session.take() {
            let tail = std::mem::take(&mut self.pending_pcm);
            match Self::run_finish_session(session, tail, capture_detailed, state).await? {
                Ok((transcript, maybe_trace)) => {
                    let lang = if transcript.text.is_empty() {
                        self.language
                    } else {
                        Some(transcript.language)
                    };
                    let text = if lang == Some(Language::En) {
                        crate::text_norm::normalize_english_numbers(&transcript.text)
                    } else {
                        transcript.text.clone()
                    };
                    info!(
                        language = ?lang,
                        chars = text.len(),
                        text = %text,
                        "completed streaming transcription"
                    );
                    let turn_trace = observer.map(|_| {
                        finalize_observed_trace(
                            maybe_trace,
                            &transcript,
                            &text,
                            lang,
                            state.layers,
                            self.total_samples,
                            finish_started.elapsed().as_secs_f64() * 1000.0,
                            std::mem::take(&mut self.partials),
                        )
                    });
                    (text, lang, turn_trace)
                }
                Err(err) => {
                    warn!(error = %err, "streaming finalization failed; returning empty transcript");
                    (String::new(), self.language, None)
                }
            }
        } else {
            (String::new(), self.language, None)
        };

        let lang_code = final_lang.map(Language::code);
        if !self.started_emitted {
            write_event(
                writer,
                &build_transcript_start_event(lang_code, self.context.as_ref()),
            )
            .await?;
        }
        write_event(
            writer,
            &build_transcript_event(&final_text, lang_code, self.context.as_ref()),
        )
        .await?;
        write_event(writer, &build_transcript_stop_event()).await?;

        if let (Some(obs), Some(trace)) = (observer, completed_trace) {
            obs.on_turn_complete(trace);
        }
        Ok(())
    }

    fn abort(mut self) {
        self.interim_cancel.store(true, Ordering::Relaxed);
        if let Some(handle) = self.in_flight.take() {
            handle.abort();
        }
        drop(self.session.take());
    }
}

impl Drop for ActiveStream {
    fn drop(&mut self) {
        self.interim_cancel.store(true, Ordering::Relaxed);
        if let Some(handle) = self.in_flight.take() {
            handle.abort();
        }
        drop(self.session.take());
    }
}

struct AbortOnDrop(tokio::task::JoinHandle<()>);

impl Drop for AbortOnDrop {
    fn drop(&mut self) {
        self.0.abort();
    }
}

fn append_batch_audio_chunk(
    audio_buf: &mut Vec<u8>,
    payload: &[u8],
    fmt: AudioFormat,
    truncated_warned: &mut bool,
) {
    let max_bytes = fmt.max_buffer_bytes(MAX_AUDIO_SECONDS, MAX_AUDIO_BUFFER_BYTES);
    let remaining = max_bytes.saturating_sub(audio_buf.len());
    if remaining == 0 {
        if !*truncated_warned {
            warn!(
                max_bytes,
                "audio buffer reached {MAX_AUDIO_SECONDS}s cap; dropping excess audio"
            );
            *truncated_warned = true;
        }
    } else {
        let take = payload.len().min(remaining);
        audio_buf.extend_from_slice(&payload[..take]);
        if take < payload.len() && !*truncated_warned {
            warn!(
                max_bytes,
                "audio buffer reached {MAX_AUDIO_SECONDS}s cap; truncating utterance"
            );
            *truncated_warned = true;
        }
    }
}

/// Upper bound on recycled payload buffer capacity (256 KiB) so an anomalous
/// oversized packet does not remain pinned in the per-connection buffer pool.
const MAX_RECYCLED_PAYLOAD_CAPACITY: usize = 256 * 1024;

fn recycle_payload(recycle_tx: &mpsc::Sender<Vec<u8>>, mut payload: Vec<u8>) {
    let cap = payload.capacity();
    if cap > 0 && cap <= MAX_RECYCLED_PAYLOAD_CAPACITY {
        payload.clear();
        let _ = recycle_tx.try_send(payload);
    }
}

type EventRx = mpsc::Receiver<Result<Option<WyomingEvent>>>;

fn spawn_event_reader(
    read_half: tokio::net::tcp::OwnedReadHalf,
) -> (EventRx, mpsc::Sender<Vec<u8>>, AbortOnDrop) {
    let (ev_tx, ev_rx) = mpsc::channel(32);
    let (recycle_tx, mut recycle_rx) = mpsc::channel::<Vec<u8>>(32);
    let handle = tokio::spawn(async move {
        let mut reader = BufReader::new(read_half);
        let mut payload_buf = Vec::new();
        loop {
            if payload_buf.capacity() == 0
                && let Ok(buf) = recycle_rx.try_recv()
            {
                payload_buf = buf;
            }
            match read_event_into(&mut reader, &mut payload_buf).await {
                Ok(Some(header)) => {
                    let payload = if payload_buf.is_empty() {
                        Vec::new()
                    } else {
                        std::mem::take(&mut payload_buf)
                    };
                    let ev = header.into_event(payload);
                    if ev_tx.send(Ok(Some(ev))).await.is_err() {
                        break;
                    }
                }
                Ok(None) => {
                    let _ = ev_tx.send(Ok(None)).await;
                    break;
                }
                Err(err) => {
                    let _ = ev_tx.send(Err(err)).await;
                    break;
                }
            }
        }
    });
    (ev_rx, recycle_tx, AbortOnDrop(handle))
}

fn parse_request_language(data: &Map<String, Value>) -> Option<Language> {
    data.get("language")
        .and_then(Value::as_str)
        .and_then(|code| {
            let parsed = Language::from_code(code);
            if parsed.is_none() {
                warn!(language = code, "ignoring unsupported per-request language");
            }
            parsed
        })
}

async fn emit_empty_streaming_transcript<W: AsyncWrite + Unpin>(
    writer: &mut W,
    language: Option<Language>,
    context: Option<&Value>,
) -> Result<()> {
    let lang_code = language.map(Language::code);
    write_event(writer, &build_transcript_start_event(lang_code, context)).await?;
    write_event(writer, &build_transcript_event("", lang_code, context)).await?;
    write_event(writer, &build_transcript_stop_event()).await?;
    Ok(())
}

#[derive(Default)]
struct ConnectionSession {
    request_language: Option<Language>,
    request_context: Option<Value>,
    audio_format: AudioFormat,
    audio_started: bool,
    audio_buf: Vec<u8>,
    truncated_warned: bool,
    active_stream: Option<ActiveStream>,
}

impl ConnectionSession {
    fn abort_active(&mut self) {
        if let Some(active) = self.active_stream.take() {
            active.abort();
        }
    }

    async fn handle_event<T: Transcriber, W: AsyncWrite + Unpin>(
        &mut self,
        event: &WyomingEvent,
        state: &ServerState<T>,
        writer: &mut W,
    ) -> Result<()> {
        match event.event_type.as_str() {
            "describe" => {
                debug!("handling Wyoming describe event");
                write_event(writer, &build_info_event(state.streaming.enabled)).await?;
            }
            "transcribe" => {
                self.abort_active();
                self.request_language = parse_request_language(&event.data);
                self.request_context = event.data.get("context").filter(|v| !v.is_null()).cloned();
                self.audio_buf.clear();
                self.audio_started = false;
                self.truncated_warned = false;
                debug!(
                    language = ?self.request_language,
                    has_context = self.request_context.is_some(),
                    "handling Wyoming transcribe event"
                );
            }
            "audio-start" => {
                self.abort_active();
                self.audio_format = AudioFormat::from_data(&event.data, AudioFormat::default());
                self.audio_buf.clear();
                self.audio_started = true;
                self.truncated_warned = false;
                if state.streaming.enabled {
                    let effective_language = self.request_language.or(state.default_language);
                    self.active_stream = Some(ActiveStream::start(
                        state,
                        effective_language,
                        self.request_context.clone(),
                    ));
                }
            }
            "audio-chunk" => {
                if !self.audio_started {
                    self.audio_format = AudioFormat::from_data(&event.data, self.audio_format);
                    self.audio_started = true;
                }
                if state.streaming.enabled {
                    let effective_language = self.request_language.or(state.default_language);
                    let active = self.active_stream.get_or_insert_with(|| {
                        ActiveStream::start(state, effective_language, self.request_context.clone())
                    });
                    active.ingest_chunk(&event.payload, self.audio_format);
                } else {
                    append_batch_audio_chunk(
                        &mut self.audio_buf,
                        &event.payload,
                        self.audio_format,
                        &mut self.truncated_warned,
                    );
                }
            }
            "audio-stop" => {
                self.handle_audio_stop(state, writer).await?;
            }
            other => debug!(event_type = other, "ignoring unhandled Wyoming event"),
        }
        Ok(())
    }

    async fn handle_audio_stop<T: Transcriber, W: AsyncWrite + Unpin>(
        &mut self,
        state: &ServerState<T>,
        writer: &mut W,
    ) -> Result<()> {
        let effective_language = self.request_language.take().or(state.default_language);
        let context = self.request_context.take();
        let fmt = std::mem::take(&mut self.audio_format);
        let raw_audio = std::mem::take(&mut self.audio_buf);
        self.audio_started = false;
        self.truncated_warned = false;

        if state.streaming.enabled {
            if let Some(active) = self.active_stream.take() {
                active.finish(state, writer).await?;
            } else {
                emit_empty_streaming_transcript(writer, effective_language, context.as_ref())
                    .await?;
            }
        } else {
            let (text, lang, completed_trace) =
                transcribe_utterance(state, &raw_audio, fmt, effective_language).await?;
            write_event(
                writer,
                &build_transcript_event(&text, lang.map(Language::code), context.as_ref()),
            )
            .await?;
            if let (Some(obs), Some(trace)) = (state.trace_observer.as_ref(), completed_trace) {
                obs.on_turn_complete(trace);
            }
        }
        Ok(())
    }
}

/// Drains all immediately queued events from `ev_rx` before deciding whether to
/// spawn an interim pass, preventing redundant interims when `audio-stop` (or EOF)
/// is already queued right behind the final `audio-chunk`.
///
/// Returns `Ok(true)` when EOF or channel disconnect is observed.
async fn drain_queued_events<T: Transcriber, W: AsyncWrite + Unpin>(
    ev_rx: &mut EventRx,
    recycle_tx: Option<&mpsc::Sender<Vec<u8>>>,
    conn: &mut ConnectionSession,
    state: &ServerState<T>,
    writer: &mut W,
) -> Result<bool> {
    loop {
        match ev_rx.try_recv() {
            Ok(Ok(Some(ev))) => {
                conn.handle_event(&ev, state, writer).await?;
                if let Some(tx) = recycle_tx {
                    recycle_payload(tx, ev.payload);
                }
            }
            Ok(Ok(None)) | Err(mpsc::error::TryRecvError::Disconnected) => return Ok(true),
            Ok(Err(err)) => return Err(err),
            Err(mpsc::error::TryRecvError::Empty) => return Ok(false),
        }
    }
}

/// Handles a single Wyoming TCP connection, supporting multiple sequential
/// requests (`describe`, `transcribe` + `audio-*`) on the same stream.
pub async fn handle_connection<T: Transcriber>(
    stream: TcpStream,
    state: Arc<ServerState<T>>,
) -> Result<()> {
    let _ = stream.set_nodelay(true);
    let (read_half, write_half) = stream.into_split();
    let mut writer = BufWriter::new(write_half);
    let (mut ev_rx, recycle_tx, _reader_guard) = spawn_event_reader(read_half);
    let mut conn = ConnectionSession::default();

    loop {
        let next_msg = if let Some(handle) = conn
            .active_stream
            .as_mut()
            .and_then(|s| s.in_flight.as_mut())
        {
            tokio::select! {
                biased;
                res = handle => {
                    if let Some(active) = conn.active_stream.as_mut() {
                        active
                            .handle_interim_result(res, state.trace_observer.as_ref(), &mut writer)
                            .await?;
                    }
                    if drain_queued_events(&mut ev_rx, Some(&recycle_tx), &mut conn, &state, &mut writer).await? {
                        break;
                    }
                    if let Some(active) = conn.active_stream.as_mut() {
                        active.maybe_spawn_interim(&state);
                    }
                    continue;
                }
                msg = ev_rx.recv() => msg,
            }
        } else {
            ev_rx.recv().await
        };

        let event = match next_msg {
            Some(Ok(Some(ev))) => ev,
            Some(Ok(None)) | None => break,
            Some(Err(err)) => return Err(err),
        };

        conn.handle_event(&event, &state, &mut writer).await?;
        recycle_payload(&recycle_tx, event.payload);
        if drain_queued_events(
            &mut ev_rx,
            Some(&recycle_tx),
            &mut conn,
            &state,
            &mut writer,
        )
        .await?
        {
            break;
        }
        if let Some(active) = conn.active_stream.as_mut() {
            active.maybe_spawn_interim(&state);
        }
    }

    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn finalize_observed_trace(
    maybe_trace: Option<SttTurnTrace>,
    transcript: &Transcript,
    normalized_text: &str,
    lang: Option<Language>,
    layers: usize,
    total_samples: usize,
    elapsed_ms: f64,
    partials: Vec<SttPartialUpdate>,
) -> SttTurnTrace {
    let mut tr = maybe_trace.unwrap_or_else(|| {
        SttTurnTrace::minimal_from_transcript(&[], transcript, layers, elapsed_ms)
    });
    normalized_text.clone_into(&mut tr.transcript);
    if let Some(l) = lang {
        l.code().clone_into(&mut tr.language);
    }
    if tr.audio_duration_ms <= 0.0 && total_samples > 0 {
        tr.audio_duration_ms = whistle_engine::trace::audio_duration_ms(total_samples);
        tr.rtf = if tr.audio_duration_ms > 0.0 {
            tr.total_ms / tr.audio_duration_ms
        } else {
            0.0
        };
    }
    tr.partials = partials;
    tr
}

async fn transcribe_utterance<T: Transcriber>(
    state: &ServerState<T>,
    raw_audio: &[u8],
    fmt: AudioFormat,
    effective_language: Option<Language>,
) -> Result<(String, Option<Language>, Option<SttTurnTrace>)> {
    let pcm = match normalize_pcm(raw_audio, fmt.rate, fmt.width, fmt.channels) {
        Ok(samples) => samples,
        Err(err) => {
            warn!(error = %err, "failed to normalize incoming PCM audio");
            return Ok((String::new(), effective_language, None));
        }
    };

    if pcm.len() < MIN_AUDIO_SAMPLES {
        debug!(
            samples = pcm.len(),
            min_samples = MIN_AUDIO_SAMPLES,
            "audio shorter than 100ms; returning empty transcript"
        );
        return Ok((String::new(), effective_language, None));
    }

    let opts = state.build_transcribe_options(effective_language);
    let observer = state.trace_observer.as_ref();
    let capture_detailed = observer.is_some_and(|obs| obs.should_capture_detailed());
    let pcm_len = pcm.len();
    let started = Instant::now();

    let permit = state
        .semaphore
        .clone()
        .acquire_owned()
        .await
        .context("inference semaphore closed")?;
    let transcriber = Arc::clone(&state.transcriber);

    let result: std::result::Result<(Transcript, Option<SttTurnTrace>), WhistleError> =
        tokio::task::spawn_blocking(move || {
            let _permit = permit;
            if capture_detailed {
                transcriber
                    .transcribe_traced(&pcm, &opts)
                    .map(|(t, tr)| (t, Some(tr)))
            } else {
                transcriber.transcribe(&pcm, &opts).map(|t| (t, None))
            }
        })
        .await
        .context("inference task panicked")?;

    match result {
        Ok((transcript, maybe_trace)) => {
            let lang = if transcript.text.is_empty() {
                effective_language
            } else {
                Some(transcript.language)
            };
            let text = if lang == Some(Language::En) {
                crate::text_norm::normalize_english_numbers(&transcript.text)
            } else {
                transcript.text.clone()
            };
            info!(
                language = ?lang,
                chars = text.len(),
                text = %text,
                "completed transcription"
            );
            let turn_trace = observer.map(|_| {
                finalize_observed_trace(
                    maybe_trace,
                    &transcript,
                    &text,
                    lang,
                    state.layers,
                    pcm_len,
                    started.elapsed().as_secs_f64() * 1000.0,
                    Vec::new(),
                )
            });
            Ok((text, lang, turn_trace))
        }
        Err(err) => {
            warn!(error = %err, "transcription failed; returning empty transcript");
            Ok((String::new(), effective_language, None))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use tokio::io::BufReader;

    #[test]
    fn parse_wyoming_uri_variants() {
        assert_eq!(
            parse_wyoming_uri("tcp://0.0.0.0:10300").unwrap(),
            "0.0.0.0:10300"
        );
        assert_eq!(
            parse_wyoming_uri("tcp://127.0.0.1:0").unwrap(),
            "127.0.0.1:0"
        );
        assert_eq!(
            parse_wyoming_uri("tcp://[::1]:10300").unwrap(),
            "[::1]:10300"
        );
        assert!(parse_wyoming_uri("unix:///tmp/wyoming.sock").is_err());
        assert!(parse_wyoming_uri("tcp://0.0.0.0").is_err());
        assert!(parse_wyoming_uri("tcp://0.0.0.0:notaport").is_err());
    }

    #[tokio::test]
    async fn framing_roundtrip_with_inline_and_separate_data_and_payload() {
        let extra_data = br#"{"language":"de","extra":42}"#;
        let payload = vec![1u8, 2, 3, 4, 5, 6];
        let header = format!(
            "{{\"type\":\"audio-chunk\",\"version\":\"1.5.2\",\"data\":{{\"rate\":16000}},\"data_length\":{},\"payload_length\":{}}}\n",
            extra_data.len(),
            payload.len()
        );

        let mut wire = Vec::new();
        wire.extend_from_slice(header.as_bytes());
        wire.extend_from_slice(extra_data);
        wire.extend_from_slice(&payload);

        let mut reader = BufReader::new(wire.as_slice());
        let event = read_event(&mut reader).await.unwrap().unwrap();
        assert_eq!(event.event_type, "audio-chunk");
        assert_eq!(event.version.as_deref(), Some("1.5.2"));
        assert_eq!(event.data.get("rate").and_then(Value::as_u64), Some(16_000));
        assert_eq!(
            event.data.get("language").and_then(Value::as_str),
            Some("de")
        );
        assert_eq!(event.data.get("extra").and_then(Value::as_u64), Some(42));
        assert_eq!(event.payload, payload);

        // Clean EOF after last event.
        assert!(read_event(&mut reader).await.unwrap().is_none());

        // Write back and re-read.
        let mut out = Vec::new();
        write_event(&mut out, &event).await.unwrap();
        let mut reader2 = BufReader::new(out.as_slice());
        let reparsed = read_event(&mut reader2).await.unwrap().unwrap();
        assert_eq!(reparsed, event);
    }

    #[test]
    fn pcm_normalization_fast_path_i16_mono_16k() {
        let samples: [i16; 4] = [0, 16_384, -16_384, i16::MIN];
        let mut raw = Vec::new();
        for s in samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }
        let norm = normalize_pcm(&raw, 16_000, 2, 1).unwrap();
        assert_eq!(norm.len(), 4);
        assert!((norm[0] - 0.0).abs() < 1e-6);
        assert!((norm[1] - 0.5).abs() < 1e-6);
        assert!((norm[2] + 0.5).abs() < 1e-6);
        assert!((norm[3] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn pcm_normalization_stereo_downmix_and_i32() {
        // Stereo i16: left = +16384 (+0.5), right = -16384 (-0.5) => mono = 0.0
        // Frame 2: left = +16384 (+0.5), right = +16384 (+0.5) => mono = +0.5
        let mut raw16 = Vec::new();
        for s in [16_384_i16, -16_384, 16_384, 16_384] {
            raw16.extend_from_slice(&s.to_le_bytes());
        }
        let mono16 = normalize_pcm(&raw16, 16_000, 2, 2).unwrap();
        assert_eq!(mono16.len(), 2);
        assert!(mono16[0].abs() < 1e-6);
        assert!((mono16[1] - 0.5).abs() < 1e-6);

        // Mono i32: +2^30 (+0.5), -2^30 (-0.5)
        let mut raw32 = Vec::new();
        for s in [1_073_741_824_i32, -1_073_741_824] {
            raw32.extend_from_slice(&s.to_le_bytes());
        }
        let mono32 = normalize_pcm(&raw32, 16_000, 4, 1).unwrap();
        assert_eq!(mono32.len(), 2);
        assert!((mono32[0] - 0.5).abs() < 1e-6);
        assert!((mono32[1] + 0.5).abs() < 1e-6);
    }

    #[test]
    fn pcm_resampling_48k_to_16k_and_8k_to_16k() {
        // 48 kHz constant signal of 480 samples (10 ms) -> 160 samples at 16 kHz.
        let mut high_rate_pcm = Vec::with_capacity(480 * 2);
        for _ in 0..480 {
            high_rate_pcm.extend_from_slice(&16_384_i16.to_le_bytes());
        }
        let resampled_down = normalize_pcm(&high_rate_pcm, 48_000, 2, 1).unwrap();
        assert_eq!(resampled_down.len(), 160);
        assert!(resampled_down.iter().all(|&v| (v - 0.5).abs() < 1e-5));

        // 8 kHz ramp of 80 samples (10 ms) -> 160 samples at 16 kHz.
        let mut low_rate_pcm = Vec::with_capacity(80 * 2);
        for i in 0..80_i16 {
            low_rate_pcm.extend_from_slice(&(i * 100).to_le_bytes());
        }
        let resampled_up = normalize_pcm(&low_rate_pcm, 8_000, 2, 1).unwrap();
        assert_eq!(resampled_up.len(), 160);
        assert!(resampled_up[1] > resampled_up[0]);
    }

    #[test]
    fn pcm_normalize_into_appends_and_caps_exact() {
        let samples: [i16; 6] = [0, 8_192, -8_192, 16_384, -16_384, i16::MIN];
        let mut raw = Vec::new();
        for s in samples {
            raw.extend_from_slice(&s.to_le_bytes());
        }

        // Appending into a non-empty buffer preserves existing samples and matches `normalize_pcm`.
        let mut dst = vec![0.125_f32, -0.25_f32];
        let written = normalize_pcm_into(&raw, 16_000, 2, 1, &mut dst).unwrap();
        assert_eq!(written, 6);
        let expected = normalize_pcm(&raw, 16_000, 2, 1).unwrap();
        assert_eq!(&dst[..2], &[0.125_f32, -0.25_f32]);
        assert_eq!(&dst[2..], expected.as_slice());

        // Capped fast path truncates cleanly.
        let mut capped = Vec::new();
        let (written, truncated) =
            normalize_pcm_into_capped(&raw, 16_000, 2, 1, &mut capped, 4).unwrap();
        assert_eq!(written, 4);
        assert!(truncated);
        assert_eq!(capped, expected[..4]);

        // Capped resampling path truncates cleanly and matches full resampled prefix.
        let mut raw_48k = Vec::with_capacity(48 * 2);
        for i in 0..48_i16 {
            raw_48k.extend_from_slice(&(i * 250).to_le_bytes());
        }
        let full_48k = normalize_pcm(&raw_48k, 48_000, 2, 1).unwrap();
        let mut capped_48k = Vec::new();
        let (written_48k, truncated_48k) =
            normalize_pcm_into_capped(&raw_48k, 48_000, 2, 1, &mut capped_48k, 10).unwrap();
        assert_eq!(written_48k, 10);
        assert!(truncated_48k);
        assert_eq!(capped_48k, full_48k[..10]);
    }

    #[test]
    fn info_event_advertises_transcript_streaming_flag() {
        let enabled = build_info_event(true);
        assert_eq!(enabled.event_type, "info");
        assert_eq!(
            enabled.data["asr"][0]["supports_transcript_streaming"],
            true
        );
        assert!(
            enabled.data["asr"][0]["models"][0]
                .get("supports_transcript_streaming")
                .is_none()
        );

        let disabled = build_info_event(false);
        assert_eq!(disabled.event_type, "info");
        assert_eq!(
            disabled.data["asr"][0]["supports_transcript_streaming"],
            false
        );
    }

    #[tokio::test]
    async fn streaming_events_wire_serialization_and_context_echoing() {
        let ctx = json!({"session_id": "abc-123", "nested": {"turn": 2}});

        // 1. transcript-start with empty metadata omits `data` on the wire.
        let mut wire = Vec::new();
        write_event(&mut wire, &build_transcript_start_event(None, None))
            .await
            .unwrap();
        let line = std::str::from_utf8(&wire).unwrap();
        let parsed: Value = serde_json::from_str(line.trim()).unwrap();
        assert_eq!(parsed["type"], "transcript-start");
        assert!(parsed.get("data").is_none());

        // 2. transcript-start with language + context preserves both.
        wire.clear();
        write_event(
            &mut wire,
            &build_transcript_start_event(Some("en"), Some(&ctx)),
        )
        .await
        .unwrap();
        let parsed: Value =
            serde_json::from_str(std::str::from_utf8(&wire).unwrap().trim()).unwrap();
        assert_eq!(parsed["type"], "transcript-start");
        assert_eq!(parsed["data"]["language"], "en");
        assert_eq!(parsed["data"]["context"], ctx);

        // 3. transcript-chunk carries cumulative text, language, and context.
        wire.clear();
        write_event(
            &mut wire,
            &build_transcript_chunk_event("turn on the", Some("en"), Some(&ctx)),
        )
        .await
        .unwrap();
        let parsed: Value =
            serde_json::from_str(std::str::from_utf8(&wire).unwrap().trim()).unwrap();
        assert_eq!(parsed["type"], "transcript-chunk");
        assert_eq!(parsed["data"]["text"], "turn on the");
        assert_eq!(parsed["data"]["language"], "en");
        assert_eq!(parsed["data"]["context"], ctx);

        // 4. transcript carries final text, language, and context.
        wire.clear();
        write_event(
            &mut wire,
            &build_transcript_event("turn on the kitchen lights", Some("en"), Some(&ctx)),
        )
        .await
        .unwrap();
        let parsed: Value =
            serde_json::from_str(std::str::from_utf8(&wire).unwrap().trim()).unwrap();
        assert_eq!(parsed["type"], "transcript");
        assert_eq!(parsed["data"]["text"], "turn on the kitchen lights");
        assert_eq!(parsed["data"]["language"], "en");
        assert_eq!(parsed["data"]["context"], ctx);

        // 5. transcript-stop omits `data` on the wire.
        wire.clear();
        write_event(&mut wire, &build_transcript_stop_event())
            .await
            .unwrap();
        let parsed: Value =
            serde_json::from_str(std::str::from_utf8(&wire).unwrap().trim()).unwrap();
        assert_eq!(parsed["type"], "transcript-stop");
        assert!(parsed.get("data").is_none());
    }

    #[test]
    fn wall_clock_pacing_blocks_fast_burst_and_allows_real_time_cadence() {
        let cfg = StreamConfig {
            min_audio_ms: 1000,
            step_interval_ms: 1000,
            ..StreamConfig::default()
        };
        let started = Instant::now();

        // Fast burst: 3.75 s of audio delivered in 5 ms must NOT launch an interim pass.
        assert!(!interim_pass_due(
            60_000,
            false,
            started,
            None,
            started + Duration::from_millis(5),
            &cfg,
            cfg.step_interval_ms,
        ));
        assert!(!interim_pass_due(
            60_000,
            false,
            started,
            None,
            started + Duration::from_millis(999),
            &cfg,
            cfg.step_interval_ms,
        ));

        // Real-time first pass: both sample cadence (16,000) and wall-clock (>= 1000 ms) met.
        assert!(interim_pass_due(
            16_000,
            false,
            started,
            None,
            started + Duration::from_millis(1000),
            &cfg,
            cfg.step_interval_ms,
        ));

        // Wall-clock satisfied, but sample threshold not yet met.
        assert!(!interim_pass_due(
            15_999,
            false,
            started,
            None,
            started + Duration::from_millis(1500),
            &cfg,
            cfg.step_interval_ms,
        ));

        // Subsequent passes require both effective step interval wall-clock and sample cadence.
        let first_started = started + Duration::from_millis(1000);
        assert!(!interim_pass_due(
            16_000,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(999),
            &cfg,
            cfg.step_interval_ms,
        ));
        assert!(!interim_pass_due(
            15_999,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1000),
            &cfg,
            cfg.step_interval_ms,
        ));
        assert!(interim_pass_due(
            16_000,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1000),
            &cfg,
            cfg.step_interval_ms,
        ));

        // Stretched effective step interval (1600 ms = 25,600 samples) gates both time and samples.
        assert!(!interim_pass_due(
            25_600,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1599),
            &cfg,
            1600,
        ));
        assert!(!interim_pass_due(
            25_599,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1600),
            &cfg,
            1600,
        ));
        assert!(interim_pass_due(
            25_600,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1600),
            &cfg,
            1600,
        ));
    }

    #[test]
    fn adaptive_cadence_stretches_above_duty_threshold_and_caps() {
        // No previous pass -> base step interval unchanged.
        assert_eq!(adaptive_step_interval_ms(1000, None), 1000);

        // Fast CPU (<= 25% of step_interval_ms) -> unchanged.
        assert_eq!(adaptive_step_interval_ms(1000, Some(0)), 1000);
        assert_eq!(adaptive_step_interval_ms(1000, Some(80)), 1000);
        assert_eq!(adaptive_step_interval_ms(1000, Some(250)), 1000);

        // Slow CPU (> 25% of step_interval_ms) -> stretched to 4 * pass_ms.
        assert_eq!(adaptive_step_interval_ms(1000, Some(251)), 1004);
        assert_eq!(adaptive_step_interval_ms(1000, Some(300)), 1200);
        assert_eq!(adaptive_step_interval_ms(1000, Some(400)), 1600);
        assert_eq!(adaptive_step_interval_ms(1000, Some(500)), 2000);

        // Capped at 4 * base_step_ms even under severe CPU spikes.
        assert_eq!(adaptive_step_interval_ms(1000, Some(1000)), 4000);
        assert_eq!(adaptive_step_interval_ms(1000, Some(5000)), 4000);
        assert_eq!(adaptive_step_interval_ms(1000, Some(u64::MAX)), 4000);
    }

    struct CountingTranscriber {
        push_calls: Arc<std::sync::atomic::AtomicUsize>,
        finish_samples: Arc<Mutex<Vec<usize>>>,
    }

    struct CountingSession {
        push_calls: Arc<std::sync::atomic::AtomicUsize>,
        finish_samples: Arc<Mutex<Vec<usize>>>,
        total_samples: usize,
    }

    impl StreamingSession for CountingSession {
        fn push_pcm_f32(
            &mut self,
            samples: &[f32],
            _cancel: &AtomicBool,
            _upgrade_to_final: &AtomicBool,
        ) -> std::result::Result<Vec<StreamDelta>, WhistleError> {
            self.push_calls.fetch_add(1, Ordering::SeqCst);
            self.total_samples += samples.len();
            Ok(Vec::new())
        }

        fn buffer_pcm_f32(&mut self, samples: &[f32]) {
            self.total_samples += samples.len();
        }

        fn confirmed_text(&self) -> &'static str {
            ""
        }

        fn language(&self) -> Option<Language> {
            Some(Language::En)
        }

        fn finish(self: Box<Self>) -> std::result::Result<Transcript, WhistleError> {
            self.finish_samples.lock().unwrap().push(self.total_samples);
            Ok(Transcript {
                text: "drained final".to_owned(),
                language: Language::En,
                tokens: Vec::new(),
            })
        }
    }

    impl Transcriber for CountingTranscriber {
        fn transcribe(
            &self,
            _pcm_16k_f32: &[f32],
            _opts: &TranscribeOptions,
        ) -> std::result::Result<Transcript, WhistleError> {
            Ok(Transcript {
                text: "batch".to_owned(),
                language: Language::En,
                tokens: Vec::new(),
            })
        }

        fn start_stream(
            &self,
            _opts: TranscribeOptions,
            _config: StreamConfig,
        ) -> std::result::Result<Box<dyn StreamingSession>, WhistleError> {
            Ok(Box::new(CountingSession {
                push_calls: Arc::clone(&self.push_calls),
                finish_samples: Arc::clone(&self.finish_samples),
                total_samples: 0,
            }))
        }
    }

    #[tokio::test]
    async fn drain_queued_events_consumes_queued_audio_stop_before_spawning_interim() {
        let push_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let finish_samples = Arc::new(Mutex::new(Vec::new()));
        let transcriber = Arc::new(CountingTranscriber {
            push_calls: Arc::clone(&push_calls),
            finish_samples: Arc::clone(&finish_samples),
        });
        let keywords = Arc::new(ArcSwap::from_pointee(KeywordAutomaton::default()));
        let state = ServerState::new(transcriber, Some(Language::En), 8, keywords, 1)
            .with_streaming(ServerStreamConfig {
                enabled: true,
                engine: StreamConfig {
                    min_audio_ms: 50,
                    step_interval_ms: 50,
                    ..StreamConfig::default()
                },
            });

        let mut conn = ConnectionSession::default();
        let mut wire = Vec::new();
        let mut fmt_data = Map::new();
        fmt_data.insert("rate".to_owned(), json!(16_000));
        fmt_data.insert("width".to_owned(), json!(2));
        fmt_data.insert("channels".to_owned(), json!(1));

        // Start utterance and backdate `audio_started_at` so min_audio_ms is already met.
        conn.handle_event(
            &WyomingEvent::with_data("audio-start", fmt_data.clone()),
            &state,
            &mut wire,
        )
        .await
        .unwrap();
        conn.active_stream.as_mut().unwrap().audio_started_at =
            Instant::now().checked_sub(Duration::from_secs(2)).unwrap();

        // Queue final audio-chunk (16,000 samples = 1.0s) followed immediately by audio-stop.
        let (ev_tx, mut ev_rx) = mpsc::channel(8);
        ev_tx
            .send(Ok(Some(WyomingEvent::new("audio-stop"))))
            .await
            .unwrap();

        let final_chunk =
            WyomingEvent::with_data_and_payload("audio-chunk", fmt_data, vec![0u8; 32_000]);
        conn.handle_event(&final_chunk, &state, &mut wire)
            .await
            .unwrap();
        let eof = drain_queued_events(&mut ev_rx, None, &mut conn, &state, &mut wire)
            .await
            .unwrap();
        assert!(!eof);
        if let Some(active) = conn.active_stream.as_mut() {
            active.maybe_spawn_interim(&state);
        }

        // audio-stop was drained before maybe_spawn_interim, so zero interim passes ran
        // and finish() received all 16,000 samples directly.
        assert!(conn.active_stream.is_none());
        assert_eq!(push_calls.load(Ordering::SeqCst), 0);
        assert_eq!(*finish_samples.lock().unwrap(), vec![16_000]);

        // Queued EOF returns true from drain_queued_events.
        ev_tx.send(Ok(None)).await.unwrap();
        let eof = drain_queued_events(&mut ev_rx, None, &mut conn, &state, &mut wire)
            .await
            .unwrap();
        assert!(eof);
    }

    #[tokio::test]
    async fn spawn_event_reader_recycles_payload_buffers_across_audio_chunks() {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();

        let client = tokio::spawn(async move {
            let mut stream = TcpStream::connect(addr).await.unwrap();
            for i in 0u8..8 {
                let ev =
                    WyomingEvent::with_data_and_payload("audio-chunk", Map::new(), vec![i; 2048]);
                write_event(&mut stream, &ev).await.unwrap();
                // Yield briefly so the reader/consumer ping-pong simulates live streaming.
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
            write_event(&mut stream, &WyomingEvent::new("audio-stop"))
                .await
                .unwrap();
        });

        let (server_stream, _) = listener.accept().await.unwrap();
        let (read_half, _write_half) = server_stream.into_split();
        let (mut ev_rx, recycle_tx, _guard) = spawn_event_reader(read_half);

        let mut seen_ptrs = std::collections::HashSet::new();
        for i in 0u8..8 {
            let ev = ev_rx.recv().await.unwrap().unwrap().unwrap();
            assert_eq!(ev.event_type, "audio-chunk");
            assert_eq!(ev.payload.len(), 2048);
            assert!(ev.payload.iter().all(|&b| b == i));
            seen_ptrs.insert(ev.payload.as_ptr() as usize);
            recycle_payload(&recycle_tx, ev.payload);
        }

        // At most 2 allocations should ever occur in steady-state streaming (1 in-flight + 1 recycled).
        assert!(
            seen_ptrs.len() <= 2,
            "expected payload buffer reuse across 8 chunks, saw {} distinct allocations",
            seen_ptrs.len()
        );

        let stop = ev_rx.recv().await.unwrap().unwrap().unwrap();
        assert_eq!(stop.event_type, "audio-stop");
        assert_eq!(stop.payload, [0u8; 0]);

        assert!(ev_rx.recv().await.unwrap().unwrap().is_none());
        client.await.unwrap();
    }
}
