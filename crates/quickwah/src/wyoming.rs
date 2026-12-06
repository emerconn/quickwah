//! Wyoming Protocol framing, PCM audio normalization/resampling, and TCP server loop.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, anyhow, bail};
use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};
use tokio::io::{
    AsyncBufRead, AsyncBufReadExt, AsyncReadExt, AsyncWrite, AsyncWriteExt, BufReader, BufWriter,
};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc, watch};
use tokio::task::JoinSet;
use tracing::{debug, info, warn};
use whistle_engine::{
    InferenceWorkspace, KeywordAutomaton, Language, StreamConfig, StreamDelta, StreamSession,
    TranscribeOptions, Transcript, WhistleError, WhistleModel,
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

/// Maximum allowed length for an incoming Wyoming JSON header line (1 MiB).
const MAX_HEADER_LINE_BYTES: usize = 1024 * 1024;

/// Maximum allowed `data_length` for an incoming Wyoming event (1 MiB).
const MAX_DATA_LENGTH: usize = 1024 * 1024;

/// Maximum allowed `payload_length` for a single Wyoming event (16 MiB).
const MAX_PAYLOAD_LENGTH: usize = 16 * 1024 * 1024;

/// Wyoming protocol event consisting of a type, JSON data map, and optional binary payload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WyomingEvent {
    /// Event type name (e.g. `"describe"`, `"info"`, `"audio-chunk"`, `"transcript"`).
    pub event_type: String,
    /// Optional protocol version string.
    pub version: Option<String>,
    /// Merged JSON metadata object (inline `data` + `data_length` payload).
    pub data: Map<String, Value>,
    /// Optional binary payload bytes.
    pub payload: Vec<u8>,
}

impl WyomingEvent {
    /// Creates a new event with empty data and no payload.
    #[must_use]
    pub fn new(event_type: impl Into<String>) -> Self {
        Self {
            event_type: event_type.into(),
            version: None,
            data: Map::new(),
            payload: Vec::new(),
        }
    }

    /// Creates a new event with the provided JSON object map.
    #[must_use]
    pub fn with_data(event_type: impl Into<String>, data: Map<String, Value>) -> Self {
        Self {
            event_type: event_type.into(),
            version: None,
            data,
            payload: Vec::new(),
        }
    }

    /// Creates a new event with JSON data and binary payload.
    #[must_use]
    pub fn with_data_and_payload(
        event_type: impl Into<String>,
        data: Map<String, Value>,
        payload: Vec<u8>,
    ) -> Self {
        Self {
            event_type: event_type.into(),
            version: None,
            data,
            payload,
        }
    }
}

#[derive(Debug, Deserialize)]
struct WireHeaderIn {
    #[serde(rename = "type")]
    event_type: String,
    #[serde(default)]
    version: Option<String>,
    #[serde(default)]
    data: Option<Value>,
    #[serde(default)]
    data_length: Option<usize>,
    #[serde(default)]
    payload_length: Option<usize>,
}

#[derive(Debug, Serialize)]
struct WireHeaderOut<'a> {
    #[serde(rename = "type")]
    event_type: &'a str,
    #[serde(skip_serializing_if = "Option::is_none")]
    version: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    data: Option<&'a Map<String, Value>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    payload_length: Option<usize>,
}

/// Reads a single Wyoming event from an async buffered reader.
///
/// Returns `Ok(None)` on clean EOF before the next event header.
pub async fn read_event<R: AsyncBufRead + Unpin>(reader: &mut R) -> Result<Option<WyomingEvent>> {
    let mut line = String::new();
    loop {
        line.clear();
        let n = reader
            .read_line(&mut line)
            .await
            .context("failed to read Wyoming event header line")?;
        if n == 0 {
            return Ok(None);
        }
        if line.len() > MAX_HEADER_LINE_BYTES {
            bail!(
                "Wyoming header line exceeds limit ({} > {MAX_HEADER_LINE_BYTES} bytes)",
                line.len()
            );
        }
        if !line.trim().is_empty() {
            break;
        }
    }

    let header: WireHeaderIn =
        serde_json::from_str(line.trim()).context("failed to parse Wyoming header JSON")?;

    let mut data = match header.data {
        Some(Value::Object(map)) => map,
        Some(Value::Null) | None => Map::new(),
        Some(other) => bail!("expected JSON object for Wyoming `data`, got {other}"),
    };

    if let Some(data_len) = header.data_length.filter(|&len| len > 0) {
        if data_len > MAX_DATA_LENGTH {
            bail!("Wyoming data_length exceeds limit ({data_len} > {MAX_DATA_LENGTH} bytes)");
        }
        let mut data_buf = vec![0u8; data_len];
        reader
            .read_exact(&mut data_buf)
            .await
            .context("failed to read Wyoming additional data bytes")?;
        let extra: Value = serde_json::from_slice(&data_buf)
            .context("failed to parse Wyoming additional data JSON")?;
        match extra {
            Value::Object(extra_map) => {
                for (k, v) in extra_map {
                    data.insert(k, v);
                }
            }
            other => bail!("expected JSON object for Wyoming additional data, got {other}"),
        }
    }

    let payload = if let Some(payload_len) = header.payload_length.filter(|&len| len > 0) {
        if payload_len > MAX_PAYLOAD_LENGTH {
            bail!(
                "Wyoming payload_length exceeds limit ({payload_len} > {MAX_PAYLOAD_LENGTH} bytes)"
            );
        }
        let mut buf = vec![0u8; payload_len];
        reader
            .read_exact(&mut buf)
            .await
            .context("failed to read Wyoming payload bytes")?;
        buf
    } else {
        Vec::new()
    };

    Ok(Some(WyomingEvent {
        event_type: header.event_type,
        version: header.version,
        data,
        payload,
    }))
}

/// Writes a single Wyoming event to an async writer and flushes it.
pub async fn write_event<W: AsyncWrite + Unpin>(
    writer: &mut W,
    event: &WyomingEvent,
) -> Result<()> {
    let header = WireHeaderOut {
        event_type: &event.event_type,
        version: event.version.as_deref(),
        data: (!event.data.is_empty()).then_some(&event.data),
        payload_length: (!event.payload.is_empty()).then_some(event.payload.len()),
    };

    let mut header_bytes =
        serde_json::to_vec(&header).context("failed to serialize Wyoming header")?;
    header_bytes.push(b'\n');

    writer
        .write_all(&header_bytes)
        .await
        .context("failed to write Wyoming header")?;

    if !event.payload.is_empty() {
        writer
            .write_all(&event.payload)
            .await
            .context("failed to write Wyoming payload")?;
    }

    writer
        .flush()
        .await
        .context("failed to flush Wyoming writer")?;

    Ok(())
}

/// Parses a `tcp://host:port` Wyoming bind URI and returns the `host:port` bind address.
pub fn parse_wyoming_uri(uri: &str) -> Result<String> {
    let trimmed = uri.trim();
    let addr = trimmed.strip_prefix("tcp://").ok_or_else(|| {
        anyhow!("unsupported Wyoming URI `{trimmed}`: expected `tcp://host:port`")
    })?;

    if addr.is_empty() || addr.contains('/') {
        bail!("invalid Wyoming TCP address in URI `{trimmed}`");
    }

    // Validate that a port separator is present (handling IPv6 `[::]:port` and IPv4/host `host:port`).
    let port_part = if let Some(rest) = addr.strip_prefix('[') {
        let Some((_, after_bracket)) = rest.split_once("]:") else {
            bail!("invalid IPv6 Wyoming URI `{trimmed}`: expected `tcp://[addr]:port`");
        };
        after_bracket
    } else {
        let Some((host, port)) = addr.rsplit_once(':') else {
            bail!("missing port in Wyoming URI `{trimmed}`: expected `tcp://host:port`");
        };
        if host.is_empty() {
            bail!("missing host in Wyoming URI `{trimmed}`");
        }
        port
    };

    let _port: u16 = port_part
        .parse()
        .with_context(|| format!("invalid TCP port `{port_part}` in Wyoming URI `{trimmed}`"))?;

    Ok(addr.to_owned())
}

/// Builds the Wyoming `info` response event advertising the Cactus Whistle ASR service.
#[must_use]
pub fn build_info_event(supports_transcript_streaming: bool) -> WyomingEvent {
    let languages: Vec<Value> = Language::ALL
        .iter()
        .map(|lang| Value::String(lang.code().to_owned()))
        .collect();
    let version = env!("CARGO_PKG_VERSION");

    let info_val = json!({
        "asr": [
            {
                "name": "whistle",
                "description": "Cactus Whistle pure-Rust speech-to-text",
                "attribution": {
                    "name": "Cactus Compute",
                    "url": "https://huggingface.co/Cactus-Compute/whistle"
                },
                "installed": true,
                "version": version,
                "models": [
                    {
                        "name": "whistle",
                        "description": "Cactus Whistle multilingual ASR (whistle.cact)",
                        "attribution": {
                            "name": "Cactus Compute",
                            "url": "https://huggingface.co/Cactus-Compute/whistle"
                        },
                        "installed": true,
                        "languages": languages,
                        "version": version
                    }
                ],
                "supports_transcript_streaming": supports_transcript_streaming
            }
        ]
    });

    let Value::Object(data) = info_val else {
        unreachable!("json! object literal always produces Value::Object");
    };

    WyomingEvent::with_data("info", data)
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
        return Ok(Vec::new());
    }

    // Fast path: 16 kHz, 16-bit signed LE, mono -> single allocation, single pass.
    if rate == TARGET_SAMPLE_RATE && width == 2 && channels == 1 {
        let mut out = Vec::with_capacity(num_frames);
        for chunk in raw[..num_frames * 2].chunks_exact(2) {
            let sample = i16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(f32::from(sample) / 32_768.0);
        }
        return Ok(out);
    }

    // General path: decode & downmix to mono f32 in [-1.0, 1.0].
    let mut mono = Vec::with_capacity(num_frames);
    let inv_channels = 1.0_f32 / f32::from(channels);
    let usable = &raw[..num_frames * frame_bytes];

    match width {
        2 => {
            for frame in usable.chunks_exact(frame_bytes) {
                let mut sum = 0.0_f32;
                for sample_bytes in frame.chunks_exact(2) {
                    let s = i16::from_le_bytes([sample_bytes[0], sample_bytes[1]]);
                    sum += f32::from(s) / 32_768.0;
                }
                mono.push(sum * inv_channels);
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
                mono.push((sum * f64::from(inv_channels)) as f32);
            }
        }
        _ => unreachable!("width already validated to be 2 or 4"),
    }

    if rate == TARGET_SAMPLE_RATE {
        return Ok(mono);
    }

    Ok(resample_linear(&mono, rate, TARGET_SAMPLE_RATE))
}

fn resample_linear(input: &[f32], src_rate: u32, dst_rate: u32) -> Vec<f32> {
    if input.is_empty() || src_rate == dst_rate {
        return input.to_vec();
    }

    let out_len = ((input.len() as u128 * u128::from(dst_rate)) / u128::from(src_rate)) as usize;
    if out_len == 0 {
        return Vec::new();
    }

    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let last_idx = input.len() - 1;
    let mut out = Vec::with_capacity(out_len);

    for i in 0..out_len {
        let src_pos = (i as f64) * ratio;
        let idx0 = (src_pos.floor() as usize).min(last_idx);
        let idx1 = (idx0 + 1).min(last_idx);
        let frac = (src_pos - (idx0 as f64)) as f32;
        let sample = input[idx0] + (input[idx1] - input[idx0]) * frac;
        out.push(sample);
    }

    out
}

/// Active streaming transcription session for a single utterance.
pub trait StreamingSession: Send + 'static {
    /// Pushes 16 kHz mono `f32` PCM samples and runs any due interim decode passes,
    /// cooperatively aborting with [`WhistleError::Cancelled`] if `cancel` is set.
    fn push_pcm_f32(
        &mut self,
        samples: &[f32],
        cancel: &AtomicBool,
    ) -> std::result::Result<Vec<StreamDelta>, WhistleError>;

    /// Appends 16 kHz mono `f32` PCM samples into the session buffer without
    /// triggering an interim decode pass (used to flush tail audio before `finish`).
    fn buffer_pcm_f32(&mut self, samples: &[f32]);

    /// Returns the cumulative confirmed transcript so far.
    fn confirmed_text(&self) -> &str;

    /// Returns the detected or forced language, if known.
    fn language(&self) -> Option<Language>;

    /// Finalizes the utterance, decoding any remaining tail audio.
    fn finish(self: Box<Self>) -> std::result::Result<Transcript, WhistleError>;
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
    ) -> std::result::Result<Vec<StreamDelta>, WhistleError> {
        self.session
            .as_mut()
            .expect("stream session is always present until finish or drop")
            .push_pcm_f32_cancellable(samples, cancel)
    }

    fn buffer_pcm_f32(&mut self, samples: &[f32]) {
        self.session
            .as_mut()
            .expect("stream session is always present until finish or drop")
            .buffer_pcm_f32(samples);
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
        }
    }

    /// Overrides the server's streaming configuration.
    #[must_use]
    pub const fn with_streaming(mut self, streaming: ServerStreamConfig) -> Self {
        self.streaming = streaming;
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
    mut shutdown: watch::Receiver<bool>,
) -> Result<()> {
    let mut connections = JoinSet::new();

    loop {
        tokio::select! {
            accept_res = listener.accept() => {
                match accept_res {
                    Ok((stream, peer_addr)) => {
                        let conn_state = Arc::clone(&state);
                        connections.spawn(async move {
                            debug!(peer = %peer_addr, "accepted Wyoming TCP connection");
                            if let Err(err) = handle_connection(stream, conn_state).await {
                                warn!(peer = %peer_addr, error = %err, "Wyoming connection error");
                            }
                            debug!(peer = %peer_addr, "closed Wyoming TCP connection");
                        });
                    }
                    Err(err) => {
                        warn!(error = %err, "failed to accept TCP connection");
                    }
                }
            }
            changed = shutdown.changed() => {
                if changed.is_err() || *shutdown.borrow() {
                    info!("shutdown signal received, stopping accept loop");
                    break;
                }
            }
        }

        // Reap finished connection tasks to avoid unbounded JoinSet growth.
        while connections.try_join_next().is_some() {}
    }

    // Drain active connections gracefully on shutdown.
    while connections.join_next().await.is_some() {}
    Ok(())
}

#[derive(Debug, Clone, Copy)]
struct AudioFormat {
    rate: u32,
    width: u16,
    channels: u16,
}

impl Default for AudioFormat {
    fn default() -> Self {
        Self {
            rate: TARGET_SAMPLE_RATE,
            width: 2,
            channels: 1,
        }
    }
}

impl AudioFormat {
    fn from_data(data: &Map<String, Value>, fallback: Self) -> Self {
        let rate = data
            .get("rate")
            .and_then(Value::as_u64)
            .and_then(|v| u32::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(fallback.rate);
        let width = data
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|v| u16::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(fallback.width);
        let channels = data
            .get("channels")
            .and_then(Value::as_u64)
            .and_then(|v| u16::try_from(v).ok())
            .filter(|&v| v > 0)
            .unwrap_or(fallback.channels);

        Self {
            rate,
            width,
            channels,
        }
    }

    fn max_buffer_bytes(self) -> usize {
        let bytes_per_sec = u64::from(self.rate) * u64::from(self.width) * u64::from(self.channels);
        let capped = bytes_per_sec.saturating_mul(MAX_AUDIO_SECONDS);
        usize::try_from(capped)
            .unwrap_or(MAX_AUDIO_BUFFER_BYTES)
            .min(MAX_AUDIO_BUFFER_BYTES)
    }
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
) -> bool {
    let threshold_ms = if has_run_pass {
        config.step_interval_ms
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
        let step_interval = Duration::from_millis(config.step_interval_ms);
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
    pending_pcm: Vec<f32>,
    remainder_bytes: Vec<u8>,
    total_samples: usize,
    audio_started_at: Instant,
    last_interim_started_at: Option<Instant>,
    has_run_pass: bool,
    started_emitted: bool,
    last_emitted_text: String,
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
            pending_pcm: Vec::new(),
            remainder_bytes: Vec::new(),
            total_samples: 0,
            audio_started_at: Instant::now(),
            last_interim_started_at: None,
            has_run_pass: false,
            started_emitted: false,
            last_emitted_text: String::new(),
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

        let frame_bytes = usize::from(fmt.width) * usize::from(fmt.channels);
        let normalized = if self.remainder_bytes.is_empty() && payload.len() % frame_bytes == 0 {
            normalize_pcm(payload, fmt.rate, fmt.width, fmt.channels)
        } else {
            self.remainder_bytes.extend_from_slice(payload);
            let usable_len = (self.remainder_bytes.len() / frame_bytes) * frame_bytes;
            if usable_len == 0 {
                return;
            }
            let res = normalize_pcm(
                &self.remainder_bytes[..usable_len],
                fmt.rate,
                fmt.width,
                fmt.channels,
            );
            self.remainder_bytes.drain(..usable_len);
            res
        };

        let samples = match normalized {
            Ok(samples) => samples,
            Err(err) => {
                warn!(error = %err, "failed to normalize streaming PCM chunk");
                return;
            }
        };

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

        let take = samples.len().min(remaining);
        self.pending_pcm.extend_from_slice(&samples[..take]);
        self.total_samples = self.total_samples.saturating_add(take);
        if take < samples.len() && !self.truncated_warned {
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
        if !interim_pass_due(
            self.pending_pcm.len(),
            self.has_run_pass,
            self.audio_started_at,
            self.last_interim_started_at,
            now,
            &state.streaming.engine,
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

        let mut session = self
            .session
            .take()
            .expect("session checked to be Some before taking");
        let chunk = std::mem::take(&mut self.pending_pcm);
        self.interim_cancel.store(false, Ordering::Relaxed);
        let cancel = Arc::clone(&self.interim_cancel);
        self.has_run_pass = true;
        self.last_interim_started_at = Some(now);

        self.in_flight = Some(tokio::task::spawn_blocking(move || {
            let _permit = permit;
            let res = session.push_pcm_f32(&chunk, &cancel);
            (session, res)
        }));
    }

    async fn handle_interim_result<W: AsyncWrite + Unpin>(
        &mut self,
        result: std::result::Result<InterimOutput, tokio::task::JoinError>,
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
            Ok(deltas) => deltas,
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

    async fn finish<T: Transcriber, W: AsyncWrite + Unpin>(
        mut self,
        state: &ServerState<T>,
        writer: &mut W,
    ) -> Result<()> {
        if let Some(handle) = self.in_flight.take() {
            self.interim_cancel.store(true, Ordering::Relaxed);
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

        let (final_text, final_lang) = if self.total_samples < MIN_AUDIO_SAMPLES
            && !self.has_run_pass
        {
            debug!(
                samples = self.total_samples,
                min_samples = MIN_AUDIO_SAMPLES,
                "streaming audio shorter than 100ms; returning empty transcript"
            );
            drop(self.session.take());
            (String::new(), self.language)
        } else if let Some(mut session) = self.session.take() {
            let tail = std::mem::take(&mut self.pending_pcm);
            let permit = state
                .semaphore
                .clone()
                .acquire_owned()
                .await
                .context("inference semaphore closed")?;

            let result = tokio::task::spawn_blocking(move || {
                let _permit = permit;
                if !tail.is_empty() {
                    session.buffer_pcm_f32(&tail);
                }
                session.finish()
            })
            .await
            .context("streaming finish task panicked")?;

            match result {
                Ok(transcript) => {
                    let lang = if transcript.text.is_empty() {
                        self.language
                    } else {
                        Some(transcript.language)
                    };
                    info!(
                        language = ?lang,
                        chars = transcript.text.len(),
                        "completed streaming transcription"
                    );
                    (transcript.text, lang)
                }
                Err(err) => {
                    warn!(error = %err, "streaming finalization failed; returning empty transcript");
                    (String::new(), self.language)
                }
            }
        } else {
            (String::new(), self.language)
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
    let max_bytes = fmt.max_buffer_bytes();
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

fn spawn_event_reader(
    read_half: tokio::net::tcp::OwnedReadHalf,
) -> (mpsc::Receiver<Result<Option<WyomingEvent>>>, AbortOnDrop) {
    let (ev_tx, ev_rx) = mpsc::channel(32);
    let handle = tokio::spawn(async move {
        let mut reader = BufReader::new(read_half);
        loop {
            match read_event(&mut reader).await {
                Ok(Some(ev)) => {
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
    (ev_rx, AbortOnDrop(handle))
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
        event: WyomingEvent,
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
                    active.maybe_spawn_interim(state);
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
            let (text, lang) =
                transcribe_utterance(state, &raw_audio, fmt, effective_language).await?;
            write_event(
                writer,
                &build_transcript_event(&text, lang.map(Language::code), context.as_ref()),
            )
            .await?;
        }
        Ok(())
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
    let (mut ev_rx, _reader_guard) = spawn_event_reader(read_half);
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
                        active.handle_interim_result(res, &mut writer).await?;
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

        conn.handle_event(event, &state, &mut writer).await?;
    }

    Ok(())
}

async fn transcribe_utterance<T: Transcriber>(
    state: &ServerState<T>,
    raw_audio: &[u8],
    fmt: AudioFormat,
    effective_language: Option<Language>,
) -> Result<(String, Option<Language>)> {
    let pcm = match normalize_pcm(raw_audio, fmt.rate, fmt.width, fmt.channels) {
        Ok(samples) => samples,
        Err(err) => {
            warn!(error = %err, "failed to normalize incoming PCM audio");
            return Ok((String::new(), effective_language));
        }
    };

    if pcm.len() < MIN_AUDIO_SAMPLES {
        debug!(
            samples = pcm.len(),
            min_samples = MIN_AUDIO_SAMPLES,
            "audio shorter than 100ms; returning empty transcript"
        );
        return Ok((String::new(), effective_language));
    }

    let opts = state.build_transcribe_options(effective_language);

    let permit = state
        .semaphore
        .clone()
        .acquire_owned()
        .await
        .context("inference semaphore closed")?;
    let transcriber = Arc::clone(&state.transcriber);

    let result = tokio::task::spawn_blocking(move || {
        let _permit = permit;
        transcriber.transcribe(&pcm, &opts)
    })
    .await
    .context("inference task panicked")?;

    match result {
        Ok(transcript) => {
            let lang = if transcript.text.is_empty() {
                effective_language
            } else {
                Some(transcript.language)
            };
            info!(
                language = ?lang,
                chars = transcript.text.len(),
                "completed transcription"
            );
            Ok((transcript.text, lang))
        }
        Err(err) => {
            warn!(error = %err, "transcription failed; returning empty transcript");
            Ok((String::new(), effective_language))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
        ));
        assert!(!interim_pass_due(
            60_000,
            false,
            started,
            None,
            started + Duration::from_millis(999),
            &cfg,
        ));

        // Real-time first pass: both sample cadence (16,000) and wall-clock (>= 1000 ms) met.
        assert!(interim_pass_due(
            16_000,
            false,
            started,
            None,
            started + Duration::from_millis(1000),
            &cfg,
        ));

        // Wall-clock satisfied, but sample threshold not yet met.
        assert!(!interim_pass_due(
            15_999,
            false,
            started,
            None,
            started + Duration::from_millis(1500),
            &cfg,
        ));

        // Subsequent passes require both step_interval_ms wall-clock and sample cadence.
        let first_started = started + Duration::from_millis(1000);
        assert!(!interim_pass_due(
            16_000,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(999),
            &cfg,
        ));
        assert!(!interim_pass_due(
            15_999,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1000),
            &cfg,
        ));
        assert!(interim_pass_due(
            16_000,
            true,
            started,
            Some(first_started),
            first_started + Duration::from_millis(1000),
            &cfg,
        ));
    }
}
