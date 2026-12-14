//! Wyoming TCP TTS server loop, `Synthesizer` abstraction, and protocol handlers.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use tokio::io::{AsyncWrite, BufReader, BufWriter};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{Semaphore, mpsc, watch};
use tracing::{debug, info, warn};
use tts_engine::{
    StyleVectorTrace, SynthesisOutput, TtsEngine, TtsError, TtsModelMetadata, TtsStageTimings,
    TtsTurnTrace, VoiceMeta, compute_waveform_peaks, samples_to_wav_bytes,
};
use wyoming::{
    Attribution, AudioFormat, Info, SynthesizeRequest, TtsProgram, TtsVoice, WyomingEvent,
    build_audio_chunk_event, build_audio_start_event, build_audio_stop_event, build_error_event,
    f32_to_pcm16_le, read_event, run_tcp_server, write_event,
};

/// Default Wyoming TCP bind URI for `quickwah-tts` (standard Wyoming TTS port 10200).
pub const DEFAULT_WYOMING_URI: &str = "tcp://0.0.0.0:10200";

/// Default model directory path inside container images.
pub const DEFAULT_MODEL_DIR: &str = "/models/kitten-tts";

/// Default speech synthesis speed multiplier.
pub const DEFAULT_SPEED: f32 = 1.0;

/// Default PCM streaming chunk size in samples (2,400 samples = 100 ms at 24 kHz).
pub const DEFAULT_CHUNK_SAMPLES: usize = 2_400;

/// Default maximum number of concurrent synthesis requests.
pub const DEFAULT_MAX_CONCURRENT: usize = 2;

/// Bounded channel capacity (in sentence chunks) between the blocking synthesis
/// thread and the async Wyoming TCP writer.
const STREAM_CHANNEL_CAPACITY: usize = 4;

/// Upstream model attribution name advertised in Wyoming `info` responses.
pub const KITTEN_ATTRIBUTION_NAME: &str = "KittenML";

/// Upstream model attribution URL advertised in Wyoming `info` responses.
pub const KITTEN_ATTRIBUTION_URL: &str = "https://github.com/KittenML/KittenTTS";

/// Optional observer hook for live Wyoming TTS synthesis turns.
///
/// When attached to [`ServerState`] (for example by the all-in-one `quickwah`
/// Web UI) and [`Self::is_enabled`] returns `true`, synthesis runs in traced
/// mode and emits a [`TtsTurnTrace`] plus encoded 24 kHz mono PCM16 WAV bytes
/// once synthesis completes. When unset (`None`, as in standalone `quickwah-tts`)
/// or when [`Self::is_enabled`] returns `false`, synthesis uses the standard
/// untraced streaming path with zero extra overhead.
pub trait TtsTraceObserver: Send + Sync + 'static {
    /// Returns `true` when detailed live TTS tracing is currently active.
    fn is_enabled(&self) -> bool {
        true
    }

    /// Invoked after a traced Wyoming TTS turn completes with the full
    /// [`TtsTurnTrace`] and encoded 44-byte-header RIFF/WAVE PCM16 LE audio.
    fn on_tts_turn(&self, trace: TtsTurnTrace, wav_bytes: Vec<u8>);
}

/// Sync text-to-speech synthesis backend abstraction.
///
/// Implemented for [`TtsEngine`] and mockable in offline protocol/streaming tests.
pub trait Synthesizer: Send + Sync + 'static {
    /// Human-readable model name (e.g. `"Kitten TTS 2 Pico"`).
    fn model_name(&self) -> &str;

    /// Output PCM sample rate in Hz (e.g. `24000`).
    fn sample_rate(&self) -> u32;

    /// Metadata for all available voices.
    fn available_voices(&self) -> &[VoiceMeta];

    /// Default voice key when no voice is specified.
    fn default_voice(&self) -> &str;

    /// Resolves an optional voice name, key, or description to a canonical voice key.
    fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError>;

    /// Optional model metadata summary (`tier`, weight byte size, tensor counts, architecture).
    fn metadata(&self) -> Option<TtsModelMetadata> {
        None
    }

    /// Synthesizes `text` using the given optional voice and speed multiplier.
    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<SynthesisOutput, TtsError>;

    /// Synthesizes `text` with opt-in X-Ray tracing.
    ///
    /// The default implementation delegates to [`Self::synthesize`] and returns a
    /// minimal [`TtsTurnTrace`]; [`TtsEngine`] overrides this with full G2P,
    /// style-vector, prosody, and stage-timing capture.
    fn synthesize_with_trace(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<(SynthesisOutput, TtsTurnTrace), TtsError> {
        let started = Instant::now();
        let resolved_voice = self.resolve_voice_key(voice)?.to_owned();
        let output = self.synthesize(text, Some(&resolved_voice), speed)?;
        let total_ms = started.elapsed().as_secs_f64() * 1_000.0;
        let audio_secs = if output.sample_rate > 0 {
            (output.samples.len() as f64) / f64::from(output.sample_rate)
        } else {
            0.0
        };
        let trace = TtsTurnTrace {
            text: text.to_owned(),
            normalized_text: text.to_owned(),
            voice: resolved_voice.clone(),
            speed,
            sample_rate: output.sample_rate,
            audio_duration_ms: audio_secs * 1_000.0,
            timings: TtsStageTimings {
                g2p_ms: 0.0,
                encoder_bert_ms: 0.0,
                prosody_ms: 0.0,
                vocoder_ms: total_ms,
                total_ms,
                rtf: if audio_secs > 0.0 {
                    (total_ms / 1_000.0) / audio_secs
                } else {
                    0.0
                },
            },
            g2p_words: Vec::new(),
            tokens: Vec::new(),
            style_vector: StyleVectorTrace {
                voice: resolved_voice,
                row_index: 0,
                timbre_128: Vec::new(),
                prosody_128: Vec::new(),
            },
            f0_curve_hz: Vec::new(),
            energy_curve: Vec::new(),
            waveform_peaks: compute_waveform_peaks(&output.samples, tts_engine::MAX_WAVEFORM_PEAKS),
        };
        Ok((output, trace))
    }

    /// Synthesizes `text` incrementally, invoking `on_chunk` with each
    /// post-processed `f32` PCM chunk as soon as it finishes synthesizing.
    ///
    /// Returning `false` from `on_chunk` cancels synthesis early so remaining
    /// chunks are not synthesized. The default implementation delegates to
    /// [`Self::synthesize`] and emits the full output as a single chunk.
    fn synthesize_streaming(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        on_chunk: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<usize, TtsError> {
        let output = self.synthesize(text, voice, speed)?;
        if output.samples.is_empty() {
            return Ok(0);
        }
        if on_chunk(&output.samples) {
            Ok(output.samples.len())
        } else {
            Ok(0)
        }
    }

    /// Streaming variant of [`Self::synthesize_with_trace`].
    fn synthesize_streaming_with_trace(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        on_chunk: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(usize, TtsTurnTrace), TtsError> {
        let (output, trace) = self.synthesize_with_trace(text, voice, speed)?;
        if output.samples.is_empty() {
            return Ok((0, trace));
        }
        let accepted = if on_chunk(&output.samples) {
            output.samples.len()
        } else {
            0
        };
        Ok((accepted, trace))
    }
}

impl Synthesizer for TtsEngine {
    fn model_name(&self) -> &str {
        Self::model_name(self)
    }

    fn sample_rate(&self) -> u32 {
        Self::sample_rate(self)
    }

    fn available_voices(&self) -> &[VoiceMeta] {
        Self::available_voices(self)
    }

    fn default_voice(&self) -> &str {
        Self::default_voice(self)
    }

    fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError> {
        Self::resolve_voice_key(self, voice)
    }

    fn metadata(&self) -> Option<TtsModelMetadata> {
        Some(Self::metadata(self))
    }

    fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<SynthesisOutput, TtsError> {
        Self::synthesize(self, text, voice, speed)
    }

    fn synthesize_with_trace(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<(SynthesisOutput, TtsTurnTrace), TtsError> {
        Self::synthesize_with_trace(self, text, voice, speed)
    }

    fn synthesize_streaming(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        on_chunk: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<usize, TtsError> {
        Self::synthesize_streaming(self, text, voice, speed, on_chunk)
    }

    fn synthesize_streaming_with_trace(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        on_chunk: &mut dyn FnMut(&[f32]) -> bool,
    ) -> Result<(usize, TtsTurnTrace), TtsError> {
        Self::synthesize_streaming_with_trace(self, text, voice, speed, on_chunk)
    }
}

/// Runtime configuration for the Wyoming TTS server.
#[derive(Debug, Clone)]
pub struct ServerConfig {
    /// Optional server-wide default voice override (falls back to engine's default voice).
    pub default_voice: Option<String>,
    /// Speech synthesis speed multiplier (`> 0.0`, finite).
    pub speed: f32,
    /// Number of mono samples per streamed `audio-chunk` event (`>= 1`).
    pub chunk_samples: usize,
    /// Maximum concurrent synthesis jobs allowed (`>= 1`).
    pub max_concurrent: usize,
}

impl Default for ServerConfig {
    fn default() -> Self {
        Self {
            default_voice: None,
            speed: DEFAULT_SPEED,
            chunk_samples: DEFAULT_CHUNK_SAMPLES,
            max_concurrent: DEFAULT_MAX_CONCURRENT,
        }
    }
}

/// Shared state across all accepted Wyoming TCP connections.
pub struct ServerState {
    synthesizer: Arc<dyn Synthesizer>,
    default_voice: Option<String>,
    speed: f32,
    chunk_samples: usize,
    semaphore: Arc<Semaphore>,
    info_event: WyomingEvent,
    trace_observer: Option<Arc<dyn TtsTraceObserver>>,
}

impl ServerState {
    /// Constructs a new [`ServerState`] wrapping `synthesizer` and `config`.
    #[must_use]
    pub fn new(synthesizer: Arc<dyn Synthesizer>, config: ServerConfig) -> Self {
        let info_event = build_tts_info(synthesizer.as_ref()).to_event();
        let chunk_samples = config.chunk_samples.max(1);
        let max_concurrent = config.max_concurrent.max(1);

        Self {
            synthesizer,
            default_voice: config.default_voice,
            speed: config.speed,
            chunk_samples,
            semaphore: Arc::new(Semaphore::new(max_concurrent)),
            info_event,
            trace_observer: None,
        }
    }

    /// Attaches an optional [`TtsTraceObserver`] invoked for live Wyoming synthesis turns
    /// whenever [`TtsTraceObserver::is_enabled`] returns `true`.
    #[must_use]
    pub fn with_trace_observer(mut self, observer: Arc<dyn TtsTraceObserver>) -> Self {
        self.trace_observer = Some(observer);
        self
    }

    /// Returns the underlying [`Synthesizer`] handle.
    #[must_use]
    pub const fn synthesizer(&self) -> &Arc<dyn Synthesizer> {
        &self.synthesizer
    }

    /// Returns the prebuilt Wyoming `info` event for this server.
    #[must_use]
    pub const fn info_event(&self) -> &WyomingEvent {
        &self.info_event
    }
}

/// Formats a Wyoming TTS voice description so UI dropdowns display the voice name
/// alongside a clean summary (e.g. `Edith — Elderly grandmother (female)`).
fn format_voice_description(name: &str, raw_description: &str) -> String {
    let trimmed = raw_description.trim();
    if trimmed.is_empty() {
        return format!("{name} English voice");
    }

    let cleaned = match (name.to_ascii_lowercase().as_str(), trimmed) {
        ("frank", s) => s.replace(" gravelly ", " "),
        ("edith", s) => s.replace(" soft ", " "),
        _ => trimmed.to_owned(),
    };

    if cleaned
        .to_ascii_lowercase()
        .starts_with(&name.to_ascii_lowercase())
    {
        cleaned
    } else {
        format!("{name} — {cleaned}")
    }
}

/// Builds the Wyoming [`Info`] descriptor advertising the loaded `KittenTTS` 2 model and voices.
#[must_use]
pub fn build_tts_info(synth: &dyn Synthesizer) -> Info {
    let version = env!("CARGO_PKG_VERSION").to_owned();
    let attribution = Attribution {
        name: KITTEN_ATTRIBUTION_NAME.to_owned(),
        url: KITTEN_ATTRIBUTION_URL.to_owned(),
    };

    let mut voices: Vec<TtsVoice> = synth
        .available_voices()
        .iter()
        .map(|meta| {
            let name = if meta.name.is_empty() {
                meta.key.clone()
            } else {
                meta.name.clone()
            };
            let description = format_voice_description(&name, &meta.description);
            TtsVoice {
                name,
                description,
                attribution: attribution.clone(),
                installed: true,
                version: Some(version.clone()),
                languages: vec!["en".to_owned()],
                speakers: None,
            }
        })
        .collect();

    if voices.is_empty() {
        let fallback = synth.default_voice().to_owned();
        voices.push(TtsVoice {
            name: fallback.clone(),
            description: format!("{fallback} English voice"),
            attribution: attribution.clone(),
            installed: true,
            version: Some(version.clone()),
            languages: vec!["en".to_owned()],
            speakers: None,
        });
    }

    Info {
        asr: Vec::new(),
        tts: vec![TtsProgram {
            name: "quickwah-tts".to_owned(),
            description: format!("Pure-Rust {} (Apache-2.0)", synth.model_name()),
            attribution,
            installed: true,
            version: Some(version),
            voices,
            supports_synthesize_streaming: None,
        }],
    }
}

/// Runs the Wyoming TTS TCP accept loop until `shutdown` signals `true` (or its sender is dropped),
/// draining in-flight connections gracefully.
pub async fn run_server(
    listener: TcpListener,
    state: Arc<ServerState>,
    shutdown: watch::Receiver<bool>,
) -> Result<()> {
    run_tcp_server(listener, shutdown, move |stream, peer| {
        let state = Arc::clone(&state);
        async move { handle_connection(stream, peer, state).await }
    })
    .await
}

fn is_supported_english_language(lang: &str) -> bool {
    let trimmed = lang.trim();
    if trimmed.is_empty() {
        return true;
    }
    trimmed.eq_ignore_ascii_case("en")
        || trimmed.get(..3).is_some_and(|prefix| {
            prefix.eq_ignore_ascii_case("en-") || prefix.eq_ignore_ascii_case("en_")
        })
}

fn tts_error_code(err: &TtsError) -> &'static str {
    match err {
        TtsError::UnknownVoice(_) => "unknown_voice",
        TtsError::InvalidParameter(_) => "invalid_parameter",
        TtsError::G2p(_) => "g2p_error",
        TtsError::Io { .. } | TtsError::InvalidConfig(_) | TtsError::InvalidWeights(_) => {
            "internal_error"
        }
    }
}

async fn handle_connection(
    stream: TcpStream,
    peer: SocketAddr,
    state: Arc<ServerState>,
) -> Result<()> {
    let (read_half, write_half) = stream.into_split();
    let mut reader = BufReader::new(read_half);
    let mut writer = BufWriter::new(write_half);

    while let Some(event) = read_event(&mut reader).await? {
        match event.event_type.as_str() {
            "describe" => {
                debug!(peer = %peer, "handling Wyoming describe");
                write_event(&mut writer, state.info_event()).await?;
            }
            "synthesize" => {
                handle_synthesize(&event, peer, &state, &mut writer).await?;
            }
            other => {
                debug!(peer = %peer, event_type = %other, "ignoring unsupported Wyoming event");
            }
        }
    }

    Ok(())
}

struct ValidatedSynthesize {
    text: String,
    resolved_voice: String,
}

fn validate_synthesize_request(
    event: &WyomingEvent,
    peer: SocketAddr,
    state: &ServerState,
) -> std::result::Result<ValidatedSynthesize, WyomingEvent> {
    let req = match SynthesizeRequest::from_event(event) {
        Ok(req) => req,
        Err(err) => {
            warn!(peer = %peer, error = %err, "invalid Wyoming synthesize request");
            return Err(build_error_event(&err.to_string(), Some("invalid_request")));
        }
    };

    if req.text.trim().is_empty() {
        warn!(peer = %peer, "rejecting empty synthesize text");
        return Err(build_error_event(
            "synthesize text must not be empty",
            Some("empty_text"),
        ));
    }

    if let Some(lang) = req
        .voice
        .as_ref()
        .and_then(|v| v.language.as_deref())
        .filter(|l| !l.trim().is_empty())
        && !is_supported_english_language(lang)
    {
        warn!(peer = %peer, language = %lang, "rejecting unsupported TTS language");
        return Err(build_error_event(
            &format!("unsupported language '{lang}'; only English ('en') is supported"),
            Some("unsupported_language"),
        ));
    }

    let requested_voice = req
        .voice
        .as_ref()
        .and_then(|v| v.name.as_deref())
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(state.default_voice.as_deref());

    let resolved_voice = match state.synthesizer.resolve_voice_key(requested_voice) {
        Ok(key) => key.to_owned(),
        Err(err) => {
            warn!(peer = %peer, voice = ?requested_voice, error = %err, "voice resolution failed");
            return Err(build_error_event(
                &err.to_string(),
                Some(tts_error_code(&err)),
            ));
        }
    };

    Ok(ValidatedSynthesize {
        text: req.text,
        resolved_voice,
    })
}

struct StreamMetrics {
    audio_started: bool,
    ttfa_ms: f64,
    chunks_sent: usize,
    total_samples: usize,
}

async fn stream_chunks_to_writer<W>(
    rx: &mut mpsc::Receiver<Vec<f32>>,
    writer: &mut W,
    format: AudioFormat,
    chunk_samples: usize,
    started: Instant,
) -> Result<StreamMetrics>
where
    W: AsyncWrite + Unpin,
{
    let mut metrics = StreamMetrics {
        audio_started: false,
        ttfa_ms: 0.0,
        chunks_sent: 0,
        total_samples: 0,
    };

    while let Some(samples) = rx.recv().await {
        if samples.is_empty() {
            continue;
        }
        if !metrics.audio_started {
            metrics.ttfa_ms = started.elapsed().as_secs_f64() * 1_000.0;
            write_event(writer, &build_audio_start_event(format, None)).await?;
            metrics.audio_started = true;
        }
        for chunk in samples.chunks(chunk_samples) {
            let pcm = f32_to_pcm16_le(chunk);
            write_event(writer, &build_audio_chunk_event(format, pcm, None)).await?;
            metrics.chunks_sent += 1;
        }
        metrics.total_samples += samples.len();
    }

    Ok(metrics)
}

fn spawn_synthesis_worker(
    state: &Arc<ServerState>,
    permit: tokio::sync::OwnedSemaphorePermit,
    text: String,
    voice: String,
    tx: mpsc::Sender<Vec<f32>>,
) -> tokio::task::JoinHandle<std::result::Result<usize, TtsError>> {
    let synth = Arc::clone(&state.synthesizer);
    let sample_rate = synth.sample_rate();
    let speed = state.speed;
    let active_observer = state
        .trace_observer
        .as_ref()
        .filter(|obs| obs.is_enabled())
        .cloned();
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        if let Some(observer) = active_observer {
            let mut captured_samples = Vec::new();
            let (total, trace) =
                synth.synthesize_streaming_with_trace(&text, Some(&voice), speed, &mut |pcm| {
                    captured_samples.extend_from_slice(pcm);
                    tx.blocking_send(pcm.to_vec()).is_ok()
                })?;
            let wav_bytes = samples_to_wav_bytes(&captured_samples, sample_rate);
            observer.on_tts_turn(trace, wav_bytes);
            Ok(total)
        } else {
            synth.synthesize_streaming(&text, Some(&voice), speed, &mut |pcm| {
                tx.blocking_send(pcm.to_vec()).is_ok()
            })
        }
    })
}

async fn handle_synthesize<W>(
    event: &WyomingEvent,
    peer: SocketAddr,
    state: &Arc<ServerState>,
    writer: &mut W,
) -> Result<()>
where
    W: AsyncWrite + Unpin,
{
    let ValidatedSynthesize {
        text,
        resolved_voice,
    } = match validate_synthesize_request(event, peer, state) {
        Ok(validated) => validated,
        Err(err_event) => {
            write_event(writer, &err_event).await?;
            return Ok(());
        }
    };

    let Ok(permit) = Arc::clone(&state.semaphore).acquire_owned().await else {
        let err_event = build_error_event("TTS server is shutting down", Some("server_error"));
        write_event(writer, &err_event).await?;
        return Ok(());
    };

    let sample_rate = state.synthesizer.sample_rate();
    let format = AudioFormat::new(sample_rate, 2, 1);
    let text_chars = text.chars().count();
    let text_for_log = text.clone();
    let started = Instant::now();

    let (tx, mut rx) = mpsc::channel::<Vec<f32>>(STREAM_CHANNEL_CAPACITY);
    let synth_handle = spawn_synthesis_worker(state, permit, text, resolved_voice.clone(), tx);

    let mut metrics = match stream_chunks_to_writer(
        &mut rx,
        writer,
        format,
        state.chunk_samples,
        started,
    )
    .await
    {
        Ok(metrics) => metrics,
        Err(err) => {
            drop(rx);
            let _ = synth_handle.await;
            return Err(err);
        }
    };

    match synth_handle.await {
        Ok(Ok(_)) => {}
        Ok(Err(err)) => {
            warn!(peer = %peer, voice = %resolved_voice, error = %err, "TTS synthesis failed");
            let err_event = build_error_event(&err.to_string(), Some(tts_error_code(&err)));
            write_event(writer, &err_event).await?;
            return Ok(());
        }
        Err(join_err) => {
            warn!(peer = %peer, voice = %resolved_voice, error = %join_err, "TTS worker task failed");
            let err_event =
                build_error_event("internal synthesis worker error", Some("internal_error"));
            write_event(writer, &err_event).await?;
            return Ok(());
        }
    }

    if !metrics.audio_started {
        metrics.ttfa_ms = started.elapsed().as_secs_f64() * 1_000.0;
        write_event(writer, &build_audio_start_event(format, None)).await?;
    }
    write_event(writer, &build_audio_stop_event(None)).await?;

    let elapsed_ms = started.elapsed().as_secs_f64() * 1_000.0;
    let audio_secs = (metrics.total_samples as f64) / f64::from(sample_rate);
    let rtf = if audio_secs > 0.0 {
        (elapsed_ms / 1_000.0) / audio_secs
    } else {
        0.0
    };

    info!(
        peer = %peer,
        voice = %resolved_voice,
        chars = text_chars,
        text = %text_for_log,
        samples = metrics.total_samples,
        sample_rate = sample_rate,
        chunks = metrics.chunks_sent,
        audio_secs = format_args!("{audio_secs:.2}"),
        ttfa_ms = format_args!("{:.1}", metrics.ttfa_ms),
        elapsed_ms = format_args!("{elapsed_ms:.1}"),
        rtf = format_args!("{rtf:.3}"),
        "synthesized and streamed Wyoming TTS audio"
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct DummySynth {
        voices: Vec<VoiceMeta>,
    }

    impl Synthesizer for DummySynth {
        fn model_name(&self) -> &'static str {
            "Kitten TTS 2 Pico"
        }

        fn sample_rate(&self) -> u32 {
            24_000
        }

        fn available_voices(&self) -> &[VoiceMeta] {
            &self.voices
        }

        fn default_voice(&self) -> &'static str {
            "eleanor"
        }

        fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError> {
            match voice {
                None | Some("") => Ok("eleanor"),
                Some(v) if v.eq_ignore_ascii_case("eleanor") => Ok("eleanor"),
                Some(v) => Err(TtsError::UnknownVoice(v.to_owned())),
            }
        }

        fn synthesize(
            &self,
            _text: &str,
            voice: Option<&str>,
            _speed: f32,
        ) -> Result<SynthesisOutput, TtsError> {
            let _ = self.resolve_voice_key(voice)?;
            Ok(SynthesisOutput {
                samples: vec![0.0, 0.5, -0.5],
                sample_rate: 24_000,
                durations: vec![1],
            })
        }
    }

    #[test]
    fn build_tts_info_populates_voices_and_attribution() {
        let synth = DummySynth {
            voices: vec![
                VoiceMeta {
                    key: "eleanor".to_owned(),
                    name: "Eleanor".to_owned(),
                    description: "Somber historian (female)".to_owned(),
                },
                VoiceMeta {
                    key: "edith".to_owned(),
                    name: "Edith".to_owned(),
                    description: "Elderly grandmother soft (female)".to_owned(),
                },
                VoiceMeta {
                    key: "frank".to_owned(),
                    name: "Frank".to_owned(),
                    description: "Grizzled war veteran gravelly (male)".to_owned(),
                },
                VoiceMeta {
                    key: "otis".to_owned(),
                    name: "Otis".to_owned(),
                    description: String::new(),
                },
            ],
        };

        let info = build_tts_info(&synth);
        assert_eq!(info.asr.len(), 0);
        assert_eq!(info.tts.len(), 1);
        let prog = &info.tts[0];
        assert_eq!(prog.name, "quickwah-tts");
        assert!(prog.installed);
        assert_eq!(prog.attribution.name, KITTEN_ATTRIBUTION_NAME);
        assert_eq!(prog.attribution.url, KITTEN_ATTRIBUTION_URL);
        assert!(prog.description.contains("Kitten TTS 2 Pico"));
        assert!(prog.description.contains("Apache-2.0"));
        assert_eq!(prog.voices.len(), 4);
        assert_eq!(prog.voices[0].name, "Eleanor");
        assert_eq!(
            prog.voices[0].description,
            "Eleanor — Somber historian (female)"
        );
        assert_eq!(prog.voices[0].languages, vec!["en"]);
        assert!(prog.voices[0].installed);
        assert_eq!(prog.voices[1].name, "Edith");
        assert_eq!(
            prog.voices[1].description,
            "Edith — Elderly grandmother (female)"
        );
        assert_eq!(prog.voices[2].name, "Frank");
        assert_eq!(
            prog.voices[2].description,
            "Frank — Grizzled war veteran (male)"
        );
        assert_eq!(prog.voices[3].name, "Otis");
        assert_eq!(prog.voices[3].description, "Otis English voice");
    }

    #[test]
    fn build_tts_info_falls_back_when_voice_list_is_empty() {
        let synth = DummySynth { voices: Vec::new() };
        let info = build_tts_info(&synth);
        assert_eq!(info.tts[0].voices.len(), 1);
        assert_eq!(info.tts[0].voices[0].name, "eleanor");
    }

    #[test]
    fn english_language_validation_handles_variants() {
        assert!(is_supported_english_language(""));
        assert!(is_supported_english_language("en"));
        assert!(is_supported_english_language("EN"));
        assert!(is_supported_english_language("en-US"));
        assert!(is_supported_english_language("en_GB"));
        assert!(!is_supported_english_language("fr"));
        assert!(!is_supported_english_language("de-DE"));
        assert!(!is_supported_english_language("english"));
    }

    struct CountingSynth {
        voices: Vec<VoiceMeta>,
        untraced_calls: std::sync::atomic::AtomicUsize,
        traced_calls: std::sync::atomic::AtomicUsize,
    }

    impl Synthesizer for CountingSynth {
        fn model_name(&self) -> &'static str {
            "Kitten TTS 2 Pico"
        }

        fn sample_rate(&self) -> u32 {
            24_000
        }

        fn available_voices(&self) -> &[VoiceMeta] {
            &self.voices
        }

        fn default_voice(&self) -> &'static str {
            "eleanor"
        }

        fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError> {
            match voice {
                None | Some("") => Ok("eleanor"),
                Some(v) if v.eq_ignore_ascii_case("eleanor") => Ok("eleanor"),
                Some(v) => Err(TtsError::UnknownVoice(v.to_owned())),
            }
        }

        fn synthesize(
            &self,
            _text: &str,
            voice: Option<&str>,
            _speed: f32,
        ) -> Result<SynthesisOutput, TtsError> {
            let _ = self.resolve_voice_key(voice)?;
            Ok(SynthesisOutput {
                samples: vec![0.0, 0.25, -0.25, 0.5],
                sample_rate: 24_000,
                durations: vec![1],
            })
        }

        fn synthesize_streaming(
            &self,
            text: &str,
            voice: Option<&str>,
            speed: f32,
            on_chunk: &mut dyn FnMut(&[f32]) -> bool,
        ) -> Result<usize, TtsError> {
            self.untraced_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let out = self.synthesize(text, voice, speed)?;
            if on_chunk(&out.samples) {
                Ok(out.samples.len())
            } else {
                Ok(0)
            }
        }

        fn synthesize_streaming_with_trace(
            &self,
            text: &str,
            voice: Option<&str>,
            speed: f32,
            on_chunk: &mut dyn FnMut(&[f32]) -> bool,
        ) -> Result<(usize, TtsTurnTrace), TtsError> {
            self.traced_calls
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            let (out, trace) = self.synthesize_with_trace(text, voice, speed)?;
            let accepted = if on_chunk(&out.samples) {
                out.samples.len()
            } else {
                0
            };
            Ok((accepted, trace))
        }
    }

    struct RecordingObserver {
        enabled: std::sync::atomic::AtomicBool,
        events: std::sync::Mutex<Vec<(TtsTurnTrace, Vec<u8>)>>,
    }

    impl TtsTraceObserver for RecordingObserver {
        fn is_enabled(&self) -> bool {
            self.enabled.load(std::sync::atomic::Ordering::SeqCst)
        }

        fn on_tts_turn(&self, trace: TtsTurnTrace, wav_bytes: Vec<u8>) {
            self.events.lock().unwrap().push((trace, wav_bytes));
        }
    }

    #[tokio::test]
    async fn trace_observer_is_zero_overhead_when_disabled_and_emits_wav_when_enabled() {
        use std::net::{IpAddr, Ipv4Addr};
        use std::sync::Mutex;
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use tokio::io::BufReader;

        let synth = Arc::new(CountingSynth {
            voices: vec![VoiceMeta {
                key: "eleanor".to_owned(),
                name: "Eleanor".to_owned(),
                description: "Test voice".to_owned(),
            }],
            untraced_calls: AtomicUsize::new(0),
            traced_calls: AtomicUsize::new(0),
        });
        let observer = Arc::new(RecordingObserver {
            enabled: AtomicBool::new(false),
            events: Mutex::new(Vec::new()),
        });
        let state = Arc::new(
            ServerState::new(
                Arc::clone(&synth) as Arc<dyn Synthesizer>,
                ServerConfig::default(),
            )
            .with_trace_observer(Arc::clone(&observer) as Arc<dyn TtsTraceObserver>),
        );
        let peer = SocketAddr::new(IpAddr::V4(Ipv4Addr::LOCALHOST), 12345);
        let mut data = serde_json::Map::new();
        data.insert(
            "text".to_owned(),
            serde_json::Value::String("Hello kitchen.".to_owned()),
        );
        let synth_event = WyomingEvent::with_data("synthesize", data);

        // 1. Disabled observer -> untraced streaming path, zero observer invocations.
        let mut wire_disabled = Vec::new();
        handle_synthesize(&synth_event, peer, &state, &mut wire_disabled)
            .await
            .expect("disabled handle_synthesize");
        assert_eq!(synth.untraced_calls.load(Ordering::SeqCst), 1);
        assert_eq!(synth.traced_calls.load(Ordering::SeqCst), 0);
        assert!(observer.events.lock().unwrap().is_empty());

        // 2. Enabled observer -> traced streaming path + observer receives trace & WAV bytes.
        observer.enabled.store(true, Ordering::SeqCst);
        let mut wire_enabled = Vec::new();
        handle_synthesize(&synth_event, peer, &state, &mut wire_enabled)
            .await
            .expect("enabled handle_synthesize");
        assert_eq!(synth.untraced_calls.load(Ordering::SeqCst), 1);
        assert_eq!(synth.traced_calls.load(Ordering::SeqCst), 1);

        {
            let recorded = observer.events.lock().unwrap();
            assert_eq!(recorded.len(), 1);
            let (trace, wav_bytes) = &recorded[0];
            assert_eq!(trace.text, "Hello kitchen.");
            assert_eq!(trace.voice, "eleanor");
            assert_eq!(trace.sample_rate, 24_000);
            assert_eq!(&wav_bytes[..4], b"RIFF");
            assert_eq!(&wav_bytes[8..12], b"WAVE");
            assert_eq!(wav_bytes.len(), 44 + 4 * 2);
        }

        // Verify valid Wyoming event sequence was still streamed to the TCP client.
        let mut reader = BufReader::new(wire_enabled.as_slice());
        let mut types = Vec::new();
        while let Some(ev) = read_event(&mut reader).await.expect("read wyoming event") {
            types.push(ev.event_type);
        }
        assert_eq!(types, vec!["audio-start", "audio-chunk", "audio-stop"]);
    }
}
