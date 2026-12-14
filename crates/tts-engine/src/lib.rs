//! Pure-Rust CPU inference engine for `KittenTTS` 2 (`nano` and `pico`) models.
//!
//! Sync, network-free, no FFI, with baseline x86-64 + runtime SIMD dispatch
//! (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback).

pub mod config;
pub(crate) mod conv1d_simd;
pub(crate) mod convt_adain_simd;
pub mod frontend;
pub(crate) mod gemm_simd;
pub(crate) mod int8_simd;
pub mod kernels;
pub mod model;
pub(crate) mod simd_math;
pub mod stft;
pub mod weights;
pub mod workspace;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};
use std::time::Instant;

use serde::Serialize;
use thiserror::Error;

pub use config::{
    AlbertConfig, ArchitectureConfig, ArchitectureSummary, DecoderConfig, RepoConfig, VoiceMeta,
    infer_model_tier,
};
pub use frontend::{
    EnglishFrontend, G2pWordTrace, INTER_CHUNK_GAP_SECS, postprocess_chunk, samples_to_pcm16,
    samples_to_wav_bytes,
};
pub use model::{ChunkTraceOutput, KittenModel, TraceOutputs};
pub use weights::{
    QuantizeModelDirStats, SafeTensors, SafeTensorsStats, VoicePack, quantize_model_dir,
    quantize_per_channel_i8, quantize_safetensors_to_int8,
};
pub use workspace::TtsWorkspace;

/// Maximum number of points retained in downsampled 80 Hz `F0` and `N` prosody curves.
pub const MAX_PROSODY_POINTS: usize = 320;

/// Maximum number of peak bins retained in `waveform_peaks`.
pub const MAX_WAVEFORM_PEAKS: usize = 240;

/// Audio samples per 40 Hz duration frame at 24 kHz (`600 / 24_000 = 25 ms`).
pub const SAMPLES_PER_DURATION_FRAME: usize = 600;

/// Maximum number of reusable [`TtsWorkspace`] instances retained in a [`TtsEngine`] pool.
const MAX_POOLED_WORKSPACES: usize = 4;

struct WorkspaceGuard<'a> {
    pool: &'a Mutex<Vec<TtsWorkspace>>,
    ws: Option<TtsWorkspace>,
}

impl<'a> WorkspaceGuard<'a> {
    fn acquire(pool: &'a Mutex<Vec<TtsWorkspace>>) -> Self {
        let ws = pool
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .pop()
            .unwrap_or_default();
        Self { pool, ws: Some(ws) }
    }

    fn get_mut(&mut self) -> &mut TtsWorkspace {
        self.ws.as_mut().expect("workspace present until drop")
    }
}

impl Drop for WorkspaceGuard<'_> {
    fn drop(&mut self) {
        if let Some(ws) = self.ws.take() {
            let mut guard = self.pool.lock().unwrap_or_else(PoisonError::into_inner);
            if guard.len() < MAX_POOLED_WORKSPACES {
                guard.push(ws);
            }
        }
    }
}

/// Errors produced by `tts-engine`.
#[derive(Debug, Error)]
pub enum TtsError {
    #[error("I/O error reading {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("invalid model config: {0}")]
    InvalidConfig(String),
    #[error("invalid model weights: {0}")]
    InvalidWeights(String),
    #[error("G2P error: {0}")]
    G2p(String),
    #[error("unknown voice '{0}'")]
    UnknownVoice(String),
    #[error("invalid parameter: {0}")]
    InvalidParameter(String),
}

/// Output of a text-to-speech synthesis call.
#[derive(Debug, Clone)]
pub struct SynthesisOutput {
    /// Synthesized mono audio samples in `[-1.0, 1.0]` at `sample_rate` Hz.
    pub samples: Vec<f32>,
    /// Output sample rate in Hz (24,000 for `KittenTTS` 2).
    pub sample_rate: u32,
    /// Per-token integer frame durations (concatenated across chunks).
    pub durations: Vec<usize>,
}

impl SynthesisOutput {
    /// Convert float32 samples into 16-bit signed PCM (`i16`).
    #[must_use]
    pub fn to_pcm16(&self) -> Vec<i16> {
        samples_to_pcm16(&self.samples)
    }

    /// Encode synthesized audio into a 44-byte RIFF/WAVE PCM16 LE byte buffer.
    #[must_use]
    pub fn to_wav_bytes(&self) -> Vec<u8> {
        samples_to_wav_bytes(&self.samples, self.sample_rate)
    }

    /// Duration of the synthesized audio in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f32 {
        (self.samples.len() as f32) / (self.sample_rate as f32)
    }
}

/// Read-only metadata summary for a loaded [`TtsEngine`].
#[derive(Debug, Clone, Serialize)]
pub struct TtsModelMetadata {
    /// Model name from `config.json` (e.g. `"Kitten TTS 2 Pico"`).
    pub model_name: String,
    /// Inferred model tier (`"pico"` or `"nano"`).
    pub tier: String,
    /// Total `.safetensors` file size in bytes.
    pub total_weight_bytes: u64,
    /// Total number of tensors in the weight container.
    pub total_tensors: usize,
    /// Number of quantized tensors (e.g. `I8`).
    pub quantized_tensors: usize,
    /// Number of FP32 (`F32`) tensors.
    pub fp32_tensors: usize,
    /// Output audio sample rate in Hz (`24000`).
    pub sample_rate: u32,
    /// Default voice key.
    pub default_voice: String,
    /// Available voice names/keys.
    pub available_voices: Vec<String>,
    /// Full voice metadata entries.
    pub voices: Vec<VoiceMeta>,
    /// Model architecture summary.
    pub architecture: ArchitectureSummary,
}

/// Per-stage wall-clock timing breakdown for a traced TTS synthesis turn.
#[derive(Debug, Clone, Copy, Default, Serialize)]
pub struct TtsStageTimings {
    /// Milliseconds spent in text normalization, G2P phonemization, and tokenization.
    pub g2p_ms: f64,
    /// Milliseconds spent in `TextEncoder` + `CustomAlbert` (PL-BERT) + `bert_encoder`.
    pub encoder_bert_ms: f64,
    /// Milliseconds spent in `ProsodyPredictor` (duration, alignment, `F0`, `N`).
    pub prosody_ms: f64,
    /// Milliseconds spent in `Decoder` + `Generator` (`ISTFTNet` vocoder).
    pub vocoder_ms: f64,
    /// Total synthesis latency in milliseconds.
    pub total_ms: f64,
    /// Real-time factor (`(total_ms / 1000) / audio_secs`).
    pub rtf: f64,
}

/// Time-aligned Misaki IPA token entry derived from 40 Hz integer durations.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AlignedTokenTrace {
    /// Vocabulary token ID (`0..178`).
    pub id: usize,
    /// Printable Misaki IPA symbol (or `"<bos>"`, `"…"`, `"<eos>"`).
    pub symbol: String,
    /// Predicted integer frame duration at 40 Hz (25 ms / 600 samples per frame at 24 kHz).
    pub duration_frames: usize,
    /// Token start timestamp in milliseconds.
    pub start_ms: f32,
    /// Token end timestamp in milliseconds.
    pub end_ms: f32,
}

/// Selected voice embedding row (`[256]`) split into timbre (`sa`) and prosody (`sp`) halves.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct StyleVectorTrace {
    /// Canonical voice key (e.g. `"eleanor"`).
    pub voice: String,
    /// Selected row index inside the `[510, 256]` voice embedding table.
    pub row_index: usize,
    /// First half of the style vector (`sa[..style_dim]`, 128 floats for `KittenTTS` 2).
    pub timbre_128: Vec<f32>,
    /// Second half of the style vector (`sp[style_dim..]`, 128 floats for `KittenTTS` 2).
    pub prosody_128: Vec<f32>,
}

/// Opt-in `KittenTTS` 2 X-Ray synthesis trace produced by [`TtsEngine::synthesize_with_trace`]
/// and [`TtsEngine::synthesize_streaming_with_trace`].
#[derive(Debug, Clone, Serialize)]
pub struct TtsTurnTrace {
    /// Original input text.
    pub text: String,
    /// Text after spoken-symbol normalization (e.g. `"72°F"` -> `"72 degrees Fahrenheit"`).
    pub normalized_text: String,
    /// Resolved canonical voice key.
    pub voice: String,
    /// Speech speed multiplier.
    pub speed: f32,
    /// Output sample rate in Hz (`24000`).
    pub sample_rate: u32,
    /// Total synthesized audio duration in milliseconds.
    pub audio_duration_ms: f64,
    /// Per-stage latency breakdown and real-time factor.
    pub timings: TtsStageTimings,
    /// Word-by-word G2P stage attribution trace.
    pub g2p_words: Vec<G2pWordTrace>,
    /// Aligned Misaki IPA token duration ribbon across all synthesized chunks.
    pub tokens: Vec<AlignedTokenTrace>,
    /// Voice style embedding vector split into timbre (`sa`) and prosody (`sp`).
    pub style_vector: StyleVectorTrace,
    /// Predicted 80 Hz fundamental frequency (`F0`, Hz) curve (downsampled to `<= 320` points).
    pub f0_curve_hz: Vec<f32>,
    /// Predicted 80 Hz energy (`N`) curve (downsampled to `<= 320` points).
    pub energy_curve: Vec<f32>,
    /// Output waveform envelope peaks (`<= 240` bins in `[-1.0, 1.0]`).
    pub waveform_peaks: Vec<f32>,
}

/// Build a concatenated timeline of aligned Misaki IPA tokens from per-chunk
/// `(token_ids, token_symbols, durations)` triples.
///
/// Each duration frame spans `SAMPLES_PER_DURATION_FRAME / sample_rate` seconds
/// (`25.0 ms` at 24 kHz). Chunks after the first are offset by `inter_chunk_gap_secs`.
#[must_use]
pub fn build_aligned_tokens(
    chunks: &[(&[usize], &[String], &[usize])],
    sample_rate: u32,
    inter_chunk_gap_secs: f32,
) -> Vec<AlignedTokenTrace> {
    let frame_ms = if sample_rate > 0 {
        (SAMPLES_PER_DURATION_FRAME as f32) * 1_000.0 / (sample_rate as f32)
    } else {
        25.0
    };
    let gap_ms = inter_chunk_gap_secs.max(0.0) * 1_000.0;
    let total_tokens: usize = chunks.iter().map(|(ids, _, _)| ids.len()).sum();
    let mut out = Vec::with_capacity(total_tokens);
    let mut cursor_ms = 0.0f32;

    for (chunk_idx, &(ids, syms, durs)) in chunks.iter().enumerate() {
        if chunk_idx > 0 && !out.is_empty() {
            cursor_ms += gap_ms;
        }
        let n = ids.len().min(syms.len()).min(durs.len());
        for i in 0..n {
            let dur_frames = durs[i];
            let start_ms = cursor_ms;
            let end_ms = start_ms + (dur_frames as f32) * frame_ms;
            cursor_ms = end_ms;
            out.push(AlignedTokenTrace {
                id: ids[i],
                symbol: syms[i].clone(),
                duration_frames: dur_frames,
                start_ms,
                end_ms,
            });
        }
    }
    out
}

/// Downsample a 1D curve (such as 80 Hz `F0` or `N`) to at most `max_points` using
/// contiguous bin averaging, sanitizing non-finite values to `0.0`.
#[must_use]
pub fn downsample_curve(values: &[f32], max_points: usize) -> Vec<f32> {
    if values.is_empty() || max_points == 0 {
        return Vec::new();
    }
    if values.len() <= max_points {
        return values
            .iter()
            .map(|&v| if v.is_finite() { v } else { 0.0 })
            .collect();
    }
    let len = values.len();
    let mut out = Vec::with_capacity(max_points);
    for i in 0..max_points {
        let start = i * len / max_points;
        let end = ((i + 1) * len / max_points).max(start + 1).min(len);
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for &v in &values[start..end] {
            if v.is_finite() {
                sum += f64::from(v);
                count += 1;
            }
        }
        let mean = if count > 0 {
            (sum / (count as f64)) as f32
        } else {
            0.0
        };
        out.push(mean);
    }
    out
}

/// Compute at most `max_bins` signed amplitude peak bins in `[-1.0, 1.0]` from an audio waveform.
#[must_use]
pub fn compute_waveform_peaks(samples: &[f32], max_bins: usize) -> Vec<f32> {
    if samples.is_empty() || max_bins == 0 {
        return Vec::new();
    }
    let bins = samples.len().min(max_bins);
    let len = samples.len();
    let mut peaks = Vec::with_capacity(bins);
    for i in 0..bins {
        let start = i * len / bins;
        let end = ((i + 1) * len / bins).max(start + 1).min(len);
        let mut best = 0.0f32;
        let mut best_abs = -1.0f32;
        for &raw in &samples[start..end] {
            let s = if raw.is_finite() {
                raw.clamp(-1.0, 1.0)
            } else {
                0.0
            };
            let a = s.abs();
            if a > best_abs {
                best_abs = a;
                best = s;
            }
        }
        peaks.push(best);
    }
    peaks
}

/// High-level pure-Rust `KittenTTS` 2 (`nano` or `pico`) English TTS engine.
pub struct TtsEngine {
    config: RepoConfig,
    architecture: ArchitectureConfig,
    weight_stats: SafeTensorsStats,
    model: KittenModel,
    frontend: EnglishFrontend,
    voices: HashMap<String, VoicePack>,
    voice_metas: Vec<VoiceMeta>,
    default_voice: String,
    sample_rate: u32,
    workspaces: Mutex<Vec<TtsWorkspace>>,
}

impl TtsEngine {
    /// Load a `KittenTTS` 2 English model directory containing `config.json`, `vocab.json`,
    /// `voices_en.npz`, and the FP32 `.safetensors` weights file.
    pub fn load_from_dir(model_dir: &Path) -> Result<Self, TtsError> {
        let config = RepoConfig::load(model_dir)?;
        let lang = "en";
        let lang_entry = config.languages.get(lang).ok_or_else(|| {
            TtsError::InvalidConfig(format!("language '{lang}' not in config.json"))
        })?;
        let model_entry = config.models.get(&lang_entry.model).ok_or_else(|| {
            TtsError::InvalidConfig(format!("model '{}' not in config.json", lang_entry.model))
        })?;

        let weights_path = model_dir.join(&lang_entry.weights_file);
        let st = SafeTensors::load(&weights_path)?;
        let weight_stats = st.stats();
        let architecture = model_entry.architecture.clone();
        let model = KittenModel::load(&st, &architecture)?;

        let vocab_path = model_dir.join(&config.vocab);
        let frontend = EnglishFrontend::load(&vocab_path)?;

        let voices_path = model_dir.join(&lang_entry.voices);
        let voices = weights::load_voices_npz(&voices_path)?;

        let voice_metas = config.voices.get(lang).cloned().unwrap_or_default();
        let default_voice = voice_metas
            .first()
            .map(|v| v.key.clone())
            .or_else(|| voices.keys().next().cloned())
            .ok_or_else(|| TtsError::InvalidConfig("no English voices found".to_owned()))?;
        let sample_rate = config.sample_rate;

        Ok(Self {
            config,
            architecture,
            weight_stats,
            model,
            frontend,
            voices,
            voice_metas,
            default_voice,
            sample_rate,
            workspaces: Mutex::new(Vec::new()),
        })
    }

    /// Repository / model name from `config.json`.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.config.name
    }

    /// Inferred model tier label (`"pico"` or `"nano"`).
    #[must_use]
    pub const fn tier(&self) -> &'static str {
        infer_model_tier(&self.architecture)
    }

    /// Full [`ArchitectureConfig`] loaded from `config.json`.
    #[must_use]
    pub const fn architecture(&self) -> &ArchitectureConfig {
        &self.architecture
    }

    /// Weight file size and quantized vs FP32 tensor counts.
    #[must_use]
    pub const fn weight_stats(&self) -> SafeTensorsStats {
        self.weight_stats
    }

    /// Total `.safetensors` weight file size in bytes.
    #[must_use]
    pub const fn total_weight_bytes(&self) -> u64 {
        self.weight_stats.total_bytes
    }

    /// Number of quantized (e.g. `I8`) tensors in the loaded weight file.
    #[must_use]
    pub const fn quantized_tensor_count(&self) -> usize {
        self.weight_stats.quantized_tensors
    }

    /// Number of FP32 (`F32`) tensors in the loaded weight file.
    #[must_use]
    pub const fn fp32_tensor_count(&self) -> usize {
        self.weight_stats.fp32_tensors
    }

    /// Build a complete serializable metadata snapshot of this engine.
    #[must_use]
    pub fn metadata(&self) -> TtsModelMetadata {
        let available_voices = if self.voice_metas.is_empty() {
            let mut keys: Vec<String> = self.voices.keys().cloned().collect();
            keys.sort();
            keys
        } else {
            self.voice_metas
                .iter()
                .map(|v| {
                    if v.name.is_empty() {
                        v.key.clone()
                    } else {
                        v.name.clone()
                    }
                })
                .collect()
        };
        TtsModelMetadata {
            model_name: self.config.name.clone(),
            tier: self.tier().to_owned(),
            total_weight_bytes: self.weight_stats.total_bytes,
            total_tensors: self.weight_stats.total_tensors,
            quantized_tensors: self.weight_stats.quantized_tensors,
            fp32_tensors: self.weight_stats.fp32_tensors,
            sample_rate: self.sample_rate,
            default_voice: self.default_voice.clone(),
            available_voices,
            voices: self.voice_metas.clone(),
            architecture: ArchitectureSummary::from(&self.architecture),
        }
    }

    /// Output sample rate in Hz (24,000).
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Available English voices metadata.
    #[must_use]
    pub fn available_voices(&self) -> &[VoiceMeta] {
        &self.voice_metas
    }

    /// Default voice key (e.g. `"eleanor"`).
    #[must_use]
    pub fn default_voice(&self) -> &str {
        &self.default_voice
    }

    /// Resolve a voice name, key, or description (case-insensitive) to its pack key.
    pub fn resolve_voice_key(&self, voice: Option<&str>) -> Result<&str, TtsError> {
        let Some(query) = voice else {
            return Ok(&self.default_voice);
        };
        let q = query.trim();
        if q.is_empty() {
            return Ok(&self.default_voice);
        }
        let q_lower = q.to_lowercase();
        if let Some((k, _)) = self.voices.get_key_value(&q_lower) {
            return Ok(k.as_str());
        }
        for meta in &self.voice_metas {
            if meta.key.eq_ignore_ascii_case(q)
                || meta.name.eq_ignore_ascii_case(q)
                || meta.description.eq_ignore_ascii_case(q)
            {
                return Ok(meta.key.as_str());
            }
        }
        Err(TtsError::UnknownVoice(query.to_owned()))
    }

    /// Access a voice pack by resolved key.
    pub fn voice_pack(&self, voice: Option<&str>) -> Result<&VoicePack, TtsError> {
        let key = self.resolve_voice_key(voice)?;
        self.voices
            .get(key)
            .ok_or_else(|| TtsError::UnknownVoice(key.to_owned()))
    }

    /// Synthesize English text to 24 kHz mono float32 audio.
    pub fn synthesize(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<SynthesisOutput, TtsError> {
        let mut samples = Vec::new();
        let mut durations = Vec::new();
        self.synthesize_chunks_inner(text, voice, speed, |pcm, durs| {
            samples.extend_from_slice(pcm);
            durations.extend_from_slice(durs);
            true
        })?;
        Ok(SynthesisOutput {
            samples,
            sample_rate: self.sample_rate,
            durations,
        })
    }

    /// Synthesize English text incrementally, invoking `on_chunk` with each
    /// post-processed `f32` PCM chunk (24 kHz mono in `[-1.0, 1.0]`) as soon as
    /// that chunk finishes synthesizing.
    ///
    /// Returning `false` from `on_chunk` cancels synthesis immediately so
    /// remaining chunks are not synthesized (for example, when a streaming
    /// client disconnects).
    ///
    /// Concatenating all slices passed to `on_chunk` is bit-identical to
    /// [`Self::synthesize`]'s `samples`. Returns the total number of samples
    /// accepted by `on_chunk` (those for which `on_chunk` returned `true`).
    pub fn synthesize_streaming<F>(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        mut on_chunk: F,
    ) -> Result<usize, TtsError>
    where
        F: FnMut(&[f32]) -> bool,
    {
        self.synthesize_chunks_inner(text, voice, speed, |pcm, _durs| {
            if pcm.is_empty() { true } else { on_chunk(pcm) }
        })
    }

    fn synthesize_chunks_inner<F>(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        mut on_chunk: F,
    ) -> Result<usize, TtsError>
    where
        F: FnMut(&[f32], &[usize]) -> bool,
    {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(TtsError::InvalidParameter(format!(
                "speed must be positive and finite, got {speed}"
            )));
        }
        let pack = self.voice_pack(voice)?;
        let trimmed = text.trim();
        let mut chunks = Vec::new();
        if !trimmed.is_empty() {
            for sent in crate::frontend::split_sentences(trimmed) {
                chunks.extend(self.frontend.phonemize_chunks(sent));
            }
        }
        if chunks.is_empty() {
            return Ok(0);
        }

        let mut ws_guard = WorkspaceGuard::acquire(&self.workspaces);
        let gap_samples = ((self.sample_rate as f32) * INTER_CHUNK_GAP_SECS).round() as usize;
        let mut gap_buf = Vec::new();
        let mut total_samples = 0_usize;

        for (idx, ps) in chunks.iter().enumerate() {
            let tokens = self.frontend.tokenize_phonemes(ps);
            let style = pack.style_for_tokens(tokens.len());
            let (raw_wav, durs) = self.model.forward_with_workspace(
                &tokens,
                style,
                speed,
                false,
                0x517C_C1B7_2722_0A95 + idx as u64,
                ws_guard.get_mut(),
            );
            let chunk_wav = postprocess_chunk(&raw_wav, &durs, idx == 0);
            let slice: &[f32] = if idx > 0 && !chunk_wav.is_empty() {
                gap_buf.clear();
                gap_buf.resize(gap_samples, 0.0);
                gap_buf.extend_from_slice(&chunk_wav);
                &gap_buf
            } else {
                &chunk_wav
            };
            if !on_chunk(slice, &durs) {
                break;
            }
            total_samples += slice.len();
        }

        Ok(total_samples)
    }

    /// Synthesize English text with full opt-in X-Ray tracing (stage timings, G2P word
    /// stage attribution, aligned Misaki IPA token durations, style vector split, 80 Hz
    /// `F0` / `N` prosody curves, and output waveform peaks).
    ///
    /// Produces bit-identical audio samples and durations to [`Self::synthesize`].
    pub fn synthesize_with_trace(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
    ) -> Result<(SynthesisOutput, TtsTurnTrace), TtsError> {
        let mut samples = Vec::new();
        let mut durations = Vec::new();
        let (_, trace) = self.synthesize_chunks_traced_inner(text, voice, speed, |pcm, durs| {
            samples.extend_from_slice(pcm);
            durations.extend_from_slice(durs);
            true
        })?;
        Ok((
            SynthesisOutput {
                samples,
                sample_rate: self.sample_rate,
                durations,
            },
            trace,
        ))
    }

    /// Streaming variant of [`Self::synthesize_with_trace`] that emits each post-processed
    /// `f32` PCM chunk to `on_chunk` as soon as it finishes synthesizing while also building
    /// a [`TtsTurnTrace`].
    pub fn synthesize_streaming_with_trace<F>(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        mut on_chunk: F,
    ) -> Result<(usize, TtsTurnTrace), TtsError>
    where
        F: FnMut(&[f32]) -> bool,
    {
        self.synthesize_chunks_traced_inner(text, voice, speed, |pcm, _durs| {
            if pcm.is_empty() { true } else { on_chunk(pcm) }
        })
    }

    #[allow(clippy::too_many_lines)]
    fn synthesize_chunks_traced_inner<F>(
        &self,
        text: &str,
        voice: Option<&str>,
        speed: f32,
        mut on_chunk: F,
    ) -> Result<(usize, TtsTurnTrace), TtsError>
    where
        F: FnMut(&[f32], &[usize]) -> bool,
    {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(TtsError::InvalidParameter(format!(
                "speed must be positive and finite, got {speed}"
            )));
        }
        let resolved_voice = self.resolve_voice_key(voice)?.to_owned();
        let pack = self
            .voices
            .get(&resolved_voice)
            .ok_or_else(|| TtsError::UnknownVoice(resolved_voice.clone()))?;

        let synth_started = Instant::now();
        let g2p_started = Instant::now();
        let trimmed = text.trim();
        let mut chunks = Vec::new();
        if !trimmed.is_empty() {
            for sent in crate::frontend::split_sentences(trimmed) {
                chunks.extend(self.frontend.phonemize_chunks(sent));
            }
        }
        let g2p_ms = g2p_started.elapsed().as_secs_f64() * 1_000.0;

        if chunks.is_empty() {
            let total_ms = synth_started.elapsed().as_secs_f64() * 1_000.0;
            let (row_index, style_slice) = pack.style_row_for_tokens(0);
            let (timbre_128, prosody_128) = VoicePack::split_style(style_slice);
            let normalized_text = crate::frontend::normalize_tts_text(text);
            return Ok((
                0,
                TtsTurnTrace {
                    text: text.to_owned(),
                    normalized_text,
                    voice: resolved_voice.clone(),
                    speed,
                    sample_rate: self.sample_rate,
                    audio_duration_ms: 0.0,
                    timings: TtsStageTimings {
                        g2p_ms,
                        encoder_bert_ms: 0.0,
                        prosody_ms: 0.0,
                        vocoder_ms: 0.0,
                        total_ms,
                        rtf: 0.0,
                    },
                    g2p_words: Vec::new(),
                    tokens: Vec::new(),
                    style_vector: StyleVectorTrace {
                        voice: resolved_voice,
                        row_index,
                        timbre_128,
                        prosody_128,
                    },
                    f0_curve_hz: Vec::new(),
                    energy_curve: Vec::new(),
                    waveform_peaks: Vec::new(),
                },
            ));
        }

        let mut ws_guard = WorkspaceGuard::acquire(&self.workspaces);
        let gap_samples = ((self.sample_rate as f32) * INTER_CHUNK_GAP_SECS).round() as usize;
        let gap_frames_80hz = (INTER_CHUNK_GAP_SECS * 80.0).round() as usize;
        let mut gap_buf = Vec::new();
        let mut total_samples = 0_usize;
        let mut all_emitted_samples = Vec::new();

        let mut encoder_bert_ms = 0.0f64;
        let mut prosody_ms = 0.0f64;
        let mut vocoder_ms = 0.0f64;
        let mut f0_all = Vec::new();
        let mut n_all = Vec::new();
        let mut chunk_token_data: Vec<(Vec<usize>, Vec<String>, Vec<usize>)> =
            Vec::with_capacity(chunks.len());
        let mut first_style: Option<(usize, Vec<f32>, Vec<f32>)> = None;

        for (idx, ps) in chunks.iter().enumerate() {
            let (tokens, symbols) = self.frontend.tokenize_phonemes_with_symbols(ps);
            let (row_index, style) = pack.style_row_for_tokens(tokens.len());
            if first_style.is_none() {
                let (sa, sp) = VoicePack::split_style(style);
                first_style = Some((row_index, sa, sp));
            }
            let chunk_trace = self.model.forward_with_workspace_traced(
                &tokens,
                style,
                speed,
                false,
                0x517C_C1B7_2722_0A95 + idx as u64,
                ws_guard.get_mut(),
            );
            encoder_bert_ms += chunk_trace.encoder_bert_ms;
            prosody_ms += chunk_trace.prosody_ms;
            vocoder_ms += chunk_trace.vocoder_ms;

            let chunk_wav = postprocess_chunk(&chunk_trace.wav, &chunk_trace.durations, idx == 0);
            let slice: &[f32] = if idx > 0 && !chunk_wav.is_empty() {
                gap_buf.clear();
                gap_buf.resize(gap_samples, 0.0);
                gap_buf.extend_from_slice(&chunk_wav);
                &gap_buf
            } else {
                &chunk_wav
            };
            if idx > 0 && !chunk_wav.is_empty() && !f0_all.is_empty() {
                f0_all.resize(f0_all.len() + gap_frames_80hz, 0.0);
                n_all.resize(n_all.len() + gap_frames_80hz, 0.0);
            }
            f0_all.extend_from_slice(&chunk_trace.f0);
            n_all.extend_from_slice(&chunk_trace.n);
            chunk_token_data.push((tokens, symbols, chunk_trace.durations));

            let keep_going = on_chunk(slice, &chunk_token_data.last().unwrap().2);
            if keep_going {
                total_samples += slice.len();
                all_emitted_samples.extend_from_slice(slice);
            } else {
                break;
            }
        }

        let total_ms = synth_started.elapsed().as_secs_f64() * 1_000.0;
        let audio_secs = if self.sample_rate > 0 {
            (total_samples as f64) / f64::from(self.sample_rate)
        } else {
            0.0
        };
        let audio_duration_ms = audio_secs * 1_000.0;
        let rtf = if audio_secs > 0.0 {
            (total_ms / 1_000.0) / audio_secs
        } else {
            0.0
        };

        // Run diagnostic word-level G2P stage attribution after timing synthesis so
        // first-call lazy probe initialization does not inflate reported synthesis latency.
        let (normalized_text, g2p_words) = self.frontend.trace_g2p_words(text);

        let chunk_refs: Vec<(&[usize], &[String], &[usize])> = chunk_token_data
            .iter()
            .map(|(ids, syms, durs)| (ids.as_slice(), syms.as_slice(), durs.as_slice()))
            .collect();
        let aligned_tokens =
            build_aligned_tokens(&chunk_refs, self.sample_rate, INTER_CHUNK_GAP_SECS);

        let (row_index, timbre_128, prosody_128) = first_style.unwrap_or_else(|| {
            let (idx, s) = pack.style_row_for_tokens(0);
            let (sa, sp) = VoicePack::split_style(s);
            (idx, sa, sp)
        });

        let trace = TtsTurnTrace {
            text: text.to_owned(),
            normalized_text,
            voice: resolved_voice.clone(),
            speed,
            sample_rate: self.sample_rate,
            audio_duration_ms,
            timings: TtsStageTimings {
                g2p_ms,
                encoder_bert_ms,
                prosody_ms,
                vocoder_ms,
                total_ms,
                rtf,
            },
            g2p_words,
            tokens: aligned_tokens,
            style_vector: StyleVectorTrace {
                voice: resolved_voice,
                row_index,
                timbre_128,
                prosody_128,
            },
            f0_curve_hz: downsample_curve(&f0_all, MAX_PROSODY_POINTS),
            energy_curve: downsample_curve(&n_all, MAX_PROSODY_POINTS),
            waveform_peaks: compute_waveform_peaks(&all_emitted_samples, MAX_WAVEFORM_PEAKS),
        };

        Ok((total_samples, trace))
    }

    /// Low-level synthesis directly from pre-tokenized IDs (`[0] + ids + [10, 0]`) with
    /// optional deterministic `zero_noise` mode for exact golden-parity verification.
    pub fn synthesize_tokens(
        &self,
        tokens: &[usize],
        voice: Option<&str>,
        speed: f32,
        zero_noise: bool,
    ) -> Result<TraceOutputs, TtsError> {
        if !speed.is_finite() || speed <= 0.0 {
            return Err(TtsError::InvalidParameter(format!(
                "speed must be positive and finite, got {speed}"
            )));
        }
        let pack = self.voice_pack(voice)?;
        let style = pack.style_for_tokens(tokens.len());
        Ok(self
            .model
            .forward_with_trace(tokens, style, speed, zero_noise, 0))
    }

    /// Access the underlying `KittenModel` (for advanced/testing use).
    #[must_use]
    pub const fn model(&self) -> &KittenModel {
        &self.model
    }

    /// Access the English frontend (for testing G2P/tokenization directly).
    #[must_use]
    pub const fn frontend(&self) -> &EnglishFrontend {
        &self.frontend
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{AlbertConfig, DecoderConfig};
    use crate::stft::SimpleRng;

    struct SyntheticBuilder {
        rng: SimpleRng,
        header_entries: Vec<String>,
        data: Vec<u8>,
    }

    impl SyntheticBuilder {
        fn new(seed: u64) -> Self {
            Self {
                rng: SimpleRng::new(seed),
                header_entries: Vec::new(),
                data: Vec::new(),
            }
        }

        fn add_tensor(&mut self, name: &str, shape: &[usize], scale: f32) {
            let count: usize = shape.iter().product();
            let start = self.data.len();
            self.data.reserve(count * 4);
            for _ in 0..count {
                let v = (self.rng.uniform01() - 0.5) * 2.0 * scale;
                self.data.extend_from_slice(&v.to_le_bytes());
            }
            let end = self.data.len();
            let shape_str = shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }

        fn add_const(&mut self, name: &str, shape: &[usize], val: f32) {
            let count: usize = shape.iter().product();
            let start = self.data.len();
            self.data.reserve(count * 4);
            for _ in 0..count {
                self.data.extend_from_slice(&val.to_le_bytes());
            }
            let end = self.data.len();
            let shape_str = shape
                .iter()
                .map(ToString::to_string)
                .collect::<Vec<_>>()
                .join(",");
            self.header_entries.push(format!(
                "\"{name}\":{{\"dtype\":\"F32\",\"shape\":[{shape_str}],\"data_offsets\":[{start},{end}]}}"
            ));
        }

        fn add_linear(&mut self, prefix: &str, out_dim: usize, in_dim: usize, has_bias: bool) {
            self.add_tensor(&format!("{prefix}.weight"), &[out_dim, in_dim], 0.15);
            if has_bias {
                self.add_tensor(&format!("{prefix}.bias"), &[out_dim], 0.05);
            }
        }

        fn add_conv_wn(
            &mut self,
            prefix: &str,
            c_out: usize,
            c_in: usize,
            k: usize,
            has_bias: bool,
        ) {
            self.add_const(&format!("{prefix}.weight_g"), &[c_out, 1, 1], 0.5);
            self.add_tensor(&format!("{prefix}.weight_v"), &[c_out, c_in, k], 0.15);
            if has_bias {
                self.add_tensor(&format!("{prefix}.bias"), &[c_out], 0.05);
            }
        }

        fn add_conv_plain(&mut self, prefix: &str, c_out: usize, c_in: usize, k: usize) {
            self.add_tensor(&format!("{prefix}.weight"), &[c_out, c_in, k], 0.15);
            self.add_tensor(&format!("{prefix}.bias"), &[c_out], 0.05);
        }

        fn add_conv_t_wn(
            &mut self,
            prefix: &str,
            c_in: usize,
            c_out: usize,
            k: usize,
            groups: usize,
        ) {
            self.add_const(&format!("{prefix}.weight_g"), &[c_in, 1, 1], 0.5);
            self.add_tensor(
                &format!("{prefix}.weight_v"),
                &[c_in, c_out / groups, k],
                0.15,
            );
            self.add_tensor(&format!("{prefix}.bias"), &[c_out], 0.05);
        }

        fn add_bilstm(&mut self, prefix: &str, in_size: usize, h_size: usize) {
            let g4 = 4 * h_size;
            for suffix in ["", "_reverse"] {
                self.add_tensor(
                    &format!("{prefix}.weight_ih_l0{suffix}"),
                    &[g4, in_size],
                    0.1,
                );
                self.add_tensor(
                    &format!("{prefix}.weight_hh_l0{suffix}"),
                    &[g4, h_size],
                    0.1,
                );
                self.add_tensor(&format!("{prefix}.bias_ih_l0{suffix}"), &[g4], 0.05);
                self.add_tensor(&format!("{prefix}.bias_hh_l0{suffix}"), &[g4], 0.05);
            }
        }

        fn add_adain1d(&mut self, prefix: &str, style_dim: usize, channels: usize) {
            self.add_linear(&format!("{prefix}.fc"), 2 * channels, style_dim, true);
        }

        fn add_adain_res_blk(
            &mut self,
            prefix: &str,
            dim_in: usize,
            dim_out: usize,
            style_dim: usize,
            upsample: bool,
        ) {
            self.add_adain1d(&format!("{prefix}.norm1"), style_dim, dim_in);
            self.add_adain1d(&format!("{prefix}.norm2"), style_dim, dim_out);
            if upsample {
                self.add_conv_t_wn(&format!("{prefix}.pool"), dim_in, dim_in, 3, dim_in);
            }
            self.add_conv_wn(&format!("{prefix}.conv1"), dim_out, dim_in, 3, true);
            self.add_conv_wn(&format!("{prefix}.conv2"), dim_out, dim_out, 3, true);
            if dim_in != dim_out {
                self.add_conv_wn(&format!("{prefix}.conv1x1"), dim_out, dim_in, 1, false);
            }
        }

        fn add_adain_res_block1(
            &mut self,
            prefix: &str,
            channels: usize,
            kernel_size: usize,
            num_dilations: usize,
            style_dim: usize,
        ) {
            for idx in 0..num_dilations {
                self.add_conv_wn(
                    &format!("{prefix}.convs1.{idx}"),
                    channels,
                    channels,
                    kernel_size,
                    true,
                );
                self.add_conv_wn(
                    &format!("{prefix}.convs2.{idx}"),
                    channels,
                    channels,
                    kernel_size,
                    true,
                );
                self.add_adain1d(&format!("{prefix}.adain1.{idx}"), style_dim, channels);
                self.add_adain1d(&format!("{prefix}.adain2.{idx}"), style_dim, channels);
                self.add_const(&format!("{prefix}.alpha1.{idx}"), &[1, channels, 1], 1.0);
                self.add_const(&format!("{prefix}.alpha2.{idx}"), &[1, channels, 1], 1.0);
            }
        }

        fn finish(self) -> SafeTensors {
            let hdr = format!("{{{}}}", self.header_entries.join(","));
            let mut bytes = (hdr.len() as u64).to_le_bytes().to_vec();
            bytes.extend_from_slice(hdr.as_bytes());
            bytes.extend_from_slice(&self.data);
            SafeTensors::from_bytes(bytes).expect("parse synthetic safetensors")
        }
    }

    fn synthetic_arch(num_kernels: usize) -> ArchitectureConfig {
        let resblock_kernel_sizes = match num_kernels {
            2 => vec![3, 5],
            _ => vec![3, 5, 7],
        };
        let resblock_dilation_sizes = vec![vec![1, 3]; resblock_kernel_sizes.len()];
        ArchitectureConfig {
            hidden_dim: 8,
            n_layer: 2,
            n_token: 32,
            n_mels: 80,
            style_dim: 4,
            max_dur: 4,
            text_encoder_kernel_size: 3,
            decoder: DecoderConfig {
                decoder_type: "istftnet_mini_2".to_owned(),
                resblock_kernel_sizes,
                upsample_rates: vec![2, 2],
                upsample_initial_channel: 16,
                resblock_dilation_sizes,
                upsample_kernel_sizes: vec![4, 4],
                gen_istft_n_fft: 8,
                gen_istft_hop_size: 2,
            },
            albert: AlbertConfig {
                vocab_size: 32,
                embedding_size: 4,
                hidden_size: 8,
                num_hidden_layers: 2,
                num_hidden_groups: 1,
                num_attention_heads: 2,
                intermediate_size: 12,
                max_position_embeddings: 64,
                type_vocab_size: 2,
                layer_norm_eps: 1e-5,
            },
        }
    }

    #[allow(clippy::many_single_char_names, clippy::too_many_lines)]
    fn build_synthetic_model(cfg: &ArchitectureConfig, seed: u64) -> KittenModel {
        let mut b = SyntheticBuilder::new(seed);
        let h = cfg.hidden_dim;
        let s = cfg.style_dim;
        let a = &cfg.albert;
        let dec = &cfg.decoder;
        let c0 = dec.upsample_initial_channel;

        // TextEncoder
        b.add_tensor("text_encoder.embedding.weight", &[cfg.n_token, h], 0.2);
        for i in 0..cfg.n_layer {
            b.add_conv_wn(
                &format!("text_encoder.cnn.{i}.0"),
                h,
                h,
                cfg.text_encoder_kernel_size,
                true,
            );
            b.add_const(&format!("text_encoder.cnn.{i}.1.gamma"), &[h], 1.0);
            b.add_const(&format!("text_encoder.cnn.{i}.1.beta"), &[h], 0.0);
        }
        b.add_bilstm("text_encoder.lstm", h, h / 2);

        // ALBERT
        b.add_tensor(
            "bert.embeddings.word_embeddings.weight",
            &[a.vocab_size, a.embedding_size],
            0.2,
        );
        b.add_tensor(
            "bert.embeddings.position_embeddings.weight",
            &[a.max_position_embeddings, a.embedding_size],
            0.1,
        );
        b.add_tensor(
            "bert.embeddings.token_type_embeddings.weight",
            &[a.type_vocab_size, a.embedding_size],
            0.05,
        );
        b.add_const("bert.embeddings.LayerNorm.weight", &[a.embedding_size], 1.0);
        b.add_const("bert.embeddings.LayerNorm.bias", &[a.embedding_size], 0.0);
        b.add_linear(
            "bert.encoder.embedding_hidden_mapping_in",
            a.hidden_size,
            a.embedding_size,
            true,
        );
        let p = "bert.encoder.albert_layer_groups.0.albert_layers.0";
        b.add_linear(
            &format!("{p}.attention.query"),
            a.hidden_size,
            a.hidden_size,
            true,
        );
        b.add_linear(
            &format!("{p}.attention.key"),
            a.hidden_size,
            a.hidden_size,
            true,
        );
        b.add_linear(
            &format!("{p}.attention.value"),
            a.hidden_size,
            a.hidden_size,
            true,
        );
        b.add_linear(
            &format!("{p}.attention.dense"),
            a.hidden_size,
            a.hidden_size,
            true,
        );
        b.add_const(
            &format!("{p}.attention.LayerNorm.weight"),
            &[a.hidden_size],
            1.0,
        );
        b.add_const(
            &format!("{p}.attention.LayerNorm.bias"),
            &[a.hidden_size],
            0.0,
        );
        b.add_linear(
            &format!("{p}.ffn"),
            a.intermediate_size,
            a.hidden_size,
            true,
        );
        b.add_linear(
            &format!("{p}.ffn_output"),
            a.hidden_size,
            a.intermediate_size,
            true,
        );
        b.add_const(
            &format!("{p}.full_layer_layer_norm.weight"),
            &[a.hidden_size],
            1.0,
        );
        b.add_const(
            &format!("{p}.full_layer_layer_norm.bias"),
            &[a.hidden_size],
            0.0,
        );
        b.add_linear("bert_encoder", h, a.hidden_size, true);

        // ProsodyPredictor
        for i in 0..cfg.n_layer {
            b.add_bilstm(
                &format!("predictor.text_encoder.lstms.{}", 2 * i),
                h + s,
                h / 2,
            );
            b.add_linear(
                &format!("predictor.text_encoder.lstms.{}.fc", 2 * i + 1),
                2 * h,
                s,
                true,
            );
        }
        b.add_bilstm("predictor.lstm", h + s, h / 2);
        b.add_linear("predictor.duration_proj.linear_layer", cfg.max_dur, h, true);
        b.add_bilstm("predictor.shared", h + s, h / 2);
        for name in ["F0", "N"] {
            b.add_adain_res_blk(&format!("predictor.{name}.0"), h, h, s, false);
            b.add_adain_res_blk(&format!("predictor.{name}.1"), h, h / 2, s, true);
            b.add_adain_res_blk(&format!("predictor.{name}.2"), h / 2, h / 2, s, false);
        }
        b.add_conv_plain("predictor.F0_proj", 1, h / 2, 1);
        b.add_conv_plain("predictor.N_proj", 1, h / 2, 1);

        // Decoder
        b.add_conv_wn("decoder.F0_conv", 1, 1, 3, true);
        b.add_conv_wn("decoder.N_conv", 1, 1, 3, true);
        b.add_conv_wn("decoder.asr_res.0", 64, h, 1, true);
        b.add_adain_res_blk("decoder.encode", h + 2, c0, s, false);
        for i in 0..4 {
            b.add_adain_res_blk(&format!("decoder.decode.{i}"), c0 + 2 + 64, c0, s, i == 3);
        }

        // Generator
        b.add_tensor("decoder.generator.m_source.l_linear.weight", &[1, 9], 0.15);
        b.add_tensor("decoder.generator.m_source.l_linear.bias", &[1], 0.05);
        let num_ups = dec.upsample_rates.len();
        let num_kernels = dec.resblock_kernel_sizes.len();
        let mut last_ch = c0;
        for i in 0..num_ups {
            let k = dec.upsample_kernel_sizes[i];
            let c_in = c0 >> i;
            let c_out = c0 >> (i + 1);
            last_ch = c_out;
            b.add_conv_t_wn(&format!("decoder.generator.ups.{i}"), c_in, c_out, k, 1);
            for j in 0..num_kernels {
                let rb_idx = i * num_kernels + j;
                b.add_adain_res_block1(
                    &format!("decoder.generator.resblocks.{rb_idx}"),
                    c_out,
                    dec.resblock_kernel_sizes[j],
                    dec.resblock_dilation_sizes[j].len(),
                    s,
                );
            }
            if i + 1 < num_ups {
                let stride_f0: usize = dec.upsample_rates[i + 1..].iter().product();
                b.add_conv_plain(
                    &format!("decoder.generator.noise_convs.{i}"),
                    c_out,
                    dec.gen_istft_n_fft + 2,
                    stride_f0 * 2,
                );
                b.add_adain_res_block1(&format!("decoder.generator.noise_res.{i}"), c_out, 7, 3, s);
            } else {
                b.add_conv_plain(
                    &format!("decoder.generator.noise_convs.{i}"),
                    c_out,
                    dec.gen_istft_n_fft + 2,
                    1,
                );
                b.add_adain_res_block1(
                    &format!("decoder.generator.noise_res.{i}"),
                    c_out,
                    11,
                    3,
                    s,
                );
            }
        }
        b.add_conv_wn(
            "decoder.generator.conv_post",
            dec.gen_istft_n_fft + 2,
            last_ch,
            7,
            true,
        );

        let st = b.finish();
        KittenModel::load(&st, cfg).expect("load synthetic KittenModel")
    }

    fn assert_bit_identical(a: &[f32], b: &[f32], label: &str) {
        assert_eq!(a.len(), b.len(), "{label}: length mismatch");
        for (idx, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
            assert_eq!(
                x.to_bits(),
                y.to_bits(),
                "{label}: bit mismatch at index {idx}: {x} ({:#010x}) != {y} ({:#010x})",
                x.to_bits(),
                y.to_bits()
            );
        }
    }

    #[test]
    fn workspace_bit_identical_to_trace_pico_and_nano_configs() {
        let style = vec![0.1, -0.2, 0.3, -0.4, 0.25, -0.15, 0.05, 0.35];
        let tokens = vec![0, 3, 7, 12, 5, 10, 0];

        for (num_kernels, label) in [(2, "pico-2k"), (3, "nano-3k")] {
            let cfg = synthetic_arch(num_kernels);
            let model = build_synthetic_model(&cfg, 42 + num_kernels as u64);
            let mut ws = TtsWorkspace::new();

            for zero_noise in [true, false] {
                let seed = 0x1234_5678_9ABC_DEF0;
                let trace = model.forward_with_trace(&tokens, &style, 1.0, zero_noise, seed);
                let (wav_ws, durs_ws) =
                    model.forward_with_workspace(&tokens, &style, 1.0, zero_noise, seed, &mut ws);
                assert_eq!(durs_ws, trace.durations, "{label} zero_noise={zero_noise}");
                assert_bit_identical(&wav_ws, &trace.wav, &format!("{label} zn={zero_noise}"));

                let (wav_fwd, durs_fwd) = model.forward(&tokens, &style, 1.0, zero_noise, seed);
                assert_eq!(durs_fwd, trace.durations);
                assert_bit_identical(
                    &wav_fwd,
                    &trace.wav,
                    &format!("{label} fwd zn={zero_noise}"),
                );
            }

            if num_kernels == 2 {
                assert!(
                    ws.buf_d.is_empty(),
                    "buf_d must remain unallocated for 2-kernel (Pico) generator"
                );
            } else {
                assert!(
                    !ws.buf_d.is_empty(),
                    "buf_d should be allocated for 3-kernel (Nano) generator"
                );
            }
        }
    }

    #[test]
    fn workspace_reuse_short_long_short_is_bit_identical() {
        let cfg = synthetic_arch(3);
        let model = build_synthetic_model(&cfg, 99);
        let style = vec![0.2, -0.1, 0.15, -0.25, -0.1, 0.3, 0.05, -0.2];
        let mut ws = TtsWorkspace::new();

        let short_toks = vec![0, 4, 10, 0];
        let long_toks = vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 10, 0];
        let med_toks = vec![0, 5, 9, 2, 11, 6, 10, 0];

        // 1. Short
        let t1 = model.forward_with_trace(&short_toks, &style, 1.0, false, 111);
        let (w1, d1) = model.forward_with_workspace(&short_toks, &style, 1.0, false, 111, &mut ws);
        assert_eq!(d1, t1.durations);
        assert_bit_identical(&w1, &t1.wav, "short-1");

        // 2. Long (grows workspace to high-water mark)
        let t2 = model.forward_with_trace(&long_toks, &style, 1.0, false, 222);
        let (w2, d2) = model.forward_with_workspace(&long_toks, &style, 1.0, false, 222, &mut ws);
        assert_eq!(d2, t2.durations);
        assert_bit_identical(&w2, &t2.wav, "long");

        let mut cap_after_long = [
            ws.buf_a.capacity(),
            ws.buf_b.capacity(),
            ws.buf_c.capacity(),
            ws.res_acc.capacity(),
        ];
        cap_after_long.sort_unstable();

        // 3. Short again (dirty oversized buffers must produce bit-identical output with 0 growth)
        let (w3, d3) = model.forward_with_workspace(&short_toks, &style, 1.0, false, 111, &mut ws);
        assert_eq!(d3, t1.durations);
        assert_bit_identical(&w3, &t1.wav, "short-after-long");

        // 4. Medium
        let t4 = model.forward_with_trace(&med_toks, &style, 1.0, true, 333);
        let (w4, d4) = model.forward_with_workspace(&med_toks, &style, 1.0, true, 333, &mut ws);
        assert_eq!(d4, t4.durations);
        assert_bit_identical(&w4, &t4.wav, "medium-after-long");

        let mut cap_after_short = [
            ws.buf_a.capacity(),
            ws.buf_b.capacity(),
            ws.buf_c.capacity(),
            ws.res_acc.capacity(),
        ];
        cap_after_short.sort_unstable();
        assert_eq!(
            cap_after_long, cap_after_short,
            "workspace buffers should not reallocate on shorter utterances"
        );
    }

    fn build_synthetic_engine(seed: u64) -> TtsEngine {
        let mut cfg = synthetic_arch(2);
        cfg.albert.max_position_embeddings = 512;
        let model = build_synthetic_model(&cfg, seed);

        let mut vocab = HashMap::new();
        for (i, ch) in "abcdefghijklmnop ".chars().enumerate() {
            vocab.insert(ch, (i % 15) + 1);
        }
        let frontend = EnglishFrontend::from_vocab(vocab).expect("frontend");

        let mut voices = HashMap::new();
        voices.insert(
            "test".to_owned(),
            VoicePack {
                rows: 2,
                cols: 2 * cfg.style_dim,
                data: vec![
                    0.1, -0.2, 0.3, -0.4, 0.25, -0.15, 0.05, 0.35, 0.2, -0.1, 0.15, -0.25, -0.1,
                    0.3, 0.05, -0.2,
                ],
            },
        );
        TtsEngine {
            config: RepoConfig {
                name: "synthetic".to_owned(),
                version: "0".to_owned(),
                family: "test".to_owned(),
                sample_rate: 24_000,
                vocab: "vocab.json".to_owned(),
                default_language: "en".to_owned(),
                languages: HashMap::new(),
                models: HashMap::new(),
                voices: HashMap::new(),
            },
            architecture: cfg,
            weight_stats: SafeTensorsStats {
                total_bytes: 123_456,
                total_tensors: 42,
                quantized_tensors: 10,
                fp32_tensors: 32,
            },
            model,
            frontend,
            voices,
            voice_metas: vec![VoiceMeta {
                key: "test".to_owned(),
                name: "Test".to_owned(),
                description: "Synthetic test voice".to_owned(),
            }],
            default_voice: "test".to_owned(),
            sample_rate: 24_000,
            workspaces: Mutex::new(Vec::new()),
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "EnglishFrontend G2P initialization exceeds Miri CI timeout; model forward path is covered by workspace_* tests"
    )]
    fn concurrent_tts_engine_synthesis_and_bounded_pool() {
        let engine = build_synthetic_engine(77);

        let text = "Hello world.";
        let ref_out = engine
            .synthesize(text, Some("test"), 1.0)
            .expect("sequential synthesize");

        std::thread::scope(|s| {
            let handles: Vec<_> = (0..8)
                .map(|_| {
                    s.spawn(|| {
                        engine
                            .synthesize(text, Some("test"), 1.0)
                            .expect("concurrent synthesize")
                    })
                })
                .collect();
            for (idx, h) in handles.into_iter().enumerate() {
                let out = h.join().expect("thread join");
                assert_eq!(out.durations, ref_out.durations);
                assert_bit_identical(&out.samples, &ref_out.samples, &format!("thread-{idx}"));
            }
        });

        let pool_len = engine.workspaces.lock().unwrap().len();
        assert!(
            (1..=MAX_POOLED_WORKSPACES).contains(&pool_len),
            "expected pool size in 1..={MAX_POOLED_WORKSPACES}, got {pool_len}"
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "EnglishFrontend G2P initialization exceeds Miri CI timeout; model forward path is covered by workspace_* tests"
    )]
    fn synthesize_streaming_multi_sentence_is_bit_identical_to_synthesize() {
        let engine = build_synthetic_engine(101);
        // Short 2-sentence HA reply (< 350 phonemes) must still stream per sentence for TTFA.
        let text = "Timer set for fifteen minutes. I will let you know when it finishes.";

        let ref_out = engine
            .synthesize(text, Some("test"), 1.0)
            .expect("non-streaming synthesize");

        let mut streamed = Vec::new();
        let mut chunk_count = 0_usize;
        let total = engine
            .synthesize_streaming(text, Some("test"), 1.0, |pcm| {
                assert_ne!(pcm.len(), 0);
                chunk_count += 1;
                streamed.extend_from_slice(pcm);
                true
            })
            .expect("streaming synthesize");

        assert_eq!(
            chunk_count, 2,
            "expected 2 per-sentence streaming chunks for 2-sentence reply, got {chunk_count}"
        );
        assert_eq!(total, ref_out.samples.len());
        assert_bit_identical(&streamed, &ref_out.samples, "streaming-vs-non-streaming");
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "EnglishFrontend G2P initialization exceeds Miri CI timeout; model forward path is covered by workspace_* tests"
    )]
    fn synthesize_streaming_early_stop_cancels_remaining_chunks() {
        let engine = build_synthetic_engine(102);
        let text = "Timer set for fifteen minutes. I will let you know when it finishes.";

        let mut calls = 0_usize;
        let accepted = engine
            .synthesize_streaming(text, Some("test"), 1.0, |_pcm| {
                calls += 1;
                false
            })
            .expect("streaming cancel");

        assert_eq!(
            calls, 1,
            "callback should stop immediately after returning false"
        );
        assert_eq!(
            accepted, 0,
            "rejected chunk should not be counted as accepted"
        );
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "EnglishFrontend G2P initialization exceeds Miri CI timeout; model forward path is covered by workspace_* tests"
    )]
    fn synthesize_streaming_validates_inputs_and_empty_text() {
        let engine = build_synthetic_engine(103);

        let err = engine
            .synthesize_streaming("Hello.", Some("test"), 0.0, |_| true)
            .unwrap_err();
        assert!(matches!(err, TtsError::InvalidParameter(_)));

        let err = engine
            .synthesize_streaming("Hello.", Some("test"), f32::NAN, |_| true)
            .unwrap_err();
        assert!(matches!(err, TtsError::InvalidParameter(_)));

        let err = engine
            .synthesize_streaming("Hello.", Some("nonexistent"), 1.0, |_| true)
            .unwrap_err();
        assert!(matches!(err, TtsError::UnknownVoice(_)));

        let mut called = false;
        let total = engine
            .synthesize_streaming("   ", Some("test"), 1.0, |_| {
                called = true;
                true
            })
            .expect("empty text");
        assert_eq!(total, 0);
        assert!(!called);
    }

    #[test]
    fn samples_to_wav_bytes_produces_valid_pcm16_riff_header() {
        let samples = [0.0f32, 0.5, -0.5, 1.5, -1.5, f32::NAN];
        let wav = samples_to_wav_bytes(&samples, 24_000);
        let expected_data_bytes = (samples.len() * 2) as u32;
        assert_eq!(wav.len(), 44 + samples.len() * 2);
        assert_eq!(&wav[0..4], b"RIFF");
        assert_eq!(
            u32::from_le_bytes(wav[4..8].try_into().unwrap()),
            36 + expected_data_bytes
        );
        assert_eq!(&wav[8..12], b"WAVE");
        assert_eq!(&wav[12..16], b"fmt ");
        assert_eq!(u32::from_le_bytes(wav[16..20].try_into().unwrap()), 16);
        assert_eq!(u16::from_le_bytes(wav[20..22].try_into().unwrap()), 1); // PCM
        assert_eq!(u16::from_le_bytes(wav[22..24].try_into().unwrap()), 1); // mono
        assert_eq!(u32::from_le_bytes(wav[24..28].try_into().unwrap()), 24_000);
        assert_eq!(u32::from_le_bytes(wav[28..32].try_into().unwrap()), 48_000);
        assert_eq!(u16::from_le_bytes(wav[32..34].try_into().unwrap()), 2);
        assert_eq!(u16::from_le_bytes(wav[34..36].try_into().unwrap()), 16);
        assert_eq!(&wav[36..40], b"data");
        assert_eq!(
            u32::from_le_bytes(wav[40..44].try_into().unwrap()),
            expected_data_bytes
        );

        let decoded: Vec<i16> = wav[44..]
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect();
        assert_eq!(decoded[0], 0);
        assert_eq!(decoded[1], 16_384);
        assert_eq!(decoded[2], -16_384);
        assert_eq!(decoded[3], 32_767);
        assert_eq!(decoded[4], -32_767);
        assert_eq!(decoded[5], 0);
    }

    #[test]
    fn style_vector_row_selection_and_splitting() {
        let rows = 510usize;
        let cols = 256usize;
        let mut data = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                data[r * cols + c] = (r as f32) + (c as f32) * 0.001;
            }
        }
        let pack = VoicePack { rows, cols, data };

        let (idx0, s0) = pack.style_row_for_tokens(0);
        assert_eq!(idx0, 0);
        assert_eq!(s0.len(), 256);

        let (idx42, s42) = pack.style_row_for_tokens(43);
        assert_eq!(idx42, 42);
        let (sa, sp) = VoicePack::split_style(s42);
        assert_eq!(sa.len(), 128);
        assert_eq!(sp.len(), 128);
        assert!((sa[0] - 42.0).abs() < 1e-6);
        assert!((sa[127] - 42.127).abs() < 1e-5);
        assert!((sp[0] - 42.128).abs() < 1e-5);
        assert!((sp[127] - 42.255).abs() < 1e-5);

        let (idx_clamped, _) = pack.style_row_for_tokens(9999);
        assert_eq!(idx_clamped, 509);
    }

    #[test]
    fn token_duration_timeline_math_single_and_multi_chunk() {
        let ids1 = [0usize, 50, 83, 10, 0];
        let syms1: Vec<String> = ["<bos>", "h", "ə", "…", "<eos>"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let durs1 = [1usize, 3, 2, 1, 1];

        let ids2 = [0usize, 43, 10, 0];
        let syms2: Vec<String> = ["<bos>", "a", "…", "<eos>"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        let durs2 = [1usize, 4, 1, 1];

        let aligned = build_aligned_tokens(
            &[(&ids1, &syms1, &durs1), (&ids2, &syms2, &durs2)],
            24_000,
            INTER_CHUNK_GAP_SECS,
        );
        assert_eq!(aligned.len(), ids1.len() + ids2.len());
        // Chunk 1: total frames = 1+3+2+1+1 = 8 frames * 25 ms = 200 ms.
        assert!((aligned[0].start_ms - 0.0).abs() < 1e-4);
        assert!((aligned[0].end_ms - 25.0).abs() < 1e-4);
        assert!((aligned[1].start_ms - 25.0).abs() < 1e-4);
        assert!((aligned[1].end_ms - 100.0).abs() < 1e-4);
        assert!((aligned[4].end_ms - 200.0).abs() < 1e-4);
        // Chunk 2 starts after 150 ms inter-chunk gap => 350 ms.
        assert!((aligned[5].start_ms - 350.0).abs() < 1e-4);
        assert!((aligned[5].end_ms - 375.0).abs() < 1e-4);
        assert!((aligned[6].start_ms - 375.0).abs() < 1e-4);
        assert!((aligned[6].end_ms - 475.0).abs() < 1e-4);
        assert!((aligned[8].end_ms - 525.0).abs() < 1e-4);
    }

    #[test]
    fn downsample_curve_and_waveform_peaks_bounds() {
        let long_curve: Vec<f32> = (0..1000).map(|i| 100.0 + (i as f32) * 0.25).collect();
        let ds = downsample_curve(&long_curve, MAX_PROSODY_POINTS);
        assert_eq!(ds.len(), MAX_PROSODY_POINTS);
        assert!(ds.iter().all(|v| v.is_finite()));
        assert!(*ds.first().unwrap() < *ds.last().unwrap());

        let short_curve = [10.0f32, f32::NAN, f32::INFINITY, 20.0];
        let ds_short = downsample_curve(&short_curve, MAX_PROSODY_POINTS);
        assert_eq!(ds_short, vec![10.0, 0.0, 0.0, 20.0]);

        let samples: Vec<f32> = (0..4800)
            .map(|i| {
                if i == 100 {
                    -1.5
                } else {
                    ((i as f32) * 0.05).sin() * 0.8
                }
            })
            .collect();
        let peaks = compute_waveform_peaks(&samples, MAX_WAVEFORM_PEAKS);
        assert_eq!(peaks.len(), MAX_WAVEFORM_PEAKS);
        assert!(
            peaks
                .iter()
                .all(|&p| p.is_finite() && (-1.0..=1.0).contains(&p))
        );
        // Bin containing index 100 (100 * 240 / 4800 = bin 5) should capture clamped -1.0 peak.
        assert!((peaks[5] + 1.0).abs() < 1e-6);
    }

    #[test]
    fn model_metadata_tier_inference_and_weight_stats() {
        let mut pico = synthetic_arch(2);
        pico.hidden_dim = 192;
        pico.albert.hidden_size = 384;
        assert_eq!(infer_model_tier(&pico), "pico");

        let mut nano = synthetic_arch(3);
        nano.hidden_dim = 256;
        nano.albert.hidden_size = 768;
        assert_eq!(infer_model_tier(&nano), "nano");

        let mut b = SyntheticBuilder::new(7);
        b.add_tensor("layer.weight", &[16, 32], 0.1);
        b.add_tensor("layer.bias", &[16], 0.05);
        let st_fp32 = b.finish();
        let stats_fp32 = st_fp32.stats();
        assert_eq!(stats_fp32.total_tensors, 2);
        assert_eq!(stats_fp32.fp32_tensors, 2);
        assert_eq!(stats_fp32.quantized_tensors, 0);
        assert!(stats_fp32.total_bytes > 0);

        let i8_bytes = quantize_safetensors_to_int8(&st_fp32).expect("quantize to int8");
        let st_i8 = SafeTensors::from_bytes(i8_bytes).expect("parse int8");
        let stats_i8 = st_i8.stats();
        assert_eq!(stats_i8.quantized_tensors, 1);
        assert_eq!(stats_i8.fp32_tensors, 2); // bias + weight_scale
        assert_eq!(stats_i8.total_tensors, 3);
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "EnglishFrontend G2P initialization exceeds Miri CI timeout"
    )]
    fn g2p_word_stage_attribution_covers_all_real_stages() {
        let mut vocab = HashMap::new();
        for (i, ch) in "həlˈOˌwɜɹdkɪʧnɡzɔbjtɑfɛæɪpəmsv. ".chars().enumerate() {
            vocab.insert(ch, i + 1);
        }
        let frontend = EnglishFrontend::from_vocab(vocab).expect("frontend");
        let input = "Read the record at 72°F in the kitchen, zorbulate.";
        let (normalized_text, words) = frontend.trace_g2p_words(input);
        assert!(normalized_text.contains("72 degrees Fahrenheit"));
        assert_ne!(words.len(), 0);

        let find = |needle: &str| {
            words
                .iter()
                .find(|w| w.word.eq_ignore_ascii_case(needle))
                .unwrap_or_else(|| panic!("missing word '{needle}' in {words:?}"))
        };

        assert_eq!(find("Read").stage, "heteronym_pos");
        assert_eq!(find("record").stage, "heteronym_pos");
        assert_eq!(find("72").stage, "normalized");
        assert_eq!(find("72").normalized, "seventy-two");
        assert_eq!(find("°F").stage, "normalized");
        assert_eq!(find("°F").normalized, "degrees Fahrenheit");
        assert_eq!(find("kitchen").stage, "lexicon");
        assert_eq!(find("zorbulate").stage, "bart_oov");
        assert_eq!(find(".").stage, "punctuation");

        for w in &words {
            assert_eq!(w.token_ids.len(), w.token_symbols.len());
        }
    }

    #[test]
    #[cfg_attr(
        miri,
        ignore = "EnglishFrontend G2P initialization exceeds Miri CI timeout; model forward path is covered by workspace_* tests"
    )]
    fn synthesize_with_trace_matches_synthesize_bit_for_bit_and_serializes() {
        let engine = build_synthetic_engine(105);
        let text = "Set kitchen to 72°F. Done.";

        let meta = engine.metadata();
        assert_eq!(meta.tier, "pico");
        assert_eq!(meta.sample_rate, 24_000);
        assert_eq!(meta.total_weight_bytes, 123_456);
        assert_eq!(meta.quantized_tensors, 10);
        assert_eq!(meta.fp32_tensors, 32);
        assert_eq!(meta.available_voices, vec!["Test"]);
        let meta_json = serde_json::to_value(&meta).expect("serialize metadata");
        assert_eq!(meta_json["tier"], "pico");

        let ref_out = engine
            .synthesize(text, Some("test"), 1.0)
            .expect("standard synthesize");
        let (traced_out, trace) = engine
            .synthesize_with_trace(text, Some("test"), 1.0)
            .expect("traced synthesize");

        assert_eq!(traced_out.durations, ref_out.durations);
        assert_bit_identical(&traced_out.samples, &ref_out.samples, "traced-vs-standard");

        assert_eq!(trace.text, text);
        assert!(trace.normalized_text.contains("72 degrees Fahrenheit"));
        assert_eq!(trace.voice, "test");
        assert_eq!(trace.sample_rate, 24_000);
        assert!(trace.audio_duration_ms > 0.0);
        assert!(trace.timings.total_ms >= 0.0);
        assert_ne!(trace.g2p_words.len(), 0);
        assert_eq!(trace.tokens.len(), traced_out.durations.len());
        assert_eq!(trace.style_vector.voice, "test");
        assert_eq!(trace.style_vector.timbre_128.len(), 4);
        assert_eq!(trace.style_vector.prosody_128.len(), 4);
        assert_ne!(trace.f0_curve_hz.len(), 0);
        assert!(trace.f0_curve_hz.len() <= MAX_PROSODY_POINTS);
        assert_eq!(trace.f0_curve_hz.len(), trace.energy_curve.len());
        assert_ne!(trace.waveform_peaks.len(), 0);
        assert!(trace.waveform_peaks.len() <= MAX_WAVEFORM_PEAKS);
        assert!(
            trace
                .waveform_peaks
                .iter()
                .all(|&p| p.is_finite() && (-1.0..=1.0).contains(&p))
        );

        let wav = traced_out.to_wav_bytes();
        assert_eq!(&wav[..4], b"RIFF");
        assert_eq!(&wav[8..12], b"WAVE");

        let json = serde_json::to_value(&trace).expect("serialize TtsTurnTrace");
        assert_eq!(json["voice"], "test");
        assert!(json["timings"]["g2p_ms"].is_number());
        assert!(json["timings"]["encoder_bert_ms"].is_number());
        assert!(json["timings"]["prosody_ms"].is_number());
        assert!(json["timings"]["vocoder_ms"].is_number());
        assert!(json["g2p_words"].is_array());
        assert!(json["tokens"].is_array());
        assert!(json["style_vector"]["timbre_128"].is_array());
    }
}
