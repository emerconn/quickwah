//! Pure-Rust CPU inference engine for `KittenTTS` 2 (`nano` and `pico`) models.
//!
//! Sync, network-free, no FFI, with baseline x86-64 + runtime SIMD dispatch
//! (`AVX2+FMA`, `SSE4.1`, `ARM64 NEON`, scalar fallback).

pub mod config;
pub mod frontend;
pub mod kernels;
pub mod model;
pub mod stft;
pub mod weights;

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use thiserror::Error;

pub use config::{ArchitectureConfig, RepoConfig, VoiceMeta};
pub use frontend::{EnglishFrontend, INTER_CHUNK_GAP_SECS, postprocess_chunk, samples_to_pcm16};
pub use model::{KittenModel, TraceOutputs};
pub use weights::{SafeTensors, VoicePack};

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

    /// Duration of the synthesized audio in seconds.
    #[must_use]
    pub fn duration_secs(&self) -> f32 {
        (self.samples.len() as f32) / (self.sample_rate as f32)
    }
}

/// High-level pure-Rust `KittenTTS` 2 (`nano` or `pico`) English TTS engine.
pub struct TtsEngine {
    config: RepoConfig,
    model: KittenModel,
    frontend: EnglishFrontend,
    voices: HashMap<String, VoicePack>,
    voice_metas: Vec<VoiceMeta>,
    default_voice: String,
    sample_rate: u32,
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
        let model = KittenModel::load(&st, &model_entry.architecture)?;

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
            model,
            frontend,
            voices,
            voice_metas,
            default_voice,
            sample_rate,
        })
    }

    /// Repository / model name from `config.json`.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.config.name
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
        if !speed.is_finite() || speed <= 0.0 {
            return Err(TtsError::InvalidParameter(format!(
                "speed must be positive and finite, got {speed}"
            )));
        }
        let pack = self.voice_pack(voice)?;
        let chunks = self.frontend.phonemize_chunks(text);
        if chunks.is_empty() {
            return Ok(SynthesisOutput {
                samples: Vec::new(),
                sample_rate: self.sample_rate,
                durations: Vec::new(),
            });
        }

        let gap_samples = ((self.sample_rate as f32) * INTER_CHUNK_GAP_SECS).round() as usize;
        let mut all_samples = Vec::new();
        let mut all_durations = Vec::new();

        for (idx, ps) in chunks.iter().enumerate() {
            let tokens = self.frontend.tokenize_phonemes(ps);
            let style = pack.style_for_tokens(tokens.len());
            let (raw_wav, durs) = self.model.forward(
                &tokens,
                style,
                speed,
                false,
                0x517C_C1B7_2722_0A95 + idx as u64,
            );
            let chunk_wav = postprocess_chunk(&raw_wav, &durs, idx == 0);
            if idx > 0 && !chunk_wav.is_empty() {
                all_samples.resize(all_samples.len() + gap_samples, 0.0);
            }
            all_samples.extend_from_slice(&chunk_wav);
            all_durations.extend_from_slice(&durs);
        }

        Ok(SynthesisOutput {
            samples: all_samples,
            sample_rate: self.sample_rate,
            durations: all_durations,
        })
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
