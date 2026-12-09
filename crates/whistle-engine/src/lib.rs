//! Pure-Rust inference engine for Cactus Whistle (`whistle.cact`) speech-to-text models.
//!
//! This crate intentionally has no async runtime, no networking, and no C/C++ FFI.

pub(crate) mod attn_simd;
pub mod audio;
pub mod beam;
pub mod cact;
pub mod decoder;
pub mod encoder;
pub use cact_core::kernels;
pub mod keywords;
pub mod stream;

use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

/// Minimum supported decoder layer count for dynamic depth execution.
pub const MIN_DECODER_LAYERS: usize = 2;

/// Maximum (and default) decoder layer count for Cactus Whistle.
pub const MAX_DECODER_LAYERS: usize = 8;

/// Convenience result alias for `whistle-engine`.
pub type Result<T> = std::result::Result<T, WhistleError>;

/// Languages supported by Cactus Whistle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Language {
    /// English (`en`).
    En,
    /// German (`de`).
    De,
    /// French (`fr`).
    Fr,
    /// Spanish (`es`).
    Es,
    /// Italian (`it`).
    It,
    /// Dutch (`nl`).
    Nl,
    /// Polish (`pl`).
    Pl,
}

impl Language {
    /// All supported languages in canonical order.
    pub const ALL: [Self; 7] = [
        Self::En,
        Self::De,
        Self::Fr,
        Self::Es,
        Self::It,
        Self::Nl,
        Self::Pl,
    ];

    /// Returns the lowercase ISO 639-1 two-letter language code.
    #[must_use]
    pub const fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::De => "de",
            Self::Fr => "fr",
            Self::Es => "es",
            Self::It => "it",
            Self::Nl => "nl",
            Self::Pl => "pl",
        }
    }

    /// Parses an ISO 639-1 language code or BCP-47 locale tag (e.g. `"en"`, `"en-US"`, `"de_DE"`).
    #[must_use]
    pub fn from_code(input: &str) -> Option<Self> {
        let primary = input.trim().split(['-', '_']).next().unwrap_or_default();

        if primary.eq_ignore_ascii_case("en") {
            Some(Self::En)
        } else if primary.eq_ignore_ascii_case("de") {
            Some(Self::De)
        } else if primary.eq_ignore_ascii_case("fr") {
            Some(Self::Fr)
        } else if primary.eq_ignore_ascii_case("es") {
            Some(Self::Es)
        } else if primary.eq_ignore_ascii_case("it") {
            Some(Self::It)
        } else if primary.eq_ignore_ascii_case("nl") {
            Some(Self::Nl)
        } else if primary.eq_ignore_ascii_case("pl") {
            Some(Self::Pl)
        } else {
            None
        }
    }
}

impl fmt::Display for Language {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.code())
    }
}

impl FromStr for Language {
    type Err = WhistleError;

    fn from_str(s: &str) -> Result<Self> {
        Self::from_code(s).ok_or_else(|| WhistleError::UnsupportedLanguage(s.to_owned()))
    }
}

/// Errors produced by `whistle-engine`.
#[derive(Debug, thiserror::Error)]
pub enum WhistleError {
    /// Underlying filesystem or mmap I/O failure.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid or unsupported `.cact` binary model file.
    #[error("invalid model format: {0}")]
    InvalidModelFormat(String),

    /// Requested language is not supported by Whistle.
    #[error("unsupported language: {0}")]
    UnsupportedLanguage(String),

    /// Requested decoder depth is outside the supported range (`2..=8`).
    #[error("invalid decoder layer count {requested}: expected {min}..={max}")]
    InvalidLayerCount {
        /// Layer count requested by the caller.
        requested: usize,
        /// Minimum allowed layers.
        min: usize,
        /// Maximum allowed layers.
        max: usize,
    },

    /// Invalid audio input buffer.
    #[error("invalid audio input: {0}")]
    InvalidAudio(String),

    /// Invalid streaming session configuration.
    #[error("invalid stream config: {0}")]
    InvalidStreamConfig(String),

    /// Feature or pipeline stage not yet implemented.
    #[error("not yet implemented: {0}")]
    NotImplemented(&'static str),

    /// Transcription was cancelled via a cooperative cancellation flag.
    #[error("transcription cancelled")]
    Cancelled,
}

impl From<cact_core::CactError> for WhistleError {
    fn from(err: cact_core::CactError) -> Self {
        match err {
            cact_core::CactError::Io(e) => Self::Io(e),
            cact_core::CactError::InvalidModelFormat(msg) => Self::InvalidModelFormat(msg),
        }
    }
}

pub use keywords::{KeywordAutomaton, KeywordState};
pub use stream::{StreamConfig, StreamDelta, StreamSession};

/// Per-request transcription configuration.
#[derive(Debug, Clone)]
pub struct TranscribeOptions {
    /// Optional forced language; `None` enables automatic language detection.
    pub language: Option<Language>,
    /// Number of decoder layers to execute (`2..=8`, default `8`).
    pub layers: usize,
    /// Optional compiled keyword-biasing automaton.
    pub keywords: Option<Arc<KeywordAutomaton>>,
}

impl Default for TranscribeOptions {
    fn default() -> Self {
        Self {
            language: None,
            layers: MAX_DECODER_LAYERS,
            keywords: None,
        }
    }
}

/// Completed transcription result.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Transcript {
    /// Decoded UTF-8 transcript text.
    pub text: String,
    /// Detected or forced spoken language.
    pub language: Language,
    /// Generated token IDs.
    pub tokens: Vec<u32>,
}

/// Reusable scratch buffers for zero-allocation steady-state inference.
#[derive(Debug, Default)]
pub struct InferenceWorkspace {
    /// Reusable stem, encoder, and cross-attention preparation buffers.
    pub encoder: encoder::EncoderWorkspace,
    /// Reusable per-beam KV/conv/engram caches and single-step decoder scratch buffers.
    pub decoder: decoder::DecoderWorkspace,
}

/// Loaded Cactus Whistle model ready for thread-safe concurrent inference.
#[derive(Debug)]
pub struct WhistleModel {
    cact: cact::CactModel,
    frontend: audio::AudioFrontend,
}

impl WhistleModel {
    /// Loads a `.cact` model file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let cact = cact::CactModel::from_file(path)?;
        let frontend = audio::AudioFrontend::new(&cact.mel_filterbank);
        Ok(Self { cact, frontend })
    }

    /// Returns the underlying parsed `.cact` model weights and tokenizer.
    #[must_use]
    pub const fn cact(&self) -> &cact::CactModel {
        &self.cact
    }

    /// Returns the precomputed audio frontend (Hann window, FFT twiddles, silence-gate band).
    #[must_use]
    pub const fn frontend(&self) -> &audio::AudioFrontend {
        &self.frontend
    }

    /// Compiles a list of keyword phrases into a reusable [`KeywordAutomaton`].
    ///
    /// Following the Whistle specification, each non-empty phrase is expanded to
    /// as-given, lowercase, and title-case spellings, and tokenized both with and
    /// without a leading space (so mid-transcript `▁`-prefixed words and
    /// start-of-transcript words both match). Any sequence containing a special
    /// token is dropped.
    #[must_use]
    pub fn compile_keywords(&self, keywords: &[String]) -> KeywordAutomaton {
        let tok = &self.cact.tokenizer;
        let mut sequences = Vec::with_capacity(keywords.len() * 6);

        for raw in keywords {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let lower = trimmed.to_lowercase();
            let title = title_case(trimmed);

            let spellings = [trimmed, lower.as_str(), title.as_str()];
            for spelling in spellings {
                for with_space in [false, true] {
                    let ids = if with_space {
                        tok.encode(&format!(" {spelling}"))
                    } else {
                        tok.encode(spelling)
                    };
                    if !ids.is_empty() && ids.iter().all(|&id| !tok.is_special(id)) {
                        sequences.push(ids);
                    }
                }
            }
        }

        KeywordAutomaton::from_token_sequences(&sequences)
    }

    /// Allocates a new reusable [`InferenceWorkspace`] sized for this model.
    #[must_use]
    pub fn new_workspace(&self) -> InferenceWorkspace {
        let mut ws = InferenceWorkspace::default();
        ws.decoder.ensure_sized(&self.cact, beam::BEAM_WIDTH);
        ws
    }

    /// Transcribes 16 kHz mono `f32` PCM audio (samples in `[-1.0, 1.0]`).
    pub fn transcribe(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
        ws: &mut InferenceWorkspace,
    ) -> Result<Transcript> {
        self.transcribe_internal(pcm_16k_f32, opts, beam::BEAM_WIDTH, ws, None)
    }

    /// Transcribes 16 kHz mono `f32` PCM audio with cooperative cancellation.
    ///
    /// Periodically checks `cancel` between encoder blocks and decoder beam steps,
    /// returning [`WhistleError::Cancelled`] promptly when `cancel` becomes `true`.
    pub fn transcribe_cancellable(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
        ws: &mut InferenceWorkspace,
        cancel: &AtomicBool,
    ) -> Result<Transcript> {
        self.transcribe_internal(pcm_16k_f32, opts, beam::BEAM_WIDTH, ws, Some(cancel))
    }

    /// Internal transcription entry point supporting configurable beam width and
    /// optional cooperative cancellation.
    pub(crate) fn transcribe_internal(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
        beam_size: usize,
        ws: &mut InferenceWorkspace,
        cancel: Option<&AtomicBool>,
    ) -> Result<Transcript> {
        if !(MIN_DECODER_LAYERS..=MAX_DECODER_LAYERS).contains(&opts.layers) {
            return Err(WhistleError::InvalidLayerCount {
                requested: opts.layers,
                min: MIN_DECODER_LAYERS,
                max: MAX_DECODER_LAYERS,
            });
        }
        if pcm_16k_f32.len() > audio::MAX_AUDIO_SAMPLES {
            return Err(WhistleError::InvalidAudio(format!(
                "audio length {} exceeds 30 s single-pass limit ({} samples)",
                pcm_16k_f32.len(),
                audio::MAX_AUDIO_SAMPLES
            )));
        }
        if cancel.is_some_and(|c| c.load(Ordering::Relaxed)) {
            return Err(WhistleError::Cancelled);
        }

        let features =
            self.frontend
                .extract_cancellable(pcm_16k_f32, &self.cact.mel_filterbank, cancel)?;
        if features.is_silence {
            return Ok(Transcript {
                text: String::new(),
                language: opts.language.unwrap_or(Language::En),
                tokens: Vec::new(),
            });
        }

        let (enc_out, t_enc) = encoder::encode_mel_cancellable(
            &self.cact,
            &features.mel,
            features.frames,
            &mut ws.encoder,
            cancel,
        )?;
        let active_layers = decoder::active_layers_for_depth(opts.layers);
        let mut cross = std::mem::take(&mut ws.encoder.cross_cache);
        let prep_res = encoder::prepare_cross_attention_for_layers_into(
            &self.cact,
            &enc_out,
            t_enc,
            &active_layers,
            &mut cross,
            &mut ws.encoder,
            cancel,
        );
        if let Err(err) = prep_res {
            ws.encoder.cross_cache = cross;
            return Err(err);
        }

        let res = beam::beam_search_with_config(
            &self.cact,
            &cross,
            opts.language,
            opts.layers,
            beam_size,
            opts.keywords.as_deref(),
            &mut ws.decoder,
            cancel,
        );
        ws.encoder.cross_cache = cross;
        res
    }

    /// Computes encoder audio embeddings from 16 kHz mono `f32` PCM audio.
    pub fn embed(&self, pcm_16k_f32: &[f32], ws: &mut InferenceWorkspace) -> Result<Vec<f32>> {
        if pcm_16k_f32.len() > audio::MAX_AUDIO_SAMPLES {
            return Err(WhistleError::InvalidAudio(format!(
                "audio length {} exceeds 30 s single-pass limit ({} samples)",
                pcm_16k_f32.len(),
                audio::MAX_AUDIO_SAMPLES
            )));
        }
        let features = self
            .frontend
            .extract(pcm_16k_f32, &self.cact.mel_filterbank);
        let (embeddings, _frames) =
            encoder::encode_mel(&self.cact, &features.mel, features.frames, &mut ws.encoder);
        Ok(embeddings)
    }
}

/// Converts a phrase to title case (capitalizing the first letter of each word,
/// lowercasing remaining characters), matching Python's `str.title()` behavior
/// for Whistle keyword biasing.
fn title_case(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut new_word = true;
    for ch in input.chars() {
        if ch.is_alphabetic() {
            if new_word {
                for upper in ch.to_uppercase() {
                    out.push(upper);
                }
                new_word = false;
            } else {
                for lower in ch.to_lowercase() {
                    out.push(lower);
                }
            }
        } else {
            out.push(ch);
            new_word = true;
        }
    }
    out
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<KeywordAutomaton>();
    assert_send_sync::<WhistleModel>();
    assert_send_sync::<TranscribeOptions>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn language_roundtrip() {
        for lang in Language::ALL {
            assert_eq!(Language::from_code(lang.code()), Some(lang));
            assert_eq!(lang.code().parse::<Language>().ok(), Some(lang));
        }
        assert_eq!(Language::from_code("en-US"), Some(Language::En));
        assert_eq!(Language::from_code("DE_de"), Some(Language::De));
        assert_eq!(Language::from_code("ja"), None);
    }

    #[test]
    fn default_options() {
        let opts = TranscribeOptions::default();
        assert_eq!(opts.language, None);
        assert_eq!(opts.layers, 8);
        assert!(opts.keywords.is_none());
    }
}
