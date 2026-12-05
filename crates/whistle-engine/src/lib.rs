//! Pure-Rust inference engine for Cactus Whistle (`whistle.cact`) speech-to-text models.
//!
//! This crate intentionally has no async runtime, no networking, and no C/C++ FFI.

pub mod audio;
pub mod beam;
pub mod cact;
pub mod decoder;
pub mod encoder;
pub mod kernels;
pub mod keywords;

use std::fmt;
use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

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
        let primary = input
            .trim()
            .split(['-', '_'])
            .next()
            .unwrap_or_default();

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

    /// Feature or pipeline stage not yet implemented.
    #[error("not yet implemented: {0}")]
    NotImplemented(&'static str),
}

/// Compiled keyword-biasing automaton (`Send + Sync`) for beam search.
#[derive(Debug, Clone, Default)]
pub struct KeywordAutomaton {
    keyword_count: usize,
}

impl KeywordAutomaton {
    /// Returns the number of compiled keywords.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.keyword_count
    }

    /// Returns `true` if no keywords are registered.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.keyword_count == 0
    }
}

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
    _private: (),
}

/// Loaded Cactus Whistle model ready for thread-safe concurrent inference.
#[derive(Debug)]
pub struct WhistleModel {
    _private: (),
}

impl WhistleModel {
    /// Loads a `.cact` model file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let _path = path.as_ref();
        Err(WhistleError::NotImplemented("WhistleModel::from_file"))
    }

    /// Compiles a list of keyword phrases into a reusable [`KeywordAutomaton`].
    #[must_use]
    pub fn compile_keywords(&self, keywords: &[String]) -> KeywordAutomaton {
        KeywordAutomaton {
            keyword_count: keywords.len(),
        }
    }

    /// Allocates a new reusable [`InferenceWorkspace`] sized for this model.
    #[must_use]
    pub fn new_workspace(&self) -> InferenceWorkspace {
        let _ = self;
        InferenceWorkspace::default()
    }

    /// Transcribes 16 kHz mono `f32` PCM audio (samples in `[-1.0, 1.0]`).
    pub fn transcribe(
        &self,
        pcm_16k_f32: &[f32],
        opts: &TranscribeOptions,
        ws: &mut InferenceWorkspace,
    ) -> Result<Transcript> {
        let _ = (self, pcm_16k_f32, ws);
        if !(MIN_DECODER_LAYERS..=MAX_DECODER_LAYERS).contains(&opts.layers) {
            return Err(WhistleError::InvalidLayerCount {
                requested: opts.layers,
                min: MIN_DECODER_LAYERS,
                max: MAX_DECODER_LAYERS,
            });
        }
        Err(WhistleError::NotImplemented("WhistleModel::transcribe"))
    }

    /// Computes encoder audio embeddings from 16 kHz mono `f32` PCM audio.
    pub fn embed(
        &self,
        pcm_16k_f32: &[f32],
        ws: &mut InferenceWorkspace,
    ) -> Result<Vec<f32>> {
        let _ = (self, pcm_16k_f32, ws);
        Err(WhistleError::NotImplemented("WhistleModel::embed"))
    }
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
