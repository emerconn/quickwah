//! Configuration parsing for `KittenTTS` 2 (`nano` and `pico`) repositories.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::TtsError;

/// Top-level `config.json` of a `KittenTTS` 2 repository (`kitten-tts-2-nano`, `kitten-tts-2-pico`).
#[derive(Debug, Clone, Deserialize)]
pub struct RepoConfig {
    pub name: String,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub family: String,
    #[serde(default = "default_sample_rate")]
    pub sample_rate: u32,
    #[serde(default = "default_vocab_file")]
    pub vocab: String,
    #[serde(default = "default_language")]
    pub default_language: String,
    pub languages: HashMap<String, LanguageEntry>,
    pub models: HashMap<String, ModelEntry>,
    pub voices: HashMap<String, Vec<VoiceMeta>>,
}

const fn default_sample_rate() -> u32 {
    24_000
}

fn default_vocab_file() -> String {
    "vocab.json".to_owned()
}

fn default_language() -> String {
    "en".to_owned()
}

/// Per-language file mapping inside `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct LanguageEntry {
    pub model: String,
    pub weights_file: String,
    pub voices: String,
}

/// Per-model entry inside `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelEntry {
    pub architecture: ArchitectureConfig,
}

/// Model architecture hyperparameters shared by `kitten-tts-2-nano` and `kitten-tts-2-pico`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ArchitectureConfig {
    pub hidden_dim: usize,
    pub n_layer: usize,
    pub n_token: usize,
    pub n_mels: usize,
    pub style_dim: usize,
    pub max_dur: usize,
    pub text_encoder_kernel_size: usize,
    pub decoder: DecoderConfig,
    pub albert: AlbertConfig,
}

/// `istftnet_mini_2` decoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DecoderConfig {
    #[serde(rename = "type")]
    pub decoder_type: String,
    pub resblock_kernel_sizes: Vec<usize>,
    pub upsample_rates: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_dilation_sizes: Vec<Vec<usize>>,
    pub upsample_kernel_sizes: Vec<usize>,
    pub gen_istft_n_fft: usize,
    pub gen_istft_hop_size: usize,
}

/// Weight-tied PL-BERT (ALBERT) hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AlbertConfig {
    pub vocab_size: usize,
    pub embedding_size: usize,
    pub hidden_size: usize,
    pub num_hidden_layers: usize,
    pub num_hidden_groups: usize,
    pub num_attention_heads: usize,
    pub intermediate_size: usize,
    pub max_position_embeddings: usize,
    pub type_vocab_size: usize,
    #[serde(default = "default_layer_norm_eps")]
    pub layer_norm_eps: f32,
}

const fn default_layer_norm_eps() -> f32 {
    1e-12
}

/// Voice metadata from `config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceMeta {
    pub key: String,
    pub name: String,
    #[serde(default)]
    pub description: String,
}

/// Compact serializable summary of [`ArchitectureConfig`] hyperparameters.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct ArchitectureSummary {
    pub hidden_dim: usize,
    pub n_layer: usize,
    pub n_token: usize,
    pub n_mels: usize,
    pub style_dim: usize,
    pub max_dur: usize,
    pub text_encoder_kernel_size: usize,
    pub decoder_type: String,
    pub upsample_rates: Vec<usize>,
    pub upsample_initial_channel: usize,
    pub resblock_kernel_sizes: Vec<usize>,
    pub gen_istft_n_fft: usize,
    pub gen_istft_hop_size: usize,
    pub albert_vocab_size: usize,
    pub albert_embedding_size: usize,
    pub albert_hidden_size: usize,
    pub albert_num_hidden_layers: usize,
    pub albert_num_attention_heads: usize,
    pub albert_intermediate_size: usize,
}

impl From<&ArchitectureConfig> for ArchitectureSummary {
    fn from(arch: &ArchitectureConfig) -> Self {
        Self {
            hidden_dim: arch.hidden_dim,
            n_layer: arch.n_layer,
            n_token: arch.n_token,
            n_mels: arch.n_mels,
            style_dim: arch.style_dim,
            max_dur: arch.max_dur,
            text_encoder_kernel_size: arch.text_encoder_kernel_size,
            decoder_type: arch.decoder.decoder_type.clone(),
            upsample_rates: arch.decoder.upsample_rates.clone(),
            upsample_initial_channel: arch.decoder.upsample_initial_channel,
            resblock_kernel_sizes: arch.decoder.resblock_kernel_sizes.clone(),
            gen_istft_n_fft: arch.decoder.gen_istft_n_fft,
            gen_istft_hop_size: arch.decoder.gen_istft_hop_size,
            albert_vocab_size: arch.albert.vocab_size,
            albert_embedding_size: arch.albert.embedding_size,
            albert_hidden_size: arch.albert.hidden_size,
            albert_num_hidden_layers: arch.albert.num_hidden_layers,
            albert_num_attention_heads: arch.albert.num_attention_heads,
            albert_intermediate_size: arch.albert.intermediate_size,
        }
    }
}

/// Infer the `KittenTTS` 2 model tier (`"pico"` vs `"nano"`) from architecture hidden dimensions.
///
/// `kitten-tts-2-nano` uses `hidden_dim = 256` and `albert.hidden_size = 768`,
/// while `kitten-tts-2-pico` uses `hidden_dim = 192` and `albert.hidden_size = 384`.
#[must_use]
pub const fn infer_model_tier(arch: &ArchitectureConfig) -> &'static str {
    if arch.hidden_dim >= 256 || arch.albert.hidden_size >= 768 {
        "nano"
    } else {
        "pico"
    }
}

impl RepoConfig {
    /// Load and parse `config.json` from a model directory.
    pub fn load(model_dir: &Path) -> Result<Self, TtsError> {
        let path = model_dir.join("config.json");
        let raw = fs::read_to_string(&path).map_err(|source| TtsError::Io { path, source })?;
        serde_json::from_str(&raw).map_err(|e| TtsError::InvalidConfig(e.to_string()))
    }
}
