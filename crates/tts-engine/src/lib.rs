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

use thiserror::Error;

pub use config::{ArchitectureConfig, RepoConfig, VoiceMeta};
pub use frontend::{EnglishFrontend, INTER_CHUNK_GAP_SECS, postprocess_chunk, samples_to_pcm16};
pub use model::{KittenModel, TraceOutputs};
pub use weights::{
    QuantizeModelDirStats, SafeTensors, VoicePack, quantize_model_dir, quantize_per_channel_i8,
    quantize_safetensors_to_int8,
};
pub use workspace::TtsWorkspace;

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
            workspaces: Mutex::new(Vec::new()),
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
}
