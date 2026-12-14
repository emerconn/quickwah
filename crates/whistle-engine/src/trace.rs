//! Opt-in STT X-ray trace records and read-only `.cact` model introspection.
//!
//! All tracing structures are constructed **only** when explicitly requested via
//! [`crate::WhistleModel::transcribe_pcm_with_trace`] or
//! [`crate::StreamSession::finish_with_workspace_traced`], keeping standard
//! transcription free of extra allocations or overhead.

use serde::Serialize;

use crate::Language;
use crate::audio::{MEL_BINS, SAMPLE_RATE};
use crate::cact::{AudioManifest, CactHeader, Codebooks};
use crate::decoder::active_layers_for_depth;
use crate::{MAX_DECODER_LAYERS, Transcript};

/// Maximum number of peak bins emitted in [`SttTurnTrace::waveform_peaks`].
pub const MAX_WAVEFORM_PEAK_BINS: usize = 240;

/// Maximum number of time frames emitted in [`MelSpectrogramTrace::data`].
pub const MAX_MEL_TRACE_FRAMES: usize = 180;

/// `.cact` binary header size in bytes (`49 * 4`).
const CACT_HEADER_BYTES: usize = 196;

/// `.cact` tensor directory entry size in bytes.
const CACT_DIR_ENTRY_BYTES: usize = 44;

/// 28 Lloyd-Max quantization codebook centroids split by bit width.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CodebookCentroids {
    /// 2-bit CQ2 centroids (`4` levels).
    pub cq2: [f32; 4],
    /// 3-bit CQ3 centroids (`8` levels).
    pub cq3: [f32; 8],
    /// 4-bit CQ4 centroids (`16` levels).
    pub cq4: [f32; 16],
}

impl From<&Codebooks> for CodebookCentroids {
    fn from(cb: &Codebooks) -> Self {
        Self {
            cq2: cb.cb2,
            cq3: cb.cb3,
            cq4: cb.cb4,
        }
    }
}

/// Byte and tensor-count summary for a logical category in a `.cact` archive.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct CactTensorCategory {
    /// Stable machine key (e.g. `"embeddings"`, `"encoder_blocks"`, `"conv_stem"`).
    pub name: String,
    /// Human-readable category label for UI display.
    pub label: String,
    /// Number of tensors in this category.
    pub tensor_count: usize,
    /// Total tensor payload bytes in this category.
    pub bytes: usize,
    /// Percentage of total `.cact` file size (`0.0..=100.0`).
    pub share_pct: f32,
    /// Count of CQ-quantized tensors in this category.
    pub cq_tensors: usize,
    /// Count of FP16 tensors in this category.
    pub fp16_tensors: usize,
    /// Count of FP32 tensors in this category.
    pub fp32_tensors: usize,
    /// Count of RAW tensors in this category.
    pub raw_tensors: usize,
}

/// Serializable view of the 196-byte `.cact` binary header.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WhistleCactHeaderInfo {
    /// Raw magic tag integer (`0x05E12A84`).
    pub tag: u32,
    /// Hex-formatted magic tag (`"0x05E12A84"`).
    pub magic_tag: String,
    /// Total tensor entries in the directory.
    pub num_tensors: usize,
    /// Number of codebook floats (`28`).
    pub codebook_len: usize,
    /// KV-cache attention window length.
    pub kv_window: usize,
    /// KV-cache quantization bit width (`8`).
    pub kv_bits: usize,
    /// Total vocabulary size (`8199` for Whistle).
    pub vocab: usize,
    /// Output vocabulary size.
    pub out_vocab: usize,
    /// Model hidden dimension (`d_model`).
    pub d_model: usize,
    /// Attention query head count.
    pub num_heads: usize,
    /// Attention key/value head count (GQA).
    pub num_kv_heads: usize,
    /// Decoder layer count (`8` for Whistle).
    pub num_layers: usize,
    /// Per-head Q/K dimension.
    pub qk_head_dim: usize,
    /// Per-head V dimension.
    pub v_head_dim: usize,
    /// Maximum decoder sequence length.
    pub max_seq_len: usize,
    /// Monarch Hadamard MLP width (`512` or `1024`).
    pub hada_n: usize,
    /// Multi-lane residual (`mHC`) lane count (`4`).
    pub mhc_lanes: usize,
    /// Local sliding-window size (`0` if full attention).
    pub sliding_window: usize,
    /// Low 32 bits of global-attention layer bitmask.
    pub global_mask_lo: u32,
    /// High 32 bits of global-attention layer bitmask.
    pub global_mask_hi: u32,
    /// Causal Q/K/V short convolution tap count.
    pub qkv_conv_taps: usize,
    /// Engram hash table slot count per table.
    pub engram_slots: usize,
    /// Engram sub-embedding dimension.
    pub engram_sub_dim: usize,
    /// Number of Engram hash tables per site.
    pub num_engram_tables: usize,
    /// Engram causal depthwise convolution taps.
    pub engram_conv_taps: usize,
    /// Engram convolution dilation factor.
    pub engram_conv_dilation: usize,
    /// Engram seed head count.
    pub engram_seed_heads: usize,
    /// Active n-gram orders used by Engram hashing (e.g. `[2, 3]`).
    pub engram_orders: Vec<usize>,
    /// Decoder layer indices carrying Engram sites.
    pub engram_sites: Vec<usize>,
    /// `RoPE` base frequency (`rope_theta`).
    pub rope_theta: f32,
}

impl From<&CactHeader> for WhistleCactHeaderInfo {
    fn from(h: &CactHeader) -> Self {
        Self {
            tag: h.tag,
            magic_tag: format!("0x{:08X}", h.tag),
            num_tensors: h.num_tensors,
            codebook_len: h.codebook_len,
            kv_window: h.kv_window,
            kv_bits: h.kv_bits,
            vocab: h.vocab,
            out_vocab: h.out_vocab,
            d_model: h.d_model,
            num_heads: h.num_heads,
            num_kv_heads: h.num_kv_heads,
            num_layers: h.num_layers,
            qk_head_dim: h.qk_head_dim,
            v_head_dim: h.v_head_dim,
            max_seq_len: h.max_seq_len,
            hada_n: h.hada_n,
            mhc_lanes: h.mhc_lanes,
            sliding_window: h.sliding_window,
            global_mask_lo: h.global_mask_lo,
            global_mask_hi: h.global_mask_hi,
            qkv_conv_taps: h.qkv_conv_taps,
            engram_slots: h.engram_slots,
            engram_sub_dim: h.engram_sub_dim,
            num_engram_tables: h.num_engram_tables,
            engram_conv_taps: h.engram_conv_taps,
            engram_conv_dilation: h.engram_conv_dilation,
            engram_seed_heads: h.engram_seed_heads,
            engram_orders: h.engram_orders[..h.num_engram_orders.min(h.engram_orders.len())]
                .to_vec(),
            engram_sites: h.engram_sites[..h.num_engram_sites.min(h.engram_sites.len())].to_vec(),
            rope_theta: h.rope_theta,
        }
    }
}

/// Serializable view of Whistle's embedded `audio.manifest` tensor (`FP32[13]`).
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct AudioManifestInfo {
    /// Expected magic value (`3246.0`).
    pub magic: f32,
    /// Manifest format version.
    pub version: usize,
    /// Text token vocabulary size (`8192`).
    pub text_vocab: usize,
    /// Encoder macaron layer count (`8`).
    pub enc_layers: usize,
    /// Encoder `mHC` residual lane count (`4`).
    pub enc_lanes: usize,
    /// Encoder depthwise convolution kernel width (`9`).
    pub conv_kernel: usize,
    /// Convolutional stem channel width (`128`).
    pub stem_width: usize,
    /// Convolutional stem stride-2 stage count (`3`).
    pub stem_stages: usize,
    /// Log-mel frequency bin count (`80`).
    pub mel_bins: usize,
    /// Expected audio sample rate (`16000` Hz).
    pub sample_rate: usize,
    /// FFT size (`512`).
    pub n_fft: usize,
    /// STFT Hann window length in samples (`400` = 25 ms).
    pub window_samples: usize,
    /// STFT hop length in samples (`160` = 10 ms).
    pub hop_samples: usize,
}

impl From<&AudioManifest> for AudioManifestInfo {
    fn from(m: &AudioManifest) -> Self {
        Self {
            magic: m.magic,
            version: m.version,
            text_vocab: m.text_vocab,
            enc_layers: m.enc_layers,
            enc_lanes: m.enc_lanes,
            conv_kernel: m.conv_kernel,
            stem_width: m.stem_width,
            stem_stages: m.stem_stages,
            mel_bins: m.mel_bins,
            sample_rate: m.sample_rate,
            n_fft: m.n_fft,
            window_samples: m.window_samples,
            hop_samples: m.hop_samples,
        }
    }
}

/// Read-only `.cact` introspection metadata for a loaded [`crate::WhistleModel`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct WhistleCactInfo {
    /// Hex-formatted magic tag (`"0x05E12A84"`).
    pub magic_tag: String,
    /// Total tensor count declared in the `.cact` header (`681` for Whistle).
    pub num_tensors: usize,
    /// Total `.cact` file size in bytes.
    pub file_bytes: usize,
    /// Fixed binary header size in bytes (`196`).
    pub header_bytes: usize,
    /// Codebook table size in bytes (`112` for 28 floats).
    pub codebook_bytes: usize,
    /// Tensor directory size in bytes (`num_tensors * 44`).
    pub directory_bytes: usize,
    /// Sum of tensor payload bytes across all directory entries.
    pub tensor_payload_bytes: usize,
    /// Full parsed 196-byte `.cact` header fields.
    pub header: WhistleCactHeaderInfo,
    /// Parsed `audio.manifest` metadata.
    pub audio_manifest: AudioManifestInfo,
    /// 28 Lloyd-Max codebook centroids split into `cq2[4]`, `cq3[8]`, and `cq4[16]`.
    pub codebooks: CodebookCentroids,
    /// Tensor directory byte and count breakdown by architectural category.
    pub categories: Vec<CactTensorCategory>,
    /// Multi-lane residual (`mHC`) lane count (`4`).
    pub mhc_lanes: usize,
    /// Monarch Hadamard MLP width (`512` or `1024`).
    pub hada_n: usize,
    /// KV-cache quantization bit width (`8`).
    pub kv_bits: usize,
    /// Decoder layer indices carrying Engram sites.
    pub engram_sites: Vec<usize>,
    /// Active n-gram orders for Engram hashing.
    pub engram_orders: Vec<usize>,
    /// Embedded `SentencePiece` tokenizer vocabulary size.
    pub tokenizer_vocab_size: usize,
    /// Supported ISO 639-1 language codes.
    pub supported_languages: Vec<String>,
}

/// Compact log-mel spectrogram snapshot for X-ray visualization.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MelSpectrogramTrace {
    /// Number of time frames in [`Self::data`] (downsampled to `<= 180`).
    pub frames: usize,
    /// Raw un-downsampled 10 ms mel frame count prior to downsampling.
    pub raw_frames: usize,
    /// Number of 80 ms encoder frames after the 3x stride-2 convolutional stem.
    pub encoder_frames_80ms: usize,
    /// Number of mel frequency bins (`80`).
    pub bins: usize,
    /// Minimum value across [`Self::data`] for heatmap normalization.
    pub min_db: f32,
    /// Maximum value across [`Self::data`] for heatmap normalization.
    pub max_db: f32,
    /// Time-major `[frames][bins]` CMVN log-mel spectrogram matrix.
    pub data: Vec<Vec<f32>>,
}

/// Final beam-search hypothesis summary for X-ray inspection.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct BeamHypothesisTrace {
    /// Decoded UTF-8 transcript hypothesis.
    pub text: String,
    /// Length-normalized total score used to rank beams.
    pub score: f64,
    /// Cumulative acoustic log-probability across emitted tokens (excluding keyword bonus).
    pub acoustic_logprob: f64,
    /// Net cumulative log-probability bonus from [`crate::KeywordAutomaton`].
    pub keyword_bonus: f64,
    /// Number of emitted text tokens (excluding BOS, language tag, and EOS).
    pub token_count: usize,
}

/// Exact [`crate::KeywordAutomaton`] match fired on the winning transcript tokens.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct KeywordHit {
    /// Decoded matched keyword text.
    pub keyword: String,
    /// Inclusive-start, exclusive-end token index span `[start, end)` in transcript tokens.
    pub token_span: [usize; 2],
    /// Exact log-probability bonus banked by this match.
    pub bonus: f32,
}

/// Streaming partial transcript update emitted during a live Wyoming STT session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct SttPartialUpdate {
    /// Current transcript text at this point in the stream.
    pub text: String,
    /// Elapsed milliseconds since the start of the utterance.
    pub at_ms: u64,
}

/// Complete opt-in X-ray trace for a single Whistle STT transcription turn.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct SttTurnTrace {
    /// Final decoded transcript text.
    pub transcript: String,
    /// ISO 639-1 language code (`"en"`, `"de"`, `"fr"`, `"es"`, `"it"`, `"nl"`, `"pl"`).
    pub language: String,
    /// Sorted active decoder layer indices executed for this turn (e.g. `[0, 1, ..., 7]`).
    pub active_layers: Vec<usize>,
    /// Maximum decoder layers supported by Whistle (`8`).
    pub max_layers: usize,
    /// Input audio duration in milliseconds.
    pub audio_duration_ms: f64,
    /// Whether the 250–3500 Hz silence gate short-circuited inference.
    pub is_silence: bool,
    /// Measured 250–3500 Hz band dynamic range (`p99 - p10` dB).
    pub band_db_range: f32,
    /// Wall-clock duration of log-mel feature extraction in milliseconds.
    pub mel_ms: f64,
    /// Wall-clock duration of convolutional stem, encoder blocks, and cross-attention prep in ms.
    pub encoder_ms: f64,
    /// Wall-clock duration of autoregressive beam search decoding in milliseconds.
    pub decoder_ms: f64,
    /// Total wall-clock transcription duration in milliseconds.
    pub total_ms: f64,
    /// Real-time factor (`total_ms / audio_duration_ms`, or `0.0` for empty audio).
    pub rtf: f64,
    /// Downsampled signed waveform peaks (`<= 240` bins in `[-1.0, 1.0]`).
    pub waveform_peaks: Vec<f32>,
    /// Downsampled 80-bin log-mel spectrogram plus raw/80 ms frame counts.
    pub mel_spectrogram: MelSpectrogramTrace,
    /// Final ranked beam-search hypotheses (winning beam first).
    pub beams: Vec<BeamHypothesisTrace>,
    /// Exact [`crate::KeywordAutomaton`] matches and bonuses on the winning beam.
    pub keyword_hits: Vec<KeywordHit>,
    /// Streaming partial transcript updates observed during a live session (empty in batch mode).
    pub partials: Vec<SttPartialUpdate>,
}

impl SttTurnTrace {
    /// Builds a lightweight summary trace without detailed waveform/spectrogram/beam tensors.
    ///
    /// Used when live tracing is observing turn completions without detailed tensor capture,
    /// or as a fallback for mock transcribers.
    #[must_use]
    pub fn minimal_from_transcript(
        pcm_16k_f32: &[f32],
        transcript: &Transcript,
        layers: usize,
        total_ms: f64,
    ) -> Self {
        let audio_duration_ms = audio_duration_ms(pcm_16k_f32.len());
        let rtf = if audio_duration_ms > 0.0 {
            total_ms / audio_duration_ms
        } else {
            0.0
        };
        Self {
            transcript: transcript.text.clone(),
            language: transcript.language.code().to_owned(),
            active_layers: active_layers_for_depth(layers),
            max_layers: MAX_DECODER_LAYERS,
            audio_duration_ms,
            is_silence: transcript.text.is_empty(),
            band_db_range: 0.0,
            mel_ms: 0.0,
            encoder_ms: 0.0,
            decoder_ms: 0.0,
            total_ms,
            rtf,
            waveform_peaks: Vec::new(),
            mel_spectrogram: MelSpectrogramTrace {
                frames: 0,
                raw_frames: 0,
                encoder_frames_80ms: 0,
                bins: MEL_BINS,
                min_db: 0.0,
                max_db: 0.0,
                data: Vec::new(),
            },
            beams: Vec::new(),
            keyword_hits: Vec::new(),
            partials: Vec::new(),
        }
    }
}

/// Converts a 16 kHz sample count into milliseconds.
#[must_use]
pub fn audio_duration_ms(num_samples: usize) -> f64 {
    (num_samples as f64) * 1000.0 / (SAMPLE_RATE as f64)
}

/// Downsamples 16 kHz PCM samples into at most `max_bins` signed peak amplitudes in `[-1.0, 1.0]`.
///
/// Each bin selects the sample with the largest absolute magnitude in its proportional window,
/// preserving polarity for oscilloscope waveform rendering.
#[must_use]
pub fn compute_waveform_peaks(pcm: &[f32], max_bins: usize) -> Vec<f32> {
    if pcm.is_empty() || max_bins == 0 {
        return Vec::new();
    }
    if pcm.len() <= max_bins {
        return pcm.iter().map(|&s| sanitize_peak(s)).collect();
    }

    let mut peaks = Vec::with_capacity(max_bins);
    let total = pcm.len();
    for bin in 0..max_bins {
        let start = (bin * total) / max_bins;
        let end = (((bin + 1) * total) / max_bins).max(start + 1).min(total);
        let mut best = 0.0f32;
        let mut best_abs = -1.0f32;
        for &raw in &pcm[start..end] {
            let s = sanitize_peak(raw);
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

#[inline]
fn sanitize_peak(sample: f32) -> f32 {
    if sample.is_finite() {
        sample.clamp(-1.0, 1.0)
    } else {
        0.0
    }
}

/// Builds a compact [`MelSpectrogramTrace`] from row-major `[raw_frames, bins]` log-mel features,
/// downsampling time frames by bucket averaging whenever `raw_frames > max_frames`.
#[must_use]
pub fn build_mel_spectrogram_trace(
    mel: &[f32],
    raw_frames: usize,
    bins: usize,
    encoder_frames_80ms: usize,
    max_frames: usize,
) -> MelSpectrogramTrace {
    if raw_frames == 0 || bins == 0 || max_frames == 0 || mel.len() < raw_frames * bins {
        return MelSpectrogramTrace {
            frames: 0,
            raw_frames,
            encoder_frames_80ms,
            bins,
            min_db: 0.0,
            max_db: 0.0,
            data: Vec::new(),
        };
    }

    let out_frames = raw_frames.min(max_frames);
    let mut data = Vec::with_capacity(out_frames);
    let mut min_db = f32::INFINITY;
    let mut max_db = f32::NEG_INFINITY;

    if raw_frames <= max_frames {
        for t in 0..raw_frames {
            let row = &mel[t * bins..(t + 1) * bins];
            for &v in row {
                if v.is_finite() {
                    if v < min_db {
                        min_db = v;
                    }
                    if v > max_db {
                        max_db = v;
                    }
                }
            }
            data.push(row.to_vec());
        }
    } else {
        for out_t in 0..out_frames {
            let start = (out_t * raw_frames) / out_frames;
            let end = (((out_t + 1) * raw_frames) / out_frames)
                .max(start + 1)
                .min(raw_frames);
            let count = (end - start) as f32;
            let mut row = vec![0.0f32; bins];
            for src_t in start..end {
                let src_row = &mel[src_t * bins..(src_t + 1) * bins];
                for (dst, &v) in row.iter_mut().zip(src_row.iter()) {
                    *dst += v;
                }
            }
            for v in &mut row {
                *v /= count;
                if v.is_finite() {
                    if *v < min_db {
                        min_db = *v;
                    }
                    if *v > max_db {
                        max_db = *v;
                    }
                }
            }
            data.push(row);
        }
    }

    if !min_db.is_finite() || !max_db.is_finite() {
        min_db = 0.0;
        max_db = 0.0;
    }

    MelSpectrogramTrace {
        frames: out_frames,
        raw_frames,
        encoder_frames_80ms,
        bins,
        min_db,
        max_db,
        data,
    }
}

/// Category slot indices for Whistle `.cact` tensor classification.
#[derive(Clone, Copy)]
enum CategorySlot {
    Embeddings = 0,
    EncoderBlocks = 1,
    ConvStem = 2,
    DecoderBlocks = 3,
    MhcRouting = 4,
    EngramTables = 5,
    AudioManifest = 6,
    Tokenizer = 7,
}

const CATEGORY_SPECS: [(&str, &str); 8] = [
    ("embeddings", "Tied Embeddings (CQ4)"),
    ("encoder_blocks", "Encoder Blocks (Macaron)"),
    ("conv_stem", "Conv Stem (3x Stride-2)"),
    ("decoder_blocks", "Decoder & Cross-Attn Blocks"),
    ("mhc_routing", "mHC 4-Lane Residual Routing"),
    ("engram_tables", "Engram Hash Tables"),
    ("audio_manifest", "audio.manifest & Mel Filterbank"),
    ("tokenizer", "SentencePiece BPE Tokenizer"),
];

struct TensorLayoutRanges {
    dec_blocks_end: usize,
    dec_mhc_end: usize,
    hada_perm_end: usize,
    eng_end: usize,
    dec_final_norm_idx: usize,
    audio_manifest_idx: usize,
    cross_end: usize,
    pe_gate_idx: usize,
    enc_blocks_end: usize,
    enc_mhc_end: usize,
    enc_final_norm_idx: usize,
    stem_end: usize,
    mel_filterbank_idx: usize,
}

impl TensorLayoutRanges {
    const fn from_header(header: &CactHeader, manifest: &AudioManifest) -> Self {
        let dec_blocks_end = 1 + 27 * header.num_layers;
        let dec_mhc_end = dec_blocks_end + 9;
        let hada_perm_end = dec_mhc_end + 2;
        let eng_end = hada_perm_end + 4 * header.num_engram_sites;
        let dec_final_norm_idx = eng_end;
        let audio_manifest_idx = dec_final_norm_idx + 1;
        let cross_end = audio_manifest_idx + 1 + 10 * header.num_layers;
        let pe_gate_idx = cross_end;
        let enc_blocks_end = pe_gate_idx + 1 + 43 * manifest.enc_layers;
        let enc_mhc_end = enc_blocks_end + 9;
        let enc_final_norm_idx = enc_mhc_end;
        let stem_end = enc_final_norm_idx + 1 + 6;
        let mel_filterbank_idx = stem_end;
        Self {
            dec_blocks_end,
            dec_mhc_end,
            hada_perm_end,
            eng_end,
            dec_final_norm_idx,
            audio_manifest_idx,
            cross_end,
            pe_gate_idx,
            enc_blocks_end,
            enc_mhc_end,
            enc_final_norm_idx,
            stem_end,
            mel_filterbank_idx,
        }
    }

    const fn classify(&self, idx: usize) -> CategorySlot {
        if idx == 0 {
            CategorySlot::Embeddings
        } else if idx < self.dec_blocks_end {
            CategorySlot::DecoderBlocks
        } else if idx < self.dec_mhc_end {
            CategorySlot::MhcRouting
        } else if idx < self.hada_perm_end {
            CategorySlot::DecoderBlocks
        } else if idx < self.eng_end {
            CategorySlot::EngramTables
        } else if idx == self.dec_final_norm_idx {
            CategorySlot::DecoderBlocks
        } else if idx == self.audio_manifest_idx {
            CategorySlot::AudioManifest
        } else if idx < self.cross_end {
            CategorySlot::DecoderBlocks
        } else if idx == self.pe_gate_idx || idx < self.enc_blocks_end {
            CategorySlot::EncoderBlocks
        } else if idx < self.enc_mhc_end {
            CategorySlot::MhcRouting
        } else if idx == self.enc_final_norm_idx {
            CategorySlot::EncoderBlocks
        } else if idx < self.stem_end {
            CategorySlot::ConvStem
        } else if idx == self.mel_filterbank_idx {
            CategorySlot::AudioManifest
        } else {
            CategorySlot::Tokenizer
        }
    }
}

/// Parses the read-only `.cact` tensor directory from raw archive bytes and assembles
/// [`WhistleCactInfo`] for UI model exploration.
#[must_use]
pub fn introspect_cact_bytes(
    bytes: &[u8],
    header: &CactHeader,
    manifest: &AudioManifest,
    codebooks: &Codebooks,
    tokenizer_vocab_size: usize,
) -> WhistleCactInfo {
    let file_bytes = bytes.len();
    let codebook_bytes = header.codebook_len * 4;
    let dir_start = CACT_HEADER_BYTES + codebook_bytes;
    let directory_bytes = header.num_tensors * CACT_DIR_ENTRY_BYTES;
    let layout = TensorLayoutRanges::from_header(header, manifest);

    let mut categories: Vec<CactTensorCategory> = CATEGORY_SPECS
        .iter()
        .map(|&(name, label)| CactTensorCategory {
            name: name.to_owned(),
            label: label.to_owned(),
            tensor_count: 0,
            bytes: 0,
            share_pct: 0.0,
            cq_tensors: 0,
            fp16_tensors: 0,
            fp32_tensors: 0,
            raw_tensors: 0,
        })
        .collect();

    let mut tensor_payload_bytes = 0usize;
    for idx in 0..header.num_tensors {
        let off = dir_start + idx * CACT_DIR_ENTRY_BYTES;
        if off + CACT_DIR_ENTRY_BYTES > bytes.len() {
            break;
        }
        let dtype_u8 = bytes[off];
        let nbytes = u64::from_le_bytes([
            bytes[off + 28],
            bytes[off + 29],
            bytes[off + 30],
            bytes[off + 31],
            bytes[off + 32],
            bytes[off + 33],
            bytes[off + 34],
            bytes[off + 35],
        ]) as usize;

        tensor_payload_bytes = tensor_payload_bytes.saturating_add(nbytes);
        let cat = &mut categories[layout.classify(idx) as usize];
        cat.tensor_count += 1;
        cat.bytes = cat.bytes.saturating_add(nbytes);
        match dtype_u8 {
            1 => cat.fp16_tensors += 1,
            2 => cat.fp32_tensors += 1,
            3 => cat.cq_tensors += 1,
            4 => cat.raw_tensors += 1,
            _ => {}
        }
    }

    let denom = file_bytes.max(1) as f32;
    for cat in &mut categories {
        cat.share_pct = (cat.bytes as f32) * 100.0 / denom;
    }

    let header_info = WhistleCactHeaderInfo::from(header);
    let audio_manifest = AudioManifestInfo::from(manifest);
    let engram_sites = header_info.engram_sites.clone();
    let engram_orders = header_info.engram_orders.clone();
    let magic_tag = header_info.magic_tag.clone();

    WhistleCactInfo {
        magic_tag,
        num_tensors: header.num_tensors,
        file_bytes,
        header_bytes: CACT_HEADER_BYTES,
        codebook_bytes,
        directory_bytes,
        tensor_payload_bytes,
        header: header_info,
        audio_manifest,
        codebooks: CodebookCentroids::from(codebooks),
        categories,
        mhc_lanes: header.mhc_lanes,
        hada_n: header.hada_n,
        kv_bits: header.kv_bits,
        engram_sites,
        engram_orders,
        tokenizer_vocab_size,
        supported_languages: Language::ALL.iter().map(|l| l.code().to_owned()).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cact::{AUDIO_MANIFEST_MAGIC, CACT_MAGIC, WHISTLE_NUM_TENSORS};

    fn synthetic_header_and_manifest() -> (CactHeader, AudioManifest, Codebooks) {
        let mut engram_orders = [0usize; 4];
        engram_orders[0] = 2;
        engram_orders[1] = 3;
        let mut engram_sites = [0usize; 16];
        engram_sites[0] = 2;
        engram_sites[1] = 5;

        let header = CactHeader {
            tag: CACT_MAGIC,
            num_tensors: WHISTLE_NUM_TENSORS,
            codebook_len: 28,
            kv_window: 0,
            kv_bits: 8,
            vocab: 8199,
            out_vocab: 8192,
            d_model: 512,
            num_heads: 8,
            num_kv_heads: 2,
            num_layers: 8,
            qk_head_dim: 48,
            v_head_dim: 64,
            max_seq_len: 448,
            hada_n: 512,
            mhc_lanes: 4,
            sliding_window: 0,
            global_mask_lo: 0xFF,
            global_mask_hi: 0,
            qkv_conv_taps: 3,
            engram_slots: 1024,
            engram_sub_dim: 128,
            num_engram_tables: 4,
            engram_conv_taps: 3,
            engram_conv_dilation: 1,
            engram_seed_heads: 2,
            num_engram_orders: 2,
            engram_orders,
            num_engram_sites: 2,
            engram_sites,
            rope_theta: 10_000.0,
        };

        let manifest = AudioManifest {
            magic: AUDIO_MANIFEST_MAGIC,
            version: 1,
            text_vocab: 8192,
            enc_layers: 8,
            enc_lanes: 4,
            conv_kernel: 9,
            stem_width: 128,
            stem_stages: 3,
            mel_bins: 80,
            sample_rate: 16_000,
            n_fft: 512,
            window_samples: 400,
            hop_samples: 160,
        };

        let raw_cb: Vec<f32> = (0..28).map(|i| (i as f32 - 13.5) * 0.1).collect();
        let codebooks = Codebooks::from_slice(&raw_cb).expect("28 codebook values");
        (header, manifest, codebooks)
    }

    #[test]
    fn cact_introspection_classifies_all_681_whistle_tensors_and_codebooks() {
        let (header, manifest, codebooks) = synthetic_header_and_manifest();
        let dir_start = CACT_HEADER_BYTES + header.codebook_len * 4;
        let dir_bytes = header.num_tensors * CACT_DIR_ENTRY_BYTES;
        let payload_per_tensor = 100usize;
        let total_file_bytes = dir_start + dir_bytes + header.num_tensors * payload_per_tensor;
        let mut raw = vec![0u8; total_file_bytes];

        for idx in 0..header.num_tensors {
            let off = dir_start + idx * CACT_DIR_ENTRY_BYTES;
            // Alternate dtypes to verify dtype tallies.
            raw[off] = match idx {
                0 => 3,         // CQ embedding
                237 | 679 => 2, // FP32 audio.manifest & mel_filterbank
                680 => 4,       // RAW tokenizer
                _ if idx % 2 == 0 => 3,
                _ => 1,
            };
            let nbytes = (payload_per_tensor as u64).to_le_bytes();
            raw[off + 28..off + 36].copy_from_slice(&nbytes);
        }

        let info = introspect_cact_bytes(&raw, &header, &manifest, &codebooks, 8199);

        assert_eq!(info.magic_tag, "0x05E12A84");
        assert_eq!(info.num_tensors, 681);
        assert_eq!(info.file_bytes, total_file_bytes);
        assert_eq!(info.header_bytes, 196);
        assert_eq!(info.codebook_bytes, 112);
        assert_eq!(info.directory_bytes, 681 * 44);
        assert_eq!(info.tensor_payload_bytes, 681 * payload_per_tensor);
        assert_eq!(info.mhc_lanes, 4);
        assert_eq!(info.hada_n, 512);
        assert_eq!(info.kv_bits, 8);
        assert_eq!(info.engram_sites, vec![2, 5]);
        assert_eq!(info.engram_orders, vec![2, 3]);
        assert_eq!(info.tokenizer_vocab_size, 8199);
        assert_eq!(info.codebooks.cq2.len(), 4);
        assert_eq!(info.codebooks.cq3.len(), 8);
        assert_eq!(info.codebooks.cq4.len(), 16);
        assert!((info.codebooks.cq2[0] - codebooks.cb2[0]).abs() < 1e-6);
        assert!((info.codebooks.cq3[7] - codebooks.cb3[7]).abs() < 1e-6);
        assert!((info.codebooks.cq4[15] - codebooks.cb4[15]).abs() < 1e-6);

        let by_name = |name: &str| {
            info.categories
                .iter()
                .find(|c| c.name == name)
                .expect("expected category")
        };
        assert_eq!(by_name("embeddings").tensor_count, 1);
        assert_eq!(by_name("encoder_blocks").tensor_count, 346);
        assert_eq!(by_name("conv_stem").tensor_count, 6);
        assert_eq!(by_name("decoder_blocks").tensor_count, 299);
        assert_eq!(by_name("mhc_routing").tensor_count, 18);
        assert_eq!(by_name("engram_tables").tensor_count, 8);
        assert_eq!(by_name("audio_manifest").tensor_count, 2);
        assert_eq!(by_name("tokenizer").tensor_count, 1);

        let sum_tensors: usize = info.categories.iter().map(|c| c.tensor_count).sum();
        let sum_bytes: usize = info.categories.iter().map(|c| c.bytes).sum();
        assert_eq!(sum_tensors, 681);
        assert_eq!(sum_bytes, 681 * payload_per_tensor);

        // Verify serde serialization succeeds cleanly.
        let json = serde_json::to_value(&info).expect("serialize WhistleCactInfo");
        assert_eq!(json["magic_tag"], "0x05E12A84");
        assert_eq!(json["codebooks"]["cq4"].as_array().unwrap().len(), 16);
    }

    #[test]
    fn waveform_peaks_respect_bounds_and_preserve_polarity() {
        assert_eq!(
            compute_waveform_peaks(&[], MAX_WAVEFORM_PEAK_BINS),
            Vec::<f32>::new()
        );

        let short = vec![-0.5, 0.25, 1.5, -2.0, f32::NAN];
        let short_peaks = compute_waveform_peaks(&short, MAX_WAVEFORM_PEAK_BINS);
        assert_eq!(short_peaks, vec![-0.5, 0.25, 1.0, -1.0, 0.0]);

        // 16,000 samples (1 second) downsampled to <= 240 bins.
        let mut long = vec![0.05f32; 16_000];
        long[100] = -0.85;
        long[8_000] = 0.92;
        let peaks = compute_waveform_peaks(&long, MAX_WAVEFORM_PEAK_BINS);
        assert_eq!(peaks.len(), MAX_WAVEFORM_PEAK_BINS);
        assert!(peaks.iter().all(|&v| (-1.0..=1.0).contains(&v)));
        assert!(peaks.iter().any(|&v| (v + 0.85).abs() < 1e-6));
        assert!(peaks.iter().any(|&v| (v - 0.92).abs() < 1e-6));
    }

    #[test]
    fn mel_spectrogram_downsamples_above_180_frames_and_preserves_short_clips() {
        // Short clip (50 frames <= 180): preserved 1:1.
        let raw_short = 50usize;
        let mel_short: Vec<f32> = (0..raw_short * MEL_BINS)
            .map(|i| (i as f32) * 0.01 - 2.0)
            .collect();
        let tr_short = build_mel_spectrogram_trace(
            &mel_short,
            raw_short,
            MEL_BINS,
            raw_short.div_ceil(8),
            MAX_MEL_TRACE_FRAMES,
        );
        assert_eq!(tr_short.frames, 50);
        assert_eq!(tr_short.raw_frames, 50);
        assert_eq!(tr_short.encoder_frames_80ms, 7);
        assert_eq!(tr_short.bins, MEL_BINS);
        assert_eq!(tr_short.data.len(), 50);
        assert_eq!(tr_short.data[0].len(), MEL_BINS);
        assert!((tr_short.min_db - (-2.0)).abs() < 1e-5);
        assert!(tr_short.max_db > tr_short.min_db);

        // Long clip (360 frames > 180): downsampled to exactly 180 frames by bucket averaging.
        let raw_long = 360usize;
        let mut mel_long = vec![0.0f32; raw_long * MEL_BINS];
        for t in 0..raw_long {
            for b in 0..MEL_BINS {
                mel_long[t * MEL_BINS + b] = (t as f32) + (b as f32) * 0.001;
            }
        }
        let tr_long = build_mel_spectrogram_trace(
            &mel_long,
            raw_long,
            MEL_BINS,
            raw_long.div_ceil(8),
            MAX_MEL_TRACE_FRAMES,
        );
        assert_eq!(tr_long.frames, 180);
        assert_eq!(tr_long.raw_frames, 360);
        assert_eq!(tr_long.encoder_frames_80ms, 45);
        assert_eq!(tr_long.data.len(), 180);
        assert_eq!(tr_long.data[0].len(), MEL_BINS);
        // Frame 0 averages raw frames 0 and 1 -> 0.5 at bin 0.
        assert!((tr_long.data[0][0] - 0.5).abs() < 1e-5);
        // Frame 179 averages raw frames 358 and 359 -> 358.5 at bin 0.
        assert!((tr_long.data[179][0] - 358.5).abs() < 1e-4);
    }
}
