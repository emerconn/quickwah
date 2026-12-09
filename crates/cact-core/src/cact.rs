//! Zero-copy `.cact` binary model loader and `SentencePiece` BPE tokenizer.
//!
//! Parses the 196-byte Needle 3 / Whistle header (`0x05E12A84`), 28-float
//! Lloyd-Max codebooks, positional tensor directory, CQ2/CQ4 quantized
//! weight descriptors, model-specific payloads (`audio.manifest`, `heads.manifest`,
//! or headless), and embedded `SentencePiece` BPE tokenizer.

use std::cmp::Ordering;
use std::collections::{BinaryHeap, HashMap};
use std::fs::File;
use std::path::Path;

use memmap2::Mmap;

use crate::heads::{ProbeHeads, load_probe_heads};
use crate::{CactError, Result};

/// Expected magic tag for Needle 3 / Whistle `.cact` files.
pub const CACT_MAGIC: u32 = 0x05E1_2A84;

/// Expected tensor directory count for `whistle.cact`.
pub const WHISTLE_NUM_TENSORS: usize = 681;

/// Expected audio manifest magic value (`audio.manifest[0]`).
pub const AUDIO_MANIFEST_MAGIC: f32 = 3246.0;

/// Header size in bytes (`49 * 4`).
const HEADER_BYTES: usize = 196;

/// Directory entry size in bytes.
const DIR_ENTRY_BYTES: usize = 44;

/// Token IDs for special and language tokens in `whistle.cact`.
pub const TEXT_VOCAB_SIZE: usize = 8192;
/// First language token ID (`<|en|>`).
pub const LANG_TOKEN_BASE: u32 = 8192;

/// Parsed 196-byte `.cact` file header.
#[derive(Debug, Clone)]
pub struct CactHeader {
    pub tag: u32,
    pub num_tensors: usize,
    pub codebook_len: usize,
    pub kv_window: usize,
    pub kv_bits: usize,
    pub vocab: usize,
    pub out_vocab: usize,
    pub d_model: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub num_layers: usize,
    pub qk_head_dim: usize,
    pub v_head_dim: usize,
    pub max_seq_len: usize,
    pub hada_n: usize,
    pub mhc_lanes: usize,
    pub sliding_window: usize,
    pub global_mask_lo: u32,
    pub global_mask_hi: u32,
    pub qkv_conv_taps: usize,
    pub engram_slots: usize,
    pub engram_sub_dim: usize,
    pub num_engram_tables: usize,
    pub engram_conv_taps: usize,
    pub engram_conv_dilation: usize,
    pub engram_seed_heads: usize,
    pub num_engram_orders: usize,
    pub engram_orders: [usize; 4],
    pub num_engram_sites: usize,
    pub engram_sites: [usize; 16],
    pub rope_theta: f32,
}

/// Parsed `audio.manifest` (tensor #237, `FP32[13]`).
#[derive(Debug, Clone)]
pub struct AudioManifest {
    pub magic: f32,
    pub version: usize,
    pub text_vocab: usize,
    pub enc_layers: usize,
    pub enc_lanes: usize,
    pub conv_kernel: usize,
    pub stem_width: usize,
    pub stem_stages: usize,
    pub mel_bins: usize,
    pub sample_rate: usize,
    pub n_fft: usize,
    pub window_samples: usize,
    pub hop_samples: usize,
}

/// Tensor storage dtype in the `.cact` directory.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dtype {
    Fp16 = 1,
    Fp32 = 2,
    Cq = 3,
    Raw = 4,
}

impl Dtype {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            1 => Ok(Self::Fp16),
            2 => Ok(Self::Fp32),
            3 => Ok(Self::Cq),
            4 => Ok(Self::Raw),
            other => Err(CactError::InvalidModelFormat(format!(
                "unknown tensor dtype {other}"
            ))),
        }
    }
}

/// Metadata for a single entry in the `.cact` tensor directory.
#[derive(Debug, Clone)]
pub struct TensorDesc {
    pub dtype: Dtype,
    pub ndim: usize,
    pub shape: [usize; 4],
    pub offset: usize,
    pub nbytes: usize,
    pub group_size: usize,
    pub bits: usize,
}

/// Pre-quantized Lloyd-Max codebooks for CQ2, CQ3, and CQ4.
#[derive(Debug, Clone)]
pub struct Codebooks {
    pub cb2: [f32; 4],
    pub cb3: [f32; 8],
    pub cb4: [f32; 16],
    pub cb2_i8: [i8; 4],
    pub cb2_scale: f32,
    pub cb3_i8: [i8; 8],
    pub cb3_scale: f32,
    pub cb4_i8: [i8; 16],
    pub cb4_scale: f32,
}

impl Codebooks {
    /// Builds quantized codebooks from the 28-float header table (`cb2[4] | cb3[8] | cb4[16]`).
    pub fn from_slice(raw: &[f32]) -> Result<Self> {
        if raw.len() != 28 {
            return Err(CactError::InvalidModelFormat(format!(
                "expected 28 codebook floats, got {}",
                raw.len()
            )));
        }
        let mut cb2 = [0.0f32; 4];
        let mut cb3 = [0.0f32; 8];
        let mut cb4 = [0.0f32; 16];
        cb2.copy_from_slice(&raw[0..4]);
        cb3.copy_from_slice(&raw[4..12]);
        cb4.copy_from_slice(&raw[12..28]);

        let (cb2_i8, cb2_scale) = quantize_codebook::<4>(&cb2);
        let (cb3_i8, cb3_scale) = quantize_codebook::<8>(&cb3);
        let (cb4_i8, cb4_scale) = quantize_codebook::<16>(&cb4);

        Ok(Self {
            cb2,
            cb3,
            cb4,
            cb2_i8,
            cb2_scale,
            cb3_i8,
            cb3_scale,
            cb4_i8,
            cb4_scale,
        })
    }

    fn table_and_scale(&self, bits: usize) -> Result<([i8; 16], f32)> {
        let mut table = [0i8; 16];
        match bits {
            2 => {
                table[..4].copy_from_slice(&self.cb2_i8);
                Ok((table, self.cb2_scale))
            }
            3 => {
                table[..8].copy_from_slice(&self.cb3_i8);
                Ok((table, self.cb3_scale))
            }
            4 => {
                table.copy_from_slice(&self.cb4_i8);
                Ok((table, self.cb4_scale))
            }
            other => Err(CactError::InvalidModelFormat(format!(
                "unsupported CQ bit width {other}"
            ))),
        }
    }
}

fn quantize_codebook<const N: usize>(cb: &[f32; N]) -> ([i8; N], f32) {
    let max_abs = cb.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
    let scale = if max_abs > 0.0 { max_abs / 127.0 } else { 1.0 };
    let mut table = [0i8; N];
    for (dst, &v) in table.iter_mut().zip(cb.iter()) {
        let q = (v / scale + 0.5).floor().clamp(-127.0, 127.0) as i8;
        *dst = q;
    }
    (table, scale)
}

/// Quantized weight matrix descriptor (zero-copy packed indices in mmap + pre-scaled group norms).
#[derive(Debug, Clone)]
pub struct QMat {
    pub rows: usize,
    pub cols: usize,
    pub group_size: usize,
    pub bits: u8,
    pub n_groups: usize,
    pub row_bytes: usize,
    /// Byte offset of the packed indices inside the memory-mapped `.cact` file.
    pub data_offset: usize,
    /// Quantized codebook lookup table (first `1 << bits` entries valid).
    pub table: [i8; 16],
    /// Pre-scaled per-group norms: `fp16_norm[r, g] * cb_scale` (length `rows * n_groups`).
    pub nf: Vec<f32>,
    /// 4-row-tiled per-group norms `[row_quad, gi, 4]` (length `(rows / 4) * n_groups * 4`)
    /// for single-instruction vector scale loads in 4-row-unrolled SIMD kernels.
    pub nf_tiled4: Vec<f32>,
    /// Optional owned packed index buffer for matrices constructed at load time
    /// (e.g., via [`QMat::concat_rows`] / [`QMat::concat_row_slices`]) whose rows
    /// are not contiguous in the backing `.cact` mmap. When `None`, packed indices
    /// are read zero-copy from `mmap[data_offset .. data_offset + rows * row_bytes]`.
    pub owned_indices: Option<Vec<u8>>,
}

impl QMat {
    /// Tiles per-group norms from row-major `[row, gi]` into 4-row blocks `[row_quad, gi, 4]`
    /// for all full 4-row quads (`rows / 4`). Remainder rows (`rows % 4`) read `nf` directly.
    #[must_use]
    pub fn tile_nf4(nf: &[f32], rows: usize, n_groups: usize) -> Vec<f32> {
        let n_quads = rows / 4;
        let mut tiled = Vec::with_capacity(n_quads * n_groups * 4);
        for q in 0..n_quads {
            let r0 = q * 4;
            for gi in 0..n_groups {
                tiled.push(nf[r0 * n_groups + gi]);
                tiled.push(nf[(r0 + 1) * n_groups + gi]);
                tiled.push(nf[(r0 + 2) * n_groups + gi]);
                tiled.push(nf[(r0 + 3) * n_groups + gi]);
            }
        }
        tiled
    }

    /// Returns the packed index slice for this matrix (zero-copy from `mmap`, or from
    /// `owned_indices` for fused matrices).
    #[inline]
    #[must_use]
    pub fn indices<'a>(&'a self, mmap: &'a [u8]) -> &'a [u8] {
        if let Some(owned) = &self.owned_indices {
            owned.as_slice()
        } else {
            &mmap[self.data_offset..self.data_offset + self.rows * self.row_bytes]
        }
    }

    /// Returns the packed index slice for a single row.
    #[inline]
    #[must_use]
    pub fn row_indices<'a>(&'a self, mmap: &'a [u8], row: usize) -> &'a [u8] {
        if let Some(owned) = &self.owned_indices {
            let start = row * self.row_bytes;
            &owned[start..start + self.row_bytes]
        } else {
            let start = self.data_offset + row * self.row_bytes;
            &mmap[start..start + self.row_bytes]
        }
    }

    /// Extracts a contiguous row range `[row_start .. row_start + row_count)` as a `QMat`.
    ///
    /// Zero-copy for mmap-backed matrices (`owned_indices == None`); copies only the
    /// requested row range for owned-buffer matrices. Recomputes `nf_tiled4` for the
    /// sliced row alignment.
    pub fn slice_rows(&self, row_start: usize, row_count: usize) -> Result<Self> {
        let row_end = row_start.checked_add(row_count).ok_or_else(|| {
            CactError::InvalidModelFormat("QMat::slice_rows row range overflow".into())
        })?;
        if row_end > self.rows {
            return Err(CactError::InvalidModelFormat(format!(
                "QMat::slice_rows range {row_start}..{row_end} exceeds matrix rows {}",
                self.rows
            )));
        }
        let nf_start = row_start * self.n_groups;
        let nf_end = row_end * self.n_groups;
        if nf_end > self.nf.len() {
            return Err(CactError::InvalidModelFormat(format!(
                "QMat::slice_rows norm slice {nf_start}..{nf_end} exceeds nf len {}",
                self.nf.len()
            )));
        }
        let nf = self.nf[nf_start..nf_end].to_vec();
        let nf_tiled4 = Self::tile_nf4(&nf, row_count, self.n_groups);

        let (data_offset, owned_indices) = if let Some(owned) = &self.owned_indices {
            let byte_start = row_start * self.row_bytes;
            let byte_end = row_end * self.row_bytes;
            if byte_end > owned.len() {
                return Err(CactError::InvalidModelFormat(format!(
                    "QMat::slice_rows owned bytes {byte_start}..{byte_end} exceed len {}",
                    owned.len()
                )));
            }
            (0, Some(owned[byte_start..byte_end].to_vec()))
        } else {
            let byte_off = row_start.checked_mul(self.row_bytes).ok_or_else(|| {
                CactError::InvalidModelFormat("QMat::slice_rows byte offset overflow".into())
            })?;
            let data_offset = self.data_offset.checked_add(byte_off).ok_or_else(|| {
                CactError::InvalidModelFormat("QMat::slice_rows data_offset overflow".into())
            })?;
            (data_offset, None)
        };

        Ok(Self {
            rows: row_count,
            cols: self.cols,
            group_size: self.group_size,
            bits: self.bits,
            n_groups: self.n_groups,
            row_bytes: self.row_bytes,
            data_offset,
            table: self.table,
            nf,
            nf_tiled4,
            owned_indices,
        })
    }

    /// Validates a single slice entry for [`QMat::concat_row_slices`] and returns its
    /// mmap byte range `(abs_start, abs_end)` if it is mmap-backed and non-empty.
    fn validate_concat_slice(
        &self,
        first: &Self,
        idx: usize,
        row_start: usize,
        row_count: usize,
        mmap_len: usize,
    ) -> Result<Option<(usize, usize)>> {
        if self.cols != first.cols
            || self.group_size != first.group_size
            || self.bits != first.bits
            || self.n_groups != first.n_groups
            || self.row_bytes != first.row_bytes
            || self.table != first.table
        {
            return Err(CactError::InvalidModelFormat(format!(
                "QMat::concat_row_slices metadata mismatch at index {idx}: \
                 expected (cols={}, group_size={}, bits={}, n_groups={}, row_bytes={}), \
                 got (cols={}, group_size={}, bits={}, n_groups={}, row_bytes={})",
                first.cols,
                first.group_size,
                first.bits,
                first.n_groups,
                first.row_bytes,
                self.cols,
                self.group_size,
                self.bits,
                self.n_groups,
                self.row_bytes,
            )));
        }

        let row_end = row_start.checked_add(row_count).ok_or_else(|| {
            CactError::InvalidModelFormat(format!(
                "QMat::concat_row_slices row range overflow at index {idx}"
            ))
        })?;
        if row_end > self.rows {
            return Err(CactError::InvalidModelFormat(format!(
                "QMat::concat_row_slices range {row_start}..{row_end} exceeds rows {} at index {idx}",
                self.rows
            )));
        }
        if row_end * self.n_groups > self.nf.len() {
            return Err(CactError::InvalidModelFormat(format!(
                "QMat::concat_row_slices norm slice exceeds nf len at index {idx}"
            )));
        }

        let byte_start = row_start.checked_mul(self.row_bytes).ok_or_else(|| {
            CactError::InvalidModelFormat(format!(
                "QMat::concat_row_slices byte offset overflow at index {idx}"
            ))
        })?;
        let byte_end = row_end.checked_mul(self.row_bytes).ok_or_else(|| {
            CactError::InvalidModelFormat(format!(
                "QMat::concat_row_slices byte length overflow at index {idx}"
            ))
        })?;

        if let Some(owned) = &self.owned_indices {
            if byte_end > owned.len() {
                return Err(CactError::InvalidModelFormat(format!(
                    "QMat::concat_row_slices owned bytes exceed len at index {idx}"
                )));
            }
            Ok(None)
        } else {
            let abs_start = self.data_offset.checked_add(byte_start).ok_or_else(|| {
                CactError::InvalidModelFormat(format!(
                    "QMat::concat_row_slices mmap start overflow at index {idx}"
                ))
            })?;
            let abs_end = self.data_offset.checked_add(byte_end).ok_or_else(|| {
                CactError::InvalidModelFormat(format!(
                    "QMat::concat_row_slices mmap end overflow at index {idx}"
                ))
            })?;
            if abs_end > mmap_len {
                return Err(CactError::InvalidModelFormat(format!(
                    "QMat::concat_row_slices mmap slice {abs_start}..{abs_end} exceeds mmap len {mmap_len} at index {idx}"
                )));
            }
            Ok((row_count > 0).then_some((abs_start, abs_end)))
        }
    }

    /// Vertically concatenates row slices `(mat, row_start, row_count)` of shared-input
    /// `QMat` matrices into a single `QMat`.
    ///
    /// All input matrices must share `cols`, `group_size`, `bits`, `n_groups`, `row_bytes`,
    /// and quantization codebook `table`. Stays zero-copy if all non-empty slices are already
    /// contiguous in `mmap`; otherwise packs the concatenated rows into `owned_indices`.
    pub fn concat_row_slices(mmap: &[u8], slices: &[(&Self, usize, usize)]) -> Result<Self> {
        if slices.is_empty() {
            return Err(CactError::InvalidModelFormat(
                "QMat::concat_row_slices requires at least one matrix slice".into(),
            ));
        }

        let first = slices[0].0;
        let mut total_rows = 0usize;
        let mut contiguous_start: Option<usize> = None;
        let mut contiguous_end: Option<usize> = None;
        let mut is_contiguous = true;

        for (idx, &(mat, row_start, row_count)) in slices.iter().enumerate() {
            let mmap_range =
                mat.validate_concat_slice(first, idx, row_start, row_count, mmap.len())?;
            if row_count > 0 {
                match (mmap_range, contiguous_end) {
                    (Some((abs_start, abs_end)), None) => {
                        contiguous_start = Some(abs_start);
                        contiguous_end = Some(abs_end);
                    }
                    (Some((abs_start, abs_end)), Some(prev_end)) if prev_end == abs_start => {
                        contiguous_end = Some(abs_end);
                    }
                    _ => is_contiguous = false,
                }
            }
            total_rows = total_rows.checked_add(row_count).ok_or_else(|| {
                CactError::InvalidModelFormat("QMat::concat_row_slices total rows overflow".into())
            })?;
        }

        let mut nf = Vec::with_capacity(total_rows * first.n_groups);
        for &(mat, row_start, row_count) in slices {
            let start = row_start * mat.n_groups;
            let end = (row_start + row_count) * mat.n_groups;
            nf.extend_from_slice(&mat.nf[start..end]);
        }
        let nf_tiled4 = Self::tile_nf4(&nf, total_rows, first.n_groups);

        let (data_offset, owned_indices) = if is_contiguous && total_rows > 0 {
            (contiguous_start.unwrap_or(0), None)
        } else if total_rows == 0 {
            (0, Some(Vec::new()))
        } else {
            let mut buf = Vec::with_capacity(total_rows * first.row_bytes);
            for &(mat, row_start, row_count) in slices {
                let src = mat.indices(mmap);
                let start = row_start * mat.row_bytes;
                let end = (row_start + row_count) * mat.row_bytes;
                buf.extend_from_slice(&src[start..end]);
            }
            (0, Some(buf))
        };

        Ok(Self {
            rows: total_rows,
            cols: first.cols,
            group_size: first.group_size,
            bits: first.bits,
            n_groups: first.n_groups,
            row_bytes: first.row_bytes,
            data_offset,
            table: first.table,
            nf,
            nf_tiled4,
            owned_indices,
        })
    }

    /// Vertically concatenates full shared-input `QMat` matrices into a single `QMat`.
    ///
    /// Equivalent to [`QMat::concat_row_slices`] over `(mat, 0, mat.rows)` for each matrix.
    pub fn concat_rows(mmap: &[u8], mats: &[&Self]) -> Result<Self> {
        if mats.is_empty() {
            return Err(CactError::InvalidModelFormat(
                "QMat::concat_rows requires at least one matrix".into(),
            ));
        }
        let slices: Vec<(&Self, usize, usize)> = mats.iter().map(|&m| (m, 0, m.rows)).collect();
        Self::concat_row_slices(mmap, &slices)
    }
}

/// Monarch Hadamard MLP weights (shared structure for encoder and decoder).
#[derive(Debug, Clone)]
pub struct HadaMlpWeights {
    pub d1: Vec<f32>,
    pub d2: Vec<f32>,
    pub b2: Vec<f32>,
    pub d3: Vec<f32>,
    pub d4: Vec<f32>,
    pub w1a: Vec<f32>,
    pub w1a_t: Vec<f32>,
    pub w1b: Vec<f32>,
    pub w2a: Vec<f32>,
    pub w2a_t: Vec<f32>,
    pub w2b: Vec<f32>,
    pub w3a: Vec<f32>,
    pub w3a_t: Vec<f32>,
    pub w3b: Vec<f32>,
    pub cond_v: Vec<f32>,
    pub cond_u: Vec<f32>,
}

/// Transposes a row-major `n × n` matrix (`out[k * n + i] = src[i * n + k]`).
#[must_use]
pub(crate) fn transpose_square(src: &[f32], n: usize) -> Vec<f32> {
    assert_eq!(src.len(), n * n);
    let mut out = vec![0.0f32; n * n];
    for i in 0..n {
        let row = &src[i * n..(i + 1) * n];
        for (k, &v) in row.iter().enumerate() {
            out[k * n + i] = v;
        }
    }
    out
}

/// Multi-lane residual (`mHC`) weights for an 8-layer stack (4 lanes).
#[derive(Debug, Clone)]
pub struct MhcWeights {
    pub a_pre: Vec<f32>,
    pub a_post: Vec<f32>,
    pub a_res: Vec<f32>,
    pub b_pre: Vec<f32>,
    pub b_post: Vec<f32>,
    pub b_res: Vec<f32>,
    pub phi_pre: QMat,
    pub phi_post: QMat,
    pub phi_res: QMat,
}

/// Weights for one decoder self-attention + Hadamard MLP block.
#[derive(Debug, Clone)]
pub struct DecoderBlockWeights {
    pub norm_in: Vec<f32>,
    pub q_proj: QMat,
    pub k_proj: QMat,
    pub v_proj: QMat,
    pub q_taps: Vec<f32>,
    pub k_taps: Vec<f32>,
    pub v_taps: Vec<f32>,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub gate_proj: QMat,
    pub out_proj: QMat,
    pub post_norm: Vec<f32>,
    pub attn_gate: f32,
    pub pre_hada: Vec<f32>,
    pub hada: HadaMlpWeights,
}

/// Weights for one decoder cross-attention block.
#[derive(Debug, Clone)]
pub struct CrossAttnWeights {
    pub cross_norm: Vec<f32>,
    pub q_proj: QMat,
    pub k_proj: QMat,
    pub v_proj: QMat,
    pub gate_proj: QMat,
    /// Fused `[k_proj; v_proj]` (`[num_heads * qk_head_dim + num_heads * v_head_dim, d_model]`).
    pub cross_kv_proj: QMat,
    /// Fused `[q_proj; gate_proj]` (`[num_heads * qk_head_dim + d_model, d_model]`).
    pub cross_qg_proj: QMat,
    pub out_proj: QMat,
    pub cross_q_norm: Vec<f32>,
    pub cross_k_norm: Vec<f32>,
    pub post_cross_norm: Vec<f32>,
    pub cross_gate: f32,
}

/// Weights for one decoder engram site.
#[derive(Debug, Clone)]
pub struct EngramSiteWeights {
    pub layer: usize,
    pub tables: QMat,
    pub key_proj: QMat,
    pub value_proj: QMat,
    pub taps: Vec<f32>,
}

/// Weights for one encoder macaron block.
#[derive(Debug, Clone)]
pub struct EncoderBlockWeights {
    pub pre_hada_norm_0: Vec<f32>,
    pub norm_0: Vec<f32>,
    pub post_attn_norm: Vec<f32>,
    pub conv_norm: Vec<f32>,
    pub conv_out_norm: Vec<f32>,
    pub pre_hada_norm: Vec<f32>,
    pub q_proj: QMat,
    pub k_proj: QMat,
    pub v_proj: QMat,
    pub gate_proj: QMat,
    /// Fused `[q_proj; k_proj; v_proj; gate_proj]` (`[q_dim + k_dim + v_dim + d_model, d_model]`).
    pub qkvg_proj: QMat,
    pub out_proj: QMat,
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    pub attn_gate: f32,
    pub pw1: QMat,
    pub pw2: QMat,
    pub dw: Vec<f32>,
    pub hada_0: HadaMlpWeights,
    pub hada: HadaMlpWeights,
}

/// Weights for the 3-stage convolutional stem.
#[derive(Debug, Clone)]
pub struct StemWeights {
    pub w: Vec<f32>,
    pub dw_1: Vec<f32>,
    pub pw_1: QMat,
    pub dw_2: Vec<f32>,
    pub pw_2: QMat,
    pub out: QMat,
}

/// `SentencePiece` piece type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PieceType {
    Normal = 0,
    Unknown = 1,
    Control = 2,
    UserDefined = 3,
    Byte = 4,
}

impl PieceType {
    fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(Self::Normal),
            1 => Ok(Self::Unknown),
            2 => Ok(Self::Control),
            3 => Ok(Self::UserDefined),
            4 => Ok(Self::Byte),
            other => Err(CactError::InvalidModelFormat(format!(
                "unknown tokenizer piece type {other}"
            ))),
        }
    }
}

/// Single vocabulary piece in the `SentencePiece` BPE tokenizer.
#[derive(Debug, Clone)]
pub struct Piece {
    pub id: u32,
    pub score: f32,
    pub piece_type: PieceType,
    pub surface: String,
    pub byte_val: Option<u8>,
}

/// Embedded `SentencePiece` BPE tokenizer (8,199 pieces for `whistle.cact`).
#[derive(Debug, Clone)]
pub struct Tokenizer {
    pub pad_id: u32,
    pub eos_id: u32,
    pub bos_id: u32,
    pub unk_id: u32,
    pub add_dummy_prefix: bool,
    pub byte_fallback: bool,
    pieces: Vec<Piece>,
    /// Lookup from surface string -> `(token_id, score)` for `NORMAL` pieces.
    normal_vocab: HashMap<String, (u32, f32)>,
    /// `USER_DEFINED` pieces sorted by descending byte length for longest-prefix splitting.
    user_defined: Vec<(String, u32)>,
    /// Lookup from raw byte `0..=255` -> `BYTE` token ID.
    byte_tokens: [Option<u32>; 256],
}

impl Tokenizer {
    /// Parses the raw `SentencePiece` BPE binary blob (tensor #680).
    pub fn from_bytes(data: &[u8]) -> Result<Self> {
        if data.len() < 24 {
            return Err(CactError::InvalidModelFormat(
                "tokenizer blob shorter than 24-byte header".into(),
            ));
        }

        let n_pieces = read_u32_le(data, 0) as usize;
        let pad_id = read_u32_le(data, 4);
        let eos_id = read_u32_le(data, 8);
        let bos_id = read_u32_le(data, 12);
        let unk_id = read_u32_le(data, 16);
        let add_dummy_prefix = data[20] != 0;
        let byte_fallback = data[21] != 0;

        let mut pieces = Vec::with_capacity(n_pieces);
        let mut normal_vocab = HashMap::with_capacity(n_pieces);
        let mut user_defined = Vec::new();
        let mut byte_tokens = [None; 256];

        let mut pos = 24usize;
        for id in 0..n_pieces {
            if pos + 7 > data.len() {
                return Err(CactError::InvalidModelFormat(format!(
                    "truncated tokenizer record at piece {id}"
                )));
            }
            let score = read_f32_le(data, pos);
            let piece_type = PieceType::from_u8(data[pos + 4])?;
            let surface_len = read_u16_le(data, pos + 5) as usize;
            pos += 7;
            if pos + surface_len > data.len() {
                return Err(CactError::InvalidModelFormat(format!(
                    "truncated tokenizer surface at piece {id}"
                )));
            }
            let surface = String::from_utf8_lossy(&data[pos..pos + surface_len]).into_owned();
            pos += surface_len;

            let id_u32 = id as u32;
            let mut byte_val = None;
            match piece_type {
                PieceType::Normal => {
                    normal_vocab.insert(surface.clone(), (id_u32, score));
                }
                PieceType::UserDefined => {
                    if !surface.is_empty() {
                        user_defined.push((surface.clone(), id_u32));
                    }
                }
                PieceType::Byte => {
                    if let Some(hex) = surface
                        .strip_prefix("<0x")
                        .and_then(|s| s.strip_suffix('>'))
                    {
                        if let Ok(b) = u8::from_str_radix(hex, 16) {
                            byte_val = Some(b);
                            byte_tokens[b as usize] = Some(id_u32);
                        }
                    }
                }
                PieceType::Unknown | PieceType::Control => {}
            }

            pieces.push(Piece {
                id: id_u32,
                score,
                piece_type,
                surface,
                byte_val,
            });
        }

        // Sort user-defined markers longest-first for greedy matching.
        user_defined.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.1.cmp(&b.1)));

        Ok(Self {
            pad_id,
            eos_id,
            bos_id,
            unk_id,
            add_dummy_prefix,
            byte_fallback,
            pieces,
            normal_vocab,
            user_defined,
            byte_tokens,
        })
    }

    /// Total vocabulary size.
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    /// Returns metadata for a token ID.
    #[must_use]
    pub fn piece(&self, id: u32) -> Option<&Piece> {
        self.pieces.get(id as usize)
    }

    /// Returns `true` if `id` is a special token (`CONTROL`, `UNKNOWN`, `USER_DEFINED`, or `>= 8192`).
    #[must_use]
    pub fn is_special(&self, id: u32) -> bool {
        if id as usize >= TEXT_VOCAB_SIZE {
            return true;
        }
        match self.pieces.get(id as usize) {
            Some(p) => matches!(
                p.piece_type,
                PieceType::Control | PieceType::Unknown | PieceType::UserDefined
            ),
            None => true,
        }
    }

    /// Decodes a sequence of token IDs into a UTF-8 string.
    #[must_use]
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut raw = Vec::with_capacity(tokens.len() * 4);
        for &id in tokens {
            let Some(piece) = self.pieces.get(id as usize) else {
                continue;
            };
            match piece.piece_type {
                PieceType::Control | PieceType::Unknown => {}
                PieceType::Byte => {
                    if let Some(b) = piece.byte_val {
                        raw.push(b);
                    }
                }
                PieceType::Normal | PieceType::UserDefined => {
                    raw.extend_from_slice(piece.surface.as_bytes());
                }
            }
        }
        let mut s = String::from_utf8_lossy(&raw).replace('\u{2581}', " ");
        if self.add_dummy_prefix && s.starts_with(' ') {
            s.remove(0);
        }
        s
    }

    /// Encodes text into `SentencePiece` BPE token IDs.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        if text.is_empty() {
            return Vec::new();
        }
        let mut normalized = String::with_capacity(text.len() + 3);
        if self.add_dummy_prefix {
            normalized.push('\u{2581}');
        }
        for ch in text.chars() {
            if ch == ' ' {
                normalized.push('\u{2581}');
            } else {
                normalized.push(ch);
            }
        }

        let mut out = Vec::new();
        let mut seg_start = 0usize;
        let mut idx = 0usize;
        while idx < normalized.len() {
            let rest = &normalized[idx..];
            let mut matched = None;
            for (marker, id) in &self.user_defined {
                if rest.starts_with(marker.as_str()) {
                    matched = Some((marker.len(), *id));
                    break;
                }
            }
            if let Some((mlen, id)) = matched {
                if seg_start < idx {
                    self.encode_bpe_segment(&normalized[seg_start..idx], &mut out);
                }
                out.push(id);
                idx += mlen;
                seg_start = idx;
            } else {
                let ch_len = rest.chars().next().map_or(1, char::len_utf8);
                idx += ch_len;
            }
        }
        if seg_start < normalized.len() {
            self.encode_bpe_segment(&normalized[seg_start..], &mut out);
        }
        out
    }

    #[allow(clippy::too_many_lines)]
    fn encode_bpe_segment(&self, segment: &str, out: &mut Vec<u32>) {
        const NONE: usize = usize::MAX;

        #[derive(Clone, Copy)]
        struct BpeNode {
            start: usize,
            end: usize,
            prev: usize,
            next: usize,
            version: u32,
            alive: bool,
        }

        #[derive(Clone, Copy)]
        struct MergeCandidate {
            score: f32,
            left_idx: usize,
            left_ver: u32,
            right_idx: usize,
            right_ver: u32,
        }

        impl PartialEq for MergeCandidate {
            fn eq(&self, other: &Self) -> bool {
                self.score.to_bits() == other.score.to_bits()
                    && self.left_idx == other.left_idx
                    && self.left_ver == other.left_ver
                    && self.right_idx == other.right_idx
                    && self.right_ver == other.right_ver
            }
        }

        impl Eq for MergeCandidate {}

        impl Ord for MergeCandidate {
            fn cmp(&self, other: &Self) -> Ordering {
                // Higher score wins; equal scores break ties by leftmost symbol (`smaller left_idx`).
                self.score
                    .total_cmp(&other.score)
                    .then_with(|| other.left_idx.cmp(&self.left_idx))
            }
        }

        impl PartialOrd for MergeCandidate {
            fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
                Some(self.cmp(other))
            }
        }

        if segment.is_empty() {
            return;
        }

        let mut nodes: Vec<BpeNode> = Vec::with_capacity(segment.len());
        for (start, ch) in segment.char_indices() {
            let idx = nodes.len();
            nodes.push(BpeNode {
                start,
                end: start + ch.len_utf8(),
                prev: if idx == 0 { NONE } else { idx - 1 },
                next: idx + 1,
                version: 0,
                alive: true,
            });
        }
        if let Some(last) = nodes.last_mut() {
            last.next = NONE;
        }

        if nodes.len() >= 2 {
            let mut heap = BinaryHeap::with_capacity(nodes.len());
            for left_idx in 0..nodes.len() - 1 {
                let right_idx = left_idx + 1;
                let merged = &segment[nodes[left_idx].start..nodes[right_idx].end];
                if let Some(&(_, score)) = self.normal_vocab.get(merged) {
                    if score > f32::NEG_INFINITY {
                        heap.push(MergeCandidate {
                            score,
                            left_idx,
                            left_ver: 0,
                            right_idx,
                            right_ver: 0,
                        });
                    }
                }
            }

            while let Some(cand) = heap.pop() {
                let left = nodes[cand.left_idx];
                let right = nodes[cand.right_idx];
                if !left.alive
                    || !right.alive
                    || left.next != cand.right_idx
                    || left.version != cand.left_ver
                    || right.version != cand.right_ver
                {
                    continue;
                }

                let after = right.next;
                nodes[cand.left_idx].end = right.end;
                nodes[cand.left_idx].next = after;
                nodes[cand.left_idx].version = left.version.wrapping_add(1);
                nodes[cand.right_idx].alive = false;
                if after != NONE {
                    nodes[after].prev = cand.left_idx;
                }

                let new_left = nodes[cand.left_idx];
                if new_left.prev != NONE {
                    let prev_idx = new_left.prev;
                    let prev_node = nodes[prev_idx];
                    let merged = &segment[prev_node.start..new_left.end];
                    if let Some(&(_, score)) = self.normal_vocab.get(merged) {
                        if score > f32::NEG_INFINITY {
                            heap.push(MergeCandidate {
                                score,
                                left_idx: prev_idx,
                                left_ver: prev_node.version,
                                right_idx: cand.left_idx,
                                right_ver: new_left.version,
                            });
                        }
                    }
                }
                if after != NONE {
                    let after_node = nodes[after];
                    let merged = &segment[new_left.start..after_node.end];
                    if let Some(&(_, score)) = self.normal_vocab.get(merged) {
                        if score > f32::NEG_INFINITY {
                            heap.push(MergeCandidate {
                                score,
                                left_idx: cand.left_idx,
                                left_ver: new_left.version,
                                right_idx: after,
                                right_ver: after_node.version,
                            });
                        }
                    }
                }
            }
        }

        let mut idx = 0usize;
        while idx != NONE {
            let node = nodes[idx];
            let sym = &segment[node.start..node.end];
            if let Some(&(id, _)) = self.normal_vocab.get(sym) {
                out.push(id);
            } else if self.byte_fallback {
                for &b in sym.as_bytes() {
                    out.push(self.byte_tokens[b as usize].unwrap_or(self.unk_id));
                }
            } else {
                out.push(self.unk_id);
            }
            idx = node.next;
        }
    }
}

/// Speech/audio-specific weights parsed after `audio.manifest` (Whistle `.cact` archives).
#[derive(Debug)]
pub struct AudioPayload {
    pub manifest: AudioManifest,
    pub cross_attn_blocks: Vec<CrossAttnWeights>,
    pub pe_gate: f32,
    pub encoder_blocks: Vec<EncoderBlockWeights>,
    pub encoder_mhc: MhcWeights,
    pub encoder_final_norm: Vec<f32>,
    pub stem: StemWeights,
    pub mel_filterbank: Vec<f32>,
}

/// Model-family payload following `decoder_final_norm` in a `.cact` archive.
#[derive(Debug)]
pub enum ModelPayload {
    /// Speech model (`audio.manifest` `FP32[13]` with magic `3246.0`, e.g. `whistle.cact`).
    Audio(Box<AudioPayload>),
    /// Probe-head text model (`heads.manifest` `FP16[H]`, e.g. `needle3.cact`).
    Heads(Box<ProbeHeads>),
    /// Headless text model (`RAW` tokenizer immediately after `final_norm`).
    Headless,
}

/// Complete parsed `.cact` archive backed by a zero-copy memory map.
#[derive(Debug)]
pub struct CactArchive {
    mmap: Mmap,
    pub header: CactHeader,
    pub codebooks: Codebooks,
    pub embedding: QMat,
    pub decoder_blocks: Vec<DecoderBlockWeights>,
    pub decoder_mhc: MhcWeights,
    pub hada_p1: Vec<usize>,
    pub hada_p2: Vec<usize>,
    pub engrams: Vec<EngramSiteWeights>,
    pub decoder_final_norm: Vec<f32>,
    pub payload: ModelPayload,
    pub tokenizer: Tokenizer,
}

/// Flat audio-model view of a parsed speech `.cact` archive (e.g. `whistle.cact`).
#[derive(Debug)]
pub struct CactAudioModel {
    mmap: Mmap,
    pub header: CactHeader,
    pub manifest: AudioManifest,
    pub codebooks: Codebooks,
    pub embedding: QMat,
    pub decoder_blocks: Vec<DecoderBlockWeights>,
    /// Per-layer fused decoder self-attention `[q_proj; k_proj; v_proj; gate_proj]`.
    pub decoder_qkvg_projs: Vec<QMat>,
    pub decoder_mhc: MhcWeights,
    /// Per-layer fused decoder `mHC` `[phi_pre[l]; phi_post[l]; phi_res[l]]` (`[24, lanes * d_model]`).
    pub decoder_mhc_projs: Vec<QMat>,
    pub hada_p1: Vec<usize>,
    pub hada_p2: Vec<usize>,
    pub engrams: Vec<EngramSiteWeights>,
    /// Per-site fused engram `[key_proj; value_proj]` (`[2 * d_model, d_model]`).
    pub engram_kv_projs: Vec<QMat>,
    pub decoder_final_norm: Vec<f32>,
    pub cross_attn_blocks: Vec<CrossAttnWeights>,
    pub pe_gate: f32,
    pub encoder_blocks: Vec<EncoderBlockWeights>,
    pub encoder_mhc: MhcWeights,
    /// Per-layer fused encoder `mHC` `[phi_pre[l]; phi_post[l]; phi_res[l]]` (`[24, lanes * d_model]`).
    pub encoder_mhc_projs: Vec<QMat>,
    pub encoder_final_norm: Vec<f32>,
    pub stem: StemWeights,
    pub mel_filterbank: Vec<f32>,
    pub tokenizer: Tokenizer,
}

impl CactAudioModel {
    /// Memory-maps and parses a speech `.cact` model file (e.g. `whistle.cact`).
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        CactArchive::from_file(path)?.into_audio()
    }

    /// Returns the raw zero-copy memory-mapped bytes of the `.cact` file.
    #[inline]
    #[must_use]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }
}

impl CactArchive {
    /// Memory-maps and parses a `.cact` model file.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let file = File::open(path.as_ref())?;
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        Self::from_mmap(mmap)
    }

    /// Returns the raw zero-copy memory-mapped bytes of the `.cact` file.
    #[inline]
    #[must_use]
    pub fn raw_bytes(&self) -> &[u8] {
        &self.mmap
    }

    /// Converts a speech `.cact` archive into a flat [`CactAudioModel`], returning an error
    /// if the archive does not contain an `audio.manifest` payload.
    pub fn into_audio(self) -> Result<CactAudioModel> {
        let ModelPayload::Audio(audio) = self.payload else {
            return Err(CactError::InvalidModelFormat(
                "expected speech .cact archive with audio.manifest payload".into(),
            ));
        };
        let audio = *audio;
        let mmap_bytes: &[u8] = &self.mmap;

        let mut decoder_qkvg_projs = Vec::with_capacity(self.decoder_blocks.len());
        for blk in &self.decoder_blocks {
            decoder_qkvg_projs.push(QMat::concat_rows(
                mmap_bytes,
                &[&blk.q_proj, &blk.k_proj, &blk.v_proj, &blk.gate_proj],
            )?);
        }

        let mut engram_kv_projs = Vec::with_capacity(self.engrams.len());
        for site in &self.engrams {
            engram_kv_projs.push(QMat::concat_rows(
                mmap_bytes,
                &[&site.key_proj, &site.value_proj],
            )?);
        }

        let dec_lanes = self.header.mhc_lanes;
        let mut decoder_mhc_projs = Vec::with_capacity(self.header.num_layers);
        for l in 0..self.header.num_layers {
            decoder_mhc_projs.push(QMat::concat_row_slices(
                mmap_bytes,
                &[
                    (&self.decoder_mhc.phi_pre, l * dec_lanes, dec_lanes),
                    (&self.decoder_mhc.phi_post, l * dec_lanes, dec_lanes),
                    (
                        &self.decoder_mhc.phi_res,
                        l * dec_lanes * dec_lanes,
                        dec_lanes * dec_lanes,
                    ),
                ],
            )?);
        }

        let enc_lanes = audio.manifest.enc_lanes;
        let mut encoder_mhc_projs = Vec::with_capacity(audio.manifest.enc_layers);
        for l in 0..audio.manifest.enc_layers {
            encoder_mhc_projs.push(QMat::concat_row_slices(
                mmap_bytes,
                &[
                    (&audio.encoder_mhc.phi_pre, l * enc_lanes, enc_lanes),
                    (&audio.encoder_mhc.phi_post, l * enc_lanes, enc_lanes),
                    (
                        &audio.encoder_mhc.phi_res,
                        l * enc_lanes * enc_lanes,
                        enc_lanes * enc_lanes,
                    ),
                ],
            )?);
        }

        Ok(CactAudioModel {
            mmap: self.mmap,
            header: self.header,
            manifest: audio.manifest,
            codebooks: self.codebooks,
            embedding: self.embedding,
            decoder_blocks: self.decoder_blocks,
            decoder_qkvg_projs,
            decoder_mhc: self.decoder_mhc,
            decoder_mhc_projs,
            hada_p1: self.hada_p1,
            hada_p2: self.hada_p2,
            engrams: self.engrams,
            engram_kv_projs,
            decoder_final_norm: self.decoder_final_norm,
            cross_attn_blocks: audio.cross_attn_blocks,
            pe_gate: audio.pe_gate,
            encoder_blocks: audio.encoder_blocks,
            encoder_mhc: audio.encoder_mhc,
            encoder_mhc_projs,
            encoder_final_norm: audio.encoder_final_norm,
            stem: audio.stem,
            mel_filterbank: audio.mel_filterbank,
            tokenizer: self.tokenizer,
        })
    }

    #[allow(clippy::too_many_lines)]
    pub fn from_mmap(mmap: Mmap) -> Result<Self> {
        let bytes: &[u8] = &mmap;
        if bytes.len() < HEADER_BYTES {
            return Err(CactError::InvalidModelFormat(format!(
                "file too small ({} bytes < {HEADER_BYTES})",
                bytes.len()
            )));
        }

        let header = parse_header(bytes)?;
        if header.tag != CACT_MAGIC {
            return Err(CactError::InvalidModelFormat(format!(
                "invalid magic 0x{:08X}, expected 0x{CACT_MAGIC:08X}",
                header.tag
            )));
        }

        let cb_start = HEADER_BYTES;
        let cb_bytes = header.codebook_len * 4;
        let dir_start = cb_start + cb_bytes;
        let dir_bytes = header.num_tensors * DIR_ENTRY_BYTES;
        if bytes.len() < dir_start + dir_bytes {
            return Err(CactError::InvalidModelFormat(
                "file truncated before end of tensor directory".into(),
            ));
        }

        let mut cb_raw = Vec::with_capacity(header.codebook_len);
        for i in 0..header.codebook_len {
            cb_raw.push(read_f32_le(bytes, cb_start + i * 4));
        }
        let codebooks = Codebooks::from_slice(&cb_raw)?;

        let mut descs = Vec::with_capacity(header.num_tensors);
        for i in 0..header.num_tensors {
            let off = dir_start + i * DIR_ENTRY_BYTES;
            let desc = parse_tensor_desc(bytes, off)?;
            if desc.offset.saturating_add(desc.nbytes) > bytes.len() {
                return Err(CactError::InvalidModelFormat(format!(
                    "tensor #{i} blob [{}..{}] exceeds file length {}",
                    desc.offset,
                    desc.offset.saturating_add(desc.nbytes),
                    bytes.len()
                )));
            }
            descs.push(desc);
        }

        let loader = TensorLoader::new(bytes, &descs, &codebooks);

        // Tensor 0: embedding [vocab, d_model] CQ4
        let embedding = loader.load_qmat(0, &[header.vocab, header.d_model])?;

        // Decoder blocks (27 tensors each)
        let mut decoder_blocks = Vec::with_capacity(header.num_layers);
        for l in 0..header.num_layers {
            let base = 1 + 27 * l;
            decoder_blocks.push(loader.load_decoder_block(base, &header)?);
        }

        // Decoder mHC (9 tensors)
        let decoder_mhc_base = 1 + 27 * header.num_layers;
        let decoder_mhc = loader.load_mhc(
            decoder_mhc_base,
            header.num_layers,
            header.mhc_lanes,
            header.d_model,
        )?;

        // Shared hada_p1, hada_p2 (2 tensors)
        let p_base = decoder_mhc_base + 9;
        let hada_p1 = loader.load_perm(p_base, header.hada_n)?;
        let hada_p2 = loader.load_perm(p_base + 1, header.hada_n)?;

        // Engram sites (4 tensors each)
        let eng_base = p_base + 2;
        let mut engrams = Vec::with_capacity(header.num_engram_sites);
        for s in 0..header.num_engram_sites {
            let base = eng_base + 4 * s;
            let layer = header.engram_sites[s];
            let tables = loader.load_qmat(
                base,
                &[
                    header.num_engram_tables * header.engram_slots,
                    header.engram_sub_dim,
                ],
            )?;
            let key_proj = loader.load_qmat(base + 1, &[header.d_model, header.d_model])?;
            let value_proj = loader.load_qmat(base + 2, &[header.d_model, header.d_model])?;
            let taps = loader.load_fp16(base + 3, header.engram_conv_taps * header.d_model)?;
            engrams.push(EngramSiteWeights {
                layer,
                tables,
                key_proj,
                value_proj,
                taps,
            });
        }

        // Decoder final_norm
        let dec_final_idx = eng_base + 4 * header.num_engram_sites;
        let decoder_final_norm = loader.load_fp16(dec_final_idx, header.d_model)?;

        // Branch after `final_norm` per NEEDLE_SPEC §2.3:
        // - FP32[13] with magic 3246.0 -> speech model (`audio.manifest`)
        // - FP16[H] -> probe-head text model (`heads.manifest`)
        // - RAW -> headless text model (tokenizer immediately follows)
        let next_idx = dec_final_idx + 1;
        let next_desc = loader.desc(next_idx)?;
        let (payload, tok_idx) = match next_desc.dtype {
            Dtype::Fp32 => {
                let manifest = parse_audio_manifest(&loader.load_fp32(next_idx, 13)?)?;

                // Decoder cross-attention blocks (10 tensors each)
                let cross_base = next_idx + 1;
                let mut cross_attn_blocks = Vec::with_capacity(header.num_layers);
                for l in 0..header.num_layers {
                    let b = cross_base + 10 * l;
                    cross_attn_blocks.push(loader.load_cross_attn(b, &header)?);
                }

                // pe_gate
                let pe_gate_idx = cross_base + 10 * header.num_layers;
                let pe_gate = loader.load_fp16(pe_gate_idx, 1)?[0];

                // Encoder blocks (43 tensors each)
                let encoder_base = pe_gate_idx + 1;
                let mut encoder_blocks = Vec::with_capacity(manifest.enc_layers);
                for l in 0..manifest.enc_layers {
                    let b = encoder_base + 43 * l;
                    encoder_blocks.push(loader.load_encoder_block(b, &header, &manifest)?);
                }

                // Encoder mHC (9 tensors)
                let enc_mhc_base = encoder_base + 43 * manifest.enc_layers;
                let encoder_mhc = loader.load_mhc(
                    enc_mhc_base,
                    manifest.enc_layers,
                    manifest.enc_lanes,
                    header.d_model,
                )?;

                // encoder.final_norm
                let enc_final_idx = enc_mhc_base + 9;
                let encoder_final_norm = loader.load_fp16(enc_final_idx, header.d_model)?;

                // Stem (6 tensors)
                let stem_base = enc_final_idx + 1;
                let sw = manifest.stem_width;
                let stem = StemWeights {
                    w: loader.load_fp16(stem_base, 9 * sw)?,
                    dw_1: loader.load_fp16(stem_base + 1, 9 * sw)?,
                    pw_1: loader.load_qmat(stem_base + 2, &[sw, sw])?,
                    dw_2: loader.load_fp16(stem_base + 3, 9 * sw)?,
                    pw_2: loader.load_qmat(stem_base + 4, &[sw, sw])?,
                    out: loader.load_qmat(
                        stem_base + 5,
                        &[header.d_model, sw * (manifest.mel_bins / 8)],
                    )?,
                };

                // Mel filterbank
                let mel_idx = stem_base + 6;
                let n_bins = manifest.n_fft / 2 + 1;
                let mel_filterbank = loader.load_fp32(mel_idx, n_bins * manifest.mel_bins)?;

                (
                    ModelPayload::Audio(Box::new(AudioPayload {
                        manifest,
                        cross_attn_blocks,
                        pe_gate,
                        encoder_blocks,
                        encoder_mhc,
                        encoder_final_norm,
                        stem,
                        mel_filterbank,
                    })),
                    mel_idx + 1,
                )
            }
            Dtype::Fp16 => {
                let (heads, tok_idx) =
                    load_probe_heads(&loader, next_idx, header.num_layers, header.d_model)?;
                (ModelPayload::Heads(Box::new(heads)), tok_idx)
            }
            Dtype::Raw => (ModelPayload::Headless, next_idx),
            Dtype::Cq => {
                return Err(CactError::InvalidModelFormat(format!(
                    "tensor #{next_idx}: unexpected post-final_norm dtype {:?}",
                    Dtype::Cq
                )));
            }
        };

        // Final tensor: tokenizer RAW
        if tok_idx + 1 != header.num_tensors {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor count mismatch: expected {} tensors, header declares {}",
                tok_idx + 1,
                header.num_tensors
            )));
        }
        let tok_desc = loader.desc(tok_idx)?;
        if tok_desc.dtype != Dtype::Raw {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{tok_idx} (tokenizer) expected RAW dtype, got {:?}",
                tok_desc.dtype
            )));
        }
        let tokenizer =
            Tokenizer::from_bytes(&bytes[tok_desc.offset..tok_desc.offset + tok_desc.nbytes])?;

        Ok(Self {
            mmap,
            header,
            codebooks,
            embedding,
            decoder_blocks,
            decoder_mhc,
            hada_p1,
            hada_p2,
            engrams,
            decoder_final_norm,
            payload,
            tokenizer,
        })
    }
}

pub(crate) struct TensorLoader<'a> {
    bytes: &'a [u8],
    descs: &'a [TensorDesc],
    codebooks: &'a Codebooks,
}

impl<'a> TensorLoader<'a> {
    pub(crate) const fn new(
        bytes: &'a [u8],
        descs: &'a [TensorDesc],
        codebooks: &'a Codebooks,
    ) -> Self {
        Self {
            bytes,
            descs,
            codebooks,
        }
    }

    pub(crate) fn desc(&self, idx: usize) -> Result<&'a TensorDesc> {
        self.descs.get(idx).ok_or_else(|| {
            CactError::InvalidModelFormat(format!("tensor index {idx} out of range"))
        })
    }

    pub(crate) fn load_fp16(&self, idx: usize, expected_elems: usize) -> Result<Vec<f32>> {
        let d = self.desc(idx)?;
        if d.dtype != Dtype::Fp16 {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: expected FP16, got {:?}",
                d.dtype
            )));
        }
        let expected_bytes = expected_elems * 2;
        if d.nbytes != expected_bytes {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: expected {expected_bytes} bytes ({expected_elems} fp16), got {}",
                d.nbytes
            )));
        }
        let slice = &self.bytes[d.offset..d.offset + d.nbytes];
        let mut out = Vec::with_capacity(expected_elems);
        for chunk in slice.chunks_exact(2) {
            let bits = u16::from_le_bytes([chunk[0], chunk[1]]);
            out.push(crate::kernels::fp16_to_f32(bits));
        }
        Ok(out)
    }

    pub(crate) fn load_fp32(&self, idx: usize, expected_elems: usize) -> Result<Vec<f32>> {
        let d = self.desc(idx)?;
        if d.dtype != Dtype::Fp32 {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: expected FP32, got {:?}",
                d.dtype
            )));
        }
        let expected_bytes = expected_elems * 4;
        if d.nbytes != expected_bytes {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: expected {expected_bytes} bytes ({expected_elems} fp32), got {}",
                d.nbytes
            )));
        }
        let slice = &self.bytes[d.offset..d.offset + d.nbytes];
        let mut out = Vec::with_capacity(expected_elems);
        for chunk in slice.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok(out)
    }

    fn load_perm(&self, idx: usize, n: usize) -> Result<Vec<usize>> {
        let vals = self.load_fp32(idx, n)?;
        let mut perm = Vec::with_capacity(n);
        for (i, &v) in vals.iter().enumerate() {
            let p = v as usize;
            if p >= n {
                return Err(CactError::InvalidModelFormat(format!(
                    "tensor #{idx}: permutation entry {i} = {v} out of range 0..{n}"
                )));
            }
            perm.push(p);
        }
        Ok(perm)
    }

    pub(crate) fn load_qmat(&self, idx: usize, expected_shape: &[usize; 2]) -> Result<QMat> {
        let d = self.desc(idx)?;
        if d.dtype != Dtype::Cq {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: expected CQ, got {:?}",
                d.dtype
            )));
        }
        if d.ndim != 2 || d.shape[0] != expected_shape[0] || d.shape[1] != expected_shape[1] {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: expected shape {:?}, got {:?}",
                expected_shape,
                &d.shape[..d.ndim]
            )));
        }
        let rows = d.shape[0];
        let cols = d.shape[1];
        let group_size = d.group_size;
        let bits = d.bits;
        if group_size == 0 || !group_size.is_power_of_two() {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: invalid group_size {group_size}"
            )));
        }
        let n_groups = cols.div_ceil(group_size);
        let in_pad = n_groups * group_size;
        let row_bytes = (in_pad * bits) / 8;
        let idx_bytes = rows * row_bytes;
        let norm_bytes = rows * n_groups * 2;
        if idx_bytes + norm_bytes != d.nbytes {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx}: CQ size mismatch (expected {}, got {})",
                idx_bytes + norm_bytes,
                d.nbytes
            )));
        }
        let (table, cb_scale) = self.codebooks.table_and_scale(bits)?;
        let norm_slice = &self.bytes[d.offset + idx_bytes..d.offset + d.nbytes];
        let mut nf = Vec::with_capacity(rows * n_groups);
        for chunk in norm_slice.chunks_exact(2) {
            let bits16 = u16::from_le_bytes([chunk[0], chunk[1]]);
            nf.push(crate::kernels::fp16_to_f32(bits16) * cb_scale);
        }

        let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);

        Ok(QMat {
            rows,
            cols,
            group_size,
            bits: bits as u8,
            n_groups,
            row_bytes,
            data_offset: d.offset,
            table,
            nf,
            nf_tiled4,
            owned_indices: None,
        })
    }

    fn load_hada_mlp(&self, base: usize, d_model: usize, hada_n: usize) -> Result<HadaMlpWeights> {
        let (fa, fb) = match hada_n {
            512 => (16usize, 32usize),
            1024 => (32usize, 32usize),
            other => {
                return Err(CactError::InvalidModelFormat(format!(
                    "unsupported hada_n {other} (expected 512 or 1024)"
                )));
            }
        };
        let w1a = self.load_fp16(base + 5, fa * fa)?;
        let w1a_t = transpose_square(&w1a, fa);
        let w1b = self.load_fp16(base + 6, fb * fb)?;
        let w2a = self.load_fp16(base + 7, fa * fa)?;
        let w2a_t = transpose_square(&w2a, fa);
        let w2b = self.load_fp16(base + 8, fb * fb)?;
        let w3a = self.load_fp16(base + 9, fa * fa)?;
        let w3a_t = transpose_square(&w3a, fa);
        let w3b = self.load_fp16(base + 10, fb * fb)?;
        Ok(HadaMlpWeights {
            d1: self.load_fp16(base, hada_n)?,
            d2: self.load_fp16(base + 1, hada_n)?,
            b2: self.load_fp16(base + 2, hada_n)?,
            d3: self.load_fp16(base + 3, hada_n)?,
            d4: self.load_fp16(base + 4, hada_n)?,
            w1a,
            w1a_t,
            w1b,
            w2a,
            w2a_t,
            w2b,
            w3a,
            w3a_t,
            w3b,
            cond_v: self.load_fp16(base + 11, d_model * 8)?,
            cond_u: self.load_fp16(base + 12, 8 * hada_n)?,
        })
    }

    fn load_mhc(
        &self,
        base: usize,
        layers: usize,
        lanes: usize,
        d_model: usize,
    ) -> Result<MhcWeights> {
        let stream_dim = lanes * d_model;
        Ok(MhcWeights {
            a_pre: self.load_fp16(base, layers)?,
            a_post: self.load_fp16(base + 1, layers)?,
            a_res: self.load_fp16(base + 2, layers)?,
            b_pre: self.load_fp16(base + 3, layers * lanes)?,
            b_post: self.load_fp16(base + 4, layers * lanes)?,
            b_res: self.load_fp16(base + 5, layers * lanes * lanes)?,
            phi_pre: self.load_qmat(base + 6, &[layers * lanes, stream_dim])?,
            phi_post: self.load_qmat(base + 7, &[layers * lanes, stream_dim])?,
            phi_res: self.load_qmat(base + 8, &[layers * lanes * lanes, stream_dim])?,
        })
    }

    fn load_decoder_block(&self, base: usize, h: &CactHeader) -> Result<DecoderBlockWeights> {
        let q_dim = h.num_heads * h.qk_head_dim;
        let k_dim = h.num_kv_heads * h.qk_head_dim;
        let v_dim = h.num_kv_heads * h.v_head_dim;
        let d = h.d_model;
        Ok(DecoderBlockWeights {
            norm_in: self.load_fp16(base, d)?,
            q_proj: self.load_qmat(base + 1, &[q_dim, d])?,
            k_proj: self.load_qmat(base + 2, &[k_dim, d])?,
            v_proj: self.load_qmat(base + 3, &[v_dim, d])?,
            q_taps: self.load_fp16(base + 4, h.qkv_conv_taps * q_dim)?,
            k_taps: self.load_fp16(base + 5, h.qkv_conv_taps * k_dim)?,
            v_taps: self.load_fp16(base + 6, h.qkv_conv_taps * v_dim)?,
            q_norm: self.load_fp16(base + 7, h.qk_head_dim)?,
            k_norm: self.load_fp16(base + 8, h.qk_head_dim)?,
            gate_proj: self.load_qmat(base + 9, &[d, d])?,
            out_proj: self.load_qmat(base + 10, &[d, d])?,
            post_norm: self.load_fp16(base + 11, d)?,
            attn_gate: self.load_fp16(base + 12, 1)?[0],
            pre_hada: self.load_fp16(base + 13, d)?,
            hada: self.load_hada_mlp(base + 14, d, h.hada_n)?,
        })
    }

    fn load_cross_attn(&self, base: usize, h: &CactHeader) -> Result<CrossAttnWeights> {
        let qk_dim = h.num_heads * h.qk_head_dim;
        let v_dim = h.num_heads * h.v_head_dim;
        let d = h.d_model;
        let q_proj = self.load_qmat(base + 1, &[qk_dim, d])?;
        let k_proj = self.load_qmat(base + 2, &[qk_dim, d])?;
        let v_proj = self.load_qmat(base + 3, &[v_dim, d])?;
        let gate_proj = self.load_qmat(base + 4, &[d, d])?;
        let cross_kv_proj = QMat::concat_rows(self.bytes, &[&k_proj, &v_proj])?;
        let cross_qg_proj = QMat::concat_rows(self.bytes, &[&q_proj, &gate_proj])?;
        Ok(CrossAttnWeights {
            cross_norm: self.load_fp16(base, d)?,
            q_proj,
            k_proj,
            v_proj,
            gate_proj,
            cross_kv_proj,
            cross_qg_proj,
            out_proj: self.load_qmat(base + 5, &[d, d])?,
            cross_q_norm: self.load_fp16(base + 6, h.qk_head_dim)?,
            cross_k_norm: self.load_fp16(base + 7, h.qk_head_dim)?,
            post_cross_norm: self.load_fp16(base + 8, d)?,
            cross_gate: self.load_fp16(base + 9, 1)?[0],
        })
    }

    fn load_encoder_block(
        &self,
        base: usize,
        h: &CactHeader,
        m: &AudioManifest,
    ) -> Result<EncoderBlockWeights> {
        let q_dim = h.num_heads * h.qk_head_dim;
        let k_dim = h.num_kv_heads * h.qk_head_dim;
        let v_dim = h.num_kv_heads * h.v_head_dim;
        let d = h.d_model;
        let q_proj = self.load_qmat(base + 6, &[q_dim, d])?;
        let k_proj = self.load_qmat(base + 7, &[k_dim, d])?;
        let v_proj = self.load_qmat(base + 8, &[v_dim, d])?;
        let gate_proj = self.load_qmat(base + 9, &[d, d])?;
        let qkvg_proj = QMat::concat_rows(self.bytes, &[&q_proj, &k_proj, &v_proj, &gate_proj])?;
        Ok(EncoderBlockWeights {
            pre_hada_norm_0: self.load_fp16(base, d)?,
            norm_0: self.load_fp16(base + 1, d)?,
            post_attn_norm: self.load_fp16(base + 2, d)?,
            conv_norm: self.load_fp16(base + 3, d)?,
            conv_out_norm: self.load_fp16(base + 4, d)?,
            pre_hada_norm: self.load_fp16(base + 5, d)?,
            q_proj,
            k_proj,
            v_proj,
            gate_proj,
            qkvg_proj,
            out_proj: self.load_qmat(base + 10, &[d, d])?,
            q_norm: self.load_fp16(base + 11, h.qk_head_dim)?,
            k_norm: self.load_fp16(base + 12, h.qk_head_dim)?,
            attn_gate: self.load_fp16(base + 13, 1)?[0],
            pw1: self.load_qmat(base + 14, &[2 * d, d])?,
            pw2: self.load_qmat(base + 15, &[d, d])?,
            dw: self.load_fp16(base + 16, m.conv_kernel * d)?,
            hada_0: self.load_hada_mlp(base + 17, d, h.hada_n)?,
            hada: self.load_hada_mlp(base + 30, d, h.hada_n)?,
        })
    }
}

fn parse_header(b: &[u8]) -> Result<CactHeader> {
    let mut engram_orders = [0usize; 4];
    for (i, dst) in engram_orders.iter_mut().enumerate() {
        *dst = read_u32_le(b, (27 + i) * 4) as usize;
    }
    let mut engram_sites = [0usize; 16];
    for (i, dst) in engram_sites.iter_mut().enumerate() {
        *dst = read_u32_le(b, (32 + i) * 4) as usize;
    }

    let h = CactHeader {
        tag: read_u32_le(b, 0),
        num_tensors: read_u32_le(b, 4) as usize,
        codebook_len: read_u32_le(b, 8) as usize,
        kv_window: read_u32_le(b, 12) as usize,
        kv_bits: read_u32_le(b, 16) as usize,
        vocab: read_u32_le(b, 20) as usize,
        out_vocab: read_u32_le(b, 24) as usize,
        d_model: read_u32_le(b, 28) as usize,
        num_heads: read_u32_le(b, 32) as usize,
        num_kv_heads: read_u32_le(b, 36) as usize,
        num_layers: read_u32_le(b, 40) as usize,
        qk_head_dim: read_u32_le(b, 44) as usize,
        v_head_dim: read_u32_le(b, 48) as usize,
        max_seq_len: read_u32_le(b, 52) as usize,
        hada_n: read_u32_le(b, 56) as usize,
        mhc_lanes: read_u32_le(b, 60) as usize,
        sliding_window: read_u32_le(b, 64) as usize,
        global_mask_lo: read_u32_le(b, 68),
        global_mask_hi: read_u32_le(b, 72),
        qkv_conv_taps: read_u32_le(b, 76) as usize,
        engram_slots: read_u32_le(b, 80) as usize,
        engram_sub_dim: read_u32_le(b, 84) as usize,
        num_engram_tables: read_u32_le(b, 88) as usize,
        engram_conv_taps: read_u32_le(b, 92) as usize,
        engram_conv_dilation: read_u32_le(b, 96) as usize,
        engram_seed_heads: read_u32_le(b, 100) as usize,
        num_engram_orders: read_u32_le(b, 104) as usize,
        engram_orders,
        num_engram_sites: read_u32_le(b, 124) as usize,
        engram_sites,
        rope_theta: read_f32_le(b, 192),
    };

    if h.num_engram_orders > 4 || h.num_engram_sites > 16 {
        return Err(CactError::InvalidModelFormat(
            "engram order/site count out of header bounds".into(),
        ));
    }
    Ok(h)
}

fn parse_tensor_desc(b: &[u8], off: usize) -> Result<TensorDesc> {
    let dtype = Dtype::from_u8(b[off])?;
    let ndim = b[off + 1] as usize;
    if ndim > 4 {
        return Err(CactError::InvalidModelFormat(format!(
            "invalid tensor ndim {ndim}"
        )));
    }
    let shape = [
        read_u32_le(b, off + 4) as usize,
        read_u32_le(b, off + 8) as usize,
        read_u32_le(b, off + 12) as usize,
        read_u32_le(b, off + 16) as usize,
    ];
    let offset = read_u64_le(b, off + 20) as usize;
    let nbytes = read_u64_le(b, off + 28) as usize;
    let group_size = read_u32_le(b, off + 36) as usize;
    let bits = read_u32_le(b, off + 40) as usize;

    Ok(TensorDesc {
        dtype,
        ndim,
        shape,
        offset,
        nbytes,
        group_size,
        bits,
    })
}

fn parse_audio_manifest(v: &[f32]) -> Result<AudioManifest> {
    if v.len() != 13 || (v[0] - AUDIO_MANIFEST_MAGIC).abs() > 0.5 {
        return Err(CactError::InvalidModelFormat(format!(
            "invalid audio.manifest magic: {}",
            v.first().copied().unwrap_or(0.0)
        )));
    }
    Ok(AudioManifest {
        magic: v[0],
        version: v[1] as usize,
        text_vocab: v[2] as usize,
        enc_layers: v[3] as usize,
        enc_lanes: v[4] as usize,
        conv_kernel: v[5] as usize,
        stem_width: v[6] as usize,
        stem_stages: v[7] as usize,
        mel_bins: v[8] as usize,
        sample_rate: v[9] as usize,
        n_fft: v[10] as usize,
        window_samples: v[11] as usize,
        hop_samples: v[12] as usize,
    })
}

#[inline]
fn read_u16_le(b: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([b[off], b[off + 1]])
}

#[inline]
fn read_u32_le(b: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

#[inline]
fn read_u64_le(b: &[u8], off: usize) -> u64 {
    u64::from_le_bytes([
        b[off],
        b[off + 1],
        b[off + 2],
        b[off + 3],
        b[off + 4],
        b[off + 5],
        b[off + 6],
        b[off + 7],
    ])
}

#[inline]
fn read_f32_le(b: &[u8], off: usize) -> f32 {
    f32::from_bits(read_u32_le(b, off))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_force_bpe_segment(tok: &Tokenizer, segment: &str) -> Vec<u32> {
        if segment.is_empty() {
            return Vec::new();
        }
        let mut syms: Vec<String> = segment.chars().map(|c| c.to_string()).collect();
        let mut merged_buf = String::new();
        while syms.len() >= 2 {
            let mut best_idx: Option<usize> = None;
            let mut best_score = f32::NEG_INFINITY;
            for j in 0..syms.len() - 1 {
                merged_buf.clear();
                merged_buf.push_str(&syms[j]);
                merged_buf.push_str(&syms[j + 1]);
                if let Some(&(_, score)) = tok.normal_vocab.get(merged_buf.as_str()) {
                    if score > best_score {
                        best_score = score;
                        best_idx = Some(j);
                    }
                }
            }
            let Some(j) = best_idx else { break };
            let right = syms.remove(j + 1);
            syms[j].push_str(&right);
        }
        let mut out = Vec::new();
        for sym in &syms {
            if let Some(&(id, _)) = tok.normal_vocab.get(sym.as_str()) {
                out.push(id);
            } else if tok.byte_fallback {
                for &b in sym.as_bytes() {
                    out.push(tok.byte_tokens[b as usize].unwrap_or(tok.unk_id));
                }
            } else {
                out.push(tok.unk_id);
            }
        }
        out
    }

    #[test]
    fn bpe_heap_matches_brute_force_with_ties_and_handles_large_ha_prompt_fast() {
        let mut normal_vocab = HashMap::new();
        let pieces_raw = [
            ("\u{2581}", -1.0f32),
            ("a", -1.0),
            ("b", -1.0),
            ("c", -1.0),
            ("\"", -1.0),
            (":", -1.0),
            ("{", -1.0),
            ("}", -1.0),
            ("ab", -0.5),
            ("bc", -0.5), // tie with "ab" to exercise leftmost tie-breaking
            ("abc", -0.2),
            ("abab", -0.1),
            ("\u{2581}a", -0.4),
            ("\u{2581}ab", -0.3),
        ];
        for (i, &(s, sc)) in pieces_raw.iter().enumerate() {
            normal_vocab.insert(s.to_owned(), (i as u32 + 10, sc));
        }

        let tok = Tokenizer {
            pieces: Vec::new(),
            normal_vocab,
            user_defined: vec![("<tools>".to_owned(), 8), ("</tools>".to_owned(), 9)],
            byte_tokens: [None; 256],
            unk_id: 3,
            bos_id: 2,
            eos_id: 1,
            pad_id: 0,
            add_dummy_prefix: true,
            byte_fallback: false,
        };

        // 1. Exact parity against brute-force reference on tie-heavy inputs.
        for sample in [
            "abc abab bcab",
            "abcbcababab",
            "{\"a\":\"bc\",\"ab\":\"abc\"}",
            "a",
            "",
        ] {
            let mut normalized = String::new();
            normalized.push('\u{2581}');
            for ch in sample.chars() {
                normalized.push(if ch == ' ' { '\u{2581}' } else { ch });
            }
            let mut fast = Vec::new();
            tok.encode_bpe_segment(&normalized, &mut fast);
            let reference = brute_force_bpe_segment(&tok, &normalized);
            assert_eq!(fast, reference, "mismatch on sample {sample:?}");
        }

        // 2. Large ~16 KB segment (realistic HA `<tools>` payload) completes in milliseconds.
        let repeat_count = if cfg!(miri) { 8 } else { 350 };
        let large_ha_payload = format!(
            "<tools>[{}]</tools>",
            "{\"name\":\"ab\",\"description\":\"abc abab bc\"},".repeat(repeat_count)
        );
        let t0 = std::time::Instant::now();
        let ids = tok.encode(&large_ha_payload);
        let elapsed = t0.elapsed();
        assert_ne!(ids.len(), 0);
        #[cfg(not(miri))]
        assert!(
            elapsed.as_millis() < 500,
            "O(N log N) BPE should encode 16 KB in milliseconds, took {elapsed:?}"
        );
        #[cfg(miri)]
        let _ = elapsed;
    }
}
