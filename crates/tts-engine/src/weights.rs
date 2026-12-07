//! Pure-Rust loaders for `.safetensors` (FP32, with `weight_norm` folding) and `.npz` voice packs.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use crate::TtsError;

/// Parsed tensor metadata from a `.safetensors` header.
#[derive(Debug, Clone, Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// In-memory FP32 safetensors container.
pub struct SafeTensors {
    data: Vec<u8>,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    /// Load a `.safetensors` file into memory and validate its JSON header.
    pub fn load(path: &Path) -> Result<Self, TtsError> {
        let data = fs::read(path).map_err(|source| TtsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(data)
    }

    /// Parse safetensors from raw bytes.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, TtsError> {
        if data.len() < 8 {
            return Err(TtsError::InvalidWeights(
                "safetensors file shorter than 8-byte header length".to_owned(),
            ));
        }
        let header_len =
            usize::try_from(u64::from_le_bytes(data[..8].try_into().map_err(|_| {
                TtsError::InvalidWeights("header length slice".to_owned())
            })?))
            .map_err(|_| {
                TtsError::InvalidWeights("safetensors header length overflow".to_owned())
            })?;
        let data_start = 8usize
            .checked_add(header_len)
            .ok_or_else(|| TtsError::InvalidWeights("header offset overflow".to_owned()))?;
        if data_start > data.len() {
            return Err(TtsError::InvalidWeights(
                "safetensors header extends past EOF".to_owned(),
            ));
        }
        let raw_map: HashMap<String, serde_json::Value> =
            serde_json::from_slice(&data[8..data_start])
                .map_err(|e| TtsError::InvalidWeights(format!("invalid safetensors JSON: {e}")))?;

        let mut tensors = HashMap::with_capacity(raw_map.len());
        let payload_len = data.len() - data_start;
        for (name, val) in raw_map {
            if name == "__metadata__" {
                continue;
            }
            let info: TensorInfo = serde_json::from_value(val).map_err(|e| {
                TtsError::InvalidWeights(format!("invalid tensor metadata for {name}: {e}"))
            })?;
            if info.data_offsets[0] > info.data_offsets[1] || info.data_offsets[1] > payload_len {
                return Err(TtsError::InvalidWeights(format!(
                    "out-of-bounds offsets for tensor {name}"
                )));
            }
            tensors.insert(name, info);
        }

        Ok(Self {
            data,
            data_start,
            tensors,
        })
    }

    /// Check whether a tensor name exists.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Read a required `F32` tensor into a `Vec<f32>` along with its shape.
    pub fn get_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), TtsError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| TtsError::InvalidWeights(format!("missing tensor {name}")))?;
        if info.dtype != "F32" {
            return Err(TtsError::InvalidWeights(format!(
                "expected F32 for {name}, got {}",
                info.dtype
            )));
        }
        let start = self.data_start + info.data_offsets[0];
        let end = self.data_start + info.data_offsets[1];
        let bytes = &self.data[start..end];
        if bytes.len() % 4 != 0 {
            return Err(TtsError::InvalidWeights(format!(
                "misaligned F32 byte length for {name}"
            )));
        }
        let expected: usize = info.shape.iter().product();
        if bytes.len() / 4 != expected {
            return Err(TtsError::InvalidWeights(format!(
                "tensor {name} byte length {} != expected elements {expected}",
                bytes.len() / 4
            )));
        }
        let mut out = Vec::with_capacity(expected);
        for chunk in bytes.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        Ok((out, info.shape.clone()))
    }

    /// Read a `F32` tensor and verify its exact shape.
    pub fn get_f32_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, TtsError> {
        let (vals, shape) = self.get_f32(name)?;
        if shape != expected_shape {
            return Err(TtsError::InvalidWeights(format!(
                "tensor {name} shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        Ok(vals)
    }

    /// Fold `PyTorch` `weight_norm` (`{prefix}.weight_g` + `{prefix}.weight_v`) along `dim=0`.
    ///
    /// For every slice `i` along axis 0:
    /// `W[i] = weight_g[i] * weight_v[i] / ||weight_v[i]||_2`.
    pub fn get_weight_norm(&self, prefix: &str) -> Result<(Vec<f32>, Vec<usize>), TtsError> {
        let g_name = format!("{prefix}.weight_g");
        let v_name = format!("{prefix}.weight_v");
        let (g, g_shape) = self.get_f32(&g_name)?;
        let (mut v, v_shape) = self.get_f32(&v_name)?;
        if v_shape.is_empty()
            || g_shape.is_empty()
            || g_shape[0] != v_shape[0]
            || g.len() != v_shape[0]
        {
            return Err(TtsError::InvalidWeights(format!(
                "weight_norm shape mismatch for {prefix}: g={g_shape:?}, v={v_shape:?}"
            )));
        }
        let d0 = v_shape[0];
        let stride = v.len() / d0;
        for i in 0..d0 {
            let slice = &mut v[i * stride..(i + 1) * stride];
            let norm_sq: f64 = slice.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let norm = norm_sq.sqrt();
            let scale = if norm > 0.0 {
                (f64::from(g[i]) / norm) as f32
            } else {
                0.0
            };
            for x in slice {
                *x *= scale;
            }
        }
        Ok((v, v_shape))
    }
}

/// Parsed voice pack: `voice_key -> flat f32 [rows * cols]` with `cols == 256`.
#[derive(Debug, Clone)]
pub struct VoicePack {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<f32>,
}

impl VoicePack {
    /// Select style vector `[256]` for a given token count (`min(token_len - 1, rows - 1)`).
    #[must_use]
    pub fn style_for_tokens(&self, token_len: usize) -> &[f32] {
        let idx = token_len.saturating_sub(1).min(self.rows.saturating_sub(1));
        &self.data[idx * self.cols..(idx + 1) * self.cols]
    }
}

/// Load a `NumPy` `.npz` archive (ZIP of `.npy` files) into `voice_key -> VoicePack`.
///
/// Supports both uncompressed (method 0) and deflate-compressed (method 8) ZIP entries
/// in 100% pure Rust.
pub fn load_voices_npz(path: &Path) -> Result<HashMap<String, VoicePack>, TtsError> {
    let bytes = fs::read(path).map_err(|source| TtsError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    parse_npz_bytes(&bytes)
}

/// Parse a `.npz` archive from raw bytes.
pub fn parse_npz_bytes(bytes: &[u8]) -> Result<HashMap<String, VoicePack>, TtsError> {
    let entries = parse_zip_entries(bytes)?;
    let mut voices = HashMap::with_capacity(entries.len());
    for (filename, payload) in entries {
        let key = filename
            .strip_suffix(".npy")
            .unwrap_or(&filename)
            .to_owned();
        let pack = parse_npy_f32_2d(&payload)?;
        voices.insert(key, pack);
    }
    Ok(voices)
}

/// Minimal pure-Rust ZIP central-directory reader supporting stored (0) and deflate (8).
fn parse_zip_entries(bytes: &[u8]) -> Result<Vec<(String, Vec<u8>)>, TtsError> {
    // Locate End of Central Directory (EOCD) signature 0x06054b50 from the end.
    const EOCD_SIG: [u8; 4] = [0x50, 0x4b, 0x05, 0x06];
    const CD_SIG: [u8; 4] = [0x50, 0x4b, 0x01, 0x02];
    const LFH_SIG: [u8; 4] = [0x50, 0x4b, 0x03, 0x04];

    if bytes.len() < 22 {
        return Err(TtsError::InvalidWeights("zip archive too short".to_owned()));
    }
    let search_start = bytes.len().saturating_sub(65_557);
    let eocd_pos = (search_start..=bytes.len() - 22)
        .rev()
        .find(|&i| bytes[i..i + 4] == EOCD_SIG)
        .ok_or_else(|| TtsError::InvalidWeights("zip EOCD signature not found".to_owned()))?;

    let entry_count = usize::from(u16::from_le_bytes([
        bytes[eocd_pos + 10],
        bytes[eocd_pos + 11],
    ]));
    let cd_offset = usize::try_from(u32::from_le_bytes([
        bytes[eocd_pos + 16],
        bytes[eocd_pos + 17],
        bytes[eocd_pos + 18],
        bytes[eocd_pos + 19],
    ]))
    .map_err(|_| TtsError::InvalidWeights("zip central directory offset overflow".to_owned()))?;

    let mut pos = cd_offset;
    let mut out = Vec::with_capacity(entry_count);

    for _ in 0..entry_count {
        if pos + 46 > bytes.len() || bytes[pos..pos + 4] != CD_SIG {
            return Err(TtsError::InvalidWeights(
                "invalid zip central directory header".to_owned(),
            ));
        }
        let method = u16::from_le_bytes([bytes[pos + 10], bytes[pos + 11]]);
        let comp_size = usize::try_from(u32::from_le_bytes([
            bytes[pos + 20],
            bytes[pos + 21],
            bytes[pos + 22],
            bytes[pos + 23],
        ]))
        .map_err(|_| TtsError::InvalidWeights("zip compressed size overflow".to_owned()))?;
        let name_len = usize::from(u16::from_le_bytes([bytes[pos + 28], bytes[pos + 29]]));
        let extra_len = usize::from(u16::from_le_bytes([bytes[pos + 30], bytes[pos + 31]]));
        let comment_len = usize::from(u16::from_le_bytes([bytes[pos + 32], bytes[pos + 33]]));
        let lfh_offset = usize::try_from(u32::from_le_bytes([
            bytes[pos + 42],
            bytes[pos + 43],
            bytes[pos + 44],
            bytes[pos + 45],
        ]))
        .map_err(|_| TtsError::InvalidWeights("zip local header offset overflow".to_owned()))?;

        if pos + 46 + name_len > bytes.len() {
            return Err(TtsError::InvalidWeights(
                "zip entry name truncated".to_owned(),
            ));
        }
        let name = String::from_utf8_lossy(&bytes[pos + 46..pos + 46 + name_len]).into_owned();
        pos += 46 + name_len + extra_len + comment_len;

        if lfh_offset + 30 > bytes.len() || bytes[lfh_offset..lfh_offset + 4] != LFH_SIG {
            return Err(TtsError::InvalidWeights(
                "invalid zip local file header".to_owned(),
            ));
        }
        let lfh_name_len = usize::from(u16::from_le_bytes([
            bytes[lfh_offset + 26],
            bytes[lfh_offset + 27],
        ]));
        let lfh_extra_len = usize::from(u16::from_le_bytes([
            bytes[lfh_offset + 28],
            bytes[lfh_offset + 29],
        ]));
        let data_start = lfh_offset + 30 + lfh_name_len + lfh_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| TtsError::InvalidWeights("zip data end overflow".to_owned()))?;
        if data_end > bytes.len() {
            return Err(TtsError::InvalidWeights(
                "zip entry data truncated".to_owned(),
            ));
        }
        let comp = &bytes[data_start..data_end];
        let raw = match method {
            0 => comp.to_vec(),
            8 => miniz_oxide::inflate::decompress_to_vec(comp).map_err(|e| {
                TtsError::InvalidWeights(format!("zip deflate error for {name}: {e:?}"))
            })?,
            other => {
                return Err(TtsError::InvalidWeights(format!(
                    "unsupported zip compression method {other} for {name}"
                )));
            }
        };
        out.push((name, raw));
    }

    Ok(out)
}

/// Parse a `NumPy` `.npy` v1.0/v2.0 2D little-endian `f32` (`<f4`) C-contiguous array.
pub fn parse_npy_f32_2d(bytes: &[u8]) -> Result<VoicePack, TtsError> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err(TtsError::InvalidWeights("invalid .npy magic".to_owned()));
    }
    let major = bytes[6];
    let (hdr_len, hdr_start) = match major {
        1 => (
            usize::from(u16::from_le_bytes([bytes[8], bytes[9]])),
            10usize,
        ),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err(TtsError::InvalidWeights(
                    "truncated .npy v2 header".to_owned(),
                ));
            }
            let len = usize::try_from(u32::from_le_bytes([
                bytes[8], bytes[9], bytes[10], bytes[11],
            ]))
            .map_err(|_| TtsError::InvalidWeights(".npy header length overflow".to_owned()))?;
            (len, 12usize)
        }
        _ => {
            return Err(TtsError::InvalidWeights(format!(
                "unsupported .npy version {major}"
            )));
        }
    };
    let data_start = hdr_start + hdr_len;
    if data_start > bytes.len() {
        return Err(TtsError::InvalidWeights(
            ".npy header exceeds file size".to_owned(),
        ));
    }
    let header = std::str::from_utf8(&bytes[hdr_start..data_start])
        .map_err(|_| TtsError::InvalidWeights("non-UTF8 .npy header".to_owned()))?;

    if !header.contains("'<f4'") && !header.contains("\"<f4\"") {
        return Err(TtsError::InvalidWeights(format!(
            "unsupported .npy dtype (expected <f4): {header}"
        )));
    }
    if header.contains("True") {
        return Err(TtsError::InvalidWeights(
            "fortran-order .npy not supported".to_owned(),
        ));
    }

    let shape_str = header
        .split("'shape'")
        .nth(1)
        .or_else(|| header.split("\"shape\"").nth(1))
        .and_then(|s| s.split('(').nth(1))
        .and_then(|s| s.split(')').next())
        .ok_or_else(|| TtsError::InvalidWeights(format!("cannot parse .npy shape: {header}")))?;

    let dims: Vec<usize> = shape_str
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| {
            s.parse::<usize>()
                .map_err(|_| TtsError::InvalidWeights(format!("invalid .npy dim: {s}")))
        })
        .collect::<Result<_, _>>()?;

    let (rows, cols) = match dims.as_slice() {
        [r, c] | [r, 1, c] => (*r, *c),
        _ => {
            return Err(TtsError::InvalidWeights(format!(
                "expected 2D voice pack shape, got {dims:?}"
            )));
        }
    };

    let payload = &bytes[data_start..];
    let expected = rows * cols;
    if payload.len() < expected * 4 {
        return Err(TtsError::InvalidWeights(format!(
            ".npy payload too short: {} bytes for {expected} f32s",
            payload.len()
        )));
    }
    let mut data = Vec::with_capacity(expected);
    for chunk in payload[..expected * 4].chunks_exact(4) {
        data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(VoicePack { rows, cols, data })
}
