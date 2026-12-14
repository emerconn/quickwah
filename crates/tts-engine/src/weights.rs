//! Pure-Rust loaders for `.safetensors` (zero-copy `mmap` FP32 + symmetric per-channel INT8,
//! with `weight_norm` folding) and `.npz` voice packs.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::ops::Deref;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;
use serde::{Deserialize, Serialize};

use crate::TtsError;

/// Backing byte storage for a [`SafeTensors`] container (either an OS memory map or owned bytes).
#[derive(Debug)]
enum BackingStorage {
    Mmap(Mmap),
    Owned(Vec<u8>),
}

impl BackingStorage {
    #[inline]
    fn as_bytes(&self) -> &[u8] {
        match self {
            Self::Mmap(m) => m,
            Self::Owned(v) => v,
        }
    }
}

#[derive(Debug, Clone)]
enum F32BufInner {
    Mapped {
        storage: Arc<BackingStorage>,
        byte_offset: usize,
        len: usize,
    },
    Owned(Vec<f32>),
}

/// Zero-copy (mmap-backed) or owned `f32` tensor buffer.
///
/// When a tensor in a `.safetensors` container is 4-byte aligned on a little-endian host,
/// `F32Buf` borrows the backing memory map directly without copying or heap-allocating.
/// Otherwise (unaligned offset, big-endian host, or load-time transformed weights such as
/// folded `weight_norm`), it falls back to an owned `Vec<f32>`.
#[derive(Debug, Clone)]
pub struct F32Buf(F32BufInner);

impl F32Buf {
    /// Wrap an owned `Vec<f32>`.
    #[must_use]
    pub const fn from_vec(v: Vec<f32>) -> Self {
        Self(F32BufInner::Owned(v))
    }

    /// Returns `true` if this buffer borrows directly from the backing `SafeTensors` storage
    /// (zero-copy) rather than an owned `Vec<f32>`.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        matches!(self.0, F32BufInner::Mapped { .. })
    }

    /// Borrow the tensor elements as a contiguous `&[f32]`.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[f32] {
        match &self.0 {
            F32BufInner::Mapped {
                storage,
                byte_offset,
                len,
            } => {
                let bytes = &storage.as_bytes()[*byte_offset..*byte_offset + *len * 4];
                #[allow(unsafe_code, clippy::cast_ptr_alignment)]
                // SAFETY: Construction verified little-endian host, 4-byte pointer alignment,
                // and `byte_offset + len * 4 <= storage.len()`. `Arc<BackingStorage>` keeps the
                // underlying memory immutable and pinned for `&self`.
                unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), *len)
                }
            }
            F32BufInner::Owned(v) => v.as_slice(),
        }
    }

    /// Number of `f32` elements.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        match &self.0 {
            F32BufInner::Mapped { len, .. } => *len,
            F32BufInner::Owned(v) => v.len(),
        }
    }

    /// Returns `true` if the buffer contains no elements.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Deref for F32Buf {
    type Target = [f32];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[f32]> for F32Buf {
    #[inline]
    fn as_ref(&self) -> &[f32] {
        self.as_slice()
    }
}

impl From<Vec<f32>> for F32Buf {
    #[inline]
    fn from(v: Vec<f32>) -> Self {
        Self::from_vec(v)
    }
}

#[derive(Debug, Clone)]
enum I8BufInner {
    Mapped {
        storage: Arc<BackingStorage>,
        byte_offset: usize,
        len: usize,
    },
    Owned(Vec<i8>),
}

/// Zero-copy (mmap-backed) or owned `i8` quantized weight buffer.
///
/// Because `i8` has 1-byte alignment and no endianness, every `I8` tensor in a `.safetensors`
/// container can be borrowed zero-copy directly from the backing storage.
#[derive(Debug, Clone)]
pub struct I8Buf(I8BufInner);

impl I8Buf {
    /// Wrap an owned `Vec<i8>`.
    #[must_use]
    pub const fn from_vec(v: Vec<i8>) -> Self {
        Self(I8BufInner::Owned(v))
    }

    /// Returns `true` if this buffer borrows directly from the backing `SafeTensors` storage.
    #[must_use]
    pub const fn is_mapped(&self) -> bool {
        matches!(self.0, I8BufInner::Mapped { .. })
    }

    /// Borrow the tensor elements as a contiguous `&[i8]`.
    #[must_use]
    #[inline]
    pub fn as_slice(&self) -> &[i8] {
        match &self.0 {
            I8BufInner::Mapped {
                storage,
                byte_offset,
                len,
            } => {
                let bytes = &storage.as_bytes()[*byte_offset..*byte_offset + *len];
                #[allow(unsafe_code)]
                // SAFETY: `i8` has alignment 1 and every bit pattern is valid; construction
                // verified `byte_offset + len <= storage.len()`.
                unsafe {
                    std::slice::from_raw_parts(bytes.as_ptr().cast::<i8>(), *len)
                }
            }
            I8BufInner::Owned(v) => v.as_slice(),
        }
    }

    /// Number of `i8` elements.
    #[must_use]
    #[inline]
    pub fn len(&self) -> usize {
        match &self.0 {
            I8BufInner::Mapped { len, .. } => *len,
            I8BufInner::Owned(v) => v.len(),
        }
    }

    /// Returns `true` if the buffer contains no elements.
    #[must_use]
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Deref for I8Buf {
    type Target = [i8];

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

impl AsRef<[i8]> for I8Buf {
    #[inline]
    fn as_ref(&self) -> &[i8] {
        self.as_slice()
    }
}

impl From<Vec<i8>> for I8Buf {
    #[inline]
    fn from(v: Vec<i8>) -> Self {
        Self::from_vec(v)
    }
}

/// Parsed tensor metadata from a `.safetensors` header.
#[derive(Debug, Clone, Deserialize, Serialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [usize; 2],
}

/// Summary statistics for a loaded `.safetensors` weight file.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct SafeTensorsStats {
    /// Total `.safetensors` container size in bytes.
    pub total_bytes: u64,
    /// Total number of tensors in the container.
    pub total_tensors: usize,
    /// Number of quantized tensors (e.g. `I8`, `I4`, `U8`).
    pub quantized_tensors: usize,
    /// Number of FP32 (`F32`) tensors.
    pub fp32_tensors: usize,
}

/// Memory-mapped (or owned-byte-backed) safetensors container supporting zero-copy FP32 & INT8.
pub struct SafeTensors {
    storage: Arc<BackingStorage>,
    data_start: usize,
    tensors: HashMap<String, TensorInfo>,
}

impl SafeTensors {
    /// Memory-map a `.safetensors` file and validate its JSON header.
    ///
    /// Aligned `F32` and all `I8` tensors are borrowed zero-copy directly from the OS page cache.
    pub fn load(path: &Path) -> Result<Self, TtsError> {
        let file = File::open(path).map_err(|source| TtsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let meta = file.metadata().map_err(|source| TtsError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if meta.len() < 8 {
            return Err(TtsError::InvalidWeights(
                "safetensors file shorter than 8-byte header length".to_owned(),
            ));
        }
        #[allow(unsafe_code)]
        // SAFETY: The file is opened read-only and mapped read-only; model files are immutable
        // on disk during inference, matching `cact-core`'s `Mmap::map` convention.
        let mmap = unsafe {
            Mmap::map(&file).map_err(|source| TtsError::Io {
                path: path.to_path_buf(),
                source,
            })?
        };
        Self::from_storage(Arc::new(BackingStorage::Mmap(mmap)))
    }

    /// Parse safetensors from raw owned bytes.
    pub fn from_bytes(data: Vec<u8>) -> Result<Self, TtsError> {
        Self::from_storage(Arc::new(BackingStorage::Owned(data)))
    }

    fn from_storage(storage: Arc<BackingStorage>) -> Result<Self, TtsError> {
        let data = storage.as_bytes();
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
            storage,
            data_start,
            tensors,
        })
    }

    /// Check whether a tensor name exists.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    /// Return the dtype string (e.g. `"F32"`, `"I8"`) for a tensor, if present.
    #[must_use]
    pub fn dtype(&self, name: &str) -> Option<&str> {
        self.tensors.get(name).map(|info| info.dtype.as_str())
    }

    /// Return the shape slice for a tensor, if present.
    #[must_use]
    pub fn shape(&self, name: &str) -> Option<&[usize]> {
        self.tensors.get(name).map(|info| info.shape.as_slice())
    }

    /// Return `true` if `name` exists and has dtype `"I8"`.
    #[must_use]
    pub fn is_int8(&self, name: &str) -> bool {
        self.dtype(name) == Some("I8")
    }

    /// Iterate over all tensor names in this container.
    pub fn tensor_names(&self) -> impl Iterator<Item = &str> {
        self.tensors.keys().map(String::as_str)
    }

    /// Compute summary byte size and tensor dtype breakdown for this container.
    #[must_use]
    pub fn stats(&self) -> SafeTensorsStats {
        let mut quantized_tensors = 0usize;
        let mut fp32_tensors = 0usize;
        for info in self.tensors.values() {
            match info.dtype.as_str() {
                "F32" => fp32_tensors += 1,
                "I8" | "I4" | "U8" => quantized_tensors += 1,
                _ => {}
            }
        }
        SafeTensorsStats {
            total_bytes: self.storage.as_bytes().len() as u64,
            total_tensors: self.tensors.len(),
            quantized_tensors,
            fp32_tensors,
        }
    }

    /// Borrow a required `F32` tensor zero-copy when aligned (or copy into `Owned` if unaligned),
    /// returning `(F32Buf, shape)`.
    pub fn get_f32_buf(&self, name: &str) -> Result<(F32Buf, Vec<usize>), TtsError> {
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
        let bytes = &self.storage.as_bytes()[start..end];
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
        let buf = if cfg!(target_endian = "little")
            && (bytes.as_ptr() as usize) % std::mem::align_of::<f32>() == 0
        {
            F32Buf(F32BufInner::Mapped {
                storage: Arc::clone(&self.storage),
                byte_offset: start,
                len: expected,
            })
        } else {
            let mut out = Vec::with_capacity(expected);
            for chunk in bytes.chunks_exact(4) {
                out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
            }
            F32Buf::from_vec(out)
        };
        Ok((buf, info.shape.clone()))
    }

    /// Borrow a `F32` tensor zero-copy (when aligned) and verify its exact shape.
    pub fn get_f32_buf_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<F32Buf, TtsError> {
        let (buf, shape) = self.get_f32_buf(name)?;
        if shape != expected_shape {
            return Err(TtsError::InvalidWeights(format!(
                "tensor {name} shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        Ok(buf)
    }

    /// Borrow a required `I8` tensor zero-copy, returning `(I8Buf, shape)`.
    pub fn get_i8_buf(&self, name: &str) -> Result<(I8Buf, Vec<usize>), TtsError> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| TtsError::InvalidWeights(format!("missing tensor {name}")))?;
        if info.dtype != "I8" {
            return Err(TtsError::InvalidWeights(format!(
                "expected I8 for {name}, got {}",
                info.dtype
            )));
        }
        let start = self.data_start + info.data_offsets[0];
        let end = self.data_start + info.data_offsets[1];
        let bytes = &self.storage.as_bytes()[start..end];
        let expected: usize = info.shape.iter().product();
        if bytes.len() != expected {
            return Err(TtsError::InvalidWeights(format!(
                "tensor {name} byte length {} != expected elements {expected}",
                bytes.len()
            )));
        }
        let buf = I8Buf(I8BufInner::Mapped {
            storage: Arc::clone(&self.storage),
            byte_offset: start,
            len: expected,
        });
        Ok((buf, info.shape.clone()))
    }

    /// Borrow an `I8` tensor zero-copy and verify its exact shape.
    pub fn get_i8_buf_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<I8Buf, TtsError> {
        let (buf, shape) = self.get_i8_buf(name)?;
        if shape != expected_shape {
            return Err(TtsError::InvalidWeights(format!(
                "tensor {name} shape {shape:?} != expected {expected_shape:?}"
            )));
        }
        Ok(buf)
    }

    /// Load symmetric per-output-channel INT8 scales for `prefix` from `{prefix}.weight_scale`
    /// (or fallback `{prefix}.scale`), accepting `[out_channels]`, `[out_channels, 1]`, or
    /// `[out_channels, 1, 1]`.
    pub fn get_i8_scales_shaped(
        &self,
        prefix: &str,
        out_channels: usize,
    ) -> Result<F32Buf, TtsError> {
        let primary = format!("{prefix}.weight_scale");
        let name = if self.contains(&primary) {
            primary
        } else {
            let alt = format!("{prefix}.scale");
            if self.contains(&alt) {
                alt
            } else {
                return Err(TtsError::InvalidWeights(format!(
                    "missing INT8 scale tensor {primary} (or {alt})"
                )));
            }
        };
        let (buf, shape) = self.get_f32_buf(&name)?;
        let valid_shape = match shape.as_slice() {
            [c] | [c, 1] | [c, 1, 1] => *c == out_channels,
            _ => false,
        };
        if !valid_shape {
            return Err(TtsError::InvalidWeights(format!(
                "INT8 scale tensor {name} shape {shape:?} incompatible with out_channels={out_channels}"
            )));
        }
        Ok(buf)
    }

    /// Read a required `F32` tensor into an owned `Vec<f32>` along with its shape.
    pub fn get_f32(&self, name: &str) -> Result<(Vec<f32>, Vec<usize>), TtsError> {
        let (buf, shape) = self.get_f32_buf(name)?;
        Ok((buf.as_slice().to_vec(), shape))
    }

    /// Read a `F32` tensor into an owned `Vec<f32>` and verify its exact shape.
    pub fn get_f32_shaped(
        &self,
        name: &str,
        expected_shape: &[usize],
    ) -> Result<Vec<f32>, TtsError> {
        let buf = self.get_f32_buf_shaped(name, expected_shape)?;
        Ok(buf.as_slice().to_vec())
    }

    /// Fold `PyTorch` `weight_norm` (`{prefix}.weight_g` + `{prefix}.weight_v`) along `dim=0`.
    ///
    /// For every slice `i` along axis 0:
    /// `W[i] = weight_g[i] * weight_v[i] / ||weight_v[i]||_2`.
    pub fn get_weight_norm(&self, prefix: &str) -> Result<(Vec<f32>, Vec<usize>), TtsError> {
        let g_name = format!("{prefix}.weight_g");
        let v_name = format!("{prefix}.weight_v");
        let (g_buf, g_shape) = self.get_f32_buf(&g_name)?;
        let (v_buf, v_shape) = self.get_f32_buf(&v_name)?;
        let g = g_buf.as_slice();
        let v = v_buf.as_slice();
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
        let mut out = vec![0.0f32; v.len()];
        for i in 0..d0 {
            let src = &v[i * stride..(i + 1) * stride];
            let dst = &mut out[i * stride..(i + 1) * stride];
            let norm_sq: f64 = src.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
            let norm = norm_sq.sqrt();
            let scale = if norm > 0.0 {
                (f64::from(g[i]) / norm) as f32
            } else {
                0.0
            };
            for (d, &s) in dst.iter_mut().zip(src.iter()) {
                *d = s * scale;
            }
        }
        Ok((out, v_shape))
    }
}

/// Quantize a contiguous FP32 weight tensor into symmetric per-output-channel `i8` weights
/// and `f32` scales along axis 0 (`out_channels`).
///
/// Dequantization formula: `w_f32[o, i] = (w_i8[o, i] as f32) * scales[o]`.
#[must_use]
pub fn quantize_per_channel_i8(weights: &[f32], out_channels: usize) -> (Vec<i8>, Vec<f32>) {
    if out_channels == 0 || weights.is_empty() {
        return (Vec::new(), Vec::new());
    }
    debug_assert_eq!(weights.len() % out_channels, 0);
    let stride = weights.len() / out_channels;
    let mut q_weights = Vec::with_capacity(weights.len());
    let mut scales = Vec::with_capacity(out_channels);

    for o in 0..out_channels {
        let row = &weights[o * stride..(o + 1) * stride];
        let max_abs = row.iter().copied().map(f32::abs).fold(0.0f32, f32::max);
        let (scale, inv_scale) = if max_abs > 0.0 {
            (max_abs / 127.0, 127.0 / max_abs)
        } else {
            (1.0, 0.0)
        };
        scales.push(scale);
        for &v in row {
            let q = (v * inv_scale).round().clamp(-127.0, 127.0) as i8;
            q_weights.push(q);
        }
    }

    (q_weights, scales)
}

/// Convert an FP32 `KittenTTS` 2 `.safetensors` container into a symmetric per-output-channel
/// INT8 weight-only `.safetensors` byte buffer (64-byte aligned payload, `F32` tensors first).
///
/// - `weight_norm` `Conv1d` layers (all `weight_norm` layers except `ConvTranspose1d` `*.pool`
///   and `decoder.generator.ups.*`, with `out_channels >= 16` and `numel >= 512`) are folded
///   and written as `{prefix}.weight` (`I8`) + `{prefix}.weight_scale` (`F32`, `[c_out]`).
/// - Plain `Linear` and `Conv1d` `.weight` tensors (2D/3D, excluding embeddings, norms, biases,
///   and small 1-channel projections, with `out_channels >= 16` and `numel >= 512`) are written
///   as `{prefix}.weight` (`I8`) + `{prefix}.weight_scale` (`F32`, `[out_dim]`).
/// - All other tensors (embeddings, `LayerNorm`, `BiLSTM`, `ConvTranspose1d`, `alpha1`/`alpha2`,
///   biases, and small projections) are preserved as `F32`.
#[allow(clippy::too_many_lines)]
pub fn quantize_safetensors_to_int8(st: &SafeTensors) -> Result<Vec<u8>, TtsError> {
    struct Entry {
        name: String,
        dtype: &'static str,
        shape: Vec<usize>,
        bytes: Vec<u8>,
    }

    let mut f32_entries: Vec<Entry> = Vec::new();
    let mut i8_entries: Vec<Entry> = Vec::new();
    let mut handled: HashSet<String> = HashSet::new();

    let mut names: Vec<&str> = st.tensor_names().collect();
    names.sort_unstable();

    // Pass 1: fold & quantize eligible weight_norm Conv1d tensors.
    for &name in &names {
        let Some(prefix) = name.strip_suffix(".weight_g") else {
            continue;
        };
        let v_name = format!("{prefix}.weight_v");
        if !st.contains(&v_name) {
            continue;
        }
        let is_conv_transpose = prefix.rsplit('.').next() == Some("pool")
            || prefix.starts_with("decoder.generator.ups.");
        if is_conv_transpose {
            continue;
        }
        let (folded, shape) = st.get_weight_norm(prefix)?;
        let out_ch = shape.first().copied().unwrap_or(0);
        if shape.len() == 3 && out_ch >= 16 && folded.len() >= 512 {
            let (q, scales) = quantize_per_channel_i8(&folded, out_ch);
            let q_bytes: Vec<u8> = q.into_iter().map(|v| v.to_ne_bytes()[0]).collect();
            let mut s_bytes = Vec::with_capacity(scales.len() * 4);
            for s in scales {
                s_bytes.extend_from_slice(&s.to_le_bytes());
            }
            i8_entries.push(Entry {
                name: format!("{prefix}.weight"),
                dtype: "I8",
                shape,
                bytes: q_bytes,
            });
            f32_entries.push(Entry {
                name: format!("{prefix}.weight_scale"),
                dtype: "F32",
                shape: vec![out_ch],
                bytes: s_bytes,
            });
            handled.insert(name.to_owned());
            handled.insert(v_name);
        }
    }

    // Pass 2: quantize eligible plain Linear / Conv1d weights; preserve everything else as F32.
    for &name in &names {
        if handled.contains(name) {
            continue;
        }
        let (buf, shape) = st.get_f32_buf(name)?;
        let out_ch = shape.first().copied().unwrap_or(0);
        let is_plain_weight = name.ends_with(".weight")
            && !name.contains("embedding")
            && !name.contains("LayerNorm")
            && !name.contains(".norm.")
            && !name.contains("m_source.l_linear")
            && (shape.len() == 2 || shape.len() == 3)
            && out_ch >= 16
            && buf.len() >= 512;

        if is_plain_weight {
            let prefix = name.strip_suffix(".weight").unwrap_or(name);
            let (q, scales) = quantize_per_channel_i8(buf.as_slice(), out_ch);
            let q_bytes: Vec<u8> = q.into_iter().map(|v| v.to_ne_bytes()[0]).collect();
            let mut s_bytes = Vec::with_capacity(scales.len() * 4);
            for s in scales {
                s_bytes.extend_from_slice(&s.to_le_bytes());
            }
            i8_entries.push(Entry {
                name: name.to_owned(),
                dtype: "I8",
                shape,
                bytes: q_bytes,
            });
            f32_entries.push(Entry {
                name: format!("{prefix}.weight_scale"),
                dtype: "F32",
                shape: vec![out_ch],
                bytes: s_bytes,
            });
        } else {
            let mut bytes = Vec::with_capacity(buf.len() * 4);
            for &v in buf.as_slice() {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            f32_entries.push(Entry {
                name: name.to_owned(),
                dtype: "F32",
                shape,
                bytes,
            });
        }
    }

    // Place all F32 tensors first (4-byte aligned), then all I8 tensors.
    let mut header_map: BTreeMap<String, TensorInfo> = BTreeMap::new();
    let mut payload_len = 0usize;
    for entry in f32_entries.iter().chain(i8_entries.iter()) {
        let start = payload_len;
        let end = start + entry.bytes.len();
        header_map.insert(
            entry.name.clone(),
            TensorInfo {
                dtype: entry.dtype.to_owned(),
                shape: entry.shape.clone(),
                data_offsets: [start, end],
            },
        );
        payload_len = end;
    }

    let mut header_json = serde_json::to_vec(&header_map)
        .map_err(|e| TtsError::InvalidWeights(format!("serialize safetensors header: {e}")))?;
    // Pad header with ASCII spaces so `8 + header_json.len()` is 64-byte aligned.
    let rem = (8 + header_json.len()) % 64;
    if rem != 0 {
        header_json.resize(header_json.len() + (64 - rem), b' ');
    }

    let mut out = Vec::with_capacity(8 + header_json.len() + payload_len);
    out.extend_from_slice(&(header_json.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_json);
    for entry in f32_entries.iter().chain(i8_entries.iter()) {
        out.extend_from_slice(&entry.bytes);
    }
    Ok(out)
}

/// Summary statistics returned by [`quantize_model_dir`].
#[derive(Debug, Clone)]
pub struct QuantizeModelDirStats {
    /// Total FP32 `.safetensors` bytes read across all languages.
    pub fp32_bytes: u64,
    /// Total INT8 `.safetensors` bytes written across all languages.
    pub int8_bytes: u64,
    /// Number of `.safetensors` files quantized.
    pub quantized_files: usize,
}

fn copy_dir_recursive(src: &Path, dst: &Path) -> Result<(), TtsError> {
    fs::create_dir_all(dst).map_err(|source| TtsError::Io {
        path: dst.to_path_buf(),
        source,
    })?;
    let entries = fs::read_dir(src).map_err(|source| TtsError::Io {
        path: src.to_path_buf(),
        source,
    })?;
    for entry in entries {
        let entry = entry.map_err(|source| TtsError::Io {
            path: src.to_path_buf(),
            source,
        })?;
        let from = entry.path();
        let to = dst.join(entry.file_name());
        let ft = entry.file_type().map_err(|source| TtsError::Io {
            path: from.clone(),
            source,
        })?;
        if ft.is_dir() {
            copy_dir_recursive(&from, &to)?;
        } else if ft.is_file() {
            fs::copy(&from, &to).map_err(|source| TtsError::Io { path: to, source })?;
        }
    }
    Ok(())
}

/// Convert an official FP32 `KittenTTS` 2 model directory (`config.json`, `*.safetensors`,
/// `voices_en.npz`, `vocab.json`, and optional `g2p/`) into a self-contained INT8 weight-only
/// model directory loadable by [`crate::TtsEngine::load_from_dir`].
#[allow(clippy::too_many_lines)]
pub fn quantize_model_dir(
    src_dir: &Path,
    dst_dir: &Path,
) -> Result<QuantizeModelDirStats, TtsError> {
    fs::create_dir_all(dst_dir).map_err(|source| TtsError::Io {
        path: dst_dir.to_path_buf(),
        source,
    })?;

    let cfg_src = src_dir.join("config.json");
    let cfg_raw = fs::read_to_string(&cfg_src).map_err(|source| TtsError::Io {
        path: cfg_src.clone(),
        source,
    })?;
    let mut cfg_val: serde_json::Value = serde_json::from_str(&cfg_raw)
        .map_err(|e| TtsError::InvalidConfig(format!("parse {}: {e}", cfg_src.display())))?;

    let languages = cfg_val
        .get_mut("languages")
        .and_then(serde_json::Value::as_object_mut)
        .ok_or_else(|| {
            TtsError::InvalidConfig("config.json missing 'languages' object".to_owned())
        })?;

    let mut fp32_bytes = 0u64;
    let mut int8_bytes = 0u64;
    let mut quantized_files = 0usize;
    let mut voice_files: Vec<String> = Vec::new();

    for (lang, entry) in languages.iter_mut() {
        let obj = entry.as_object_mut().ok_or_else(|| {
            TtsError::InvalidConfig(format!("languages.{lang} is not a JSON object"))
        })?;
        let weights_file = obj
            .get("weights_file")
            .and_then(serde_json::Value::as_str)
            .ok_or_else(|| {
                TtsError::InvalidConfig(format!("languages.{lang}.weights_file missing"))
            })?
            .to_owned();

        let src_st_path = src_dir.join(&weights_file);
        if !src_st_path.exists() {
            continue;
        }
        let src_len = fs::metadata(&src_st_path)
            .map_err(|source| TtsError::Io {
                path: src_st_path.clone(),
                source,
            })?
            .len();
        let st = SafeTensors::load(&src_st_path)?;
        let quantized = quantize_safetensors_to_int8(&st)?;

        let int8_name = if let Some(stem) = weights_file.strip_suffix(".safetensors") {
            if stem.ends_with("_int8") {
                weights_file.clone()
            } else {
                format!("{stem}_int8.safetensors")
            }
        } else {
            format!("{weights_file}_int8")
        };
        let dst_st_path = dst_dir.join(&int8_name);
        fs::write(&dst_st_path, &quantized).map_err(|source| TtsError::Io {
            path: dst_st_path,
            source,
        })?;

        fp32_bytes += src_len;
        int8_bytes += quantized.len() as u64;
        quantized_files += 1;

        obj.insert(
            "weights_file".to_owned(),
            serde_json::Value::String(int8_name),
        );

        if let Some(voices) = obj.get("voices").and_then(serde_json::Value::as_str) {
            voice_files.push(voices.to_owned());
        }
    }

    if quantized_files == 0 {
        return Err(TtsError::InvalidWeights(format!(
            "no .safetensors weight files found in {}",
            src_dir.display()
        )));
    }

    for vf in voice_files {
        let from = src_dir.join(&vf);
        let to = dst_dir.join(&vf);
        if from.exists() {
            fs::copy(&from, &to).map_err(|source| TtsError::Io { path: to, source })?;
        }
    }

    let vocab_file = cfg_val
        .get("vocab")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("vocab.json")
        .to_owned();
    let vocab_src = src_dir.join(&vocab_file);
    if vocab_src.exists() {
        let vocab_dst = dst_dir.join(&vocab_file);
        fs::copy(&vocab_src, &vocab_dst).map_err(|source| TtsError::Io {
            path: vocab_dst,
            source,
        })?;
    }

    let g2p_src = src_dir.join("g2p");
    if g2p_src.is_dir() {
        copy_dir_recursive(&g2p_src, &dst_dir.join("g2p"))?;
    }

    let cfg_out = serde_json::to_string_pretty(&cfg_val)
        .map_err(|e| TtsError::InvalidConfig(format!("serialize config.json: {e}")))?;
    let cfg_dst = dst_dir.join("config.json");
    fs::write(&cfg_dst, cfg_out).map_err(|source| TtsError::Io {
        path: cfg_dst,
        source,
    })?;

    Ok(QuantizeModelDirStats {
        fp32_bytes,
        int8_bytes,
        quantized_files,
    })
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
        self.style_row_for_tokens(token_len).1
    }

    /// Select `(row_index, style_vector)` for a given token count (`min(token_len - 1, rows - 1)`).
    #[must_use]
    pub fn style_row_for_tokens(&self, token_len: usize) -> (usize, &[f32]) {
        let idx = token_len.saturating_sub(1).min(self.rows.saturating_sub(1));
        (idx, &self.data[idx * self.cols..(idx + 1) * self.cols])
    }

    /// Split a `[2 * style_dim]` style vector into `(timbre_sa, prosody_sp)` halves.
    #[must_use]
    pub fn split_style(style: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let half = style.len() / 2;
        (style[..half].to_vec(), style[half..].to_vec())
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

#[cfg(test)]
mod tests {
    use std::io::Write;

    use super::*;

    fn build_safetensors_bytes(
        entries: &[(&str, &str, &[usize], &[u8])],
        pad_header_to_64: bool,
    ) -> Vec<u8> {
        let mut header_map: BTreeMap<String, TensorInfo> = BTreeMap::new();
        let mut offset = 0usize;
        for &(name, dtype, shape, bytes) in entries {
            header_map.insert(
                name.to_owned(),
                TensorInfo {
                    dtype: dtype.to_owned(),
                    shape: shape.to_vec(),
                    data_offsets: [offset, offset + bytes.len()],
                },
            );
            offset += bytes.len();
        }
        let mut header = serde_json::to_vec(&header_map).expect("serialize header");
        if pad_header_to_64 {
            let rem = (8 + header.len()) % 64;
            if rem != 0 {
                header.resize(header.len() + (64 - rem), b' ');
            }
        } else {
            // Deliberately force `8 + header.len()` to be unaligned mod 4.
            while (8 + header.len()) % 4 == 0 {
                header.push(b' ');
            }
        }
        let mut out = Vec::with_capacity(8 + header.len() + offset);
        out.extend_from_slice(&(header.len() as u64).to_le_bytes());
        out.extend_from_slice(&header);
        for &(_, _, _, bytes) in entries {
            out.extend_from_slice(bytes);
        }
        out
    }

    fn f32s_to_le_bytes(vals: &[f32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 4);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    #[test]
    #[cfg_attr(miri, ignore = "file I/O and file-backed mmap unsupported by Miri")]
    fn mmap_load_borrows_aligned_f32_and_i8_zero_copy_and_outlives_container() {
        let vals = vec![1.25f32, -2.5, 0.0, 3.75, -0.125, 42.0];
        let vals_bytes = f32s_to_le_bytes(&vals);
        let q_vals: Vec<i8> = vec![-127, -1, 0, 1, 64, 127];
        let q_bytes: Vec<u8> = q_vals.iter().map(|v| v.to_ne_bytes()[0]).collect();
        let scales = vec![0.05f32, 0.1];
        let scale_bytes = f32s_to_le_bytes(&scales);

        let st_bytes = build_safetensors_bytes(
            &[
                ("lin.weight", "F32", &[2, 3], &vals_bytes),
                ("q.weight_scale", "F32", &[2], &scale_bytes),
                ("alt.scale", "F32", &[2, 1, 1], &scale_bytes),
                ("q.weight", "I8", &[2, 3], &q_bytes),
            ],
            true,
        );

        let mut tmp_file = tempfile::NamedTempFile::new().expect("create temp safetensors");
        tmp_file
            .write_all(&st_bytes)
            .expect("write temp safetensors");
        tmp_file.flush().expect("flush temp safetensors");

        let (f32_buf, i8_buf, s_primary, s_alt) = {
            let st = SafeTensors::load(tmp_file.path()).expect("mmap load safetensors");
            let f32_buf = st
                .get_f32_buf_shaped("lin.weight", &[2, 3])
                .expect("borrow f32");
            let i8_buf = st
                .get_i8_buf_shaped("q.weight", &[2, 3])
                .expect("borrow i8");
            let s_primary = st.get_i8_scales_shaped("q", 2).expect("primary scale");
            let s_alt = st.get_i8_scales_shaped("alt", 2).expect("alt scale");
            (f32_buf, i8_buf, s_primary, s_alt)
        };
        // SafeTensors and NamedTempFile are dropped here; buffers must remain valid via Arc<BackingStorage>.
        drop(tmp_file);

        if cfg!(target_endian = "little") {
            assert!(f32_buf.is_mapped(), "aligned mmap F32 must be zero-copy");
            assert!(
                s_primary.is_mapped(),
                "aligned mmap scale must be zero-copy"
            );
        }
        assert!(i8_buf.is_mapped(), "mmap I8 must be zero-copy");
        assert_eq!(f32_buf.as_slice(), vals.as_slice());
        assert_eq!(i8_buf.as_slice(), q_vals.as_slice());
        assert_eq!(s_primary.as_slice(), scales.as_slice());
        assert_eq!(s_alt.as_slice(), scales.as_slice());
    }

    #[test]
    #[cfg_attr(miri, ignore = "file I/O and file-backed mmap unsupported by Miri")]
    fn unaligned_f32_falls_back_to_owned_while_i8_stays_mapped() {
        let vals = vec![0.5f32, -1.5, 2.25, -3.75];
        let vals_bytes = f32s_to_le_bytes(&vals);
        let q_vals: Vec<i8> = vec![-100, 0, 50, 127];
        let q_bytes: Vec<u8> = q_vals.iter().map(|v| v.to_ne_bytes()[0]).collect();

        let st_bytes = build_safetensors_bytes(
            &[
                ("unaligned.weight", "F32", &[2, 2], &vals_bytes),
                ("q.weight", "I8", &[2, 2], &q_bytes),
            ],
            false,
        );
        let st = SafeTensors::from_bytes(st_bytes).expect("parse unaligned safetensors");
        let f32_buf = st
            .get_f32_buf_shaped("unaligned.weight", &[2, 2])
            .expect("load unaligned f32");
        assert!(
            !f32_buf.is_mapped(),
            "unaligned F32 must fall back to Owned"
        );
        assert_eq!(f32_buf.as_slice(), vals.as_slice());

        let i8_buf = st
            .get_i8_buf_shaped("q.weight", &[2, 2])
            .expect("borrow unaligned i8");
        assert!(i8_buf.is_mapped(), "I8 is 1-byte aligned and always mapped");
        assert_eq!(i8_buf.as_slice(), q_vals.as_slice());
    }

    #[test]
    #[cfg_attr(miri, ignore = "file I/O unsupported under Miri isolation")]
    fn empty_file_returns_invalid_weights_without_mmap_error() {
        let tmp_file = tempfile::NamedTempFile::new().expect("create empty temp file");
        let err = SafeTensors::load(tmp_file.path());
        drop(tmp_file);
        assert!(matches!(err, Err(TtsError::InvalidWeights(_))));
    }

    #[test]
    fn quantize_per_channel_i8_roundtrip_accuracy_and_zero_channel() {
        let out_ch = 4;
        let in_ch = 32;
        let mut weights = vec![0.0f32; out_ch * in_ch];
        for o in 0..out_ch {
            if o == 2 {
                continue; // zero channel
            }
            let mag = 0.25 * ((o + 1) as f32);
            for i in 0..in_ch {
                weights[o * in_ch + i] = mag * (((i as f32) - 16.0) / 16.0);
            }
        }
        let (q, scales) = quantize_per_channel_i8(&weights, out_ch);
        assert_eq!(q.len(), weights.len());
        assert_eq!(scales.len(), out_ch);
        for o in 0..out_ch {
            let max_abs = weights[o * in_ch..(o + 1) * in_ch]
                .iter()
                .copied()
                .map(f32::abs)
                .fold(0.0f32, f32::max);
            let tol = max_abs / 254.0 + 1e-6;
            for i in 0..in_ch {
                let idx = o * in_ch + i;
                let deq = f32::from(q[idx]) * scales[o];
                assert!(
                    (deq - weights[idx]).abs() <= tol,
                    "ch {o} idx {i}: orig={} deq={deq} tol={tol}",
                    weights[idx]
                );
            }
        }
    }
}
