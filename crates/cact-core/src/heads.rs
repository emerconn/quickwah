//! Probe head manifest parsing (`heads.manifest`) and weight loading for Needle 3 `.cact` archives.
//!
//! Per `docs/NEEDLE_SPEC.md` §2.3, §2.4, and §5.1, text/tool Needle 3 `.cact` archives
//! place an `FP16[H]` `heads.manifest` tensor immediately after `final_norm`, listing
//! one or more probe-pooled auxiliary heads:
//!
//! - `1.0` -> [`HeadKind::Embedding`] (6 tensors: `probes`, `gain`, `query`, `row_bias`, `proj`, `bias`)
//! - `2.0` -> [`HeadKind::Confidence`] (6 tensors, output dim `1`)
//! - `3.0` -> [`HeadKind::Router`] (7 tensors: same 6 + `calibration` `FP16[3]`, output dim `3`)

use crate::cact::{Dtype, QMat, TensorDesc, TensorLoader};
use crate::{CactError, Result};

/// Auxiliary probe head type encoded in `heads.manifest` (`FP16[H]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HeadKind {
    /// Contrastive embedding head (`code = 1.0`, 6 tensors, variable `embedding_dim`).
    Embedding = 1,
    /// Confidence gate head (`code = 2.0`, 6 tensors, scalar logit `out_dim = 1`).
    Confidence = 2,
    /// 3-way router head (`code = 3.0`, 7 tensors including `calibration: FP16[3]`, `out_dim = 3`).
    Router = 3,
}

impl HeadKind {
    /// Decodes a single `heads.manifest` `f16`-derived `f32` head code.
    pub fn from_f32(value: f32) -> Result<Self> {
        if !value.is_finite() {
            return Err(CactError::InvalidModelFormat(format!(
                "invalid heads.manifest code: {value}"
            )));
        }
        let rounded = value.round();
        if (value - rounded).abs() > 1e-3 {
            return Err(CactError::InvalidModelFormat(format!(
                "non-integer heads.manifest code: {value}"
            )));
        }
        match rounded as i32 {
            1 => Ok(Self::Embedding),
            2 => Ok(Self::Confidence),
            3 => Ok(Self::Router),
            other => Err(CactError::InvalidModelFormat(format!(
                "unknown heads.manifest code: {other}"
            ))),
        }
    }

    /// Returns the numeric wire code (`1`, `2`, or `3`).
    #[must_use]
    pub const fn code(self) -> u8 {
        self as u8
    }

    /// Returns the human-readable head name for diagnostics.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Embedding => "embedding_head",
            Self::Confidence => "confidence_head",
            Self::Router => "router_head",
        }
    }

    /// Returns the exact number of `.cact` directory tensors belonging to this head.
    #[must_use]
    pub const fn tensor_count(self) -> usize {
        match self {
            Self::Embedding | Self::Confidence => 6,
            Self::Router => 7,
        }
    }

    /// Returns the required output projection dimension if fixed by the spec.
    #[must_use]
    pub const fn fixed_out_dim(self) -> Option<usize> {
        match self {
            Self::Embedding => None,
            Self::Confidence => Some(1),
            Self::Router => Some(3),
        }
    }
}

/// Parsed `heads.manifest` tensor (`FP16[H]`) listing probe heads present in a `.cact` archive.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct HeadsManifest {
    /// Ordered list of head kinds matching their positional layout in the `.cact` directory.
    pub heads: Vec<HeadKind>,
}

impl HeadsManifest {
    /// Parses a slice of `f16`-decoded manifest codes into a validated [`HeadsManifest`].
    pub fn from_codes(codes: &[f32]) -> Result<Self> {
        if codes.is_empty() {
            return Err(CactError::InvalidModelFormat(
                "heads.manifest must contain at least one head code".into(),
            ));
        }
        let mut heads = Vec::with_capacity(codes.len());
        for &code in codes {
            let kind = HeadKind::from_f32(code)?;
            if heads.contains(&kind) {
                return Err(CactError::InvalidModelFormat(format!(
                    "duplicate head {} (code {}) in heads.manifest",
                    kind.name(),
                    kind.code()
                )));
            }
            heads.push(kind);
        }
        Ok(Self { heads })
    }

    /// Returns the total number of head weight tensors that follow `heads.manifest`.
    #[must_use]
    pub fn total_head_tensors(&self) -> usize {
        self.heads.iter().map(|kind| kind.tensor_count()).sum()
    }

    /// Returns `true` if the manifest includes `kind`.
    #[must_use]
    pub fn contains(&self, kind: HeadKind) -> bool {
        self.heads.contains(&kind)
    }

    /// Returns `true` if no heads are listed.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.heads.is_empty()
    }
}

/// Loaded weights for a single probe-pooled auxiliary head (`embedding`, `confidence`, or `router`).
#[derive(Debug, Clone)]
pub struct ProbeHeadWeights {
    /// Head type (`Embedding`, `Confidence`, or `Router`).
    pub kind: HeadKind,
    /// Number of residual rows (`num_layers + 1`, e.g. `21` for 20-layer Needle 3).
    pub num_rows: usize,
    /// Number of probes per residual row (`K`, e.g. `4`).
    pub num_probes: usize,
    /// Number of cross-layer attention queries (`Q`, e.g. `4`).
    pub num_queries: usize,
    /// Model hidden dimension (`D`, e.g. `768`).
    pub d_model: usize,
    /// Output projection dimension (`1` for confidence, `3` for router, `embedding_dim` for embedding).
    pub out_dim: usize,
    /// Probe bank (`CQ`, shape `[num_rows * num_probes, d_model]`, e.g. `CQ4 [84, 768]`).
    pub probes: QMat,
    /// Per-(row, probe) RMS gain (`FP16`, flattened `[num_rows, num_probes]`, e.g. `[21, 4]`).
    pub gain: Vec<f32>,
    /// Cross-layer query vectors (`CQ`, shape `[num_queries, d_model]`, e.g. `CQ4 [4, 768]`).
    pub query: QMat,
    /// Per-(query, row, probe) additive bias (`FP16`, flattened `[num_queries, num_rows, num_probes]`, e.g. `[4, 21, 4]`).
    pub row_bias: Vec<f32>,
    /// Output projection (`CQ`, shape `[out_dim, num_queries * d_model]`, e.g. `CQ4 [1, 3072]`).
    pub proj: QMat,
    /// Output bias (`FP16`, length `out_dim`, e.g. `[1]`).
    pub bias: Vec<f32>,
    /// 3-element router calibration vector (`FP16[3]`), present only for [`HeadKind::Router`].
    pub calibration: Option<[f32; 3]>,
}

/// Collection of probe heads loaded from a Needle 3 `.cact` archive.
#[derive(Debug, Clone, Default)]
pub struct ProbeHeads {
    /// Parsed `heads.manifest` preserving archive order.
    pub manifest: HeadsManifest,
    /// Contrastive embedding head (`code = 1`), if present.
    pub embedding: Option<ProbeHeadWeights>,
    /// Confidence gate head (`code = 2`), if present.
    pub confidence: Option<ProbeHeadWeights>,
    /// 3-way router head (`code = 3`), if present.
    pub router: Option<ProbeHeadWeights>,
}

impl ProbeHeads {
    /// Returns `true` if no probe heads were loaded.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.manifest.is_empty()
    }

    /// Returns a reference to the loaded head weights for `kind`, if present.
    #[must_use]
    pub const fn get(&self, kind: HeadKind) -> Option<&ProbeHeadWeights> {
        match kind {
            HeadKind::Embedding => self.embedding.as_ref(),
            HeadKind::Confidence => self.confidence.as_ref(),
            HeadKind::Router => self.router.as_ref(),
        }
    }
}

/// Parses the `heads.manifest` (`FP16[H]`) tensor at `manifest_idx`.
pub(crate) fn parse_heads_manifest(
    loader: &TensorLoader<'_>,
    manifest_idx: usize,
) -> Result<HeadsManifest> {
    let desc = loader.desc(manifest_idx)?;
    if desc.dtype != Dtype::Fp16 {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{manifest_idx} (heads.manifest): expected FP16, got {:?}",
            desc.dtype
        )));
    }
    if desc.ndim != 1 || desc.shape[0] == 0 {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{manifest_idx} (heads.manifest): expected 1D non-empty shape, got {:?}",
            &desc.shape[..desc.ndim]
        )));
    }
    let count = desc.shape[0];
    let codes = loader.load_fp16(manifest_idx, count)?;
    HeadsManifest::from_codes(&codes)
}

/// Parses `heads.manifest` at `manifest_idx` and loads all declared [`ProbeHeadWeights`].
///
/// Returns `(probe_heads, next_tensor_idx)` where `next_tensor_idx` is the directory
/// index immediately following the last head tensor (the trailing `RAW` tokenizer tensor).
pub(crate) fn load_probe_heads(
    loader: &TensorLoader<'_>,
    manifest_idx: usize,
    num_layers: usize,
    d_model: usize,
) -> Result<(ProbeHeads, usize)> {
    if d_model == 0 {
        return Err(CactError::InvalidModelFormat(
            "probe head loader requires d_model > 0".into(),
        ));
    }

    let manifest = parse_heads_manifest(loader, manifest_idx)?;
    let mut cursor = manifest_idx + 1;
    let mut embedding = None;
    let mut confidence = None;
    let mut router = None;

    for &kind in &manifest.heads {
        let weights = load_single_head(loader, cursor, kind, num_layers, d_model)?;
        cursor += kind.tensor_count();
        match kind {
            HeadKind::Embedding => embedding = Some(weights),
            HeadKind::Confidence => confidence = Some(weights),
            HeadKind::Router => router = Some(weights),
        }
    }

    Ok((
        ProbeHeads {
            manifest,
            embedding,
            confidence,
            router,
        },
        cursor,
    ))
}

fn load_single_head(
    loader: &TensorLoader<'_>,
    base: usize,
    kind: HeadKind,
    num_layers: usize,
    d_model: usize,
) -> Result<ProbeHeadWeights> {
    let head_name = kind.name();
    let num_rows = num_layers.checked_add(1).ok_or_else(|| {
        CactError::InvalidModelFormat(format!("{head_name}: num_layers overflow"))
    })?;

    // +0: probes (CQ, [num_rows * num_probes, d_model])
    let probes_desc = require_2d_cq(loader, base, head_name, "probes")?;
    let total_probes = probes_desc.shape[0];
    if probes_desc.shape[1] != d_model || total_probes == 0 || total_probes % num_rows != 0 {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{base} ({head_name}.probes): expected shape [k * {num_rows}, {d_model}], got [{total_probes}, {}]",
            probes_desc.shape[1]
        )));
    }
    let num_probes = total_probes / num_rows;
    let probes = loader.load_qmat(base, &[total_probes, d_model])?;

    // +1: gain (FP16, [num_rows, num_probes])
    let gain_idx = base + 1;
    validate_fp16_shape(
        loader.desc(gain_idx)?,
        gain_idx,
        head_name,
        "gain",
        &[num_rows, num_probes],
    )?;
    let gain = loader.load_fp16(gain_idx, total_probes)?;

    // +2: query (CQ, [num_queries, d_model])
    let query_idx = base + 2;
    let query_desc = require_2d_cq(loader, query_idx, head_name, "query")?;
    let num_queries = query_desc.shape[0];
    if num_queries == 0 || query_desc.shape[1] != d_model {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{query_idx} ({head_name}.query): expected shape [Q>0, {d_model}], got [{num_queries}, {}]",
            query_desc.shape[1]
        )));
    }
    let query = loader.load_qmat(query_idx, &[num_queries, d_model])?;

    // +3: row_bias (FP16, [num_queries, num_rows, num_probes])
    let row_bias_idx = base + 3;
    let row_bias_elems = num_queries.checked_mul(total_probes).ok_or_else(|| {
        CactError::InvalidModelFormat(format!("{head_name}.row_bias: element count overflow"))
    })?;
    validate_fp16_shape(
        loader.desc(row_bias_idx)?,
        row_bias_idx,
        head_name,
        "row_bias",
        &[num_queries, num_rows, num_probes],
    )?;
    let row_bias = loader.load_fp16(row_bias_idx, row_bias_elems)?;

    // +4: proj (CQ, [out_dim, num_queries * d_model])
    let proj_in = num_queries.checked_mul(d_model).ok_or_else(|| {
        CactError::InvalidModelFormat(format!("{head_name}.proj: input dimension overflow"))
    })?;
    let (proj, out_dim) = load_head_proj(loader, base + 4, kind, proj_in)?;

    // +5: bias (FP16, [out_dim])
    let bias_idx = base + 5;
    validate_fp16_shape(
        loader.desc(bias_idx)?,
        bias_idx,
        head_name,
        "bias",
        &[out_dim],
    )?;
    let bias = loader.load_fp16(bias_idx, out_dim)?;

    // +6 (Router only): calibration (FP16, [3])
    let calibration = if kind == HeadKind::Router {
        let cal_idx = base + 6;
        validate_fp16_shape(
            loader.desc(cal_idx)?,
            cal_idx,
            head_name,
            "calibration",
            &[3],
        )?;
        let vals = loader.load_fp16(cal_idx, 3)?;
        Some([vals[0], vals[1], vals[2]])
    } else {
        None
    };

    Ok(ProbeHeadWeights {
        kind,
        num_rows,
        num_probes,
        num_queries,
        d_model,
        out_dim,
        probes,
        gain,
        query,
        row_bias,
        proj,
        bias,
        calibration,
    })
}

fn load_head_proj(
    loader: &TensorLoader<'_>,
    idx: usize,
    kind: HeadKind,
    proj_in: usize,
) -> Result<(QMat, usize)> {
    let head_name = kind.name();
    let proj_desc = require_2d_cq(loader, idx, head_name, "proj")?;
    let out_dim = proj_desc.shape[0];
    if let Some(expected_out) = kind.fixed_out_dim() {
        if out_dim != expected_out || proj_desc.shape[1] != proj_in {
            return Err(CactError::InvalidModelFormat(format!(
                "tensor #{idx} ({head_name}.proj): expected shape [{expected_out}, {proj_in}], got [{out_dim}, {}]",
                proj_desc.shape[1]
            )));
        }
    } else if out_dim == 0 || proj_desc.shape[1] != proj_in {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{idx} ({head_name}.proj): expected shape [out>0, {proj_in}], got [{out_dim}, {}]",
            proj_desc.shape[1]
        )));
    }
    let proj = loader.load_qmat(idx, &[out_dim, proj_in])?;
    Ok((proj, out_dim))
}

fn require_2d_cq<'a>(
    loader: &TensorLoader<'a>,
    idx: usize,
    head_name: &str,
    tensor_name: &str,
) -> Result<&'a TensorDesc> {
    let desc = loader.desc(idx)?;
    if desc.dtype != Dtype::Cq || desc.ndim != 2 {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{idx} ({head_name}.{tensor_name}): expected 2D CQ, got {:?} shape {:?}",
            desc.dtype,
            &desc.shape[..desc.ndim]
        )));
    }
    Ok(desc)
}

fn validate_fp16_shape(
    desc: &TensorDesc,
    idx: usize,
    head_name: &str,
    tensor_name: &str,
    expected_shape: &[usize],
) -> Result<()> {
    if desc.dtype != Dtype::Fp16 {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{idx} ({head_name}.{tensor_name}): expected FP16, got {:?}",
            desc.dtype
        )));
    }
    if desc.ndim != expected_shape.len() || &desc.shape[..desc.ndim] != expected_shape {
        return Err(CactError::InvalidModelFormat(format!(
            "tensor #{idx} ({head_name}.{tensor_name}): expected shape {expected_shape:?}, got {:?}",
            &desc.shape[..desc.ndim]
        )));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cact::Codebooks;

    /// Converts an `f32` value to IEEE 754 binary16 (round-to-nearest-even for normal values).
    fn f32_to_fp16(v: f32) -> u16 {
        let bits = v.to_bits();
        let sign = ((bits >> 16) & 0x8000) as u16;
        let exp = i32::from(((bits >> 23) & 0xFF) as u16);
        let frac = bits & 0x007F_FFFF;

        if exp == 0xFF {
            // Inf or NaN
            let nan_bits = u16::from(frac != 0);
            return sign | 0x7C00 | nan_bits;
        }
        let unbiased = exp - 127;
        if unbiased < -14 {
            return sign;
        }
        if unbiased > 15 {
            return sign | 0x7C00;
        }
        let h_exp = ((unbiased + 15) as u16) << 10;
        let h_frac = (frac >> 13) as u16;
        sign | h_exp | h_frac
    }

    fn synthetic_codebooks() -> Codebooks {
        let mut raw = [0.0f32; 28];
        for (i, slot) in raw.iter_mut().enumerate() {
            *slot = (i as f32 - 13.5) / 14.0;
        }
        Codebooks::from_slice(&raw).expect("valid synthetic codebooks")
    }

    struct SyntheticArchive {
        bytes: Vec<u8>,
        descs: Vec<TensorDesc>,
    }

    struct ProbeHeadSpec {
        kind: HeadKind,
        num_layers: usize,
        d_model: usize,
        num_probes: usize,
        num_queries: usize,
        out_dim: usize,
        calibration: Option<[f32; 3]>,
    }

    impl SyntheticArchive {
        fn new() -> Self {
            Self {
                bytes: Vec::new(),
                descs: Vec::new(),
            }
        }

        fn push_fp16(&mut self, shape: &[usize], values: &[f32]) -> usize {
            let expected_elems: usize = shape.iter().product();
            assert_eq!(expected_elems, values.len());
            let offset = self.bytes.len();
            for &v in values {
                self.bytes.extend_from_slice(&f32_to_fp16(v).to_le_bytes());
            }
            let nbytes = values.len() * 2;
            let mut shape4 = [0usize; 4];
            shape4[..shape.len()].copy_from_slice(shape);
            let idx = self.descs.len();
            self.descs.push(TensorDesc {
                dtype: Dtype::Fp16,
                ndim: shape.len(),
                shape: shape4,
                offset,
                nbytes,
                group_size: 0,
                bits: 0,
            });
            idx
        }

        fn push_fp32(&mut self, shape: &[usize], values: &[f32]) -> usize {
            let offset = self.bytes.len();
            for &v in values {
                self.bytes.extend_from_slice(&v.to_le_bytes());
            }
            let nbytes = values.len() * 4;
            let mut shape4 = [0usize; 4];
            shape4[..shape.len()].copy_from_slice(shape);
            let idx = self.descs.len();
            self.descs.push(TensorDesc {
                dtype: Dtype::Fp32,
                ndim: shape.len(),
                shape: shape4,
                offset,
                nbytes,
                group_size: 0,
                bits: 0,
            });
            idx
        }

        fn push_cq(&mut self, rows: usize, cols: usize, bits: usize, group_size: usize) -> usize {
            let n_groups = cols.div_ceil(group_size);
            let in_pad = n_groups * group_size;
            let row_bytes = (in_pad * bits) / 8;
            let idx_bytes = rows * row_bytes;
            let norm_bytes = rows * n_groups * 2;
            let offset = self.bytes.len();
            // Fill packed indices with deterministic pattern.
            for i in 0..idx_bytes {
                self.bytes.push((i & 0xFF) as u8);
            }
            // Fill group norms with 1.0 in FP16 (0x3C00).
            let one_fp16 = f32_to_fp16(1.0).to_le_bytes();
            for _ in 0..(rows * n_groups) {
                self.bytes.extend_from_slice(&one_fp16);
            }
            let idx = self.descs.len();
            self.descs.push(TensorDesc {
                dtype: Dtype::Cq,
                ndim: 2,
                shape: [rows, cols, 0, 0],
                offset,
                nbytes: idx_bytes + norm_bytes,
                group_size,
                bits,
            });
            idx
        }

        fn push_probe_head(&mut self, spec: &ProbeHeadSpec) {
            let num_rows = spec.num_layers + 1;
            self.push_cq(num_rows * spec.num_probes, spec.d_model, 4, 128);
            let gain_vals = vec![1.5f32; num_rows * spec.num_probes];
            self.push_fp16(&[num_rows, spec.num_probes], &gain_vals);
            self.push_cq(spec.num_queries, spec.d_model, 4, 128);
            let rb_vals = vec![-0.25f32; spec.num_queries * num_rows * spec.num_probes];
            self.push_fp16(&[spec.num_queries, num_rows, spec.num_probes], &rb_vals);
            self.push_cq(spec.out_dim, spec.num_queries * spec.d_model, 4, 128);
            let bias_vals: Vec<f32> = (0..spec.out_dim).map(|i| 0.5 + i as f32).collect();
            self.push_fp16(&[spec.out_dim], &bias_vals);
            if spec.kind == HeadKind::Router {
                let cal = spec.calibration.unwrap_or([1.0, 0.5, -0.25]);
                self.push_fp16(&[3], &cal);
            }
        }
    }

    #[test]
    fn manifest_from_codes_valid() {
        let m = HeadsManifest::from_codes(&[2.0]).expect("confidence manifest");
        assert_eq!(m.heads, vec![HeadKind::Confidence]);
        assert_eq!(m.total_head_tensors(), 6);
        assert!(m.contains(HeadKind::Confidence));
        assert!(!m.contains(HeadKind::Embedding));
        assert!(!m.contains(HeadKind::Router));

        let all = HeadsManifest::from_codes(&[1.0, 2.0, 3.0]).expect("all three heads");
        assert_eq!(
            all.heads,
            vec![HeadKind::Embedding, HeadKind::Confidence, HeadKind::Router]
        );
        assert_eq!(all.total_head_tensors(), 6 + 6 + 7);
    }

    #[test]
    fn manifest_from_codes_rejects_invalid() {
        assert!(HeadsManifest::from_codes(&[]).is_err());
        assert!(HeadsManifest::from_codes(&[0.0]).is_err());
        assert!(HeadsManifest::from_codes(&[4.0]).is_err());
        assert!(HeadsManifest::from_codes(&[-1.0]).is_err());
        assert!(HeadsManifest::from_codes(&[1.5]).is_err());
        assert!(HeadsManifest::from_codes(&[f32::NAN]).is_err());
        assert!(HeadsManifest::from_codes(&[f32::INFINITY]).is_err());
        assert!(HeadsManifest::from_codes(&[2.0, 2.0]).is_err());
    }

    #[test]
    fn parse_heads_manifest_rejects_bad_dtype_or_shape() {
        let cb = synthetic_codebooks();
        let mut arch = SyntheticArchive::new();
        let fp32_idx = arch.push_fp32(&[1], &[2.0]);
        let bad_ndim_idx = arch.push_fp16(&[1, 1], &[2.0]);

        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        assert!(parse_heads_manifest(&loader, fp32_idx).is_err());
        assert!(parse_heads_manifest(&loader, bad_ndim_idx).is_err());
        assert!(parse_heads_manifest(&loader, 99).is_err());
    }

    #[test]
    fn load_needle3_confidence_head_exact_shapes() {
        let cb = synthetic_codebooks();
        let mut arch = SyntheticArchive::new();
        let manifest_idx = arch.push_fp16(&[1], &[2.0]);
        arch.push_probe_head(&ProbeHeadSpec {
            kind: HeadKind::Confidence,
            num_layers: 20,
            d_model: 768,
            num_probes: 4,
            num_queries: 4,
            out_dim: 1,
            calibration: None,
        });

        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        let (heads, next_idx) = load_probe_heads(&loader, manifest_idx, 20, 768)
            .expect("valid needle3 confidence_head");

        assert_eq!(next_idx, manifest_idx + 1 + 6);
        assert_eq!(heads.manifest.heads, vec![HeadKind::Confidence]);
        assert!(heads.embedding.is_none());
        assert!(heads.router.is_none());

        let conf = heads
            .get(HeadKind::Confidence)
            .expect("confidence_head loaded");
        assert_eq!(conf.kind, HeadKind::Confidence);
        assert_eq!(conf.num_rows, 21);
        assert_eq!(conf.num_probes, 4);
        assert_eq!(conf.num_queries, 4);
        assert_eq!(conf.d_model, 768);
        assert_eq!(conf.out_dim, 1);
        assert_eq!(conf.probes.rows, 84);
        assert_eq!(conf.probes.cols, 768);
        assert_eq!(conf.probes.bits, 4);
        assert_eq!(conf.gain.len(), 21 * 4);
        assert!((conf.gain[0] - 1.5).abs() < 1e-3);
        assert_eq!(conf.query.rows, 4);
        assert_eq!(conf.query.cols, 768);
        assert_eq!(conf.row_bias.len(), 4 * 21 * 4);
        assert!((conf.row_bias[0] - (-0.25)).abs() < 1e-3);
        assert_eq!(conf.proj.rows, 1);
        assert_eq!(conf.proj.cols, 3072);
        assert_eq!(conf.bias.len(), 1);
        assert!((conf.bias[0] - 0.5).abs() < 1e-3);
        assert!(conf.calibration.is_none());
    }

    #[test]
    fn load_all_three_heads_with_router_calibration() {
        let cb = synthetic_codebooks();
        let mut arch = SyntheticArchive::new();
        let manifest_idx = arch.push_fp16(&[3], &[1.0, 2.0, 3.0]);
        arch.push_probe_head(&ProbeHeadSpec {
            kind: HeadKind::Embedding,
            num_layers: 4,
            d_model: 128,
            num_probes: 2,
            num_queries: 2,
            out_dim: 64,
            calibration: None,
        });
        arch.push_probe_head(&ProbeHeadSpec {
            kind: HeadKind::Confidence,
            num_layers: 4,
            d_model: 128,
            num_probes: 4,
            num_queries: 4,
            out_dim: 1,
            calibration: None,
        });
        arch.push_probe_head(&ProbeHeadSpec {
            kind: HeadKind::Router,
            num_layers: 4,
            d_model: 128,
            num_probes: 2,
            num_queries: 3,
            out_dim: 3,
            calibration: Some([1.25, -0.5, 0.75]),
        });

        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        let (heads, next_idx) =
            load_probe_heads(&loader, manifest_idx, 4, 128).expect("valid multi-head archive");

        assert_eq!(next_idx, manifest_idx + 1 + 6 + 6 + 7);
        assert!(!heads.is_empty());

        let emb = heads.embedding.as_ref().expect("embedding head");
        assert_eq!(emb.out_dim, 64);
        assert_eq!(emb.proj.rows, 64);
        assert_eq!(emb.proj.cols, 2 * 128);
        assert!(emb.calibration.is_none());

        let conf = heads.confidence.as_ref().expect("confidence head");
        assert_eq!(conf.out_dim, 1);
        assert!(conf.calibration.is_none());

        let router = heads.router.as_ref().expect("router head");
        assert_eq!(router.out_dim, 3);
        assert_eq!(router.proj.rows, 3);
        assert_eq!(router.proj.cols, 3 * 128);
        let cal = router.calibration.expect("router calibration");
        assert!((cal[0] - 1.25).abs() < 1e-3);
        assert!((cal[1] - (-0.5)).abs() < 1e-3);
        assert!((cal[2] - 0.75).abs() < 1e-3);
    }

    #[test]
    fn load_probe_heads_rejects_shape_and_truncation_errors() {
        let cb = synthetic_codebooks();

        // 1. probes rows not divisible by num_layers + 1 (5)
        let mut arch = SyntheticArchive::new();
        let m = arch.push_fp16(&[1], &[2.0]);
        arch.push_cq(7, 128, 4, 128);
        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        assert!(load_probe_heads(&loader, m, 4, 128).is_err());

        // 2. confidence_head proj out_dim != 1
        let mut arch = SyntheticArchive::new();
        let m = arch.push_fp16(&[1], &[2.0]);
        arch.push_probe_head(&ProbeHeadSpec {
            kind: HeadKind::Confidence,
            num_layers: 4,
            d_model: 128,
            num_probes: 2,
            num_queries: 2,
            out_dim: 2,
            calibration: None,
        });
        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        assert!(load_probe_heads(&loader, m, 4, 128).is_err());

        // 3. router_head missing trailing calibration tensor
        let mut arch = SyntheticArchive::new();
        let m = arch.push_fp16(&[1], &[3.0]);
        arch.push_probe_head(&ProbeHeadSpec {
            kind: HeadKind::Router,
            num_layers: 4,
            d_model: 128,
            num_probes: 2,
            num_queries: 2,
            out_dim: 3,
            calibration: None,
        });
        arch.descs.pop(); // drop calibration
        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        assert!(load_probe_heads(&loader, m, 4, 128).is_err());

        // 4. d_model == 0 rejected
        let mut arch = SyntheticArchive::new();
        let m = arch.push_fp16(&[1], &[2.0]);
        let loader = TensorLoader::new(&arch.bytes, &arch.descs, &cb);
        assert!(load_probe_heads(&loader, m, 4, 0).is_err());
    }
}
