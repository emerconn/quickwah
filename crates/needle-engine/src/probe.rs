//! Probe-pooled auxiliary heads (`probe_pool`), `cactus_embed`, and `confidence_head` scoring
//! for Cactus Needle 3 (`docs/NEEDLE_SPEC.md` §5.1–§5.2).
//!
//! Collects per-token residual representations `cells` of shape `[T, L + 1, D]` (`L + 1 = 21`:
//! scaled input embedding + lane-averaged output after each decoder block; `D = 768`) and pools
//! them with `K = 4` probes per row and `Q = 4` cross-layer queries into a 3,072-float vector:
//! - **`cactus_embed`**: L2-normalizes the 3,072-float `pooled` vector for cosine shortlisting.
//! - **`confidence_head`** (`code = 2`): projects `pooled` via `CQ4 [1, 3072]` + `FP16 [1]` bias
//!   and applies logistic `sigmoid` to produce a confidence score in `[0, 1]`.

use std::sync::Arc;

use cact_core::heads::ProbeHeadWeights;
use cact_core::kernels::{
    axpy_f32, dot_f32, qmat_row_float, rms_norm_unscaled, sigmoid, softmax_inplace,
};

use crate::decoder::{DecoderWorkspace, prefill_inner_with_probe};
use crate::model::NeedleModel;
use crate::{NeedleError, Result};

/// Dimension of the flattened `probe_pool` / `cactus_embed` vector for Needle 3 (`Q * D = 4 * 768`).
pub const PROBE_EMBED_DIM: usize = 3072;

/// Combined output of [`forward_with_probe`].
#[derive(Debug, Clone)]
pub struct ProbeOutput {
    /// Raw flattened `probe_pool` vector (`[Q * D]`, `3072` floats for Needle 3).
    pub pooled: Vec<f32>,
    /// L2-normalized embedding (`pooled / sqrt(sum(pooled^2) + 1e-12)`), suitable for cosine
    /// similarity shortlisting (`cactus_embed`).
    pub embedding: Vec<f32>,
    /// Raw scalar logit from `confidence_head` (`code = 2`), if present in the archive.
    pub confidence_logit: Option<f32>,
    /// Logistic `sigmoid(confidence_logit)` in `[0, 1]`, if `confidence_head` is present.
    pub confidence: Option<f32>,
}

/// Evaluates `probe_pool` (`[T, L + 1, D] -> [Q * D]`) per `docs/NEEDLE_SPEC.md` §5.1.
///
/// - `cells`: flattened `[seq_len, head.num_rows, head.d_model]` residual representations where
///   row `0` is the scaled input embedding and row `l + 1` is the lane-averaged output of block `l`.
/// - `active_rows`: boolean mask of length `head.num_rows` marking which ladder rows are active
///   (inactive rows are excluded from the cross-layer softmax, equivalent to masking to `-inf`).
///
/// # Panics
/// Panics if `active_rows.len() != head.num_rows` or
/// `cells.len() != seq_len * head.num_rows * head.d_model`.
#[must_use]
pub fn probe_pool(
    mmap: &[u8],
    head: &ProbeHeadWeights,
    cells: &[f32],
    seq_len: usize,
    active_rows: &[bool],
) -> Vec<f32> {
    let num_rows = head.num_rows;
    let num_probes = head.num_probes;
    let num_queries = head.num_queries;
    let d_model = head.d_model;
    let total_probes = num_rows * num_probes;

    assert_eq!(
        active_rows.len(),
        num_rows,
        "active_rows length ({}) must equal head.num_rows ({num_rows})",
        active_rows.len()
    );
    assert_eq!(
        cells.len(),
        seq_len * num_rows * d_model,
        "cells length ({}) must equal seq_len ({seq_len}) * num_rows ({num_rows}) * d_model ({d_model})",
        cells.len()
    );

    let out_dim = num_queries * d_model;
    if seq_len == 0 || !active_rows.iter().any(|&a| a) {
        return vec![0.0; out_dim];
    }

    let inv_sqrt_d = 1.0 / (d_model as f32).sqrt();

    // Steps 1–3: per-row, per-probe attention over tokens, followed by rms_unit * gain.
    let mut r_all = vec![0.0f32; total_probes * d_model];
    let mut probe_vec = vec![0.0f32; d_model];
    let mut scores = vec![0.0f32; seq_len];
    let mut r_raw = vec![0.0f32; d_model];
    let mut active_probe_indices = Vec::with_capacity(total_probes);

    for (l, &is_active) in active_rows.iter().enumerate() {
        if !is_active {
            continue;
        }
        for k in 0..num_probes {
            let pk = l * num_probes + k;
            active_probe_indices.push(pk);

            qmat_row_float(mmap, &head.probes, pk, &mut probe_vec);
            for (t, score) in scores.iter_mut().enumerate() {
                let cell_base = (t * num_rows + l) * d_model;
                let cell = &cells[cell_base..cell_base + d_model];
                *score = dot_f32(cell, &probe_vec) * inv_sqrt_d;
            }
            softmax_inplace(&mut scores);

            r_raw.fill(0.0);
            for (t, &weight) in scores.iter().enumerate() {
                let cell_base = (t * num_rows + l) * d_model;
                let cell = &cells[cell_base..cell_base + d_model];
                axpy_f32(&mut r_raw, cell, weight);
            }

            let r_dst = &mut r_all[pk * d_model..(pk + 1) * d_model];
            rms_norm_unscaled(&r_raw, r_dst);
            let gain = head.gain[pk];
            for v in r_dst.iter_mut() {
                *v *= gain;
            }
        }
    }

    // Steps 4–6: cross-layer query attention over active (l, k) pairs -> flattened [Q * D].
    let mut pooled = vec![0.0f32; out_dim];
    let mut query_vec = vec![0.0f32; d_model];
    let mut active_u = vec![0.0f32; active_probe_indices.len()];

    for q in 0..num_queries {
        qmat_row_float(mmap, &head.query, q, &mut query_vec);
        let rb_q_base = q * total_probes;

        for (slot, &pk) in active_probe_indices.iter().enumerate() {
            let r_vec = &r_all[pk * d_model..(pk + 1) * d_model];
            active_u[slot] =
                dot_f32(r_vec, &query_vec) * inv_sqrt_d + head.row_bias[rb_q_base + pk];
        }
        softmax_inplace(&mut active_u);

        let pooled_q = &mut pooled[q * d_model..(q + 1) * d_model];
        for (&pk, &w) in active_probe_indices.iter().zip(active_u.iter()) {
            let r_vec = &r_all[pk * d_model..(pk + 1) * d_model];
            axpy_f32(pooled_q, r_vec, w);
        }
    }

    pooled
}

/// L2-normalizes a vector using `v / sqrt(sum(v^2) + 1e-12)` (`docs/NEEDLE_SPEC.md` §5.2).
///
/// Accumulates squared norm in `f64` for stability and returns an all-zero vector when `v` is
/// all zeros (never produces `NaN`).
#[must_use]
pub fn l2_normalize(v: &[f32]) -> Vec<f32> {
    let sum_sq: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
    let inv_norm = (1.0 / (sum_sq + 1e-12).sqrt()) as f32;
    v.iter().map(|&x| x * inv_norm).collect()
}

/// Evaluates `confidence_head` (`code = 2`) on a `probe_pool` vector, returning
/// `(logit, sigmoid(logit))`.
///
/// # Panics
/// Panics if `pooled.len() != head.proj.cols` or `head.bias.is_empty()`.
#[must_use]
pub fn confidence_score(mmap: &[u8], head: &ProbeHeadWeights, pooled: &[f32]) -> (f32, f32) {
    assert_eq!(
        pooled.len(),
        head.proj.cols,
        "pooled length ({}) must equal head.proj.cols ({})",
        pooled.len(),
        head.proj.cols
    );
    assert!(
        !head.bias.is_empty(),
        "confidence_head bias must have at least 1 element"
    );

    let mut proj_row = vec![0.0f32; head.proj.cols];
    qmat_row_float(mmap, &head.proj, 0, &mut proj_row);
    let logit = dot_f32(pooled, &proj_row) + head.bias[0];
    let conf = sigmoid(logit);
    (logit, conf)
}

/// Streaming, constant-memory (`O(1)` in sequence length) accumulator for `probe_pool`,
/// `cactus_embed`, and `confidence_head`.
///
/// Uses online softmax (running log-sum-exp) per active `(row, probe)` pair so per-token
/// residual cells can be folded inline during prefill and autoregressive decoding without
/// materializing `[T, L + 1, D]` cell tensors or re-prefilling after generation.
///
/// Cheap to clone (`~160–258 KiB` for Needle 3; pre-dequantized probe vectors are shared via
/// [`Arc`]), making it ideal to snapshot inside [`crate::PrefixKvCache`].
#[derive(Debug, Clone)]
pub struct ProbeAccumulator {
    num_rows: usize,
    num_probes: usize,
    num_queries: usize,
    d_model: usize,
    inv_sqrt_d: f32,
    has_confidence: bool,
    /// Maps global row index `0..num_rows` to compact active-row slot `0..num_active_rows`.
    row_to_slot: Vec<Option<usize>>,
    /// Global row indices that are active (sorted ascending).
    active_row_indices: Vec<usize>,
    /// Pre-dequantized probe vectors for active rows: `[num_active_rows * num_probes * d_model]`.
    probe_vecs: Arc<Vec<f32>>,
    /// Running maximum attention logit per active `(slot, k)`.
    max_scores: Vec<f32>,
    /// Running unnormalized softmax denominator per active `(slot, k)`.
    denoms: Vec<f32>,
    /// Running unnormalized weighted sum of residual cells: `[num_active_rows * num_probes * d_model]`.
    weighted_sums: Vec<f32>,
}

impl ProbeAccumulator {
    /// Creates an empty [`ProbeAccumulator`] for `model` at ladder `depth`, or returns `Ok(None)`
    /// if the archive does not contain a usable probe head.
    ///
    /// # Errors
    /// Returns [`NeedleError::InvalidDepth`] if `depth` is outside `2..=num_layers`.
    pub fn new(model: &NeedleModel, depth: usize) -> Result<Option<Self>> {
        let active_layers = model.active_layers(depth)?;
        let Some(heads) = model.probe_heads() else {
            return Ok(None);
        };
        let (pool_head, has_confidence) = if let Some(conf) = heads.confidence.as_ref() {
            (conf, true)
        } else if let Some(emb) = heads.embedding.as_ref() {
            (emb, false)
        } else {
            return Ok(None);
        };

        let num_rows = pool_head.num_rows;
        let num_probes = pool_head.num_probes;
        let num_queries = pool_head.num_queries;
        let d_model = pool_head.d_model;

        let mut active_rows = vec![false; num_rows];
        active_rows[0] = true;
        for &l in &active_layers {
            if l + 1 < num_rows {
                active_rows[l + 1] = true;
            }
        }

        let mut row_to_slot = vec![None; num_rows];
        let mut active_row_indices = Vec::with_capacity(active_layers.len() + 1);
        for (row_idx, &is_active) in active_rows.iter().enumerate() {
            if is_active {
                row_to_slot[row_idx] = Some(active_row_indices.len());
                active_row_indices.push(row_idx);
            }
        }

        let num_active_probes = active_row_indices.len() * num_probes;
        let mmap = model.raw_bytes();
        let mut probe_vecs = vec![0.0f32; num_active_probes * d_model];
        for (slot, &row_idx) in active_row_indices.iter().enumerate() {
            for k in 0..num_probes {
                let pk = row_idx * num_probes + k;
                let dst_base = (slot * num_probes + k) * d_model;
                qmat_row_float(
                    mmap,
                    &pool_head.probes,
                    pk,
                    &mut probe_vecs[dst_base..dst_base + d_model],
                );
            }
        }

        Ok(Some(Self {
            num_rows,
            num_probes,
            num_queries,
            d_model,
            inv_sqrt_d: 1.0 / (d_model as f32).sqrt(),
            has_confidence,
            row_to_slot,
            active_row_indices,
            probe_vecs: Arc::new(probe_vecs),
            max_scores: vec![f32::NEG_INFINITY; num_active_probes],
            denoms: vec![0.0; num_active_probes],
            weighted_sums: vec![0.0; num_active_probes * d_model],
        }))
    }

    /// Folds a single token's residual `cell` (`&[f32]` of length `d_model`) at ladder row
    /// `row_idx` (`0` = scaled embedding, `l + 1` = block `l` lane mean) into the running
    /// online-softmax accumulators.
    #[inline]
    pub fn update_row(&mut self, row_idx: usize, cell: &[f32]) {
        let Some(slot) = self.row_to_slot.get(row_idx).copied().flatten() else {
            return;
        };
        let d_model = self.d_model;
        debug_assert_eq!(cell.len(), d_model);
        let inv_sqrt_d = self.inv_sqrt_d;
        let probe_vecs = self.probe_vecs.as_slice();

        for k in 0..self.num_probes {
            let acc_idx = slot * self.num_probes + k;
            let vec_base = acc_idx * d_model;
            let probe_vec = &probe_vecs[vec_base..vec_base + d_model];
            let s = dot_f32(cell, probe_vec) * inv_sqrt_d;

            let denom = self.denoms[acc_idx];
            let acc = &mut self.weighted_sums[vec_base..vec_base + d_model];
            if denom == 0.0 {
                self.max_scores[acc_idx] = s;
                self.denoms[acc_idx] = 1.0;
                acc.copy_from_slice(cell);
            } else if s > self.max_scores[acc_idx] {
                let scale = (self.max_scores[acc_idx] - s).exp();
                self.denoms[acc_idx] = denom * scale + 1.0;
                for (a, &c) in acc.iter_mut().zip(cell.iter()) {
                    *a = *a * scale + c;
                }
                self.max_scores[acc_idx] = s;
            } else {
                let w = (s - self.max_scores[acc_idx]).exp();
                self.denoms[acc_idx] = denom + w;
                axpy_f32(acc, cell, w);
            }
        }
    }

    /// Heap memory owned by this accumulator's mutable state (excluding the `Arc`-shared
    /// probe vectors), in bytes.
    #[must_use]
    pub fn memory_bytes(&self) -> usize {
        self.row_to_slot.capacity() * size_of::<Option<usize>>()
            + self.active_row_indices.capacity() * size_of::<usize>()
            + self.max_scores.capacity() * size_of::<f32>()
            + self.denoms.capacity() * size_of::<f32>()
            + self.weighted_sums.capacity() * size_of::<f32>()
    }

    /// Overwrites `self` with a snapshot from `src`, reusing existing heap allocations when
    /// shapes match.
    pub fn copy_from(&mut self, src: &Self) {
        if self.num_rows != src.num_rows
            || self.num_probes != src.num_probes
            || self.num_queries != src.num_queries
            || self.d_model != src.d_model
            || self.max_scores.len() != src.max_scores.len()
            || self.denoms.len() != src.denoms.len()
            || self.weighted_sums.len() != src.weighted_sums.len()
            || self.row_to_slot.len() != src.row_to_slot.len()
            || self.active_row_indices.len() != src.active_row_indices.len()
        {
            *self = src.clone();
            return;
        }
        self.inv_sqrt_d = src.inv_sqrt_d;
        self.has_confidence = src.has_confidence;
        self.row_to_slot.copy_from_slice(&src.row_to_slot);
        self.active_row_indices
            .copy_from_slice(&src.active_row_indices);
        if !Arc::ptr_eq(&self.probe_vecs, &src.probe_vecs) {
            self.probe_vecs = Arc::clone(&src.probe_vecs);
        }
        self.max_scores.copy_from_slice(&src.max_scores);
        self.denoms.copy_from_slice(&src.denoms);
        self.weighted_sums.copy_from_slice(&src.weighted_sums);
    }

    /// Evaluates the cross-layer query attention pooling step from accumulated statistics,
    /// returning `(pooled, pool_head)`.
    fn finalize_pooled<'m>(
        &self,
        model: &'m NeedleModel,
    ) -> Result<(Vec<f32>, &'m ProbeHeadWeights)> {
        let heads = model.probe_heads().ok_or_else(|| {
            NeedleError::InvalidModelFormat(
                "model archive does not contain probe heads (heads.manifest)".into(),
            )
        })?;
        let pool_head = if self.has_confidence {
            heads.confidence.as_ref()
        } else {
            heads.embedding.as_ref()
        }
        .ok_or_else(|| {
            NeedleError::InvalidModelFormat(
                "model archive heads.manifest is missing expected probe head".into(),
            )
        })?;

        let num_rows = self.num_rows;
        let num_probes = self.num_probes;
        let num_queries = self.num_queries;
        let d_model = self.d_model;
        let total_probes = num_rows * num_probes;
        let out_dim = num_queries * d_model;
        let mmap = model.raw_bytes();

        let has_any_token = self.denoms.iter().any(|&d| d > 0.0);
        if !has_any_token || self.active_row_indices.is_empty() {
            return Ok((vec![0.0f32; out_dim], pool_head));
        }

        let mut r_all = vec![0.0f32; total_probes * d_model];
        let mut r_raw = vec![0.0f32; d_model];
        let mut active_probe_indices =
            Vec::with_capacity(self.active_row_indices.len() * num_probes);

        for (slot, &row_idx) in self.active_row_indices.iter().enumerate() {
            for k in 0..num_probes {
                let pk = row_idx * num_probes + k;
                let acc_idx = slot * num_probes + k;
                active_probe_indices.push(pk);

                let denom = self.denoms[acc_idx];
                if denom > 0.0 {
                    let inv_denom = 1.0 / denom;
                    let vec_base = acc_idx * d_model;
                    for (dst, &src) in r_raw
                        .iter_mut()
                        .zip(&self.weighted_sums[vec_base..vec_base + d_model])
                    {
                        *dst = src * inv_denom;
                    }
                } else {
                    r_raw.fill(0.0);
                }

                let r_dst = &mut r_all[pk * d_model..(pk + 1) * d_model];
                rms_norm_unscaled(&r_raw, r_dst);
                let gain = pool_head.gain[pk];
                for v in r_dst.iter_mut() {
                    *v *= gain;
                }
            }
        }

        // Cross-layer query attention over active `(l, k)` pairs -> flattened `[Q * D]`.
        let mut pooled = vec![0.0f32; out_dim];
        let mut query_vec = vec![0.0f32; d_model];
        let mut active_u = vec![0.0f32; active_probe_indices.len()];

        for q in 0..num_queries {
            qmat_row_float(mmap, &pool_head.query, q, &mut query_vec);
            let rb_q_base = q * total_probes;

            for (slot, &pk) in active_probe_indices.iter().enumerate() {
                let r_vec = &r_all[pk * d_model..(pk + 1) * d_model];
                active_u[slot] = dot_f32(r_vec, &query_vec) * self.inv_sqrt_d
                    + pool_head.row_bias[rb_q_base + pk];
            }
            softmax_inplace(&mut active_u);

            let pooled_q = &mut pooled[q * d_model..(q + 1) * d_model];
            for (&pk, &w) in active_probe_indices.iter().zip(active_u.iter()) {
                let r_vec = &r_all[pk * d_model..(pk + 1) * d_model];
                axpy_f32(pooled_q, r_vec, w);
            }
        }

        Ok((pooled, pool_head))
    }

    /// Finalizes the accumulated online-softmax statistics into [`ProbeOutput`]
    /// (`pooled`, L2-normalized `embedding`, and optional `confidence_head` score).
    ///
    /// # Errors
    /// Returns [`NeedleError::InvalidModelFormat`] if `model` lacks a usable probe head.
    pub fn finalize(&self, model: &NeedleModel) -> Result<ProbeOutput> {
        let (pooled, pool_head) = self.finalize_pooled(model)?;
        let embedding = l2_normalize(&pooled);
        let (confidence_logit, confidence) = if self.has_confidence {
            let (logit, conf) = confidence_score(model.raw_bytes(), pool_head, &pooled);
            (Some(logit), Some(conf))
        } else {
            (None, None)
        };

        Ok(ProbeOutput {
            pooled,
            embedding,
            confidence_logit,
            confidence,
        })
    }

    /// Finalizes only the scalar `confidence_head` (`code = 2`) sigmoid score in `[0, 1]`,
    /// skipping L2-normalized embedding allocation and computation.
    ///
    /// Returns `Ok(None)` when this accumulator was initialized without a `confidence_head`.
    ///
    /// # Errors
    /// Returns [`NeedleError::InvalidModelFormat`] if `model` lacks the expected probe head.
    pub fn finalize_confidence(&self, model: &NeedleModel) -> Result<Option<f32>> {
        if !self.has_confidence {
            return Ok(None);
        }
        let (pooled, pool_head) = self.finalize_pooled(model)?;
        let (_, conf) = confidence_score(model.raw_bytes(), pool_head, &pooled);
        Ok(Some(conf))
    }

    /// Finalizes only the L2-normalized `cactus_embed` vector (`[Q * D]`), skipping
    /// `confidence_head` projection.
    ///
    /// # Errors
    /// Returns [`NeedleError::InvalidModelFormat`] if `model` lacks a usable probe head.
    pub fn finalize_embedding(&self, model: &NeedleModel) -> Result<Vec<f32>> {
        let (pooled, _) = self.finalize_pooled(model)?;
        Ok(l2_normalize(&pooled))
    }
}

fn accumulate_probe(
    model: &NeedleModel,
    tokens: &[u32],
    depth: usize,
    ws: &mut DecoderWorkspace,
) -> Result<ProbeAccumulator> {
    if tokens.is_empty() {
        return Err(NeedleError::EmptyPrompt);
    }
    let active_layers = model.active_layers(depth)?;
    let mut acc = ProbeAccumulator::new(model, depth)?.ok_or_else(|| {
        NeedleError::InvalidModelFormat(
            "model archive does not contain a usable probe head (heads.manifest)".into(),
        )
    })?;

    let mut cache = model.new_kv_cache_with_max_seq(tokens.len());
    prefill_inner_with_probe(
        model,
        &active_layers,
        &mut cache,
        tokens,
        false,
        Some(&mut acc),
        ws,
    )?;

    Ok(acc)
}

/// Runs a forward pass over `tokens` at ladder `depth`, streaming residual cells into a
/// constant-memory [`ProbeAccumulator`] and evaluating `probe_pool`, `cactus_embed`
/// (L2-normalized 3,072-float embedding), and `confidence_head` (when present in the archive).
///
/// Skips the `lm_head` vocabulary projection (`[8192, 768]`) for speed.
///
/// # Errors
/// Returns an error if `tokens` is empty, `depth` is invalid, any token ID is out of range,
/// `tokens.len() > max_seq_len`, or the archive contains no usable probe head.
pub fn forward_with_probe(
    model: &NeedleModel,
    tokens: &[u32],
    depth: usize,
    ws: &mut DecoderWorkspace,
) -> Result<ProbeOutput> {
    let acc = accumulate_probe(model, tokens, depth, ws)?;
    acc.finalize(model)
}

/// Computes the L2-normalized 3,072-float `cactus_embed` vector for `tokens` at ladder `depth`.
///
/// # Errors
/// Returns an error if [`forward_with_probe`] fails.
pub fn cactus_embed(
    model: &NeedleModel,
    tokens: &[u32],
    depth: usize,
    ws: &mut DecoderWorkspace,
) -> Result<Vec<f32>> {
    let acc = accumulate_probe(model, tokens, depth, ws)?;
    acc.finalize_embedding(model)
}

/// Computes the scalar `confidence_head` (`code = 2`) sigmoid score in `[0, 1]` for `tokens`
/// at ladder `depth`.
///
/// # Errors
/// Returns an error if [`forward_with_probe`] fails or the archive lacks `confidence_head`.
pub fn score_confidence(
    model: &NeedleModel,
    tokens: &[u32],
    depth: usize,
    ws: &mut DecoderWorkspace,
) -> Result<f32> {
    let acc = accumulate_probe(model, tokens, depth, ws)?;
    acc.finalize_confidence(model)?.ok_or_else(|| {
        NeedleError::InvalidModelFormat(
            "model archive does not contain confidence_head (code = 2)".into(),
        )
    })
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use cact_core::cact::{Codebooks, QMat};
    use cact_core::heads::HeadKind;
    use serde_json::json;

    use super::*;
    use crate::prompt::format_single_turn_prompt;

    fn load_model_if_present() -> Option<NeedleModel> {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/needle3.cact");
        if !path.is_file() {
            return None;
        }
        Some(NeedleModel::from_file(&path).expect("load models/needle3.cact"))
    }

    fn make_synthetic_qmat(bytes: &mut Vec<u8>, rows: usize, cols: usize, seed: usize) -> QMat {
        let group_size = 128usize;
        let bits = 4u8;
        let n_groups = cols.div_ceil(group_size);
        let row_bytes = (n_groups * group_size * usize::from(bits)) / 8;
        let data_offset = bytes.len();

        for r in 0..rows {
            for b in 0..row_bytes {
                let v = ((r.wrapping_mul(31) ^ b.wrapping_mul(17) ^ seed) & 0xFF) as u8;
                bytes.push(v);
            }
        }

        let mut raw_cb = [0.0f32; 28];
        for (i, slot) in raw_cb.iter_mut().enumerate() {
            *slot = (i as f32 - 13.5) / 14.0;
        }
        let cb = Codebooks::from_slice(&raw_cb).expect("valid synthetic codebooks");
        let mut table = [0i8; 16];
        table.copy_from_slice(&cb.cb4_i8);

        let nf = vec![cb.cb4_scale; rows * n_groups];
        let nf_tiled4 = QMat::tile_nf4(&nf, rows, n_groups);

        QMat {
            rows,
            cols,
            group_size,
            bits,
            n_groups,
            row_bytes,
            data_offset,
            owned_indices: None,
            table,
            nf,
            nf_tiled4,
        }
    }

    fn make_synthetic_confidence_head(
        num_layers: usize,
        d_model: usize,
        num_probes: usize,
        num_queries: usize,
    ) -> (Vec<u8>, ProbeHeadWeights) {
        let num_rows = num_layers + 1;
        let mut mmap = Vec::new();
        let probes = make_synthetic_qmat(&mut mmap, num_rows * num_probes, d_model, 11);
        let query = make_synthetic_qmat(&mut mmap, num_queries, d_model, 29);
        let proj = make_synthetic_qmat(&mut mmap, 1, num_queries * d_model, 47);

        let gain: Vec<f32> = (0..num_rows * num_probes)
            .map(|i| 0.5 + (i % 5) as f32 * 0.25)
            .collect();
        let row_bias: Vec<f32> = (0..num_queries * num_rows * num_probes)
            .map(|i| ((i as f32) * 0.13).sin() * 0.2)
            .collect();
        let bias = vec![0.15f32];

        let head = ProbeHeadWeights {
            kind: HeadKind::Confidence,
            num_rows,
            num_probes,
            num_queries,
            d_model,
            out_dim: 1,
            probes,
            gain,
            query,
            row_bias,
            proj,
            bias,
            calibration: None,
        };
        (mmap, head)
    }

    #[test]
    fn l2_normalize_unit_norm_and_zero_safe() {
        let v = vec![3.0f32, -4.0, 0.0, 12.0];
        let normed = l2_normalize(&v);
        let norm_sq: f64 = normed.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        assert!(
            (norm_sq.sqrt() - 1.0).abs() < 1e-6,
            "norm={}",
            norm_sq.sqrt()
        );
        assert!((normed[0] - 3.0 / 13.0).abs() < 1e-6);
        assert!((normed[1] + 4.0 / 13.0).abs() < 1e-6);

        let zeros = vec![0.0f32; PROBE_EMBED_DIM];
        let normed_zero = l2_normalize(&zeros);
        assert_eq!(normed_zero.len(), PROBE_EMBED_DIM);
        assert!(normed_zero.iter().all(|&x| x == 0.0 && x.is_finite()));
    }

    #[test]
    fn probe_pool_and_confidence_score_synthetic_3072() {
        #[cfg(miri)]
        let (num_layers, seq_len) = (4usize, 2usize);
        #[cfg(not(miri))]
        let (num_layers, seq_len) = (20usize, 5usize);
        let (mmap, head) = make_synthetic_confidence_head(num_layers, 768, 4, 4);
        let num_rows = head.num_rows;
        let d_model = head.d_model;

        let cells: Vec<f32> = (0..seq_len * num_rows * d_model)
            .map(|i| ((i as f32) * 0.017).sin() * 0.8)
            .collect();
        let active_rows = vec![true; num_rows];

        let pooled = probe_pool(&mmap, &head, &cells, seq_len, &active_rows);
        assert_eq!(pooled.len(), PROBE_EMBED_DIM);
        assert!(pooled.iter().all(|v| v.is_finite()));

        let emb = l2_normalize(&pooled);
        assert_eq!(emb.len(), PROBE_EMBED_DIM);
        let norm: f64 = emb
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");

        let (logit, conf) = confidence_score(&mmap, &head, &pooled);
        assert!(logit.is_finite());
        assert!(
            (0.0..=1.0).contains(&conf),
            "confidence out of [0,1]: {conf}"
        );
        assert!((conf - sigmoid(logit)).abs() < 1e-6);
    }

    #[test]
    fn probe_pool_ignores_inactive_ladder_rows() {
        let (mmap, head) = make_synthetic_confidence_head(4, 128, 2, 2);
        let seq_len = 3usize;
        let num_rows = head.num_rows;
        let d_model = head.d_model;

        let mut cells_a = vec![0.0f32; seq_len * num_rows * d_model];
        for (i, v) in cells_a.iter_mut().enumerate() {
            *v = ((i as f32) * 0.031).cos();
        }
        let mut cells_b = cells_a.clone();
        // Corrupt inactive rows (rows 2 and 3) with huge values.
        for t in 0..seq_len {
            for inactive_row in [2usize, 3] {
                let base = (t * num_rows + inactive_row) * d_model;
                cells_b[base..base + d_model].fill(1e6);
            }
        }

        let active_rows = vec![true, true, false, false, true];
        let pooled_a = probe_pool(&mmap, &head, &cells_a, seq_len, &active_rows);
        let pooled_b = probe_pool(&mmap, &head, &cells_b, seq_len, &active_rows);
        assert_eq!(pooled_a, pooled_b);
    }

    #[test]
    fn probe_pool_handles_empty_seq_or_all_inactive() {
        let (mmap, head) = make_synthetic_confidence_head(2, 128, 2, 2);
        let empty = probe_pool(&mmap, &head, &[], 0, &[true, true, true]);
        assert_eq!(empty, vec![0.0; 256]);

        let cells = vec![1.0f32; 3 * 128];
        let none_active = probe_pool(&mmap, &head, &cells, 1, &[false, false, false]);
        assert_eq!(none_active, vec![0.0; 256]);
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires local model file and mmap")]
    fn real_needle3_probe_embed_and_confidence_if_model_present() {
        let Some(model) = load_model_if_present() else {
            return;
        };

        let tools = vec![json!({
            "name": "set_lights",
            "description": "Turn lights on or off in a room",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": { "type": "string" },
                    "state": { "type": "string", "enum": ["on", "off"] }
                },
                "required": ["room", "state"]
            }
        })];
        let prompt = format_single_turn_prompt(
            Some("date: 2026-09-18 Fri 09:41"),
            &tools,
            "turn on the kitchen lights",
        )
        .expect("format prompt");
        let tokens = model.tokenizer().encode_prompt(&prompt);
        let mut ws = model.new_workspace();

        // Exercise both L=4 (sliced ladder) and L=20 (full depth) if model is present.
        for depth in [4usize, 20] {
            let out =
                forward_with_probe(&model, &tokens, depth, &mut ws).expect("forward_with_probe");
            assert_eq!(out.pooled.len(), PROBE_EMBED_DIM);
            assert_eq!(out.embedding.len(), PROBE_EMBED_DIM);
            let norm: f64 = out
                .embedding
                .iter()
                .map(|&x| f64::from(x) * f64::from(x))
                .sum::<f64>()
                .sqrt();
            assert!(
                (norm - 1.0).abs() < 1e-5,
                "L={depth}: embedding norm={norm}"
            );

            let logit = out.confidence_logit.expect("confidence_logit present");
            let conf = out.confidence.expect("confidence present");
            assert!(logit.is_finite());
            assert!((0.0..=1.0).contains(&conf), "L={depth}: conf={conf}");

            let emb2 = cactus_embed(&model, &tokens, depth, &mut ws).expect("cactus_embed");
            assert_eq!(emb2, out.embedding);
            let conf2 =
                score_confidence(&model, &tokens, depth, &mut ws).expect("score_confidence");
            assert_eq!(conf2, conf);

            // Verify split streaming (PrefixKvCache + suffix prefill + decode_step_with_probe)
            // matches single-shot forward_with_probe closely.
            let split = tokens.len() / 2;
            let prefix_cache = crate::prefix_cache::PrefixKvCache::build(
                &model,
                &tokens[..split],
                depth,
                model.header().max_seq_len,
                &mut ws,
            )
            .expect("prefix build");
            let mut kv = prefix_cache.clone_kv();
            let mut acc = prefix_cache
                .clone_probe_accumulator()
                .expect("probe accumulator");
            let active_layers = model.active_layers(depth).expect("active layers");
            let suffix = &tokens[split..tokens.len() - 1];
            crate::decoder::prefill_inner_with_probe(
                &model,
                &active_layers,
                &mut kv,
                suffix,
                false,
                Some(&mut acc),
                &mut ws,
            )
            .expect("suffix prefill");
            crate::decoder::decode_step_with_probe(
                &model,
                &active_layers,
                &mut kv,
                *tokens.last().unwrap(),
                false,
                Some(&mut acc),
                &mut ws,
            )
            .expect("final decode step");
            let split_out = acc.finalize(&model).expect("finalize split");
            let max_emb_diff = out
                .embedding
                .iter()
                .zip(split_out.embedding.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_emb_diff < 1e-4,
                "L={depth}: split embedding max diff {max_emb_diff}"
            );
            let split_conf = split_out.confidence.expect("split confidence");
            assert!(
                (split_conf - conf).abs() < 1e-4,
                "L={depth}: split conf {split_conf} vs {conf}"
            );
        }
    }
}
