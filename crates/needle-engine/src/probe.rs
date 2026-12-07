//! Probe-pooled auxiliary heads (`probe_pool`), `cactus_embed`, and `confidence_head` scoring
//! for Cactus Needle 3 (`docs/NEEDLE_SPEC.md` §5.1–§5.2).
//!
//! Collects per-token residual representations `cells` of shape `[T, L + 1, D]` (`L + 1 = 21`:
//! scaled input embedding + lane-averaged output after each decoder block; `D = 768`) and pools
//! them with `K = 4` probes per row and `Q = 4` cross-layer queries into a 3,072-float vector:
//! - **`cactus_embed`**: L2-normalizes the 3,072-float `pooled` vector for cosine shortlisting.
//! - **`confidence_head`** (`code = 2`): projects `pooled` via `CQ4 [1, 3072]` + `FP16 [1]` bias
//!   and applies logistic `sigmoid` to produce a confidence score in `[0, 1]`.

use cact_core::heads::ProbeHeadWeights;
use cact_core::kernels::{
    axpy_f32, dot_f32, qmat_row_float, rms_norm_unscaled, sigmoid, softmax_inplace,
};

use crate::decoder::{DecoderWorkspace, prefill_inner_with_cells};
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

/// Runs a forward pass over `tokens` at ladder `depth`, collecting residual cells and evaluating
/// `probe_pool`, `cactus_embed` (L2-normalized 3,072-float embedding), and `confidence_head`
/// (when present in the archive).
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
    if tokens.is_empty() {
        return Err(NeedleError::EmptyPrompt);
    }
    let active_layers = model.active_layers(depth)?;

    let heads = model.probe_heads().ok_or_else(|| {
        NeedleError::InvalidModelFormat(
            "model archive does not contain probe heads (heads.manifest)".into(),
        )
    })?;

    // Needle 3 ships `confidence_head` (code = 2) and derives `cactus_embed` by L2-normalizing
    // its 3,072-float `probe_pool` output; fall back to `embedding_head` if confidence is absent.
    let (pool_head, has_confidence) = if let Some(conf) = heads.confidence.as_ref() {
        (conf, true)
    } else if let Some(emb) = heads.embedding.as_ref() {
        (emb, false)
    } else {
        return Err(NeedleError::InvalidModelFormat(
            "model archive heads.manifest contains neither confidence_head nor embedding_head"
                .into(),
        ));
    };

    let h = model.header();
    let num_rows = h.num_layers + 1;
    let d_model = h.d_model;
    let mut cells = vec![0.0f32; tokens.len() * num_rows * d_model];

    let mut cache = model.new_kv_cache_with_max_seq(tokens.len());
    prefill_inner_with_cells(
        model,
        &active_layers,
        &mut cache,
        tokens,
        false,
        Some(&mut cells),
        ws,
    )?;

    let mut active_rows = vec![false; num_rows];
    active_rows[0] = true;
    for &l in &active_layers {
        active_rows[l + 1] = true;
    }

    let mmap = model.raw_bytes();
    let pooled = probe_pool(mmap, pool_head, &cells, tokens.len(), &active_rows);
    let embedding = l2_normalize(&pooled);
    let (confidence_logit, confidence) = if has_confidence {
        let (logit, conf) = confidence_score(mmap, pool_head, &pooled);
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
    forward_with_probe(model, tokens, depth, ws).map(|out| out.embedding)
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
    let out = forward_with_probe(model, tokens, depth, ws)?;
    out.confidence.ok_or_else(|| {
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
        let (mmap, head) = make_synthetic_confidence_head(20, 768, 4, 4);
        let seq_len = 5usize;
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
        }
    }
}
