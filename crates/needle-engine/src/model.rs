//! Cactus Needle 3 model loader, header validation, and 20-layer intelligence ladder.

use std::path::Path;

use cact_core::cact::{CactArchive, CactHeader, ModelPayload, QMat, Tokenizer};
use cact_core::heads::ProbeHeads;

use crate::tokenizer::NeedleTokenizer;
use crate::{NeedleError, Result};

/// Minimum supported decoder depth for Needle 3 dynamic ladder execution.
pub const MIN_LAYERS: usize = 2;

/// Maximum (and full master) decoder depth for Needle 3.
pub const MAX_LAYERS: usize = 20;

/// Expected `d_model` width for Cactus Needle 3.
pub const NEEDLE3_D_MODEL: usize = 768;

/// Expected query head count for Cactus Needle 3.
pub const NEEDLE3_NUM_HEADS: usize = 12;

/// Expected key/value head count for Cactus Needle 3 (6:1 GQA).
pub const NEEDLE3_NUM_KV_HEADS: usize = 2;

/// Expected Q/K head dimension for Cactus Needle 3.
pub const NEEDLE3_QK_HEAD_DIM: usize = 48;

/// Expected V head dimension for Cactus Needle 3.
pub const NEEDLE3_V_HEAD_DIM: usize = 64;

/// Expected Monarch Hadamard internal width for Cactus Needle 3.
pub const NEEDLE3_HADA_N: usize = 1024;

/// Expected `mHC` residual lane count for Cactus Needle 3.
pub const NEEDLE3_MHC_LANES: usize = 4;

/// Expected vocabulary size for Cactus Needle 3.
pub const NEEDLE3_VOCAB_SIZE: usize = 8192;

/// Expected global-attention bitmask (`layers 4, 9, 14, 19`) for full 20-layer `needle3.cact`.
pub const NEEDLE3_GLOBAL_MASK_LO: u32 = 0x0008_4210;

/// Expected engram layer indices for full 20-layer `needle3.cact`.
pub const NEEDLE3_ENGRAM_SITES: [usize; 5] = [3, 7, 11, 15, 19];

/// Expected tensor directory count for full 20-layer `needle3.cact` (with `confidence_head`).
pub const NEEDLE3_NUM_TENSORS: usize = 581;

/// Endpoint-preserving bisection priority order for Needle 3's 20-layer intelligence ladder.
///
/// Depth `N` (`2..=20`) selects `NEEDLE3_LADDER_ORDER[..N]` sorted in ascending order.
pub const NEEDLE3_LADDER_ORDER: [usize; MAX_LAYERS] = [
    0, 19, 9, 14, 4, 6, 11, 16, 2, 7, 12, 17, 1, 3, 5, 8, 10, 13, 15, 18,
];

/// Computes the sorted active layer indices for `depth` layers out of `num_layers`
/// using endpoint-preserving bisection (start with `[0, num_layers - 1]`, repeatedly
/// insert the midpoint of the largest gap, breaking ties to the left).
pub fn active_layers_for_num_layers(depth: usize, num_layers: usize) -> Result<Vec<usize>> {
    if num_layers < MIN_LAYERS {
        return Err(NeedleError::InvalidModelFormat(format!(
            "model has {num_layers} layers; minimum supported is {MIN_LAYERS}"
        )));
    }
    if !(MIN_LAYERS..=num_layers).contains(&depth) {
        return Err(NeedleError::InvalidDepth {
            requested: depth,
            min: MIN_LAYERS,
            max: num_layers,
        });
    }
    if num_layers == MAX_LAYERS {
        let mut layers = NEEDLE3_LADDER_ORDER[..depth].to_vec();
        layers.sort_unstable();
        return Ok(layers);
    }

    let mut selected = Vec::with_capacity(depth);
    selected.push(0);
    selected.push(num_layers - 1);
    while selected.len() < depth {
        let mut best_pos = 0usize;
        let mut best_gap = 0usize;
        for i in 0..selected.len() - 1 {
            let gap = selected[i + 1] - selected[i];
            if gap > best_gap {
                best_gap = gap;
                best_pos = i;
            }
        }
        let mid = selected[best_pos] + best_gap / 2;
        selected.insert(best_pos + 1, mid);
    }
    Ok(selected)
}

/// Returns the sorted active layer indices for the full 20-layer Needle 3 intelligence ladder
/// (`depth` in `2..=20`).
pub fn active_layers(depth: usize) -> Result<Vec<usize>> {
    active_layers_for_num_layers(depth, MAX_LAYERS)
}

/// Loaded Cactus Needle 3 model backed by a zero-copy memory-mapped `.cact` archive.
///
/// Safe to share across threads (`Send + Sync`); all mutable inference state lives in
/// [`crate::kv_cache::KvCache`] and [`crate::decoder::DecoderWorkspace`].
#[derive(Debug)]
pub struct NeedleModel {
    archive: CactArchive,
    tokenizer: NeedleTokenizer,
    out_vocab: usize,
    global_mask: u64,
    /// Lookup from layer index `0..num_layers` to index in `archive.engrams` (if any).
    engram_by_layer: Vec<Option<usize>>,
    /// Per-layer fused `[q_proj, k_proj, v_proj, gate_proj]` (`[1568, 768]` for Needle 3).
    fused_qkvg_projs: Vec<QMat>,
    /// Per-engram-site fused `[key_proj, value_proj]` (`[1536, 768]` for Needle 3).
    fused_engram_kv_projs: Vec<QMat>,
    /// Per-layer fused `[phi_pre[l], phi_post[l], phi_res[l]]` (`[24, 3072]` for Needle 3).
    fused_mhc_projs: Vec<QMat>,
}

impl NeedleModel {
    /// Memory-maps, parses, and validates a Needle 3 `.cact` model file from disk.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Self> {
        let archive = CactArchive::from_file(path)?;
        Self::from_archive(archive)
    }

    /// Validates an already-parsed [`CactArchive`] as a Needle 3 text/tool model.
    pub fn from_archive(archive: CactArchive) -> Result<Self> {
        validate_needle_archive(&archive)?;
        let tokenizer = NeedleTokenizer::from_cact(archive.tokenizer.clone())?;
        let h = &archive.header;
        let out_vocab = if h.out_vocab == 0 {
            h.vocab
        } else {
            h.out_vocab
        };
        let global_mask = (u64::from(h.global_mask_hi) << 32) | u64::from(h.global_mask_lo);

        let mut engram_by_layer = vec![None; h.num_layers];
        for (site_idx, site) in archive.engrams.iter().enumerate() {
            engram_by_layer[site.layer] = Some(site_idx);
        }

        let mmap = archive.raw_bytes();
        let mut fused_qkvg_projs = Vec::with_capacity(h.num_layers);
        for blk in &archive.decoder_blocks {
            fused_qkvg_projs.push(QMat::concat_rows(
                mmap,
                &[&blk.q_proj, &blk.k_proj, &blk.v_proj, &blk.gate_proj],
            )?);
        }

        let mut fused_engram_kv_projs = Vec::with_capacity(archive.engrams.len());
        for site in &archive.engrams {
            fused_engram_kv_projs.push(QMat::concat_rows(
                mmap,
                &[&site.key_proj, &site.value_proj],
            )?);
        }

        let lanes = h.mhc_lanes;
        let mhc = &archive.decoder_mhc;
        let mut fused_mhc_projs = Vec::with_capacity(h.num_layers);
        for l in 0..h.num_layers {
            fused_mhc_projs.push(QMat::concat_row_slices(
                mmap,
                &[
                    (&mhc.phi_pre, l * lanes, lanes),
                    (&mhc.phi_post, l * lanes, lanes),
                    (&mhc.phi_res, l * lanes * lanes, lanes * lanes),
                ],
            )?);
        }

        Ok(Self {
            archive,
            tokenizer,
            out_vocab,
            global_mask,
            engram_by_layer,
            fused_qkvg_projs,
            fused_engram_kv_projs,
            fused_mhc_projs,
        })
    }

    /// Returns the underlying parsed `.cact` archive.
    #[inline]
    #[must_use]
    pub const fn archive(&self) -> &CactArchive {
        &self.archive
    }

    /// Returns the parsed `.cact` header.
    #[inline]
    #[must_use]
    pub const fn header(&self) -> &CactHeader {
        &self.archive.header
    }

    /// Returns the raw zero-copy memory-mapped bytes of the `.cact` file.
    #[inline]
    #[must_use]
    pub fn raw_bytes(&self) -> &[u8] {
        self.archive.raw_bytes()
    }

    /// Returns the loaded probe heads (`confidence_head`, etc.), if present in the archive.
    #[inline]
    #[must_use]
    pub fn probe_heads(&self) -> Option<&ProbeHeads> {
        match &self.archive.payload {
            ModelPayload::Heads(heads) => Some(heads),
            ModelPayload::Headless | ModelPayload::Audio(_) => None,
        }
    }

    /// Returns the raw `cact-core` embedded `SentencePiece` BPE tokenizer.
    #[inline]
    #[must_use]
    pub const fn raw_tokenizer(&self) -> &Tokenizer {
        &self.archive.tokenizer
    }

    /// Returns the output vocabulary size (`out_vocab`, defaulting to `vocab` when 0).
    #[inline]
    #[must_use]
    pub const fn out_vocab(&self) -> usize {
        self.out_vocab
    }

    /// Returns the 64-bit global-attention layer bitmask.
    #[inline]
    #[must_use]
    pub const fn global_mask(&self) -> u64 {
        self.global_mask
    }

    /// Returns `true` if `layer` uses full causal global attention rather than sliding-window attention.
    #[inline]
    #[must_use]
    pub const fn is_global_layer(&self, layer: usize) -> bool {
        layer < 64 && ((self.global_mask >> layer) & 1) != 0
    }

    /// Returns the engram site index in `archive().engrams` for `layer`, if `layer` is an engram site.
    #[inline]
    #[must_use]
    pub fn engram_site_for_layer(&self, layer: usize) -> Option<usize> {
        self.engram_by_layer.get(layer).copied().flatten()
    }

    /// Returns the fused `[q_proj, k_proj, v_proj, gate_proj]` weight matrix for `layer`.
    #[inline]
    #[must_use]
    pub fn fused_qkvg_proj(&self, layer: usize) -> &QMat {
        &self.fused_qkvg_projs[layer]
    }

    /// Returns the fused `[key_proj, value_proj]` weight matrix for engram site `site_idx`.
    #[inline]
    #[must_use]
    pub fn fused_engram_kv_proj(&self, site_idx: usize) -> &QMat {
        &self.fused_engram_kv_projs[site_idx]
    }

    /// Returns the fused `[phi_pre, phi_post, phi_res]` (`[24, 3072]`) weight matrix for `layer`.
    #[inline]
    #[must_use]
    pub fn fused_mhc_proj(&self, layer: usize) -> &QMat {
        &self.fused_mhc_projs[layer]
    }

    /// Returns the sorted active layer indices for the requested ladder `depth` (`2..=num_layers`).
    pub fn active_layers(&self, depth: usize) -> Result<Vec<usize>> {
        active_layers_for_num_layers(depth, self.archive.header.num_layers)
    }

    /// Allocates a new hybrid int8 [`crate::kv_cache::KvCache`] sized for this model's `max_seq_len`.
    #[must_use]
    pub fn new_kv_cache(&self) -> crate::kv_cache::KvCache {
        crate::kv_cache::KvCache::new(self, self.archive.header.max_seq_len)
    }

    /// Allocates a new hybrid int8 [`crate::kv_cache::KvCache`] with a custom `max_seq_len` cap
    /// (clamped to `header.max_seq_len`).
    #[must_use]
    pub fn new_kv_cache_with_max_seq(&self, max_seq_len: usize) -> crate::kv_cache::KvCache {
        let clamped = max_seq_len.min(self.archive.header.max_seq_len);
        crate::kv_cache::KvCache::new(self, clamped)
    }

    /// Allocates a new reusable [`crate::decoder::DecoderWorkspace`] sized for this model.
    #[must_use]
    pub fn new_workspace(&self) -> crate::decoder::DecoderWorkspace {
        let mut ws = crate::decoder::DecoderWorkspace::default();
        ws.ensure_sized(self);
        ws
    }

    /// Returns the validated [`NeedleTokenizer`] for this model.
    #[inline]
    #[must_use]
    pub const fn tokenizer(&self) -> &NeedleTokenizer {
        &self.tokenizer
    }

    /// Runs a full prompt forward pass at ladder `depth` (`2..=num_layers`) and returns a copy of
    /// the final-position `out_vocab`-way logits (`[8192]`).
    pub fn forward_logits(
        &self,
        tokens: &[u32],
        depth: usize,
        ws: &mut crate::decoder::DecoderWorkspace,
    ) -> Result<Vec<f32>> {
        let layers = self.active_layers(depth)?;
        let mut cache = self.new_kv_cache_with_max_seq(tokens.len().max(1));
        let logits = crate::decoder::prefill(self, &layers, &mut cache, tokens, ws)?;
        Ok(logits.to_vec())
    }

    /// Runs greedy autoregressive generation from `prompt_tokens` using a fresh KV cache.
    pub fn generate_greedy(
        &self,
        prompt_tokens: &[u32],
        opts: &crate::decoder::GenerateOptions,
        ws: &mut crate::decoder::DecoderWorkspace,
    ) -> Result<crate::decoder::GenerateOutput> {
        let max_seq = prompt_tokens
            .len()
            .saturating_add(opts.max_new_tokens)
            .saturating_add(1)
            .min(self.archive.header.max_seq_len);
        let mut cache = self.new_kv_cache_with_max_seq(max_seq);
        crate::decoder::generate_greedy(self, prompt_tokens, opts, &mut cache, ws)
    }
}

#[allow(clippy::too_many_lines)]
fn validate_needle_archive(archive: &CactArchive) -> Result<()> {
    if matches!(archive.payload, ModelPayload::Audio(_)) {
        return Err(NeedleError::InvalidModelFormat(
            "expected Needle text/tool .cact archive, got speech/audio archive (audio.manifest)"
                .into(),
        ));
    }

    let h = &archive.header;
    if h.d_model != NEEDLE3_D_MODEL {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported d_model {} (expected {NEEDLE3_D_MODEL})",
            h.d_model
        )));
    }
    if h.num_heads != NEEDLE3_NUM_HEADS {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported num_heads {} (expected {NEEDLE3_NUM_HEADS})",
            h.num_heads
        )));
    }
    if h.num_kv_heads != NEEDLE3_NUM_KV_HEADS {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported num_kv_heads {} (expected {NEEDLE3_NUM_KV_HEADS})",
            h.num_kv_heads
        )));
    }
    if h.qk_head_dim != NEEDLE3_QK_HEAD_DIM {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported qk_head_dim {} (expected {NEEDLE3_QK_HEAD_DIM})",
            h.qk_head_dim
        )));
    }
    if h.v_head_dim != NEEDLE3_V_HEAD_DIM {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported v_head_dim {} (expected {NEEDLE3_V_HEAD_DIM})",
            h.v_head_dim
        )));
    }
    if h.hada_n != NEEDLE3_HADA_N {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported hada_n {} (expected {NEEDLE3_HADA_N})",
            h.hada_n
        )));
    }
    if h.mhc_lanes != NEEDLE3_MHC_LANES {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported mhc_lanes {} (expected {NEEDLE3_MHC_LANES})",
            h.mhc_lanes
        )));
    }
    if !(MIN_LAYERS..=MAX_LAYERS).contains(&h.num_layers) {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported num_layers {} (expected {MIN_LAYERS}..={MAX_LAYERS})",
            h.num_layers
        )));
    }
    if h.kv_bits != 8 {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported kv_bits {} (expected 8)",
            h.kv_bits
        )));
    }
    if h.vocab != NEEDLE3_VOCAB_SIZE {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unsupported vocab {} (expected {NEEDLE3_VOCAB_SIZE})",
            h.vocab
        )));
    }
    if h.out_vocab != 0 && h.out_vocab > h.vocab {
        return Err(NeedleError::InvalidModelFormat(format!(
            "out_vocab {} exceeds vocab {}",
            h.out_vocab, h.vocab
        )));
    }
    if h.max_seq_len == 0 {
        return Err(NeedleError::InvalidModelFormat(
            "max_seq_len must be > 0".into(),
        ));
    }
    if archive.embedding.rows != h.vocab
        || archive.embedding.cols != h.d_model
        || archive.embedding.bits != 4
    {
        return Err(NeedleError::InvalidModelFormat(format!(
            "unexpected embedding descriptor: CQ{} [{}, {}] (expected CQ4 [{}, {}])",
            archive.embedding.bits,
            archive.embedding.rows,
            archive.embedding.cols,
            h.vocab,
            h.d_model
        )));
    }
    if h.num_engram_sites > 0 {
        if h.num_engram_orders == 0 || h.num_engram_tables % h.num_engram_orders != 0 {
            return Err(NeedleError::InvalidModelFormat(format!(
                "invalid engram table/order config: tables={}, orders={}",
                h.num_engram_tables, h.num_engram_orders
            )));
        }
        if h.num_engram_tables * h.engram_sub_dim != h.d_model {
            return Err(NeedleError::InvalidModelFormat(format!(
                "engram concat dim {} != d_model {}",
                h.num_engram_tables * h.engram_sub_dim,
                h.d_model
            )));
        }
        let mut seen = vec![false; h.num_layers];
        for site in &archive.engrams {
            if site.layer >= h.num_layers {
                return Err(NeedleError::InvalidModelFormat(format!(
                    "engram site layer {} out of range 0..{}",
                    site.layer, h.num_layers
                )));
            }
            if seen[site.layer] {
                return Err(NeedleError::InvalidModelFormat(format!(
                    "duplicate engram site at layer {}",
                    site.layer
                )));
            }
            seen[site.layer] = true;
        }
    }

    Ok(())
}

const _: () = {
    const fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<NeedleModel>();
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ladder_order_matches_bisection_algorithm() {
        let mut selected = vec![0usize, MAX_LAYERS - 1];
        let mut order = vec![0usize, MAX_LAYERS - 1];
        while selected.len() < MAX_LAYERS {
            let mut best_pos = 0usize;
            let mut best_gap = 0usize;
            for i in 0..selected.len() - 1 {
                let gap = selected[i + 1] - selected[i];
                if gap > best_gap {
                    best_gap = gap;
                    best_pos = i;
                }
            }
            let mid = selected[best_pos] + best_gap / 2;
            selected.insert(best_pos + 1, mid);
            order.push(mid);
        }
        assert_eq!(order, NEEDLE3_LADDER_ORDER);
    }

    #[test]
    fn active_layers_matches_spec_table() {
        assert_eq!(active_layers(2).unwrap(), vec![0, 19]);
        assert_eq!(active_layers(4).unwrap(), vec![0, 9, 14, 19]);
        assert_eq!(active_layers(8).unwrap(), vec![0, 4, 6, 9, 11, 14, 16, 19]);
        assert_eq!(
            active_layers(12).unwrap(),
            vec![0, 2, 4, 6, 7, 9, 11, 12, 14, 16, 17, 19]
        );
        assert_eq!(
            active_layers(16).unwrap(),
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11, 12, 14, 16, 17, 19]
        );
        assert_eq!(active_layers(20).unwrap(), (0..20).collect::<Vec<_>>());
    }

    #[test]
    fn active_layers_rejects_out_of_range_depth() {
        assert!(active_layers(0).is_err());
        assert!(active_layers(1).is_err());
        assert!(active_layers(21).is_err());
    }

    #[test]
    fn global_mask_constant_matches_layers_4_9_14_19() {
        let mask = u64::from(NEEDLE3_GLOBAL_MASK_LO);
        let globals: Vec<usize> = (0..20).filter(|&l| ((mask >> l) & 1) != 0).collect();
        assert_eq!(globals, vec![4, 9, 14, 19]);
    }
}
