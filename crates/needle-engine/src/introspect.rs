//! Read-only `.cact` binary archive introspection for Cactus Needle 3 models.
//!
//! Exposes the 196-byte header layout, 28 Lloyd-Max unit-sphere centroids (`CQ2`/`CQ3`/`CQ4`),
//! tensor directory storage breakdown by architectural category, active intelligence-ladder
//! layer & Engram site mappings, and exact byte savings from cold/unpaged skipped blocks in
//! `mmap` at any ladder `depth` (`2..=num_layers`).

use cact_core::cact::ModelPayload;
use serde::Serialize;

use crate::Result;
use crate::model::{MAX_LAYERS, NEEDLE3_LADDER_ORDER, NeedleModel, active_layers_for_num_layers};

/// Fixed `.cact` header size in bytes (`49 × 4`).
const CACT_HEADER_BYTES: usize = 196;

/// Fixed `.cact` tensor directory entry size in bytes.
const CACT_DIR_ENTRY_BYTES: usize = 44;

/// Number of tensors per decoder block (14 attention/norm tensors + 13 Monarch Hadamard MLP tensors).
const DECODER_BLOCK_TENSORS: usize = 27;

/// Number of attention & norm tensors at the start of each decoder block.
const DECODER_ATTN_TENSORS: usize = 14;

/// Number of `mHC` 4-lane routing tensors for the decoder stack.
const DECODER_MHC_TENSORS: usize = 9;

/// Number of shared Monarch Hadamard permutation tensors (`hada_p1`, `hada_p2`).
const SHARED_HADA_PERM_TENSORS: usize = 2;

/// Number of tensors per Engram site (`tables`, `key_proj`, `value_proj`, `taps`).
const ENGRAM_SITE_TENSORS: usize = 4;

/// Single field in the 196-byte `.cact` binary header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct CactHeaderField {
    /// Starting 32-bit word index (`0..49`).
    pub word: usize,
    /// Byte offset from start of the `.cact` file (`0..196`).
    pub offset: usize,
    /// Byte width of this header field (`4`, `16`, or `64`).
    pub size_bytes: usize,
    /// Canonical header field name.
    pub name: &'static str,
    /// Binary storage type (`"u32"`, `"f32"`, `"u32[4]"`, `"u32[16]"`).
    pub field_type: &'static str,
    /// Human-readable formatted field value.
    pub value: String,
    /// Concise architectural meaning of the field.
    pub notes: &'static str,
}

/// The 28-float Lloyd-Max unit-sphere quantization codebooks stored immediately after the header.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct LloydMaxCodebooks {
    /// 2-bit quantization centroids (4 levels).
    pub cq2: [f32; 4],
    /// 3-bit quantization centroids (8 levels).
    pub cq3: [f32; 8],
    /// 4-bit quantization centroids (16 levels).
    pub cq4: [f32; 16],
}

/// Tensor directory storage summary for one architectural category.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct TensorCategoryBreakdown {
    /// Stable machine identifier (e.g. `"embedding"`, `"engram_tables"`).
    pub id: &'static str,
    /// Human-readable display label.
    pub name: &'static str,
    /// Number of directory entries in this category.
    pub count: usize,
    /// Total serialized payload bytes in the `.cact` file.
    pub bytes: usize,
    /// Share of the full `.cact` file size (`0.0..=100.0`).
    pub share_pct: f32,
    /// Concise quantization/dtype note (e.g. `"CQ4"`, `"CQ2 + FP16"`, `"RAW"`).
    pub quant_note: &'static str,
}

/// Per-layer storage and execution status at a specific intelligence-ladder depth.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct LayerStorageInfo {
    /// Decoder layer index (`0..num_layers`).
    pub layer: usize,
    /// Whether this layer executes at the inspected `depth`.
    pub active: bool,
    /// Whether this layer uses full causal global attention rather than the sliding window.
    pub is_global_attention: bool,
    /// Whether this layer hosts a bigram/trigram Engram injection site.
    pub has_engram: bool,
    /// Total serialized bytes for this layer's 27 decoder block tensors (attention + Hadamard MLP).
    pub block_bytes: usize,
    /// Total serialized bytes for this layer's 4 Engram tensors (`0` if not an Engram site).
    pub engram_bytes: usize,
}

/// Architectural and depth-dependent storage summary for a Needle 3 `.cact` model.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NeedleArchitectureSummary {
    /// Model hidden dimension (`768`).
    pub d_model: usize,
    /// Query attention head count (`12`).
    pub num_heads: usize,
    /// Key/Value GQA head count (`2`).
    pub num_kv_heads: usize,
    /// Q/K head dimension (`48`).
    pub qk_head_dim: usize,
    /// V head dimension (`64`).
    pub v_head_dim: usize,
    /// Input vocabulary size (`8192`).
    pub vocab_size: usize,
    /// Output LM-head vocabulary size (`8192`).
    pub out_vocab: usize,
    /// Maximum context length (`max_seq_len`).
    pub max_seq_len: usize,
    /// Total master decoder layers (`20`).
    pub num_layers: usize,
    /// Requested ladder depth (`2..=num_layers`).
    pub active_depth: usize,
    /// Sorted active layer indices selected for `active_depth`.
    pub active_layers: Vec<usize>,
    /// Endpoint-preserving bisection ladder priority order (`NEEDLE3_LADDER_ORDER`).
    pub ladder_order: Vec<usize>,
    /// Multi-lane residual (`mHC`) stream lane count (`4`).
    pub mhc_lanes: usize,
    /// Monarch Hadamard MLP internal width (`1024`).
    pub hada_n: usize,
    /// Symmetric KV cache quantization bits (`8`).
    pub kv_bits: usize,
    /// Local attention sliding window length (`1024`).
    pub sliding_window: usize,
    /// Layer indices using full causal global attention (`[4, 9, 14, 19]`).
    pub global_attention_layers: Vec<usize>,
    /// All Engram layer indices present in the archive (`[3, 7, 11, 15, 19]`).
    pub engram_sites: Vec<usize>,
    /// Subset of `engram_sites` that are active at `active_depth`.
    pub active_engram_sites: Vec<usize>,
    /// Active Engram n-gram orders (`[2, 3]`).
    pub engram_orders: Vec<usize>,
    /// Hash slots per Engram table.
    pub engram_slots: usize,
    /// Sub-dimension per Engram table.
    pub engram_sub_dim: usize,
    /// Total Engram tables per site.
    pub num_engram_tables: usize,
    /// `RoPE` base frequency (`theta`).
    pub rope_theta: f32,
    /// Whether the archive includes a `confidence_head` probe.
    pub has_confidence_head: bool,
    /// Exact serialized bytes of skipped decoder blocks at `active_depth`.
    pub skipped_block_bytes: usize,
    /// Exact serialized bytes of skipped Engram site tables/projections at `active_depth`.
    pub skipped_engram_bytes: usize,
    /// Exact total cold/unpaged bytes skipped in `mmap` (`skipped_block_bytes + skipped_engram_bytes`).
    pub unpaged_bytes_saved: usize,
    /// Remaining active file bytes (`file_bytes - unpaged_bytes_saved`).
    pub active_bytes: usize,
}

/// Complete read-only `.cact` binary introspection report for a loaded [`NeedleModel`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct NeedleModelIntrospection {
    /// Model family identifier (`"needle3"`).
    pub model_kind: &'static str,
    /// Total `.cact` file size in bytes.
    pub file_bytes: usize,
    /// Magic tag formatted as 8-digit uppercase hex (e.g. `"0x05E12A84"`).
    pub magic_tag_hex: String,
    /// Total positional tensor entries declared in the header (`581` for full Needle 3).
    pub num_tensors: usize,
    /// Float32 Lloyd-Max codebook length (`28`).
    pub codebook_len: usize,
    /// The 28 Lloyd-Max unit-sphere centroids split into `cq2`, `cq3`, `cq4`.
    pub codebooks: LloydMaxCodebooks,
    /// Complete 196-byte header breakdown with byte offsets, types, values, and meanings.
    pub header_fields: Vec<CactHeaderField>,
    /// Tensor directory storage breakdown by architectural category.
    pub categories: Vec<TensorCategoryBreakdown>,
    /// Architectural parameters, active ladder/engram mapping, and cold `mmap` byte savings.
    pub architecture: NeedleArchitectureSummary,
    /// Per-layer storage breakdown (`0..num_layers`) annotated with active/global/engram flags.
    pub layers: Vec<LayerStorageInfo>,
}

/// Lightweight `(bytes)` lookup read directly from the raw `.cact` directory in `mmap`.
fn read_directory_nbytes(raw: &[u8], codebook_len: usize, num_tensors: usize) -> Vec<usize> {
    let dir_start = CACT_HEADER_BYTES + codebook_len * 4;
    let mut out = Vec::with_capacity(num_tensors);
    for i in 0..num_tensors {
        let off = dir_start + i * CACT_DIR_ENTRY_BYTES;
        if off + CACT_DIR_ENTRY_BYTES <= raw.len() {
            let nbytes = u64::from_le_bytes([
                raw[off + 28],
                raw[off + 29],
                raw[off + 30],
                raw[off + 31],
                raw[off + 32],
                raw[off + 33],
                raw[off + 34],
                raw[off + 35],
            ]);
            out.push(usize::try_from(nbytes).unwrap_or(usize::MAX));
        } else {
            out.push(0);
        }
    }
    out
}

fn sum_slice(nbytes: &[usize], start: usize, count: usize) -> usize {
    let end = start.saturating_add(count).min(nbytes.len());
    if start >= end {
        return 0;
    }
    nbytes[start..end].iter().sum()
}

fn pct(part: usize, total: usize) -> f32 {
    if total == 0 {
        0.0
    } else {
        #[allow(clippy::cast_precision_loss)]
        {
            (part as f64 / total as f64 * 100.0) as f32
        }
    }
}

impl NeedleModel {
    /// Returns the sorted layer indices that use full causal global attention (`[4, 9, 14, 19]`).
    #[must_use]
    pub fn global_attention_layers(&self) -> Vec<usize> {
        (0..self.header().num_layers)
            .filter(|&l| self.is_global_layer(l))
            .collect()
    }

    /// Returns all Engram layer indices present in this model (`[3, 7, 11, 15, 19]`).
    #[must_use]
    pub fn engram_sites(&self) -> Vec<usize> {
        self.archive().engrams.iter().map(|s| s.layer).collect()
    }

    /// Returns the subset of Engram layer indices active at intelligence-ladder `depth`.
    pub fn active_engram_sites(&self, depth: usize) -> Result<Vec<usize>> {
        let active = self.active_layers(depth)?;
        Ok(self
            .archive()
            .engrams
            .iter()
            .map(|s| s.layer)
            .filter(|layer| active.binary_search(layer).is_ok())
            .collect())
    }

    /// Computes `(skipped_block_bytes, skipped_engram_bytes)` for layers inactive at `depth`.
    pub fn skipped_mmap_bytes(&self, depth: usize) -> Result<(usize, usize)> {
        let h = self.header();
        let active = self.active_layers(depth)?;
        let nbytes = read_directory_nbytes(self.raw_bytes(), h.codebook_len, h.num_tensors);

        let mut skipped_block_bytes = 0usize;
        for layer in 0..h.num_layers {
            if active.binary_search(&layer).is_err() {
                let base = 1 + DECODER_BLOCK_TENSORS * layer;
                skipped_block_bytes += sum_slice(&nbytes, base, DECODER_BLOCK_TENSORS);
            }
        }

        let eng_base = 1
            + DECODER_BLOCK_TENSORS * h.num_layers
            + DECODER_MHC_TENSORS
            + SHARED_HADA_PERM_TENSORS;
        let mut skipped_engram_bytes = 0usize;
        for (site_idx, site) in self.archive().engrams.iter().enumerate() {
            if active.binary_search(&site.layer).is_err() {
                let base = eng_base + ENGRAM_SITE_TENSORS * site_idx;
                skipped_engram_bytes += sum_slice(&nbytes, base, ENGRAM_SITE_TENSORS);
            }
        }

        Ok((skipped_block_bytes, skipped_engram_bytes))
    }

    /// Returns the exact total serialized bytes of skipped decoder blocks and skipped Engram
    /// tables that remain cold/unpaged in `mmap` at ladder `depth`.
    pub fn unpaged_bytes_saved(&self, depth: usize) -> Result<usize> {
        let (blocks, engrams) = self.skipped_mmap_bytes(depth)?;
        Ok(blocks + engrams)
    }

    /// Builds a complete read-only `.cact` introspection report for ladder `depth`.
    #[allow(clippy::too_many_lines)]
    pub fn introspect(&self, depth: usize) -> Result<NeedleModelIntrospection> {
        let h = self.header();
        let raw = self.raw_bytes();
        let file_bytes = raw.len();
        let active_layers = self.active_layers(depth)?;
        let global_attention_layers = self.global_attention_layers();
        let engram_sites = self.engram_sites();
        let active_engram_sites: Vec<usize> = engram_sites
            .iter()
            .copied()
            .filter(|layer| active_layers.binary_search(layer).is_ok())
            .collect();
        let engram_orders = h.engram_orders[..h.num_engram_orders].to_vec();

        let nbytes = read_directory_nbytes(raw, h.codebook_len, h.num_tensors);

        let emb_bytes = sum_slice(&nbytes, 0, 1);

        let mut attn_block_bytes = 0usize;
        let mut hada_mlp_bytes = 0usize;
        let mut per_layer_block_bytes = Vec::with_capacity(h.num_layers);
        for l in 0..h.num_layers {
            let base = 1 + DECODER_BLOCK_TENSORS * l;
            let attn = sum_slice(&nbytes, base, DECODER_ATTN_TENSORS);
            let hada = sum_slice(
                &nbytes,
                base + DECODER_ATTN_TENSORS,
                DECODER_BLOCK_TENSORS - DECODER_ATTN_TENSORS,
            );
            attn_block_bytes += attn;
            hada_mlp_bytes += hada;
            per_layer_block_bytes.push(attn + hada);
        }

        let mhc_base = 1 + DECODER_BLOCK_TENSORS * h.num_layers;
        let mhc_bytes = sum_slice(&nbytes, mhc_base, DECODER_MHC_TENSORS);

        let perm_base = mhc_base + DECODER_MHC_TENSORS;
        let hada_perm_bytes = sum_slice(&nbytes, perm_base, SHARED_HADA_PERM_TENSORS);
        let hada_total_bytes = hada_mlp_bytes + hada_perm_bytes;
        let hada_total_count = h.num_layers * (DECODER_BLOCK_TENSORS - DECODER_ATTN_TENSORS)
            + SHARED_HADA_PERM_TENSORS;

        let eng_base = perm_base + SHARED_HADA_PERM_TENSORS;
        let engram_count = h.num_engram_sites * ENGRAM_SITE_TENSORS;
        let mut engram_total_bytes = 0usize;
        let mut per_layer_engram_bytes = vec![0usize; h.num_layers];
        for (site_idx, site) in self.archive().engrams.iter().enumerate() {
            let base = eng_base + ENGRAM_SITE_TENSORS * site_idx;
            let b = sum_slice(&nbytes, base, ENGRAM_SITE_TENSORS);
            engram_total_bytes += b;
            if site.layer < per_layer_engram_bytes.len() {
                per_layer_engram_bytes[site.layer] = b;
            }
        }

        let final_norm_idx = eng_base + engram_count;
        let final_norm_bytes = sum_slice(&nbytes, final_norm_idx, 1);

        let tok_idx = h.num_tensors.saturating_sub(1);
        let heads_start = final_norm_idx + 1;
        let heads_count = tok_idx.saturating_sub(heads_start);
        let heads_bytes = sum_slice(&nbytes, heads_start, heads_count);

        let tok_bytes = sum_slice(&nbytes, tok_idx, 1);

        let mut layers = Vec::with_capacity(h.num_layers);
        let mut skipped_block_bytes = 0usize;
        let mut skipped_engram_bytes = 0usize;
        for l in 0..h.num_layers {
            let active = active_layers.binary_search(&l).is_ok();
            let block_bytes = per_layer_block_bytes[l];
            let engram_bytes = per_layer_engram_bytes[l];
            if !active {
                skipped_block_bytes += block_bytes;
                skipped_engram_bytes += engram_bytes;
            }
            layers.push(LayerStorageInfo {
                layer: l,
                active,
                is_global_attention: self.is_global_layer(l),
                has_engram: self.engram_site_for_layer(l).is_some(),
                block_bytes,
                engram_bytes,
            });
        }
        let unpaged_bytes_saved = skipped_block_bytes + skipped_engram_bytes;
        let active_bytes = file_bytes.saturating_sub(unpaged_bytes_saved);

        let mut categories = vec![
            TensorCategoryBreakdown {
                id: "engram_tables",
                name: "Engram N-Gram Tables & Gates",
                count: engram_count,
                bytes: engram_total_bytes,
                share_pct: pct(engram_total_bytes, file_bytes),
                quant_note: "CQ2/CQ4 + FP16",
            },
            TensorCategoryBreakdown {
                id: "decoder_blocks",
                name: "Decoder Attention Blocks",
                count: h.num_layers * DECODER_ATTN_TENSORS,
                bytes: attn_block_bytes,
                share_pct: pct(attn_block_bytes, file_bytes),
                quant_note: "CQ2 + FP16 norms/taps",
            },
            TensorCategoryBreakdown {
                id: "embedding",
                name: "Tied Token Embedding & LM Head",
                count: 1,
                bytes: emb_bytes,
                share_pct: pct(emb_bytes, file_bytes),
                quant_note: "CQ4",
            },
            TensorCategoryBreakdown {
                id: "hadamard_projections",
                name: "Monarch Hadamard MLP Projections",
                count: hada_total_count,
                bytes: hada_total_bytes,
                share_pct: pct(hada_total_bytes, file_bytes),
                quant_note: "FP16 + FP32 perms",
            },
            TensorCategoryBreakdown {
                id: "mhc_routing",
                name: "mHC 4-Lane Residual Routing",
                count: DECODER_MHC_TENSORS,
                bytes: mhc_bytes,
                share_pct: pct(mhc_bytes, file_bytes),
                quant_note: "CQ2 + FP16",
            },
            TensorCategoryBreakdown {
                id: "tokenizer",
                name: "SentencePiece BPE Tokenizer",
                count: 1,
                bytes: tok_bytes,
                share_pct: pct(tok_bytes, file_bytes),
                quant_note: "RAW",
            },
            TensorCategoryBreakdown {
                id: "final_norm",
                name: "Final RMSNorm",
                count: 1,
                bytes: final_norm_bytes,
                share_pct: pct(final_norm_bytes, file_bytes),
                quant_note: "FP16",
            },
        ];
        if heads_count > 0 {
            categories.push(TensorCategoryBreakdown {
                id: "confidence_head",
                name: "Confidence Probe Head",
                count: heads_count,
                bytes: heads_bytes,
                share_pct: pct(heads_bytes, file_bytes),
                quant_note: "CQ + FP16",
            });
        }

        let ladder_order = if h.num_layers == MAX_LAYERS {
            NEEDLE3_LADDER_ORDER.to_vec()
        } else {
            let mut order = Vec::with_capacity(h.num_layers);
            let mut prev = Vec::new();
            for d in 2..=h.num_layers {
                let cur = active_layers_for_num_layers(d, h.num_layers)?;
                if prev.is_empty() {
                    order.extend_from_slice(&cur);
                } else {
                    for &l in &cur {
                        if !prev.contains(&l) {
                            order.push(l);
                        }
                    }
                }
                prev = cur;
            }
            order
        };

        let has_confidence_head = matches!(
            &self.archive().payload,
            ModelPayload::Heads(heads) if heads.confidence.is_some()
        );

        let cb = &self.archive().codebooks;
        let codebooks = LloydMaxCodebooks {
            cq2: cb.cb2,
            cq3: cb.cb3,
            cq4: cb.cb4,
        };

        let header_fields = vec![
            CactHeaderField {
                word: 0,
                offset: 0,
                size_bytes: 4,
                name: "tag",
                field_type: "u32",
                value: format!("0x{:08X}", h.tag),
                notes: "Cactus .cact binary format magic tag",
            },
            CactHeaderField {
                word: 1,
                offset: 4,
                size_bytes: 4,
                name: "num_tensors",
                field_type: "u32",
                value: h.num_tensors.to_string(),
                notes: "Total positional tensor directory entries",
            },
            CactHeaderField {
                word: 2,
                offset: 8,
                size_bytes: 4,
                name: "codebook_len",
                field_type: "u32",
                value: h.codebook_len.to_string(),
                notes: "Lloyd-Max float32 centroid table length (4+8+16=28)",
            },
            CactHeaderField {
                word: 3,
                offset: 12,
                size_bytes: 4,
                name: "kv_window",
                field_type: "u32",
                value: h.kv_window.to_string(),
                notes: "Configured KV cache window size",
            },
            CactHeaderField {
                word: 4,
                offset: 16,
                size_bytes: 4,
                name: "kv_bits",
                field_type: "u32",
                value: h.kv_bits.to_string(),
                notes: "KV cache quantization width (8 = symmetric int8)",
            },
            CactHeaderField {
                word: 5,
                offset: 20,
                size_bytes: 4,
                name: "vocab",
                field_type: "u32",
                value: h.vocab.to_string(),
                notes: "Input SentencePiece BPE vocabulary size",
            },
            CactHeaderField {
                word: 6,
                offset: 24,
                size_bytes: 4,
                name: "out_vocab",
                field_type: "u32",
                value: h.out_vocab.to_string(),
                notes: "Output LM head vocabulary size (0 = tied to vocab)",
            },
            CactHeaderField {
                word: 7,
                offset: 28,
                size_bytes: 4,
                name: "d_model",
                field_type: "u32",
                value: h.d_model.to_string(),
                notes: "Transformer residual stream hidden width",
            },
            CactHeaderField {
                word: 8,
                offset: 32,
                size_bytes: 4,
                name: "num_heads",
                field_type: "u32",
                value: h.num_heads.to_string(),
                notes: "Query attention heads (6:1 GQA with num_kv_heads)",
            },
            CactHeaderField {
                word: 9,
                offset: 36,
                size_bytes: 4,
                name: "num_kv_heads",
                field_type: "u32",
                value: h.num_kv_heads.to_string(),
                notes: "Grouped-query Key/Value head count",
            },
            CactHeaderField {
                word: 10,
                offset: 40,
                size_bytes: 4,
                name: "num_layers",
                field_type: "u32",
                value: h.num_layers.to_string(),
                notes: "Total decoder blocks in master intelligence ladder",
            },
            CactHeaderField {
                word: 11,
                offset: 44,
                size_bytes: 4,
                name: "qk_head_dim",
                field_type: "u32",
                value: h.qk_head_dim.to_string(),
                notes: "Per-head Query/Key projection dimension",
            },
            CactHeaderField {
                word: 12,
                offset: 48,
                size_bytes: 4,
                name: "v_head_dim",
                field_type: "u32",
                value: h.v_head_dim.to_string(),
                notes: "Per-head Value projection dimension",
            },
            CactHeaderField {
                word: 13,
                offset: 52,
                size_bytes: 4,
                name: "max_seq_len",
                field_type: "u32",
                value: h.max_seq_len.to_string(),
                notes: "Maximum supported sequence context length",
            },
            CactHeaderField {
                word: 14,
                offset: 56,
                size_bytes: 4,
                name: "hada_n",
                field_type: "u32",
                value: h.hada_n.to_string(),
                notes: "Monarch Hadamard MLP internal transform width",
            },
            CactHeaderField {
                word: 15,
                offset: 60,
                size_bytes: 4,
                name: "mhc_lanes",
                field_type: "u32",
                value: h.mhc_lanes.to_string(),
                notes: "Multi-lane residual (mHC) stream count",
            },
            CactHeaderField {
                word: 16,
                offset: 64,
                size_bytes: 4,
                name: "sliding_window",
                field_type: "u32",
                value: h.sliding_window.to_string(),
                notes: "Local sliding-window attention horizon in tokens",
            },
            CactHeaderField {
                word: 17,
                offset: 68,
                size_bytes: 4,
                name: "global_mask_lo",
                field_type: "u32",
                value: format!("0x{:08X}", h.global_mask_lo),
                notes: "Bitmask of full global-attention layers (0..31)",
            },
            CactHeaderField {
                word: 18,
                offset: 72,
                size_bytes: 4,
                name: "global_mask_hi",
                field_type: "u32",
                value: format!("0x{:08X}", h.global_mask_hi),
                notes: "Bitmask of full global-attention layers (32..63)",
            },
            CactHeaderField {
                word: 19,
                offset: 76,
                size_bytes: 4,
                name: "qkv_conv_taps",
                field_type: "u32",
                value: h.qkv_conv_taps.to_string(),
                notes: "Causal depthwise Q/K/V short convolution tap width",
            },
            CactHeaderField {
                word: 20,
                offset: 80,
                size_bytes: 4,
                name: "engram_slots",
                field_type: "u32",
                value: h.engram_slots.to_string(),
                notes: "Hash table slot count per Engram memory table",
            },
            CactHeaderField {
                word: 21,
                offset: 84,
                size_bytes: 4,
                name: "engram_sub_dim",
                field_type: "u32",
                value: h.engram_sub_dim.to_string(),
                notes: "Output slice width per Engram hash table",
            },
            CactHeaderField {
                word: 22,
                offset: 88,
                size_bytes: 4,
                name: "num_engram_tables",
                field_type: "u32",
                value: h.num_engram_tables.to_string(),
                notes: "Total Engram hash tables concatenated per site",
            },
            CactHeaderField {
                word: 23,
                offset: 92,
                size_bytes: 4,
                name: "engram_conv_taps",
                field_type: "u32",
                value: h.engram_conv_taps.to_string(),
                notes: "Causal dilated convolution taps on Engram values",
            },
            CactHeaderField {
                word: 24,
                offset: 96,
                size_bytes: 4,
                name: "engram_conv_dilation",
                field_type: "u32",
                value: h.engram_conv_dilation.to_string(),
                notes: "Dilation factor for Engram causal convolution",
            },
            CactHeaderField {
                word: 25,
                offset: 100,
                size_bytes: 4,
                name: "engram_seed_heads",
                field_type: "u32",
                value: h.engram_seed_heads.to_string(),
                notes: "Independent hash seeds per n-gram order",
            },
            CactHeaderField {
                word: 26,
                offset: 104,
                size_bytes: 4,
                name: "num_engram_orders",
                field_type: "u32",
                value: h.num_engram_orders.to_string(),
                notes: "Number of active n-gram orders (bigram + trigram)",
            },
            CactHeaderField {
                word: 27,
                offset: 108,
                size_bytes: 16,
                name: "engram_orders",
                field_type: "u32[4]",
                value: format!("{engram_orders:?}"),
                notes: "N-gram orders hashed into Engram tables",
            },
            CactHeaderField {
                word: 31,
                offset: 124,
                size_bytes: 4,
                name: "num_engram_sites",
                field_type: "u32",
                value: h.num_engram_sites.to_string(),
                notes: "Count of decoder layers carrying Engram tables",
            },
            CactHeaderField {
                word: 32,
                offset: 128,
                size_bytes: 64,
                name: "engram_sites",
                field_type: "u32[16]",
                value: format!("{engram_sites:?}"),
                notes: "Decoder layer indices hosting Engram injection sites",
            },
            CactHeaderField {
                word: 48,
                offset: 192,
                size_bytes: 4,
                name: "rope_theta",
                field_type: "f32",
                value: format!("{:.1}", h.rope_theta),
                notes: "Rotary Positional Embedding (RoPE) base frequency",
            },
        ];

        Ok(NeedleModelIntrospection {
            model_kind: "needle3",
            file_bytes,
            magic_tag_hex: format!("0x{:08X}", h.tag),
            num_tensors: h.num_tensors,
            codebook_len: h.codebook_len,
            codebooks,
            header_fields,
            categories,
            architecture: NeedleArchitectureSummary {
                d_model: h.d_model,
                num_heads: h.num_heads,
                num_kv_heads: h.num_kv_heads,
                qk_head_dim: h.qk_head_dim,
                v_head_dim: h.v_head_dim,
                vocab_size: h.vocab,
                out_vocab: self.out_vocab(),
                max_seq_len: h.max_seq_len,
                num_layers: h.num_layers,
                active_depth: depth,
                active_layers,
                ladder_order,
                mhc_lanes: h.mhc_lanes,
                hada_n: h.hada_n,
                kv_bits: h.kv_bits,
                sliding_window: h.sliding_window,
                global_attention_layers,
                engram_sites,
                active_engram_sites,
                engram_orders,
                engram_slots: h.engram_slots,
                engram_sub_dim: h.engram_sub_dim,
                num_engram_tables: h.num_engram_tables,
                rope_theta: h.rope_theta,
                has_confidence_head,
                skipped_block_bytes,
                skipped_engram_bytes,
                unpaged_bytes_saved,
                active_bytes,
            },
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use std::fs;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};

    use cact_core::cact::CACT_MAGIC;
    use serde_json::json;

    use super::*;
    use crate::decoder::GenerateOptions;
    use crate::grammar::{TokenGrammarMask, ToolCallGrammar, generate_constrained_with_trace};
    use crate::model::{
        NEEDLE3_D_MODEL, NEEDLE3_ENGRAM_SITES, NEEDLE3_GLOBAL_MASK_LO, NEEDLE3_HADA_N,
        NEEDLE3_MHC_LANES, NEEDLE3_NUM_HEADS, NEEDLE3_NUM_KV_HEADS, NEEDLE3_QK_HEAD_DIM,
        NEEDLE3_V_HEAD_DIM, NEEDLE3_VOCAB_SIZE,
    };

    static SYNTH_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn push_u32(buf: &mut Vec<u8>, v: u32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_u64(buf: &mut Vec<u8>, v: u64) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn push_f32(buf: &mut Vec<u8>, v: f32) {
        buf.extend_from_slice(&v.to_le_bytes());
    }

    fn make_synthetic_tokenizer_blob() -> Vec<u8> {
        let specials = [
            ("<pad>", 2u8),
            ("</s>", 2),
            ("<s>", 2),
            ("<unk>", 1),
            ("<|im_start|>", 3),
            ("<|im_end|>", 3),
            ("<think>", 3),
            ("</think>", 3),
            ("<tools>", 3),
            ("</tools>", 3),
            ("<tool_call>", 3),
            ("</tool_call>", 3),
            ("<tool_result>", 3),
            ("</tool_result>", 3),
            ("<context>", 3),
            ("</context>", 3),
        ];
        let normals = [
            "\n",
            "[",
            "]",
            "{",
            "}",
            ":",
            ",",
            "\"",
            "name",
            "arguments",
            "set_lights",
            "on",
            "off",
            "state",
            "ok",
        ];
        let total = NEEDLE3_VOCAB_SIZE;
        let mut blob = Vec::new();
        push_u32(&mut blob, total as u32);
        push_u32(&mut blob, 0); // pad
        push_u32(&mut blob, 1); // eos
        push_u32(&mut blob, 2); // bos
        push_u32(&mut blob, 3); // unk
        blob.push(1); // add_dummy_prefix
        blob.push(0); // byte_fallback
        blob.extend_from_slice(&[0u8; 2]);

        for (surface, ptype) in specials {
            push_f32(&mut blob, 0.0);
            blob.push(ptype);
            blob.extend_from_slice(&(surface.len() as u16).to_le_bytes());
            blob.extend_from_slice(surface.as_bytes());
        }
        for &s in &normals {
            push_f32(&mut blob, -1.0);
            blob.push(0); // Normal
            blob.extend_from_slice(&(s.len() as u16).to_le_bytes());
            blob.extend_from_slice(s.as_bytes());
        }
        for id in (specials.len() + normals.len())..total {
            let s = format!("t{id}");
            push_f32(&mut blob, -5.0);
            blob.push(0);
            blob.extend_from_slice(&(s.len() as u16).to_le_bytes());
            blob.extend_from_slice(s.as_bytes());
        }
        blob
    }

    struct SynthTensor {
        dtype: u8,
        ndim: u8,
        shape: [u32; 4],
        group_size: u32,
        bits: u32,
        data: Vec<u8>,
    }

    impl SynthTensor {
        fn fp16(elems: usize) -> Self {
            Self {
                dtype: 1,
                ndim: 1,
                shape: [elems as u32, 0, 0, 0],
                group_size: 0,
                bits: 0,
                data: vec![0u8; elems * 2],
            }
        }

        fn perm(n: usize) -> Self {
            let mut data = Vec::with_capacity(n * 4);
            for i in 0..n {
                #[allow(clippy::cast_precision_loss)]
                push_f32(&mut data, i as f32);
            }
            Self {
                dtype: 2,
                ndim: 1,
                shape: [n as u32, 0, 0, 0],
                group_size: 0,
                bits: 0,
                data,
            }
        }

        fn cq(rows: usize, cols: usize, bits: usize) -> Self {
            let group_size = 64usize;
            let n_groups = cols.div_ceil(group_size);
            let in_pad = n_groups * group_size;
            let row_bytes = (in_pad * bits) / 8;
            let nbytes = rows * row_bytes + rows * n_groups * 2;
            Self {
                dtype: 3,
                ndim: 2,
                shape: [rows as u32, cols as u32, 0, 0],
                group_size: group_size as u32,
                bits: bits as u32,
                data: vec![0u8; nbytes],
            }
        }

        fn raw(data: Vec<u8>) -> Self {
            let len = data.len() as u32;
            Self {
                dtype: 4,
                ndim: 1,
                shape: [len, 0, 0, 0],
                group_size: 0,
                bits: 0,
                data,
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn write_synthetic_needle_cact() -> PathBuf {
        let num_layers = MAX_LAYERS;
        let d = NEEDLE3_D_MODEL;
        let q_dim = NEEDLE3_NUM_HEADS * NEEDLE3_QK_HEAD_DIM;
        let k_dim = NEEDLE3_NUM_KV_HEADS * NEEDLE3_QK_HEAD_DIM;
        let v_dim = NEEDLE3_NUM_KV_HEADS * NEEDLE3_V_HEAD_DIM;
        let qkv_conv_taps = 3usize;
        let hada_n = NEEDLE3_HADA_N;
        let lanes = NEEDLE3_MHC_LANES;
        let engram_slots = 8usize;
        let engram_sub_dim = 64usize;
        let num_engram_tables = 12usize; // 12 * 64 = 768 == d_model
        let engram_conv_taps = 4usize;

        let mut tensors: Vec<SynthTensor> = Vec::with_capacity(580);
        // 0: embedding [vocab, d_model] CQ4
        tensors.push(SynthTensor::cq(NEEDLE3_VOCAB_SIZE, d, 4));
        // 20 decoder blocks (27 tensors each)
        for _ in 0..num_layers {
            tensors.push(SynthTensor::fp16(d)); // norm_in
            tensors.push(SynthTensor::cq(q_dim, d, 2)); // q_proj
            tensors.push(SynthTensor::cq(k_dim, d, 2)); // k_proj
            tensors.push(SynthTensor::cq(v_dim, d, 2)); // v_proj
            tensors.push(SynthTensor::fp16(qkv_conv_taps * q_dim)); // q_taps
            tensors.push(SynthTensor::fp16(qkv_conv_taps * k_dim)); // k_taps
            tensors.push(SynthTensor::fp16(qkv_conv_taps * v_dim)); // v_taps
            tensors.push(SynthTensor::fp16(NEEDLE3_QK_HEAD_DIM)); // q_norm
            tensors.push(SynthTensor::fp16(NEEDLE3_QK_HEAD_DIM)); // k_norm
            tensors.push(SynthTensor::cq(d, d, 2)); // gate_proj
            tensors.push(SynthTensor::cq(d, d, 2)); // out_proj
            tensors.push(SynthTensor::fp16(d)); // post_norm
            tensors.push(SynthTensor::fp16(1)); // attn_gate
            tensors.push(SynthTensor::fp16(d)); // pre_hada
            // hada_mlp (13 tensors)
            for _ in 0..5 {
                tensors.push(SynthTensor::fp16(hada_n)); // d1, d2, b2, d3, d4
            }
            for _ in 0..6 {
                tensors.push(SynthTensor::fp16(32 * 32)); // w1a..w3b
            }
            tensors.push(SynthTensor::fp16(d * 8)); // cond_v
            tensors.push(SynthTensor::fp16(8 * hada_n)); // cond_u
        }
        // Decoder mHC (9 tensors)
        let stream_dim = lanes * d;
        tensors.push(SynthTensor::fp16(num_layers));
        tensors.push(SynthTensor::fp16(num_layers));
        tensors.push(SynthTensor::fp16(num_layers));
        tensors.push(SynthTensor::fp16(num_layers * lanes));
        tensors.push(SynthTensor::fp16(num_layers * lanes));
        tensors.push(SynthTensor::fp16(num_layers * lanes * lanes));
        tensors.push(SynthTensor::cq(num_layers * lanes, stream_dim, 2));
        tensors.push(SynthTensor::cq(num_layers * lanes, stream_dim, 2));
        tensors.push(SynthTensor::cq(num_layers * lanes * lanes, stream_dim, 2));
        // Shared hada_p1, hada_p2
        tensors.push(SynthTensor::perm(hada_n));
        tensors.push(SynthTensor::perm(hada_n));
        // 5 Engram sites (4 tensors each)
        for _ in NEEDLE3_ENGRAM_SITES {
            tensors.push(SynthTensor::cq(
                num_engram_tables * engram_slots,
                engram_sub_dim,
                4,
            ));
            tensors.push(SynthTensor::cq(d, d, 2));
            tensors.push(SynthTensor::cq(d, d, 2));
            tensors.push(SynthTensor::fp16(engram_conv_taps * d));
        }
        // Decoder final_norm
        tensors.push(SynthTensor::fp16(d));
        // Headless tokenizer RAW
        tensors.push(SynthTensor::raw(make_synthetic_tokenizer_blob()));

        let num_tensors = tensors.len();
        let codebook_len = 28usize;

        let mut file = Vec::new();
        // 196-byte header
        push_u32(&mut file, CACT_MAGIC);
        push_u32(&mut file, num_tensors as u32);
        push_u32(&mut file, codebook_len as u32);
        push_u32(&mut file, 1024); // kv_window
        push_u32(&mut file, 8); // kv_bits
        push_u32(&mut file, NEEDLE3_VOCAB_SIZE as u32); // vocab
        push_u32(&mut file, 0); // out_vocab
        push_u32(&mut file, d as u32); // d_model
        push_u32(&mut file, NEEDLE3_NUM_HEADS as u32);
        push_u32(&mut file, NEEDLE3_NUM_KV_HEADS as u32);
        push_u32(&mut file, num_layers as u32);
        push_u32(&mut file, NEEDLE3_QK_HEAD_DIM as u32);
        push_u32(&mut file, NEEDLE3_V_HEAD_DIM as u32);
        push_u32(&mut file, 256); // max_seq_len
        push_u32(&mut file, hada_n as u32);
        push_u32(&mut file, lanes as u32);
        push_u32(&mut file, 1024); // sliding_window
        push_u32(&mut file, NEEDLE3_GLOBAL_MASK_LO);
        push_u32(&mut file, 0); // global_mask_hi
        push_u32(&mut file, qkv_conv_taps as u32);
        push_u32(&mut file, engram_slots as u32);
        push_u32(&mut file, engram_sub_dim as u32);
        push_u32(&mut file, num_engram_tables as u32);
        push_u32(&mut file, engram_conv_taps as u32);
        push_u32(&mut file, 2); // engram_conv_dilation
        push_u32(&mut file, 6); // engram_seed_heads
        push_u32(&mut file, 2); // num_engram_orders
        for &o in &[2u32, 3, 0, 0] {
            push_u32(&mut file, o);
        }
        push_u32(&mut file, NEEDLE3_ENGRAM_SITES.len() as u32);
        for i in 0..16 {
            push_u32(
                &mut file,
                NEEDLE3_ENGRAM_SITES.get(i).copied().unwrap_or(0) as u32,
            );
        }
        push_f32(&mut file, 1_000_000.0);
        assert_eq!(file.len(), CACT_HEADER_BYTES);

        // 28 Lloyd-Max centroids
        for i in 0..codebook_len {
            #[allow(clippy::cast_precision_loss)]
            let v = -1.0 + 2.0 * (i as f32) / 27.0;
            push_f32(&mut file, v);
        }

        // Tensor directory
        let mut data_offset =
            CACT_HEADER_BYTES + codebook_len * 4 + num_tensors * CACT_DIR_ENTRY_BYTES;
        for t in &tensors {
            file.push(t.dtype);
            file.push(t.ndim);
            file.extend_from_slice(&[0u8; 2]);
            for s in t.shape {
                push_u32(&mut file, s);
            }
            push_u64(&mut file, data_offset as u64);
            push_u64(&mut file, t.data.len() as u64);
            push_u32(&mut file, t.group_size);
            push_u32(&mut file, t.bits);
            data_offset += t.data.len();
        }
        for t in &tensors {
            file.extend_from_slice(&t.data);
        }

        let seq = SYNTH_COUNTER.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quickwah_needle_introspect_{}_{seq}.cact",
            std::process::id()
        ));
        fs::write(&path, &file).expect("write synthetic needle .cact");
        path
    }

    #[test]
    #[cfg_attr(miri, ignore = "requires temp file mmap")]
    fn introspect_reports_header_codebooks_categories_and_unpaged_bytes() {
        let path = write_synthetic_needle_cact();
        let model = NeedleModel::from_file(&path).expect("load synthetic needle model");
        let _ = fs::remove_file(&path);

        let full = model.introspect(20).expect("introspect depth 20");
        assert_eq!(full.model_kind, "needle3");
        assert_eq!(full.magic_tag_hex, "0x05E12A84");
        assert_eq!(full.num_tensors, model.header().num_tensors);
        assert_eq!(full.codebook_len, 28);
        assert_eq!(
            full.architecture.global_attention_layers,
            vec![4, 9, 14, 19]
        );
        assert_eq!(full.architecture.sliding_window, 1024);
        assert_eq!(full.architecture.engram_sites, vec![3, 7, 11, 15, 19]);
        assert_eq!(
            full.architecture.active_engram_sites,
            vec![3, 7, 11, 15, 19]
        );
        assert_eq!(full.architecture.unpaged_bytes_saved, 0);
        assert_eq!(full.architecture.active_bytes, full.file_bytes);

        // Header fields cover all 196 bytes contiguously.
        let mut cursor = 0usize;
        for f in &full.header_fields {
            assert_eq!(f.offset, cursor, "gap before header field {}", f.name);
            cursor += f.size_bytes;
        }
        assert_eq!(cursor, 196);

        // Category tensor counts sum to exact header.num_tensors.
        let cat_tensors: usize = full.categories.iter().map(|c| c.count).sum();
        assert_eq!(cat_tensors, full.num_tensors);

        // At depth 8: active layers [0, 4, 6, 9, 11, 14, 16, 19], active engrams [11, 19].
        let d8 = model.introspect(8).expect("introspect depth 8");
        assert_eq!(
            d8.architecture.active_layers,
            vec![0, 4, 6, 9, 11, 14, 16, 19]
        );
        assert_eq!(d8.architecture.active_engram_sites, vec![11, 19]);
        assert!(d8.architecture.skipped_block_bytes > 0);
        assert!(d8.architecture.skipped_engram_bytes > 0);
        assert_eq!(
            d8.architecture.unpaged_bytes_saved,
            d8.architecture.skipped_block_bytes + d8.architecture.skipped_engram_bytes
        );
        assert_eq!(
            d8.architecture.active_bytes + d8.architecture.unpaged_bytes_saved,
            d8.file_bytes
        );
        assert_eq!(
            model.unpaged_bytes_saved(8).unwrap(),
            d8.architecture.unpaged_bytes_saved
        );

        // JSON serialization smoke test.
        let serialized = serde_json::to_value(&d8).expect("serialize introspection");
        assert_eq!(serialized["magic_tag_hex"], "0x05E12A84");
        assert_eq!(serialized["codebooks"]["cq2"].as_array().unwrap().len(), 4);
        assert_eq!(serialized["codebooks"]["cq3"].as_array().unwrap().len(), 8);
        assert_eq!(serialized["codebooks"]["cq4"].as_array().unwrap().len(), 16);

        // Opt-in traced constrained generation works end-to-end on synthetic model.
        let tools = vec![json!({
            "name": "set_lights",
            "parameters": {
                "type": "object",
                "properties": {
                    "state": { "type": "string", "enum": ["on", "off"] }
                },
                "required": ["state"]
            }
        })];
        let grammar = ToolCallGrammar::from_tools(&tools).expect("compile grammar");
        let mask = TokenGrammarMask::new(model.tokenizer(), grammar);
        let prompt_tokens = model.tokenizer().encode_with_bos("turn on lights");
        let opts = GenerateOptions {
            depth: 2,
            max_new_tokens: 8,
            max_think_tokens: Some(0),
            force_tool_call_after_think: true,
            ..GenerateOptions::default()
        };
        let mut cache = model.new_kv_cache_with_max_seq(64);
        let mut ws = model.new_workspace();
        let traced = generate_constrained_with_trace(
            &model,
            &prompt_tokens,
            &opts,
            Some(&mask),
            &mut cache,
            None,
            &mut ws,
        )
        .expect("traced generation");
        assert_eq!(traced.token_steps.len(), traced.output.tokens.len());
        assert!(traced.token_steps.len() >= 2);
        assert!(traced.prefill_ms >= 0.0);
        assert!(traced.decode_ms >= 0.0);
    }
}
