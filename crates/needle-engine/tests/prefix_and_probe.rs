//! End-to-end integration tests for `PrefixKvCache`, `probe_pool`, `cactus_embed`, and
//! `confidence_head` using a synthetic 2-layer Needle 3 `.cact` archive built in memory.
//!
//! These tests run unconditionally on CI without requiring `models/needle3.cact` on disk,
//! exercising the full `NeedleModel` decoder, hybrid sliding-window + global KV cache,
//! prefix restoration, cell capture, and probe-head evaluation.

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use cact_core::cact::{CACT_MAGIC, Dtype};
use cact_core::kernels::sigmoid;
use needle_engine::decoder::generate_greedy;
use needle_engine::tokenizer::{
    BOS_ID, CONTEXT_CLOSE_ID, CONTEXT_OPEN_ID, EOS_ID, IM_END_ID, IM_START_ID, PAD_ID,
    THINK_CLOSE_ID, THINK_OPEN_ID, TOOL_CALL_CLOSE_ID, TOOL_CALL_OPEN_ID, TOOL_RESULT_CLOSE_ID,
    TOOL_RESULT_OPEN_ID, TOOLS_CLOSE_ID, TOOLS_OPEN_ID, UNK_ID,
};
use needle_engine::{
    GenerateOptions, NeedleError, NeedleModel, PROBE_EMBED_DIM, PrefixKvCache, ProbeAccumulator,
    argmax, cactus_embed, forward_with_probe, generate_constrained,
    generate_constrained_with_probe, score_confidence,
};

static NEXT_TMP_ID: AtomicU64 = AtomicU64::new(0);

struct TempCactFile {
    path: PathBuf,
}

impl TempCactFile {
    fn write(bytes: &[u8]) -> Self {
        let id = NEXT_TMP_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "quickwah-needle-test-{}-{id}.cact",
            std::process::id()
        ));
        fs::write(&path, bytes).expect("write synthetic .cact file");
        Self { path }
    }
}

impl Drop for TempCactFile {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.path);
    }
}

fn f32_to_fp16(v: f32) -> u16 {
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = i32::from(((bits >> 23) & 0xFF) as u16);
    let frac = bits & 0x007F_FFFF;

    if exp == 0xFF {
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

fn make_synthetic_tokenizer_blob() -> Vec<u8> {
    let special: [(u32, u8, &str); 16] = [
        (PAD_ID, 2, "<pad>"),
        (EOS_ID, 2, "</s>"),
        (BOS_ID, 2, "<s>"),
        (UNK_ID, 1, "<unk>"),
        (IM_START_ID, 3, "<|im_start|>"),
        (IM_END_ID, 3, "<|im_end|>"),
        (THINK_OPEN_ID, 3, "<think>"),
        (THINK_CLOSE_ID, 3, "</think>"),
        (TOOLS_OPEN_ID, 3, "<tools>"),
        (TOOLS_CLOSE_ID, 3, "</tools>"),
        (TOOL_CALL_OPEN_ID, 3, "<tool_call>"),
        (TOOL_CALL_CLOSE_ID, 3, "</tool_call>"),
        (TOOL_RESULT_OPEN_ID, 3, "<tool_result>"),
        (TOOL_RESULT_CLOSE_ID, 3, "</tool_result>"),
        (CONTEXT_OPEN_ID, 3, "<context>"),
        (CONTEXT_CLOSE_ID, 3, "</context>"),
    ];

    let mut pieces: Vec<(f32, u8, String)> = Vec::with_capacity(276);
    for (_, ptype, surf) in special {
        pieces.push((0.0, ptype, surf.to_owned()));
    }
    for b in 0u8..=255 {
        pieces.push((0.0, 4, format!("<0x{b:02X}>")));
    }
    for (i, surf) in [
        "\u{2581}lights",
        "\u{2581}kitchen",
        "\u{2581}on",
        "\u{2581}off",
    ]
    .into_iter()
    .enumerate()
    {
        pieces.push((-(i as f32), 0, surf.to_owned()));
    }

    let mut blob = Vec::new();
    blob.extend_from_slice(&(pieces.len() as u32).to_le_bytes());
    blob.extend_from_slice(&PAD_ID.to_le_bytes());
    blob.extend_from_slice(&EOS_ID.to_le_bytes());
    blob.extend_from_slice(&BOS_ID.to_le_bytes());
    blob.extend_from_slice(&UNK_ID.to_le_bytes());
    blob.push(1u8); // add_dummy_prefix
    blob.push(1u8); // byte_fallback
    blob.extend_from_slice(&[0u8; 2]); // reserved
    for (score, ptype, surf) in &pieces {
        blob.extend_from_slice(&score.to_le_bytes());
        blob.push(*ptype);
        blob.extend_from_slice(&(surf.len() as u16).to_le_bytes());
        blob.extend_from_slice(surf.as_bytes());
    }
    blob
}

struct DirEntry {
    dtype: Dtype,
    ndim: usize,
    shape: [usize; 4],
    payload: Vec<u8>,
    group_size: usize,
    bits: usize,
}

struct SyntheticCactBuilder {
    entries: Vec<DirEntry>,
}

impl SyntheticCactBuilder {
    fn new() -> Self {
        Self {
            entries: Vec::new(),
        }
    }

    fn push_fp16(&mut self, shape: &[usize], values: &[f32]) {
        let mut payload = Vec::with_capacity(values.len() * 2);
        for &v in values {
            payload.extend_from_slice(&f32_to_fp16(v).to_le_bytes());
        }
        let mut shape4 = [0usize; 4];
        shape4[..shape.len()].copy_from_slice(shape);
        self.entries.push(DirEntry {
            dtype: Dtype::Fp16,
            ndim: shape.len(),
            shape: shape4,
            payload,
            group_size: 0,
            bits: 0,
        });
    }

    fn push_fp32(&mut self, shape: &[usize], values: &[f32]) {
        let mut payload = Vec::with_capacity(values.len() * 4);
        for &v in values {
            payload.extend_from_slice(&v.to_le_bytes());
        }
        let mut shape4 = [0usize; 4];
        shape4[..shape.len()].copy_from_slice(shape);
        self.entries.push(DirEntry {
            dtype: Dtype::Fp32,
            ndim: shape.len(),
            shape: shape4,
            payload,
            group_size: 0,
            bits: 0,
        });
    }

    fn push_cq(&mut self, rows: usize, cols: usize, bits: usize, seed: usize) {
        let group_size = 128usize;
        let n_groups = cols.div_ceil(group_size);
        let row_bytes = (n_groups * group_size * bits) / 8;
        let idx_bytes = rows * row_bytes;
        let norm_bytes = rows * n_groups * 2;
        let mut payload = Vec::with_capacity(idx_bytes + norm_bytes);

        for r in 0..rows {
            for b in 0..row_bytes {
                let v = ((r.wrapping_mul(37) ^ b.wrapping_mul(13) ^ seed) & 0xFF) as u8;
                payload.push(v);
            }
        }
        let norm_fp16 = f32_to_fp16(0.25).to_le_bytes();
        for _ in 0..(rows * n_groups) {
            payload.extend_from_slice(&norm_fp16);
        }

        self.entries.push(DirEntry {
            dtype: Dtype::Cq,
            ndim: 2,
            shape: [rows, cols, 0, 0],
            payload,
            group_size,
            bits,
        });
    }

    fn push_raw(&mut self, payload: Vec<u8>) {
        self.entries.push(DirEntry {
            dtype: Dtype::Raw,
            ndim: 0,
            shape: [0; 4],
            payload,
            group_size: 0,
            bits: 0,
        });
    }

    fn finish(self, sliding_window: usize) -> Vec<u8> {
        let num_layers = 2usize;
        let num_tensors = self.entries.len();

        // 196-byte header (48 u32s + 1 f32).
        let mut header_words = [0u32; 48];
        header_words[0] = CACT_MAGIC;
        header_words[1] = num_tensors as u32;
        header_words[2] = 28; // codebook_len
        header_words[3] = 256; // kv_window
        header_words[4] = 8; // kv_bits
        header_words[5] = 8192; // vocab
        header_words[6] = 8192; // out_vocab
        header_words[7] = 768; // d_model
        header_words[8] = 12; // num_heads
        header_words[9] = 2; // num_kv_heads
        header_words[10] = num_layers as u32;
        header_words[11] = 48; // qk_head_dim
        header_words[12] = 64; // v_head_dim
        header_words[13] = 128; // max_seq_len
        header_words[14] = 1024; // hada_n
        header_words[15] = 4; // mhc_lanes
        header_words[16] = sliding_window as u32;
        header_words[17] = 0b10; // global_mask_lo: layer 0 local, layer 1 global
        header_words[18] = 0; // global_mask_hi
        header_words[19] = 3; // qkv_conv_taps
        // num_engram_sites = 0 (words 20..47 left 0)

        let mut out = Vec::new();
        for w in header_words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out.extend_from_slice(&100_000.0f32.to_le_bytes()); // rope_theta
        assert_eq!(out.len(), 196);

        // 28-float codebooks
        for i in 0..28usize {
            let v = (i as f32 - 13.5) / 14.0;
            out.extend_from_slice(&v.to_le_bytes());
        }
        assert_eq!(out.len(), 308);

        // Compute 64-byte aligned offsets for all tensor payloads.
        let dir_end = 308 + num_tensors * 44;
        let mut cursor = (dir_end + 63) & !63;
        let mut offsets = Vec::with_capacity(num_tensors);
        for entry in &self.entries {
            offsets.push(cursor);
            cursor = (cursor + entry.payload.len() + 63) & !63;
        }

        // Write 44-byte directory entries.
        for (entry, &offset) in self.entries.iter().zip(offsets.iter()) {
            out.push(entry.dtype as u8);
            out.push(entry.ndim as u8);
            out.extend_from_slice(&0u16.to_le_bytes()); // pad
            for s in entry.shape {
                out.extend_from_slice(&(s as u32).to_le_bytes());
            }
            out.extend_from_slice(&(offset as u64).to_le_bytes());
            out.extend_from_slice(&(entry.payload.len() as u64).to_le_bytes());
            out.extend_from_slice(&(entry.group_size as u32).to_le_bytes());
            out.extend_from_slice(&(entry.bits as u32).to_le_bytes());
        }
        assert_eq!(out.len(), dir_end);

        // Write aligned tensor blobs.
        for (entry, &offset) in self.entries.iter().zip(offsets.iter()) {
            out.resize(offset, 0);
            out.extend_from_slice(&entry.payload);
        }
        out
    }
}

fn build_synthetic_2layer_needle(sliding_window: usize) -> TempCactFile {
    let mut b = SyntheticCactBuilder::new();
    let num_layers = 2usize;

    // 0: embedding CQ4 [8192, 768]
    b.push_cq(8192, 768, 4, 1);

    // 2 decoder blocks (27 tensors each)
    for l in 0..num_layers {
        let s = (l + 1) * 100;
        b.push_fp16(&[768], &vec![1.0; 768]); // norm_in
        b.push_cq(576, 768, 2, s + 1); // q_proj
        b.push_cq(96, 768, 2, s + 2); // k_proj
        b.push_cq(128, 768, 2, s + 3); // v_proj
        b.push_fp16(&[3, 576], &vec![0.33; 3 * 576]); // q_taps
        b.push_fp16(&[3, 96], &vec![0.33; 3 * 96]); // k_taps
        b.push_fp16(&[3, 128], &vec![0.33; 3 * 128]); // v_taps
        b.push_fp16(&[48], &[1.0; 48]); // q_norm
        b.push_fp16(&[48], &[1.0; 48]); // k_norm
        b.push_cq(768, 768, 2, s + 9); // gate_proj
        b.push_cq(768, 768, 2, s + 10); // out_proj
        b.push_fp16(&[768], &vec![1.0; 768]); // post_norm
        b.push_fp16(&[1], &[0.0]); // attn_gate
        b.push_fp16(&[768], &vec![1.0; 768]); // pre_hada
        for _ in 0..5 {
            b.push_fp16(&[1024], &vec![0.5; 1024]); // d1, d2, b2, d3, d4
        }
        for _ in 0..6 {
            b.push_fp16(&[32, 32], &vec![0.05; 32 * 32]); // w1a..w3b
        }
        b.push_fp16(&[768, 8], &vec![0.05; 768 * 8]); // cond_v
        b.push_fp16(&[8, 1024], &vec![0.05; 8 * 1024]); // cond_u
    }

    // mHC (9 tensors)
    b.push_fp16(&[num_layers], &vec![0.1; num_layers]); // a_pre
    b.push_fp16(&[num_layers], &vec![0.1; num_layers]); // a_post
    b.push_fp16(&[num_layers], &vec![0.1; num_layers]); // a_res
    b.push_fp16(&[num_layers, 4], &vec![0.0; num_layers * 4]); // b_pre
    b.push_fp16(&[num_layers, 4], &vec![0.0; num_layers * 4]); // b_post
    b.push_fp16(&[num_layers, 4, 4], &vec![0.0; num_layers * 16]); // b_res
    b.push_cq(num_layers * 4, 3072, 4, 501); // phi_pre
    b.push_cq(num_layers * 4, 3072, 4, 502); // phi_post
    b.push_cq(num_layers * 16, 3072, 4, 503); // phi_res

    // hada_p1, hada_p2 (FP32 [1024] identity/reversed permutations)
    let p1: Vec<f32> = (0..1024).map(|i| i as f32).collect();
    let p2: Vec<f32> = (0..1024).rev().map(|i| i as f32).collect();
    b.push_fp32(&[1024], &p1);
    b.push_fp32(&[1024], &p2);

    // final_norm
    b.push_fp16(&[768], &vec![1.0; 768]);

    // heads.manifest: [2.0] = confidence_head
    b.push_fp16(&[1], &[2.0]);

    // confidence_head (6 tensors: num_rows = 3, K = 4, Q = 4, D = 768)
    let num_rows = num_layers + 1;
    b.push_cq(num_rows * 4, 768, 4, 601); // probes
    b.push_fp16(&[num_rows, 4], &vec![1.0; num_rows * 4]); // gain
    b.push_cq(4, 768, 4, 602); // query
    b.push_fp16(&[4, num_rows, 4], &vec![0.0; 4 * num_rows * 4]); // row_bias
    b.push_cq(1, 3072, 4, 603); // proj
    b.push_fp16(&[1], &[0.25]); // bias

    // trailing RAW tokenizer
    b.push_raw(make_synthetic_tokenizer_blob());

    let bytes = b.finish(sliding_window);
    TempCactFile::write(&bytes)
}

#[test]
fn prefix_kv_cache_matches_cold_prefill_across_sliding_window_boundary() {
    // sliding_window = 4 on local layer 0, full causal on global layer 1.
    let tmp = build_synthetic_2layer_needle(4);
    let model = NeedleModel::from_file(&tmp.path).expect("load synthetic 2-layer needle");
    let mut ws = model.new_workspace();

    // Prefix length 6 > sliding_window (4), testing ring-buffer wraparound at the boundary.
    let prefix_tokens = [BOS_ID, IM_START_ID, TOOLS_OPEN_ID, 20, 21, TOOLS_CLOSE_ID];
    let suffix_a = [22, 23, 24, IM_END_ID, IM_START_ID];
    let suffix_b = [25, 26, IM_END_ID];

    let prefix_cache =
        PrefixKvCache::build(&model, &prefix_tokens, 2, 64, &mut ws).expect("build prefix cache");
    assert_eq!(prefix_cache.prefix_len(), prefix_tokens.len());
    assert_eq!(prefix_cache.depth(), 2);
    assert_eq!(prefix_cache.tokens(), &prefix_tokens);
    assert!(prefix_cache.memory_bytes() > 0);

    let mut reusable_kv = prefix_cache.clone_kv();

    for suffix in [&suffix_a[..], &suffix_b[..]] {
        let mut full = prefix_tokens.to_vec();
        full.extend_from_slice(suffix);

        let cached_logits = prefix_cache
            .prefill_from_prefix(&model, suffix, &mut reusable_kv, &mut ws)
            .expect("prefill from prefix")
            .to_vec();
        assert_eq!(reusable_kv.seq_len(), full.len());
        assert_eq!(reusable_kv.tokens(), full.as_slice());

        let cold_logits = model
            .forward_logits(&full, 2, &mut ws)
            .expect("cold forward_logits");

        let max_diff = cached_logits
            .iter()
            .zip(cold_logits.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff < 1e-4,
            "cached vs cold logit drift too large: max_diff={max_diff}"
        );
        assert_eq!(argmax(&cached_logits), argmax(&cold_logits));

        // Greedy generation from restored prefix matches cold greedy generation.
        let opts = GenerateOptions {
            depth: 2,
            max_new_tokens: 6,
            ..GenerateOptions::default()
        };
        prefix_cache.restore_into(&mut reusable_kv);
        assert_eq!(reusable_kv.seq_len(), prefix_tokens.len());
        let gen_cached = generate_greedy(&model, suffix, &opts, &mut reusable_kv, &mut ws)
            .expect("cached generate_greedy");
        let gen_cold = model
            .generate_greedy(&full, &opts, &mut ws)
            .expect("cold generate_greedy");
        assert_eq!(gen_cached, gen_cold);
    }

    // Error handling checks.
    assert!(matches!(
        PrefixKvCache::build(&model, &[], 2, 64, &mut ws),
        Err(NeedleError::EmptyPrompt)
    ));
    assert!(matches!(
        PrefixKvCache::build(&model, &prefix_tokens, 3, 64, &mut ws),
        Err(NeedleError::InvalidDepth { .. })
    ));
    assert!(matches!(
        PrefixKvCache::build(&model, &prefix_tokens, 2, 4, &mut ws),
        Err(NeedleError::ContextLengthExceeded { .. })
    ));
    assert!(matches!(
        prefix_cache.prefill_from_prefix(&model, &[], &mut reusable_kv, &mut ws),
        Err(NeedleError::EmptyPrompt)
    ));
}

#[test]
fn probe_embed_and_confidence_end_to_end_synthetic() {
    let tmp = build_synthetic_2layer_needle(16);
    let model = NeedleModel::from_file(&tmp.path).expect("load synthetic 2-layer needle");
    let mut ws = model.new_workspace();

    // Test both single-token (decode_step path) and multi-token (batched prefill path).
    for tokens in [&[BOS_ID][..], &[BOS_ID, IM_START_ID, 20, 21, IM_END_ID][..]] {
        let out = forward_with_probe(&model, tokens, 2, &mut ws).expect("forward_with_probe");
        assert_eq!(out.pooled.len(), PROBE_EMBED_DIM);
        assert_eq!(out.embedding.len(), PROBE_EMBED_DIM);
        assert!(out.pooled.iter().all(|v| v.is_finite()));
        assert!(out.embedding.iter().all(|v| v.is_finite()));

        let norm: f64 = out
            .embedding
            .iter()
            .map(|&x| f64::from(x) * f64::from(x))
            .sum::<f64>()
            .sqrt();
        assert!((norm - 1.0).abs() < 1e-5, "expected unit norm, got {norm}");

        let logit = out.confidence_logit.expect("confidence_logit present");
        let conf = out.confidence.expect("confidence present");
        assert!(logit.is_finite());
        assert!((0.0..=1.0).contains(&conf), "confidence={conf}");
        assert!((conf - sigmoid(logit)).abs() < 1e-6);

        let emb = cactus_embed(&model, tokens, 2, &mut ws).expect("cactus_embed");
        assert_eq!(emb, out.embedding);

        let score = score_confidence(&model, tokens, 2, &mut ws).expect("score_confidence");
        assert_eq!(score, conf);
    }

    // Distinct prompts produce distinct embeddings.
    let emb_a = cactus_embed(&model, &[BOS_ID, 20, 21], 2, &mut ws).expect("emb_a");
    let emb_b = cactus_embed(&model, &[BOS_ID, 40, 41], 2, &mut ws).expect("emb_b");
    assert_ne!(emb_a, emb_b);
}

#[test]
fn restore_into_matches_clone_kv_bit_exact_and_avoids_reallocation() {
    let tmp = build_synthetic_2layer_needle(8);
    let model = NeedleModel::from_file(&tmp.path).expect("load synthetic 2-layer needle");
    let mut ws = model.new_workspace();

    let prefix_tokens = [BOS_ID, IM_START_ID, TOOLS_OPEN_ID, 20, 21, TOOLS_CLOSE_ID];
    let suffix_a = [22, 23, 24, 25, IM_END_ID, IM_START_ID];
    let suffix_b = [30, 31, IM_END_ID, IM_START_ID];

    let prefix = PrefixKvCache::build_with_probe(&model, &prefix_tokens, 2, 64, false, &mut ws)
        .expect("build prefix without probe");
    assert!(!prefix.has_probe());
    assert!(prefix.clone_probe_accumulator().is_none());

    // Pre-allocate working KvCache once and warm it up with a longer suffix.
    let mut working = prefix.clone_kv();
    let _ = prefix
        .prefill_from_prefix(&model, &suffix_a, &mut working, &mut ws)
        .expect("warmup suffix_a");
    let mem_after_warmup = working.memory_bytes();
    let tokens_ptr_before = working.tokens().as_ptr();

    // Repeated restore_into + suffix prefill must reuse heap allocations (same memory_bytes and
    // token buffer pointer) and match fresh clone_kv() bit-for-bit.
    for suffix in [&suffix_a[..], &suffix_b[..], &suffix_a[..]] {
        let mut cloned = prefix.clone_kv();
        let logits_cloned = needle_engine::decoder::prefill(
            &model,
            prefix.active_layers(),
            &mut cloned,
            suffix,
            &mut ws,
        )
        .expect("cloned prefill")
        .to_vec();

        prefix.restore_into(&mut working);
        assert_eq!(working.seq_len(), prefix.prefix_len());
        assert_eq!(working.tokens(), prefix.tokens());
        assert_eq!(
            working.memory_bytes(),
            mem_after_warmup,
            "restore_into must not reallocate KvCache buffers"
        );
        assert_eq!(
            working.tokens().as_ptr(),
            tokens_ptr_before,
            "restore_into must reuse tokens Vec allocation"
        );

        let logits_reused = needle_engine::decoder::prefill(
            &model,
            prefix.active_layers(),
            &mut working,
            suffix,
            &mut ws,
        )
        .expect("reused prefill")
        .to_vec();

        assert_eq!(
            logits_reused, logits_cloned,
            "restore_into must match clone_kv bit-for-bit"
        );
        assert_eq!(
            working.memory_bytes(),
            mem_after_warmup,
            "reused suffix prefill within capacity must not grow KvCache"
        );
    }
}

#[test]
fn conditional_probe_accumulator_and_split_finalizers() {
    let tmp = build_synthetic_2layer_needle(16);
    let model = NeedleModel::from_file(&tmp.path).expect("load synthetic 2-layer needle");
    let mut ws = model.new_workspace();

    let prefix_tokens = [BOS_ID, IM_START_ID, TOOLS_OPEN_ID, 20, 21, TOOLS_CLOSE_ID];
    let suffix_tokens = [22, 23, 24, IM_END_ID, IM_START_ID];

    let prefix_with = PrefixKvCache::build_with_probe(&model, &prefix_tokens, 2, 64, true, &mut ws)
        .expect("build prefix with probe");
    let prefix_without =
        PrefixKvCache::build_with_probe(&model, &prefix_tokens, 2, 64, false, &mut ws)
            .expect("build prefix without probe");

    assert!(prefix_with.has_probe());
    assert!(!prefix_without.has_probe());
    assert!(prefix_without.clone_probe_accumulator().is_none());

    let opts = GenerateOptions {
        depth: 2,
        max_new_tokens: 12,
        forced_first_token: Some(THINK_OPEN_ID),
        max_think_tokens: Some(4),
        ..GenerateOptions::default()
    };

    // 1. Generation with probe_acc = None vs Some(&mut acc) produces identical tokens.
    let mut kv_none = prefix_without.clone_kv();
    let out_none = generate_constrained_with_probe(
        &model,
        &suffix_tokens,
        &opts,
        None,
        &mut kv_none,
        None,
        &mut ws,
    )
    .expect("generate without probe");

    let mut kv_some = prefix_with.clone_kv();
    let mut working_probe: Option<ProbeAccumulator> = None;
    prefix_with.restore_probe_into(&mut working_probe);
    assert!(working_probe.is_some());
    let probe_mem_before = working_probe.as_ref().expect("probe").memory_bytes();

    let out_some = generate_constrained_with_probe(
        &model,
        &suffix_tokens,
        &opts,
        None,
        &mut kv_some,
        working_probe.as_mut(),
        &mut ws,
    )
    .expect("generate with probe");

    assert_eq!(out_none, out_some);

    // 2. finalize_confidence() and finalize_embedding() match finalize() bit-for-bit.
    let acc = working_probe.as_ref().expect("probe acc present");
    let full = acc.finalize(&model).expect("finalize");
    let conf_only = acc
        .finalize_confidence(&model)
        .expect("finalize_confidence");
    let emb_only = acc.finalize_embedding(&model).expect("finalize_embedding");

    assert_eq!(conf_only, full.confidence);
    assert_eq!(emb_only, full.embedding);

    // 3. Reusing working_probe via restore_probe_into avoids reallocation and matches fresh clone.
    prefix_with.restore_probe_into(&mut working_probe);
    assert_eq!(
        working_probe.as_ref().expect("probe").memory_bytes(),
        probe_mem_before
    );
    prefix_with.restore_into(&mut kv_some);
    let out_some_2 = generate_constrained_with_probe(
        &model,
        &suffix_tokens,
        &opts,
        None,
        &mut kv_some,
        working_probe.as_mut(),
        &mut ws,
    )
    .expect("second generate with reused probe");
    assert_eq!(out_some_2, out_some);
    let conf_2 = working_probe
        .as_ref()
        .expect("probe")
        .finalize_confidence(&model)
        .expect("finalize_confidence 2");
    assert_eq!(conf_2, conf_only);

    // Restoring from a probe-less prefix clears working_probe to None.
    prefix_without.restore_probe_into(&mut working_probe);
    assert!(working_probe.is_none());
}

#[test]
fn max_think_tokens_enforces_budget_in_constrained_and_greedy() {
    let tmp = build_synthetic_2layer_needle(16);
    let model = NeedleModel::from_file(&tmp.path).expect("load synthetic 2-layer needle");
    let mut ws = model.new_workspace();

    let prompt = [BOS_ID, IM_START_ID, 20, 21, 22, IM_END_ID, IM_START_ID];

    for budget in [Some(0usize), Some(8), Some(16), None] {
        let opts = GenerateOptions {
            depth: 2,
            max_new_tokens: 24,
            forced_first_token: Some(THINK_OPEN_ID),
            stop_tokens: Vec::new(),
            max_think_tokens: budget,
            ..GenerateOptions::default()
        };

        let mut kv_con = model.new_kv_cache_with_max_seq(64);
        let out_con = generate_constrained(&model, &prompt, &opts, None, &mut kv_con, &mut ws)
            .expect("generate_constrained");

        let mut kv_greedy = model.new_kv_cache_with_max_seq(64);
        let out_greedy = generate_greedy(&model, &prompt, &opts, &mut kv_greedy, &mut ws)
            .expect("generate_greedy");

        assert_eq!(
            out_con, out_greedy,
            "constrained (grammar=None) and greedy must match for max_think_tokens={budget:?}"
        );
        assert_eq!(out_con.tokens.first().copied(), Some(THINK_OPEN_ID));

        if let Some(cap) = budget {
            let close_pos = out_con
                .tokens
                .iter()
                .position(|&t| t == THINK_CLOSE_ID)
                .unwrap_or_else(|| {
                    panic!(
                        "THINK_CLOSE_ID must be emitted when max_think_tokens={cap}; tokens={:?}",
                        out_con.tokens
                    )
                });
            // Tokens strictly between THINK_OPEN_ID (index 0) and THINK_CLOSE_ID (index close_pos).
            let think_count = close_pos - 1;
            assert!(
                think_count <= cap,
                "budget={cap}: emitted {think_count} think tokens before </think>"
            );
            if cap == 0 {
                assert_eq!(
                    out_con.tokens[1], THINK_CLOSE_ID,
                    "budget=0 must immediately emit </think> right after <think>"
                );
            }
        }
    }
}
