# Cactus Needle 3 Technical Specification

Byte-level specification and implementation plan for a 100% pure-Rust implementation of **Cactus Needle 3** (`Cactus-Compute/needle3`, 35.3 MB `needle3.cact`), sharing `.cact` loading and SIMD kernels with `whistle-engine`.

Cross-checked against:
- Cactus Compute official documentation: [Needle](https://cactuscompute.com/needle), [Needle 3 Sandbox](https://cactuscompute.com/needle3/sandbox.html), [Designing Tools for Needle](https://cactuscompute.com/blog/designing-tools-for-needle), [Needle Confidence](https://cactuscompute.com/blog/needle-confidence), [Needle Python Docs](https://cactuscompute.com/blog/needle-python-docs), [Porting Needle 3](https://cactuscompute.com/blog/porting-needle)
- Official reference implementation (`cactus-compute/cactus`, `cactus/model/architecture.py`)
- Direct binary inspection of `needle3.cact` header, codebooks, 581-entry tensor directory, `heads.manifest`, and `config.json` at pinned commit `c95d25b4efa1e9601e785d92438e4ade0dbddbf8`
- Shared `.cact` / CQ math documented in [`WHISTLE_SPEC.md`](whistle-spec.md)

---

## 1. Model Artifact Provenance

| Field | Value |
|---|---|
| Hugging Face Repo | `Cactus-Compute/needle3` |
| Download URL | `https://huggingface.co/Cactus-Compute/needle3/resolve/c95d25b4efa1e9601e785d92438e4ade0dbddbf8/needle3.cact` |
| Pinned Revision (Commit SHA) | `c95d25b4efa1e9601e785d92438e4ade0dbddbf8` |
| Local Path (planned) | `models/needle3.cact` |
| Exact File Size | `35,335,380` bytes (~33.70 MiB / 35.34 MB) |
| SHA-256 (LFS OID) | `c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38` |
| License | Apache-2.0 |
| `config.json` summary | `model_type: "needle"`, `engine_version: "3.1.0"`, `architectures: ["NeedleForToolCalling"]`, `total_parameters: 121,021,910`, `tie_word_embeddings: true`, `attention: "gqa"`, `mlp: "hadamard"`, `quantization: {method: "cactus-quants", scheme: "embedding=4,mhc=4,default=2", group_size: 128, kv_cache_bits: 8, activation_bits: 8}` |

### Weight Size Breakdown (Full 20-Layer Master)

| Component | Count | Bytes | Share |
|---|---:|---:|---:|
| Header + codebooks + directory | — | `25,920` | 0.1% |
| Tied token embedding (`CQ4 [8192, 768]`) | 1 | `3,244,032` | 9.2% |
| Transformer blocks (~525 KiB / block) | 20 | `10,749,440` | 30.4% |
| `mHC` routing weights | 9 | `761,536` | 2.2% |
| Engram sites (~3.89 MiB / site; tables are 3.76 MB each) | 5 | `20,398,080` | 57.7% |
| `hada_p1/p2`, `final_norm`, confidence head, tokenizer | 11 | `156,372` | 0.4% |
| **Total** | **581** | **`35,335,380`** | **100%** |

Because `needle3.cact` is memory-mapped (`mmap`) zero-copy, slicing the runtime ladder to fewer layers avoids paging inactive blocks *and* inactive engram tables into RAM.

---

## 2. `.cact` Binary Container Format

`needle3.cact` uses the **exact same container layout, magic tag, codebooks, and quantization scheme** as `whistle.cact` (see `WHISTLE_SPEC.md` §2). All values are **little-endian** and tensor payloads are **64-byte aligned**.

```text
Offset 0          : Header         (196 bytes = 49 x 4-byte fields)
Offset 196        : Codebooks      (codebook_len * 4 bytes = 28 * 4 = 112 bytes)
Offset 308        : Directory      (num_tensors * 44 bytes = 581 * 44 = 25,564 bytes)
Offset 25,920     : Tensor Blobs   (64-byte aligned payloads up to EOF 35,335,380)
```

### 2.1 Header Struct (196 bytes, `<48If`) vs. `whistle.cact`

| Word | Byte Offset | Field Name | Type | `needle3.cact` | `whistle.cact` | Notes |
|---:|---:|---|---|---:|---:|---|
| 0 | 0 | `tag` | `u32` | `0x05E12A84` | `0x05E12A84` | Identical Needle 3 tag (reject `0x05E12A83` Needle 2) |
| 1 | 4 | `num_tensors` | `u32` | `581` | `681` | `1 + 20*27 + 9 + 2 + 5*4 + 1 + 1 + 6 + 1` |
| 2 | 8 | `codebook_len` | `u32` | `28` | `28` | Shared `cb2[4] \| cb3[8] \| cb4[16]` |
| 3 | 12 | `kv_window` | `u32` | `256` | `0` | Trained KV window cap (see §3.3) |
| 4 | 16 | `kv_bits` | `u32` | `8` | `8` | Symmetric int8 KV-cache quantization |
| 5 | 20 | `vocab` | `u32` | `8192` | `8199` | No language-tag suffix tokens |
| 6 | 24 | `out_vocab` | `u32` | `8192` | `0` | Full `vocab` (`0` also means full `vocab`) |
| 7 | 28 | `d_model` | `u32` | `768` | `512` | `6 * 128` (exact multiple of `group_size`) |
| 8 | 32 | `num_heads` | `u32` | `12` | `8` | Query heads |
| 9 | 36 | `num_kv_heads` | `u32` | `2` | `2` | GQA ratio `6:1` (vs. `4:1` in Whistle) |
| 10 | 40 | `num_layers` | `u32` | `20` | `8` | Sliceable intelligence ladder (`2..=20`) |
| 11 | 44 | `qk_head_dim` | `u32` | `48` | `48` | `12 * 48 = 576` Q dim; `2 * 48 = 96` K dim |
| 12 | 48 | `v_head_dim` | `u32` | `64` | `64` | `12 * 64 = 768` attn out; `2 * 64 = 128` V dim |
| 13 | 52 | `max_seq_len` | `u32` | `8192` | `320` | Maximum context length |
| 14 | 56 | `hada_n` | `u32` | `1024` | `512` | `1 << (d_model - 1).bit_length()` (`> d_model`!) |
| 15 | 60 | `mhc_lanes` | `u32` | `4` | `4` | Residual lane count (`4 * 768 = 3072`) |
| 16 | 64 | `sliding_window` | `u32` | `1024` | `0` | Local attention window on non-global layers |
| 17 | 68 | `global_mask_lo` | `u32` | `0x00084210` | `0` | `0b10000100001000010000` (`541200`) -> layers `4, 9, 14, 19` |
| 18 | 72 | `global_mask_hi` | `u32` | `0` | `0` | Global-attention bitmask for layers `32..63` |
| 19 | 76 | `qkv_conv_taps` | `u32` | `3` | `3` | Causal conv taps on Q, K, V |
| 20 | 80 | `engram_slots` | `u32` | `18432` | `18432` | Hash slots per engram table |
| 21 | 84 | `engram_sub_dim` | `u32` | `128` | `128` | Sub-dimension per table |
| 22 | 88 | `num_engram_tables` | `u32` | `6` | `4` | `len(orders) * engram_heads` (`2 * 3 = 6`; `110,592` rows) |
| 23 | 92 | `engram_conv_taps` | `u32` | `4` | `4` | Dilated causal conv taps on engram values |
| 24 | 96 | `engram_conv_dilation` | `u32` | `3` | `3` | `max(engram_orders)` |
| 25 | 100 | `engram_seed_heads` | `u32` | `0` | `0` | `0` -> default to `engram_heads = num_engram_tables / num_engram_orders = 3` |
| 26 | 104 | `num_engram_orders` | `u32` | `2` | `2` | Active entries in `engram_orders[4]` |
| 27..30 | 108..120 | `engram_orders[4]` | `[u32; 4]` | `[2, 3, 0, 0]` | `[2, 3, 0, 0]` | Bigram and trigram hashes |
| 31 | 124 | `num_engram_sites` | `u32` | `5` | `2` | Active entries in `engram_sites[16]` |
| 32..47 | 128..188 | `engram_sites[16]` | `[u32; 16]` | `[3, 7, 11, 15, 19, ...]` | `[3, 7, ...]` | Layer indices where engrams fire |
| 48 | 192 | `rope_theta` | `f32` | `100000.0` | `100000.0` | RoPE base frequency |

### 2.2 Codebooks & Directory Entries

- **Codebooks** (`offset 196..308`): Identical 28 `f32` Lloyd-Max unit-sphere centroids (`cb2[4] | cb3[8] | cb4[16]`) to `whistle.cact`. Always read from the file header rather than hardcoding.
- **Directory entry** (`44` bytes, `<BBHIIIIQQII`): Identical struct (`dtype`: `1=FP16`, `2=FP32`, `3=CQ`, `4=RAW`). Verified `needle3.cact` only uses `bits ∈ {2, 4}` and `group_size = 128`.
- **Cactus Quants (CQ2 / CQ4)**: Exact same LSB-first packing, per-group `FP16` L2 norms, and Walsh-Hadamard rotated-domain int8 matmul as `WHISTLE_SPEC.md` §2.6. All 2D weight matrices are stored **pre-transposed as `[out, in]`**.

### 2.3 Probe Heads Manifest (`heads.manifest`, Tensor #573)

Unlike `whistle.cact` (which places `audio.manifest` `FP32[13]` with magic `3246.0` after `final_norm`), a text/tool Needle 3 archive places `heads.manifest` (`FP16[num_heads_present]`) immediately after `final_norm`:

| Code (`f16` value) | Head Type | Tensors per Head | Output Dim | Present in `needle3.cact`? |
|---:|---|---:|---:|---|
| `1.0` | `embedding_head` | 6 (`probes`, `gain`, `query`, `row_bias`, `proj`, `bias`) | `embedding_dim` | **No** |
| `2.0` | `confidence_head` | 6 (`probes`, `gain`, `query`, `row_bias`, `proj`, `bias`) | `1` (scalar logit) | **Yes** (`0x4000 = 2.0`) |
| `3.0` | `router_head` | 7 (same 6 + `calibration` `FP16[3]`) | `3` | **No** |

Loaders should dispatch cleanly after `final_norm` by checking dtype & length:
- `FP32[13]` with `data[0] == 3246.0` -> speech model (`whistle.cact`).
- `FP16[H]` with codes in `{1, 2, 3}` -> probe-head text model (`needle3.cact`).
- `RAW` immediately after `final_norm` -> headless text model (e.g., sliced archive exported without heads).

Always assert the computed total tensor count and dtype pattern at load time; refuse mismatched files.

### 2.4 Exact Positional Tensor Order (581 Tensors, Layer-Major)

Formula: `1 + 27 * num_layers + 9 + 2 + 4 * num_engram_sites + 1 + 1 + 6 * 1 + 1 = 581`.

| Indices | Count | Section / Tensor Name | Dtype | Shape (`20L, d=768`) | CQ Bits |
|---|---:|---|---|---|---:|
| `0` | 1 | `embedding` (also tied output head) | `CQ` | `[8192, 768]` | 4 |
| `1..=540` | 540 | **20 Decoder Blocks** (`27` tensors each, `base = 1 + 27*l`): | | | |
| `+0` | | `norm_in` (`ZCRMSNorm_0`) | `FP16` | `[768]` | - |
| `+1` | | `q_proj` | `CQ` | `[576, 768]` | 2 |
| `+2` | | `k_proj` | `CQ` | `[96, 768]` | 2 |
| `+3` | | `v_proj` | `CQ` | `[128, 768]` | 2 |
| `+4` | | `q_taps` | `FP16` | `[3, 576]` | - |
| `+5` | | `k_taps` | `FP16` | `[3, 96]` | - |
| `+6` | | `v_taps` | `FP16` | `[3, 128]` | - |
| `+7` | | `q_norm` | `FP16` | `[48]` | - |
| `+8` | | `k_norm` | `FP16` | `[48]` | - |
| `+9` | | `gate_proj` | `CQ` | `[768, 768]` | 2 |
| `+10` | | `out_proj` | `CQ` | `[768, 768]` | 2 |
| `+11` | | `post_norm` | `FP16` | `[768]` | - |
| `+12` | | `attn_gate` | `FP16` | `[1]` | - |
| `+13` | | `pre_hada` | `FP16` | `[768]` | - |
| `+14..+18` | | `d1, d2, b2, d3, d4` | `FP16` | `[1024]` each | - |
| `+19..+24` | | `w1a, w1b, w2a, w2b, w3a, w3b` | `FP16` | `[32, 32]` each | - |
| `+25` | | `cond_v` | `FP16` | `[768, 8]` | - |
| `+26` | | `cond_u` | `FP16` | `[8, 1024]` | - |
| `541..=549` | 9 | **`mHC`**: `a_pre[20]`, `a_post[20]`, `a_res[20]`, `b_pre[20,4]`, `b_post[20,4]`, `b_res[20,4,4]` (`FP16`); `phi_pre[80,3072]`, `phi_post[80,3072]`, `phi_res[320,3072]` (`CQ4`) | `FP16`/`CQ` | see left | 4 |
| `550..=551` | 2 | `hada_p1`, `hada_p2` (shared Hadamard permutations) | `FP32` | `[1024]` each | - |
| `552..=571` | 20 | **5 Engram Sites** (layers `3, 7, 11, 15, 19`, `4` tensors each): `tables` (`CQ2 [110592, 128]`), `key_proj` (`CQ2 [768, 768]`), `value_proj` (`CQ2 [768, 768]`), `taps` (`FP16 [4, 768]`) | `CQ`/`FP16` | see left | 2 |
| `572` | 1 | `final_norm` | `FP16` | `[768]` | - |
| `573` | 1 | `heads.manifest` (value `[2.0]` = confidence) | `FP16` | `[1]` | - |
| `574` | 1 | `confidence_head.probes` (flattened `[21, 4, 768]`) | `CQ` | `[84, 768]` | 4 |
| `575` | 1 | `confidence_head.gain` | `FP16` | `[21, 4]` | - |
| `576` | 1 | `confidence_head.query` | `CQ` | `[4, 768]` | 4 |
| `577` | 1 | `confidence_head.row_bias` | `FP16` | `[4, 21, 4]` | - |
| `578` | 1 | `confidence_head.proj` | `CQ` | `[1, 3072]` | 4 |
| `579` | 1 | `confidence_head.bias` | `FP16` | `[1]` | - |
| `580` | 1 | `tokenizer` (`SentencePiece` BPE dump) | `RAW` | `[]` (`109,140` B) | - |

---

## 3. Architecture & Forward Pass (Deltas vs. Whistle)

Needle 3 is a pure decoder-only **Laddered Simple Attention Network**—identical to Whistle's decoder (`crates/whistle-engine/src/decoder.rs`) with **no encoder and no audio cross-attention**, plus the following deltas:

### 3.1 Input Embedding & Output Head

- Input embedding lookup: `x[t] = embedding[token_id] * sqrt(d_model)` (`sqrt(768) ≈ 27.712812`).
- Broadcast `x[t]` across all `mhc_lanes = 4` residual lanes.
- Output head: mean across the 4 residual lanes -> `ZCRMSNorm(final_norm)` -> int8 fake-quant activation -> tied `embedding` `[out_vocab, d_model]` (`[8192, 768]`).

### 3.2 `mHC` Lane Routing & Subnetwork Lane Bias

For full 20-layer execution, `mHC` matches Whistle (`LANES = 4`, `nC = 4 * 768 = 3072`, `lane = layer % 4`, Sinkhorn normalization on `res`).

> **Subtle parity detail for runtime ladder slicing (`depth < num_layers`):**
> In `cactus/model/architecture.py` (`Stack.__call__`), when running a pruned subnetwork (`subnetwork_only=True`), each surviving block reads its weight rows at its **original** layer index `l` (`a_pre[l]`, `b_pre[l]`, `phi_pre[l*4..]`), **but** computes its `pre_off` / `post_off` lane bias from its **active ordinal position** `sub_pos = 0, 1, ..., depth - 1` (`lane = sub_pos % 4`, `pre_off = 8 * one_hot(lane) - 4`, `post_off = -4 * (1 - one_hot(lane))`). Verify this against the official native runtime during golden parity tests (and pre-sliced `cactus build --layers N` files naturally have `l == sub_pos`).

### 3.3 Sliding-Window + Global Attention & KV Cache

- Per-layer attention mask:
  - Check bit `l` in `global_mask = (u64::from(global_mask_hi) << 32) | u64::from(global_mask_lo)`.
  - If bit `l` is set (**global layers `4, 9, 14, 19`**): full causal attention over `0..=t`.
  - Otherwise (**local layers**): causal sliding window of width `sliding_window = 1024`, attending only to `k` where `0 <= t - k < 1024`.
- KV-cache quantization: symmetric int8 (`kv_bits = 8`). `kv_window = 256` records the window width used during int8 KV post-training; local layers only ever need a ring buffer of at most `min(max_seq_len, sliding_window)` slots (saving significant RAM on low-end devices).
- Reference memory budget constant in `architecture.py`: `KV_BUDGET_BYTES = 11.5 MiB` (`KV_GROUP = 32`, `KV_WINDOW_MIN = 160`).

### 3.4 Monarch Hadamard MLP (`d_model = 768`, `hada_n = 1024`)

Unlike Whistle (`d_model = hada_n = 512`, Kronecker factors `16 × 32`), Needle 3 pads `768` up to `hada_n = 1024` (factors **`32 × 32`** — all six `w{1,2,3}{a,b}` tensors are `FP16[32, 32]`):

```text
1. sm   = softmax(x @ cond_v)                  // x: [768], cond_v: [768, 8] -> sm: [8]
2. cond = 1.0 + sm @ cond_u                    // cond_u: [8, 1024] -> cond: [1024]
3. z    = [x[0..768], 0.0; 256]                // zero-pad to hada_n = 1024
4. y    = kron_32x32(d1 * z, w1a, w1b)         // z reshaped [32, 32], einsum("ij,ik,jl->kl")
5. z    = silu(d2 * cond * gather(y, p1) + b2)
6. y    = kron_32x32(z, w2a, w2b)
7. z    = d3 * gather(y, p2)
8. y    = kron_32x32(z, w3a, w3b)
9. out  = (d4 * y)[0..768]                     // slice back to d_model = 768
```

This is the **only** kernel in `crates/whistle-engine/src/kernels.rs` with hardcoded `512` dimensions; all CQ2/CQ4 `qmat_vec`, batched `qmat_mat`, `mHC`, `ZCRMSNorm`, `RoPE`, and `engram_hash_row` kernels are already width-generic.

### 3.5 Engram Sites

Same FNV-style n-gram hash (`seed = 0x9E3779B9`, `prime = 0x01000193`) and 4-tap dilated causal conv (`dilation = 3`) as Whistle, with:
- `engram_sites = [3, 7, 11, 15, 19]` (5 sites)
- `engram_orders = [2, 3]` (2 orders), `engram_heads = 3` (`num_engram_tables = 6`, `stride = 3` when `engram_seed_heads == 0`)
- Table rows per site: `6 * 18,432 = 110,592` rows of `128` (`CQ2`).
- Concatenated lookup dimension: `6 * 128 = 768 == d_model`.
- An engram site only executes when its layer index is active in the selected ladder depth.

---

## 4. 20-Layer Intelligence Ladder (`--depth N`)

Every depth `N ∈ 2..=20` is a trained subnetwork. The runtime selects blocks using **endpoint-preserving bisection**: start with `[0, num_layers - 1]`, then repeatedly insert the midpoint of the largest gap between selected blocks, breaking ties to the left.

Priority order for `num_layers = 20`:

```rust
pub const NEEDLE3_LADDER_ORDER: [usize; 20] = [
    0, 19, 9, 14, 4, 6, 11, 16, 2, 7, 12, 17, 1, 3, 5, 8, 10, 13, 15, 18,
];
```

Depth `N` takes `NEEDLE3_LADDER_ORDER[..N]` sorted in ascending order:

| Depth `N` | Active Blocks | Active Engram Sites | Active Global Attn Layers | Approx. Paged Weights (`mmap`) |
|---:|---|---|---|---:|
| `2` | `0, 19` | `19` (1/5) | `19` | ~9.3 MB |
| `4` | `0, 9, 14, 19` | `19` (1/5) | `9, 14, 19` | ~10.4 MB |
| `8` | `0, 4, 6, 9, 11, 14, 16, 19` | `11, 19` (2/5) | `4, 9, 14, 19` | ~16.6 MB |
| `12` | `0, 2, 4, 6, 7, 9, 11, 12, 14, 16, 17, 19` | `7, 11, 19` (3/5) | `4, 9, 14, 19` | ~22.9 MB |
| `16` | `0..=9, 11, 12, 14, 16, 17, 19` | `3, 7, 11, 19` (4/5) | `4, 9, 14, 19` | ~29.1 MB |
| `20` | `0..=19` | `3, 7, 11, 15, 19` (5/5) | `4, 9, 14, 19` | 35.3 MB |

Pre-sliced archives created via `cactus build --layers N` rewrite `num_layers` and surviving `engram_sites` / `global_mask_lo` in the header and require no runtime slicing logic.

---

## 5. Probe Heads, Confidence Gate & Tool Retrieval

### 5.1 Confidence Head & Dual-Signal Gating (`probe_pool`)

Collect residual representations `cells` of shape `[T, L + 1, D]` (`L + 1 = 21`: input embedding + lane-averaged output after each of the 20 blocks; `D = 768`) over the full finished `<tool_call>[...]</tool_call>` sequence. With `K = 4` probes per row and `Q = 4` cross-layer queries:

```text
1. scores[l, k, t] = dot(cells[t, l], probes[l, k]) / sqrt(D)     // mask padding to -inf
2. r[l, k]         = sum_t softmax_t(scores[l, k, t]) * cells[t, l]
3. r[l, k]         = rms_unit(r[l, k]) * gain[l, k]
4. u[q, l, k]      = dot(r[l, k], query[q]) / sqrt(D) + row_bias[q, l, k]
                     // mask inactive ladder rows (row_keep[l] == 0) to -inf
5. w[q, (l, k)]    = softmax_{l,k}(u[q, l, k])
6. pooled[q]       = sum_{l,k} w[q, (l, k)] * r[l, k]             // flatten -> [Q * D] = [3072]
```

For **`confidence_head`** (`code = 2`), `libcactus` / `needle-engine` computes a **dual-signal confidence** score:
- `head_confidence = sigmoid(dot(pooled, proj[0]) + bias[0])` (`proj: CQ4[1, 3072]`, `bias: FP16[1]`)
- `min_allowed_call_token_prob` = minimum softmax probability (over the grammar-allowed vocabulary) across all emitted tokens inside `<tool_call>[...]</tool_call>`
- `confidence = min(head_confidence, min_allowed_call_token_prob)`

**Built-in `0.10` engine floor & `suppressed_calls`:**
- Any decoded call whose combined `confidence < 0.10` is withheld from `tool_calls` (returning `[]` to the caller) and recorded in `suppressed_calls` for observability and downstream confirmation/refusal logic.
- **Interaction with `triggers` vs. contradiction gates:** When a tool's `"triggers"` regex matches a non-negated utterance, the grammar narrows to matched tools, enforces `min_calls = 1`, and **bypasses** the `0.10` confidence floor (`!opts.triggered`). Post-decode contradiction and grounding gates (§6.3: negation withholding, numeric span grounding, enum grounding, and `default` restoration) still run and always take precedence over `triggers`—withholding calls on negated utterances or ungrounded numeric/enum arguments rather than allowing a trigger match to force an invalid execution.

### 5.2 Retrieval Without a Contrastive Embedding Head

The shipped `needle3.cact` (`c95d25b4`) **does not contain an `embedding_head` (`code = 1`)**—only `confidence_head` (`code = 2`).
- Check `heads.manifest` at load time; never assume a contrastive head exists.
- **Workaround (`cactus_embed`)**: L2-normalize the 3,072-float `pooled` vector from `confidence_head` (`pooled / sqrt(sum(pooled^2) + 1e-12)`). This provides a free, deterministic embedding for cosine shortlisting across large tool/entity catalogs.
- **Why shortlisting matters for Home Assistant**: Needle 3 was trained on small tool sets; upstream documents that **accuracy degrades past roughly ~24 tools**. For Home Assistant, keep the tool set small (~5–15 Assist tools) and shortlist exposed entities/areas per turn (combining lexical matching with probe-pool embeddings).

---

## 6. Tokenizer & Wire Prompt Contract

### 6.1 Special Tokens (`0..=15`)

| ID | Token | Purpose |
|---:|---|---|
| `0` | `<pad>` | Padding |
| `1` | `</s>` | End of sequence |
| `2` | `<s>` | Beginning of sequence (prepended to prompt) |
| `3` | `<unk>` | Unknown piece |
| `4` | `<|im_start|>` | Turn open |
| `5` | `<|im_end|>` | Turn close |
| `6` | `<think>` | Reasoning open (forced as first generated token) |
| `7` | `</think>` | Reasoning close |
| `8` | `<tools>` | Tool JSON array open |
| `9` | `</tools>` | Tool JSON array close |
| `10` | `<tool_call>` | Tool call JSON array open |
| `11` | `</tool_call>` | Tool call JSON array close |
| `12` | `<tool_result>` | Tool execution result open |
| `13` | `</tool_result>` | Tool execution result close |
| `14` | `<context>` | Context open |
| `15` | `</context>` | Context close |

The embedded `RAW` tensor `#580` (`109,140` bytes) holds the `SentencePiece` BPE table (same format as `whistle.cact`).

### 6.2 Prompt Layout, `system` Facts Contract & Prefix KV Caching

Build and prefill the static prefix **once per active tool set** and cache its KV state (`PrefixKvCache`) across user utterances:

```text
<s><|im_start|>system
date: 2026-09-18 Fri 09:41; location: living room<|im_end|>
<|im_start|>user
<tools>[{"name":"set_lights","description":"...","parameters":{...}}]</tools>
```

- **`system` facts contract**: The optional `system` turn carries **only** semicolon-separated `key: value` session facts (`date: YYYY-MM-DD Weekday HH:MM; location: <room>`)—never prose instructions or persona text.
- **Tool serialization & preserved schema metadata**: Tools are rendered as a **single minified JSON array**. Parameter-level `description`, `default`, `minimum`/`maximum`, `minLength`/`maxLength`, `minItems`/`maxItems`, `pattern`, and `format` are preserved in `<tools>[...]</tools>` so the model sees full parameter semantics and `ToolCallGrammar` can enforce schema bounds.
- **OpenAI tool normalization & `"triggers"` extraction**:
  1. Unwrap `{"type": "function", "function": {...}}` wrappers.
  2. Convert tool names and property names to `snake_case`, recording an alias table so returned calls restore the original names expected by Home Assistant (e.g., `HassTurnOn`).
  3. Extract optional `"triggers"` regex patterns before serializing `<tools>` and **strip `"triggers"` from the wire JSON** so `PrefixKvCache` stays 100% invariant across utterances.
- **Turn suffixes**:
  - First user turn (continues open `user` block): `\n<utterance><|im_end|>\n<|im_start|>assistant\n`
  - Follow-up user turn: `\n<|im_start|>user\n<utterance><|im_end|>\n<|im_start|>assistant\n`
  - Tool result turn: `\n<|im_start|>tool\n<tool_result><json></tool_result><|im_end|>\n<|im_start|>assistant\n`

### 6.3 Generation Format, `ToolCallGrammar`, `triggers` & Post-Decode Grounding

- The model generates: `<think><one-line derivation></think>\n<tool_call>[...]</tool_call>`
- **Empty list `[]`** signals refusal / no matching tool call.
- Force token `6` (`<think>`) as the first generated token of every assistant turn.
- **Schema-compiled `ToolCallGrammar`**: After `<tool_call>` (token `10`), constrain sampling with a byte-level grammar compiled from the declared JSON tool schemas—guaranteeing syntactically valid JSON that strictly obeys tool names, required fields, types, enums, `minimum`/`maximum`, `minLength`/`maxLength`, `minItems`/`maxItems`, `pattern`, and `format`, with a **20-char numeric literal cap**, a **64-item default array cap**, and **up to 4 tool calls per turn**.
- **`"triggers"` grammar narrowing**: Extracted `"triggers"` regexes are matched case-insensitively against the user utterance at decode time. When one or more tools match on a non-negated utterance, `ToolCallGrammar` narrows the allowed tool set to the matched tools and enforces `min_calls = 1`.
- **Post-decode grounding & contradiction gates**: After decoding `<tool_call>[...]</tool_call>`, generic schema-driven verification checks run before returning calls:
  - **Negation withholding**: Utterances expressing negation/cancellation withhold contradicted calls rather than executing them.
  - **Standalone numeric span grounding**: Decoded numeric arguments must correspond to a standalone numeric span in the user utterance—substrings of larger numbers never ground an argument (e.g., `72` never grounds `2`, and `150` never grounds `15`).
  - **Word-boundary enum grounding**: Enum values are checked on word boundaries so incidental substrings never ground an enum (e.g., `"off"` never matches `"office"`).
  - **Single-option enum snapping**: When an enum parameter has `>= 2` options and the user utterance mentions **exactly one** of those options (matching whole words, with `_` equivalent to `' '`), snap the parameter to that mentioned option.
  - **Schema `default` restoration**: When a valid call omits a parameter that declares a schema `default` (or after an ungrounded optional argument is dropped), the engine restores the declared `default`.

---

## 7. Parity & Acceptance Testing

Per [Porting Needle 3](https://cactuscompute.com/blog/porting-needle), validate against the **float32 reference with simulated CQ2/CQ4 + int8 activations/KV (`quant=True`)**—*not* raw `bfloat16` relative error (near-zero logits inflate relative error artificially):

1. **Tokenizer parity**: Encoded token IDs match `RefTokenizer` / official runtime byte-for-byte on special tokens, minified tool JSON, Unicode, and punctuation.
2. **Logit parity**: Final-position 8,192-way logits achieve **cosine similarity > `0.999`** and identical top-1 token against the quantized float32 oracle across the test prompt set (including `turn on the kitchen lights` with `set_lights` and representative Home Assistant Assist prompts).
3. **End-to-end tool-call parity**: Identical parsed JSON tool calls (and refusal `[]` cases) to the official `cactus` runtime across greedy decode and grammar-constrained decode at multiple ladder depths (`L=8, 12, 16, 20`).

---

## 8. Implementation Plan & Reuse Map (vs. `whistle-engine`)

### 8.1 Code Reuse Audit

| Existing Module | Status for Needle 3 | Notes |
|---|---|---|
| `crates/whistle-engine/src/kernels.rs` (CQ2/CQ4 `qmat_vec`, batched `qmat_mat`, `mHC`, `ZCRMSNorm`, `RoPE`, `engram_hash_row`, `fake_quant8`, `softmax`, `sigmoid`) | **Reuse directly** | Move to `crates/cact-core`. Zero hardcoded `n_groups` assumptions (`768 = 6*128`, `3072 = 24*128`). |
| `kernels.rs::hada_mlp` (`kron_16x32`, `hada_cond_v`, `hada_cond_u`) | **Extend** | Currently specialized for `d_model = hada_n = 512`. Add `d_model = 768, hada_n = 1024` (`kron_32x32` + zero-pad/slice) with SIMD paths (`AVX2+FMA`, `SSE4.1`, `NEON`). |
| `kernels.rs::mhc_begin` | **Minor parameter** | Accept explicit `lane_idx` (`sub_pos % 4` when ladder-sliced vs. `layer % 4` at full depth). |
| `crates/whistle-engine/src/cact.rs` | **Extract & generalize** | Move header, codebook, directory, `QMat`, `BlockWeights`, `MhcWeights`, `EngramWeights`, and BPE tokenizer to `crates/cact-core`. Drop hardcoded `num_tensors == 681`; branch after `final_norm` for `audio.manifest` vs. `heads.manifest`. |
| `crates/whistle-engine/src/decoder.rs` | **Reuse pattern** | Needle 3 uses the same block math without cross-attention, plus sliding-window attention (`1024`) and multi-token batched prefill via `qmat_mat`. |
| `crates/quickwah/src/ha_keywords.rs` | **Extract to `ha-client`** | Single WebSocket sync populates entity/area/alias registry for STT keyword biasing, `hassil` aliases, *and* Needle entity/tool shortlisting. |
| `crates/quickwah/src/wyoming.rs` | **Keep / extract to `wyoming`** | Reusable later for TTS and server-side Wake Word. |

### 8.2 Phased Rollout

1. **Phase 1 — Extract `crates/cact-core` & generalize `hada_mlp`**
   - Extract `.cact` container parsing, tokenizer, and SIMD kernels with **zero regression** on existing `whistle-engine` parity tests and NAS benchmarks.
   - Add `d_model = 768, hada_n = 1024` (`kron_32x32`) scalar + SIMD (`AVX2+FMA`, `SSE4.1`, `NEON`) paths.
   - Add `heads.manifest` parsing and `ProbeHeadWeights` loader.
2. **Phase 2 — `crates/needle-engine` forward pass & parity**
   - Implement decoder stack with `sliding_window=1024` ring-buffer KV cache on local layers and full causal cache on global layers (`4, 9, 14, 19`).
   - Implement batched prompt prefill (`qmat_mat`) + single-token greedy decode + 20-layer dynamic `--depth` ladder.
   - Pin golden test fixtures and verify tokenizer parity + logit cosine `> 0.999` against the quantized float32 reference.
3. **Phase 3 — Prefix KV cache, confidence head & grammar constraints**
   - Cache prefilled KV state for the `<tools>...</tools>` prefix across utterances (avoids re-prefilling tool schemas on every voice command).
   - Implement `probe_pool` for `confidence_head` gating and `cactus_embed` tool shortlisting.
   - Add a pure-Rust byte-level JSON-schema grammar state machine to mask invalid logits after `<tool_call>`.
4. **Phase 4 — Home Assistant Conversation Agent integration**
   - Implement an OpenAI-compatible `/v1/chat/completions` HTTP endpoint (supporting tool calls + `snake_case` alias restoration) so Home Assistant routes voice commands directly to Needle 3 in **hassil-free AI-only mode** (`prefer_local_intents` off by default).
   - Add entity/tool shortlisting against the synced HA registry (keeping prompts under ~16–20 tools/entities for accuracy and 100% prefix KV cache hits).
   - Add fast templated confirmation replies after tool execution so simple commands skip a second autoregressive pass (falling back to natural reply formatting only for query/state intents).
5. **Phase 5 — Packaging & low-end benchmarking**
   - Benchmark latency (prefill, cached-prefix turn, decode tok/s), CPU-s, and RSS on Celeron J4125 and Raspberry Pi across ladder depths (`L=4, 8, 12, 16, 20`).
   - Add feature-gated `[[bin]]` targets (`quickwah`, `quickwah-stt`, `quickwah-agent`, `quickwah-tts`) and multi-target `Dockerfile` stages (`all`, `stt`, `agent`, `tts`) shipping `FROM scratch`, non-root, baseline x86-64 + ARM64 images.
