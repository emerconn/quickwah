# Cactus Whistle Technical Specification

Byte-level specification for a 100% pure-Rust implementation of **Cactus Whistle** (`Cactus-Compute/whistle`, 16.9 MB `whistle.cact`).

Cross-checked against:
- Cactus Compute official documentation: [Whistle](https://cactuscompute.com/blog/whistle), [Porting Whistle](https://cactuscompute.com/blog/porting-whistle), [Porting Needle 3](https://cactuscompute.com/blog/porting-needle)
- Official `cactus-compute==4.3.1` Python reference (`cactus/model/export.py`, `cactus/model/whistle.py`, `cactus/model/config.py`) and native runtime (`cactus_runtime` 4.2.2)
- Direct binary inspection of `whistle.cact`
- MIT-licensed pure-Rust reference `AlexandrosGiann/Cactus_Whistle-Pure_Rust`

---

## 1. Model Artifact Provenance

| Field | Value |
|---|---|
| Hugging Face Repo | `Cactus-Compute/whistle` |
| Download URL | `https://huggingface.co/Cactus-Compute/whistle/resolve/88cb00eeb8928ddbcd410b491584f938ba030b07/whistle.cact` |
| Pinned Revision (Commit SHA) | `88cb00eeb8928ddbcd410b491584f938ba030b07` |
| Local Path | `models/whistle.cact` |
| Exact File Size | `16,919,407` bytes (~16.14 MiB / 16.92 MB) |
| SHA-256 | `b6e02f048568ac5d01a2042556c658061e699acbc0aa2a1439f52f3d461dffeb` |
| License | Apache-2.0 |
| `config.json` summary | `model_type: "whistle"`, `weights_version: "2.0.0"`, `engine: "Cactus-Compute/needle3"`, `languages: ["en", "de", "fr", "es", "it", "nl", "pl"]`, `sample_rate: 16000`, `max_audio_seconds: 30`, `encoder_frame_ms: 80`, `quantization: {method: "cactus-quants", group_size: 128}` |

---

## 2. `.cact` Binary Container Format

All multi-byte values are **little-endian**. All tensor data blobs are **64-byte aligned** (zero-padded between blobs).

```text
Offset 0          : Header         (196 bytes = 49 x 4-byte fields)
Offset 196        : Codebooks      (codebook_len * 4 bytes = 28 * 4 = 112 bytes)
Offset 308        : Directory      (num_tensors * 44 bytes = 681 * 44 = 29,964 bytes)
Offset 30,272     : Tensor Blobs   (64-byte aligned payloads up to EOF 16,919,407)
```

### 2.1 Header Struct (196 bytes, `<48If`)

| Word | Byte Offset | Field Name | Type | `whistle.cact` Value | Notes |
|---:|---:|---|---|---:|---|
| 0 | 0 | `tag` | `u32` | `0x05E12A84` | Magic/version tag for Needle 3 / Whistle (reject `0x05E12A83` Needle 2) |
| 1 | 4 | `num_tensors` | `u32` | `681` | Total directory entries (assert exact count for Whistle) |
| 2 | 8 | `codebook_len` | `u32` | `28` | Number of `f32` centroids following header |
| 3 | 12 | `kv_window` | `u32` | `0` | Trained KV window (`0` = full context) |
| 4 | 16 | `kv_bits` | `u32` | `8` | KV-cache quantization width (`8` = symmetric int8) |
| 5 | 20 | `vocab` | `u32` | `8199` | Total vocab (`8192` text pieces + `7` language tags) |
| 6 | 24 | `out_vocab` | `u32` | `0` | Tied output head slice (`0` = full `vocab`) |
| 7 | 28 | `d_model` | `u32` | `512` | Model width (shared by encoder & decoder) |
| 8 | 32 | `num_heads` | `u32` | `8` | Query heads (encoder & decoder) |
| 9 | 36 | `num_kv_heads` | `u32` | `2` | KV heads for GQA self-attention (`8q:2kv`, group rep = 4) |
| 10 | 40 | `num_layers` | `u32` | `8` | Decoder layer count |
| 11 | 44 | `qk_head_dim` | `u32` | `48` | Q and K head dimension |
| 12 | 48 | `v_head_dim` | `u32` | `64` | V head dimension (`num_heads * v_head_dim = 512`) |
| 13 | 52 | `max_seq_len` | `u32` | `320` | Decoder context cap (max generated tokens = `319`) |
| 14 | 56 | `hada_n` | `u32` | `512` | Monarch Hadamard MLP width (`1 << (d_model - 1).bit_length()`) |
| 15 | 60 | `mhc_lanes` | `u32` | `4` | Decoder mHC residual lane count |
| 16 | 64 | `sliding_window` | `u32` | `0` | `0` = full causal attention on every decoder layer |
| 17 | 68 | `global_mask_lo` | `u32` | `0` | Bitmask of full-attention layers `0..31` |
| 18 | 72 | `global_mask_hi` | `u32` | `0` | Bitmask of full-attention layers `32..63` |
| 19 | 76 | `qkv_conv_taps` | `u32` | `3` | Decoder causal conv taps on Q/K/V (encoder has 0 taps) |
| 20 | 80 | `engram_slots` | `u32` | `18432` | Hash table slots per engram table |
| 21 | 84 | `engram_sub_dim` | `u32` | `128` | Sub-dimension per engram table |
| 22 | 88 | `num_engram_tables` | `u32` | `4` | `len(orders) * engram_heads` (`2 * 2 = 4`; `4 * 18432 = 73728` rows) |
| 23 | 92 | `engram_conv_taps` | `u32` | `4` | Dilated causal conv taps on engram values |
| 24 | 96 | `engram_conv_dilation` | `u32` | `3` | Dilation factor (`max(engram_orders)`) |
| 25 | 100 | `engram_seed_heads` | `u32` | `0` | Seed stride (`0` -> default to `engram_heads = 2`) |
| 26 | 104 | `num_engram_orders` | `u32` | `2` | Active count in `engram_orders[4]` |
| 27..30 | 108..120 | `engram_orders[4]` | `[u32; 4]` | `[2, 3, 0, 0]` | N-gram orders (`2` and `3`) |
| 31 | 124 | `num_engram_sites` | `u32` | `2` | Active count in `engram_sites[16]` |
| 32..47 | 128..188 | `engram_sites[16]` | `[u32; 16]` | `[3, 7, 0, ...]` | Decoder layer indices where engrams fire (`3` and `7`) |
| 48 | 192 | `rope_theta` | `f32` | `100000.0` | RoPE base frequency |

### 2.2 Codebooks Layout (Offset 196..308, 28 × `f32`)

Shared Lloyd-Max unit-sphere centroids for group size 128, concatenated as `cb2[4] | cb3[8] | cb4[16]`:

- **CQ2 (`cb[0..4]`)**: `[-0.13317214, -0.03990209, 0.04003528, 0.13346045]`
- **CQ3 (`cb[4..12]`)**: `[-0.18926136, -0.11788499, -0.06614969, -0.02101346, 0.02210103, 0.06678507, 0.11826207, 0.18982603]`
- **CQ4 (`cb[12..28]`)**: `[-0.23953155, -0.18070605, -0.14095794, -0.10901255, -0.08151297, -0.05652765, -0.03293915, -0.01011611, 0.01271080, 0.03570792, 0.05945826, 0.08497702, 0.11274162, 0.14469692, 0.18423900, 0.24227370]`

Always read centroids from the file header rather than hardcoding.

### 2.3 Nameless Tensor Directory Entry (44 bytes, `<BBHIIIIQQII`)

| Byte Offset | Field | Type | Notes |
|---:|---|---|---|
| 0 | `dtype` | `u8` | `1 = FP16` (IEEE 754 binary16), `2 = FP32`, `3 = CQ`, `4 = RAW` |
| 1 | `ndim` | `u8` | `0..=4` |
| 2 | `_pad` | `u16` | Always `0` |
| 4 | `shape[4]` | `[u32; 4]` | Valid entries are `shape[0..ndim]`; unused entries are `0` |
| 20 | `offset` | `u64` | Byte offset from start of file (64-byte aligned) |
| 28 | `nbytes` | `u64` | Payload size in bytes |
| 36 | `group_size` | `u32` | `128` for `CQ`, `0` otherwise |
| 40 | `bits` | `u32` | `2` or `4` for `CQ` (`whistle.cact`), `0` otherwise |

### 2.4 `audio.manifest` (Tensor #237, `FP32[13]`)

Its presence at index `1 + 27*num_layers + 9 + 2 + 4*num_engram_sites + 1 = 237` identifies a speech model:

| Index | Value (`f32`) | Meaning |
|---:|---:|---|
| 0 | `3246.0` | Audio manifest magic |
| 1 | `1.0` | Manifest version |
| 2 | `8192.0` | `text_vocab` (language tags are IDs `8192..=8198`) |
| 3 | `8.0` | `enc_layers` |
| 4 | `4.0` | `enc_lanes` |
| 5 | `9.0` | `conv_kernel` (encoder depthwise conv kernel size) |
| 6 | `128.0` | `stem_width` (stem channels) |
| 7 | `3.0` | `stem_stages` (3 stride-2 halvings -> 8× time/freq downsampling) |
| 8 | `80.0` | `mel_bins` |
| 9 | `16000.0` | `sample_rate` (Hz) |
| 10 | `512.0` | `n_fft` |
| 11 | `400.0` | `window_samples` (25 ms) |
| 12 | `160.0` | `hop_samples` (10 ms) |

### 2.5 Exact Positional Tensor Order (681 Tensors, Layer-Major)

All 2D weight matrices are stored **pre-transposed as `[out, in]`**.

| Indices | Count | Section / Tensor Name | Dtype | Shape | CQ Bits |
|---|---:|---|---|---|---:|
| `0` | 1 | `embedding` (also tied output head) | `CQ` | `[8199, 512]` | 4 |
| `1..=216` | 216 | **8 Decoder Blocks** (`27` tensors each, `base = 1 + 27*l`): | | | |
| `+0` | | `norm_in` (`ZCRMSNorm_0`) | `FP16` | `[512]` | - |
| `+1` | | `q_proj` | `CQ` | `[384, 512]` | 2 |
| `+2` | | `k_proj` | `CQ` | `[96, 512]` | 2 |
| `+3` | | `v_proj` | `CQ` | `[128, 512]` | 2 |
| `+4` | | `q_taps` | `FP16` | `[3, 384]` | - |
| `+5` | | `k_taps` | `FP16` | `[3, 96]` | - |
| `+6` | | `v_taps` | `FP16` | `[3, 128]` | - |
| `+7` | | `q_norm` | `FP16` | `[48]` | - |
| `+8` | | `k_norm` | `FP16` | `[48]` | - |
| `+9` | | `gate_proj` | `CQ` | `[512, 512]` | 2 |
| `+10` | | `out_proj` | `CQ` | `[512, 512]` | 2 |
| `+11` | | `post_norm` | `FP16` | `[512]` | - |
| `+12` | | `attn_gate` | `FP16` | `[1]` | - |
| `+13` | | `pre_hada` | `FP16` | `[512]` | - |
| `+14..+18` | | `d1, d2, b2, d3, d4` | `FP16` | `[512]` each | - |
| `+19..+24` | | `w1a, w1b, w2a, w2b, w3a, w3b` | `FP16` | `[16, 16]` / `[32, 32]` alternating | - |
| `+25` | | `cond_v` | `FP16` | `[512, 8]` | - |
| `+26` | | `cond_u` | `FP16` | `[8, 512]` | - |
| `217..=225` | 9 | **Decoder mHC**: `a_pre[8]`, `a_post[8]`, `a_res[8]`, `b_pre[8,4]`, `b_post[8,4]`, `b_res[8,4,4]` (`FP16`); `phi_pre[32,2048]`, `phi_post[32,2048]`, `phi_res[128,2048]` (`CQ4`) | `FP16`/`CQ` | see left | 4 |
| `226..=227` | 2 | `hada_p1`, `hada_p2` (shared Hadamard MLP permutations) | `FP32` | `[512]` each | - |
| `228..=235` | 8 | **2 Engram Sites** (sites `3` and `7`, `4` tensors each): `tables` (`CQ2 [73728, 128]`), `key_proj` (`CQ2 [512, 512]`), `value_proj` (`CQ2 [512, 512]`), `taps` (`FP16 [4, 512]`) | `CQ`/`FP16` | see left | 2 |
| `236` | 1 | `final_norm` (decoder) | `FP16` | `[512]` | - |
| `237` | 1 | `audio.manifest` | `FP32` | `[13]` | - |
| `238..=317` | 80 | **8 Decoder Cross-Attention Blocks** (`10` tensors each, `base = 238 + 10*l`): | | | |
| `+0` | | `cross_norm` | `FP16` | `[512]` | - |
| `+1` | | `q_proj` | `CQ` | `[384, 512]` | 2 |
| `+2` | | `k_proj` (8 heads, NO GQA!) | `CQ` | `[384, 512]` | 2 |
| `+3` | | `v_proj` (8 heads, NO GQA!) | `CQ` | `[512, 512]` | 2 |
| `+4` | | `gate_proj` | `CQ` | `[512, 512]` | 2 |
| `+5` | | `out_proj` | `CQ` | `[512, 512]` | 2 |
| `+6` | | `cross_q_norm` | `FP16` | `[48]` | - |
| `+7` | | `cross_k_norm` | `FP16` | `[48]` | - |
| `+8` | | `post_cross_norm` | `FP16` | `[512]` | - |
| `+9` | | `cross_gate` | `FP16` | `[1]` | - |
| `318` | 1 | `pe_gate` (value `-6.109375`) | `FP16` | `[1]` | - |
| `319..=662` | 344 | **8 Encoder Blocks** (`43` tensors each, `base = 319 + 43*l`): | | | |
| `+0..+5` | | `pre_hada_norm_0`, `ZCRMSNorm_0`, `post_attn_norm`, `conv_norm`, `conv_out_norm`, `pre_hada_norm` | `FP16` | `[512]` each | - |
| `+6..+10` | | `q_proj [384,512]`, `k_proj [96,512]`, `v_proj [128,512]`, `gate_proj [512,512]`, `out_proj [512,512]` | `CQ` | see left | 2 |
| `+11..+13` | | `q_norm [48]`, `k_norm [48]`, `attn_gate [1]` | `FP16` | see left | - |
| `+14..+15` | | `pw1 [1024, 512]`, `pw2 [512, 512]` | `CQ` | see left | 2 |
| `+16` | | `dw` (depthwise time conv, kernel 9) | `FP16` | `[9, 512]` | - |
| `+17..+29` | | `hadamard_mlp_0` (`13` tensors: `d1..d4`, `w1a..w3b`, `cond_v`, `cond_u`) | `FP16` | same as dec | - |
| `+30..+42` | | `hadamard_mlp` (`13` tensors: `d1..d4`, `w1a..w3b`, `cond_v`, `cond_u`) | `FP16` | same as dec | - |
| `663..=671` | 9 | **Encoder mHC**: `a_pre..b_res` (`FP16`), `phi_pre..phi_res` (`CQ4`) | `FP16`/`CQ` | same as dec | 4 |
| `672` | 1 | `encoder.final_norm` | `FP16` | `[512]` | - |
| `673..=678` | 6 | **Stem**: `w` (`FP16 [9,128]`), `dw_1` (`FP16 [9,128]`), `pw_1` (`CQ2 [128,128]`), `dw_2` (`FP16 [9,128]`), `pw_2` (`CQ2 [128,128]`), `out` (`CQ2 [512,1280]`) | `FP16`/`CQ` | see left | 2 |
| `679` | 1 | `mel` (precomputed filterbank `[bin, mel]`) | `FP32` | `[257, 80]` | - |
| `680` | 1 | `tokenizer` (SentencePiece BPE dump) | `RAW` | `[]` (`109,231` B) | - |

### 2.6 Cactus Quants (CQ2 / CQ4) & Walsh-Hadamard Math

For a logical `[out, in]` matrix with group size `G = 128`:
- `n_g = ceil(in / G)`, `in_pad = n_g * G`, `row_bytes = (in_pad * bits) / 8`.
- Blob layout:
  1. Packed indices: `out * row_bytes` bytes (row-major, **LSB-first** within each byte):
     - **CQ2**: 4 indices per byte: `b & 3`, `(b >> 2) & 3`, `(b >> 4) & 3`, `(b >> 6) & 3`.
     - **CQ4**: 2 indices per byte: `b & 15`, `(b >> 4) & 15`.
  2. Per-group L2 norms: `out * n_g` IEEE 754 `FP16` values (`out * n_g * 2` bytes).
  - Total size check: `out * row_bytes + out * n_g * 2 == nbytes`.

**Unnormalized Fast Walsh-Hadamard Transform (`fwht`)** on slice `a` of length `G = 128`:
```text
len = 1
while len < G:
    for i in (0, 2*len, 4*len, ...):
        for j in i..i+len:
            (a[j], a[j+len]) = (a[j] + a[j+len], a[j] - a[j+len])
    len *= 2
```
The orthonormal Hadamard matrix is `H = (1 / sqrt(G)) * FWHT` (`H^T = H`, `H^2 = I`).

**Engine int8 Matmul (`QMat::apply`)**:
Because `H` is orthogonal, `(w @ H) · (x @ H) = w · x`, so matmuls operate directly in the Hadamard-rotated domain without rotating the weights back!
1. Quantize the `bits`-width codebook once at load time:
   - `cb_scale = max(|cb[i]|) / 127.0`
   - `table[i] = floor(cb[i] / cb_scale + 0.5) as i8`
   - Pre-scale each group norm: `nf[r, g] = fp16_norm[r, g] * cb_scale`.
2. Quantize activation vector `x` (`Quantizer::set`) per group `gi` of `G = 128` (zero-padding tail if `dim < in_pad`):
   - `tmp = fwht(x_group) * (1 / sqrt(128))`
   - `mx = max(|tmp|)`, `s[gi] = mx / 127.0` (or `1.0` if `mx == 0`)
   - `q[gi, k] = clamp(round_away_from_zero(tmp[k] / s[gi]), -127, 127) as i8`
3. Output row `r`:
   - `out[r] = sum_{gi=0..n_g} (dot_i32(w_i8[r, gi], q[gi]) as f64) * nf[r, gi] * s[gi]`

**Row Dequantization (`QMat::row_float`, used for `embedding` lookup & `engram.tables` lookup)**:
For each group `gi`:
- `f[k] = table[idx[r, gi, k]] * nf[r, gi]`
- `fwht(&mut f)`
- `dst[gi*G + k] = f[k] / sqrt(G)` (truncated to `in`).

**Symmetric int8 Fake Quantization (`fake_quant8`, used on Q, K, V, and engram values)**:
- `mx = max(|x|)`; if `mx == 0`, no-op.
- `sc = mx / 127.0`; `x[i] = round_away_from_zero(x[i] / sc) * sc`.
- Note: `round_away_from_zero(y) = if y < 0 { -floor(0.5 - y) } else { floor(y + 0.5) }`.

### 2.7 SentencePiece BPE Tokenizer Format (Tensor #680, `RAW`, 109,231 bytes)

**Header (24 bytes, `<IIIIIBBH`)**:
- `n_pieces: u32` = `8199`
- `pad_id: u32` = `0` (`<pad>`)
- `eos_id: u32` = `1` (`</s>`)
- `bos_id: u32` = `2` (`<s>`)
- `unk_id: u32` = `3` (`<unk>`)
- `add_dummy_prefix: u8` = `0` (`false` in `whistle.cact`)
- `byte_fallback: u8` = `1` (`true` in `whistle.cact`)
- `_pad: u16` = `0`

**Records (`n_pieces` records in ID order, starting at byte 24)**:
- `score: f32` (4 bytes)
- `piece_type: u8` (1 byte): `0 = NORMAL`, `1 = UNKNOWN`, `2 = CONTROL`, `3 = USER_DEFINED`, `4 = BYTE`
- `surface_len: u16` (2 bytes)
- `surface: [u8; surface_len]` (UTF-8 bytes; for `BYTE`, formatted as `<0xNN>`)

**Special & Language Token IDs**:
- `0`: `<pad>` (`CONTROL`), `1`: `</s>` (`CONTROL`), `2`: `<s>` (`CONTROL`), `3`: `<unk>` (`UNKNOWN`)
- `4..=19`: `<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tools>`, `</tools>`, `<tool_call>`, `</tool_call>`, `<tool_result>`, `</tool_result>`, `<context>`, `</context>`, `<image>`, `</image>`, `<speech>`, `</speech>` (`USER_DEFINED`)
- `8192..=8198` (`USER_DEFINED`): `<|en|>`, `<|de|>`, `<|fr|>`, `<|es|>`, `<|it|>`, `<|nl|>`, `<|pl|>`

**Decode**:
1. For each token ID: skip if `piece_type` is `CONTROL` or `UNKNOWN`; if `BYTE`, push decoded hex byte `0xNN`; otherwise push raw UTF-8 piece bytes.
2. Decode buffer as UTF-8 (lossy) and replace `▁` (`U+2581`) with ASCII space `' '`.
3. If `add_dummy_prefix != 0` and result starts with `' '`, strip the single leading space. (In `whistle.cact`, `add_dummy_prefix == 0`; also strip leading space only if `add_dummy_prefix` is true—note: the model's first emitted token in Whistle does not start with `▁`.)

**Encode (needed for Aho-Corasick keyword biasing)**:
1. Replace `' '` with `▁` (`U+2581`); prepend `▁` only if `add_dummy_prefix != 0`.
2. Split around longest-matching `USER_DEFINED` markers.
3. On each non-marker segment, run greedy SentencePiece BPE: start with UTF-8 characters (`Vec<String>`), repeatedly merge the adjacent pair `(syms[j], syms[j+1])` whose concatenation exists in vocab with the **highest `score`** until no pair exists.
4. Map each resulting symbol to its piece ID; if missing and `byte_fallback != 0`, emit the `TK_BYTE` ID for each UTF-8 byte; else emit `unk_id`.

---

## 3. Audio Frontend & Silence Gate

Input: 16 kHz mono `f32` PCM in `[-1.0, 1.0]`. Up to 30 s (`480,000` samples) is processed in one pass.

1. **Short-clip padding**: If `pcm.len() < 400`, zero-pad to length `400`.
2. **Sample sanitization**: Any sample where `!(x > -65536.0 && x < 65536.0)` (catches `NaN`, `±Inf`, and `|x| >= 65536.0`) is treated as `0.0`.
3. **Level gain**:
   - Split into `k = pcm.len() / 320` non-overlapping blocks of `320` samples (`2 * hop` = 20 ms).
   - Compute RMS of each block in `f64` (using sanitized samples), store as `f32`.
   - Sort RMS values ascending; select element at index `floor((k - 1) as f32 * 0.99)` (selection, **not** interpolated percentile).
   - If `q > 1e-6`, `gain = 0.1 / q`; else `gain = 1.0`. (If `k == 0`, `gain = 1.0`.)
4. **Framing & Symmetric Hann Window**:
   - Number of feature frames: `T = pcm.len() / 160` (30 s -> `3,000` frames).
   - Frame `t` covers sample indices `[160 * t - 200, 160 * t + 200)` (400 samples), with **zero padding** outside `[0, pcm.len())` (NOT reflect padding).
   - Window: **symmetric** Hann of length 400: `w[i] = 0.5 - 0.5 * cos(2 * pi * i / 399)` for `i in 0..400` (NOT periodic).
   - Multiply `gain * sample * w[i]`, zero-pad to `n_fft = 512`.
5. **512-point Real FFT & Power Spectrum**:
   - Compute 512-point FFT; power spectrum `pow[b] = re[b]^2 + im[b]^2` for `b in 0..=256` (257 bins, no sqrt).
6. **Mel Filterbank (All 80 Bands)**:
   - Multiply `pow[0..257]` by the shipped FP32 filterbank matrix (tensor #679, shape `[257, 80]`, Slaney mel scale `0..8000 Hz`): `e[c] = sum_b fb[b, c] * pow[b]`.
   - **Important**: Features use **all 80 mel bands**. The 250–3500 Hz band mentioned in the launch blog is **only** used for the silence gate below.
7. **Log Compression**:
   - `feat[t, c] = ln(e[c] + 2^-24)` where `2^-24 = 5.960464477539063e-8`.
8. **Per-Channel CMVN**:
   - For each mel channel `c in 0..80` over `t in 0..T`:
     - `mean = sum_t feat[t, c] / T`
     - `std = sqrt(sum_t (feat[t, c] - mean)^2 / max(T, 2) - 1)` (sample std, `N - 1` denominator)
     - `feat[t, c] = (feat[t, c] - mean) / (std + 1e-5)`
9. **Silence Gate (250–3500 Hz Band)**:
   - Identify mel channels `c` whose entire non-zero support `[lo[c], hi[c])` satisfies `lo[c] * (16000 / 512) >= 250.0` and `hi[c] * (16000 / 512) <= 3500.0`.
   - For each frame `t`, sum `band = sum_{c in band_lo..band_hi} e[c]` (linear power before log) and compute `db[t] = 10 * log10(band + 1e-30)`.
   - Sort `db` ascending; compute `range = db[floor((T-1) * 0.99)] - db[floor((T-1) * 0.10)]`.
   - If `T < 2` or `range < 5.0` dB: **return empty transcript `""` and empty language `""` without running stem/encoder/decoder**.

---

## 4. Shared Neural Building Blocks

### 4.1 Zero-Centered RMSNorm (`ZCRMSNorm`)
```text
inv = 1.0 / sqrt(mean(x^2) + 1e-6)
out[i] = (1.0 + scale[i]) * x[i] * inv
```
Unscaled RMSNorm (used on the mHC lane stream) omits `(1.0 + scale[i])`.

### 4.2 Multi-Lane Residual (`mHC`, 4 lanes, width 512)
The residual stream has shape `[lanes, width]` flattened to `2048` floats. At stack entry, the input vector `[512]` is copied identically into all 4 lanes.

At layer `l`:
1. **`mhc.begin(l, stream)`**:
   - `nx = rms_norm(stream, scale=None)` (over all `2048` floats).
   - `quant.set(&nx)`
   - `pre  = phi_pre[l*4 .. (l+1)*4]  @ nx` (`4` floats)
   - `post = phi_post[l*4 .. (l+1)*4] @ nx` (`4` floats)
   - `res  = phi_res[l*16 .. (l+1)*16] @ nx` (`16` floats)
   - `lane = l % 4`
   - For `i in 0..4`:
     - `h_pre[i]  = sigmoid(a_pre[l] * pre[i] + b_pre[l, i] + (4.0 if i == lane else -4.0))`
     - `h_post[i] = 2.0 * sigmoid(a_post[l] * post[i] + b_post[l, i] + (0.0 if i == lane else -4.0))`
   - Block input: `u[c] = sum_{i=0..4} h_pre[i] * stream[i, c]`.
   - `H_res` (`4×4` doubly-stochastic matrix via **20 rounds of log-domain Sinkhorn-Knopp**):
     - Initialize `K[i, j] = a_res[l] * res[i*4 + j] + b_res[l, i, j]`.
     - Repeat 20 times:
       - Subtract `logsumexp` of each row from that row.
       - Subtract `logsumexp` of each column from that column.
     - `H_res[i, j] = exp(K[i, j])`.
2. Run block on `x = u.clone()`.
3. **`mhc.finish(stream, x, u)`**:
   - `y = x - u`
   - `stream_new[i, c] = h_post[i] * y[c] + sum_{j=0..4} H_res[i, j] * stream[j, c]`.

At stack exit: take the **mean across the 4 lanes**, then apply `final_norm` (`ZCRMSNorm`).

### 4.3 Monarch Hadamard MLP (`HadaMlp`, width `N = 512`, factors `ba = 16, bb = 32`, rank `8`)
Given input `x[512]` and shared permutations `p1[512]`, `p2[512]`:
1. Conditioning gate:
   - `sm[r] = sum_{i=0..512} x[i] * cond_v[i, r]` for `r in 0..8`; apply `softmax(sm)`.
2. Kronecker matmul helper `kron(z, A[16,16], B[32,32])`:
   - Reshape `z` as `[16, 32]`; `out[k, l] = sum_{i,j} z[i, j] * A[i, k] * B[j, l]`.
3. Forward:
   - `y = kron(d1 * x, w1a, w1b)`
   - `c[i] = 1.0 + sum_{r=0..8} sm[r] * cond_u[r, i]`
   - `z[i] = silu(d2[i] * c[i] * y[p1[i]] + b2[i])`
   - `y = kron(z, w2a, w2b)`
   - `z[i] = d3[i] * y[p2[i]]`
   - `y = kron(z, w3a, w3b)`
   - `out[i] = d4[i] * y[i]`

### 4.4 Rotary Position Embedding (`RoPE`, `dim = 48`, `theta = 100,000.0`)
Split-half rotation (`half = dim / 2 = 24`):
- `freq[i] = 1.0 / theta^(2*i / dim)` for `i in 0..24`.
- At position `pos`: `angle = pos * freq[i]`; `(x[i], x[24+i]) = (x[i]*cos - x[24+i]*sin, x[24+i]*cos + x[i]*sin)`.

---

## 5. Convolutional Stem & Encoder

### 5.1 Convolutional Stem
Treats log-mel features `[T, 80]` as `[T, 80, 1]`. Every 3×3 conv has **stride 2, zero-padding 1 on all sides, no bias**, reducing `(T, F) -> (ceil(T/2), ceil(F/2))`. Stored kernel shape is `[9, 128]` with row index `3 * kt + kf`.

1. Stage 0: `conv3s2(in_c=1 -> 128, w)` -> `SiLU` (`[ceil(T/2), 40, 128]`)
2. Stage 1: depthwise `conv3s2(128, dw_1)` -> pointwise `pw_1` (`CQ2 [128, 128]`) -> `SiLU` (`[ceil(T/4), 20, 128]`)
3. Stage 2: depthwise `conv3s2(128, dw_2)` -> pointwise `pw_2` (`CQ2 [128, 128]`) -> `SiLU` (`[ceil(T/8), 10, 128]`)
4. Flatten each frame **channel-major**: `flat[10 * c + f] = x[t, f, c]` (`1280` floats), then project via `out` (`CQ2 [512, 1280]`).

30 s audio -> `3,000` mel frames -> `375` encoder frames (`80 ms` per frame).

### 5.2 Encoder (8 Macaron Blocks in 4 mHC Lanes)
All 8 encoder blocks always run (the ladder never slices the encoder). Inside each block `l`:
1. `mhc.begin(l)` -> `u`; `h = u`
2. Half-step Hadamard MLP 0: `h = h + 0.5 * hada0(ZCRMSNorm(h, pre_hada_norm_0))`
3. Bidirectional GQA Self-Attention (`8q:2kv`, `qk=48, v=64`, no conv taps):
   - Project `Q, K, V, gate` from `ZCRMSNorm(h, ZCRMSNorm_0)` via `CQ2` matmuls.
   - Per head: `Q <- fake_quant8(RoPE(ZCRMSNorm(Q, q_norm), t))`; `K <- fake_quant8(RoPE(ZCRMSNorm(K, k_norm), t))`; `V <- fake_quant8(V)`.
   - Full bidirectional attention over `0..T_enc` scaled by `1 / sqrt(48)`.
   - Multiply output by `sigmoid(gate)`, apply `out_proj` (`CQ2`), `ZCRMSNorm(..., post_attn_norm)`, then `h = h + sigmoid(attn_gate) * y`.
4. Convolution Module:
   - `p1 = pw1(ZCRMSNorm(h, conv_norm))` (`1024` floats); GLU: `glu[c] = p1[c] * sigmoid(p1[512 + c])`.
   - Depthwise 1D conv over time with kernel `dw[9, 512]`, zero-padding `4` on each side, **unflipped**: `cv[t, c] = sum_{kx=0..9} dw[kx, c] * glu[t + kx - 4, c]`.
   - `cv = silu(ZCRMSNorm(cv, conv_out_norm))`; `h = h + pw2(cv)`.
5. Second half-step Hadamard MLP: `h = h + 0.5 * hada(ZCRMSNorm(h, pre_hada_norm))`
6. `mhc.finish(stream, h, u)`

After layer 7: mean over 4 lanes -> `ZCRMSNorm(..., encoder.final_norm)` -> `[T_enc, 512]`. This tensor is the exact output of `embed()`.

---

## 6. Decoder & Dynamic Depth (Ladder)

### 6.1 Cross-Attention Memory Preparation (Once per Clip)
1. Add gated sinusoidal positional encoding to encoder output `enc[T_enc, 512]`:
   - `g = sigmoid(pe_gate)` (`pe_gate = -6.109375`, `g ≈ 0.002217`)
   - `w_i = exp(-i * ln(10000.0) / 255.0)` for `i in 0..256`
   - `mem[t, i] = enc[t, i] + g * sin(t * w_i)`
   - `mem[t, 256 + i] = enc[t, 256 + i] + g * cos(t * w_i)`
2. For each decoder layer `l in 0..8` and frame `t in 0..T_enc`:
   - `ck = ly.k_proj(mem[t])` (`384` = `8 * 48`, **no GQA grouping**)
   - `cv = ly.v_proj(mem[t])` (`512` = `8 * 64`, **no GQA grouping**)
   - Per head `h in 0..8`: `ck[h] <- fake_quant8(ZCRMSNorm(ck[h], cross_k_norm))` (no RoPE), `cv[h] <- fake_quant8(cv[h])`.

### 6.2 Per-Token Decoder Step (`pos = 0, 1, ..., 319`)
1. **Input**: `emb = embedding.row_float(token) * sqrt(512.0)`, replicated to all 4 mHC lanes.
2. **Engram Pre-computation** (for sites `3` and `7`):
   - `orders = [2, 3]`, `heads = 2`, `n_tables = 4`, `slots = 18432`, `sub = 128`, `stride = 2`.
   - For table `k in 0..4`: `oi = k / 2`, `h = k % 2`, `order = orders[oi]`.
     - If `pos + 1 < order`, sub-vector `e[k]` is zeros.
     - Else hash `tokens[pos], tokens[pos-1], ..., tokens[pos-(order-1)]`:
       ```rust
       let mut acc = 0x9E37_79B9u32.wrapping_mul((oi * stride + h + 1) as u32);
       for j in 0..order {
           acc = (acc ^ tokens[pos - j]).wrapping_mul(16_777_619);
       }
       acc ^= acc >> 15;
       let row = k * slots + (acc as usize % slots);
       ```
     - Dequantize `tables.row_float(row)` into `e[k*128 .. (k+1)*128]`.
   - Project `key = key_proj(e)`, `val = value_proj(e)`; apply `fake_quant8` to each **32-element chunk** of `val`, and cache `val` at `pos`.
   - Dilated causal conv (`n_taps = 4`, `dilation = 3`): `val_tapped[c] = sum_{p=0..4, pos >= 3*p} val_cache[pos - 3*p][c] * taps[p, c]`.
3. **For each active decoder layer `l`**:
   - `mhc.begin(l)` -> `u`; `x = u`.
   - **Engram injection** (if `l` is in `engram_sites`, i.e. `3` or `7`):
     - `dot = sum(u * key) / (sqrt(mean(u^2) + 1e-6) * sqrt(mean(key^2) + 1e-6))`
     - `alpha = sigmoid(dot / sqrt(512.0))`
     - `x = x + alpha * val_tapped`
   - **Causal Self-Attention** (`8q:2kv`, `qk=48, v=64`, 3-tap causal conv):
     - `h_norm = ZCRMSNorm(x, norm_in)`
     - Project raw `q[384], k[96], v[128]` and `gt[512]` via `CQ2`; cache raw `[q, k, v]` at `pos`.
     - 3-tap causal conv: `qv[c] = sum_{j=0..min(3, pos+1)} q_taps[j, c] * raw_q[pos - j][c]` (same for `k`, `v`).
     - Per head: `Q <- fake_quant8(RoPE(ZCRMSNorm(Q, q_norm), pos))`, `K <- fake_quant8(RoPE(ZCRMSNorm(K, k_norm), pos))`, `V <- fake_quant8(V)`. Cache `K`, `V`.
     - Causal attention over `0..=pos` scaled by `1 / sqrt(48)`; multiply by `sigmoid(gt)`, `out_proj`, `ZCRMSNorm(..., post_norm)`, `x = x + sigmoid(attn_gate) * y`.
   - **Gated Cross-Attention** (`8q:8kv`, `qk=48, v=64`, no RoPE):
     - `h_norm = ZCRMSNorm(x, cross_norm)`
     - `cq = cq_proj(h_norm)`, `c_gt = c_gate(h_norm)`.
     - Per head: `cq[h] <- fake_quant8(ZCRMSNorm(cq[h], cross_q_norm))`.
     - Attend over cached `cross.k[l]`, `cross.v[l]` (`0..T_enc`) scaled by `1 / sqrt(48)`; multiply by `sigmoid(c_gt)`, `c_out`, `ZCRMSNorm(..., post_cross_norm)`, `x = x + sigmoid(cross_gate) * y`.
   - **Hadamard MLP**: `x = x + hada(ZCRMSNorm(x, pre_hada))`.
   - `mhc.finish(stream, x, u)`.
4. **Output Logits**: mean over 4 lanes -> `ZCRMSNorm(..., final_norm)` -> tied `embedding` `CQ4` matmul -> `logits[8199]`.

### 6.3 Dynamic Depth (Ladder, `depth in 2..=8`)
Endpoint-preserving bisection over 8 decoder layers yields the priority order:
```text
[0, 7, 3, 5, 1, 2, 4, 6]
```
For `--audio-depth N` (`2 <= N <= 8`), keep the first `N` indices sorted ascending (e.g., depth 4 -> `[0, 3, 5, 7]`). Each surviving layer uses its **original** layer index `l` for `mHC` indexing and engram site matching (so an engram fires only when its layer is active).

---

## 7. Decoding, Beam Search, Loop Brake & Keyword Biasing

### 7.1 Prompt & Language Selection
1. Feed `<s>` (ID `2`) at `pos = 0`.
2. If `language` is `None` (auto-detect): pick `lang = argmax_{i in 0..7} logits[8192 + i]`. Otherwise validate against `["en", "de", "fr", "es", "it", "nl", "pl"]`.
3. Feed `lang_token = 8192 + lang` at `pos = 1` as the first input to the beam loop.

### 7.2 5-Beam Search
- Parameters: `beam_width = 5`, `per_beam = 6` (top-6 continuations), `max_len = max_seq_len - 1 = 319`, `text_vocab = 8192`.
- At each step (while `!beams.is_empty() && finished < 5`):
  1. For each live beam `b`, run `decoder.step(input)` where `input` is `beam.tokens.last()` (or `lang_token` on step 0).
  2. Slice logits to **text tokens only**: `lg = logits[0..8192]` (includes `</s>` = 1; excludes language tags `8192..8199`).
  3. Compute log-softmax over `0..8192`: `log_p[i] = lg[i] - (mx + ln(sum_j exp(lg[j] - mx)))`.
  4. Select the top-6 tokens per beam (applying keyword bias deltas if active — see §7.4).
  5. Sort all `beams.len() * 6` proposals descending by cumulative `score`.
  6. Walk proposals in order until `5` next live beams are collected:
     - If `token == </s>`: beam finishes (do NOT append `</s>`).
     - Else append `token`, check **loop brake** (§7.3) and `toks.len() >= 319`.
     - If finished (and `finished < 5`): compute length-normalized score `norm = score / max(toks.len(), 1)`; if `norm > best_score`, truncate loop if triggered and update `best`; increment `finished`. (Finished proposals do NOT occupy a live beam slot.)
     - Else push to `next` live beams.
- Return `best` transcript tokens (decoded via SentencePiece) and language string.

### 7.3 Loop Brake
At the end of `toks` (length `n`), for period `p in 1..=8`:
- If `n >= 4 * p` and `toks[c] == toks[c + p]` for all `c in (n - 4*p)..(n - p)`:
  - Terminate the beam and truncate `toks` to length `n - 3 * p` (keeping a single copy of the repeated unit).

### 7.4 Aho-Corasick Keyword Biasing
- Input phrases: newline-separated string (Python list joined by `\n`).
- For each phrase, generate up to 3 spellings: **as given**, **lowercase**, and **title case**.
- Tokenize each spelling twice with `RefTokenizer`:
  - **With leading space** (`" " + spelling`) -> valid at `toks.len() > 0` (mid-transcript).
  - **Without leading space** (`spelling`) -> valid only at `toks.len() == 0` (first word).
- Drop any spelling whose tokenization contains a special token (`CONTROL`, `UNKNOWN`, or `USER_DEFINED` / ID `>= 8192`).
- Compile remaining token sequences into an Aho-Corasick automaton.
- Each beam tracks its current automaton state and `accumulated_bonus: f64` (`0.0` at root).
- When scoring candidate `token`:
  - Advance automaton from the beam's state on `token` (respecting start-of-transcript vs mid-transcript patterns).
  - Each matched token depth adds **`+2.0`** to the beam's log probability (so depth `d` carries `+2.0 * d`).
  - If a token breaks/resets an incomplete match, **pay back the accumulated bonus** (`-accumulated_bonus` back to the new failure state's depth bonus).
  - Once a full phrase of `n` tokens completes, its `+2.0 * n` bonus is banked (no longer paid back).

### 7.5 Long Audio (>30 s) & Word Timestamps
- **Long audio**: Process in windows of up to 30 s (`480,000` samples). Official engine cuts at the last sentence end `>= 40%` in and `>= 0.5 s` before window end (or last word `>= 1.0 s` before end, or window end); quiet-pause splitting in the final 5 s is a simpler alternative when timestamps are not enabled.
- **Word timestamps**: Second teacher-forced pass over the chosen transcript collecting cross-attention weights from active decoder layers in the upper half of the stack (`layers >= num_layers / 2`), z-standardizing each head per frame across tokens, summing heads, and finding a monotonic alignment via DTW (`frame * 80 ms`, word starts on pieces beginning with `▁`).

---

## 8. Golden Oracle & Acceptance Criteria

Test fixtures and reference outputs live in `tests/fixtures/` and are generated by `scripts/generate_whistle_golden.py` using `cactus-compute==4.3.1` (Python 3.12 via `uv`).

| Fixture | Duration | Samples | Encoder Frames | Expected Default Transcript | Expected Language |
|---|---:|---:|---:|---|---|
| `jfk_short.wav` | 3.75 s | 60,000 | 47 | `"And so my fellow Americans."` | `"en"` |
| `jfk.wav` | 11.00 s | 176,000 | 138 | `"And so, my fellow Americans, ask not what your country can do for you, ask what you can do for your country."` | `"en"` |
| `silence.wav` | 1.00 s | 16,000 | 13 | `""` (silence gate) | `""` |

**Acceptance thresholds** (per Cactus Compute's `porting-whistle` guide):
1. **Tokenizer**: Exact piece count (`8199`), special IDs, and decoded text match.
2. **Encoder (`embed`)**: Exact frame count (`47`, `138`, `13`) and cosine similarity **> 0.999** against `tests/fixtures/*.embed.f32`.
3. **Decoder (`transcribe`)**: Exact text and language match against `tests/fixtures/golden.json` (auto-detect, forced `"en"`/`"pl"`, with keywords, and silence gate).

To regenerate golden fixtures:
```bash
uv venv --python 3.12 /tmp/cactus-venv
uv pip install --python /tmp/cactus-venv/bin/python cactus-compute
/tmp/cactus-venv/bin/python scripts/generate_whistle_golden.py
```

---

## 9. Streaming (`v0.2.0`)

### 9.1 Wyoming Streaming STT Wire Protocol (`OHF-Voice/wyoming`)

1. **Capability advertisement (`info` event)**:
   - `supports_transcript_streaming: bool` lives on **`AsrProgram`** (`asr[0].supports_transcript_streaming`, sibling of `name`, `models`, etc., NOT on `AsrModel`).
   - Set to `true` by default; set to `false` when `--stt-no-streaming` / `QUICKWAH_STT_STREAMING=false` is configured.
2. **Event schemas** (`wyoming.asr`):
   - `transcript-start`: `{"type": "transcript-start", "data": {"language": "en", "context": {...}}}` — both `language` and `context` are optional (omit `"data"` if empty). Echo `context` from client's `transcribe` event if provided.
   - `transcript-chunk`: `{"type": "transcript-chunk", "data": {"text": "<cumulative text so far>"}}` — `text` is required and carries the **entire transcript so far** (replaces previous chunk, NOT an additive delta). Optional `language` / `context`.
   - `transcript`: `{"type": "transcript", "data": {"text": "<final authoritative text>"}}` — optional `language` / `context`. Sent **after `audio-stop` and before `transcript-stop`** for backwards compatibility with Home Assistant's `wyoming/stt.py` and non-streaming clients.
   - `transcript-stop`: `{"type": "transcript-stop"}` — empty `data`, marks end of the streaming transcript sequence.
3. **Wire lifecycle**:
   - **Streaming enabled**: Client sends `transcribe` (opt) -> `audio-start` -> `audio-chunk`* -> `audio-stop`. Server emits `transcript-start` (lazily before first chunk or before final `transcript`) -> `transcript-chunk`* (each time committed text advances, deduplicated) -> (on `audio-stop`) `transcript` -> `transcript-stop`.
   - **Streaming disabled (`--stt-no-streaming` / `QUICKWAH_STT_STREAMING=false`)**: `info` advertises `supports_transcript_streaming: false`; server buffers audio and emits only `transcript` on `audio-stop` (`v0.1.0` behavior).
   - **Home Assistant compatibility**: HA's `wyoming/stt.py` sends all `audio-chunk`s then `audio-stop`, then reads events until `Transcript.is_type(event.type)`. Emitting a small number of `transcript-chunk`s (only on confirmed word growth) keeps buffered TCP writes tiny (<2 KB), and sending `transcript` before `transcript-stop` guarantees both legacy HA and streaming-aware clients work seamlessly.

### 9.2 Cactus Whistle 2-Pass Streaming Algorithm

Matches `cactus.stream()` (`cactus-compute==4.3.1`):

1. **Cadence & CPU budget** (tuned for 4-core Celeron J4125):
   - Sample-driven cadence (deterministic, no wall-clock sleeps in engine): wait until `min_audio_ms` (default `1000 ms` = `16,000` samples) before the first pass, then re-decode every `step_interval_ms` (default `1000 ms` = `16,000` new samples; clamped `>= 250 ms`).
   - Silence gate in `WhistleModel::transcribe` short-circuits silent buffers cheaply.
   - Server coalesces audio while an interim pass is in flight (at most 1 concurrent pass per utterance) and uses `try_acquire_owned()` on the concurrency semaphore for interim passes so interim work never starves a finishing utterance.
2. **2-Pass Local Agreement**:
   - Each pass re-transcribes the active window (`<= 30 s`), splits into whitespace words `cur_words`, and compares against `prev_words` using normalized stems (`to_lowercase()` + strip trailing `[.,!?;:]`).
   - Longest agreeing prefix `agree_len` beyond `committed_in_window` commits `cur_words[committed_in_window..agree_len]` (using the newer pass's surface form) into the immutable `confirmed_text`; `cur_words[agree_len..]` is `pending`.
   - Once auto-detected language produces non-empty text, lock it for the remainder of the session.
3. **>30 s Sliding Window Carry-Over**:
   - When the active window reaches `max_window_ms` (default `28,000 ms` = `448,000` samples, safely under `480,000` = 30 s), run a pass if un-decoded audio exists, commit remaining window words, retain `window_overlap_ms` (default `1500 ms` = `24,000` samples) at the tail, and deduplicate up to 3 overlapping boundary words against the new window's head.
4. **Finalization (`finish`)**:
   - On `audio-stop`, decode any remaining audio since the last pass (if total audio >= `100 ms`), commit the remaining tail, and return the complete transcript.

### 9.3 Rust Engine API (`whistle_engine::stream`)

Re-exported at crate root (`whistle_engine::{StreamConfig, StreamDelta, StreamSession}`):

```rust
pub struct StreamConfig {
    /// Minimum audio (ms) buffered before first interim pass (default: 1000).
    pub min_audio_ms: u64,
    /// New audio (ms) required between interim passes (default: 1000, min: 250).
    pub step_interval_ms: u64,
    /// Active window roll threshold (ms) before sliding-window carry-over (default: 28_000, max: 30_000).
    pub max_window_ms: u64,
    /// Tail audio overlap (ms) retained across window roll (default: 1500).
    pub window_overlap_ms: u64,
}

pub struct StreamDelta {
    /// Newly committed words from this pass (empty if only `pending` updated).
    pub committed: String,
    /// Cumulative confirmed (immutable) transcript across the whole stream so far.
    pub confirmed_text: String,
    /// Unconfirmed trailing hypothesis from the latest pass.
    pub pending: String,
    /// Detected or forced language (if known).
    pub language: Option<Language>,
    /// Wall-clock duration of this decode pass in milliseconds.
    pub pass_ms: u64,
}

impl StreamSession {
    pub fn new(
        model: Arc<WhistleModel>,
        opts: TranscribeOptions,
        config: StreamConfig,
        ws: InferenceWorkspace,
    ) -> Result<Self>;
    pub fn push_pcm_i16(&mut self, samples: &[i16]) -> Vec<StreamDelta>;
    pub fn push_pcm_f32(&mut self, samples: &[f32]) -> Vec<StreamDelta>;
    pub fn confirmed_text(&self) -> &str;
    pub fn language(&self) -> Option<Language>;
    pub fn finish(self) -> Result<String>;
    pub fn finish_with_workspace(self) -> Result<(Transcript, InferenceWorkspace)>;
    pub fn into_workspace(self) -> InferenceWorkspace;
}
```

### 9.4 CLI / Environment Tunables (`quickwah`)

| CLI Flag | Env Var | Default | Notes |
|---|---|---|---|
| `--stt-stream-interval-ms <MS>` | `QUICKWAH_STT_STREAM_INTERVAL_MS` | `1000` | Interim decode cadence in ms (`>= 250`). |
| `--stt-no-streaming` | `QUICKWAH_STT_STREAMING` | `true` (streaming on) | `QUICKWAH_STT_STREAMING=false` or `--stt-no-streaming` disables streaming and sets `supports_transcript_streaming: false`. |
