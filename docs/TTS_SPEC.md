# KittenTTS 2 Technical Specification

Technical specification and implementation plan for a 100% pure-Rust, CPU-only text-to-speech engine (`crates/tts-engine`) and Wyoming TCP TTS server (`quickwah-tts`), powered by **KittenTTS 2** (`kitten-tts-2-nano` and `kitten-tts-2-pico`).

Cross-checked against:
- Upstream repository: [`KittenML/KittenTTS`](https://github.com/KittenML/KittenTTS) (`docs/kitten-tts-2-tiny.md`, `docs/onnx-models.md`, `kittenml/kittentts2_tiny/torch_model.py`, `networks/{modules,istftnet_mini_2,custom_stft}.py`, `frontend/english.py`)
- Hugging Face artifacts: [`KittenML/kitten-tts-2-nano`](https://huggingface.co/KittenML/kitten-tts-2-nano) and [`KittenML/kitten-tts-2-pico`](https://huggingface.co/KittenML/kitten-tts-2-pico)
- Evaluated alternative: [`OHF-Voice/piper1-gpl`](https://github.com/OHF-Voice/piper1-gpl) (VITS) and [`rhasspy/piper-voices`](https://huggingface.co/rhasspy/piper-voices)
- Wyoming protocol: [`rhasspy/wyoming`](https://github.com/rhasspy/wyoming) and existing framing in `crates/quickwah/src/wyoming.rs`
- Workspace license & CI policy: `.cargo/deny.toml` and `AGENTS.md`

---

## 1. Architecture Evaluation & Selection

Issue [#117](https://github.com/emerconn/quickwah/issues/117) evaluated **Piper (`OHF-Voice/piper1-gpl`, VITS)** against **KittenTTS (`KittenML/KittenTTS`)** under `quickwah`'s core constraints: 100% pure Rust (no Python, no C/C++ FFI), baseline x86-64 + runtime SIMD dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`), `FROM scratch` container deployment, low RAM/latency on Celeron J4125 / Raspberry Pi, and strict `.cargo/deny.toml` compliance.

### 1.1 Candidate Comparison

| Criterion | Piper (`OHF-Voice/piper1-gpl`, VITS `low`/`medium`) | KittenTTS 2 Nano (`17M`) | KittenTTS 2 Pico (`7.2M`) |
|---|---|---|---|
| **Architecture** | VITS (`TextEncoder` + SDP splines + WaveNet flow + HiFi-GAN `ResBlock2`) | StyleTTS 2 / Kokoro-derived (`istftnet_mini_2`) | Same `istftnet_mini_2` (smaller widths) |
| **Sample rate** | 16 kHz (`low`) / 22.05 kHz (`medium`) | 24 kHz | 24 kHz |
| **Weight size (per lang)** | 63.2 MB FP32 (~16–32 MB custom INT8/FP16) | 67.9 MB FP32 / **17.4 MB INT8** / **8.8 MB INT4** | 29.0 MB FP32 / **8.0 MB INT8** / **4.0 MB INT4** |
| **English G2P** | Coupled to `espeak-ng` (C library, GPL-3.0); custom G2P risks phoneme drift | **Espeak-free**: Misaki + CMUdict + 0.75M BART | **Espeak-free**: Misaki + CMUdict + 0.75M BART |
| **License (code + weights + G2P)** | GPL-3.0 (`piper1-gpl` / `espeak-ng`); per-voice `MODEL_CARD` varies (CC0/CC-BY/NC) | **100% Apache-2.0** | **100% Apache-2.0** |
| **Analytical compute (2.0s HA reply)** | ~8.3 GFLOPs (`low`) / ~11.1 GFLOPs (`medium`) | ~12.8 GFLOPs | **~4.9 GFLOPs** |
| **Est. latency on Celeron J4125 (SSE4.1, 4c)** | ~450–700 ms (`low`) / ~600–900 ms (`medium`) | ~500–850 ms (RTF 0.25–0.43) | **~200–350 ms (RTF 0.10–0.18)** |
| **Est. latency on RPi 4 / RPi 5** | ~300–600 ms / ~100–200 ms | ~700–1,050 ms / ~280–430 ms | **~270–420 ms / ~110–170 ms** |
| **Est. pure-Rust RSS** | ~40–90 MiB | **~25–45 MiB** | **~20–35 MiB** |
| **Golden parity reference** | ONNX export + 10-bin rational quadratic spline SDP | Official PyTorch `torch_model.py` + FP32 `safetensors` | Official PyTorch `torch_model.py` + FP32 `safetensors` |
| **Languages** | 35+ (via `espeak-ng`) | 8 (`en` espeak-free; 7 others via `espeak-ng`) | 8 (`en` espeak-free; 7 others via `espeak-ng`) |

### 1.2 Why KittenTTS 2 (and Not Legacy v0.8 or Piper)

1. **KittenTTS 2 strictly dominates legacy `kitten-tts-nano-0.8`**: Legacy v0.8 (15M, 24.4 MB dynamic int8 ONNX) required `espeak-ng` and used dynamic activation quantization (`MatMulInteger`/`ConvInteger`) that upstream later abandoned due to spectral artifacts and non-finite outputs. KittenTTS 2 introduces weight-only INT8/INT4 quantization dequantized to FP32, removes `espeak-ng` for English, and publishes clean PyTorch `safetensors` + `torch_model.py`.
2. **Espeak-free English G2P**: Stock Piper voices are tightly coupled to `espeak-ng` (GPL-3.0 C library), which violates both the pure-Rust constraint and `.cargo/deny.toml`. KittenTTS 2 explicitly blocks `espeak-ng` on English (`block_espeak()`), using Misaki + CMUdict + a 0.75M-param BART model that is straightforward to run in pure Rust with zero pronunciation drift.
3. **One engine, two speed/quality tiers**: Both **Nano (17M)** and **Pico (7.2M)** share the exact same `istftnet_mini_2` graph, differing only in `config.json` dimensions. Pico delivers **~200–350 ms** synthesis for a typical 2-second Home Assistant reply on a non-AVX Celeron J4125, while Nano offers higher expressiveness on faster CPUs (RPi 5 / modern x86-64).
4. **100% Apache-2.0 and compact RSS**: Weights, code, voice packs, CMUdict, and BART G2P are all Apache-2.0. Memory-mapped INT8/INT4 weights keep total RSS at ~25–45 MiB, matching `quickwah-stt` (~32–53 MiB).

---

## 2. Model Artifacts, Formats & Quantization

| Model | Hugging Face Repo | Params | FP32 `safetensors` | INT8 Weight-Only | INT4 Weight-Only | Voices `.npz` |
|---|---|---:|---:|---:|---:|---|
| **KittenTTS 2 Nano (`en`)** | `KittenML/kitten-tts-2-nano` | 17M | 67.9 MB | 17.4 MB | 8.8 MB | 5.2 MB (10 EN voices: `Eleanor`, `Martha`, `Serena`, `Iris`, `Grace`, `Edith`, `Otis`, `Vincent`, `Max`, `Danny`) |
| **KittenTTS 2 Pico (`en`)** | `KittenML/kitten-tts-2-pico` | 7.2M | 29.0 MB | 8.0 MB | 4.0 MB | 2.1 MB (4 EN voices) |

### 2.1 Artifact Layout
- **`config.json`**: Hyperparameters selecting Nano vs. Pico dimensions (`TextEncoder` width/layers, `CustomAlbert` hidden/FFN/heads, `Decoder`/`Generator` channel widths, sample rate `24000`, vocab size `178`).
- **`model.safetensors`**: Official FP32 weights (zero-copy `mmap`-able in pure Rust via standard safetensors header parsing).
- **Quantized weight formats**:
  - **INT8**: Symmetric per-output-channel weight-only quantization, dequantized to FP32 during GEMM/Conv compute (`0.996–0.999` speaker similarity vs. FP32).
  - **INT4**: Symmetric block-128 weight-only quantization with FP16 scales (~1% sensitive weights retained at INT8), dequantized to FP32 during compute.
- **`voices.npz`**: Uncompressed/deflate ZIP of NumPy `.npy` arrays, one per named voice, each of shape `[510, 256]` (`f32`). At inference time, row index is selected by phoneme sequence length, producing a `256`-dim style vector split into timbre `sa = style[..128]` and prosody `sp = style[128..]`.

---

## 3. Selected Architecture: `istftnet_mini_2`

KittenTTS 2 is a non-autoregressive StyleTTS 2 / Kokoro-derived pipeline producing **24 kHz** mono audio at **40 Hz** base frame rate (600 samples per duration frame).

### 3.1 Inputs & Outputs
- **Inputs**:
  - `input_ids`: `[1, T]` (`i64`) — token IDs in `0..178` (Misaki IPA vocab with BOS/EOS `0`).
  - `style`: `[1, 256]` (`f32`) — split into `sa = style[:, :128]` (timbre) and `sp = style[:, 128:]` (prosody).
  - `speed`: scalar `f32` (default `1.0`).
- **Outputs**:
  - `waveform`: `[N]` (`f32`) in `[-1.0, 1.0]` at 24,000 Hz (converted to 16-bit signed LE PCM for Wyoming).
  - `durations`: `[T]` (`i64`) predicted frame counts per token.

### 3.2 Five Inference Modules

| Stage | Module | Nano (`17M`) | Pico (`7.2M`) | Key Ops |
|---|---|---|---|---|
| **1** | `TextEncoder` | `Embedding(178, 256)` → 3× (`Conv1d(k=5)` + `LayerNorm` + `LeakyReLU(0.2)`) → `BiLSTM(256, 128)` | `H=192`, `n_layer=2`, `BiLSTM(192, 96)` | `Embedding`, `Conv1d`, `LayerNorm`, `LeakyReLU`, `BiLSTM` |
| **2** | `CustomAlbert` (PL-BERT) + `bert_encoder` | 12-layer weight-tied (`num_hidden_groups=1`) ALBERT (`emb=128`, `hidden=768`, `ffn=2048`, 12 heads, `gelu_new`) → `Linear(768, 256)` | `hidden=384`, `ffn=1024`, 6 heads → `Linear(384, 192)` | `Embedding`, `Linear`, MHSA, `LayerNorm`, `GELU` |
| **3** | `ProsodyPredictor` | `DurationEncoder`: `n_layer`× (`BiLSTM(H+128, H/2)` + `AdaLayerNorm`) → `BiLSTM` → `Linear(H, 50)` + `sigmoid().sum(-1) / speed` → round/clamp(≥1) → hard alignment `aln`. `F0Ntrain`: shared `BiLSTM` → 2× (3× `AdainResBlk1d` w/ 2× upsample) → `F0`, `N` at 80 Hz. | Same structure with `H=192` | `BiLSTM`, `AdaLayerNorm`, `InstanceNorm1d` (`AdaIN1d`), `Conv1d`, `ConvTranspose1d`, nearest/linear interp |
| **4** | `Decoder` (`istftnet_mini_2`) | `F0_conv`/`N_conv` (`Conv1d(1,1,k=3,s=2)`) → `encode` + 4× `AdainResBlk1d` (last upsamples 2×, `up_ch=192`) | Same with `up_ch=128` | `Conv1d`, `AdaIN1d`, `LeakyReLU`, upsample |
| **5** | `Generator` (ISTFTNet) | `SourceModuleHnNSF` (`SineGen`, 8 harmonics + linear/tanh + Gaussian noise) → 2× `ConvTranspose1d` (rates `[10, 6]`, kernels `[20, 12]`) + 2× `AdaINResBlock1` (`k=3`, dilations `[1,3,5]`, **Snake1D** `x + (1/a)*sin²(a*x)`) + `noise_convs`/`noise_res` (`k=7, 11`) → `conv_post(k=7)` → `CustomSTFT` inverse (`n_fft=20, hop=5`) | Same with narrower channels | `ConvTranspose1d`, dilated `Conv1d`, `Snake1D`, `AdaIN1d`, `ReflectionPad1d`, `sin`/`cos`/`exp`/`atan2`, `cumsum` |

> **Zero FFT crate dependency**: `CustomSTFT` inverse (`n_fft=20, hop=5`) is implemented directly as two small `ConvTranspose1d` passes using precomputed DFT + Hann window basis weights, avoiding any external FFT dependency.

### 3.3 Runtime SIMD & `cact-core` Reuse

`crates/tts-engine` follows the same constraints as `whistle-engine` and `needle-engine`: sync, network-free, no C/C++ FFI, baseline x86-64 compilation with runtime dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`, scalar fallback).

- **Reused from `cact-core`**: Runtime CPU feature-detection pattern, `rayon` parallelism, and elementwise/vector f32 primitives (`dot_f32`, `axpy_f32`, `fma_slice_f32`, `sigmoid`, `softmax_inplace`, `fp16_to_f32`).
- **New SIMD kernels in `tts-engine`**:
  - Cache-blocked FP32 GEMM and `im2col` + GEMM for `Conv1d` (standard + dilated) and `ConvTranspose1d` (>60% of total FLOPs sit in `Generator` convolutions + `PL-BERT` linear projections).
  - Weight-only INT8 (per-channel) and INT4 (block-128) dequantize-and-GEMM kernels.
  - `BiLSTM` gate matmul + recurrence, `LayerNorm`, `InstanceNorm1d`/`AdaIN1d`, `Snake1D`, `GELU`, `LeakyReLU`.

---

## 4. License & `.cargo/deny.toml` Audit

Workspace `.cargo/deny.toml` allows: `AGPL-3.0-only`, `MIT`, `Apache-2.0`, `BSD-2-Clause`, `BSD-3-Clause`, `ISC`, `Unicode-3.0`, `Zlib`, `CDLA-Permissive-2.0` (`wildcards = "deny"`, `unknown-registry = "deny"`, `unknown-git = "deny"`).

| Component | License | `.cargo/deny.toml` Status |
|---|---|---|
| `KittenML/KittenTTS` reference code | Apache-2.0 | Allowed |
| `kitten-tts-2-nano` & `kitten-tts-2-pico` weights + `voices.npz` | Apache-2.0 | Allowed |
| `cmu_misaki_us.json` & `g2p_bart_en_us` | Apache-2.0 | Allowed |
| `loqui-g2p` (optional pure-Rust Misaki crate on crates.io) | MIT | Allowed (verify transitive deps via `cargo deny check`) |
| `quickwah` workspace (`crates/tts-engine`, `crates/wyoming`, `quickwah-tts`) | AGPL-3.0-only | Allowed |

> **Note**: Only the unrelated 1.7B `KittenML/kitten-tts-2` LLM checkpoint uses the non-Apache "Stellon Labs Community License". Nano, Pico, Mini, voice packs, and English G2P assets are all **Apache-2.0**.

---

## 5. Pure-Rust English G2P Strategy

KittenTTS 2's English frontend (`frontend/english.py`) explicitly disables `espeak-ng` and runs a 4-stage pipeline:
1. **Text normalization**: Expand numbers, decimals, times, dates, currencies, and Home Assistant units (e.g., `"72°F"`, `"10:30 AM"`, `"50%"`).
2. **Misaki English lexicon**: Gold/silver dictionaries + lightweight POS-aware heteronym disambiguation (e.g., `"read"`, `"live"`, `"wind"`).
3. **CMUdict fallback**: `cmu_misaki_us.json` (3.4 MB, Apache-2.0) covering ~58% of Misaki OOVs including proper names.
4. **OOV neural fallback**: 0.75M-param character-level BART (`g2p_bart_en_us`, 3.0 MB `safetensors`, 1-layer encoder + 1-layer decoder, `d_model=128`, `ffn=1024`, 1 head, vocab 63, Apache-2.0).

### Implementation Plan
- Define a sync, network-free `Phonemizer` trait in `crates/tts-engine` mapping `&str -> Result<Vec<i64>>` (178-entry Misaki IPA vocab IDs).
- Evaluate `loqui-g2p` (MIT, zero C/FFI deps) vs. a direct native Rust implementation of text normalization + Misaki/CMUdict + 1-layer BART for exact 178-symbol vocab parity with KittenTTS 2.
- **Scope**: English-first (`en-US`). Non-English languages in KittenTTS 2 (`de, es, it, pt, ru, hi, fr`) still rely on `espeak-ng` upstream and can be plugged into the `Phonemizer` trait later if pure-Rust G2P models/rules are added.

---

## 6. Wyoming TTS Protocol & `crates/wyoming` Extraction

### 6.1 Shared `crates/wyoming` Crate
Currently `crates/quickwah/src/wyoming.rs` (2,262 lines) mixes generic Wyoming TCP framing with STT-specific logic. Extracting `crates/wyoming` separates:
- **Shared wire layer**: `WyomingEvent`, `read_event`, `write_event` (1 MiB header/data limit, 16 MiB payload limit), `parse_wyoming_uri`, `AudioFormat`, and common `audio-start` / `audio-chunk` / `audio-stop` / `describe` / `info` / `error` helpers, plus reusable TCP accept-loop & graceful shutdown (`JoinSet` + `watch::Receiver<bool>` + `Semaphore`) utilities.
- **Stage-specific handlers**: STT (`transcribe` -> `transcript*`) stays in `quickwah-stt`; TTS (`synthesize` -> `audio-*`) lives in `quickwah-tts`.

### 6.2 Wyoming TTS Wire Contract (`quickwah-tts`)

1. **Discovery (`describe` -> `info`)**:
   - Client sends `{"type": "describe"}`.
   - Server responds with `{"type": "info", "data": {"tts": [{"name": "quickwah-tts", "description": "Pure-Rust KittenTTS 2", "installed": true, "version": "...", "voices": [{"name": "Eleanor", "languages": ["en"], "installed": true, ...}, ...]}]}}`.
2. **Synthesis (`synthesize` -> `audio-start` / `audio-chunk`* / `audio-stop`)**:
   - Client sends `{"type": "synthesize", "data": {"text": "Turned on the kitchen lights.", "voice": {"name": "Eleanor", "language": "en"}}}`.
   - Server selects voice (falling back to configured default voice), splits long replies by sentence if needed, synthesizes 24 kHz `f32` waveform, clamps to `[-1.0, 1.0]`, and converts to 16-bit signed little-endian mono PCM (`rate=24000, width=2, channels=1`).
   - Server streams:
     - `audio-start`: `{"rate": 24000, "width": 2, "channels": 1}`
     - 1 or more `audio-chunk` events (e.g., 2,048–4,096 samples / ~85–170 ms per chunk) carrying raw PCM bytes in `payload`
     - `audio-stop`: `{}`
   - On invalid input or internal error, server sends `{"type": "error", "data": {"text": "...", "code": "..."}}` and keeps the connection clean.

---

## 7. Golden Parity & Verification Strategy

- **Layer-by-layer FP32 parity**: Generate deterministic reference tensors (and final 24 kHz waveform) from upstream `torch_model.py` + `model.safetensors` using an offline script (outside runtime/shipping artifacts) with a fixed seed or zero-noise `SineGen` mode. Verify each of the 5 modules (`TextEncoder`, `CustomAlbert`, `ProsodyPredictor`, `Decoder`, `Generator`/`CustomSTFT`) individually in `crates/tts-engine` unit tests before full end-to-end waveform verification.
- **Quantized parity**: Verify INT8 / INT4 weight-only outputs against FP32 reference waveforms (cosine / spectral correlation and non-finite checks).
- **CI gates**: Must pass `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets -- -D warnings`, `cargo test --workspace`, `cargo deny check`, and `gitleaks`.

---

## 8. Benchmarks

Measured with `crates/tts-engine/examples/bench_tts.rs` (release build, `--warmup 1 --runs 5`, voice `eleanor`, speed `1.0`, 24 kHz output, FP32 `safetensors` weights) on Desktop and via `scripts/bench-tts-nas.sh` (static `x86_64-unknown-linux-musl` binary) on the NAS.

### 8.1 Test Utterances
- `short_confirm`: `"Done."`
- `light_on`: `"Turned on the kitchen lights."`
- `thermostat`: `"The living room thermostat is set to seventy two degrees."`
- `timer_multi`: `"Timer set for fifteen minutes. I will let you know when it finishes."`

### 8.2 Desktop — AMD Ryzen 9 5950X (16c/32t, AVX2+FMA)

| Model | Weights | Load (ms) | Utterance | Audio (s) | Median (ms) | RTF | Peak RSS (MiB) |
|---|---|---:|---|---:|---:|---:|---:|
| **`kitten-tts-2-pico`** (7.2M, FP32) | 29.0 MB | 272.7 | `short_confirm` | 0.75 | **41.1** | **0.055** | 149.4 |
| | | | `light_on` | 1.67 | **65.8** | **0.039** | |
| | | | `thermostat` | 3.25 | **113.4** | **0.035** | |
| | | | `timer_multi` | 3.65 | **128.4** | **0.035** | |
| | | | *Overall median* | — | **89.6** | **0.037** | **149.4** |
| **`kitten-tts-2-nano`** (17M, FP32) | 67.9 MB | 317.5 | `short_confirm` | 1.00 | **61.6** | **0.062** | 224.4 |
| | | | `light_on` | 2.00 | **120.8** | **0.060** | |
| | | | `thermostat` | 4.12 | **229.0** | **0.056** | |
| | | | `timer_multi` | 4.55 | **250.7** | **0.055** | |
| | | | *Overall median* | — | **174.9** | **0.058** | **224.4** |

### 8.3 NAS — Intel Celeron J4125 (4c, SSE4.1, no AVX)

| Model | Weights | Load (ms) | Utterance | Audio (s) | Median (ms) | RTF | Peak RSS (MiB) |
|---|---|---:|---|---:|---:|---:|---:|
| **`kitten-tts-2-pico`** (7.2M, FP32) | 29.0 MB | 764.5 | `short_confirm` | 0.75 | **206.2** | **0.275** | 140.9 |
| | | | `light_on` | 1.67 | **433.0** | **0.258** | |
| | | | `thermostat` | 3.25 | **836.4** | **0.257** | |
| | | | `timer_multi` | 3.65 | **961.9** | **0.264** | |
| | | | *Overall median* | — | **634.7** | **0.261** | **140.9** |
| **`kitten-tts-2-nano`** (17M, FP32) | 67.9 MB | 817.1 | `short_confirm` | 1.00 | **434.9** | **0.435** | 219.2 |
| | | | `light_on` | 2.00 | **1055.2** | **0.528** | |
| | | | `thermostat` | 4.12 | **2525.1** | **0.612** | |
| | | | `timer_multi` | 4.55 | **2900.6** | **0.637** | |
| | | | *Overall median* | — | **1790.1** | **0.570** | **219.2** |

> **Notes**: Both models run well faster than real time (`RTF < 1.0`) even in FP32 on a non-AVX Celeron J4125 (`0.261` median RTF for Pico / ~3.8× realtime; `0.570` median RTF for Nano / ~1.8× realtime). Peak RSS reflects FP32 weights + G2P lexicon/BART assets + inference scratch buffers; weight-only INT8/INT4 quantization is tracked as a follow-up optimization to further reduce memory footprint and bandwidth on low-end CPUs.
