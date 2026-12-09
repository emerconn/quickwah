# Benchmarks

## At a Glance

| Hardware | Cached E2E (`L=12` / `L=20`) | STT (`L=8`, 3.75s) | Agent Cached (`L=12` / `L=20`) | TTS Pico (3.08s reply) | Peak RSS (All-in-One) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | **0.94s / 1.10s** | **112–115 ms** | **384 / 550 ms** | **440 ms** (6.9× RT) | **250–262 MiB** |
| **Desktop** — Ryzen 9 5950X (AVX2) | **0.13s / 0.17s** | **10–12 ms** | **62 / 101 ms** | **57–60 ms** (45× RT) | **251–263 MiB** |

> **Real-world Home Assistant turns** using `custom_components/quickwah` (~300–370 prompt tokens, 100% prefix-cache hit rate at `depth=20` on Celeron J4125): **~460–650 ms** warm agent inference, **0 ms** confirmation formatting, and **~345 ms** TTS time-to-first-audio.

## End-to-End & Multi-Target Containers (`quickwah` / `quickwah-{stt,agent,tts}`)

> Measured container-to-container on `v0.9.0` over Wyoming TCP (`10300` STT, `10200` TTS) and HTTP `/v1/chat/completions` (`8080` Agent) using `scripts/bench-e2e-nas.sh` (`jfk_short.wav` 3.75s, 6-tool `ha_assist_multi` / 368 prompt tokens, KittenTTS 2 Pico `eleanor` 3.08s reply; median of 3 runs on NAS and 5 runs on Desktop).

### Container & Release Asset Sizes (`linux/amd64`, `FROM scratch`, static musl, non-root)

| Target | Artifact / GHCR Package | Binary | Baked Models | Unpacked | Compressed (Pull) |
| --- | --- | ---: | --- | ---: | ---: |
| `stt` | `ghcr.io/emerconn/quickwah-stt` | 3.33 MB | `whistle.cact` (16.9 MB) | **20.4 MB** | **17.6 MB** |
| `agent` | `ghcr.io/emerconn/quickwah-agent` | 3.34 MB | `needle3.cact` (35.3 MB) | **38.8 MB** | **35.2 MB** |
| `tts` | `ghcr.io/emerconn/quickwah-tts` | 14.4 MB | `kitten-tts-2-pico` (31.1 MB) | **45.5 MB** | **35.1 MB** |
| `all` | `ghcr.io/emerconn/quickwah` | 16.9 MB | All 3 models (83.3 MB) | **100.4 MB** | **85.8 MB** |
| `ha` | `quickwah-ha-integration.zip` | — | — | **~180 KiB** | **~80 KiB** |

### Standalone Containers

| Host | Container | Metric | Median Latency (ms) | Idle / Peak RSS (MiB) | CPU-s / req |
| --- | --- | --- | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-stt` (`L=8`) | burst / live | **111.5 / 118.3** | 32.9 / 47.3 | 0.34 |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-agent` (`L=12`) | cold / cached (50 tok, 129.4 tok/s) | **1,145.7 / 386.4** | 38.0 / 70.1 | 1.68 |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-tts` (Pico) | 3.08s reply (RTF **0.143**, TTFA 397.9 ms) | **438.3** | 108.3 / 133.9 | 1.15 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-stt` (`L=8`) | burst / live | **11.7 / 12.7** | 33.5 / 48.3 | 0.06 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-agent` (`L=12`) | cold / cached (50 tok, 800.8 tok/s) | **215.1 / 62.4** | 38.8 / 71.3 | 0.39 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-tts` (Pico) | 3.08s reply (RTF **0.018**, TTFA 56.0 ms) | **56.7** | 108.9 / 137.2 | 0.23 |

### All-in-One Container (`ghcr.io/emerconn/quickwah`) — End-to-End Pipeline

Full `STT (L=8) → Agent (L=4..20) → TTS (Pico)` turn measured against the single all-in-one container. Running `quickwah` all-in-one saves **1–18 MiB peak RSS** at `L=4..12` compared to running the three standalone containers separately (`237.3–250.0 MiB` vs `251.3 MiB` on NAS; `239.2–251.3 MiB` vs `256.8 MiB` on Desktop) while sharing one `rayon` thread pool and one Home Assistant WebSocket connection.

> **Note:** Container-to-container `quickwah-agent` timings include the full `ConversationAgent` pipeline (`PrefixKvCache` with in-place `working_kv` reuse, byte-level JSON grammar constraints, optional opt-in `confidence_head` probe scoring — skipped at default `0.0` thresholds, and HTTP JSON serialization), unlike the raw `bench_needle` engine microbenchmark below. Because `ConversationAgent` uses `think_repetition_penalty = 1.15` and `force_tool_call_after_think = true`, `L=16` emits more reasoning tokens (87 completion tokens) than `L=20` (44–51 completion tokens), making `L=20` cached latency lower than `L=16`.

#### NAS — Intel Celeron J4125 (4-core, SSE4.1 / no AVX, median of 3 runs)

| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E (ms) | Cached E2E (ms) | Idle / Peak RSS (MiB) | CPU-s / turn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=4` | 592.2 | 149.5 | 334.4 | 155.5 | 434.5 | 1,134.1 | **736.3** | 175.5 / 237.3 | 2.07 |
| `L=8` | 803.6 | 281.4 | 188.3 | 115.2 | 453.5 | 1,372.6 | **893.6** | 175.6 / 243.6 | 2.63 |
| `L=12` | 1,157.3 | 384.3 | 130.1 | 115.4 | 440.5 | 1,735.3 | **935.9** | 175.8 / 250.0 | 3.19 |
| `L=16` | 1,984.3 | 912.8 | 95.3 | 124.5 | 452.2 | 2,599.5 | **1,515.2** | 175.9 / 256.1 | 4.63 |
| `L=20` | 1,905.8 | 549.6 | 80.1 | 112.0 | 445.8 | 2,492.6 | **1,096.9** | 175.6 / 262.0 | 4.24 |

#### Desktop — AMD Ryzen 9 5950X (16-core, AVX2+FMA, median of 5 runs)

| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E (ms) | Cached E2E (ms) | Idle / Peak RSS (MiB) | CPU-s / turn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=4` | 80.3 | 25.7 | 1945.5 | 12.6 | 57.4 | 173.2 | **95.4** | 176.4 / 239.2 | 0.43 |
| `L=8` | 130.0 | 48.3 | 1097.3 | 12.5 | 59.4 | 214.7 | **117.9** | 177.0 / 245.7 | 0.53 |
| `L=12` | 196.5 | 62.2 | 803.9 | 12.1 | 60.1 | 284.3 | **134.7** | 176.8 / 251.3 | 0.67 |
| `L=16` | 270.3 | 147.9 | 588.2 | 12.2 | 58.9 | 355.7 | **221.9** | 176.8 / 257.4 | 0.85 |
| `L=20` | 350.6 | 100.9 | 505.5 | 10.1 | 57.4 | 437.0 | **170.2** | 176.8 / 263.4 | 0.91 |

### Reproducing End-to-End Container Benchmarks

```bash
# Local Desktop (builds all 4 targets, prints image sizes, runs standalone + all-in-one E2E sweep)
./scripts/bench-e2e-nas.sh --target desktop --runs 5

# Remote NAS (uploads built images, runs standalone + all-in-one E2E sweep, restores production container)
./scripts/bench-e2e-nas.sh --target nas --skip-build --runs 3
```

---

## STT (`quickwah-stt` / Whistle)

> Measured end-to-end over Wyoming TCP (`QUICKWAH_STT_LANGUAGE=en`, `L=8`) on pure-Rust `ghcr.io/emerconn/quickwah-stt:v0.9.0` (`FROM scratch`, **20.4 MB** unpacked / **17.6 MB** compressed image with `whistle.cact` baked in).
>
> **Accuracy**: **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream).

### NAS & Desktop (`L=8`, `v0.9.0`)

| Metric | NAS — Celeron J4125 (4-core, SSE4.1 / no AVX) | Desktop — Ryzen 9 5950X (16-core, AVX2+FMA) |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | **420 ms** | **236 ms** |
| Memory (idle / post-request) | **33.0 / 60.8 MiB** | **33.7 / 60.6 MiB** |
| CPU time (3.75s / 11s) | **0.34 / 1.09 CPU-s** | **0.06 / 0.18 CPU-s** |
| `silence.wav` (1s) | **0.60 ms** | **0.20 ms** |
| `jfk_short.wav` (3.75s, burst) | **112 ms** (33.6× RT) | **10.2 ms** (368× RT) |
| `jfk.wav` (11s, burst) | **394 ms** (27.9× RT) | **38.1 ms** (289× RT) |
| Live-stream tail (3.75s / 11s) | **115 ms / 353 ms** (`≤ burst` on 11s) | **10.4 ms / 35.7 ms** |
| Live-stream tail + 1.0s VAD silence (`--stt-reuse-encoder-on-silence`) | **136 ms / 241 ms** | **9.6 ms / 20.7 ms** |

### Decoder Layer Scaling (`QUICKWAH_STT_LAYERS`)

`quickwah-stt` `v0.9.0` latency and CPU time across decoder layer depths (0 dropped words at all depths; startup time and memory are unchanged across layers):

| Hardware & Metric | `L=8` | `L=6` | `L=4` |
| --- | ---: | ---: | ---: |
| NAS — `jfk_short.wav` (3.75s, burst / live-stream) | 112 / 115 ms | 99 / 91 ms | **75 / 78 ms** |
| NAS — `jfk.wav` (11s, burst / live-stream) | 394 / 353 ms | 338 / 304 ms | **286 / 261 ms** |
| NAS — CPU time (3.75s / 11s) | 0.34 / 1.09 CPU-s | 0.28 / 0.93 CPU-s | **0.25 / 0.80 CPU-s** |
| Desktop — `jfk_short.wav` (3.75s, burst / live-stream) | 10.2 / 10.4 ms | 11.4 / 9.3 ms | **9.7 / 7.2 ms** |
| Desktop — `jfk.wav` (11s, burst / live-stream) | 38.1 / 35.7 ms | 28.8 / 31.9 ms | **25.6 / 27.7 ms** |
| Desktop — CPU time (3.75s / 11s) | 0.06 / 0.18 CPU-s | 0.06 / 0.16 CPU-s | **0.05 / 0.14 CPU-s** |

### Comparison to Other Wyoming STT Servers

Typical CPU-only performance on J4125 / Raspberry Pi-class hardware for a ~3.75s voice command (`quickwah-stt` and `arpena/whistle-wyoming` directly measured on Celeron J4125; other servers are typical CPU-only ranges; ratios are vs `quickwah-stt` at default `L=8`):

| Wyoming STT Server | Latency | Image Size | CPU Time / Command | Memory | Live-Streaming | HA Keyword Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah-stt` (`v0.9.0`)** | **0.08–0.11s** | **20.4 MB** | **0.25–0.34 CPU-s** | **33–61 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s (19.3× slower) | 184 MB (9.0× larger) | 6.43 CPU-s (18.9× more) | 48–64 MiB (1.1–1.5× more) | ❌ | ✅ |
| `faster-whisper` (`small-int8`) | ~3–8s (~27–72× slower) | ~800 MB–1.5 GB (~39–74× larger) | ~10–25 CPU-s (~29–74× more) | ~500–800 MiB (~8–13× more) | ❌ | ❌ |
| `faster-whisper` (`base-int8`) | ~1.5–3s (~13–27× slower) | ~800 MB–1.5 GB (~39–74× larger) | ~4–10 CPU-s (~12–29× more) | ~300–500 MiB (~5–8× more) | ❌ | ❌ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s (~7–13× slower) | ~800 MB–1.5 GB (~39–74× larger) | ~2–5 CPU-s (~6–15× more) | ~200–350 MiB (~3–6× more) | ❌ | ❌ |
| `whisper.cpp` (`base` / `small`) | ~1.5–5s (~13–45× slower) | ~100–250 MB (~5–12× larger) | ~4–18 CPU-s (~12–53× more) | ~150–400 MiB (~2.5–7× more) | ⚠️ Usually no | ❌ |
| `sherpa-onnx` (Moonshine / Zipformer) | ~0.3–0.9s (~2.7–8× slower) | ~200–400 MB (~10–20× larger) | ~1–3 CPU-s (~3–9× more) | ~150–400 MiB (~2.5–7× more) | ⚠️ Model-dependent | ❌ |
| `wyoming-vosk` | ~0.2–0.5s (~1.8–4.5× slower) | ~150–300 MB (~7–15× larger) | ~0.3–0.8 CPU-s (comparable–2.4× more) | ~100–200 MiB (~1.6–3.3× more) | ✅ | ⚠️ Limited |

> Directly compared to `arpena/whistle-wyoming:0.3.0` (Python wrapper around Cactus Compute's native C++ `libcactus` engine), pure-Rust `quickwah-stt` is **18.1–19.3× faster** on Celeron J4125 (`112 ms` vs `2,148 ms` on 3.75s; `394 ms` vs `7,137 ms` on 11s; `420 ms` vs `1,572 ms` startup; `18.9×` less CPU on 3.75s) and **7.4–15.5× faster** on Ryzen 9 5950X (`10.2 ms` vs `75 ms` on 3.75s; `38.1 ms` vs `592 ms` on 11s; `236 ms` vs `601 ms` startup), with zero C/C++ FFI.

### Reproducing STT Benchmarks

The repository includes a zero-dependency Wyoming benchmark client (`scripts/bench_client.py`) that measures `audio-stop` → final `transcript` latency in both `burst` and `live` (64 ms paced chunks) modes:

```bash
# Wait for the server to respond to Wyoming `describe`
./scripts/bench_client.py --wait-ready 10300

# Run 5 burst iterations (with 1 warmup) against a 16 kHz mono WAV
./scripts/bench_client.py 10300 tests/fixtures/jfk_short.wav 5 burst --warmup 1

# Run 5 live-streamed iterations
./scripts/bench_client.py 10300 tests/fixtures/jfk_short.wav 5 live --warmup 1
```

---

## Conversation Agent (`quickwah-agent` / Needle 3)

> **Engine & Agent Benchmarks (`crates/needle-engine` / `quickwah-agent`, `v0.9.0`)**: Measured with the standalone `bench_needle` release binary (`models/needle3.cact`, 33.70 MiB, warmup=1, median of 5 runs, `max_tokens=128`).
>
> Includes cold uncached baselines (`L=2..20`), **cached-prefix** (`PrefixKvCache`) utterance latency, **byte-level JSON Schema grammar-constrained decoding** (`ToolCallGrammar` / `TokenGrammarMask` / `generate_constrained`) overhead, and **probe-head** (`probe_pool`, `cactus_embed`, `confidence_head`) latency across `L=8, 12, 16, 20`. See [End-to-End & Multi-Target Containers](#end-to-end--multi-target-containers-quickwah--quickwah-sttagenttts) above for full container-to-container HTTP benchmarks.

### Hardware & Memory Summary

| Host | CPU / SIMD Path | Threads | Model Load | RSS After Load | Peak `VmHWM` |
| --- | --- | ---: | ---: | ---: | ---: |
| **NAS** | Intel Celeron J4125 @ 2.00 GHz (SSSE3/SSE4.1, no AVX) | 4 | 25.1 ms | 35.9 MiB | **80.8 MiB** |
| **Desktop** | AMD Ryzen 9 5950X (AVX2+FMA) | 32 | 13.2 ms | 38.2 MiB | **89.2 MiB** |

### Prefix KV Caching (`PrefixKvCache`) — Cold vs. Cached

Pre-computing the static `<tools>` prompt prefix once into a `PrefixKvCache` and restoring it in-place (`restore_into`) per utterance achieves **100% exact token parity** with cold prefill while cutting prefill latency by **2.8–15.0×** and end-to-end turn latency by **2.7–3.2×** on the 6-tool Home Assistant prompt (`ha_assist_multi`, 420 prefix + 18 suffix = 438 tokens):

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`ha_assist_multi`** (6 HA Assist tools, 420 prefix + 18 suffix = 438 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 679.03 | 570.37 | **39.40** | **14.48×** | 832.65 | **300.40** | **2.77×** | 1408.2 |
| `L=12` | 1022.59 | 876.87 | **58.49** | **14.99×** | 1258.09 | **444.65** | **2.83×** | 1936.4 |
| `L=16` | 1290.95 | 1182.68 | **80.86** | **14.63×** | 1774.77 | **644.37** | **2.75×** | 2464.6 |
| `L=20` | 1639.00 | 1470.98 | **98.69** | **14.91×** | 2046.30 | **652.66** | **3.14×** | 2992.8 |

**`kitchen_lights`** (1 tool `set_lights`, 92 prefix + 12 suffix = 104 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 149.27 | 105.82 | **15.90** | **6.66×** | 281.28 | **187.56** | **1.50×** | 912.2 |
| `L=12` | 189.86 | 158.31 | **23.92** | **6.62×** | 369.48 | **232.00** | **1.59×** | 1192.9 |
| `L=16` | 208.85 | 211.29 | **32.56** | **6.49×** | 661.36 | **480.25** | **1.38×** | 1473.6 |
| `L=20` | 259.74 | 267.08 | **40.90** | **6.53×** | 631.28 | **389.24** | **1.62×** | 1754.3 |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`ha_assist_multi`** (6 HA Assist tools, 420 prefix + 18 suffix = 438 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 118.37 | 112.46 | **9.36** | **12.01×** | 162.75 | **60.36** | **2.70×** | 1408.2 |
| `L=12` | 172.16 | 176.36 | **13.93** | **12.66×** | 246.16 | **81.52** | **3.02×** | 1936.4 |
| `L=16` | 237.67 | 230.18 | **18.64** | **12.35×** | 324.62 | **114.13** | **2.84×** | 2464.6 |
| `L=20` | 290.06 | 291.19 | **23.23** | **12.54×** | 389.95 | **123.03** | **3.17×** | 2992.8 |

**`kitchen_lights`** (1 tool `set_lights`, 92 prefix + 12 suffix = 104 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 12.83 | 12.30 | **4.18** | **2.94×** | 48.21 | **39.43** | **1.22×** | 912.2 |
| `L=12` | 19.63 | 18.01 | **5.93** | **3.04×** | 60.95 | **48.18** | **1.27×** | 1192.9 |
| `L=16` | 25.02 | 23.86 | **8.49** | **2.81×** | 113.81 | **96.77** | **1.18×** | 1473.6 |
| `L=20` | 32.82 | 30.23 | **10.63** | **2.84×** | 104.17 | **84.78** | **1.23×** | 1754.3 |

### Byte-Level JSON Grammar-Constrained Decoding (`ToolCallGrammar` / `TokenGrammarMask`)

Measured on `ha_assist_multi` (6 HA Assist tools, cached prefix) comparing `generate_constrained` with `grammar = None` vs. `Some(&mask)`. One-time grammar compilation + vocabulary mask indexing takes **1.55 ms** on NAS and **0.32 ms** on Desktop. Every constrained run produces 100% schema-valid tool-call JSON (and at `L=12` prevents the unconstrained model from hallucinating an undeclared `set_thermostat` tool name, correcting it to `set_temperature`):

| Host | Depth | Unconstrained E2E (ms) | Constrained E2E (ms) | Overhead (ms) | Overhead (%) | Gen Tok (unc/con) | Valid JSON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **NAS (J4125)** | `L=8` | 306.19 | 313.14 | +6.95 | +2.3% | 55 / 55 | ✅ |
| **NAS (J4125)** | `L=12` | 439.91 | **442.86** | **+2.94** | **+0.7%** | 55 / 54 | ✅ |
| **NAS (J4125)** | `L=16` | 615.79 | **625.41** | **+9.62** | **+1.6%** | 58 / 58 | ✅ |
| **NAS (J4125)** | `L=20` | 656.13 | **676.77** | **+20.64** | **+3.1%** | 49 / 50 | ✅ |
| **Desktop (5950X)** | `L=8` | 60.02 | 61.21 | +1.18 | +2.0% | 59 / 59 | ✅ |
| **Desktop (5950X)** | `L=12` | 82.81 | **81.98** | **-0.82** | **-1.0%** | 55 / 54 | ✅ |
| **Desktop (5950X)** | `L=16` | 125.21 | **123.35** | **-1.86** | **-1.5%** | 58 / 58 | ✅ |
| **Desktop (5950X)** | `L=20` | 130.02 | **131.35** | **+1.33** | **+1.0%** | 49 / 49 | ✅ |

### Think-Token Budget Sweep (`max_think_tokens`)

Measured on `ha_assist_multi` (cached prefix, `PrefixKvCache::restore_into`, `ProbeAccumulator` disabled) across `max_think_tokens` budgets (`0`, `8`, `16`, `32`, `unlimited`). At `L=12`, setting `QUICKWAH_AGENT_MAX_THINK_TOKENS=0` emits `<think></think><tool_call>` immediately, cutting generated tokens from `55` to `27` and E2E latency by **1.89×** on NAS (`433.65 → 229.67 ms`) and **1.64×** on Desktop (`81.28 → 49.59 ms`) while preserving the exact `set_temperature` tool call. Mid-thought truncation (`16`) can steer `L=16` / `L=20` onto a wrong tool, so validate budgets at your chosen depth.

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

| Depth | Budget | E2E (ms) | Gen Tok | Think Tok | Valid JSON | Correct Tool Call |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `L=8` | `0` | **162.97** | 27 | 0 | ✅ | ✅ |
| `L=8` | `8` / `16` / `32` / `unlimited` | 237.18 / 254.29 / 315.38 / 312.34 | 39 / 47 / 58 / 58 | 8 / 16 / 27 / 27 | ✅ | ❌ |
| `L=12` | `0` | **229.67** | 27 | 0 | ✅ | ✅ |
| `L=12` | `8` | **283.32** | 35 | 8 | ✅ | ✅ |
| `L=12` | `16` | **341.16** | 43 | 16 | ✅ | ✅ |
| `L=12` | `32` | 435.09 | 55 | 28 | ✅ | ✅ |
| `L=12` | `unlimited` | 433.65 | 55 | 28 | ✅ | ✅ |
| `L=16` | `0` | **308.90** | 27 | 0 | ✅ | ✅ |
| `L=16` | `8` | **376.05** | 35 | 8 | ✅ | ✅ |
| `L=16` | `16` | 462.18 | 44 | 16 | ✅ | ❌ |
| `L=16` | `32` | 604.90 | 58 | 31 | ✅ | ✅ |
| `L=16` | `unlimited` | 603.74 | 58 | 31 | ✅ | ✅ |
| `L=20` | `0` | **375.97** | 27 | 0 | ✅ | ✅ |
| `L=20` | `8` | **466.92** | 35 | 8 | ✅ | ✅ |
| `L=20` | `16` / `32` / `unlimited` | 569.69 / 657.78 / 654.08 | 44 / 50 / 50 | 16 / 22 / 22 | ✅ | ❌ |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

| Depth | Budget | E2E (ms) | Gen Tok | Think Tok | Valid JSON | Correct Tool Call |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `L=8` | `0` | **34.06** | 27 | 0 | ✅ | ✅ |
| `L=8` | `8` / `16` / `32` / `unlimited` | 46.75 / 52.08 / 59.60 / 60.26 | 39 / 47 / 58 / 58 | 8 / 16 / 27 / 27 | ✅ | ❌ |
| `L=12` | `0` | **49.59** | 27 | 0 | ✅ | ✅ |
| `L=12` | `8` | **59.34** | 35 | 8 | ✅ | ✅ |
| `L=12` | `16` | **69.08** | 43 | 16 | ✅ | ✅ |
| `L=12` | `32` | 83.55 | 55 | 28 | ✅ | ✅ |
| `L=12` | `unlimited` | 81.28 | 55 | 28 | ✅ | ✅ |
| `L=16` | `0` | **61.92** | 27 | 0 | ✅ | ✅ |
| `L=16` | `8` | **76.19** | 35 | 8 | ✅ | ✅ |
| `L=16` | `16` | 89.78 | 44 | 16 | ✅ | ❌ |
| `L=16` | `32` | 112.77 | 58 | 31 | ✅ | ✅ |
| `L=16` | `unlimited` | 111.92 | 58 | 31 | ✅ | ✅ |
| `L=20` | `0` | **81.46** | 27 | 0 | ✅ | ✅ |
| `L=20` | `8` | **92.50** | 35 | 8 | ✅ | ✅ |
| `L=20` | `16` | 110.45 | 44 | 16 | ✅ | ❌ |
| `L=20` | `32` | 118.45 | 49 | 22 | ✅ | ✅ |
| `L=20` | `unlimited` | 119.08 | 49 | 22 | ✅ | ✅ |

### Cached-Prefix `ProbeAccumulator` Off vs. On

When confidence gating is disabled (`QUICKWAH_AGENT_ACT_THRESHOLD=0.0` and `QUICKWAH_AGENT_CONFIRM_THRESHOLD=0.0`, the default), `quickwah-agent` skips `ProbeAccumulator` creation and per-token pooling completely. When enabled, `finalize_confidence()` computes confidence without unused `l2_normalize` embedding work (`ha_assist_multi`, cached prefix, `restore_into`):

| Host | Depth | Probe Off E2E (ms) | Probe On E2E (ms) | Savings (ms) | Savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NAS (J4125)** | `L=8` | **314.64** | 333.77 | +19.13 | +5.7% |
| **NAS (J4125)** | `L=12` | **458.12** | 480.16 | +22.04 | +4.6% |
| **NAS (J4125)** | `L=16` | **600.03** | 623.18 | +23.15 | +3.7% |
| **NAS (J4125)** | `L=20` | **657.11** | 684.30 | +27.18 | +4.0% |
| **Desktop (5950X)** | `L=8` | **60.18** | 62.05 | +1.87 | +3.0% |
| **Desktop (5950X)** | `L=12` | **83.08** | 87.00 | +3.92 | +4.5% |
| **Desktop (5950X)** | `L=16` | **110.89** | 114.42 | +3.53 | +3.1% |
| **Desktop (5950X)** | `L=20` | **117.59** | 122.86 | +5.27 | +4.3% |

### Probe Heads (`forward_with_probe`, `probe_pool`, `cactus_embed`, `confidence_head`)

End-to-end `forward_with_probe` (backbone without `lm_head` + `probe_pool` + L2-normalized `cactus_embed` + `confidence_head` sigmoid) alongside isolated per-head latencies:

| Host | Input (Tokens) | Depth | `forward_with_probe` (ms) | `probe_pool` (ms) | `l2_normalize` (µs) | `confidence_head` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **NAS (J4125)** | `short_utterance` (7) | `L=8` | **9.36** | 0.41 | 10.2 | 18.4 |
| **NAS (J4125)** | `short_utterance` (7) | `L=12` | **13.39** | 0.57 | 10.0 | 18.3 |
| **NAS (J4125)** | `short_utterance` (7) | `L=16` | **18.08** | 0.72 | 10.1 | 18.3 |
| **NAS (J4125)** | `short_utterance` (7) | `L=20` | **24.12** | 0.87 | 10.1 | 18.5 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=8` | 129.16 | 2.65 | 12.0 | 20.9 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=12` | 197.35 | 3.80 | 12.0 | 22.0 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=16` | 254.69 | 4.72 | 12.4 | 21.5 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=20` | 374.69 | 5.78 | 12.9 | 21.7 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=8` | **3.07** | 0.06 | 2.3 | 1.3 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=12` | **4.46** | 0.08 | 2.4 | 1.4 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=16` | **6.15** | 0.12 | 2.4 | 1.6 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=20` | **7.28** | 0.14 | 2.5 | 1.4 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=8` | 13.82 | 0.52 | 2.4 | 1.4 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=12` | 21.14 | 0.72 | 2.4 | 1.4 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=16` | 27.68 | 0.94 | 2.7 | 1.6 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=20` | 37.34 | 1.17 | 2.5 | 1.5 |

### Cold Uncached Baseline (`L=2..20`)

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`kitchen_lights`** (1 tool `set_lights`: *"turn on the kitchen lights"*, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 28.80 | 3611.1 | 1.32 | 756.0 | 196.78 | 454.7 |
| `L=4` | 54 | 51.65 | 2013.5 | 1.94 | 515.3 | 157.08 | 571.0 |
| `L=8` | 54 | 106.28 | 978.5 | 3.31 | 302.3 | 286.45 | 803.5 |
| `L=12` | 45 | 157.54 | 660.2 | 4.78 | 209.2 | 371.80 | 1036.0 |
| `L=16` | 71 | 218.20 | 476.6 | 6.21 | 161.0 | 666.85 | 1268.5 |
| `L=20` | 47 | 272.78 | 381.3 | 7.67 | 130.3 | 643.98 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools: *"set the living room thermostat to 70 degrees fahrenheit"*, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 159.41 | 2747.6 | 1.59 | 628.6 | 358.02 | 821.5 |
| `L=4` | 62 | 320.63 | 1366.1 | 2.58 | 387.7 | 478.40 | 819.5 |
| `L=8` | 55 | 578.33 | 757.4 | 4.83 | 207.2 | 846.09 | 1299.5 |
| `L=12` | 55 | 933.70 | 469.1 | 7.14 | 140.1 | 1349.26 | 1779.5 |
| `L=16` | 58 | 1169.38 | 374.6 | 9.48 | 105.5 | 1719.16 | 2259.5 |
| `L=20` | 49 | 1487.36 | 294.5 | 11.34 | 88.2 | 2043.00 | 2739.5 |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`kitchen_lights`** (1 tool `set_lights`, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 3.65 | 28457.3 | 0.26 | 3815.7 | 36.92 | 454.7 |
| `L=4` | 54 | 5.73 | 18146.8 | 0.37 | 2722.0 | 25.88 | 571.0 |
| `L=8` | 54 | 11.87 | 8762.8 | 0.67 | 1490.7 | 47.84 | 803.5 |
| `L=12` | 45 | 17.45 | 5959.9 | 0.96 | 1046.5 | 60.18 | 1036.0 |
| `L=16` | 71 | 22.74 | 4573.8 | 1.25 | 802.9 | 112.03 | 1268.5 |
| `L=20` | 47 | 29.68 | 3504.1 | 1.56 | 641.7 | 102.81 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 30.06 | 14571.5 | 0.30 | 3384.7 | 67.72 | 821.5 |
| `L=4` | 62 | 57.31 | 7643.3 | 0.46 | 2159.0 | 86.24 | 819.5 |
| `L=8` | 59 | 114.00 | 3842.1 | 0.86 | 1157.8 | 164.22 | 1299.5 |
| `L=12` | 55 | 171.61 | 2552.2 | 1.25 | 797.4 | 242.17 | 1779.5 |
| `L=16` | 58 | 230.01 | 1904.2 | 1.62 | 615.9 | 324.18 | 2259.5 |
| `L=20` | 49 | 288.49 | 1518.2 | 2.01 | 496.6 | 388.21 | 2739.5 |

### Reproducing Needle 3 Benchmarks

```bash
# Local host (requires models/needle3.cact)
cargo run --release --example bench_needle

# Remote NAS (builds static musl binary, runs on NAS, cleans up temp dir)
./scripts/bench-agent-nas.sh
```

---

## KittenTTS 2 (`tts-engine` — Pico 7.2M & Nano 17M)

Measured on `v0.9.0` with `crates/tts-engine/examples/bench_tts.rs` (release build, `--warmup 1 --runs 5`, voice `eleanor`, speed `1.0`, 24 kHz output, FP32 `safetensors` weights) on Desktop and via `scripts/bench-tts-nas.sh` (static `x86_64-unknown-linux-musl` binary) on the NAS.

Test utterances:
- `short_confirm`: `"Done."`
- `light_on`: `"Turned on the kitchen lights."`
- `thermostat`: `"The living room thermostat is set to seventy two degrees."`
- `timer_multi`: `"Timer set for fifteen minutes. I will let you know when it finishes."`

### Desktop — AMD Ryzen 9 5950X (16c/32t, AVX2+FMA)

| Model | Weights | Load (ms) | Utterance | Audio (s) | Median (ms) | RTF | Peak RSS (MiB) |
|---|---|---:|---|---:|---:|---:|---:|
| **`kitten-tts-2-pico`** (7.2M, FP32) | 29.0 MB | 193.4 | `short_confirm` | 0.75 | **23.2** | **0.031** | 151.6 |
| | | | `light_on` | 1.68 | **39.2** | **0.023** | |
| | | | `thermostat` | 3.25 | **57.5** | **0.018** | |
| | | | `timer_multi` | 3.80 | **80.1** | **0.021** | |
| | | | *Overall median* | — | **48.4** | **0.022** | **151.6** |
| **`kitten-tts-2-nano`** (17M, FP32) | 67.9 MB | 203.7 | `short_confirm` | 1.00 | **43.4** | **0.043** | 215.0 |
| | | | `light_on` | 2.00 | **72.2** | **0.036** | |
| | | | `thermostat` | 4.12 | **113.2** | **0.027** | |
| | | | `timer_multi` | 4.95 | **159.0** | **0.032** | |
| | | | *Overall median* | — | **92.7** | **0.034** | **215.0** |

### NAS — Intel Celeron J4125 (4c, SSE4.1, no AVX)

| Model | Weights | Load (ms) | Utterance | Audio (s) | Median (ms) | RTF | Peak RSS (MiB) |
|---|---|---:|---|---:|---:|---:|---:|
| **`kitten-tts-2-pico`** (7.2M, FP32) | 29.0 MB | 603.1 | `short_confirm` | 0.75 | **139.5** | **0.186** | 134.3 |
| | | | `light_on` | 1.68 | **240.9** | **0.144** | |
| | | | `thermostat` | 3.25 | **420.0** | **0.129** | |
| | | | `timer_multi` | 3.80 | **551.2** | **0.145** | |
| | | | *Overall median* | — | **330.4** | **0.144** | **134.3** |
| **`kitten-tts-2-nano`** (17M, FP32) | 67.9 MB | 611.1 | `short_confirm` | 1.00 | **379.5** | **0.380** | 191.6 |
| | | | `light_on` | 2.00 | **564.1** | **0.282** | |
| | | | `thermostat` | 4.12 | **1070.9** | **0.260** | |
| | | | `timer_multi` | 4.95 | **1543.5** | **0.312** | |
| | | | *Overall median* | — | **817.5** | **0.297** | **191.6** |

### Reproducing KittenTTS 2 Benchmarks

```bash
# Local host (requires KittenTTS 2 Pico or Nano model directory)
cargo run --release --package tts-engine --example bench_tts -- --model-dir /path/to/kitten-tts-2-pico

# Remote NAS (builds static musl binary, runs on NAS, cleans up temp dir)
./scripts/bench-tts-nas.sh /path/to/kitten-tts-2-pico
```
