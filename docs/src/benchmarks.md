# Benchmarks

## End-to-End & Multi-Target Containers (`quickwah` / `quickwah-{stt,agent,tts}`)

> Measured container-to-container over Wyoming TCP (`10300` STT, `10200` TTS) and HTTP `/v1/chat/completions` (`8080` Agent) using `scripts/bench-e2e-nas.sh` and `scripts/bench_e2e_client.py` (`jfk_short.wav` 3.75s, 6-tool `ha_assist_multi` / 438 prompt tokens, KittenTTS 2 Pico `eleanor` 3.08s reply; median of 3 runs on NAS and 5 runs on Desktop).

### Container Image Sizes (`linux/amd64`, `FROM scratch`, static musl, non-root)

| Target | GHCR Package | Binary | Baked Models | Unpacked | Compressed (Pull) |
| --- | --- | ---: | --- | ---: | ---: |
| `stt` | `ghcr.io/emerconn/quickwah-stt` | 3.01 MB | `whistle.cact` (16.9 MB) | **20.1 MB** | **17.5 MB** |
| `agent` | `ghcr.io/emerconn/quickwah-agent` | 3.1 MB | `needle3.cact` (35.3 MB) | **38.6 MB** | **35.1 MB** |
| `tts` | `ghcr.io/emerconn/quickwah-tts` | 14.0 MB | `kitten-tts-2-pico` (31.1 MB) | **45.1 MB** | **34.9 MB** |
| `all` | `ghcr.io/emerconn/quickwah` | 16.1 MB | All 3 models (83.3 MB) | **99.6 MB** | **85.5 MB** |

### Standalone Containers

| Host | Container | Metric | Median Latency (ms) | Idle / Peak RSS (MiB) | CPU-s / req |
| --- | --- | --- | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-stt` (`L=8`) | burst / live | **112.4 / 119.6** | 42.9 / 58.7 | 0.37 |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-agent` (`L=12`) | cold / cached (49 tok, 84.9 tok/s) | **1,768.5 / 577.3** | 37.6 / 68.1 | 2.17 |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-tts` (Pico) | 3.08s reply (RTF **0.275**) | **845.9** | 111.5 / 141.6 | 2.26 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-stt` (`L=8`) | burst / live | **12.9 / 12.3** | 43.1 / 58.8 | 0.07 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-agent` (`L=12`) | cold / cached (49 tok, 447.0 tok/s) | **295.4 / 109.6** | 38.5 / 68.9 | 0.50 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-tts` (Pico) | 3.08s reply (RTF **0.052**) | **159.7** | 112.0 / 141.0 | 0.55 |

### All-in-One Container (`ghcr.io/emerconn/quickwah`) — End-to-End Pipeline

Full `STT (L=8) → Agent (L=4..20) → TTS (Pico)` turn measured against the single all-in-one container. Running `quickwah` all-in-one saves **11–25 MiB peak RSS** at `L=4..12` compared to running the three standalone containers separately (`245.8–257.7 MiB` vs `268.4 MiB` on NAS; `243.5–254.7 MiB` vs `268.7 MiB` on Desktop) while sharing one `rayon` thread pool and one Home Assistant WebSocket connection.

> **Note:** Container-to-container `quickwah-agent` timings include the full `ConversationAgent` pipeline (`PrefixKvCache` with in-place `working_kv` reuse, byte-level JSON grammar constraints, optional opt-in `confidence_head` probe scoring — skipped at default `0.0` thresholds, and HTTP JSON serialization), unlike the raw `bench_needle` engine microbenchmark below. Because `ConversationAgent` uses `think_repetition_penalty = 1.15` and `force_tool_call_after_think = true`, `L=20` emits fewer tokens (an empty `[]` tool call on `ha_assist_multi`) than `L=16`, making its raw cached latency appear lower than `L=16` (see the apples-to-apples note under [Cached-Prefix `ProbeAccumulator` Off vs. On](#cached-prefix-probeaccumulator-off-vs-on)).

#### NAS — Intel Celeron J4125 (4-core, SSE4.1 / no AVX, median of 3 runs)

| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E (ms) | Cached E2E (ms) | Idle / Peak RSS (MiB) | CPU-s / turn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=4` | 484.3 | 132.1 | 242.2 | 114.5 | 837.8 | 1,439.0 | **1,172.7** | 188.2 / 245.8 | 2.97 |
| `L=8` | 1,028.9 | 227.1 | 123.3 | 113.6 | 828.3 | 1,979.3 | **1,172.2** | 188.0 / 251.7 | 3.65 |
| `L=12` | 1,672.6 | 557.6 | 87.9 | 113.0 | 828.4 | 2,607.7 | **1,512.6** | 188.5 / 257.7 | 4.75 |
| `L=16` | 2,299.9 | 885.3 | 64.4 | 116.6 | 834.4 | 3,266.6 | **1,889.6** | 188.2 / 264.1 | 5.65 |
| `L=20` | 2,505.7 | 547.6 | 51.1 | 159.1 | 835.7 | 3,531.7 | **1,547.3** | 188.2 / 269.9 | 5.71 |

#### Desktop — AMD Ryzen 9 5950X (16-core, AVX2+FMA, median of 5 runs)

| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E (ms) | Cached E2E (ms) | Idle / Peak RSS (MiB) | CPU-s / turn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=4` | 99.7 | 29.9 | 1070.2 | 14.0 | 171.2 | 288.1 | **216.1** | 189.4 / 243.5 | 0.79 |
| `L=8` | 191.7 | 44.7 | 626.4 | 14.1 | 176.2 | 397.6 | **237.2** | 189.5 / 248.0 | 0.98 |
| `L=12` | 326.9 | 109.8 | 446.3 | 11.6 | 156.9 | 516.9 | **279.8** | 189.4 / 254.7 | 1.13 |
| `L=16` | 685.1 | 161.8 | 352.3 | 13.1 | 157.4 | 859.2 | **333.0** | 189.5 / 262.6 | 1.32 |
| `L=20` | 432.4 | 106.8 | 262.2 | 11.9 | 156.8 | 610.4 | **276.5** | 189.5 / 269.9 | 1.32 |

### Reproducing End-to-End Container Benchmarks

```bash
# Local Desktop (builds all 4 targets, prints image sizes, runs standalone + all-in-one E2E sweep)
./scripts/bench-e2e-nas.sh --target desktop --runs 5

# Remote NAS (uploads built images, runs standalone + all-in-one E2E sweep, restores production container)
./scripts/bench-e2e-nas.sh --target nas --skip-build --runs 3
```

---

## STT (`quickwah-stt` / Whistle)

> Measured end-to-end over Wyoming TCP (`QUICKWAH_LANGUAGE=en`, `L=8`) on pure-Rust `emerconn/quickwah:v0.5.0` (`FROM scratch`, **19.9 MB** image with `whistle.cact` baked in).
>
> **Accuracy**: **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream).

### NAS & Desktop (`L=8`, `v0.5.0`)

| Metric | NAS — Celeron J4125 (4-core, SSE4.1 / no AVX) | Desktop — Ryzen 9 5950X (16-core, AVX2+FMA) |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | **413 ms** | **192 ms** |
| Memory (idle / post-request) | **31.5 / 52.8 MiB** | **35.8 / 58.3 MiB** |
| CPU time (3.75s / 11s) | **0.33 / 1.13 CPU-s** | **0.07 / 0.21 CPU-s** |
| `silence.wav` (1s) | **0.80 ms** | **0.20 ms** |
| `jfk_short.wav` (3.75s, burst) | **113 ms** (33.1× RT) | **11.1 ms** (338× RT) |
| `jfk.wav` (11s, burst) | **433 ms** (25.4× RT) | **37.6 ms** (293× RT) |
| Live-stream tail (3.75s / 11s) | **114 ms / 380 ms** (`≤ burst`) | **13.3 ms / 41.2 ms** |
| Live-stream tail + 1.0s VAD silence (`--reuse-encoder-on-silence`) | **150 ms / 268 ms** | **11.2 ms / 24.1 ms** |

### Decoder Layer Scaling (`QUICKWAH_LAYERS`)

`quickwah` `v0.5.0` latency and CPU time across decoder layer depths (0 dropped words at all depths; startup time and memory are unchanged across layers):

| Hardware & Metric | `L=8` | `L=6` | `L=4` |
| --- | ---: | ---: | ---: |
| NAS — `jfk_short.wav` (3.75s, burst / live-stream) | 113 / 114 ms | 97 / 99 ms | **79 / 78 ms** |
| NAS — `jfk.wav` (11s, burst / live-stream) | 433 / 380 ms | 361 / 319 ms | **303 / 262 ms** |
| NAS — CPU time (3.75s / 11s) | 0.33 / 1.13 CPU-s | 0.28 / 0.97 CPU-s | **0.24 / 0.83 CPU-s** |
| Desktop — `jfk_short.wav` (3.75s, burst / live-stream) | 11.1 / 13.3 ms | 12.9 / 12.0 ms | **8.5 / 10.7 ms** |
| Desktop — `jfk.wav` (11s, burst / live-stream) | 37.6 / 41.2 ms | **30.7** / 40.9 ms | 31.7 / **25.9 ms** |
| Desktop — CPU time (3.75s / 11s) | 0.07 / 0.21 CPU-s | 0.06 / 0.20 CPU-s | **0.05 / 0.17 CPU-s** |

### Comparison to Other Wyoming STT Servers

Typical CPU-only performance on J4125 / Raspberry Pi-class hardware for a ~3.75s voice command (`quickwah` and `arpena/whistle-wyoming` directly measured on Celeron J4125; other servers are typical CPU-only ranges; ratios are vs `quickwah` at default `L=8`):

| Wyoming STT Server | Latency | Image Size | CPU Time / Command | Memory | Live-Streaming | HA Keyword Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah` (`v0.5.0`)** | **0.08–0.11s** | **19.9 MB** | **0.24–0.33 CPU-s** | **32–53 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s (19.0× slower) | 184 MB (9.2× larger) | 6.43 CPU-s (19.7× more) | 48–64 MiB (1.2–1.5× more) | ❌ | ✅ |
| `faster-whisper` (`small-int8`) | ~3–8s (~27–71× slower) | ~800 MB–1.5 GB (~40–75× larger) | ~10–25 CPU-s (~31–77× more) | ~500–800 MiB (~9–15× more) | ❌ | ❌ |
| `faster-whisper` (`base-int8`) | ~1.5–3s (~13–27× slower) | ~800 MB–1.5 GB (~40–75× larger) | ~4–10 CPU-s (~12–31× more) | ~300–500 MiB (~6–9× more) | ❌ | ❌ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s (~7–13× slower) | ~800 MB–1.5 GB (~40–75× larger) | ~2–5 CPU-s (~6–15× more) | ~200–350 MiB (~4–7× more) | ❌ | ❌ |
| `whisper.cpp` (`base` / `small`) | ~1.5–5s (~13–44× slower) | ~100–250 MB (~5–13× larger) | ~4–18 CPU-s (~12–55× more) | ~150–400 MiB (~3–8× more) | ⚠️ Usually no | ❌ |
| `sherpa-onnx` (Moonshine / Zipformer) | ~0.3–0.9s (~2.6–8× slower) | ~200–400 MB (~10–20× larger) | ~1–3 CPU-s (~3–9× more) | ~150–400 MiB (~3–8× more) | ⚠️ Model-dependent | ❌ |
| `wyoming-vosk` | ~0.2–0.5s (~1.8–4.4× slower) | ~150–300 MB (~8–15× larger) | ~0.3–0.8 CPU-s (comparable–2.5× more) | ~100–200 MiB (~2–4× more) | ✅ | ⚠️ Limited |

> Directly compared to `arpena/whistle-wyoming:0.3.0` (Python wrapper around Cactus Compute's native C++ `libcactus` engine), pure-Rust `quickwah` is **16.5–19.0× faster** on Celeron J4125 (`113 ms` vs `2,148 ms` on 3.75s; `433 ms` vs `7,137 ms` on 11s; `413 ms` vs `1,572 ms` startup; `17.7–19.7×` less CPU) and **6.8–15.7× faster** on Ryzen 9 5950X (`11.1 ms` vs `75 ms` on 3.75s; `37.6 ms` vs `592 ms` on 11s; `192 ms` vs `601 ms` startup; `5.0–18.7×` less CPU), with zero C/C++ FFI.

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

> **Engine & Agent Benchmarks (`crates/needle-engine` / `quickwah-agent`)**: Measured with the standalone `bench_needle` release binary (`models/needle3.cact`, 33.70 MiB, warmup=1, median of 5 runs, `max_tokens=128`).
>
> Includes cold uncached baselines (`L=2..20`), **cached-prefix** (`PrefixKvCache`) utterance latency, **byte-level JSON Schema grammar-constrained decoding** (`ToolCallGrammar` / `TokenGrammarMask` / `generate_constrained`) overhead, and **probe-head** (`probe_pool`, `cactus_embed`, `confidence_head`) latency across `L=8, 12, 16, 20`. See [End-to-End & Multi-Target Containers](#end-to-end--multi-target-containers-quickwah--quickwah-sttagenttts) above for full container-to-container HTTP benchmarks.

### Hardware & Memory Summary

| Host | CPU / SIMD Path | Threads | Model Load | RSS After Load | Peak `VmHWM` |
| --- | --- | ---: | ---: | ---: | ---: |
| **NAS** | Intel Celeron J4125 @ 2.00 GHz (SSSE3/SSE4.1, no AVX) | 4 | 24.6 ms | 35.6 MiB | **78.7 MiB** |
| **Desktop** | AMD Ryzen 9 5950X (AVX2+FMA) | 32 | 11.5 ms | 38.0 MiB | **88.2 MiB** |

### Prefix KV Caching (`PrefixKvCache`) — Cold vs. Cached

Pre-computing the static `<tools>` prompt prefix once into a `PrefixKvCache` and restoring it in-place (`restore_into`) per utterance achieves **100% exact token parity** with cold prefill while cutting prefill latency by **3.5–16.8×** and end-to-end turn latency by **2.8–3.5×** on the 6-tool Home Assistant prompt (`ha_assist_multi`, 420 prefix + 18 suffix = 438 tokens):

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`ha_assist_multi`** (6 HA Assist tools, 420 prefix + 18 suffix = 438 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 944.51 | 850.92 | **50.86** | **16.73×** | 1263.50 | **447.32** | **2.82×** | 1408.2 |
| `L=12` | 1400.14 | 1305.60 | **78.59** | **16.61×** | 1922.57 | **684.74** | **2.81×** | 1936.4 |
| `L=16` | 2324.59 | 1778.10 | **106.87** | **16.64×** | 2635.24 | **946.87** | **2.78×** | 2464.6 |
| `L=20` | 2318.73 | 2186.45 | **130.26** | **16.79×** | 3070.22 | **1015.20** | **3.02×** | 2992.8 |

**`kitchen_lights`** (1 tool `set_lights`, 92 prefix + 12 suffix = 104 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 149.17 | 156.12 | **38.35** | **4.07×** | 386.36 | **267.85** | **1.44×** | 912.2 |
| `L=12` | 221.15 | 238.38 | **58.02** | **4.11×** | 507.51 | **331.62** | **1.53×** | 1192.9 |
| `L=16` | 294.92 | 321.52 | **77.87** | **4.13×** | 915.91 | **662.59** | **1.38×** | 1473.6 |
| `L=20` | 374.15 | 403.31 | **97.67** | **4.13×** | 870.83 | **564.31** | **1.54×** | 1754.3 |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`ha_assist_multi`** (6 HA Assist tools, 420 prefix + 18 suffix = 438 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 232.71 | 233.84 | **16.54** | **14.14×** | 314.69 | **97.75** | **3.22×** | 1408.2 |
| `L=12` | 344.17 | 353.34 | **24.50** | **14.42×** | 476.23 | **148.98** | **3.20×** | 1936.4 |
| `L=16` | 461.05 | 474.88 | **33.21** | **14.30×** | 650.40 | **204.55** | **3.18×** | 2464.6 |
| `L=20` | 581.01 | 589.57 | **41.48** | **14.21×** | 772.83 | **221.31** | **3.49×** | 2992.8 |

**`kitchen_lights`** (1 tool `set_lights`, 92 prefix + 12 suffix = 104 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 27.72 | 28.46 | **8.08** | **3.52×** | 75.61 | **55.04** | **1.37×** | 912.2 |
| `L=12` | 39.94 | 43.25 | **12.47** | **3.47×** | 100.19 | **69.96** | **1.43×** | 1192.9 |
| `L=16` | 53.48 | 58.49 | **16.56** | **3.53×** | 179.80 | **140.07** | **1.28×** | 1473.6 |
| `L=20` | 66.38 | 72.43 | **20.97** | **3.45×** | 168.38 | **117.24** | **1.44×** | 1754.3 |

### Byte-Level JSON Grammar-Constrained Decoding (`ToolCallGrammar` / `TokenGrammarMask`)

Measured on `ha_assist_multi` (6 HA Assist tools, cached prefix) comparing `generate_constrained` with `grammar = None` vs. `Some(&mask)`. One-time grammar compilation + vocabulary mask indexing takes **1.57 ms** on NAS and **0.34 ms** on Desktop. Every constrained run produces 100% schema-valid tool-call JSON (and at `L=12` prevents the unconstrained model from hallucinating an undeclared `set_thermostat` tool name, correcting it to `set_temperature`):

| Host | Depth | Unconstrained E2E (ms) | Constrained E2E (ms) | Overhead (ms) | Overhead (%) | Gen Tok (unc/con) | Valid JSON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **NAS (J4125)** | `L=8` | 446.49 | 488.97 | +42.48 | +9.5% | 54 / 58 | ✅ |
| **NAS (J4125)** | `L=12` | 684.12 | **682.45** | **-1.68** | **-0.2%** | 55 / 54 | ✅ |
| **NAS (J4125)** | `L=16` | 952.61 | **956.62** | **+4.01** | **+0.4%** | 58 / 58 | ✅ |
| **NAS (J4125)** | `L=20` | 1027.91 | **1041.11** | **+13.20** | **+1.3%** | 49 / 50 | ✅ |
| **Desktop (5950X)** | `L=8` | 97.92 | 104.41 | +6.50 | +6.6% | 53 / 57 | ✅ |
| **Desktop (5950X)** | `L=12` | 148.12 | **145.94** | **-2.18** | **-1.5%** | 55 / 54 | ✅ |
| **Desktop (5950X)** | `L=16` | 204.50 | **205.23** | **+0.74** | **+0.4%** | 58 / 58 | ✅ |
| **Desktop (5950X)** | `L=20` | 218.51 | **222.05** | **+3.54** | **+1.6%** | 49 / 49 | ✅ |

### Think-Token Budget Sweep (`max_think_tokens`)

Measured on `ha_assist_multi` (cached prefix, `PrefixKvCache::restore_into`, `ProbeAccumulator` disabled) across `max_think_tokens` budgets (`0`, `8`, `16`, `32`, `unlimited`). At `L=12`, setting `QUICKWAH_AGENT_MAX_THINK_TOKENS=0` emits `<think></think><tool_call>` immediately, cutting generated tokens from `54` to `26` and E2E latency by **1.92×** on NAS (`649.50 → 337.49 ms`) and **1.81×** on Desktop (`141.79 → 78.45 ms`) while preserving the exact `set_temperature` tool call. Mid-thought truncation (`8`, `16`) can cause empty `[]` tool outputs at `L=16`, so validate budgets at your chosen depth.

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

| Depth | Budget | E2E (ms) | Gen Tok | Think Tok | Valid JSON | Correct Tool Call |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `L=8` | `0` / `8` / `16` / `32` / `unlimited` | 78.30 / 132.11 / 183.04 / 467.04 / 467.06 | 5 / 13 / 21 / 57 / 57 | 0 / 8 / 16 / 27 / 27 | ✅ | ❌ |
| `L=12` | `0` | **337.49** | 26 | 0 | ✅ | ✅ |
| `L=12` | `8` | **424.02** | 34 | 8 | ✅ | ✅ |
| `L=12` | `16` | **521.97** | 42 | 16 | ✅ | ✅ |
| `L=12` | `32` | 651.00 | 54 | 28 | ✅ | ✅ |
| `L=12` | `unlimited` | 649.50 | 54 | 28 | ✅ | ✅ |
| `L=16` | `0` | **443.88** | 26 | 0 | ✅ | ✅ |
| `L=16` | `8` | 270.96 | 13 | 8 | ✅ | ❌ (`[]`) |
| `L=16` | `16` | 360.55 | 21 | 16 | ✅ | ❌ (`[]`) |
| `L=16` | `32` | 913.20 | 57 | 31 | ✅ | ✅ |
| `L=16` | `unlimited` | 912.80 | 57 | 31 | ✅ | ✅ |
| `L=20` | `0` / `8` / `16` / `32` / `unlimited` | 166.03 / 307.91 / 456.10 / 731.38 / 733.99 | 5 / 13 / 21 / 36 / 36 | 0 / 8 / 16 / 31 / 31 | ✅ | ❌ (`[]`) |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

| Depth | Budget | E2E (ms) | Gen Tok | Think Tok | Valid JSON | Correct Tool Call |
| ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `L=8` | `0` / `8` / `16` / `32` / `unlimited` | 19.96 / 31.91 / 44.42 / 102.23 / 101.47 | 5 / 13 / 21 / 57 / 57 | 0 / 8 / 16 / 27 / 27 | ✅ | ❌ |
| `L=12` | `0` | **78.45** | 26 | 0 | ✅ | ✅ |
| `L=12` | `8` | **95.95** | 34 | 8 | ✅ | ✅ |
| `L=12` | `16` | **113.93** | 42 | 16 | ✅ | ✅ |
| `L=12` | `32` | 142.39 | 54 | 28 | ✅ | ✅ |
| `L=12` | `unlimited` | 141.79 | 54 | 28 | ✅ | ✅ |
| `L=16` | `0` | **101.22** | 26 | 0 | ✅ | ✅ |
| `L=16` | `8` | 63.36 | 13 | 8 | ✅ | ❌ (`[]`) |
| `L=16` | `16` | 86.40 | 21 | 16 | ✅ | ❌ (`[]`) |
| `L=16` | `32` | 197.31 | 57 | 31 | ✅ | ✅ |
| `L=16` | `unlimited` | 196.78 | 57 | 31 | ✅ | ✅ |
| `L=20` | `0` / `8` / `16` / `32` / `unlimited` | 49.92 / 79.54 / 108.44 / 164.38 / 165.84 | 5 / 13 / 21 / 36 / 36 | 0 / 8 / 16 / 31 / 31 | ✅ | ❌ (`[]`) |

### Cached-Prefix `ProbeAccumulator` Off vs. On

When confidence gating is disabled (`QUICKWAH_AGENT_ACT_THRESHOLD=0.0` and `QUICKWAH_AGENT_CONFIRM_THRESHOLD=0.0`, the default), `quickwah-agent` skips `ProbeAccumulator` creation and per-token pooling completely. When enabled, `finalize_confidence()` computes confidence without unused `l2_normalize` embedding work (`ha_assist_multi`, cached prefix, `restore_into`):

| Host | Depth | Probe Off E2E (ms) | Probe On E2E (ms) | Savings (ms) | Savings (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NAS (J4125)** | `L=8` | **465.78** | 483.53 | +17.74 | +3.7% |
| **NAS (J4125)** | `L=12` | **650.09** | 682.27 | +32.18 | +4.7% |
| **NAS (J4125)** | `L=16` | **919.18** | 935.86 | +16.68 | +1.8% |
| **NAS (J4125)** | `L=20` | **735.24** | 756.48 | +21.24 | +2.8% |
| **Desktop (5950X)** | `L=8` | **102.05** | 103.48 | +1.43 | +1.4% |
| **Desktop (5950X)** | `L=12` | **142.41** | 145.63 | +3.22 | +2.2% |
| **Desktop (5950X)** | `L=16` | **198.38** | 199.77 | +1.38 | +0.7% |
| **Desktop (5950X)** | `L=20` | **164.47** | 169.36 | +4.89 | +2.9% |

> **Apples-to-apples note (`L=20`):** Both the Think-Token Budget Sweep and `ProbeAccumulator` Off vs. On tables run with `think_repetition_penalty = 1.15` and `force_tool_call_after_think = true`, whereas the Prefix KV Caching and Grammar-Constrained tables above use `GenerateOptions::default()` (`think_repetition_penalty = 1.0`, `force_tool_call_after_think = false`). At `L=12` both modes generate 54 tokens with the correct `set_temperature` tool call, but at `L=20` the `rep=1.15` + `force_tool_call_after_think=true` configuration emits an empty `[]` tool call in only 36 tokens (vs. 50 tokens for the full tool call under default options). As a result, `L=20` appears artificially faster than `L=16` (57 tokens) here; use the Grammar-Constrained or Prefix KV Caching tables for apples-to-apples `L=20` latency comparisons.

### Probe Heads (`forward_with_probe`, `probe_pool`, `cactus_embed`, `confidence_head`)

End-to-end `forward_with_probe` (backbone without `lm_head` + `probe_pool` + L2-normalized `cactus_embed` + `confidence_head` sigmoid) alongside isolated per-head latencies:

| Host | Input (Tokens) | Depth | `forward_with_probe` (ms) | `probe_pool` (ms) | `l2_normalize` (µs) | `confidence_head` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **NAS (J4125)** | `short_utterance` (7) | `L=8` | **21.29** | 0.43 | 4.5 | 12.4 |
| **NAS (J4125)** | `short_utterance` (7) | `L=12` | **31.84** | 0.61 | 4.3 | 11.9 |
| **NAS (J4125)** | `short_utterance` (7) | `L=16` | **42.21** | 0.78 | 4.4 | 12.4 |
| **NAS (J4125)** | `short_utterance` (7) | `L=20` | **52.65** | 0.91 | 4.3 | 11.9 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=8` | 184.26 | 2.67 | 5.7 | 14.4 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=12` | 271.72 | 3.71 | 5.7 | 14.2 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=16` | 363.88 | 4.83 | 5.4 | 14.5 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=20` | 454.15 | 5.90 | 5.6 | 14.9 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=8` | **3.50** | 0.07 | 2.2 | 2.9 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=12` | **5.25** | 0.10 | 2.2 | 2.9 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=16` | **6.96** | 0.12 | 2.2 | 2.9 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=20` | **8.72** | 0.15 | 2.2 | 2.9 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=8` | 29.86 | 0.48 | 2.3 | 3.0 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=12` | 45.00 | 0.73 | 2.3 | 3.0 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=16` | 61.42 | 0.92 | 2.3 | 3.0 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=20` | 76.86 | 1.18 | 2.4 | 3.0 |

### Cold Uncached Baseline (`L=2..20`)

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`kitchen_lights`** (1 tool `set_lights`: *"turn on the kitchen lights"*, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 43.70 | 2380.0 | 1.45 | 690.8 | 227.33 | 454.7 |
| `L=4` | 54 | 78.38 | 1326.9 | 2.22 | 449.9 | 198.41 | 571.0 |
| `L=8` | 54 | 155.49 | 668.8 | 4.10 | 243.7 | 377.32 | 803.5 |
| `L=12` | 45 | 236.60 | 439.6 | 5.97 | 167.4 | 505.24 | 1036.0 |
| `L=16` | 71 | 321.02 | 324.0 | 8.32 | 120.2 | 911.86 | 1268.5 |
| `L=20` | 47 | 404.78 | 256.9 | 10.25 | 97.5 | 889.43 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools: *"set the living room thermostat to 70 degrees fahrenheit"*, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 226.70 | 1932.1 | 2.35 | 426.1 | 522.16 | 821.5 |
| `L=4` | 62 | 422.53 | 1036.6 | 3.95 | 253.4 | 667.52 | 819.5 |
| `L=8` | 54 | 867.81 | 504.7 | 7.31 | 136.7 | 1262.80 | 1299.5 |
| `L=12` | 55 | 1313.54 | 333.5 | 11.04 | 90.6 | 1920.84 | 1779.5 |
| `L=16` | 58 | 1739.33 | 251.8 | 14.68 | 68.1 | 2601.72 | 2259.5 |
| `L=20` | 49 | 2195.51 | 199.5 | 18.26 | 54.8 | 3081.91 | 2739.5 |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`kitchen_lights`** (1 tool `set_lights`, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 7.92 | 13137.7 | 0.33 | 3049.1 | 49.55 | 454.7 |
| `L=4` | 54 | 14.25 | 7296.2 | 0.47 | 2127.5 | 38.92 | 571.0 |
| `L=8` | 54 | 29.09 | 3575.6 | 0.90 | 1113.1 | 77.23 | 803.5 |
| `L=12` | 45 | 43.09 | 2413.3 | 1.28 | 781.4 | 100.72 | 1036.0 |
| `L=16` | 71 | 57.96 | 1794.5 | 1.71 | 586.2 | 177.96 | 1268.5 |
| `L=20` | 47 | 72.01 | 1444.2 | 2.03 | 491.9 | 167.57 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 60.79 | 7205.4 | 0.47 | 2137.6 | 120.34 | 821.5 |
| `L=4` | 62 | 118.35 | 3700.9 | 0.81 | 1231.7 | 169.38 | 819.5 |
| `L=8` | 53 | 232.37 | 1884.9 | 1.51 | 661.3 | 311.92 | 1299.5 |
| `L=12` | 55 | 353.19 | 1240.1 | 2.22 | 450.9 | 475.17 | 1779.5 |
| `L=16` | 58 | 472.26 | 927.5 | 2.96 | 338.0 | 642.52 | 2259.5 |
| `L=20` | 49 | 590.66 | 741.5 | 3.62 | 276.2 | 766.60 | 2739.5 |

### Reproducing Needle 3 Benchmarks

```bash
# Local host (requires models/needle3.cact)
cargo run --release --example bench_needle

# Remote NAS (builds static musl binary, runs on NAS, cleans up temp dir)
./scripts/bench-agent-nas.sh
```

---

## KittenTTS 2 (`tts-engine` — Pico 7.2M & Nano 17M)

Measured with `crates/tts-engine/examples/bench_tts.rs` (release build, `--warmup 1 --runs 5`, voice `eleanor`, speed `1.0`, 24 kHz output, FP32 `safetensors` weights) on Desktop and via `scripts/bench-tts-nas.sh` (static `x86_64-unknown-linux-musl` binary) on the NAS.

Test utterances:
- `short_confirm`: `"Done."`
- `light_on`: `"Turned on the kitchen lights."`
- `thermostat`: `"The living room thermostat is set to seventy two degrees."`
- `timer_multi`: `"Timer set for fifteen minutes. I will let you know when it finishes."`

### Desktop — AMD Ryzen 9 5950X (16c/32t, AVX2+FMA)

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

### NAS — Intel Celeron J4125 (4c, SSE4.1, no AVX)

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

### Reproducing KittenTTS 2 Benchmarks

```bash
# Local host (requires KittenTTS 2 Pico or Nano model directory)
cargo run --release --package tts-engine --example bench_tts -- --model-dir /path/to/kitten-tts-2-pico

# Remote NAS (builds static musl binary, runs on NAS, cleans up temp dir)
./scripts/bench-tts-nas.sh /path/to/kitten-tts-2-pico
```
