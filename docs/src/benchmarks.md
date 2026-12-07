# Benchmarks

## End-to-End & Multi-Target Containers (`quickwah` / `quickwah-{stt,agent,tts}`)

> Measured container-to-container over Wyoming TCP (`10300` STT, `10200` TTS) and HTTP `/v1/chat/completions` (`8080` Agent) using `scripts/bench-e2e-nas.sh` and `scripts/bench_e2e_client.py` (`jfk_short.wav` 3.75s, 6-tool `ha_assist_multi` / 438 prompt tokens, KittenTTS 2 Pico `eleanor` 3.08s reply; median of 3 runs on NAS and 5 runs on Desktop).

### Container Image Sizes (`linux/amd64`, `FROM scratch`, static musl, non-root)

| Target | GHCR Package | Binary | Baked Models | Unpacked | Compressed (Pull) |
| --- | --- | ---: | --- | ---: | ---: |
| `stt` | `ghcr.io/emerconn/quickwah-stt` | 3.01 MB | `whistle.cact` (16.9 MB) | **20.1 MB** | **17.5 MB** |
| `agent` | `ghcr.io/emerconn/quickwah-agent` | 2.95 MB | `needle3.cact` (35.3 MB) | **38.4 MB** | **35.1 MB** |
| `tts` | `ghcr.io/emerconn/quickwah-tts` | 14.0 MB | `kitten-tts-2-pico` (31.1 MB) | **45.1 MB** | **34.9 MB** |
| `all` | `ghcr.io/emerconn/quickwah` | 15.9 MB | All 3 models (83.3 MB) | **99.4 MB** | **85.4 MB** |

### Standalone Containers

| Host | Container | Metric | Median Latency (ms) | Idle / Peak RSS (MiB) | CPU-s / req |
| --- | --- | --- | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-stt` (`L=8`) | burst / live | **115.8 / 114.2** | 42.5 / 58.4 | 0.33 |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-agent` (`L=12`) | cold / cached (54 tok, 12.2 tok/s) | **7,735.4 / 4,425.6** | 23.7 / 112.2 | 5.75 |
| **NAS** — Celeron J4125 (no AVX) | `quickwah-tts` (Pico) | 3.08s reply (RTF **0.276**) | **848.0** | 111.6 / 141.7 | 2.23 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-stt` (`L=8`) | burst / live | **13.3 / 12.1** | 43.0 / 58.7 | 0.07 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-agent` (`L=12`) | cold / cached (54 tok, 60.4 tok/s) | **1,613.3 / 893.4** | 24.8 / 110.7 | 1.11 |
| **Desktop** — Ryzen 9 5950X (AVX2) | `quickwah-tts` (Pico) | 3.08s reply (RTF **0.055**) | **169.2** | 111.9 / 141.9 | 0.61 |

### All-in-One Container (`ghcr.io/emerconn/quickwah`) — End-to-End Pipeline

Full `STT (L=8) → Agent (L=4..20) → TTS (Pico)` turn measured against the single all-in-one container. Running `quickwah` all-in-one saves **14–60 MiB peak RSS** compared to running the three standalone containers separately (`252.7–298.3 MiB` vs `312.3 MiB` on NAS; `250.7–296.7 MiB` vs `311.3 MiB` on Desktop) while sharing one `rayon` thread pool and one Home Assistant WebSocket connection.

> **Note:** Container-to-container `quickwah-agent` timings include the full `ConversationAgent` pipeline (`PrefixKvCache`, byte-level JSON grammar constraints, `confidence_head` probe scoring, and HTTP JSON serialization), unlike the raw `bench_needle` engine microbenchmark below.

#### NAS — Intel Celeron J4125 (4-core, SSE4.1 / no AVX, median of 3 runs)

| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E (ms) | Cached E2E (ms) | Idle / Peak RSS (MiB) | CPU-s / turn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=4` | 2,768.2 | 1,533.9 | 39.8 | 113.2 | 819.9 | 3,771.7 | **2,471.7** | 173.8 / 252.7 | 4.58 |
| `L=8` | 5,295.4 | 2,970.8 | 19.2 | 152.1 | 828.2 | 6,208.7 | **3,976.5** | 174.1 / 265.8 | 6.61 |
| `L=12` | 7,771.7 | 4,409.4 | 12.2 | 111.9 | 829.5 | 8,734.5 | **5,361.0** | 173.7 / 279.5 | 8.68 |
| `L=16` | 10,595.5 | 6,034.5 | 9.6 | 126.7 | 826.6 | 11,624.7 | **6,999.4** | 173.8 / 290.1 | 10.92 |
| `L=20` | 12,791.6 | 7,246.7 | 6.9 | 118.8 | 836.8 | 13,752.4 | **8,303.4** | 173.9 / 298.3 | 12.67 |

#### Desktop — AMD Ryzen 9 5950X (16-core, AVX2+FMA, median of 5 runs)

| Depth | Cold Agent (ms) | Cached Agent (ms) | Cached tok/s | STT (ms) | TTS (ms) | Cold E2E (ms) | Cached E2E (ms) | Idle / Peak RSS (MiB) | CPU-s / turn |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=4` | 579.6 | 304.3 | 200.5 | 13.7 | 161.6 | 768.8 | **479.2** | 175.5 / 250.7 | 1.04 |
| `L=8` | 1,081.8 | 597.1 | 95.5 | 14.4 | 164.5 | 1,274.4 | **772.3** | 175.1 / 263.6 | 1.42 |
| `L=12` | 1,572.7 | 880.6 | 61.3 | 13.3 | 159.8 | 1,756.3 | **1,051.7** | 175.2 / 277.2 | 1.77 |
| `L=16` | 2,108.9 | 1,196.8 | 48.5 | 14.1 | 167.6 | 2,297.1 | **1,390.6** | 174.8 / 288.1 | 2.20 |
| `L=20` | 2,570.2 | 1,397.6 | 31.5 | 13.9 | 165.9 | 2,759.2 | **1,589.3** | 176.0 / 296.7 | 2.48 |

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
| **NAS** | Intel Celeron J4125 @ 2.00 GHz (SSSE3/SSE4.1, no AVX) | 4 | 18.1 ms | 21.7 MiB | **94.3 MiB** |
| **Desktop** | AMD Ryzen 9 5950X (AVX2+FMA) | 32 | 8.2 ms | 24.4 MiB | **97.9 MiB** |

### Prefix KV Caching (`PrefixKvCache`) — Cold vs. Cached

Pre-computing the static `<tools>` prompt prefix once into a `PrefixKvCache` and restoring it per utterance achieves **100% exact token parity** with cold prefill while cutting prefill latency by **7–18×** and end-to-end turn latency by **4.2–5.0×** on the 6-tool Home Assistant prompt (`ha_assist_multi`, 420 prefix + 18 suffix = 438 tokens):

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`ha_assist_multi`** (6 HA Assist tools, 420 prefix + 18 suffix = 438 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 1851.24 | 1954.50 | **109.68** | **17.82×** | 2392.31 | **548.50** | **4.36×** | 1299.6 |
| `L=12` | 2800.73 | 2973.35 | **167.70** | **17.73×** | 3655.21 | **842.84** | **4.34×** | 1779.6 |
| `L=16` | 3782.91 | 4006.07 | **227.01** | **17.65×** | 4952.40 | **1173.21** | **4.22×** | 2259.6 |
| `L=20` | 4736.05 | 5009.19 | **280.18** | **17.88×** | 6000.22 | **1268.87** | **4.73×** | 2739.7 |

**`kitchen_lights`** (1 tool `set_lights`, 92 prefix + 12 suffix = 104 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 281.31 | 326.05 | **41.61** | **7.84×** | 631.69 | **344.81** | **1.83×** | 803.5 |
| `L=12` | 428.19 | 488.73 | **62.71** | **7.79×** | 857.85 | **433.41** | **1.98×** | 1036.1 |
| `L=16` | 573.56 | 659.45 | **84.17** | **7.84×** | 1440.66 | **869.17** | **1.66×** | 1268.6 |
| `L=20` | 721.99 | 826.82 | **104.91** | **7.88×** | 1454.33 | **731.39** | **1.99×** | 1501.1 |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`ha_assist_multi`** (6 HA Assist tools, 420 prefix + 18 suffix = 438 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 361.72 | 378.51 | **22.78** | **16.61×** | 461.19 | **105.00** | **4.39×** | 1299.6 |
| `L=12` | 540.98 | 572.43 | **34.38** | **16.65×** | 698.52 | **159.50** | **4.38×** | 1779.6 |
| `L=16` | 727.12 | 762.10 | **45.65** | **16.70×** | 935.66 | **219.32** | **4.27×** | 2259.6 |
| `L=20` | 898.88 | 951.00 | **57.33** | **16.59×** | 1113.99 | **220.82** | **5.04×** | 2739.7 |

**`kitchen_lights`** (1 tool `set_lights`, 92 prefix + 12 suffix = 104 tokens):

| Depth | Prefix Build (ms) | Cold Prefill (ms) | Cached Prefill (ms) | Prefill Speedup | Cold E2E (ms) | Cached E2E (ms) | E2E Speedup | Prefix KV (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=8` | 49.16 | 56.46 | **7.66** | **7.37×** | 105.08 | **56.56** | **1.86×** | 803.5 |
| `L=12` | 76.15 | 85.36 | **11.65** | **7.33×** | 146.31 | **72.53** | **2.02×** | 1036.1 |
| `L=16` | 103.07 | 114.44 | **16.05** | **7.13×** | 241.56 | **141.93** | **1.70×** | 1268.6 |
| `L=20` | 125.03 | 143.22 | **19.32** | **7.41×** | 241.58 | **118.04** | **2.05×** | 1501.1 |

### Byte-Level JSON Grammar-Constrained Decoding (`ToolCallGrammar` / `TokenGrammarMask`)

Measured on `ha_assist_multi` (6 HA Assist tools, cached prefix) comparing `generate_constrained` with `grammar = None` vs. `Some(&mask)`. One-time grammar compilation + vocabulary mask indexing takes **1.53 ms** on NAS and **0.38 ms** on Desktop. Every constrained run produces 100% schema-valid tool-call JSON (and at `L=12` prevents the unconstrained model from hallucinating an undeclared `set_thermostat` tool name, correcting it to `set_temperature`):

| Host | Depth | Unconstrained E2E (ms) | Constrained E2E (ms) | Overhead (ms) | Overhead (%) | Gen Tok (unc/con) | Valid JSON |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **NAS (J4125)** | `L=8` | 549.54 | 596.26 | +46.73 | +8.5% | 53 / 57 | ✅ |
| **NAS (J4125)** | `L=12` | 842.18 | **845.45** | **+3.28** | **+0.4%** | 55 / 54 | ✅ |
| **NAS (J4125)** | `L=16` | 1172.83 | **1198.35** | **+25.52** | **+2.2%** | 58 / 58 | ✅ |
| **NAS (J4125)** | `L=20` | 1269.10 | **1309.49** | **+40.39** | **+3.2%** | 49 / 50 | ✅ |
| **Desktop (5950X)** | `L=8` | 106.84 | 113.64 | +6.80 | +6.4% | 53 / 57 | ✅ |
| **Desktop (5950X)** | `L=12` | 159.87 | **159.20** | **-0.67** | **-0.4%** | 55 / 54 | ✅ |
| **Desktop (5950X)** | `L=16` | 221.58 | **221.68** | **+0.10** | **+0.0%** | 58 / 58 | ✅ |
| **Desktop (5950X)** | `L=20` | 218.87 | **222.68** | **+3.81** | **+1.7%** | 44 / 44 | ✅ |

### Probe Heads (`forward_with_probe`, `probe_pool`, `cactus_embed`, `confidence_head`)

End-to-end `forward_with_probe` (backbone without `lm_head` + `probe_pool` + L2-normalized `cactus_embed` + `confidence_head` sigmoid) alongside isolated per-head latencies:

| Host | Input (Tokens) | Depth | `forward_with_probe` (ms) | `probe_pool` (ms) | `l2_normalize` (µs) | `confidence_head` (µs) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **NAS (J4125)** | `short_utterance` (7) | `L=8` | **21.22** | 0.43 | 4.3 | 12.0 |
| **NAS (J4125)** | `short_utterance` (7) | `L=12` | **32.17** | 0.62 | 4.5 | 12.1 |
| **NAS (J4125)** | `short_utterance` (7) | `L=16` | **42.96** | 0.77 | 4.3 | 11.9 |
| **NAS (J4125)** | `short_utterance` (7) | `L=20` | **54.02** | 0.97 | 4.3 | 12.0 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=8` | 333.02 | 2.71 | 5.6 | 14.5 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=12` | 502.30 | 3.85 | 5.4 | 14.6 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=16` | 679.95 | 4.80 | 5.4 | 14.5 |
| **NAS (J4125)** | `kitchen_lights_prompt` (104) | `L=20` | 848.89 | 5.97 | 5.4 | 14.7 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=8` | **3.45** | 0.07 | 2.2 | 2.9 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=12` | **5.12** | 0.09 | 2.2 | 2.9 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=16` | **6.91** | 0.12 | 2.2 | 2.8 |
| **Desktop (5950X)** | `short_utterance` (7) | `L=20` | **8.80** | 0.15 | 2.2 | 2.8 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=8` | 58.74 | 0.50 | 2.3 | 2.8 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=12` | 87.80 | 0.71 | 2.2 | 2.8 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=16` | 116.61 | 0.88 | 2.2 | 2.8 |
| **Desktop (5950X)** | `kitchen_lights_prompt` (104) | `L=20` | 144.93 | 1.07 | 2.6 | 2.8 |

### Cold Uncached Baseline (`L=2..20`)

#### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`kitchen_lights`** (1 tool `set_lights`: *"turn on the kitchen lights"*, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 89.05 | 1167.9 | 1.99 | 502.4 | 342.37 | 454.7 |
| `L=4` | 54 | 162.22 | 641.1 | 3.08 | 324.6 | 328.66 | 571.0 |
| `L=8` | 54 | 320.41 | 324.6 | 5.63 | 177.7 | 624.01 | 803.5 |
| `L=12` | 45 | 488.97 | 212.7 | 8.24 | 121.4 | 859.83 | 1036.0 |
| `L=16` | 71 | 661.65 | 157.2 | 10.97 | 91.1 | 1439.94 | 1268.5 |
| `L=20` | 47 | 827.27 | 125.7 | 13.39 | 74.7 | 1457.76 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools: *"set the living room thermostat to 70 degrees fahrenheit"*, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 525.10 | 834.1 | 2.65 | 377.0 | 861.25 | 821.5 |
| `L=4` | 62 | 974.17 | 449.6 | 4.43 | 225.7 | 1251.29 | 819.5 |
| `L=8` | 53 | 1953.52 | 224.2 | 8.27 | 120.9 | 2393.17 | 1299.5 |
| `L=12` | 55 | 2968.60 | 147.5 | 12.29 | 81.4 | 3640.13 | 1779.5 |
| `L=16` | 58 | 3990.97 | 109.7 | 16.28 | 61.4 | 4934.14 | 2259.5 |
| `L=20` | 49 | 5009.90 | 87.4 | 20.30 | 49.3 | 6016.82 | 2739.5 |

#### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`kitchen_lights`** (1 tool `set_lights`, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 16.02 | 6492.5 | 0.33 | 3061.7 | 58.23 | 454.7 |
| `L=4` | 54 | 28.76 | 3615.8 | 0.49 | 2057.9 | 55.00 | 571.0 |
| `L=8` | 54 | 57.39 | 1812.1 | 0.90 | 1110.7 | 106.87 | 803.5 |
| `L=12` | 46 | 85.28 | 1219.6 | 1.30 | 772.2 | 145.15 | 1036.0 |
| `L=16` | 71 | 114.66 | 907.0 | 1.74 | 574.6 | 239.17 | 1268.5 |
| `L=20` | 47 | 144.11 | 721.7 | 2.22 | 449.8 | 250.49 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 102.62 | 4268.2 | 0.49 | 2052.6 | 163.57 | 821.5 |
| `L=4` | 62 | 189.75 | 2308.3 | 0.84 | 1184.1 | 241.92 | 819.5 |
| `L=8` | 53 | 385.71 | 1135.6 | 1.57 | 637.0 | 466.95 | 1299.5 |
| `L=12` | 55 | 600.81 | 729.0 | 2.58 | 388.1 | 752.64 | 1779.5 |
| `L=16` | 58 | 769.80 | 569.0 | 2.99 | 334.7 | 943.72 | 2259.5 |
| `L=20` | 44 | 960.50 | 456.0 | 3.71 | 269.3 | 1125.84 | 2739.5 |

### Reproducing Needle 3 Benchmarks

```bash
# Local host (requires models/needle3.cact)
cargo run --release --example bench_needle

# Remote NAS (builds static musl binary, runs on NAS, cleans up temp dir)
./scripts/bench-needle-nas.sh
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
