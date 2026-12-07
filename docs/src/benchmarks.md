# Benchmarks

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

> **Uncached engine baseline (Phase 3 / `crates/needle-engine`)**: Measured with the standalone `bench_needle` release binary (`models/needle3.cact`, 33.70 MiB, warmup=1, median of 5 runs, `max_tokens=128`).
>
> These numbers establish the raw uncached engine baseline before prefix KV caching ([#116](https://github.com/emerconn/quickwah/issues/116), which caches the static `<tools>` prompt prefix across turns) and will transition to container-to-container benchmarks once the `quickwah-agent` and `quickwah-all` `FROM scratch` images ship ([#116](https://github.com/emerconn/quickwah/issues/116) / [#118](https://github.com/emerconn/quickwah/issues/118)).

### Hardware & Memory Summary

| Host | CPU / SIMD Path | Threads | Model Load | RSS After Load | Peak `VmHWM` |
| --- | --- | ---: | ---: | ---: | ---: |
| **NAS** | Intel Celeron J4125 @ 2.00 GHz (SSSE3/SSE4.1, no AVX) | 4 | 18.2 ms | 22.1 MiB | **83.5 MiB** |
| **Desktop** | AMD Ryzen 9 5950X (AVX2+FMA) | 32 | 7.4 ms | 24.2 MiB | **85.8 MiB** |

### NAS — Celeron J4125 (4-core, SSSE3/SSE4.1 / no AVX)

**`kitchen_lights`** (1 tool `set_lights`: *"turn on the kitchen lights"*, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 90.38 | 1150.7 | 1.99 | 503.6 | 342.31 | 454.7 |
| `L=4` | 54 | 162.75 | 639.0 | 3.08 | 324.5 | 328.94 | 571.0 |
| `L=8` | 54 | 322.21 | 322.8 | 5.63 | 177.5 | 626.83 | 803.5 |
| `L=12` | 45 | 489.99 | 212.2 | 8.19 | 122.2 | 857.63 | 1036.0 |
| `L=16` | 71 | 662.60 | 157.0 | 11.01 | 90.9 | 1441.59 | 1268.5 |
| `L=20` | 47 | 828.17 | 125.6 | 13.42 | 74.5 | 1459.02 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools: *"set the living room thermostat to 70 degrees fahrenheit"*, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 527.71 | 830.0 | 2.64 | 378.5 | 862.70 | 821.5 |
| `L=4` | 62 | 978.16 | 447.8 | 4.42 | 226.2 | 1253.09 | 819.5 |
| `L=8` | 53 | 1963.70 | 223.0 | 8.26 | 121.1 | 2400.90 | 1299.5 |
| `L=12` | 55 | 2978.63 | 147.0 | 12.27 | 81.5 | 3653.58 | 1779.5 |
| `L=16` | 58 | 4013.45 | 109.1 | 16.33 | 61.2 | 4961.64 | 2259.5 |
| `L=20` | 49 | 5037.58 | 86.9 | 20.30 | 49.3 | 6032.16 | 2739.5 |

### Desktop — Ryzen 9 5950X (16-core, AVX2+FMA)

**`kitchen_lights`** (1 tool `set_lights`, 104 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 16.04 | 6483.0 | 0.36 | 2793.9 | 61.74 | 454.7 |
| `L=4` | 54 | 29.70 | 3501.6 | 0.48 | 2097.9 | 55.40 | 571.0 |
| `L=8` | 54 | 57.66 | 1803.8 | 0.92 | 1092.0 | 105.85 | 803.5 |
| `L=12` | 46 | 85.96 | 1209.9 | 1.32 | 755.4 | 145.85 | 1036.0 |
| `L=16` | 71 | 113.68 | 914.8 | 1.75 | 570.8 | 237.99 | 1268.5 |
| `L=20` | 47 | 142.34 | 730.6 | 2.10 | 476.1 | 241.23 | 1501.0 |

**`ha_assist_multi`** (6 HA Assist tools, 438 prompt tokens):

| Depth | Gen Tok | Prefill (ms) | Prefill (tok/s) | Decode (ms/tok) | Decode (tok/s) | E2E (ms) | KV Cache (KiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `L=2` | 128 | 101.64 | 4309.2 | 0.49 | 2050.8 | 164.16 | 821.5 |
| `L=4` | 62 | 188.14 | 2328.0 | 0.83 | 1207.5 | 238.98 | 819.5 |
| `L=8` | 53 | 375.07 | 1167.8 | 1.56 | 642.8 | 457.51 | 1299.5 |
| `L=12` | 55 | 560.34 | 781.7 | 2.30 | 435.7 | 687.01 | 1779.5 |
| `L=16` | 58 | 755.89 | 579.4 | 2.99 | 334.4 | 928.48 | 2259.5 |
| `L=20` | 44 | 936.84 | 467.5 | 3.71 | 269.8 | 1101.97 | 2739.5 |

### Reproducing Needle 3 Benchmarks

```bash
# Local host (requires models/needle3.cact)
cargo run --release --example bench_needle

# Remote NAS (builds static musl binary, runs on NAS, cleans up temp dir)
./scripts/bench-needle-nas.sh
```
