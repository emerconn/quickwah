# Benchmarks

> Measured end-to-end over Wyoming TCP (`QUICKWAH_LANGUAGE=en`, `L=8`) on pure-Rust `emerconn/quickwah:v0.5.0` (`FROM scratch`, **19.9 MB** image with `whistle.cact` baked in).
>
> **Accuracy**: **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream).

## NAS & Desktop (`L=8`, `v0.5.0`)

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

## Decoder Layer Scaling (`QUICKWAH_LAYERS`)

`quickwah` `v0.5.0` latency and CPU time across decoder layer depths (0 dropped words at all depths; startup time and memory are unchanged across layers):

| Hardware & Metric | `L=8` | `L=6` | `L=4` |
| --- | ---: | ---: | ---: |
| NAS — `jfk_short.wav` (3.75s, burst / live-stream) | 113 / 114 ms | 97 / 99 ms | **79 / 78 ms** |
| NAS — `jfk.wav` (11s, burst / live-stream) | 433 / 380 ms | 361 / 319 ms | **303 / 262 ms** |
| NAS — CPU time (3.75s / 11s) | 0.33 / 1.13 CPU-s | 0.28 / 0.97 CPU-s | **0.24 / 0.83 CPU-s** |
| Desktop — `jfk_short.wav` (3.75s, burst / live-stream) | 11.1 / 13.3 ms | 12.9 / 12.0 ms | **8.5 / 10.7 ms** |
| Desktop — `jfk.wav` (11s, burst / live-stream) | 37.6 / 41.2 ms | **30.7** / 40.9 ms | 31.7 / **25.9 ms** |
| Desktop — CPU time (3.75s / 11s) | 0.07 / 0.21 CPU-s | 0.06 / 0.20 CPU-s | **0.05 / 0.17 CPU-s** |

## Comparison to Other Wyoming STT Servers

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

## Reproducing Benchmarks

The repository includes a zero-dependency Wyoming benchmark client (`scripts/bench_client.py`) that measures `audio-stop` → final `transcript` latency in both `burst` and `live` (64 ms paced chunks) modes:

```bash
# Wait for the server to respond to Wyoming `describe`
./scripts/bench_client.py --wait-ready 10300

# Run 5 burst iterations (with 1 warmup) against a 16 kHz mono WAV
./scripts/bench_client.py 10300 tests/fixtures/jfk_short.wav 5 burst --warmup 1

# Run 5 live-streamed iterations
./scripts/bench_client.py 10300 tests/fixtures/jfk_short.wav 5 live --warmup 1
```
