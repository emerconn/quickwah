# quickwah

The fastest & lightest [Wyoming](https://github.com/rhasspy/wyoming) STT, powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle).

**Compared to `faster-whisper`**: **3–30× faster** on low-power CPUs, **~10× less memory**, **~40× smaller image**, and **3–33× less CPU per command**—with live-streaming and Home Assistant keyword biasing built in. ([Benchmarks](#benchmarks))

- **Tiny image**: `FROM scratch` ~20 MB multi-arch with `whistle.cact` baked in.
- **Runtime SIMD**: AVX2+FMA, SSSE3/SSE4.1 (non-AVX CPUs like Celeron J4125), and ARM64 NEON/dotprod.
- **Live-streaming**: Flicker-free 2-pass word commitment, >30 second sliding window, and `--no-streaming` batch mode.
- **Keyword biasing**: Optional Home Assistant WebSocket entity sync + custom keywords.

> *Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

## Quick Start

```yaml
services:
  quickwah:
    image: ghcr.io/emerconn/quickwah:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300"
    environment:
      QUICKWAH_LANGUAGE: en
      HA_URL: http://homeassistant.local:8123
      HA_TOKEN: ${HA_TOKEN}
      # QUICKWAH_LAYERS: "8"
      # QUICKWAH_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
```

## Configuration

| Flag | Env | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | Bind URI |
| `--model` | `QUICKWAH_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` |
| `--language` | `QUICKWAH_LANGUAGE` | *(auto)* | Force language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) |
| `--layers` | `QUICKWAH_LAYERS` | `8` | Decoder layers (`2..=8`) |
| `--threads` | `QUICKWAH_THREADS` | *(auto, max 8)* | Inference thread count |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant URL (`http`/`https`/`ws`/`wss`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived token |
| `--ha-refresh-secs` | `QUICKWAH_REFRESH_SECS` | `3600` | Entity keyword refresh interval (s) |
| `--extra-keywords` | `QUICKWAH_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra bias keywords |
| `--max-concurrent` | `QUICKWAH_MAX_CONCURRENT` | `1` | Max concurrent requests |
| `--stream-interval-ms` | `QUICKWAH_STREAM_INTERVAL_MS` | `1000` | Interim decode interval in ms (`>= 250`) |
| `--no-streaming` | `QUICKWAH_STREAMING` | `true` | Disable live-streaming (`false`) |
| `--reuse-encoder-on-silence` | `QUICKWAH_REUSE_ENCODER_ON_SILENCE` | `false` | Reuse cached encoder state on `audio-stop` when trailing audio is pure silence |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

## Benchmarks

> [!NOTE]
> Measured end-to-end over Wyoming TCP (`QUICKWAH_LANGUAGE=en`, `L=8`) comparing `arpena/whistle-wyoming:0.3.0` (Python wrapper around Cactus Compute's native C++ `libcactus` engine) vs pure-Rust `emerconn/quickwah:v0.4.2`.
> - **Faster than native C++ `libcactus`**: **2.9–7.7× faster** on AVX2+FMA desktop and **7.9–8.2× faster** on non-AVX Celeron J4125 with zero C/C++ FFI
> - **Image size**: **19.9 MB** vs 184.1 MB (**9.2× smaller**, weights baked in)
> - **Accuracy**: ✅ **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream)

### NAS — Intel Celeron J4125 (4-core x86-64, SSE4.1 / no AVX)

| Metric | Python `0.3.0` | Rust `v0.4.2` |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | 1,572 ms | **462 ms** (3.4× faster) |
| Memory (idle / post-request) | 48.0 / 64.1 MiB | **29.7 / 46.5 MiB** (1.4–1.6× less) |
| CPU time (3.75s / 11s) | 6.43 / 20.00 CPU-s | **0.75 / 2.46 CPU-s** (8.1–8.6× less) |
| `silence.wav` (1s) | 6.94 ms | **2.85 ms** (2.4× faster) |
| `jfk_short.wav` (3.75s, burst) | 2,148 ms (1.7× RT) | **271 ms** (13.8× RT, 7.9× faster) |
| `jfk.wav` (11s, burst) | 7,137 ms (1.5× RT) | **871 ms** (12.6× RT, 8.2× faster) |
| Live-stream tail (3.75s / 11s) | *not supported* | **261 ms / 899 ms** (`+2.20s` 1st chunk) |

### Desktop — AMD Ryzen 9 5950X (16-core x86-64, AVX2+FMA)

| Metric | Python `0.3.0` | Rust `v0.4.2` |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | 601 ms | **189 ms** (3.2× faster) |
| Memory (idle / post-request) | 51.1 / 67.6 MiB | **33.5 / 50.7 MiB** (1.3–1.5× less) |
| CPU time (3.75s / 11s) | 0.34 / 3.93 CPU-s | **0.13 / 0.37 CPU-s** (2.6–10.6× less) |
| `silence.wav` (1s) | 2.18 ms | **0.88 ms** (2.5× faster) |
| `jfk_short.wav` (3.75s, burst) | 75 ms (49.8× RT) | **26.2 ms** (143.1× RT, 2.9× faster) |
| `jfk.wav` (11s, burst) | 592 ms (18.6× RT) | **77.1 ms** (142.7× RT, 7.7× faster) |
| Live-stream tail (3.75s / 11s) | *not supported* | **26.1 ms / 67.3 ms** (`+2.20s` 1st chunk) |

### Decoder Layer Scaling (`QUICKWAH_LAYERS`)

Rust `v0.4.2` latency and CPU time across decoder layer depths (0 dropped words at all depths; startup time and memory are unchanged across layers; Python does not support layer tuning):

| Hardware & Metric | `L=8` | `L=6` | `L=4` |
| --- | ---: | ---: | ---: |
| NAS — `jfk_short.wav` (3.75s, burst / live-stream) | 271 / 261 ms | 219 / 219 ms | **188 / 208 ms** |
| NAS — `jfk.wav` (11s, burst / live-stream) | 871 / 899 ms | 742 / 791 ms | **628 / 659 ms** |
| NAS — CPU time (3.75s / 11s) | 0.75 / 2.46 CPU-s | 0.64 / 2.14 CPU-s | **0.57 / 1.87 CPU-s** |
| Desktop — `jfk_short.wav` (3.75s, burst / live-stream) | 26.2 / 26.1 ms | 23.1 / 22.3 ms | **20.6 / 21.7 ms** |
| Desktop — `jfk.wav` (11s, burst / live-stream) | 77.1 / 67.3 ms | **66.9** / 63.6 ms | 74.9 / **53.8 ms** |
| Desktop — CPU time (3.75s / 11s) | 0.13 / 0.37 CPU-s | 0.11 / 0.33 CPU-s | **0.10 / 0.32 CPU-s** |

### Comparison to Other Wyoming STT Servers

Typical CPU-only performance on J4125 / Raspberry Pi-class hardware for a ~3.75s voice command (`quickwah` and `arpena/whistle-wyoming` directly measured on Celeron J4125; other servers are typical CPU-only ranges; ratios are vs `quickwah` at default `L=8`):

| Wyoming STT Server | Latency | CPU Time / Command | Image Size | Memory | Live-Streaming | HA Keyword Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah` (`v0.4.2`)** | **0.19–0.27s** | **0.57–0.75 CPU-s** | **19.9 MB** | **30–47 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s (7.9× slower) | 6.43 CPU-s (8.6× more) | 184 MB (9.2× larger) | 48–64 MiB (1.4–1.6× more) | ❌ | ✅ |
| `faster-whisper` (`small-int8`) | ~3–8s (~11–30× slower) | ~10–25 CPU-s (~13–33× more) | ~800 MB–1.5 GB (~40–75× larger) | ~500–800 MiB (~11–17× more) | ❌ | ❌ |
| `faster-whisper` (`base-int8`) | ~1.5–3s (~6–11× slower) | ~4–10 CPU-s (~5–13× more) | ~800 MB–1.5 GB (~40–75× larger) | ~300–500 MiB (~6–11× more) | ❌ | ❌ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s (~3–6× slower) | ~2–5 CPU-s (~3–7× more) | ~800 MB–1.5 GB (~40–75× larger) | ~200–350 MiB (~4–8× more) | ❌ | ❌ |
| `whisper.cpp` (`base` / `small`) | ~1.5–5s (~6–18× slower) | ~4–18 CPU-s (~5–24× more) | ~100–250 MB (~5–13× larger) | ~150–400 MiB (~3–9× more) | ⚠️ Usually no | ❌ |
| `sherpa-onnx` (Moonshine / Zipformer) | ~0.3–0.9s (~1.1–3.3× slower) | ~1–3 CPU-s (~1.3–4× more) | ~200–400 MB (~10–20× larger) | ~150–400 MiB (~3–9× more) | ⚠️ Model-dependent | ❌ |
| `wyoming-vosk` | ~0.2–0.5s (comparable–1.8× slower) | ~0.3–0.8 CPU-s (comparable) | ~150–300 MB (~8–15× larger) | ~100–200 MiB (~2–4× more) | ✅ | ⚠️ Limited |
