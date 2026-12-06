# quickwah

Lean & fast [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text server for Home Assistant using [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle).

**Compared to `faster-whisper`**: **2–15× faster** on low-power CPUs, **~10× less memory**, **~40× smaller image**, and **5–40× less CPU per command**—with live-streaming and Home Assistant keyword biasing built in. ([Benchmarks](#benchmarks))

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
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

## Benchmarks

> [!NOTE]
> Measured end-to-end over Wyoming TCP (`QUICKWAH_LANGUAGE=en`, `L=8`) comparing Python `arpena/whistle-wyoming:0.3.0` vs Rust `emerconn/quickwah:v0.4.1`.
> - **Image size**: **19.8 MB** vs 184.1 MB (**9.3× smaller**, weights baked in)
> - **Accuracy**: ✅ **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream)

### NAS — Intel Celeron J4125 (4-core x86-64, SSE4.1 / no AVX)

| Metric | Python `0.3.0` | Rust `v0.4.1` |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | 1,572 ms | **285 ms** (5.5× faster) |
| Memory (idle / post-request) | 48.0 / 64.1 MiB | **29.7 / 46.1 MiB** (1.4–1.6× less) |
| CPU time (3.75s / 11s) | 6.43 / 20.00 CPU-s | **0.74 / 2.49 CPU-s** (8.0–8.7× less) |
| `silence.wav` (1s) | 6.94 ms | **2.46 ms** (2.8× faster) |
| `jfk_short.wav` (3.75s, burst) | 2,148 ms (1.7× RT) | **546 ms** (6.9× RT, 3.9× faster) |
| `jfk.wav` (11s, burst) | 7,137 ms (1.5× RT) | **1,741 ms** (6.3× RT, 4.1× faster) |
| Live-stream tail (3.75s / 11s) | *not supported* | **545 ms / 1,755 ms** (`+2.31s` 1st chunk) |

### Desktop — AMD Ryzen 9 5950X (16-core x86-64, AVX2+FMA)

| Metric | Python `0.3.0` | Rust `v0.4.1` |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | 601 ms | **197 ms** (3.1× faster) |
| Memory (idle / post-request) | 51.1 / 67.6 MiB | **33.3 / 49.6 MiB** (1.4–1.5× less) |
| CPU time (3.75s / 11s) | 0.34 / 3.93 CPU-s | **0.18 / 0.59 CPU-s** (1.9–6.7× less) |
| `silence.wav` (1s) | 2.18 ms | **0.96 ms** (2.3× faster) |
| `jfk_short.wav` (3.75s, burst) | **75 ms** (49.8× RT) | 117 ms (32.0× RT) |
| `jfk.wav` (11s, burst) | 592 ms (18.6× RT) | **361 ms** (30.5× RT, 1.6× faster) |
| Live-stream tail (3.75s / 11s) | *not supported* | **120 ms / 368 ms** (`+2.06s` 1st chunk) |

### Decoder Layer Scaling (`QUICKWAH_LAYERS`)

Rust `v0.4.1` latency and CPU time across decoder layer depths (0 dropped words at all depths; startup time and memory are unchanged across layers; Python does not support layer tuning):

| Hardware & Metric | `L=8` | `L=6` | `L=4` |
| --- | ---: | ---: | ---: |
| NAS — `jfk_short.wav` (3.75s, burst / live-stream) | 546 / 545 ms | 503 / 508 ms | **479 / 479 ms** |
| NAS — `jfk.wav` (11s, burst / live-stream) | 1,741 / 1,755 ms | 1,626 / 1,650 ms | **1,529 / 1,555 ms** |
| NAS — CPU time (3.75s / 11s) | 0.74 / 2.49 CPU-s | 0.65 / 2.21 CPU-s | **0.59 / 1.97 CPU-s** |
| Desktop — `jfk_short.wav` (3.75s, burst / live-stream) | 117 / 120 ms | **111** / 116 ms | 112 / **109 ms** |
| Desktop — `jfk.wav` (11s, burst / live-stream) | 361 / 368 ms | 350 / **342 ms** | **339** / 350 ms |
| Desktop — CPU time (3.75s / 11s) | 0.18 / 0.59 CPU-s | 0.15 / 0.53 CPU-s | **0.15 / 0.48 CPU-s** |

### Comparison to Other Wyoming STT Servers

Typical CPU-only performance on J4125 / Raspberry Pi-class hardware for a ~3.75s voice command (`quickwah` and `arpena/whistle-wyoming` directly measured on Celeron J4125; other servers are typical CPU-only ranges; ratios are vs `quickwah` at default `L=8`):

| Wyoming STT Server | Latency | CPU Time / Command | Image Size | Memory | Live-Streaming | HA Keyword Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah` (`v0.4.1`)** | **0.48–0.55s** | **0.59–0.74 CPU-s** | **19.8 MB** | **30–46 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s (3.9× slower) | 6.43 CPU-s (8.7× more) | 184 MB (9.3× larger) | 48–64 MiB (1.4–1.6× more) | ❌ | ✅ |
| `faster-whisper` (`small-int8`) | ~3–8s (~5–15× slower) | ~10–25 CPU-s (~14–34× more) | ~800 MB–1.5 GB (~40–75× larger) | ~500–800 MiB (~11–17× more) | ❌ | ❌ |
| `faster-whisper` (`base-int8`) | ~1.5–3s (~3–5× slower) | ~4–10 CPU-s (~5–14× more) | ~800 MB–1.5 GB (~40–75× larger) | ~300–500 MiB (~7–11× more) | ❌ | ❌ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s (~1.5–3× slower) | ~2–5 CPU-s (~3–7× more) | ~800 MB–1.5 GB (~40–75× larger) | ~200–350 MiB (~4–8× more) | ❌ | ❌ |
| `whisper.cpp` (`base` / `small`) | ~1.5–5s (~3–9× slower) | ~4–18 CPU-s (~5–24× more) | ~100–250 MB (~5–13× larger) | ~150–400 MiB (~3–9× more) | ⚠️ Usually no | ❌ |
| `sherpa-onnx` (Moonshine / Zipformer) | ~0.3–0.9s (~1.8× faster–1.6× slower) | ~1–3 CPU-s (~1.4–4× more) | ~200–400 MB (~10–20× larger) | ~150–400 MiB (~3–9× more) | ⚠️ Model-dependent | ❌ |
| `wyoming-vosk` | ~0.2–0.5s (~1.1–2.7× faster) | ~0.3–0.8 CPU-s (comparable) | ~150–300 MB (~8–15× larger) | ~100–200 MiB (~2–4× more) | ✅ | ⚠️ Limited |
