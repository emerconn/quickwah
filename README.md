# wyoming-whistle

Lean & fast [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text server for Home Assistant using [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle).

*Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

**Compared to `faster-whisper`**: **2–10× faster** on low-power CPUs, **~10× less memory**, **~40× smaller image**, and **5–40× less CPU per command**—with live-streaming and Home Assistant keyword biasing built in. ([Benchmarks](#benchmarks))

- **Tiny image**: `FROM scratch` ~20 MB multi-arch with `whistle.cact` baked in.
- **Runtime SIMD**: AVX2+FMA, SSSE3/SSE4.1 (non-AVX CPUs like Celeron J4125), and ARM64 NEON/dotprod.
- **Live-streaming**: Flicker-free 2-pass word commitment, >30 second sliding window, and `--no-streaming` batch mode.
- **Keyword biasing**: Optional Home Assistant WebSocket entity sync + custom keywords.

## Quick Start

```yaml
services:
  whistle:
    image: ghcr.io/emerconn/wyoming-whistle:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300"
    environment:
      WHISTLE_LANGUAGE: en
      HA_URL: http://homeassistant.local:8123
      HA_TOKEN: ${HA_TOKEN}
      # WHISTLE_LAYERS: "8"
      # WHISTLE_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
```

## Configuration

| Flag | Env | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | Bind URI |
| `--model` | `WHISTLE_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` |
| `--language` | `WHISTLE_LANGUAGE` | *(auto)* | Force language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) |
| `--layers` | `WHISTLE_LAYERS` | `8` | Decoder layers (`2..=8`) |
| `--threads` | `WHISTLE_THREADS` | *(auto)* | Inference thread count |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant URL (`http`/`https`/`ws`/`wss`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived token |
| `--ha-refresh-secs` | `WHISTLE_REFRESH_SECS` | `3600` | Entity keyword refresh interval (s) |
| `--extra-keywords` | `WHISTLE_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra bias keywords |
| `--max-concurrent` | `WHISTLE_MAX_CONCURRENT` | `1` | Max concurrent requests |
| `--stream-interval-ms` | `WHISTLE_STREAM_INTERVAL_MS` | `1000` | Interim decode interval in ms (`>= 250`) |
| `--no-streaming` | `WHISTLE_STREAMING` | `true` | Disable live-streaming (`false`) |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

## Benchmarks

> [!NOTE]
> Measured end-to-end over Wyoming TCP (`WHISTLE_LANGUAGE=en`, `L=8`) comparing Python `arpena/whistle-wyoming:0.3.0` vs Rust `emerconn/wyoming-whistle:v0.3.0`.
> - **Image size**: **19.8 MB** vs 184.1 MB (**9.3× smaller**, weights baked in)
> - **Accuracy**: ✅ **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream)

### NAS — Intel Celeron J4125 (4-core x86-64, SSE4.1 / no AVX)

| Metric | Python `0.3.0` | Rust `v0.3.0` |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | 1,572 ms | **515 ms** (3.1× faster) |
| Memory (idle / post-request) | 48.0 / 64.1 MiB | **29.2 / 45.9 MiB** (1.4–1.6× less) |
| CPU time (3.75s / 11s) | 6.43 / 20.00 CPU-s | **0.76 / 2.53 CPU-s** (7.9–8.5× less) |
| `silence.wav` (1s) | 6.94 ms | **3.09 ms** (2.2× faster) |
| `jfk_short.wav` (3.75s, burst) | 2,148 ms (1.7× RT) | **714 ms** (5.3× RT, 3.0× faster) |
| `jfk.wav` (11s, burst) | 7,137 ms (1.5× RT) | **2,421 ms** (4.5× RT, 2.9× faster) |
| Live-stream tail (3.75s / 11s) | *not supported* | **713 ms / 2,450 ms** (`+2.30s` 1st chunk) |

### Desktop — AMD Ryzen 9 5950X (16-core x86-64, AVX2+FMA)

| Metric | Python `0.3.0` | Rust `v0.3.0` |
| --- | ---: | ---: |
| Startup (`docker run` → `describe`) | 601 ms | **196 ms** (3.1× faster) |
| Memory (idle / post-request) | 51.1 / 67.6 MiB | **33.6 / 51.8 MiB** (1.3–1.5× less) |
| CPU time (3.75s / 11s) | 0.34 / 3.93 CPU-s | **0.35 / 1.12 CPU-s** (3.5× less on 11s) |
| `silence.wav` (1s) | 2.18 ms | **1.14 ms** (1.9× faster) |
| `jfk_short.wav` (3.75s, burst) | **75 ms** (49.8× RT) | 170 ms (22.0× RT) |
| `jfk.wav` (11s, burst) | 592 ms (18.6× RT) | **572 ms** (19.2× RT) |
| Live-stream tail (3.75s / 11s) | *not supported* | **170 ms / 526 ms** (`+2.10–2.20s` 1st chunk) |

### Decoder Layer Scaling (`WHISTLE_LAYERS`)

Rust `v0.3.0` latency and CPU time across decoder layer depths (0 dropped words at all depths; startup time and memory are unchanged across layers; Python does not support layer tuning):

| Hardware & Metric | `L=8` | `L=6` | `L=4` |
| --- | ---: | ---: | ---: |
| NAS — `jfk_short.wav` (3.75s, burst / live-stream) | 714 / 713 ms | 618 / 615 ms | **557 / 554 ms** |
| NAS — `jfk.wav` (11s, burst / live-stream) | 2,421 / 2,450 ms | 2,114 / 2,159 ms | **1,852 / 1,941 ms** |
| NAS — CPU time (3.75s / 11s) | 0.76 / 2.53 CPU-s | 0.66 / 2.24 CPU-s | **0.59 / 2.00 CPU-s** |
| Desktop — `jfk_short.wav` (3.75s, burst / live-stream) | 170 / 170 ms | 182 / 141 ms | **166 / 127 ms** |
| Desktop — `jfk.wav` (11s, burst / live-stream) | 572 / 526 ms | 522 / 473 ms | **458 / 472 ms** |
| Desktop — CPU time (3.75s / 11s) | 0.35 / 1.12 CPU-s | 0.30 / 1.07 CPU-s | **0.28 / 0.97 CPU-s** |

### Comparison to Other Wyoming STT Servers

Typical CPU-only performance on J4125 / Raspberry Pi-class hardware for a ~3.75s voice command (`wyoming-whistle` and `arpena/whistle-wyoming` directly measured on Celeron J4125; other servers are typical CPU-only ranges):

| Wyoming STT Server | Latency | CPU Time / Command | Image Size | Memory | Live-Streaming | HA Keyword Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`wyoming-whistle` (`v0.3.0`)** | **0.56–0.71s** | **0.59–0.76 CPU-s** | **19.8 MB** | **29–46 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s | 6.43 CPU-s | 184 MB | 48–64 MiB | ❌ | ✅ |
| `faster-whisper` (`small-int8`) | ~3–8s | ~10–25 CPU-s | ~800 MB–1.5 GB | ~500–800 MiB | ❌ | ❌ |
| `faster-whisper` (`base-int8`) | ~1.5–3s | ~4–10 CPU-s | ~800 MB–1.5 GB | ~300–500 MiB | ❌ | ❌ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s | ~2–5 CPU-s | ~800 MB–1.5 GB | ~200–350 MiB | ❌ | ❌ |
| `whisper.cpp` (`base` / `small`) | ~1.5–5s | ~4–18 CPU-s | ~100–250 MB | ~150–400 MiB | ⚠️ Usually no | ❌ |
| `sherpa-onnx` (Moonshine / Zipformer) | ~0.3–0.9s | ~1–3 CPU-s | ~200–400 MB | ~150–400 MiB | ⚠️ Model-dependent | ❌ |
| `wyoming-vosk` | ~0.2–0.5s | ~0.3–0.8 CPU-s | ~150–300 MB | ~100–200 MiB | ✅ | ⚠️ Limited |
