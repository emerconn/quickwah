# quickwah

The fastest & lightest [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text (STT) server, powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust.

> *Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

## Why quickwah?

Compared to `faster-whisper` on low-power CPUs (such as an Intel Celeron J4125 NAS or Raspberry Pi-class hardware), `quickwah` delivers ([Benchmarks](#benchmarks)):

- **7–70× faster** transcription (`0.08–0.11s` for a typical 3.75s voice command)
- **~6–15× less memory** (`32–53 MiB` RSS)
- **~40× smaller container image** (`19.9 MB` `FROM scratch` with `whistle.cact` baked in)
- **6–75× less CPU per command** (`0.24–0.33 CPU-s`)

## Key Features

- **100% Pure Rust**: Zero Python, zero C/C++ FFI, and `rustls` instead of OpenSSL.
- **Tiny Multi-Arch Image**: `FROM scratch` (~20 MB) for `linux/amd64` and `linux/arm64`, running as a non-root user (`10001:10001`) with a read-only root filesystem.
- **Runtime SIMD Dispatch**: Compiles for baseline x86-64 and dispatches at runtime to `AVX2+FMA`, `SSSE3/SSE4.1` (for non-AVX CPUs like Celeron J4125), or `ARM64 NEON/dotprod`.
- **Live-Streaming**: Flicker-free 2-pass word commitment, >30 second sliding window, optional encoder reuse on trailing VAD silence, and `--no-streaming` batch mode.
- **Home Assistant Keyword Biasing**: Optional WebSocket sync of your Home Assistant entities and areas plus custom extra keywords to boost recognition accuracy for smart-home commands.
- **7 Supported Languages**: English (`en`), German (`de`), French (`fr`), Spanish (`es`), Italian (`it`), Dutch (`nl`), and Polish (`pl`).

## Documentation

Full documentation is published at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — Deploy with Docker Compose, Docker CLI, Kubernetes, or build a static binary from source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Connect to Home Assistant and configure flags, streaming, and keyword biasing.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Detailed latency, CPU, memory, and layer-scaling results on NAS and desktop CPUs.
- [Technical Specification](https://emerconn.github.io/quickwah/whistle-spec.html) — Byte-level `.cact` format, quantization, and inference details.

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
> Measured end-to-end over Wyoming TCP (`QUICKWAH_LANGUAGE=en`, `L=8`) on pure-Rust `emerconn/quickwah:v0.5.0` (`FROM scratch`, **19.9 MB** image with `whistle.cact` baked in).
> - **Accuracy**: ✅ **0 dropped words** across all runs (`L=8`, `L=6`, `L=4`, burst, and live-stream)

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

| Wyoming STT Server | Latency | CPU Time / Command | Image Size | Memory | Live-Streaming | HA Keyword Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah` (`v0.5.0`)** | **0.08–0.11s** | **0.24–0.33 CPU-s** | **19.9 MB** | **32–53 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s (19.0× slower) | 6.43 CPU-s (19.7× more) | 184 MB (9.2× larger) | 48–64 MiB (1.2–1.5× more) | ❌ | ✅ |
| `faster-whisper` (`small-int8`) | ~3–8s (~27–71× slower) | ~10–25 CPU-s (~31–77× more) | ~800 MB–1.5 GB (~40–75× larger) | ~500–800 MiB (~9–15× more) | ❌ | ❌ |
| `faster-whisper` (`base-int8`) | ~1.5–3s (~13–27× slower) | ~4–10 CPU-s (~12–31× more) | ~800 MB–1.5 GB (~40–75× larger) | ~300–500 MiB (~6–9× more) | ❌ | ❌ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s (~7–13× slower) | ~2–5 CPU-s (~6–15× more) | ~800 MB–1.5 GB (~40–75× larger) | ~200–350 MiB (~4–7× more) | ❌ | ❌ |
| `whisper.cpp` (`base` / `small`) | ~1.5–5s (~13–44× slower) | ~4–18 CPU-s (~12–55× more) | ~100–250 MB (~5–13× larger) | ~150–400 MiB (~3–8× more) | ⚠️ Usually no | ❌ |
| `sherpa-onnx` (Moonshine / Zipformer) | ~0.3–0.9s (~2.6–8× slower) | ~1–3 CPU-s (~3–9× more) | ~200–400 MB (~10–20× larger) | ~150–400 MiB (~3–8× more) | ⚠️ Model-dependent | ❌ |
| `wyoming-vosk` | ~0.2–0.5s (~1.8–4.4× slower) | ~0.3–0.8 CPU-s (comparable–2.5× more) | ~150–300 MB (~8–15× larger) | ~100–200 MiB (~2–4× more) | ✅ | ⚠️ Limited |

> Directly compared to `arpena/whistle-wyoming:0.3.0` (Python wrapper around Cactus Compute's native C++ `libcactus` engine), pure-Rust `quickwah` is **16.5–19.0× faster** on Celeron J4125 (`113 ms` vs `2,148 ms` on 3.75s; `433 ms` vs `7,137 ms` on 11s; `413 ms` vs `1,572 ms` startup; `17.7–19.7×` less CPU) and **6.8–15.7× faster** on Ryzen 9 5950X (`11.1 ms` vs `75 ms` on 3.75s; `37.6 ms` vs `592 ms` on 11s; `192 ms` vs `601 ms` startup; `5.0–18.7×` less CPU), with zero C/C++ FFI.
