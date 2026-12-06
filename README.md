# quickwah

The fastest & lightest [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text (STT) server, powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust.

> *Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

## Why quickwah?

Compared to `faster-whisper` on low-power CPUs (such as an Intel Celeron J4125 NAS or Raspberry Pi-class hardware), `quickwah` delivers ([full benchmarks](https://emerconn.github.io/quickwah/benchmarks.html)):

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

## Benchmarks

Typical CPU-only performance on low-power hardware (Intel Celeron J4125 / Raspberry Pi-class) for a ~3.75s voice command:

| Wyoming STT Server | Latency | CPU / Command | Image Size | Memory | Live-Streaming | HA Biasing |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah` (`v0.5.0`)** | **0.08–0.11s** | **0.24–0.33 CPU-s** | **19.9 MB** | **32–53 MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming` (`0.3.0`) | 2.15s (19× slower) | 6.43 CPU-s | 184 MB | 48–64 MiB | ❌ | ✅ |
| `faster-whisper` (`tiny-int8`) | ~0.8–1.5s (7–13× slower) | ~2–5 CPU-s | ~800 MB–1.5 GB | ~200–350 MiB | ❌ | ❌ |
| `faster-whisper` (`small-int8`) | ~3–8s (27–71× slower) | ~10–25 CPU-s | ~800 MB–1.5 GB | ~500–800 MiB | ❌ | ❌ |

See [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) for full NAS & desktop results, decoder layer scaling (`L=8`/`L=6`/`L=4`), and comparisons with `whisper.cpp`, `sherpa-onnx`, and `wyoming-vosk`.

## Documentation

Full documentation is published at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — Deploy with Docker Compose, Docker CLI, Kubernetes, or build a static binary from source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Connect to Home Assistant and configure flags, streaming, and keyword biasing.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Detailed latency, CPU, memory, and layer-scaling results on NAS and desktop CPUs.
- [Technical Specification](https://emerconn.github.io/quickwah/whistle-spec.html) — Byte-level `.cact` format, quantization, and inference details.
- [Changelog](https://emerconn.github.io/quickwah/changelog.html) — Release history.
