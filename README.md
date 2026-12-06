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

- **Tiny & self-contained**: ~20 MB Docker image (`amd64` & `arm64`) with the model built in—no GPU required.
- **Runs on any CPU**: Fast on low-power NAS boxes, Raspberry Pis, and mini-PCs alike.
- **Live-streaming**: Transcribes as you speak, with support for long (>30s) commands.
- **Home Assistant aware**: Automatically learns your device and room names to improve smart-home accuracy.
- **7 languages**: English, German, French, Spanish, Italian, Dutch, and Polish.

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

| Server | Latency | CPU-s | Image | Memory | Stream | HA Bias |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah`**<br>`v0.5.0` | **0.08–0.11s** | **0.24–0.33** | **19.9&nbsp;MB** | **32–53&nbsp;MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming`<br>`0.3.0` | 2.15s<br>(19× slower) | 6.43 | 184&nbsp;MB | 48–64&nbsp;MiB | ❌ | ✅ |
| `faster-whisper`<br>`tiny-int8` | ~0.8–1.5s<br>(7–13× slower) | ~2–5 | ~0.8–1.5&nbsp;GB | ~200–350&nbsp;MiB | ❌ | ❌ |
| `faster-whisper`<br>`small-int8` | ~3–8s<br>(27–71× slower) | ~10–25 | ~0.8–1.5&nbsp;GB | ~500–800&nbsp;MiB | ❌ | ❌ |

See [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) for full NAS & desktop results, decoder layer scaling (`L=8`/`L=6`/`L=4`), and comparisons with `whisper.cpp`, `sherpa-onnx`, and `wyoming-vosk`.

## Documentation

Full documentation is published at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — Deploy with Docker Compose, Docker CLI, Kubernetes, or build a static binary from source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Connect to Home Assistant and configure flags, streaming, and keyword biasing.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Detailed latency, CPU, memory, and layer-scaling results on NAS and desktop CPUs.
- [Technical Specification](https://emerconn.github.io/quickwah/whistle-spec.html) — Byte-level `.cact` format, quantization, and inference details.
- [Changelog](https://emerconn.github.io/quickwah/changelog.html) — Release history.
