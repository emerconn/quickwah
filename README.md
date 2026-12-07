# quickwah

> [!WARNING]
> **Rapid development:** `quickwah` is evolving beyond STT into a full end-to-end, ultra-lean local voice assistant—with the same low-end, CPU-only focus. Links, container tags, and package names may change. See the [Architecture & Roadmap](https://emerconn.github.io/quickwah/architecture.html).

The fastest & lightest [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text (STT) server, powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust.

## Why quickwah?

`quickwah` runs **entirely on CPU**, no GPU required. Compared to `faster-whisper` (OpenAI's Whisper), it runs much faster using far fewer resources, making it easy to host on low-end hardware:

- **7–70× faster** transcription (`0.08–0.11s` for a 3.75s voice command)
- **~40× smaller container image** (`20MB` with model baked in)
- **6–75× less CPU per command** (`0.24–0.33 CPU-s`)
- **~6–15× less memory** (`32–53 MiB` RAM)

## Key Features

- **Tiny & self-contained**: 20MB Docker image with `whistle.cact` model included.
- **CPU-only**: Fast on low-end devices—no GPU, CUDA, or hardware accelerator passthrough needed.
- **Live-streaming**: Transcribes as you speak, with support for long (>30s) commands.
- **Home Assistant aware**: Automatically learns your device and room names to improve smart-home accuracy.
- **7 languages**: English, German, French, Spanish, Italian, Dutch, and Polish.

## Benchmarks

Typical CPU-only performance on low-power hardware for a ~3.75s voice command:

| Server | Latency | Image | CPU-s | Memory | Stream | HA Bias |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah`**<br>`v0.5.0` | **0.08–0.11s** | **19.9&nbsp;MB** | **0.24–0.33** | **32–53&nbsp;MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming`<br>`0.3.0` | 2.15s<br>(19× slower) | 184&nbsp;MB | 6.43 | 48–64&nbsp;MiB | ❌ | ✅ |
| `faster-whisper`<br>`tiny-int8` | ~0.8–1.5s<br>(7–13× slower) | ~0.8–1.5&nbsp;GB | ~2–5 | ~200–350&nbsp;MiB | ❌ | ❌ |
| `faster-whisper`<br>`small-int8` | ~3–8s<br>(27–71× slower) | ~0.8–1.5&nbsp;GB | ~10–25 | ~500–800&nbsp;MiB | ❌ | ❌ |

**Conversation Agent (`quickwah-agent` / Needle 3)** — 6-tool Home Assistant prompt (`ha_assist_multi`, 438 tokens) with prefix KV caching (`PrefixKvCache`), byte-level JSON Schema grammar constraints (`ToolCallGrammar`), and probe heads (`cactus_embed` / `confidence_head`):

| Hardware | Cold E2E (`L=12` / `L=20`) | Cached-Prefix E2E (`L=12` / `L=20`) | Grammar Overhead (`L=12`–`L=20`) | Probe Embed (7 tok, `L=12`) | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | 3.66s / 6.00s | **0.84s / 1.27s** (4.3–4.7× faster) | **+0.4% to +3.2%** | **32.2 ms** | 94.3&nbsp;MiB |
| **Desktop** — Ryzen 9 5950X (AVX2) | 0.70s / 1.11s | **0.16s / 0.22s** (4.4–5.0× faster) | **-0.4% to +1.7%** | **5.1 ms** | 97.9&nbsp;MiB |

**Text-to-Speech (`quickwah-tts` / KittenTTS 2)** — pure-Rust 24 kHz synthesis (FP32, voice `eleanor`, 4 Home Assistant utterances from `"Done."` to a 13-word timer confirmation):

| Hardware | Model | Short Reply (`~1.7–2.0s`) | Overall Median | Median RTF | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | **Pico** (`7.2M`, 29.0&nbsp;MB) | **433 ms** | **635 ms** | **0.261** (3.8× RT) | 140.9&nbsp;MiB |
| **NAS** — Celeron J4125 (no AVX) | **Nano** (`17M`, 67.9&nbsp;MB) | **1,055 ms** | **1,790 ms** | **0.570** (1.8× RT) | 219.2&nbsp;MiB |
| **Desktop** — Ryzen 9 5950X (AVX2) | **Pico** (`7.2M`, 29.0&nbsp;MB) | **66 ms** | **90 ms** | **0.037** (27× RT) | 149.4&nbsp;MiB |
| **Desktop** — Ryzen 9 5950X (AVX2) | **Nano** (`17M`, 67.9&nbsp;MB) | **121 ms** | **175 ms** | **0.058** (17× RT) | 224.4&nbsp;MiB |

See full STT, Needle 3, and KittenTTS 2 benchmarks [here](https://emerconn.github.io/quickwah/benchmarks.html) and in [docs/TTS_SPEC.md](docs/TTS_SPEC.md).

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

## Documentation

Full documentation is published at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — Deploy with Docker Compose, Docker CLI, Kubernetes, or build a static binary from source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Connect to Home Assistant and configure flags, streaming, and keyword biasing.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Detailed latency, CPU, memory, and layer-scaling results on low-end and high-end CPUs.
- [Technical Specification](https://emerconn.github.io/quickwah/whistle-spec.html) — Byte-level `.cact` format, quantization, and inference details.
- [Changelog](https://emerconn.github.io/quickwah/changelog.html) — Release history.
