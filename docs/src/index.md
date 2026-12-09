# quickwah

> **Note — Active development:** `quickwah` is an end-to-end, ultra-lean local voice assistant suite for Home Assistant—running **100% on CPU** in pure Rust. See the [Architecture & Roadmap](architecture.md).

A fast, ultra-lightweight local voice assistant suite for Home Assistant—shipping an **All-in-One** suite (`quickwah`) alongside standalone **Speech-to-Text** (`quickwah-stt` / [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle)), **Conversation Agent** (`quickwah-agent` / [Cactus Needle 3](https://cactuscompute.com/needle)), and **Text-to-Speech** (`quickwah-tts` / [KittenTTS 2](https://github.com/KittenML/KittenTTS)) in 100% pure Rust.

> *Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

## Why quickwah?

`quickwah` runs **entirely on CPU**, no GPU required—designed from the ground up for low-power hardware like an Intel Celeron J4125 NAS or Raspberry Pi 4:

- **7–70× faster STT** than `faster-whisper` (`0.08–0.11s` for a 3.75s voice command, ~20 MB image)
- **Fast local tool-calling** via Needle 3 with zero-alloc prefix KV caching (`0.23–0.44s` at `L=12` on Celeron J4125, `~81 MiB` RAM) and JSON Schema grammar constraints
- **Real-time 24 kHz TTS** via KittenTTS 2 Pico/Nano (`6.9×` real-time on Celeron J4125, espeak-free English G2P)
- **Modular or all-in-one**: deploy the all-in-one `quickwah` container sharing a single `rayon` thread pool and Home Assistant WebSocket entity cache, or individual `FROM scratch` containers (`quickwah-stt`, `quickwah-agent`, `quickwah-tts`)

## Key Features

- **100% Pure Rust**: Zero Python, zero C/C++ FFI, and `rustls` instead of OpenSSL.
- **CPU-Only**: No GPU, CUDA, or hardware accelerator passthrough needed.
- **Tiny Multi-Arch Images**: Non-root (`10001:10001`), read-only `FROM scratch` images for `linux/amd64` and `linux/arm64` with pinned model weights baked in.
- **Runtime SIMD Dispatch**: Compiles for baseline x86-64 (no global AVX) and dispatches at runtime to `AVX2+FMA`, `SSSE3/SSE4.1` (for non-AVX CPUs like Celeron J4125), or `ARM64 NEON/dotprod`.
- **Live-Streaming STT**: Flicker-free 2-pass word commitment, >30 second sliding window, optional encoder reuse on trailing VAD silence, and 7 supported languages (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`).
- **Home Assistant Integration**: Shared WebSocket sync of Home Assistant entities and areas for STT keyword biasing and Conversation Agent tool/entity shortlisting.

## Next Steps

- [Installation](installation.md) — Deploy all-in-one `quickwah` or standalone `quickwah-stt` / `quickwah-agent` / `quickwah-tts` containers with Docker Compose, Docker CLI, Kubernetes, or build from source.
- [Usage & Configuration](usage.md) — Connect STT, Conversation Agent, and TTS to Home Assistant and tune flags and environment variables.
- [Benchmarks](benchmarks.md) — Detailed container-to-container, latency, CPU, memory, and layer-scaling results on Desktop and Celeron J4125 NAS.
- [Architecture & Roadmap](architecture.md) — End-to-end voice pipeline, workspace layout, and component specs.
