# quickwah

> **Warning — Rapid development:** `quickwah` is evolving beyond STT into a full end-to-end, ultra-lean local voice assistant—with the same low-end, CPU-only focus. Links, container tags, and package names may change. See the [Architecture & Roadmap](architecture.md).

The fastest & lightest [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text (STT) server, powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust.

> *Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

## Why quickwah?

`quickwah` runs **entirely on CPU**, no GPU required. Compared to `faster-whisper` on low-power CPUs (such as an Intel Celeron J4125 NAS or Raspberry Pi-class hardware), `quickwah` delivers:

- **7–70× faster** transcription (`0.08–0.11s` for a 3.75s voice command)
- **~40× smaller container image** (`19.9 MB` `FROM scratch` with `whistle.cact` baked in)
- **6–75× less CPU per command** (`0.24–0.33 CPU-s`)
- **~6–15× less memory** (`32–53 MiB` RSS)

## Key Features

- **100% Pure Rust**: Zero Python, zero C/C++ FFI, and `rustls` instead of OpenSSL.
- **CPU-Only**: No GPU, CUDA, or hardware accelerator passthrough needed.
- **Tiny Multi-Arch Image**: `FROM scratch` (~20 MB) for `linux/amd64` and `linux/arm64`, running as a non-root user (`10001:10001`) with a read-only root filesystem.
- **Runtime SIMD Dispatch**: Compiles for baseline x86-64 and dispatches at runtime to `AVX2+FMA`, `SSSE3/SSE4.1` (for non-AVX CPUs like Celeron J4125), or `ARM64 NEON/dotprod`.
- **Live-Streaming**: Flicker-free 2-pass word commitment, >30 second sliding window, optional encoder reuse on trailing VAD silence, and `--no-streaming` batch mode.
- **Home Assistant Keyword Biasing**: Optional WebSocket sync of your Home Assistant entities and areas plus custom extra keywords to boost recognition accuracy for smart-home commands.
- **7 Supported Languages**: English (`en`), German (`de`), French (`fr`), Spanish (`es`), Italian (`it`), Dutch (`nl`), and Polish (`pl`).

## Next Steps

- [Installation](installation.md) — Deploy with Docker Compose, Docker CLI, Kubernetes, or build a static binary from source.
- [Usage & Configuration](usage.md) — Connect to Home Assistant and configure flags, streaming, and keyword biasing.
- [Benchmarks](benchmarks.md) — Detailed latency, CPU, memory, and layer-scaling results on low-end and high-end CPUs.
- [Technical Specification](whistle-spec.md) — Byte-level `.cact` format, quantization, and inference details.
