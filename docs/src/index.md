# Quickwah

An end-to-end, CPU-only local voice assistant suite for Home Assistant—written in 100% pure Rust with all model weights baked into tiny `FROM scratch` containers.

> *Named after a Western quickdraw + the classic desert "wah-wah-wah" whistle by Ennio Morricone from **The Good, the Bad and the Ugly**.*

## The Pipeline

```text
Microphone ─▶ quickwah-stt (Whistle) ─▶ quickwah-agent (Needle 3) ─▶ quickwah-tts (KittenTTS 2) ─▶ Speaker
                                               ▲        │
                                               │        ▼
                                        Quickwah HA Integration
                                    (compact enum-constrained llm.API)
```

Deploy everything in one **All-in-One** container (`ghcr.io/emerconn/quickwah`, **85.8 MB** pull) sharing a single thread pool and Home Assistant WebSocket cache, or run standalone containers for each stage:

- **Speech-to-Text (`quickwah-stt`):** [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) — live-streaming Wyoming STT in **17.6 MB** (**7–70× faster** than `faster-whisper`, 7 languages).
- **Conversation Agent (`quickwah-agent`):** [Cactus Needle 3](https://cactuscompute.com/needle) — OpenAI-compatible `/v1/chat/completions` local tool-calling with `PrefixKvCache` and byte-level JSON Schema grammar constraints (**35.2 MB**, ~81 MiB RAM).
- **Text-to-Speech (`quickwah-tts`):** [KittenTTS 2](https://github.com/KittenML/KittenTTS) — 24 kHz streaming Wyoming TTS (**35.1 MB**, ~7× real-time on a Celeron J4125, espeak-free English G2P).
- **Home Assistant Integration (`custom_components/quickwah`):** Native Conversation Agent, compact `Quickwah` `llm.API`, guided 3-step setup wizard, per-service live version tracking, and one-click integration updates.

## Technical Highlights

- **100% Pure Rust:** Zero Python, zero C/C++ FFI, `rustls` only, statically linked musl binaries.
- **CPU-Only with Runtime SIMD:** Compiled for baseline x86-64 (no global AVX) with automatic runtime dispatch to `AVX2+FMA`, `SSSE3/SSE4.1` (for non-AVX CPUs like Celeron J4125), or `ARM64 NEON/dotprod`.
- **Hardened Multi-Arch Containers:** `linux/amd64` + `linux/arm64`, non-root (`10001:10001`), `read_only: true`, `FROM scratch` with SHA-256–verified weights baked in.
- **Live-Streaming STT:** 2-pass flicker-free word commitment, >30s sliding window, optional encoder reuse on trailing VAD silence, and automatic HA entity/area keyword biasing.
- **Zero-Alloc Prefix Caching + GBNF Grammar:** Pre-computes static `<tools>` prefixes in `PrefixKvCache` (2.8–3.2× faster turns) and enforces 100% schema-valid JSON tool calls at +0.7–3.1% overhead.

## Next Steps

- [Installation](installation.md) — Deploy with Docker Compose, Docker CLI, Kubernetes, or build from source, and install the Home Assistant integration.
- [Usage & Configuration](usage.md) — Connect to Home Assistant, choose voices/languages, and tune environment variables.
- [Web UI](web-ui.md) — Built-in all-in-one profiler, pipeline X-Ray views, `.cact` explorer, and safe dry-run sandbox.
- [Home Assistant Integration](ha-llm-api.md) — Compact `Quickwah` LLM API tools, setup wizard, and built-in updates.
- [Benchmarks](benchmarks.md) — Full NAS (Celeron J4125) and Desktop (Ryzen 9 5950X) latency, CPU, and memory benchmarks.
- [Development](development.md) — Architecture, workspace crate layout, testing helpers, and roadmap.
