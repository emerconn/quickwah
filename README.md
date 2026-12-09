# quickwah

> [!NOTE]
> **Active development:** `quickwah` is an end-to-end, ultra-lean local voice assistant suite for Home Assistant—running **100% on CPU** in pure Rust. See the [Architecture & Roadmap](https://emerconn.github.io/quickwah/architecture.html).

The fastest & lightest pure-Rust local voice assistant suite for Home Assistant: an **All-in-One** container (`quickwah`), plus standalone **Speech-to-Text** (`quickwah-stt` / [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle)), **Conversation Agent** (`quickwah-agent` / [Cactus Needle 3](https://cactuscompute.com/needle)), and **Text-to-Speech** (`quickwah-tts` / [KittenTTS 2](https://github.com/KittenML/KittenTTS)).

## Why quickwah?

`quickwah` runs **entirely on CPU**, no GPU required—built for low-end hardware like an Intel Celeron J4125 NAS or Raspberry Pi 4:

- **7–70× faster STT** than `faster-whisper` (`0.08–0.11s` for a 3.75s voice command, ~20 MB image)
- **Fast local tool-calling** via Needle 3 with zero-alloc prefix KV caching (`0.23–0.44s` at `L=12` on Celeron J4125, `~81 MiB` RAM) and JSON Schema grammar constraints
- **Real-time 24 kHz TTS** via KittenTTS 2 Pico/Nano (`6.9×` real-time on Celeron J4125, espeak-free English G2P)
- **Modular or all-in-one**: deploy the all-in-one `quickwah` container sharing a single `rayon` thread pool and Home Assistant WebSocket entity cache, or individual `FROM scratch` images (`quickwah-stt`, `quickwah-agent`, `quickwah-tts`)

## Key Features

- **100% Pure Rust**: Zero Python, zero C/C++ FFI, `rustls` only, baseline x86-64 with runtime SIMD dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`).
- **Tiny & self-contained**: Multi-arch (`amd64`/`arm64`), non-root (`10001:10001`), read-only `FROM scratch` images with pinned model weights baked in.
- **Live-streaming STT**: Transcribes as you speak across 7 languages (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) with support for long (>30s) commands.
- **Home Assistant aware**: Automatically syncs your entities and areas over WebSocket for STT keyword biasing and Conversation Agent tool/entity shortlisting.

## Benchmarks

**Container Images (`linux/amd64`, `FROM scratch`, static musl, non-root, models baked in):**

| Target | GHCR Package | Baked Models | Unpacked | Compressed (Pull) |
| --- | --- | --- | ---: | ---: |
| `stt` | `ghcr.io/emerconn/quickwah-stt` | `whistle.cact` (16.9&nbsp;MB) | **20.4&nbsp;MB** | **17.6&nbsp;MB** |
| `agent` | `ghcr.io/emerconn/quickwah-agent` | `needle3.cact` (35.3&nbsp;MB) | **38.8&nbsp;MB** | **35.2&nbsp;MB** |
| `tts` | `ghcr.io/emerconn/quickwah-tts` | `kitten-tts-2-pico` (31.1&nbsp;MB) | **45.5&nbsp;MB** | **35.1&nbsp;MB** |
| `all` | `ghcr.io/emerconn/quickwah` | All 3 models (83.3&nbsp;MB) | **100.4&nbsp;MB** | **85.8&nbsp;MB** |

**All-in-One Container (`ghcr.io/emerconn/quickwah`) — End-to-End Pipeline** (`STT L=8` + `Agent` 6-tool `ha_assist_multi` w/ grammar & opt-in confidence head + `TTS Pico` 3.08s reply):

| Hardware | Cached E2E (`L=4` / `L=12` / `L=20`) | STT (`L=8`) | TTS (Pico) | Peak RSS (`L=4`–`L=20`) |
| --- | ---: | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | **0.74s / 0.94s / 1.10s** | **112–156 ms** | **435–454 ms** | **237.3–262.0&nbsp;MiB** |
| **Desktop** — Ryzen 9 5950X (AVX2) | **0.10s / 0.13s / 0.17s** | **10–13 ms** | **57–60 ms** | **239.2–263.4&nbsp;MiB** |

*(Running `quickwah` all-in-one saves **1–18 MiB peak RSS** at `L=4..12` vs running the 3 standalone containers separately while sharing one `rayon` thread pool and one Home Assistant WebSocket connection.)*

**Speech-to-Text (`quickwah-stt` / Whistle)** — typical CPU-only performance on low-power hardware for a ~3.75s voice command:

| Server | Latency | Image | CPU-s | Memory | Stream | HA Bias |
| --- | ---: | ---: | ---: | ---: | :---: | :---: |
| **`quickwah-stt`**<br>`v0.9.0` | **0.08–0.11s** | **20.4&nbsp;MB** | **0.25–0.34** | **33–61&nbsp;MiB** | ✅ | ✅ |
| `arpena/whistle-wyoming`<br>`0.3.0` | 2.15s<br>(19× slower) | 184&nbsp;MB | 6.43 | 48–64&nbsp;MiB | ❌ | ✅ |
| `faster-whisper`<br>`tiny-int8` | ~0.8–1.5s<br>(7–13× slower) | ~0.8–1.5&nbsp;GB | ~2–5 | ~200–350&nbsp;MiB | ❌ | ❌ |
| `faster-whisper`<br>`small-int8` | ~3–8s<br>(27–71× slower) | ~0.8–1.5&nbsp;GB | ~10–25 | ~500–800&nbsp;MiB | ❌ | ❌ |

**Conversation Agent (`quickwah-agent` / Needle 3)** — 6-tool Home Assistant prompt (`ha_assist_multi`, 438 tokens) with prefix KV caching (`PrefixKvCache`), byte-level JSON Schema grammar constraints (`ToolCallGrammar`), and probe heads (`cactus_embed` / `confidence_head`):

| Hardware | Cold E2E (`L=12` / `L=20`) | Cached-Prefix E2E (`L=12` / `L=20`) | Grammar Overhead (`L=12`–`L=20`) | Probe Embed (7 tok, `L=12`) | Peak RSS |
| --- | ---: | ---: | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | 1.26s / 2.05s | **0.44s / 0.65s** (2.8–3.1× faster; **0.23s** at `L=12` w/ `max_think_tokens=0`) | **+0.7% to +3.1%** | **13.4 ms** | 80.8&nbsp;MiB |
| **Desktop** — Ryzen 9 5950X (AVX2) | 0.25s / 0.39s | **0.08s / 0.12s** (3.0–3.2× faster; **0.05s** at `L=12` w/ `max_think_tokens=0`) | **-1.5% to +1.0%** | **4.5 ms** | 89.2&nbsp;MiB |

**Text-to-Speech (`quickwah-tts` / KittenTTS 2)** — pure-Rust 24 kHz synthesis (FP32, voice `eleanor`, 4 Home Assistant utterances from `"Done."` to a 13-word timer confirmation):

| Hardware | Model | Short Reply (`~1.7–2.0s`) | Overall Median | Median RTF | Peak RSS |
| --- | --- | ---: | ---: | ---: | ---: |
| **NAS** — Celeron J4125 (no AVX) | **Pico** (`7.2M`, 29.0&nbsp;MB) | **241 ms** | **330 ms** | **0.144** (6.9× RT) | 134.3&nbsp;MiB |
| **NAS** — Celeron J4125 (no AVX) | **Nano** (`17M`, 67.9&nbsp;MB) | **564 ms** | **818 ms** | **0.297** (3.4× RT) | 191.6&nbsp;MiB |
| **Desktop** — Ryzen 9 5950X (AVX2) | **Pico** (`7.2M`, 29.0&nbsp;MB) | **39 ms** | **48 ms** | **0.022** (45× RT) | 151.6&nbsp;MiB |
| **Desktop** — Ryzen 9 5950X (AVX2) | **Nano** (`17M`, 67.9&nbsp;MB) | **72 ms** | **93 ms** | **0.034** (29× RT) | 215.0&nbsp;MiB |

See full STT, Needle 3, and KittenTTS 2 benchmarks [here](https://emerconn.github.io/quickwah/benchmarks.html) and in [docs/TTS_SPEC.md](docs/TTS_SPEC.md).

## Quick Start

### All-in-One (`quickwah`)

```yaml
services:
  quickwah:
    image: ghcr.io/emerconn/quickwah:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300" # Wyoming STT
      - "127.0.0.1:8080:8080"   # OpenAI-compatible Conversation Agent
      - "127.0.0.1:10200:10200" # Wyoming TTS
    environment:
      QUICKWAH_STT_LANGUAGE: en
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}
      # QUICKWAH_STT_LAYERS: "8"
      # QUICKWAH_AGENT_DEPTH: "12"
      # QUICKWAH_TTS_VOICE: "eleanor"
```

Standalone containers are also published for each stage: `ghcr.io/emerconn/quickwah-stt`, `ghcr.io/emerconn/quickwah-agent`, and `ghcr.io/emerconn/quickwah-tts` (see [Installation](https://emerconn.github.io/quickwah/installation.html)).

## Documentation

Full documentation is published at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — Deploy all-in-one `quickwah` or standalone `quickwah-stt` / `quickwah-agent` / `quickwah-tts` containers with Docker Compose, Docker CLI, Kubernetes, or build from source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Connect STT, Conversation Agent, and TTS to Home Assistant and tune flags and environment variables.
- [Home Assistant LLM API](https://emerconn.github.io/quickwah/ha-llm-api.html) — Install and configure the optional `custom_components/quickwah` HA integration for compact, enum-constrained tool calling.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Detailed container-to-container, latency, CPU, memory, and layer-scaling results on Desktop and Celeron J4125 NAS.
- [Architecture & Roadmap](https://emerconn.github.io/quickwah/architecture.html) — End-to-end voice pipeline, workspace layout, and multi-target packaging.
- [Specifications](https://emerconn.github.io/quickwah/whistle-spec.html) — [Whistle STT](https://emerconn.github.io/quickwah/whistle-spec.html), [Needle 3 Agent](https://emerconn.github.io/quickwah/needle-spec.html), and [KittenTTS 2](https://emerconn.github.io/quickwah/tts-spec.html).
- [Changelog](https://emerconn.github.io/quickwah/changelog.html) — Release history.
