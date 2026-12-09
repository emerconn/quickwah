# Architecture & Roadmap

The long-term goal of `quickwah` is a **100% locally-hosted, end-to-end voice assistant** for Home Assistant that runs fast on **low-end, CPU-only hardware** (such as a Raspberry Pi or Celeron NAS)—with no cloud dependencies and no GPU required.

## End-to-End Voice Pipeline

```text
[1] Hardware / Audio (Mic + Wake Word)
         │  PCM audio stream (16 kHz mono)
         ▼
[2] STT (quickwah)  ◄── Wyoming TCP
         │  Plain text transcript ("it's dark in the kitchen")
         ▼
[3] Conversation Agent  ◄── HA Assist API (Fast Path + Fallback)
         │  ├──► Fast path: fine-tuned hassil (~10 ms deterministic templates)
         │  ├──► Fallback:  Cactus Needle (on-device tool calling for natural phrasing)
         │  ├──► Tool call(s) ──► Home Assistant executes action (e.g. light.turn_on)
         │  │                          │
         │  │◄── Action result ────────┘
         │  ▼
         │  Reply text ("Turned on the kitchen lights.")
         ▼
[4] TTS  ◄── Wyoming TCP
         │  Synthesized PCM/WAV audio
         ▼
[5] Hardware / Speaker
            Plays audio response
```

## Components

| Stage | Responsibility | Interface | Status |
| --- | --- | --- | --- |
| **1. Hardware / Audio** | Mic capture, wake-word detection ([`microWakeWord`](https://github.com/kahrendt/microWakeWord) / [`openWakeWord`](https://github.com/dscripka/openWakeWord)), VAD | ESPHome / Wyoming | Existing satellite hardware |
| **2. STT** | Live-streaming speech-to-text on CPU | Wyoming TCP | **Built** (`quickwah` / [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle)) |
| **3. Conversation Agent** | Fast-path `hassil` intent matching with [Cactus Needle](https://cactuscompute.com/needle) fallback for natural-language tool calling | HA Assist API | **Built** (`quickwah-agent` / [Cactus Needle](https://cactuscompute.com/needle)) |
| **4. TTS** | Text-to-speech synthesis on CPU | Wyoming TCP | **Built** (`quickwah-tts` / [`KittenTTS 2`](https://github.com/KittenML/KittenTTS) Pico & Nano) |
| **5. Hardware / Speaker** | Plays synthesized audio response | ESPHome / Wyoming | Existing satellite hardware |

### 1. Hardware / Audio (Satellite & Wake Word)

Captures always-on microphone audio, detects the wake word locally, and streams 16 kHz mono PCM audio to Home Assistant until end-of-speech silence (VAD) is detected:

- **On-device wake word (Recommended) — [`microWakeWord`](https://github.com/kahrendt/microWakeWord)**: Tiny int8 models (~50–200 KB) built for ESP32-S3 / Home Assistant Voice PE and Raspberry Pi satellites, keeping audio off the network until triggered.
- **Server-side wake word (Optional) — [`openWakeWord`](https://github.com/dscripka/openWakeWord)**: Standard Wyoming wake-word engine (~2–5 MB models) for network microphones streaming continuous audio to a Pi/NAS.

### 2. STT (`quickwah`) — Built

Turns the incoming audio stream into a text transcript over the [Wyoming](https://github.com/rhasspy/wyoming) TCP protocol. Powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust with runtime SIMD dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`), delivering ~80–110 ms latency and ~32–53 MiB RAM on low-power CPUs.

### 3. Conversation Agent (Tuned `hassil` → [Cactus Needle](https://cactuscompute.com/needle)) — Built

A two-tier design keeps common commands instant while unlocking natural language on low-end CPUs:

1. **Fast path — fine-tuned `hassil`**: Home Assistant's built-in deterministic intent matcher (tuned with entity aliases and custom sentence templates) handles standard commands in ~10 ms with zero model inference.
2. **Fallback — [Cactus Needle](https://cactuscompute.com/needle)**: Whenever `hassil` cannot match a phrase (conversational requests, synonyms, multi-step actions, or slightly off phrasing), the request falls back to Cactus Needle—from the same Cactus Compute family as Whistle—instead of a slow, memory-heavy 3B–8B+ LLM:

- **Ultra-compact, sliceable footprint**: Full 20-layer `needle3.cact` (121M parameters) is **35.3 MB** (`~9.3–35.3 MB` active `mmap` weights across runtime ladder depths `2..=20`), sharing the exact same `.cact` format (`0x05E12A84`), Lloyd-Max codebooks, and CQ2/CQ4 quantization as Whistle.
- **Grammar-constrained tool calling**: Compiles tool schemas into byte-level grammars so generated JSON tool calls are guaranteed to parse cleanly.
- **Confidence gating & probe-pool retrieval**: Ships with a calibrated `confidence_head` (`code = 2`) for act/confirm/refuse gating, and exposes its 3,072-float probe pool for deterministic cosine shortlisting of large Home Assistant entity/tool catalogs (the current release does not ship a contrastive embedding head; keeping prompts under ~24 tools preserves accuracy).
- **Action & reply loop**: Emits structured Home Assistant Assist API tool calls (e.g., `HassTurnOn`, `HassLightSet`, `HassGetState`) over an OpenAI-compatible `/v1/chat/completions` endpoint, lets Home Assistant execute the actions, and returns fast templated confirmations (or formatted query answers) for TTS.

See the [Needle 3 Technical Specification](needle-spec.md) for byte-level container details, wire prompt format, confidence-head math, and the full implementation plan.

### 4. TTS ([`KittenTTS 2`](https://github.com/KittenML/KittenTTS) Nano & Pico) — Built

Converts the Conversation Agent's reply text into spoken audio over Wyoming TCP:

- **Selected engine — [`KittenTTS 2`](https://github.com/KittenML/KittenTTS) (`kitten-tts-2-nano` 17M / `kitten-tts-2-pico` 7.2M)**: Shared StyleTTS 2 / `istftnet_mini_2` 24 kHz architecture in 100% Apache-2.0 (code, weights, voices, and English G2P), with **espeak-free English G2P** (`Misaki` + `CMUdict` + 0.75M-param BART), ultra-compact weight-only INT8/INT4 footprints (**4.0–17.4 MB**), ~25–45 MiB pure-Rust RSS, and official PyTorch `safetensors` reference for layer-by-layer golden parity.
- **Evaluated alternative — [`Piper`](https://github.com/OHF-Voice/piper1-gpl) (VITS)**: Proven Home Assistant default with broad multilingual coverage (35+ languages), but GPL-3.0 (`espeak-ng` C FFI dependency) and larger FP32 models (~63 MB) make KittenTTS 2 a cleaner fit for a pure-Rust, `FROM scratch`, `.cargo/deny.toml`-compliant engine.

See `docs/TTS_SPEC.md` for the full Piper vs. KittenTTS 2 evaluation, `istftnet_mini_2` architecture, G2P strategy, and Wyoming TTS wire contract.

### 5. Hardware / Speaker

Receives the synthesized audio stream from Home Assistant and plays it back on the satellite device.

## Repository & Deployment Strategy

`quickwah` remains the **global project and suite name**, with every component living in a **single Cargo workspace monorepo**. Over **~68% of the existing codebase (~16k lines)** is shared across stages—most notably `needle3.cact` and `whistle.cact` share the exact same binary format (`0x05E12A84`), Lloyd-Max codebooks, BPE tokenizer, and runtime-dispatched CQ2/CQ4 SIMD kernels.

### Naming & Workspace Layout

Library crates stay sync and network-free where possible, while `crates/quickwah` exposes **feature-gated `[[bin]]` targets** (`stt`, `agent`, `tts`, `all`):

```text
crates/
├── cact-core/             # Shared .cact mmap loader, BPE tokenizer, runtime-dispatched SIMD kernels
├── whistle-engine/        # Pure-Rust Whistle STT engine (sync, network-free)
├── needle-engine/         # Pure-Rust Needle 3 tool-calling engine (sync, network-free)
├── tts-engine/            # Pure-Rust KittenTTS 2 (Nano / Pico) TTS engine (sync, network-free)
├── wyoming/               # Shared pure-Rust Wyoming TCP protocol & server helpers
├── ha-client/             # Shared HA WebSocket client (entity/area/alias cache)
├── quickwah-stt/          # Wyoming TCP STT server library
├── quickwah-agent/        # OpenAI-compatible /v1/chat/completions agent library
├── quickwah-tts/          # Wyoming TCP TTS server library
└── quickwah/              # Feature-gated binary targets (`stt`, `agent`, `tts`, `all`)
    └── src/bin/
        ├── quickwah.rs        # required-features = ["stt", "agent", "tts"] (all-in-one)
        ├── quickwah-stt.rs    # required-features = ["stt"]
        ├── quickwah-agent.rs  # required-features = ["agent"]
        └── quickwah-tts.rs    # required-features = ["tts"]
```

Why feature-gated `[[bin]]` targets matter on low-end devices:
- `quickwah-stt` never compiles or links `needle-engine`, `tts-engine`, or an HTTP server, keeping the standalone STT container strictly at **~20 MB**.
- `quickwah-agent` never compiles `whistle-engine`, `tts-engine`, or `wyoming`, and never bakes in audio weights.
- `quickwah-tts` never compiles `whistle-engine`, `needle-engine`, `ha-client`, or HTTP parsing.
- `quickwah` (all-in-one) compiles all three stages into one static `musl` binary sharing one `rayon` thread pool and one Home Assistant WebSocket entity cache.

### Deployment Options (Multi-Target `Dockerfile`)

All four targets build from one multi-stage `Dockerfile` (`--target stt|agent|tts|all`, defaulting to `all`) as multi-arch (`linux/amd64` baseline x86-64 + `linux/arm64`), non-root (`10001:10001`) `FROM scratch` images published to per-target GHCR packages:

| Target / Binary | Cargo Features | Ports | Container Image | Purpose |
| --- | --- | --- | --- | --- |
| `quickwah` (`all`) | `all` (`stt,agent,tts`) | `10300`, `8080`, `10200` | `ghcr.io/emerconn/quickwah` | All-in-one voice suite in a single static binary & container |
| `quickwah-stt` (`stt`) | `stt` | `10300` | `ghcr.io/emerconn/quickwah-stt` | Standalone Wyoming STT server (`whistle.cact` baked in) |
| `quickwah-agent` (`agent`) | `agent` | `8080` | `ghcr.io/emerconn/quickwah-agent` | Standalone HA Conversation Agent (`needle3.cact` baked in) |
| `quickwah-tts` (`tts`) | `tts` | `10200` | `ghcr.io/emerconn/quickwah-tts` | Standalone Wyoming TTS server (`kitten-tts-2-pico` baked in) |

While Home Assistant's per-stage local hops only add ~0.5–2 ms, the all-in-one **`quickwah`** container saves RAM (shared binary pages and one in-memory HA entity cache), avoids CPU thread contention (one shared `rayon` thread pool), keeps a single HA WebSocket connection, and deploys as one Docker Compose service—while standalone images let users adopt individual components alongside existing tools.

## Roadmap

Progress is tracked in the [End-to-End Voice Assistant Roadmap (#120)](https://github.com/emerconn/quickwah/issues/120):

1. **STT (`quickwah-stt` / Whistle)** — Done ([Whistle Specification](whistle-spec.md)).
2. **Shared core (`cact-core`) & `hada_mlp` `768→1024`** — Done ([#114](https://github.com/emerconn/quickwah/pull/114)). Extracted shared `.cact` loader, probe head parsing, and SIMD kernels with zero regression on Whistle benchmarks.
3. **Needle 3 engine (`needle-engine`)** — Done ([#115](https://github.com/emerconn/quickwah/issues/115) / [#122](https://github.com/emerconn/quickwah/pull/122)). Decoder stack, sliding-window KV cache, batched prefill, 20-layer ladder, and golden parity against the quantized float32 reference ([Needle 3 Specification](needle-spec.md)).
4. **HA Conversation Agent (`quickwah-agent`)** — Done ([#116](https://github.com/emerconn/quickwah/issues/116) / [#124](https://github.com/emerconn/quickwah/pull/124)). Prefix KV caching, `confidence_head` gating, probe-pool tool/entity shortlisting, byte-level JSON grammar constraints, and OpenAI-compatible `/v1/chat/completions` endpoint paired with local-first `hassil`.
5. **TTS (`tts-engine` / `quickwah-tts`)** — Done ([#117](https://github.com/emerconn/quickwah/issues/117)). Pure-Rust `KittenTTS 2` (Pico 7.2M & Nano 17M) 24 kHz synthesis with espeak-free English G2P over Wyoming TCP ([TTS Specification](tts-spec.md)).
6. **Multi-target packaging & low-end benchmarking (`quickwah` all-in-one & standalone images)** — Done ([#118](https://github.com/emerconn/quickwah/issues/118)). Feature-gated `quickwah`, `quickwah-stt`, `quickwah-agent`, and `quickwah-tts` binaries and multi-arch `FROM scratch` containers from one multi-target `Dockerfile`, with container-to-container benchmarks on Desktop (Ryzen 9 5950X) and NAS (Celeron J4125) ([Benchmarks](benchmarks.md)).

## Potential Future Optimizations

> **Deferred ([#119](https://github.com/emerconn/quickwah/issues/119)):** Only pursue these once the entire end-to-end voice stack is built and running smoothly on low-end hardware.

- **Fine-tuning Whistle** ([Fine-tuning Whistle guide](https://cactuscompute.com/blog/finetuning-whistle)): Adapt Whistle to smart-home command phrasing, far-field/noisy room acoustics, accents, and domain vocabulary beyond runtime keyword biasing.
- **Fine-tuning Needle 3** ([Fine-tuning Needle guide](https://cactuscompute.com/blog/finetuning-needle)): Fine-tune Needle 3 specifically on Home Assistant Assist tool schemas (`HassTurnOn`, `HassLightSet`, `HassClimateSetTemperature`, multi-step requests, and refusals) to improve accuracy—and potentially run reliably at **smaller, faster ladder depths** (e.g., `L=8` or `L=12`) on Raspberry Pi / Celeron CPUs.
- **Zero runtime changes**: Merged LoRA adapters re-export to the exact same `0x05E12A84` `.cact` binary format (including pre-sliced archives via `cactus build --layers N`), so fine-tuned models drop straight into our existing pure-Rust engines without code changes.
