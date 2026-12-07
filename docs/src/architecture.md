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
| **3. Conversation Agent** | Fast-path `hassil` intent matching with [Cactus Needle](https://cactuscompute.com/needle) fallback for natural-language tool calling | HA Assist API | **Planned** (tuned `hassil` → [Cactus Needle](https://cactuscompute.com/needle)) |
| **4. TTS** | Text-to-speech synthesis on CPU | Wyoming TCP | **Future** ([`Piper`](https://github.com/rhasspy/piper) / [`KittenTTS Nano`](https://github.com/KittenML/KittenTTS)) |
| **5. Hardware / Speaker** | Plays synthesized audio response | ESPHome / Wyoming | Existing satellite hardware |

### 1. Hardware / Audio (Satellite & Wake Word)

Captures always-on microphone audio, detects the wake word locally, and streams 16 kHz mono PCM audio to Home Assistant until end-of-speech silence (VAD) is detected:

- **On-device wake word (Recommended) — [`microWakeWord`](https://github.com/kahrendt/microWakeWord)**: Tiny int8 models (~50–200 KB) built for ESP32-S3 / Home Assistant Voice PE and Raspberry Pi satellites, keeping audio off the network until triggered.
- **Server-side wake word (Optional) — [`openWakeWord`](https://github.com/dscripka/openWakeWord)**: Standard Wyoming wake-word engine (~2–5 MB models) for network microphones streaming continuous audio to a Pi/NAS.

### 2. STT (`quickwah`) — Built

Turns the incoming audio stream into a text transcript over the [Wyoming](https://github.com/rhasspy/wyoming) TCP protocol. Powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust with runtime SIMD dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`), delivering ~80–110 ms latency and ~32–53 MiB RAM on low-power CPUs.

### 3. Conversation Agent (Tuned `hassil` → [Cactus Needle](https://cactuscompute.com/needle)) — Planned

A two-tier design keeps common commands instant while unlocking natural language on low-end CPUs:

1. **Fast path — fine-tuned `hassil`**: Home Assistant's built-in deterministic intent matcher (tuned with entity aliases and custom sentence templates) handles standard commands in ~10 ms with zero model inference.
2. **Fallback — [Cactus Needle](https://cactuscompute.com/needle)**: Whenever `hassil` cannot match a phrase (conversational requests, synonyms, multi-step actions, or slightly off phrasing), the request falls back to Cactus Needle—from the same Cactus Compute family as Whistle—instead of a slow, memory-heavy 3B–8B+ LLM:

- **Ultra-compact footprint**: 8–29 MB open-weight models (29M–121M parameters) with a laddered layer architecture designed specifically for on-device tool calling and structured extraction rather than general-purpose chat.
- **Grammar-constrained tool calling**: Compiles tool schemas into byte-level grammars so generated JSON tool calls are guaranteed to parse cleanly.
- **Built-in tool retrieval & confidence gating**: Dynamically filters large Home Assistant entity/tool catalogs per turn so prompt prefill stays fast, and exposes calibrated confidence scores for fallback/escalation.
- **Action & reply loop**: Emits structured Home Assistant Assist API tool calls (e.g., `HassTurnOn`, `HassLightSet`, `HassGetState`), lets Home Assistant execute the actions, and returns a concise confirmation/reply string for TTS.

### 4. TTS ([`Piper`](https://github.com/rhasspy/piper) / [`KittenTTS Nano`](https://github.com/KittenML/KittenTTS)) — Future

Converts the Conversation Agent's reply text into spoken audio over Wyoming TCP:

- **Primary choice — [`Piper`](https://github.com/rhasspy/piper) (VITS)**: Faster than real-time on a Raspberry Pi (~100–300 ms for a typical Home Assistant reply), 30–70 MB voice models, broad language support, and native Wyoming integration (`wyoming-piper`). Longer term, a pure-Rust VITS/Piper runner can replace the Python + ONNX Runtime stack with a tiny `FROM scratch` container.
- **Ultra-lightweight alternative — [`KittenTTS Nano`](https://github.com/KittenML/KittenTTS)**: ~15M parameters (~25 MB) designed for fast CPU-only edge synthesis, worth evaluating for minimal-footprint English deployments.

### 5. Hardware / Speaker

Receives the synthesized audio stream from Home Assistant and plays it back on the satellite device.
