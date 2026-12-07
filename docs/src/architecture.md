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
[3] Conversation Agent  ◄── HA Assist API (OpenAI-compat / Ollama / Custom)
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
| **1. Hardware / Audio** | Mic capture, wake-word detection (`microWakeWord` / `openWakeWord`), VAD | ESPHome / Wyoming | Existing satellite hardware |
| **2. STT** | Live-streaming speech-to-text on CPU | Wyoming TCP | **Built** (`quickwah` / [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle)) |
| **3. Conversation Agent** | Natural-language understanding, HA tool calling, and reply generation | HA Assist API | **Planned** ([Cactus Needle](https://cactuscompute.com/needle)) |
| **4. TTS** | Text-to-speech synthesis on CPU | Wyoming TCP | **Future** (`wyoming-piper` today; pure-Rust CPU engine later) |
| **5. Hardware / Speaker** | Plays synthesized audio response | ESPHome / Wyoming | Existing satellite hardware |

### 1. Hardware / Audio (Satellite)

Captures always-on microphone audio, detects the wake word locally (e.g., `microWakeWord` on ESP32-S3 or `openWakeWord` on a Raspberry Pi running `wyoming-satellite`), and streams 16 kHz mono PCM audio to Home Assistant until end-of-speech silence is detected.

### 2. STT (`quickwah`) — Built

Turns the incoming audio stream into a text transcript over the [Wyoming](https://github.com/rhasspy/wyoming) TCP protocol. Powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) in 100% pure Rust with runtime SIMD dispatch (`AVX2+FMA`, `SSSE3/SSE4.1`, `ARM64 NEON/dotprod`), delivering ~80–110 ms latency and ~32–53 MiB RAM on low-power CPUs.

### 3. Conversation Agent ([Cactus Needle](https://cactuscompute.com/needle)) — Planned

Home Assistant's built-in `hassil` conversation agent is instant (~10 ms) but limited to rigid sentence templates. Standard local LLMs (3B–8B+) handle natural phrasing, but are far too slow and memory-heavy for Raspberry Pi-class hardware.

**[Cactus Needle](https://cactuscompute.com/needle)** (from the same Cactus Compute family as Whistle) is a direct fit for the low-end, CPU-only constraint:

- **Ultra-compact footprint**: 8–29 MB open-weight models (29M–121M parameters) with a laddered layer architecture designed specifically for on-device tool calling and structured extraction rather than general-purpose chat.
- **Grammar-constrained tool calling**: Compiles tool schemas into byte-level grammars so generated JSON tool calls are guaranteed to parse cleanly.
- **Built-in tool retrieval & confidence gating**: Dynamically filters large Home Assistant entity/tool catalogs per turn so prompt prefill stays fast, and exposes calibrated confidence scores for fallback/escalation.
- **Action & reply loop**: Receives the transcript and exposed HA tools, emits structured Home Assistant Assist API tool calls (e.g., `HassTurnOn`, `HassLightSet`, `HassGetState`), lets Home Assistant execute the actions, and produces a concise confirmation/reply string for TTS.

### 4. TTS — Future

Converts the Conversation Agent's reply text into spoken audio over Wyoming TCP. Today, `wyoming-piper` fills this slot on CPU; longer term, a tiny pure-Rust, CPU-only Wyoming TTS server can bring the same ~20 MB / low-RAM footprint to voice output.

### 5. Hardware / Speaker

Receives the synthesized audio stream from Home Assistant and plays it back on the satellite device.
