<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.png">
    <img alt="Quickwah" src="assets/logo-dark.png" width="380">
  </picture>
</p>

<p align="center">
  <strong>Full local voice control for Home Assistant — 100% CPU, zero GPU, one 86 MB container.</strong>
</p>

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="https://emerconn.github.io/quickwah/">Docs</a> ·
  <a href="https://emerconn.github.io/quickwah/benchmarks.html">Benchmarks</a> ·
  <a href="https://github.com/emerconn/quickwah/releases/latest">Releases</a>
</p>

---

**Quickwah** is an end-to-end local voice assistant for Home Assistant—**Speech-to-Text**, **Tool-Calling Agent**, and **Text-to-Speech**—written from scratch in Rust with all three models baked right into a single lightweight container.

## Why Quickwah?

- **No GPU required.** Built to fly on modest hardware like a Raspberry Pi—**under 1 second** end-to-end.
- **Ridiculously small.** All three AI models fit in a single **86 MB** pull using **~250 MB RAM** total—no multi-GB weights, no Python, no bloat.
- **100% local & private.** No cloud APIs, no subscriptions, no audio ever leaving your network.
- **Home Assistant aware.** Automatically syncs your devices and rooms so speech recognition hears your names right and the agent controls your home accurately.
- **Minutes to set up.** Drop in one Docker Compose service and run the guided Home Assistant wizard—STT, TTS, Conversation Agent, and your Assist pipeline wire themselves up.

## Speed & Size (matters)

| Metric | Quickwah (All-in-One) |
| --- | --- |
| **Download size** *(all 3 models baked in)* | **85.8 MB** *(100 MB unpacked)* |
| **Memory usage** | **~250 MB RAM** |
| **End-to-end response** *(low-power Celeron J4125)* | **~0.9 s** |
| **End-to-end response** *(desktop Ryzen 9 5950X)* | **~0.13 s** |
| **Speech-to-Text vs `faster-whisper`** | **7–70× faster** (~0.1 s vs 1–8 s) |
| **Voice reply generation** | **~0.05–0.4 s** *(24 kHz audio)* |

See full benchmarks [here](https://emerconn.github.io/quickwah/benchmarks.html).

## Quick Start

### 1. Start the container

```yaml
services:
  quickwah:
    image: ghcr.io/emerconn/quickwah:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300" # Speech-to-Text (Wyoming)
      - "127.0.0.1:8080:8080"   # Conversation Agent
      - "127.0.0.1:10200:10200" # Text-to-Speech (Wyoming)
    environment:
      QUICKWAH_STT_LANGUAGE: en
      QUICKWAH_HA_URL: http://homeassistant.local:8123
      QUICKWAH_HA_TOKEN: ${QUICKWAH_HA_TOKEN}
```

*Need only one piece? Standalone images are also published for `quickwah-stt` (17.6 MB), `quickwah-agent` (35.2 MB), and `quickwah-tts` (35.1 MB) — see [Installation](https://emerconn.github.io/quickwah/installation.html).*

### 2. Add the Home Assistant integration

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=quickwah)

1. In **HACS → Integrations → ⋮ → Custom repositories**, add `https://github.com/emerconn/quickwah` as an **Integration**, install **Quickwah**, and restart Home Assistant.
2. Go to **Settings → Devices & services → + Add integration → Quickwah**.
3. Follow the 3-step setup wizard—connect the agent, confirm Wyoming STT & TTS, and create your Assist voice pipeline.

## Documentation

Full guides and technical specs live at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — All-in-one or standalone containers via Docker Compose, Docker CLI, Kubernetes, or source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Tuning languages, voices, model depth, and environment variables.
- [Home Assistant Integration](https://emerconn.github.io/quickwah/ha-llm-api.html) — Compact local tool-calling API and pipeline details.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Full latency, CPU, memory, and comparison benchmarks.
- [Development & Specs](https://emerconn.github.io/quickwah/development.html) — Architecture, workspace layout, and specs for [Whistle STT](https://emerconn.github.io/quickwah/whistle-spec.html), [Needle 3 Agent](https://emerconn.github.io/quickwah/needle-spec.html), and [KittenTTS 2](https://emerconn.github.io/quickwah/tts-spec.html).
- [Changelog](https://emerconn.github.io/quickwah/changelog.html) — Release history.
