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
      - "127.0.0.1:8080:8080"   # Conversation Agent & Web UI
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

## Built-in Web UI (All-in-One)

Open **`http://<host>:8080/`** to inspect Quickwah in real time. The Web UI is compiled from **Svelte 5** with zero external network assets and embedded via `include_bytes!` **exclusively in the `quickwah` all-in-one binary**—standalone `quickwah-stt`, `quickwah-agent`, and `quickwah-tts` binaries remain completely UI-free.

- **Zero overhead when idle:** Detailed tensor and logit tracing only runs while a browser is attached via SSE, capture is explicitly enabled, or a dry-run sandbox request is triggered.
- **5 interactive views:**
  1. **Live Turn Waterfall & Shared HA Cache** — End-to-end stage latency waterfall, 24-turn in-memory history, runtime SIMD/RSS telemetry, `HaRegistry` counts, STT keyword count, and `PrefixKvCache` hit rate.
  2. **Whistle STT X-Ray** — Synchronized waveform + 80-bin Log-Mel spectrogram with 80 ms conv-stem markers, streaming partials, beam candidates, and Home Assistant `KeywordAutomaton` boosts.
  3. **Needle 3 Agent X-Ray** — Hybrid HA shortlisting funnel, Prefix KV cache map, 20-layer `NEEDLE3_LADDER_ORDER` + Engram diagram with cold `mmap` savings, clickable grammar-masked token logits, and dual-signal confidence gauge.
  4. **KittenTTS 2 X-Ray** — 4-stage espeak-free G2P word attribution, `[510, 256]` timbre/prosody style vector, time-aligned phoneme durations, 80 Hz F0 pitch & energy curves, and an in-browser 24 kHz WAV player.
  5. **Inside `.cact` Quantization & Safe Dry-Run Sandbox** — Live 196-byte `.cact` header + 28 Lloyd-Max centroid explorer (`whistle.cact` / `needle3.cact`) plus interactive STT, Agent, TTS, and full-pipeline dry-run testing with zero Home Assistant side effects.

> [!WARNING]
> **Security & LAN Privacy:** In v1, the embedded Web UI is served **without authentication** on port `:8080` alongside `/v1/chat/completions`. Any unauthenticated LAN client that can reach `:8080` can view recent in-memory turn transcripts, shortlisted Home Assistant entity/area names, and live SSE telemetry, or invoke CPU-bound dry-run sandbox endpoints (`/api/ui/sandbox/*`). Standalone `quickwah-{stt,agent,tts}` binaries do not expose the UI, `QUICKWAH_HA_TOKEN` / `Authorization` headers are never exposed or logged, and sandbox runs never mutate Home Assistant devices. Keep `:8080` bound to `127.0.0.1` or behind a firewall/reverse proxy; planned auth, bind separation (`--no-ui` / `--ui-bind`), and redaction controls are tracked in [#293](https://github.com/emerconn/quickwah/issues/293).

See the full [Web UI guide](https://emerconn.github.io/quickwah/web-ui.html) for endpoint details and walkthroughs.

## Documentation

Full guides and technical specs live at **[emerconn.github.io/quickwah](https://emerconn.github.io/quickwah/)**:

- [Installation](https://emerconn.github.io/quickwah/installation.html) — All-in-one or standalone containers via Docker Compose, Docker CLI, Kubernetes, or source.
- [Usage & Configuration](https://emerconn.github.io/quickwah/usage.html) — Tuning languages, voices, model depth, and environment variables.
- [Web UI](https://emerconn.github.io/quickwah/web-ui.html) — All-in-one real-time X-Ray profiler, `.cact` quantization explorer, and dry-run sandbox.
- [Home Assistant Integration](https://emerconn.github.io/quickwah/ha-llm-api.html) — Compact local tool-calling API and pipeline details.
- [Benchmarks](https://emerconn.github.io/quickwah/benchmarks.html) — Full latency, CPU, memory, and comparison benchmarks.
- [Development & Specs](https://emerconn.github.io/quickwah/development.html) — Architecture, workspace layout, and specs for [Whistle STT](https://emerconn.github.io/quickwah/whistle-spec.html), [Needle 3 Agent](https://emerconn.github.io/quickwah/needle-spec.html), and [KittenTTS 2](https://emerconn.github.io/quickwah/tts-spec.html).
- [Changelog](https://emerconn.github.io/quickwah/changelog.html) — Release history.
