# wyoming-whistle

Lean & fast [Wyoming](https://github.com/rhasspy/wyoming) speech-to-text server for Home Assistant using [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle).

- **Tiny image**: `FROM scratch` ~20 MB multi-arch with `whistle.cact` baked in.
- **Runtime SIMD**: AVX2+FMA, SSSE3/SSE4.1 (non-AVX CPUs like Celeron J4125), and ARM64 NEON/dotprod.
- **Live streaming**: Flicker-free 2-pass word commitment, >30 second sliding window, and `--no-streaming` batch mode.
- **Keyword biasing**: Optional Home Assistant WebSocket entity sync + custom keywords.

## Quick Start

```yaml
services:
  whistle:
    image: ghcr.io/emerconn/wyoming-whistle:latest
    restart: unless-stopped
    read_only: true
    ports:
      - "127.0.0.1:10300:10300"
    environment:
      WHISTLE_LANGUAGE: en
      HA_URL: http://homeassistant.local:8123
      HA_TOKEN: ${HA_TOKEN}
      # WHISTLE_LAYERS: "8"
      # WHISTLE_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
```

## Configuration

| Flag | Env | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | Bind URI |
| `--model` | `WHISTLE_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` |
| `--language` | `WHISTLE_LANGUAGE` | *(auto)* | Force language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) |
| `--layers` | `WHISTLE_LAYERS` | `8` | Decoder layers (`2..=8`) |
| `--threads` | `WHISTLE_THREADS` | *(auto)* | Inference thread count |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant URL (`http`/`https`/`ws`/`wss`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived token |
| `--ha-refresh-secs` | `WHISTLE_REFRESH_SECS` | `3600` | Entity keyword refresh interval (s) |
| `--extra-keywords` | `WHISTLE_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra bias keywords |
| `--max-concurrent` | `WHISTLE_MAX_CONCURRENT` | `1` | Max concurrent requests |
| `--stream-interval-ms` | `WHISTLE_STREAM_INTERVAL_MS` | `1000` | Interim decode interval in ms (`>= 250`) |
| `--no-streaming` | `WHISTLE_STREAMING` | `true` | Disable live streaming (`false`) |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

## Benchmarks

Measured end-to-end over Wyoming TCP (`WHISTLE_LANGUAGE=en`, default `L=8`). All runs across `L=8`, `L=6`, `L=4`, burst, and live stream matched reference transcripts with **0 dropped words**.

### NAS — Intel Celeron J4125 (4-core x86-64, SSE4.1 / no AVX)

| Metric | Python `arpena/whistle-wyoming:0.3.0` | Rust `emerconn/wyoming-whistle:v0.3.0` |
| --- | ---: | ---: |
| Image size | 184.1 MB | **19.8 MB** (9.3× smaller) |
| Startup (`docker run` → `describe`) | 1,572 ms | **515 ms** (3.1× faster) |
| RSS (idle / post-request) | 48.0 / 64.1 MiB | **29.2 / 45.9 MiB** |
| `silence.wav` (1.0 s, silence gate) | 6.94 ms | **3.09 ms** (2.2× faster) |
| `jfk_short.wav` (3.75 s, burst, `L=8`) | 2,148 ms (1.7× RT) | **714 ms** (5.3× RT, 3.0× faster) |
| `jfk_short.wav` (3.75 s, burst, `L=8` / `6` / `4`) | *not supported* | **714 / 618 / 557 ms** (5.3–6.7× RT) |
| `jfk.wav` (11.0 s, burst, `L=8`) | 7,137 ms (1.5× RT) | **2,421 ms** (4.5× RT, 2.9× faster) |
| `jfk.wav` (11.0 s, burst, `L=8` / `6` / `4`) | *not supported* | **2,421 / 2,114 / 1,852 ms** (4.5–5.9× RT) |
| `jfk_short.wav` (3.75 s, live stream, `L=8` / `6` / `4`) | *not supported* | **713 / 615 / 554 ms** tail (1st chunk `+2.30 s`) |
| `jfk.wav` (11.0 s, live stream, `L=8` / `6` / `4`) | *not supported* | **2,450 / 2,159 / 1,941 ms** tail (1st chunk `+2.30 s`) |

### Desktop — AMD Ryzen 9 5950X (16-core x86-64, AVX2+FMA)

| Metric | Python `arpena/whistle-wyoming:0.3.0` | Rust `emerconn/wyoming-whistle:v0.3.0` |
| --- | ---: | ---: |
| Image size *(Docker 29 unpacked)* | 268.0 MB | **37.2 MB** (7.2× smaller) |
| Startup (`docker run` → `describe`) | 601 ms | **196 ms** (3.1× faster) |
| RSS (idle / post-request) | 51.1 / 67.6 MiB | **33.6 / 51.8 MiB** |
| `silence.wav` (1.0 s, silence gate) | 2.18 ms | **1.14 ms** (1.9× faster) |
| `jfk_short.wav` (3.75 s, burst, `L=8`) | **75 ms** (49.8× RT) | 170 ms (22.0× RT) |
| `jfk_short.wav` (3.75 s, burst, `L=8` / `6` / `4`) | *not supported* | **170 / 182 / 166 ms** (20.6–22.6× RT) |
| `jfk.wav` (11.0 s, burst, `L=8`) | 592 ms (18.6× RT) | **572 ms** (19.2× RT) |
| `jfk.wav` (11.0 s, burst, `L=8` / `6` / `4`) | *not supported* | **572 / 522 / 458 ms** (19.2–24.0× RT) |
| `jfk_short.wav` (3.75 s, live stream, `L=8` / `6` / `4`) | *not supported* | **170 / 141 / 127 ms** tail (1st chunk `+2.10–2.30 s`) |
| `jfk.wav` (11.0 s, live stream, `L=8` / `6` / `4`) | *not supported* | **526 / 473 / 472 ms** tail (1st chunk `+2.10–2.20 s`) |
