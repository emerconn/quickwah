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

### NAS — Intel Celeron J4125 (4-core x86-64, SSE4.1 / no AVX)

End-to-end over Wyoming TCP (`WHISTLE_LANGUAGE=en`, `L=8`):

| Metric | Python `arpena/whistle-wyoming:0.3.0` | Rust `emerconn/wyoming-whistle:v0.2.1` |
| --- | ---: | ---: |
| Image size | 184 MB | **20.2 MB** (9.1× smaller) |
| Startup (`docker run` → `describe`) | 1,444 ms | **355 ms** (4.1× faster) |
| RSS (idle / post-request) | 56.9 / 65.5 MiB | **29.4 / 45.9 MiB** |
| `jfk_short.wav` (3.75 s, burst) | 2,331 ms (1.6× RT) | **723 ms** (5.2× RT, 3.2× faster) |
| `jfk.wav` (11.0 s, burst) | 7,348 ms (1.5× RT) | **2,433 ms** (4.5× RT, 3.0× faster) |
| `jfk_short.wav` (3.75 s, live stream) | — | **715 ms** tail (1st chunk `+2.25 s`) |
| `jfk.wav` (11.0 s, live stream) | — | **2,453 ms** tail (1st chunk `+2.25 s`) |

### Desktop — AMD Ryzen 9 5950X (16-core x86-64, AVX2+FMA)

| Metric | Rust `emerconn/wyoming-whistle:v0.2.1` |
| --- | ---: |
| `silence.wav` (1.0 s, silence gate) | **0.61 ms** |
| `jfk_short.wav` (3.75 s, Docker E2E) | **168.8 ms** (22.2× RT) |
| `jfk_short.wav` (3.75 s, `L=8` / `L=6` / `L=4`) | **183.5 / 158.6 / 142.0 ms** (20.4–26.4× RT) |
| `jfk.wav` (11.0 s, `L=8`) | **522.0 ms** (21.1× RT) |
