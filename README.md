# wyoming-whistle

Pure-Rust [Wyoming Protocol](https://github.com/rhasspy/wyoming) speech-to-text server powered by [Cactus Whistle](https://huggingface.co/Cactus-Compute/whistle) (`whistle.cact`, 16.9 MB), with zero C/C++ FFI or OpenSSL dependencies.

## Workspace Layout

- [`crates/whistle-engine`](crates/whistle-engine): Pure-Rust Cactus Whistle inference engine (no async, no network, no FFI).
- [`crates/wyoming-whistle`](crates/wyoming-whistle): Wyoming TCP STT server with optional Home Assistant WebSocket entity syncing for Aho-Corasick keyword biasing.

## CLI & Environment Reference

Compatible with `arpena/whistle-wyoming` environment variables, plus engine tuning options:

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WHISTLE_URI` | `tcp://0.0.0.0:10300` | Wyoming server bind URI |
| `--model` | `WHISTLE_MODEL` | `/models/whistle.cact` | Path to `whistle.cact` weights file |
| `--language` | `WHISTLE_LANGUAGE` | *(auto-detect)* | Default ISO 639-1 language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) |
| `--layers` | `WHISTLE_LAYERS` | `8` | Decoder layers to execute (`2..=8`, lower is faster) |
| `--threads` | `WHISTLE_THREADS` | *(auto)* | Rayon worker thread count for inference |
| `--extra-keywords` | `WHISTLE_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra keywords to bias during beam search |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant base URL (e.g. `http://homeassistant.local:8123`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived access token for entity keyword sync |
| `--ha-sync-interval` | `HA_SYNC_INTERVAL` | `300` | Seconds between Home Assistant entity keyword refreshes |
| `--log-level` | `WHISTLE_LOG_LEVEL` | `info` | Tracing filter level (`error`, `warn`, `info`, `debug`, `trace`) |

## Docker Compose Example

```yaml
services:
  wyoming-whistle:
    image: ghcr.io/emerconn/wyoming-whistle:latest
    restart: unless-stopped
    ports:
      - "10300:10300"
    volumes:
      - ./models:/models:ro
    environment:
      WHISTLE_URI: tcp://0.0.0.0:10300
      WHISTLE_MODEL: /models/whistle.cact
      WHISTLE_LANGUAGE: en
      WHISTLE_LAYERS: "8"
      WHISTLE_THREADS: "4"
      WHISTLE_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
      HA_URL: http://homeassistant.local:8123
      HA_TOKEN: ${HA_TOKEN}
      HA_SYNC_INTERVAL: "300"
      WHISTLE_LOG_LEVEL: info
```

## License

Dual-licensed under MIT OR Apache-2.0. See [LICENSE](LICENSE) for details and third-party model weight notices.
