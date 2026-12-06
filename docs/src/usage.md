# Usage & Configuration

## Connecting to Home Assistant

1. Start `quickwah` (default port `10300`).
2. In Home Assistant, go to **Settings → Devices & Services → Add Integration**.
3. Search for **Wyoming Protocol**.
4. Enter the host/IP running `quickwah` and port `10300`.
5. Go to **Settings → Voice Assistants**, open your Assist pipeline, and select **quickwah** as the Speech-to-text engine.

## Configuration Reference

All options can be configured via CLI flags or environment variables.

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | Bind URI |
| `--model` | `QUICKWAH_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` |
| `--language` | `QUICKWAH_LANGUAGE` | *(auto)* | Force language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) |
| `--layers` | `QUICKWAH_LAYERS` | `8` | Decoder layers (`2..=8`) |
| `--threads` | `QUICKWAH_THREADS` | *(auto, max 8)* | Inference thread count |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant URL (`http`/`https`/`ws`/`wss`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived access token (never logged) |
| `--ha-refresh-secs` | `QUICKWAH_REFRESH_SECS` | `3600` | Entity keyword refresh interval in seconds |
| `--extra-keywords` | `QUICKWAH_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra bias keywords |
| `--max-concurrent` | `QUICKWAH_MAX_CONCURRENT` | `1` | Max concurrent inference requests |
| `--stream-interval-ms` | `QUICKWAH_STREAM_INTERVAL_MS` | `1000` | Interim decode interval in ms (`>= 250`) |
| `--no-streaming` | `QUICKWAH_STREAMING` | `true` | Disable live-streaming (`false` via env) |
| `--reuse-encoder-on-silence` | `QUICKWAH_REUSE_ENCODER_ON_SILENCE` | `false` | Reuse cached encoder state on `audio-stop` when trailing audio is pure silence |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

## Live-Streaming

Live-streaming is enabled by default and emits Wyoming `transcript-start`, `transcript-chunk`, and `transcript-stop` events while the user is still speaking:

- **Flicker-free 2-pass commitment**: Only words confirmed across consecutive decodes are emitted early, avoiding jumpy interim rewrites.
- **Long audio (>30s)**: Automatically slides a decoding window for utterances longer than Whistle's 30-second encoder window.
- **Encoder reuse on trailing silence**: Enable `--reuse-encoder-on-silence` (`QUICKWAH_REUSE_ENCODER_ON_SILENCE=true`) when using a Voice Activity Detector (VAD) that appends ~1 second of trailing silence before `audio-stop`. This skips re-running the encoder on the final pass and cuts tail latency on longer utterances.
- **Batch-only mode**: Pass `--no-streaming` (or `QUICKWAH_STREAMING=false`) to disable interim decodes and return a single `transcript` on `audio-stop`.

## Home Assistant Keyword Biasing

Set `HA_URL` and `HA_TOKEN` (a Home Assistant long-lived access token) to automatically sync your smart-home entity and area names over the Home Assistant WebSocket API:

```yaml
environment:
  HA_URL: http://homeassistant.local:8123
  HA_TOKEN: ${HA_TOKEN}
  QUICKWAH_REFRESH_SECS: "3600"
  QUICKWAH_EXTRA_KEYWORDS: "kitchen,living room,thermostat"
```

Synced names and `QUICKWAH_EXTRA_KEYWORDS` are deduplicated and biased during Whistle's beam search, improving accuracy for custom device names and rooms. `HA_TOKEN` is never written to logs.

## Performance Tuning

- **Force your language (`QUICKWAH_LANGUAGE`)**: Setting `QUICKWAH_LANGUAGE=en` (or one of `de`, `fr`, `es`, `it`, `nl`, `pl`) skips language-ID detection and saves latency on every command.
- **Decoder layer depth (`QUICKWAH_LAYERS`)**: Whistle supports early-exit decoding at `2..=8` layers. The default `8` gives maximum accuracy; `6` or `4` reduces latency and CPU time by ~15–30% on low-power CPUs (see [Benchmarks](benchmarks.md#decoder-layer-scaling-quickwah_layers)).
- **Thread count (`QUICKWAH_THREADS`)**: Automatically defaults to available CPU cores capped at `8` to avoid cross-CCX/NUMA overhead on high-core CPUs. Override if you want to pin CPU usage on a shared NAS.
- **Concurrency (`QUICKWAH_MAX_CONCURRENT`)**: Defaults to `1` so simultaneous requests queue cleanly instead of thrashing CPU caches on low-power hardware.
