# Usage & Configuration

## Connecting to Home Assistant

### Speech-to-Text (`quickwah-stt` or `quickwah`)

1. Start `quickwah-stt` or `quickwah` (default STT port `10300`).
2. In Home Assistant, go to **Settings → Devices & Services → Add Integration**.
3. Search for **Wyoming Protocol**.
4. Enter the host/IP and port `10300`.
5. Go to **Settings → Voice Assistants**, open your Assist pipeline, and select **quickwah** as the Speech-to-text engine.

### Conversation Agent (`quickwah-agent` or `quickwah`)

1. Start `quickwah-agent` or `quickwah` (default HTTP port `8080`).
2. In Home Assistant, add an OpenAI-compatible conversation integration pointed at `http://<host>:8080/v1` (with `QUICKWAH_AGENT_API_KEY` if configured).
3. Go to **Settings → Voice Assistants**, open your Assist pipeline, select the agent, and enable **Prefer handling commands locally** so Home Assistant's `hassil` handles standard commands in ~10 ms and falls back to Needle 3 for natural phrasing.

### Text-to-Speech (`quickwah-tts` or `quickwah`)

1. Start `quickwah-tts` or `quickwah` (default TTS port `10200`).
2. In Home Assistant, go to **Settings → Devices & Services → Add Integration** → **Wyoming Protocol**.
3. Enter the host/IP and port `10200`.
4. Go to **Settings → Voice Assistants**, open your Assist pipeline, and select **quickwah-tts** as the Text-to-speech engine.

## Configuration Reference

All options can be configured via CLI flags or environment variables.

### STT (`quickwah-stt`)

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10300` | Wyoming STT bind URI |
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

### Conversation Agent (`quickwah-agent`)

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--bind` | `QUICKWAH_AGENT_BIND` | `0.0.0.0:8080` | HTTP `/v1/chat/completions` bind address |
| `--model` | `QUICKWAH_AGENT_MODEL_PATH` | `/models/needle3.cact` | Path to `needle3.cact` |
| `--depth` | `QUICKWAH_AGENT_DEPTH` | `20` | Active Needle 3 ladder depth (`2..=20`) |
| `--threads` | `QUICKWAH_THREADS` | *(auto, max 8)* | Inference thread count |
| `--max-concurrent` | `QUICKWAH_AGENT_MAX_CONCURRENT` | `1` | Max concurrent inference requests |
| `--act-threshold` | `QUICKWAH_AGENT_ACT_THRESHOLD` | `0.70` | Confidence threshold to execute tool calls automatically (`0.0..=1.0`) |
| `--confirm-threshold` | `QUICKWAH_AGENT_CONFIRM_THRESHOLD` | `0.35` | Confidence threshold to ask for confirmation; lower refuses |
| `--max-tools` | `QUICKWAH_AGENT_MAX_TOOLS` | `20` | Max active tools retained after shortlisting (`1..=24`) |
| `--prefix-cache-capacity` | `QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY` | `4` | Max prefilled tool prefixes retained in KV cache |
| `--ha-url` | `HA_URL` | *(none)* | Home Assistant URL (`http`/`https`/`ws`/`wss`) |
| `--ha-token` | `HA_TOKEN` | *(none)* | Home Assistant long-lived access token (never logged) |
| `--ha-refresh-secs` | `QUICKWAH_REFRESH_SECS` | `3600` | Entity registry refresh interval in seconds |
| `--api-key` | `QUICKWAH_AGENT_API_KEY` | *(none)* | Optional bearer API key required on `/v1/*` requests (never logged) |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

### Text-to-Speech (`quickwah-tts`)

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--uri` | `WYOMING_URI` | `tcp://0.0.0.0:10200` | Wyoming TTS bind URI |
| `--model-dir` | `TTS_MODEL_DIR` | `/models/kitten-tts` | Directory containing KittenTTS 2 artifacts (`config.json`, `vocab.json`, `voices_en.npz`, `.safetensors`) |
| `--voice` | `TTS_VOICE` | *(model default)* | Default voice name or key when a request omits a voice |
| `--speed` | `TTS_SPEED` | `1.0` | Default speech speed multiplier (`> 0.0`) |
| `--chunk-samples` | `TTS_CHUNK_SAMPLES` | `2400` | Mono PCM samples per streamed `audio-chunk` event (`2400` = 100 ms @ 24 kHz) |
| `--max-concurrent` | `TTS_MAX_CONCURRENT` | `2` | Max concurrent synthesis requests |
| `--threads` | `TTS_THREADS` | *(auto, max 8)* | Inference thread count |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

### All-in-One (`quickwah`)

`quickwah` runs STT, Conversation Agent, and TTS in a single process sharing **one global `rayon` thread pool** (`QUICKWAH_THREADS`) and **one Home Assistant WebSocket entity cache** (`HA_URL`, `HA_TOKEN`, `QUICKWAH_REFRESH_SECS`) across STT keyword biasing and Agent tool/entity shortlisting.

It accepts all component environment variables above, replacing `WYOMING_URI` with separate STT and TTS URIs:

| Environment Variable | Default | Description |
| --- | --- | --- |
| `QUICKWAH_STT_URI` | `tcp://0.0.0.0:10300` | Wyoming STT bind URI |
| `QUICKWAH_AGENT_BIND` | `0.0.0.0:8080` | Agent HTTP `/v1/chat/completions` bind address |
| `QUICKWAH_TTS_URI` | `tcp://0.0.0.0:10200` | Wyoming TTS bind URI |
| `QUICKWAH_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` |
| `QUICKWAH_AGENT_MODEL_PATH` | `/models/needle3.cact` | Path to `needle3.cact` |
| `TTS_MODEL_DIR` | `/models/kitten-tts` | Path to KittenTTS 2 model directory |
| `QUICKWAH_THREADS` | *(auto, max 8)* | Shared Rayon worker thread count across all three engines |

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
- **Decoder layer depth (`QUICKWAH_LAYERS` / `QUICKWAH_AGENT_DEPTH`)**: Whistle supports early-exit decoding at `2..=8` layers (`8` default; `6` or `4` cuts latency and CPU time by ~15–30% on low-power CPUs — see [Benchmarks](benchmarks.md#decoder-layer-scaling-quickwah_layers)). Needle 3 supports dynamic ladder depth `2..=20` (`20` default; `12` cuts cached-prefix E2E latency by ~30–35% on low-power CPUs).
- **Thread count (`QUICKWAH_THREADS` / `TTS_THREADS`)**: Automatically defaults to available CPU cores capped at `8` to avoid cross-CCX/NUMA overhead on high-core CPUs. Override if you want to pin CPU usage on a shared NAS. In all-in-one `quickwah`, `QUICKWAH_THREADS` sizes the single shared Rayon pool across STT, Agent, and TTS.
- **Concurrency (`QUICKWAH_MAX_CONCURRENT`)**: Defaults to `1` so simultaneous requests queue cleanly instead of thrashing CPU caches on low-power hardware.
