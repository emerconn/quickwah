# Usage & Configuration

## Connecting to Home Assistant

### Guided Setup (Quickwah Integration)

Once the container is running and `custom_components/quickwah` is installed (see [Installation](installation.md)):

1. Go to **Settings → Devices & services → + Add integration → Quickwah**.
2. **Step 1 — Quickwah Agent:** Enter your agent URL (e.g. `http://127.0.0.1:8080`), optional API key, and leave **Configure Wyoming STT & TTS** and **Configure an Assist voice pipeline** checked.
3. **Step 2 — Wyoming STT & TTS:** Confirm the host and ports (`10300` for Quickwah STT, `10200` for Quickwah TTS; set a port to `0` to skip). Home Assistant's built-in Wyoming integration is configured automatically and existing entries are reused.
4. **Step 3 — Assist Pipeline:** Create a `Quickwah` pipeline (or update an existing one), pick your TTS voice, leave **Try hassil before Quickwah Agent** off (recommended—Quickwah is fast and requires no hassil rules), and optionally set it as your preferred pipeline.

### Manual Setup (Without Quickwah Integration)

If you only run standalone Wyoming containers or prefer wiring Home Assistant manually:

- **STT:** **Settings → Devices & services → + Add integration → Wyoming Protocol** → host + port `10300` → select `quickwah-stt` in your Assist pipeline.
- **TTS:** **Settings → Devices & services → + Add integration → Wyoming Protocol** → host + port `10200` → select `quickwah-tts` and a voice in your Assist pipeline.
- **Agent:** Point any OpenAI-compatible conversation integration at `http://<host>:8080/v1` with model `quickwah-agent` (and your `QUICKWAH_AGENT_API_KEY` if set).

### Health Check & Dry-Run Testing

- **Health & version:** `GET http://<host>:8080/healthz` returns `{"status":"ok","version":"X.Y.Z"}` (no auth required).
- **Safe dry-run testing:** Test tool calling directly against `quickwah-agent` without changing any Home Assistant devices:
  ```bash
  ./scripts/test_ha_assist.py --dry-run --agent-url http://127.0.0.1:8080
  ```

## Built-in TTS Voices

KittenTTS 2 ships 4 English voices (`QUICKWAH_TTS_VOICE` or selectable in your HA Assist pipeline):

| Key | Name | Description |
| --- | --- | --- |
| `eleanor` | Eleanor | Somber historian (female) |
| `edith` | Edith | Elderly grandmother (female) |
| `frank` | Frank | Grizzled war veteran (male) |
| `otis` | Otis | Rumbling blues musician (male) |

## Configuration Reference

Every option can be set via environment variable (`QUICKWAH_*`) or CLI flag:

- **Shared:** `QUICKWAH_THREADS`, `QUICKWAH_HA_URL`, `QUICKWAH_HA_TOKEN`, `QUICKWAH_HA_REFRESH_SECS`
- **STT:** `QUICKWAH_STT_*` (`--stt-*` in `quickwah`, `--*` in `quickwah-stt`)
- **Agent:** `QUICKWAH_AGENT_*` (`--agent-*` in `quickwah`, `--*` in `quickwah-agent`)
- **TTS:** `QUICKWAH_TTS_*` (`--tts-*` in `quickwah`, `--*` in `quickwah-tts`)

### Shared

| Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- |
| `--threads` | `QUICKWAH_THREADS` | *(auto, max 8)* | Global inference thread count (shared across STT, Agent, and TTS in `quickwah`) |
| `--ha-url` | `QUICKWAH_HA_URL` | *(none)* | Home Assistant URL (`http`/`https`/`ws`/`wss`) for entity & area sync |
| `--ha-token` | `QUICKWAH_HA_TOKEN` | *(none)* | Home Assistant long-lived access token (never logged) |
| `--ha-refresh-secs` | `QUICKWAH_HA_REFRESH_SECS` | `3600` | Entity/keyword refresh interval in seconds |
| — | `RUST_LOG` | `info` | Log level (`error`, `warn`, `info`, `debug`, `trace`) |

### Speech-to-Text (`quickwah-stt` / `quickwah`)

| `quickwah-stt` Flag | `quickwah` Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- | --- |
| `--uri` | `--stt-uri` | `QUICKWAH_STT_URI` | `tcp://0.0.0.0:10300` | Wyoming STT bind URI |
| `--model-path` | `--stt-model-path` | `QUICKWAH_STT_MODEL_PATH` | `/models/whistle.cact` | Path to `whistle.cact` |
| `--language` | `--stt-language` | `QUICKWAH_STT_LANGUAGE` | *(auto)* | Force language (`en`, `de`, `fr`, `es`, `it`, `nl`, `pl`) |
| `--layers` | `--stt-layers` | `QUICKWAH_STT_LAYERS` | `8` | Decoder layers (`2..=8`) |
| `--extra-keywords` | `--stt-extra-keywords` | `QUICKWAH_STT_EXTRA_KEYWORDS` | *(none)* | Comma-separated extra bias keywords |
| `--max-concurrent` | `--stt-max-concurrent` | `QUICKWAH_STT_MAX_CONCURRENT` | `1` | Max concurrent inference requests |
| `--stream-interval-ms` | `--stt-stream-interval-ms` | `QUICKWAH_STT_STREAM_INTERVAL_MS` | `1000` | Interim decode interval in ms (`>= 250`) |
| `--no-streaming` | `--stt-no-streaming` | `QUICKWAH_STT_STREAMING` | `true` | Disable live-streaming (`false` via env) |
| `--reuse-encoder-on-silence` | `--stt-reuse-encoder-on-silence` | `QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE` | `false` | Skip final encoder pass on `audio-stop` when trailing audio is silence |

### Conversation Agent (`quickwah-agent` / `quickwah`)

| `quickwah-agent` Flag | `quickwah` Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- | --- |
| `--bind` | `--agent-bind` | `QUICKWAH_AGENT_BIND` | `0.0.0.0:8080` | HTTP `/v1/chat/completions` bind address |
| `--model-path` | `--agent-model-path` | `QUICKWAH_AGENT_MODEL_PATH` | `/models/needle3.cact` | Path to `needle3.cact` |
| `--depth` | `--agent-depth` | `QUICKWAH_AGENT_DEPTH` | `20` | Active Needle 3 ladder depth (`2..=20`) |
| `--max-concurrent` | `--agent-max-concurrent` | `QUICKWAH_AGENT_MAX_CONCURRENT` | `1` | Max concurrent inference requests |
| `--act-threshold` | `--agent-act-threshold` | `QUICKWAH_AGENT_ACT_THRESHOLD` | `0.0` | Confidence threshold to auto-execute (`0.0` = disabled) |
| `--confirm-threshold` | `--agent-confirm-threshold` | `QUICKWAH_AGENT_CONFIRM_THRESHOLD` | `0.0` | Confidence threshold to ask confirmation (`0.0` = disabled) |
| `--max-tools` | `--agent-max-tools` | `QUICKWAH_AGENT_MAX_TOOLS` | `6` | Max active tools after shortlisting (`1..=24`) |
| `--prefix-cache-capacity` | `--agent-prefix-cache-capacity` | `QUICKWAH_AGENT_PREFIX_CACHE_CAPACITY` | `4` | Cached prefilled tool prefixes in KV cache |
| `--max-think-tokens` | `--agent-max-think-tokens` | `QUICKWAH_AGENT_MAX_THINK_TOKENS` | *(unlimited)* | Cap on `<think>` tokens (`0` = immediate tool call) |
| `--api-key` | `--agent-api-key` | `QUICKWAH_AGENT_API_KEY` | *(none)* | Optional Bearer token required on `/v1/*` (never logged) |

### Text-to-Speech (`quickwah-tts` / `quickwah`)

| `quickwah-tts` Flag | `quickwah` Flag | Environment Variable | Default | Description |
| --- | --- | --- | --- | --- |
| `--uri` | `--tts-uri` | `QUICKWAH_TTS_URI` | `tcp://0.0.0.0:10200` | Wyoming TTS bind URI |
| `--model-dir` | `--tts-model-dir` | `QUICKWAH_TTS_MODEL_DIR` | `/models/kitten-tts` | Directory with KittenTTS 2 model files |
| `--voice` | `--tts-voice` | `QUICKWAH_TTS_VOICE` | *(model default)* | Default voice key or name |
| `--speed` | `--tts-speed` | `QUICKWAH_TTS_SPEED` | `1.0` | Default speech speed multiplier (`> 0.0`) |
| `--chunk-samples` | `--tts-chunk-samples` | `QUICKWAH_TTS_CHUNK_SAMPLES` | `2400` | Mono PCM samples per streamed chunk (`2400` = 100 ms @ 24 kHz) |
| `--max-concurrent` | `--tts-max-concurrent` | `QUICKWAH_TTS_MAX_CONCURRENT` | `2` | Max concurrent synthesis requests |

## Home Assistant Entity Sync & Keyword Biasing

Setting `QUICKWAH_HA_URL` and `QUICKWAH_HA_TOKEN` opens one Home Assistant WebSocket connection (shared across STT and Agent in `quickwah`) to sync your exposed devices, areas, and floors:

- **STT:** Biases Whistle's beam search toward your custom room and device names (plus any `QUICKWAH_STT_EXTRA_KEYWORDS`).
- **Agent:** Shortlists relevant tools and strips hallucinated areas/entities before tool execution.

## Tuning Tips

- **Force your language (`QUICKWAH_STT_LANGUAGE=en`):** Skips language detection on every command.
- **Keep `QUICKWAH_AGENT_DEPTH=20` for best tool accuracy:** Lowering to `12` cuts agent latency ~30%, but `20` gives full Needle 3 reasoning capacity and still runs in ~0.5–0.65s warm on a Celeron J4125.
- **Trailing VAD silence (`QUICKWAH_STT_REUSE_ENCODER_ON_SILENCE=true`):** Skips re-running the encoder on `audio-stop` when your voice satellite appends ~1s of trailing silence.
- **Low-power CPUs:** Leave `QUICKWAH_STT_MAX_CONCURRENT=1` and `QUICKWAH_AGENT_MAX_CONCURRENT=1` so overlapping requests queue instead of thrashing CPU caches.
- **Think-token cap (`QUICKWAH_AGENT_MAX_THINK_TOKENS=0`):** Skips `<think>` tokens for faster responses if you're using reduced depths—see [Benchmarks](benchmarks.md#think-token-budget-sweep-max_think_tokens).
