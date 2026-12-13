# Home Assistant Integration (`custom_components/quickwah`)

`custom_components/quickwah` is an optional Home Assistant custom integration (zero extra PyPI dependencies) that wires Quickwah into Home Assistant end-to-end:

- **Compact `Quickwah` [`llm.API`](https://contributors.home-assistant.io/core/internals/llm-api/):** Replaces Home Assistant's 20–24+ cloud-oriented `Assist` tools with a tight, grammar-enforced tool set (~300–370 prompt tokens, 100% KV prefix-cache hit rate, ~460–650 ms warm turns at `depth=20` on a Celeron J4125).
- **Native Conversation Agent (`quickwah-agent`):** Talks directly to `quickwah-agent`'s `/v1/chat/completions` endpoint with the `Quickwah` LLM API pre-wired—no LiteLLM or OpenAI integration needed.
- **Guided 3-Step Setup Wizard:** Connects Quickwah Agent, auto-registers HA's built-in **Wyoming** integrations for `quickwah-stt` and `quickwah-tts`, and creates or updates your **Assist voice pipeline**.
- **Per-Service Version & Update Tracking:** Separate service rows under **Settings → Devices & services → Quickwah** (`Integration`, `Agent`, `STT`, `TTS`), plus one-click integration updates directly from Home Assistant Settings.

## Tools (`Quickwah` LLM API)

The `Quickwah` LLM API (`custom_components/quickwah/llm_api.py`) implements full **Cactus Smart Home sandbox parity**. Domain tools are registered **dynamically per turn** only when exposed Assist entities (`async_should_expose`) exist for that domain, using the voice satellite's room (`LLMContext.device_id`) as the default context:

| Tool | Registered When | Core Parameters | Notes |
| --- | --- | --- | --- |
| `set_lights` | Exposed `light.*` exist | `state` (`on`/`off`, required, default `"on"`), `area?`, `brightness?` (1–100), `color?` | Sets power, brightness, and spoken color presets (e.g., `"warm white"`). `area` is optional and defaults to the satellite room or `"all"`. |
| `adjust_lights` | Exposed `light.*` exist | `direction` (`dim`/`brighten`), `area?` | Relative brightness adjustments (steps ±35%) without requiring an absolute target level. |
| `set_thermostat` | Exposed `climate.*` exist | `temperature`, `mode?`, `area?` | Sets target temperature (`climate.set_temperature`) and optional HVAC mode; `area` defaults to the satellite room or active climate zone. |
| `set_thermostat_mode` | Exposed `climate.*` exist | `mode`, `area?` | Switches HVAC mode (`climate.set_hvac_mode`) using spoken space-separated enum values (e.g., `"fan only"`, `"heat cool"`). |
| `adjust_thermostat` | Exposed `climate.*` exist | `direction` (`warmer`/`cooler`), `degrees?` (1–10, default `2`), `area?` | Relative thermostat setpoint adjustments. |
| `set_switch` | Exposed `switch.*` / `fan.*` exist | `target`, `state` (`on`/`off`) | Controls exposed switches and fans. |
| `set_cover` | Exposed `cover.*` exist | `target`, `action` (`open`/`close`/`stop`) | Controls blinds, shades, and garage doors. |
| `set_lock` | Exposed `lock.*` exist | `state` (`lock`/`unlock`), `target` (required if >1 lock, optional with default if 1 lock) | Controls exposed smart locks. |
| `run_scene` | Exposed `scene.*` / `script.*` exist | `name` | Activates exposed Home Assistant scenes and scripts. |
| `control_media` | Exposed `media_player.*` exist | `action` (`pause`, `resume`, `stop`, `next`, `previous`, `louder`, `quieter`), `target?` | Controls playback and relative volume steps on exposed media players. |
| `control_vacuum` | Exposed `vacuum.*` exist | `action` (`start`, `stop`, `dock`), `target?` | Starts, stops, or docks exposed robot vacuums. |
| `select_option` / `set_<helper>` | Exposed `select.*` / `input_select.*` exist | `option`, `target?` | Controls exposed dropdown helpers using their live `options` list as an enum (registered as `select_option` or per-helper `set_<helper>`). |
| `get_state` | Exposed entities exist | `target` | Reads current entity or area state (prioritizing `climate` and area summaries) and formats spoken status cleanly. |

### Tool Design Principles (Needle 3 Parity)

- **Spoken space-separated enum values**: Enums use natural spoken phrases (`"warm white"`, `"fan only"`) instead of snake_case or internal HA slugs so Needle 3 maps voice transcripts directly to grammar-valid tokens.
- **Required core action arguments, optional `area`**: Every mutating tool requires its core action/value parameter while leaving `area` optional (defaulting to the satellite's room or `"all"`), preventing omitted actions and reducing unnecessary arguments.
- **Per-parameter descriptions**: Every parameter includes a concise `description` preserved in `<tools>[...]</tools>` for Needle 3's token-level grounding.
- **Single-clause `triggers`**: Tools attach compact single-clause regex `"triggers"` (stripped from `<tools>` by `needle-engine` so the KV cache stays intact) to narrow `ToolCallGrammar` and enforce `min_calls = 1` on matching non-negated utterances.
- **Facts-only `location:` prompt**: The `system` prompt passes only semicolon-separated `key: value` session facts (`date: YYYY-MM-DD Weekday HH:MM; location: <room>`) with zero prose instructions.
- **100% KV prefix caching (`DEFAULT_MAX_TOOLS = 16`)**: Keeping `DEFAULT_MAX_TOOLS = 16` accommodates the full dynamic Quickwah toolset without per-turn tool-list churn, preserving 100% `PrefixKvCache` hits across turns.
- **Capped enums & instant speech**: All enums are capped at `12` items (`MAX_ENUM_ITEMS`) so `quickwah-agent` preserves them for Needle 3's grammar decoder, and every tool returns `llm.ToolResult` with a pre-formatted `speech` string for instant 0 ms spoken confirmations.

## Services & Updates in Home Assistant

Under **Settings → Devices & services → Quickwah**, only the components you actually configure appear—each on its own row with its live version:

| Service Row | Category | Version Source | Installable in HA? |
| --- | --- | --- | :---: |
| **Integration** | Configuration | `manifest.json` | ✅ Yes (appears in top Settings banner) |
| **Agent** | Diagnostic | Live `GET /healthz` | ❌ Read-only (update Docker container) |
| **STT** | Diagnostic | Live Wyoming `describe` → `info` | ❌ Read-only (update Docker container) |
| **TTS** | Diagnostic | Live Wyoming `describe` → `info` | ❌ Read-only (update Docker container) |

All update entities share one coordinator polling GitHub Releases every 6 hours with ETag caching and full markdown release notes. Clicking **Install** on **Quickwah Integration** downloads only `quickwah-ha-integration.zip` (~80 KiB, with automatic fallback to the tag `.tar.gz`), validates `manifest.json`, safely swaps `/config/custom_components/quickwah/`, and opens a one-click **Restart Home Assistant** repair card.

## Installation & Setup

### Option 1: HACS
1. Open **HACS → Integrations → ⋮ → Custom repositories**, add `https://github.com/emerconn/quickwah` (**Integration**), and install **Quickwah**.
2. Restart Home Assistant and launch the setup wizard:

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=quickwah)

### Option 2: Manual Install
1. Download `quickwah-ha-integration.zip` from the [latest GitHub Release](https://github.com/emerconn/quickwah/releases/latest) and extract it into `/config/custom_components/quickwah/`.
2. Restart Home Assistant, then open **Settings → Devices & services → + Add integration → Quickwah**.

### Setup Wizard & Options
1. **Quickwah Agent:** Enter the agent URL (e.g. `http://127.0.0.1:8080`), optional API key, and model (`quickwah-agent`). Leave the URL blank to register only the `Quickwah` LLM API.
2. **Wyoming STT & TTS *(optional)*:** Registers HA's built-in Wyoming entries for `quickwah-stt` (`:10300`) and `quickwah-tts` (`:10200`), reusing any existing host/port match; set a port to `0` to skip.
3. **Assist Pipeline *(optional)*:** Creates or updates a pipeline wired to `quickwah-agent`, `quickwah-stt`, `quickwah-tts`, voice, and **Try hassil before Quickwah Agent (recommended to leave off)**.

Use **Configure** (gear icon) anytime to update the Agent URL, API key, model, or enabled LLM APIs. To control helpers like `input_select.*`, expose them under **Settings → Voice assistants → Expose**.

## Home Assistant Core Internals References

- [LLM API (`homeassistant.helpers.llm`)](https://contributors.home-assistant.io/core/internals/llm-api/)
- [Conversation API](https://contributors.home-assistant.io/core/internals/conversation-api/)
- [Assist Pipelines](https://contributors.home-assistant.io/core/internals/assist-pipelines/)
- [Built-in Intents](https://contributors.home-assistant.io/core/internals/built-in-intents/) · [Intents](https://contributors.home-assistant.io/core/internals/intents/)
