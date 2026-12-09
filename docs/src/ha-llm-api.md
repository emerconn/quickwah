# Home Assistant Integration (`custom_components/quickwah`)

`custom_components/quickwah` is an optional Home Assistant custom integration (zero extra PyPI dependencies) that wires Quickwah into Home Assistant end-to-end:

- **Compact `Quickwah` [`llm.API`](https://contributors.home-assistant.io/core/internals/llm-api/):** Replaces Home Assistant's 20–24+ cloud-oriented `Assist` tools with a tight, grammar-enforced tool set (~300–370 prompt tokens, 100% KV prefix-cache hit rate, ~460–650 ms warm turns at `depth=20` on a Celeron J4125).
- **Native Conversation Agent (`quickwah-agent`):** Talks directly to `quickwah-agent`'s `/v1/chat/completions` endpoint with the `Quickwah` LLM API pre-wired—no LiteLLM or OpenAI integration needed.
- **Guided 3-Step Setup Wizard:** Connects Quickwah Agent, auto-registers HA's built-in **Wyoming** integrations for `quickwah-stt` and `quickwah-tts`, and creates or updates your **Assist voice pipeline**.
- **Per-Service Version & Update Tracking:** Separate service rows under **Settings → Devices & services → Quickwah** (`Integration`, `Agent`, `STT`, `TTS`), plus one-click integration updates directly from Home Assistant Settings.

## Tools (`Quickwah` LLM API)

Tools are built dynamically per turn from your exposed Assist entities (`async_should_expose`) and the voice satellite's room (`LLMContext.device_id`):

| Tool | Registered When | Parameters | Notes |
| --- | --- | --- | --- |
| `set_lights` | Exposed `light.*` exist | `action?` (`on`/`off`), `area?`, `brightness?` (0–100), `color?` | Alphabetical `action` → `area` → `brightness` → `color` ordering keeps Needle 3's GBNF decoder from hallucinating colors on on/off or dimming commands; `area` defaults to satellite room or `"all"`. |
| `set_thermostat` | Exposed `climate.*` exist | `area?`, `mode?`, `temperature?` | Handles both `climate.set_hvac_mode` (live `hvac_modes` enum) and `climate.set_temperature`. |
| `set_switch` | Exposed `switch.*` / `fan.*` exist | `target`, `state` (`on`/`off`) | Controls switches and fans. |
| `set_cover` | Exposed `cover.*` exist | `target`, `action` (`open`/`close`/`stop`) | Controls blinds, shades, and garage doors. |
| `select_option` | Exposed `select.*` / `input_select.*` exist | `target?`, `option` | Controls dropdown helpers using their live `options` list as an enum. |
| `get_state` | Exposed entities exist | `target` | Prioritizes `climate` entities and areas; summarizes area lights and formats HVAC modes cleanly. |

All enums are capped at `12` items (`MAX_ENUM_ITEMS`) so `quickwah-agent` preserves them for Needle 3's GBNF grammar decoder, and every tool returns `llm.ToolResult` with a pre-formatted `speech` string for instant 0 ms spoken confirmations.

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
