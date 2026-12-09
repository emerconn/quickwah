# Home Assistant Integration (`custom_components/quickwah`)

`custom_components/quickwah` is an optional Home Assistant custom integration (Python, HACS-compatible, zero extra PyPI dependencies) that provides:

1. **Compact `Quickwah` [`llm.API`](https://contributors.home-assistant.io/core/internals/llm-api/)** — enum-constrained tools purpose-built for small local tool-calling models like **Cactus Needle 3**.
2. **Native Quickwah Conversation Agent (`conversation.quickwah_agent`)** — talks directly to `quickwah-agent`'s `/v1/chat/completions` endpoint with the compact system prompt and `Quickwah` LLM API pre-wired (no LiteLLM or separate OpenAI integration required).
3. **Update Detection (`update.quickwah_agent`)** — checks your running Quickwah server (`/healthz`) and installed integration version against the latest GitHub Release (every 6 hours, with ETag caching and full release notes) so updates surface directly in **Settings → Updates** and on the Quickwah device page.
4. **Guided Setup Wizard** — optionally auto-registers Home Assistant's built-in **Wyoming** integrations for `quickwah-stt` (`:10300`) and `quickwah-tts` (`:10200`) (reusing any existing entries), and creates or updates an **Assist voice pipeline** wired to Quickwah Agent, STT, TTS, and voice.

> **Why use the `Quickwah` LLM API instead of Home Assistant's built-in `Assist` LLM API?**
> Home Assistant's built-in `Assist` API was designed for large cloud LLMs: it exposes 20–24+ overlapping tools (`HassTurnOn`, `HassTurnOff`, `HassLightSet`, `HassSetVolume`, etc.) with 5 overlapping targeting slots (`name`, `area`, `floor`, `domain`, `device_class`), omits HVAC mode switching (`climate.set_hvac_mode`), and injects a large entity catalog.
>
> `custom_components/quickwah` replaces that with a compact, grammar-enforced tool set (~300–350 prompt tokens total, 100% KV prefix-cache hit rate, ~480–600 ms warm turns at `depth=20` on a Celeron J4125).

## Features & Tools

Tools are registered dynamically per turn based on the entities you expose to Assist (`async_should_expose`) and the voice satellite's area (`LLMContext.device_id`):

| Tool | Registered When | Parameters | Notes |
| --- | --- | --- | --- |
| `set_lights` | Exposed `light.*` exist | `action?` (`on`/`off`), `area?`, `brightness?` (0–100), `color?` | Uses `action` → `area` → `brightness` → `color` alphabetical ordering so Needle 3's GBNF decoder offers power and brightness before the 12-item `color` enum; `area` defaults to the satellite's room or `"all"`. |
| `set_thermostat` | Exposed `climate.*` exist | `area?`, `mode?`, `temperature?` | Supports both `climate.set_hvac_mode` (dynamically using the thermostat's actual `hvac_modes`) and `climate.set_temperature`. |
| `set_switch` | Exposed `switch.*` / `fan.*` exist | `target`, `state` (`on`/`off`) | Controls switches and fans. |
| `set_cover` | Exposed `cover.*` exist | `target`, `action` (`open`/`close`/`stop`) | Controls blinds, shades, and garage doors. |
| `select_option` | Exposed `select.*` / `input_select.*` exist | `target?`, `option` | Controls dropdown helpers (e.g. thermostat room sensor selectors) using their live `options` list as an enum. |
| `get_state` | Exposed entities exist | `target` | Prioritizes `climate` entities and areas (summarizing area lights cleanly and formatting `fan_only` / `heat_cool` without underscores). |

All enums are capped at `12` items (`MAX_ENUM_ITEMS`) so `quickwah-agent` preserves them for Needle 3's GBNF grammar decoder, and every tool returns `{"result": "...", "speech": {"plain": {"speech": "..."}}}` for instant 0 ms spoken confirmations.

## Installation

### Option 1: HACS (Custom Repository)
1. In Home Assistant, open **HACS → Integrations → ⋮ (top right) → Custom repositories**.
2. Add `https://github.com/emerconn/quickwah` as category **Integration** and install **Quickwah**.
3. Click the button below (or go to **Settings → Devices & services → Add integration → Quickwah**) to launch the Quickwah setup wizard:

[![Open your Home Assistant instance and start setting up a new integration.](https://my.home-assistant.io/badges/config_flow_start.svg)](https://my.home-assistant.io/redirect/config_flow_start/?domain=quickwah)

### Option 2: Manual Install
1. Copy [`custom_components/quickwah/`](https://github.com/emerconn/quickwah/tree/main/custom_components/quickwah) from a release tarball (or this repository) into `/config/custom_components/quickwah/` on your Home Assistant host.
2. Restart Home Assistant, then add **Quickwah** via **Settings → Devices & services → Add integration → Quickwah**.

## Setup Wizard & Options

When adding **Quickwah**, the 3-step Config Flow handles setup end-to-end:

1. **Quickwah Agent Connection:** Enter your `quickwah-agent` URL (e.g. `http://127.0.0.1:8080` or `http://127.0.0.1:10400`), optional API key, and model (`quickwah-agent`). *(Leave the URL blank if you only want to register the `Quickwah` `llm.API` for use with another conversation integration.)*
2. **Wyoming STT & TTS *(optional)*:** Automatically registers Home Assistant's built-in **Wyoming** integrations for `quickwah-stt` (`:10300`) and `quickwah-tts` (`:10200`) so HA Core continues to maintain STT/TTS. Existing Wyoming entries for the same host and port are reused automatically; set a port to `0` to skip.
3. **Assist Voice Pipeline *(optional)*:** Creates a new **Quickwah** Assist pipeline (or updates an existing pipeline) wired to `conversation.quickwah_agent`, your STT/TTS entities, voice, *"Prefer handling commands locally"*, and optional preferred-pipeline selection.

After setup, click **Configure** (gear icon) on the **Quickwah** integration anytime to adjust the Quickwah Agent URL, API key, model, or enabled LLM APIs.

*(Optional)* To control helpers such as `input_select.*` (which Home Assistant does not expose to Assist by default), go to **Settings → Voice assistants → Expose**, click **Expose entities**, and expose the helper. Keep `QUICKWAH_AGENT_DEPTH` at its default (`20`) for full Needle 3 reasoning capacity.

## Home Assistant Voice & AI Internals References

When extending `custom_components/quickwah` or `quickwah-agent`, follow Home Assistant's official Core contributor specifications:

- [LLM API (`homeassistant.helpers.llm`)](https://contributors.home-assistant.io/core/internals/llm-api/) — `llm.API`, `llm.APIInstance`, `llm.Tool`, `LLMContext`, `probatio` schemas, and `async_register_api`.
- [Conversation API](https://contributors.home-assistant.io/core/internals/conversation-api/) — Conversation agents, `ChatLog`, `ToolResultContent`, and agent registration.
- [Assist Pipelines](https://contributors.home-assistant.io/core/internals/assist-pipelines/) — End-to-end STT → Conversation → TTS pipeline execution and satellite context.
- [Built-in Intents](https://contributors.home-assistant.io/core/internals/built-in-intents/) — Standard Home Assistant intent names, slots, and response contracts.
- [Intents](https://contributors.home-assistant.io/core/internals/intents/) — Intent handling architecture, entity/area matching, and `hassil` sentence templates.
