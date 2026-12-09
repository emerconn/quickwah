"""Config flow and options flow for the Quickwah integration."""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import urlparse

import aiohttp
import probatio

from homeassistant.config_entries import (
    SOURCE_USER,
    ConfigEntry,
    ConfigFlow,
    ConfigFlowResult,
    OptionsFlowWithReload,
)
from homeassistant.const import (
    CONF_API_KEY,
    CONF_HOST,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_PORT,
    CONF_PROMPT,
    CONF_URL,
)
from homeassistant.core import HomeAssistant, callback
from homeassistant.data_entry_flow import FlowResultType
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.selector import (
    SelectOptionDict,
    SelectSelector,
    SelectSelectorConfig,
    SelectSelectorMode,
    TemplateSelector,
)

from .const import (
    AGENT_PROBE_TIMEOUT_SECONDS,
    CONF_LANGUAGE,
    CONF_PENDING_PIPELINE,
    CONF_PIPELINE_ACTION,
    CONF_PIPELINE_NAME,
    CONF_PREFER_LOCAL_INTENTS,
    CONF_SET_PREFERRED,
    CONF_SETUP_PIPELINE,
    CONF_SETUP_WYOMING,
    CONF_STT_ENGINE,
    CONF_STT_HOST,
    CONF_STT_PORT,
    CONF_TARGET_PIPELINE,
    CONF_TTS_ENGINE,
    CONF_TTS_HOST,
    CONF_TTS_PORT,
    CONF_TTS_VOICE,
    DEFAULT_AGENT_URL,
    DEFAULT_LANGUAGE,
    DEFAULT_MODEL,
    DEFAULT_PIPELINE_NAME,
    DEFAULT_PROMPT,
    DEFAULT_STT_PORT,
    DEFAULT_TTS_PORT,
    DOMAIN,
    PIPELINE_ACTION_CREATE,
    PIPELINE_ACTION_SKIP,
    PIPELINE_ACTION_UPDATE,
)
from .conversation import normalize_agent_base_url
from .pipeline import (
    list_existing_pipelines,
    list_stt_entities,
    list_tts_entities,
    list_tts_voices,
    pick_preferred_entity,
)

_LOGGER = logging.getLogger(__name__)


def _extract_host(url: str) -> str:
    """Extract hostname from an HTTP URL, defaulting to 127.0.0.1."""
    if not url:
        return "127.0.0.1"
    parsed = urlparse(url)
    return parsed.hostname or "127.0.0.1"


async def _async_validate_agent(
    hass: HomeAssistant,
    base_url: str,
    api_key: str,
) -> dict[str, str]:
    """Validate quickwah-agent reachability and optional Bearer API key."""
    headers: dict[str, str] = {}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    session = async_get_clientsession(hass)
    timeout = aiohttp.ClientTimeout(total=AGENT_PROBE_TIMEOUT_SECONDS)

    try:
        async with session.get(
            f"{base_url}/v1/models",
            headers=headers,
            timeout=timeout,
        ) as resp:
            if resp.status in (401, 403):
                return {"base": "invalid_auth"}
            if resp.status >= 400:
                return {"base": "cannot_connect"}
    except (aiohttp.ClientError, TimeoutError):
        return {"base": "cannot_connect"}
    except Exception:
        _LOGGER.exception("Unexpected error probing quickwah-agent at %s", base_url)
        return {"base": "unknown"}

    return {}


async def _async_ensure_wyoming_entry(
    hass: HomeAssistant,
    host: str,
    port: int,
) -> tuple[bool, str | None]:
    """Ensure a built-in HA Wyoming config entry exists for (host, port).

    Returns (created_new, error_key). Reuses an existing Wyoming entry if one
    already matches (host, port) rather than creating a duplicate.
    """
    for existing in hass.config_entries.async_entries("wyoming"):
        if (
            existing.data.get(CONF_HOST) == host
            and int(existing.data.get(CONF_PORT) or 0) == port
        ):
            return False, None

    try:
        result = await hass.config_entries.flow.async_init(
            "wyoming",
            context={"source": SOURCE_USER},
            data={CONF_HOST: host, CONF_PORT: port},
        )
    except Exception:
        _LOGGER.exception("Failed to initialize Wyoming config flow for %s:%s", host, port)
        return False, "cannot_connect"

    res_type = result.get("type")
    if res_type in (FlowResultType.CREATE_ENTRY, "create_entry"):
        return True, None

    flow_id = result.get("flow_id")
    if flow_id:
        try:
            hass.config_entries.flow.async_abort(flow_id)
        except Exception:
            pass
    return False, "cannot_connect"


class QuickwahConfigFlow(ConfigFlow, domain=DOMAIN):
    """Handle the Quickwah config flow (Agent + LLM API + optional Wyoming & Pipeline)."""

    VERSION = 1

    def __init__(self) -> None:
        """Initialize flow state across multi-step setup."""
        super().__init__()
        self._data: dict[str, Any] = {}
        self._setup_wyoming: bool = False
        self._setup_pipeline: bool = False

    @staticmethod
    @callback
    def async_get_options_flow(config_entry: ConfigEntry) -> QuickwahOptionsFlow:
        """Return the options flow handler."""
        return QuickwahOptionsFlow()

    def _create_final_entry(self) -> ConfigFlowResult:
        return self.async_create_entry(title="Quickwah", data=self._data)

    async def async_step_user(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 1: configure quickwah-agent connection (or leave URL blank for LLM API only)."""
        await self.async_set_unique_id(DOMAIN)
        self._abort_if_unique_id_configured()

        errors: dict[str, str] = {}

        if user_input is not None:
            raw_url = str(user_input.get(CONF_URL) or "").strip()
            api_key = str(user_input.get(CONF_API_KEY) or "").strip()
            model = str(user_input.get(CONF_MODEL) or DEFAULT_MODEL).strip() or DEFAULT_MODEL

            if raw_url:
                base_url = normalize_agent_base_url(raw_url)
                errors = await _async_validate_agent(self.hass, base_url, api_key)
                if not errors:
                    self._data = {
                        CONF_URL: base_url,
                        CONF_MODEL: model,
                        CONF_PROMPT: DEFAULT_PROMPT,
                        CONF_LLM_HASS_API: [DOMAIN],
                    }
                    if api_key:
                        self._data[CONF_API_KEY] = api_key
            else:
                self._data = {}

            if not errors:
                self._setup_wyoming = bool(user_input.get(CONF_SETUP_WYOMING, False))
                self._setup_pipeline = bool(user_input.get(CONF_SETUP_PIPELINE, False))
                if self._setup_wyoming:
                    return await self.async_step_wyoming()
                if self._setup_pipeline:
                    return await self.async_step_pipeline()
                return self._create_final_entry()

        suggested_url = (
            user_input.get(CONF_URL, DEFAULT_AGENT_URL)
            if user_input is not None
            else DEFAULT_AGENT_URL
        )
        suggested_model = (
            user_input.get(CONF_MODEL, DEFAULT_MODEL)
            if user_input is not None
            else DEFAULT_MODEL
        )
        schema = probatio.Schema(
            {
                probatio.Optional(CONF_URL, default=suggested_url): str,
                probatio.Optional(probatio.Secret(CONF_API_KEY)): str,
                probatio.Optional(CONF_MODEL, default=suggested_model): str,
                probatio.Optional(CONF_SETUP_WYOMING, default=True): bool,
                probatio.Optional(CONF_SETUP_PIPELINE, default=True): bool,
            }
        )
        return self.async_show_form(step_id="user", data_schema=schema, errors=errors)

    async def async_step_wyoming(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 2 (optional): auto-register HA's built-in Wyoming entries for STT & TTS."""
        default_host = _extract_host(str(self._data.get(CONF_URL) or ""))
        errors: dict[str, str] = {}

        if user_input is not None:
            stt_host = str(user_input.get(CONF_STT_HOST) or "").strip()
            stt_port = int(user_input.get(CONF_STT_PORT) or 0)
            tts_host = str(user_input.get(CONF_TTS_HOST) or "").strip()
            tts_port = int(user_input.get(CONF_TTS_PORT) or 0)

            created_any = False

            if stt_host and stt_port > 0:
                created, err = await _async_ensure_wyoming_entry(
                    self.hass, stt_host, stt_port
                )
                created_any = created_any or created
                if err:
                    errors[CONF_STT_PORT] = "wyoming_stt_cannot_connect"

            if tts_host and tts_port > 0:
                created, err = await _async_ensure_wyoming_entry(
                    self.hass, tts_host, tts_port
                )
                created_any = created_any or created
                if err:
                    errors[CONF_TTS_PORT] = "wyoming_tts_cannot_connect"

            if not errors:
                if created_any and hasattr(self.hass, "async_block_till_done"):
                    await self.hass.async_block_till_done()
                if self._setup_pipeline:
                    return await self.async_step_pipeline()
                return self._create_final_entry()

        schema = probatio.Schema(
            {
                probatio.Optional(
                    CONF_STT_HOST,
                    default=(user_input or {}).get(CONF_STT_HOST, default_host),
                ): str,
                probatio.Optional(
                    CONF_STT_PORT,
                    default=(user_input or {}).get(CONF_STT_PORT, DEFAULT_STT_PORT),
                ): int,
                probatio.Optional(
                    CONF_TTS_HOST,
                    default=(user_input or {}).get(CONF_TTS_HOST, default_host),
                ): str,
                probatio.Optional(
                    CONF_TTS_PORT,
                    default=(user_input or {}).get(CONF_TTS_PORT, DEFAULT_TTS_PORT),
                ): int,
            }
        )
        return self.async_show_form(step_id="wyoming", data_schema=schema, errors=errors)

    async def async_step_pipeline(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Step 3 (optional): configure an Assist Pipeline wired to Quickwah."""
        if user_input is not None:
            action = str(user_input.get(CONF_PIPELINE_ACTION) or PIPELINE_ACTION_SKIP)
            if action != PIPELINE_ACTION_SKIP:
                self._data[CONF_PENDING_PIPELINE] = {
                    CONF_PIPELINE_ACTION: action,
                    CONF_PIPELINE_NAME: str(
                        user_input.get(CONF_PIPELINE_NAME) or DEFAULT_PIPELINE_NAME
                    ).strip(),
                    CONF_TARGET_PIPELINE: user_input.get(CONF_TARGET_PIPELINE) or None,
                    CONF_LANGUAGE: str(
                        user_input.get(CONF_LANGUAGE) or DEFAULT_LANGUAGE
                    ).strip(),
                    CONF_STT_ENGINE: user_input.get(CONF_STT_ENGINE) or None,
                    CONF_TTS_ENGINE: user_input.get(CONF_TTS_ENGINE) or None,
                    CONF_TTS_VOICE: (str(user_input.get(CONF_TTS_VOICE) or "").strip() or None),
                    CONF_PREFER_LOCAL_INTENTS: bool(
                        user_input.get(CONF_PREFER_LOCAL_INTENTS, False)
                    ),
                    CONF_SET_PREFERRED: bool(user_input.get(CONF_SET_PREFERRED, True)),
                }
            return self._create_final_entry()

        existing_pipelines = list_existing_pipelines(self.hass)
        stt_entities = list_stt_entities(self.hass)
        tts_entities = list_tts_entities(self.hass)

        default_stt = pick_preferred_entity(stt_entities, ("quickwah", "whistle")) or ""
        default_tts = pick_preferred_entity(tts_entities, ("quickwah",)) or ""
        tts_voices = list_tts_voices(self.hass, default_tts or None, DEFAULT_LANGUAGE)
        default_voice = ""
        for vid, vname in tts_voices:
            if "eleanor" in vid.lower() or "eleanor" in vname.lower():
                default_voice = vid
                break
        if not default_voice and tts_voices:
            default_voice = tts_voices[0][0]

        action_options: list[SelectOptionDict] = [
            SelectOptionDict(
                value=PIPELINE_ACTION_CREATE,
                label="Create a new Assist pipeline",
            ),
        ]
        if existing_pipelines:
            action_options.append(
                SelectOptionDict(
                    value=PIPELINE_ACTION_UPDATE,
                    label="Update an existing Assist pipeline",
                )
            )
        action_options.append(
            SelectOptionDict(
                value=PIPELINE_ACTION_SKIP,
                label="Do not modify Assist pipelines",
            )
        )

        schema_dict: dict[Any, Any] = {
            probatio.Required(
                CONF_PIPELINE_ACTION,
                default=PIPELINE_ACTION_CREATE,
            ): SelectSelector(
                SelectSelectorConfig(
                    options=action_options,
                    mode=SelectSelectorMode.DROPDOWN,
                )
            ),
            probatio.Optional(CONF_PIPELINE_NAME, default=DEFAULT_PIPELINE_NAME): str,
        }

        if existing_pipelines:
            schema_dict[
                probatio.Optional(
                    CONF_TARGET_PIPELINE,
                    default=existing_pipelines[0][0],
                )
            ] = SelectSelector(
                SelectSelectorConfig(
                    options=[
                        SelectOptionDict(value=pid, label=pname)
                        for pid, pname in existing_pipelines
                    ],
                    mode=SelectSelectorMode.DROPDOWN,
                )
            )

        schema_dict[probatio.Optional(CONF_LANGUAGE, default=DEFAULT_LANGUAGE)] = str

        stt_options = [SelectOptionDict(value="", label="None")] + [
            SelectOptionDict(value=eid, label=label) for eid, label in stt_entities
        ]
        schema_dict[probatio.Optional(CONF_STT_ENGINE, default=default_stt)] = SelectSelector(
            SelectSelectorConfig(
                options=stt_options,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )

        tts_options = [SelectOptionDict(value="", label="None")] + [
            SelectOptionDict(value=eid, label=label) for eid, label in tts_entities
        ]
        schema_dict[probatio.Optional(CONF_TTS_ENGINE, default=default_tts)] = SelectSelector(
            SelectSelectorConfig(
                options=tts_options,
                mode=SelectSelectorMode.DROPDOWN,
            )
        )

        if tts_voices:
            voice_options = [
                SelectOptionDict(
                    value=vid,
                    label=(
                        vname
                        if vid.lower() in vname.lower()
                        else f"{vid} — {vname}"
                    ),
                )
                for vid, vname in tts_voices
            ]
            schema_dict[probatio.Optional(CONF_TTS_VOICE, default=default_voice)] = (
                SelectSelector(
                    SelectSelectorConfig(
                        options=voice_options,
                        mode=SelectSelectorMode.DROPDOWN,
                        custom_value=True,
                    )
                )
            )
        else:
            schema_dict[probatio.Optional(CONF_TTS_VOICE, default=default_voice)] = str

        schema_dict[probatio.Optional(CONF_PREFER_LOCAL_INTENTS, default=False)] = bool
        schema_dict[probatio.Optional(CONF_SET_PREFERRED, default=True)] = bool

        return self.async_show_form(
            step_id="pipeline",
            data_schema=probatio.Schema(schema_dict),
        )


class QuickwahOptionsFlow(OptionsFlowWithReload):
    """Options flow for tuning Quickwah agent URL, model, prompt, and LLM APIs."""

    async def async_step_init(
        self, user_input: dict[str, Any] | None = None
    ) -> ConfigFlowResult:
        """Manage Quickwah conversation agent options."""
        current = {**self.config_entry.data, **self.config_entry.options}
        errors: dict[str, str] = {}

        if user_input is not None:
            raw_url = str(user_input.get(CONF_URL) or "").strip()
            api_key_input = user_input.get(CONF_API_KEY)
            api_key = (
                str(api_key_input).strip()
                if api_key_input is not None
                else str(current.get(CONF_API_KEY) or "").strip()
            )
            model = str(user_input.get(CONF_MODEL) or DEFAULT_MODEL).strip() or DEFAULT_MODEL
            prompt = str(user_input.get(CONF_PROMPT) or DEFAULT_PROMPT).strip() or DEFAULT_PROMPT
            llm_apis = user_input.get(CONF_LLM_HASS_API)
            if not isinstance(llm_apis, list):
                llm_apis = [DOMAIN]

            base_url = normalize_agent_base_url(raw_url) if raw_url else ""
            if base_url:
                errors = await _async_validate_agent(self.hass, base_url, api_key)

            if not errors:
                options: dict[str, Any] = {
                    CONF_URL: base_url,
                    CONF_MODEL: model,
                    CONF_PROMPT: prompt,
                    CONF_LLM_HASS_API: llm_apis,
                }
                if api_key:
                    options[CONF_API_KEY] = api_key
                return self.async_create_entry(data=options)

        api_options: list[SelectOptionDict] = []
        if hasattr(llm, "async_get_apis"):
            for api in llm.async_get_apis(self.hass):
                api_options.append(SelectOptionDict(value=api.id, label=api.name))
        if not any(opt["value"] == DOMAIN for opt in api_options):
            api_options.insert(0, SelectOptionDict(value=DOMAIN, label="Quickwah"))

        current_apis = current.get(CONF_LLM_HASS_API, [DOMAIN])
        if isinstance(current_apis, str):
            current_apis = [current_apis]

        schema = probatio.Schema(
            {
                probatio.Optional(
                    CONF_URL,
                    default=str(current.get(CONF_URL) or ""),
                ): str,
                probatio.Optional(probatio.Secret(CONF_API_KEY)): str,
                probatio.Optional(
                    CONF_MODEL,
                    default=str(current.get(CONF_MODEL) or DEFAULT_MODEL),
                ): str,
                probatio.Optional(
                    CONF_PROMPT,
                    default=str(current.get(CONF_PROMPT) or DEFAULT_PROMPT),
                ): TemplateSelector(),
                probatio.Optional(
                    CONF_LLM_HASS_API,
                    default=list(current_apis),
                ): SelectSelector(
                    SelectSelectorConfig(
                        options=api_options,
                        multiple=True,
                        mode=SelectSelectorMode.DROPDOWN,
                    )
                ),
            }
        )
        return self.async_show_form(step_id="init", data_schema=schema, errors=errors)
