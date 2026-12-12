"""Native Quickwah Conversation Agent entity backed by quickwah-agent HTTP API."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncGenerator, Callable, Sequence
from typing import Any, Literal

import aiohttp
from homeassistant.components import conversation
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import (
    CONF_API_KEY,
    CONF_LLM_HASS_API,
    CONF_MODEL,
    CONF_URL,
    MATCH_ALL,
)
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import llm
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.json import json_dumps
from probatio import to_openapi

from .const import (
    AGENT_REQUEST_TIMEOUT_SECONDS,
    DEFAULT_MODEL,
    DEFAULT_PROMPT,
    DOMAIN,
    MAX_TOOL_ITERATIONS,
)

_LOGGER = logging.getLogger(__name__)

_UNSUPPORTED_OPENAPI_TOP_KEYS = frozenset({"oneOf", "anyOf", "allOf", "enum", "not"})


def normalize_agent_base_url(url: str) -> str:
    """Normalize an agent base URL so `/v1/chat/completions` can be appended cleanly."""
    cleaned = url.strip().rstrip("/")
    if cleaned.endswith("/v1/chat/completions"):
        cleaned = cleaned[: -len("/v1/chat/completions")]
    elif cleaned.endswith("/v1"):
        cleaned = cleaned[: -len("/v1")]
    return cleaned.rstrip("/")


def _format_tool(
    tool: llm.Tool,
    custom_serializer: Callable[[Any], Any] | None,
) -> dict[str, Any]:
    """Convert a Home Assistant llm.Tool into an OpenAI function tool schema."""
    schema = to_openapi(
        tool.parameters,
        custom_serializer=custom_serializer,
        openapi_version="3.1.0",
    )
    filtered_schema = {k: v for k, v in schema.items() if k not in _UNSUPPORTED_OPENAPI_TOP_KEYS}
    raw_props = filtered_schema.get("properties")
    param_info = getattr(tool, "parameter_info", None)
    if isinstance(raw_props, dict) and isinstance(param_info, dict):
        props = dict(raw_props)
        for prop_name, info in param_info.items():
            if prop_name in props and isinstance(props[prop_name], dict) and isinstance(info, dict):
                merged_prop = dict(props[prop_name])
                for meta_key in ("description", "default", "minimum", "maximum"):
                    if meta_key in info and meta_key not in merged_prop:
                        merged_prop[meta_key] = info[meta_key]
                props[prop_name] = merged_prop
        filtered_schema["properties"] = props

    fn: dict[str, Any] = {
        "name": tool.name,
        "parameters": filtered_schema,
    }
    if tool.description:
        fn["description"] = tool.description
    triggers = getattr(tool, "triggers", None)
    if isinstance(triggers, Sequence) and not isinstance(triggers, (str, bytes)):
        trigger_list = [t for t in triggers if isinstance(t, str) and t]
        if trigger_list:
            fn["triggers"] = trigger_list
    return {"type": "function", "function": fn}


def _convert_content_to_chat_message(
    content: conversation.Content,
) -> dict[str, Any] | None:
    """Convert a Home Assistant ChatLog Content entry to OpenAI chat message JSON."""
    if isinstance(content, conversation.ToolResultContent):
        return {
            "role": "tool",
            "tool_call_id": content.tool_call_id,
            "content": json_dumps({"data": content.result.data, "error": content.result.error}),
        }

    role = getattr(content, "role", None)
    text = getattr(content, "content", None)

    if role == "system" and text:
        return {"role": "system", "content": text}

    if role == "user" and text:
        return {"role": "user", "content": text}

    if role == "assistant":
        msg: dict[str, Any] = {"role": "assistant", "content": text}
        if isinstance(content, conversation.AssistantContent) and content.tool_calls:
            msg["tool_calls"] = [
                {
                    "type": "function",
                    "id": tc.id,
                    "function": {
                        "name": tc.tool_name,
                        "arguments": json_dumps(tc.tool_args),
                    },
                }
                for tc in content.tool_calls
            ]
        return msg

    return None


def _decode_tool_arguments(arguments: Any) -> dict[str, Any]:
    """Decode tool call arguments JSON string into a dict."""
    if isinstance(arguments, dict):
        return arguments
    if not isinstance(arguments, str) or not arguments.strip():
        return {}
    try:
        parsed = json.loads(arguments)
    except json.JSONDecodeError as err:
        raise HomeAssistantError(
            f"Unexpected tool argument response from quickwah-agent: {err}"
        ) from err
    if not isinstance(parsed, dict):
        raise HomeAssistantError("Expected JSON object for tool arguments")
    return parsed


async def _transform_response(
    message: dict[str, Any],
) -> AsyncGenerator[dict[str, Any]]:
    """Transform an OpenAI chat completion message dict into a ChatLog delta."""
    data: dict[str, Any] = {
        "role": message.get("role", "assistant"),
        "content": message.get("content"),
    }
    raw_calls = message.get("tool_calls") or []
    if raw_calls:
        tool_inputs: list[llm.ToolInput] = []
        for idx, tc in enumerate(raw_calls):
            if tc.get("type", "function") != "function":
                continue
            fn = tc.get("function") or {}
            name = fn.get("name")
            if not name:
                continue
            tool_inputs.append(
                llm.ToolInput(
                    id=str(tc.get("id") or f"call_{idx}"),
                    tool_name=str(name),
                    tool_args=_decode_tool_arguments(fn.get("arguments", "{}")),
                )
            )
        if tool_inputs:
            data["tool_calls"] = tool_inputs
    yield data


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Quickwah conversation entity when an agent URL is configured."""
    merged = {**config_entry.data, **config_entry.options}
    agent_url = str(merged.get(CONF_URL) or "").strip()
    if not agent_url:
        return
    async_add_entities([QuickwahConversationEntity(config_entry)])


class QuickwahConversationEntity(conversation.ConversationEntity):
    """Native Home Assistant conversation agent powered by quickwah-agent."""

    _attr_has_entity_name = False
    _attr_name = DEFAULT_MODEL

    def __init__(self, entry: ConfigEntry) -> None:
        """Initialize the Quickwah conversation agent entity."""
        self.entry = entry
        merged = {**entry.data, **entry.options}
        llm_apis = merged.get(CONF_LLM_HASS_API, [DOMAIN])

        self._attr_unique_id = f"{entry.entry_id}_conversation"
        if llm_apis:
            self._attr_supported_features = conversation.ConversationEntityFeature.CONTROL

    @property
    def supported_languages(self) -> list[str] | Literal["*"]:
        """Return supported languages."""
        return MATCH_ALL

    def _effective_config(self) -> dict[str, Any]:
        return {**self.entry.data, **self.entry.options}

    async def _async_handle_message(
        self,
        user_input: conversation.ConversationInput,
        chat_log: conversation.ChatLog,
    ) -> conversation.ConversationResult:
        """Process a conversation turn via quickwah-agent."""
        cfg = self._effective_config()
        llm_hass_api = cfg.get(CONF_LLM_HASS_API, [DOMAIN]) or None

        try:
            await chat_log.async_provide_llm_data(
                user_input.as_llm_context(DOMAIN),
                llm_hass_api,
                DEFAULT_PROMPT or None,
                user_input.extra_system_prompt,
            )
        except conversation.ConverseError as err:
            return err.as_conversation_result()

        await self._async_handle_chat_log(chat_log, cfg)
        return conversation.async_get_result_from_chat_log(user_input, chat_log)

    async def _async_handle_chat_log(
        self,
        chat_log: conversation.ChatLog,
        cfg: dict[str, Any],
    ) -> None:
        """Send chat messages and tool schemas to quickwah-agent and execute tool loop."""
        base_url = normalize_agent_base_url(str(cfg.get(CONF_URL) or ""))
        if not base_url:
            raise HomeAssistantError("Quickwah agent URL is not configured")

        endpoint = f"{base_url}/v1/chat/completions"
        model = str(cfg.get(CONF_MODEL) or DEFAULT_MODEL)
        api_key = str(cfg.get(CONF_API_KEY) or "").strip()

        headers: dict[str, str] = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        payload: dict[str, Any] = {
            "model": model,
            "user": chat_log.conversation_id,
            "messages": [
                m
                for content in chat_log.content
                if (m := _convert_content_to_chat_message(content)) is not None
            ],
        }

        if chat_log.llm_api:
            tools = [
                _format_tool(tool, chat_log.llm_api.custom_serializer)
                for tool in chat_log.llm_api.tools
            ]
            if tools:
                payload["tools"] = tools

        session = async_get_clientsession(self.hass)
        timeout = aiohttp.ClientTimeout(total=AGENT_REQUEST_TIMEOUT_SECONDS)

        for _iteration in range(MAX_TOOL_ITERATIONS):
            try:
                async with session.post(
                    endpoint,
                    json=payload,
                    headers=headers,
                    timeout=timeout,
                ) as resp:
                    if resp.status in (401, 403):
                        raise HomeAssistantError(
                            "Authentication failed when calling quickwah-agent"
                        )
                    if resp.status >= 400:
                        detail = (await resp.text())[:200]
                        raise HomeAssistantError(
                            f"quickwah-agent returned HTTP {resp.status}: {detail}"
                        )
                    result = await resp.json()
            except HomeAssistantError:
                raise
            except (aiohttp.ClientError, TimeoutError) as err:
                _LOGGER.error("Error talking to quickwah-agent at %s: %s", base_url, err)
                raise HomeAssistantError("Error communicating with quickwah-agent") from err

            choices = result.get("choices") or []
            if not choices:
                raise HomeAssistantError("quickwah-agent returned empty choices")

            result_message = choices[0].get("message") or {}

            new_messages = [
                msg
                async for content in chat_log.async_add_delta_content_stream(
                    self.entity_id, _transform_response(result_message)
                )
                if (msg := _convert_content_to_chat_message(content)) is not None
            ]
            payload["messages"].extend(new_messages)

            if not chat_log.unresponded_tool_results:
                break
        else:
            _LOGGER.warning(
                "Stopped after %s tool iterations with unresolved tool calls",
                MAX_TOOL_ITERATIONS,
            )
