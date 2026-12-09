"""Unit tests for the Quickwah Home Assistant custom integration."""

from __future__ import annotations

import asyncio
import enum
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENT_DIR = REPO_ROOT / "custom_components" / "quickwah"


class _FakeResponse:
    def __init__(
        self,
        status: int = 200,
        json_data: Any = None,
        text_data: str = "",
        headers: dict[str, str] | None = None,
    ) -> None:
        self.status = status
        self._json_data = json_data if json_data is not None else {}
        self._text_data = text_data
        self.headers = headers or {}

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def json(self) -> Any:
        return self._json_data

    async def text(self) -> str:
        return self._text_data


class _FakeSession:
    def __init__(self) -> None:
        self.get_responses: list[Any] = []
        self.post_responses: list[Any] = []
        self.get_calls: list[dict[str, Any]] = []
        self.post_calls: list[dict[str, Any]] = []

    def get(self, url: str, **kwargs: Any) -> Any:
        self.get_calls.append({"url": url, **kwargs})
        resp = self.get_responses.pop(0) if self.get_responses else _FakeResponse(200, {"data": []})
        if isinstance(resp, Exception):
            raise resp
        return resp

    def post(self, url: str, **kwargs: Any) -> Any:
        self.post_calls.append({"url": url, **kwargs})
        resp = self.post_responses.pop(0) if self.post_responses else _FakeResponse(200, {})
        if isinstance(resp, Exception):
            raise resp
        return resp


def _install_ha_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install lightweight Home Assistant, aiohttp, and probatio stubs for unit tests."""
    registered_apis: list[Any] = []
    unregistered_apis: list[Any] = []
    session = _FakeSession()

    class FakeClientError(Exception):
        pass

    class FakeClientTimeout:
        def __init__(self, total: float | None = None) -> None:
            self.total = total

    aiohttp_mod = types.ModuleType("aiohttp")
    aiohttp_mod.ClientError = FakeClientError  # type: ignore[attr-defined]
    aiohttp_mod.ClientTimeout = FakeClientTimeout  # type: ignore[attr-defined]

    class FakeHomeAssistantError(Exception):
        pass

    class FakeToolAnnotations:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs

    class FakeTool:
        name: str = ""
        title: str = ""
        integration: str = ""
        description: str = ""
        parameters: Any = None
        annotations: Any = None

    class FakeToolInput:
        def __init__(
            self, id: str = "", tool_name: str = "", tool_args: dict[str, Any] | None = None
        ) -> None:
            self.id = id
            self.tool_name = tool_name
            self.tool_args = tool_args or {}

    class FakeToolResult:
        def __init__(self, data: dict[str, Any], error: bool = False) -> None:
            self.data = data
            self.error = error

    class FakeAPI:
        def __init__(self, hass: Any, id: str, name: str) -> None:
            self.hass = hass
            self.id = id
            self.name = name

    class FakeAPIInstance:
        def __init__(self, **kwargs: Any) -> None:
            self.__dict__.update(kwargs)

    class FakeLLMContext:
        def __init__(self, assistant: str = "conversation", device_id: str | None = None) -> None:
            self.assistant = assistant
            self.device_id = device_id

    def fake_register_api(hass: Any, api: Any) -> Any:
        registered_apis.append(api)

        def _unreg() -> None:
            unregistered_apis.append(api)

        return _unreg

    def fake_get_apis(hass: Any) -> list[Any]:
        return list(registered_apis)

    class FakeAbortFlow(Exception):
        def __init__(self, reason: str) -> None:
            super().__init__(reason)
            self.reason = reason

    class FakeFlowResultType(enum.StrEnum):
        FORM = "form"
        CREATE_ENTRY = "create_entry"
        ABORT = "abort"

    class FakePlatform(enum.StrEnum):
        CONVERSATION = "conversation"
        UPDATE = "update"

    class FakeConfigFlow:
        VERSION = 1
        domain: str | None = None

        def __init_subclass__(cls, *, domain: str | None = None, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)
            cls.domain = domain

        def __init__(self) -> None:
            self._unique_id: str | None = None
            self._configured_ids: set[str] = set()
            self.hass: Any = None

        async def async_set_unique_id(self, unique_id: str) -> None:
            self._unique_id = unique_id

        def _abort_if_unique_id_configured(self) -> None:
            if self._unique_id in self._configured_ids:
                raise FakeAbortFlow("already_configured")

        def async_create_entry(
            self,
            *,
            title: str = "",
            data: dict[str, Any],
        ) -> dict[str, Any]:
            return {"type": "create_entry", "title": title, "data": data}

        def async_show_form(
            self,
            *,
            step_id: str,
            data_schema: Any = None,
            errors: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            res: dict[str, Any] = {"type": "form", "step_id": step_id}
            if data_schema is not None:
                res["data_schema"] = data_schema
            if errors:
                res["errors"] = errors
            return res

    class FakeOptionsFlowWithReload:
        automatic_reload = True

        def __init__(self) -> None:
            self.config_entry: Any = None
            self.hass: Any = None

        def async_create_entry(self, *, data: dict[str, Any]) -> dict[str, Any]:
            return {"type": "create_entry", "data": data}

        def async_show_form(
            self,
            *,
            step_id: str,
            data_schema: Any = None,
            errors: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            res: dict[str, Any] = {"type": "form", "step_id": step_id}
            if data_schema is not None:
                res["data_schema"] = data_schema
            if errors:
                res["errors"] = errors
            return res

    class FakeConversationEntityFeature(enum.IntFlag):
        CONTROL = 1

    class FakeConversationEntity:
        entity_id: str = "conversation.quickwah_agent"
        hass: Any = None

    class FakeAssistantContent:
        def __init__(self, content: str | None = None, tool_calls: list[Any] | None = None) -> None:
            self.role = "assistant"
            self.content = content
            self.tool_calls = tool_calls

    class FakeToolResultContent:
        def __init__(self, tool_call_id: str, data: Any, error: bool = False) -> None:
            self.role = "tool_result"
            self.tool_call_id = tool_call_id
            self.result = types.SimpleNamespace(data=data, error=error)

    class FakeConverseError(Exception):
        def as_conversation_result(self) -> dict[str, Any]:
            return {"error": str(self)}

    # probatio stub
    probatio_mod = types.ModuleType("probatio")
    probatio_mod.Schema = lambda d: d  # type: ignore[attr-defined]
    probatio_mod.Optional = lambda k, **kw: k  # type: ignore[attr-defined]
    probatio_mod.Required = lambda k, **kw: k  # type: ignore[attr-defined]
    probatio_mod.Secret = lambda k, **kw: k  # type: ignore[attr-defined]
    probatio_mod.In = lambda vals: list(vals)  # type: ignore[attr-defined]
    probatio_mod.All = lambda *args: args  # type: ignore[attr-defined]
    probatio_mod.Coerce = lambda t: t  # type: ignore[attr-defined]
    probatio_mod.Range = lambda **kw: kw  # type: ignore[attr-defined]
    probatio_mod.to_openapi = lambda params, **kw: {  # type: ignore[attr-defined]
        "type": "object",
        "properties": params if isinstance(params, dict) else {},
    }

    # homeassistant module hierarchy stubs
    ha_mod = types.ModuleType("homeassistant")
    ha_core = types.ModuleType("homeassistant.core")
    ha_core.HomeAssistant = object  # type: ignore[attr-defined]
    ha_core.callback = lambda fn: fn  # type: ignore[attr-defined]

    ha_const = types.ModuleType("homeassistant.const")
    ha_const.CONF_API_KEY = "api_key"  # type: ignore[attr-defined]
    ha_const.CONF_HOST = "host"  # type: ignore[attr-defined]
    ha_const.CONF_LLM_HASS_API = "llm_hass_api"  # type: ignore[attr-defined]
    ha_const.CONF_MODEL = "model"  # type: ignore[attr-defined]
    ha_const.CONF_PORT = "port"  # type: ignore[attr-defined]
    ha_const.CONF_PROMPT = "prompt"  # type: ignore[attr-defined]
    ha_const.CONF_URL = "url"  # type: ignore[attr-defined]
    ha_const.MATCH_ALL = "*"  # type: ignore[attr-defined]
    ha_const.Platform = FakePlatform  # type: ignore[attr-defined]

    ha_exceptions = types.ModuleType("homeassistant.exceptions")
    ha_exceptions.HomeAssistantError = FakeHomeAssistantError  # type: ignore[attr-defined]

    ha_data_entry_flow = types.ModuleType("homeassistant.data_entry_flow")
    ha_data_entry_flow.FlowResultType = FakeFlowResultType  # type: ignore[attr-defined]

    ha_config_entries = types.ModuleType("homeassistant.config_entries")
    ha_config_entries.SOURCE_USER = "user"  # type: ignore[attr-defined]
    ha_config_entries.ConfigEntry = object  # type: ignore[attr-defined]
    ha_config_entries.ConfigFlow = FakeConfigFlow  # type: ignore[attr-defined]
    ha_config_entries.ConfigFlowResult = dict  # type: ignore[attr-defined]
    ha_config_entries.OptionsFlowWithReload = FakeOptionsFlowWithReload  # type: ignore[attr-defined]

    ha_helpers = types.ModuleType("homeassistant.helpers")
    ha_llm = types.ModuleType("homeassistant.helpers.llm")
    ha_llm.API = FakeAPI  # type: ignore[attr-defined]
    ha_llm.APIInstance = FakeAPIInstance  # type: ignore[attr-defined]
    ha_llm.LLMContext = FakeLLMContext  # type: ignore[attr-defined]
    ha_llm.Tool = FakeTool  # type: ignore[attr-defined]
    ha_llm.ToolAnnotations = FakeToolAnnotations  # type: ignore[attr-defined]
    ha_llm.ToolInput = FakeToolInput  # type: ignore[attr-defined]
    ha_llm.ToolResult = FakeToolResult  # type: ignore[attr-defined]
    ha_llm.async_register_api = fake_register_api  # type: ignore[attr-defined]
    ha_llm.async_get_apis = fake_get_apis  # type: ignore[attr-defined]

    ha_aiohttp = types.ModuleType("homeassistant.helpers.aiohttp_client")
    ha_aiohttp.async_get_clientsession = lambda hass: session  # type: ignore[attr-defined]

    ha_entity_platform = types.ModuleType("homeassistant.helpers.entity_platform")
    ha_entity_platform.AddConfigEntryEntitiesCallback = object  # type: ignore[attr-defined]

    ha_json = types.ModuleType("homeassistant.helpers.json")
    ha_json.json_dumps = json.dumps  # type: ignore[attr-defined]

    ha_selector = types.ModuleType("homeassistant.helpers.selector")
    ha_selector.SelectOptionDict = dict  # type: ignore[attr-defined]
    ha_selector.SelectSelector = lambda cfg: cfg  # type: ignore[attr-defined]
    ha_selector.SelectSelectorConfig = lambda **kw: kw  # type: ignore[attr-defined]
    ha_selector.SelectSelectorMode = types.SimpleNamespace(DROPDOWN="dropdown")  # type: ignore[attr-defined]
    ha_selector.TemplateSelector = lambda: "template"  # type: ignore[attr-defined]

    ha_typing = types.ModuleType("homeassistant.helpers.typing")
    ha_typing.ConfigType = dict  # type: ignore[attr-defined]

    ha_cv = types.ModuleType("homeassistant.helpers.config_validation")
    ha_cv.empty_config_schema = lambda domain: {"empty_config_schema": domain}  # type: ignore[attr-defined]

    ha_ar = types.ModuleType("homeassistant.helpers.area_registry")
    ha_ar.AreaRegistry = object  # type: ignore[attr-defined]

    ha_dr = types.ModuleType("homeassistant.helpers.device_registry")
    ha_dr.DeviceRegistry = object  # type: ignore[attr-defined]
    ha_dr.DeviceEntryType = types.SimpleNamespace(SERVICE="service")  # type: ignore[attr-defined]
    ha_dr.DeviceInfo = lambda **kw: kw  # type: ignore[attr-defined]

    ha_er = types.ModuleType("homeassistant.helpers.entity_registry")
    ha_er.RegistryEntry = object  # type: ignore[attr-defined]
    ha_er.async_get = lambda hass: getattr(  # type: ignore[attr-defined]
        hass, "_entity_registry", types.SimpleNamespace(entities={})
    )
    ha_er.async_entries_for_config_entry = lambda reg, entry_id: [  # type: ignore[attr-defined]
        e for e in reg.entities.values() if getattr(e, "config_entry_id", None) == entry_id
    ]

    ha_helpers.llm = ha_llm  # type: ignore[attr-defined]
    ha_helpers.config_validation = ha_cv  # type: ignore[attr-defined]
    ha_helpers.area_registry = ha_ar  # type: ignore[attr-defined]
    ha_helpers.device_registry = ha_dr  # type: ignore[attr-defined]
    ha_helpers.entity_registry = ha_er  # type: ignore[attr-defined]

    ha_components = types.ModuleType("homeassistant.components")
    ha_comp_ha = types.ModuleType("homeassistant.components.homeassistant")
    ha_exposed = types.ModuleType("homeassistant.components.homeassistant.exposed_entities")
    ha_exposed.async_should_expose = lambda hass, assistant, entity_id: True  # type: ignore[attr-defined]

    ha_conversation = types.ModuleType("homeassistant.components.conversation")
    ha_conversation.ConversationEntity = FakeConversationEntity  # type: ignore[attr-defined]
    ha_conversation.ConversationEntityFeature = FakeConversationEntityFeature  # type: ignore[attr-defined]
    ha_conversation.ConversationInput = object  # type: ignore[attr-defined]
    ha_conversation.ConversationResult = dict  # type: ignore[attr-defined]
    ha_conversation.ChatLog = object  # type: ignore[attr-defined]
    ha_conversation.Content = object  # type: ignore[attr-defined]
    ha_conversation.AssistantContent = FakeAssistantContent  # type: ignore[attr-defined]
    ha_conversation.ToolResultContent = FakeToolResultContent  # type: ignore[attr-defined]
    ha_conversation.ConverseError = FakeConverseError  # type: ignore[attr-defined]
    ha_conversation.async_get_result_from_chat_log = lambda inp, log: {  # type: ignore[attr-defined]
        "content": log.content[-1].content if log.content else ""
    }

    updated_pipelines: list[dict[str, Any]] = []

    async def fake_update_pipeline(hass: Any, pipeline: Any, **kwargs: Any) -> None:
        updated_pipelines.append({"id": pipeline.id, **kwargs})

    ha_assist_pipeline = types.ModuleType("homeassistant.components.assist_pipeline")
    ha_assist_pipeline.async_get_pipelines = lambda hass: list(  # type: ignore[attr-defined]
        getattr(hass.data.get("assist_pipeline"), "pipelines", [])
    )
    ha_assist_pipeline.async_update_pipeline = fake_update_pipeline  # type: ignore[attr-defined]

    ha_assist_pipeline_const = types.ModuleType("homeassistant.components.assist_pipeline.const")
    ha_assist_pipeline_const.DOMAIN = "assist_pipeline"  # type: ignore[attr-defined]

    class FakeUpdateEntityFeature(enum.IntFlag):
        INSTALL = 1
        RELEASE_NOTES = 16

    class FakeUpdateEntity:
        pass

    class FakeDataUpdateCoordinator:
        def __class_getitem__(cls, item: Any) -> Any:
            return cls

        def __init__(self, hass: Any, logger: Any, **kwargs: Any) -> None:
            self.hass = hass
            self.logger = logger
            self.data: Any = None
            self.config_entry = kwargs.get("config_entry")
            self.update_interval = kwargs.get("update_interval")

        async def _async_update_data(self) -> Any:
            return None

        async def async_config_entry_first_refresh(self) -> None:
            self.data = await self._async_update_data()

    class FakeCoordinatorEntity:
        def __class_getitem__(cls, item: Any) -> Any:
            return cls

        def __init__(self, coordinator: Any) -> None:
            self.coordinator = coordinator

    ha_update = types.ModuleType("homeassistant.components.update")
    ha_update.UpdateEntity = FakeUpdateEntity  # type: ignore[attr-defined]
    ha_update.UpdateEntityFeature = FakeUpdateEntityFeature  # type: ignore[attr-defined]

    ha_update_coord = types.ModuleType("homeassistant.helpers.update_coordinator")
    ha_update_coord.CoordinatorEntity = FakeCoordinatorEntity  # type: ignore[attr-defined]
    ha_update_coord.DataUpdateCoordinator = FakeDataUpdateCoordinator  # type: ignore[attr-defined]

    ha_components.conversation = ha_conversation  # type: ignore[attr-defined]
    ha_components.assist_pipeline = ha_assist_pipeline  # type: ignore[attr-defined]
    ha_components.update = ha_update  # type: ignore[attr-defined]

    ha_util = types.ModuleType("homeassistant.util")
    ha_util_json = types.ModuleType("homeassistant.util.json")
    ha_util_json.JsonObjectType = dict  # type: ignore[attr-defined]

    modules = {
        "aiohttp": aiohttp_mod,
        "probatio": probatio_mod,
        "homeassistant": ha_mod,
        "homeassistant.core": ha_core,
        "homeassistant.const": ha_const,
        "homeassistant.exceptions": ha_exceptions,
        "homeassistant.data_entry_flow": ha_data_entry_flow,
        "homeassistant.config_entries": ha_config_entries,
        "homeassistant.helpers": ha_helpers,
        "homeassistant.helpers.llm": ha_llm,
        "homeassistant.helpers.aiohttp_client": ha_aiohttp,
        "homeassistant.helpers.entity_platform": ha_entity_platform,
        "homeassistant.helpers.json": ha_json,
        "homeassistant.helpers.selector": ha_selector,
        "homeassistant.helpers.typing": ha_typing,
        "homeassistant.helpers.config_validation": ha_cv,
        "homeassistant.helpers.area_registry": ha_ar,
        "homeassistant.helpers.device_registry": ha_dr,
        "homeassistant.helpers.entity_registry": ha_er,
        "homeassistant.helpers.update_coordinator": ha_update_coord,
        "homeassistant.components": ha_components,
        "homeassistant.components.homeassistant": ha_comp_ha,
        "homeassistant.components.homeassistant.exposed_entities": ha_exposed,
        "homeassistant.components.conversation": ha_conversation,
        "homeassistant.components.assist_pipeline": ha_assist_pipeline,
        "homeassistant.components.assist_pipeline.const": ha_assist_pipeline_const,
        "homeassistant.components.update": ha_update,
        "homeassistant.util": ha_util,
        "homeassistant.util.json": ha_util_json,
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    if str(REPO_ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO_ROOT))
    for mod_name in list(sys.modules):
        if mod_name == "custom_components" or mod_name.startswith("custom_components.quickwah"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    return {
        "registered": registered_apis,
        "unregistered": unregistered_apis,
        "AbortFlow": FakeAbortFlow,
        "HomeAssistantError": FakeHomeAssistantError,
        "ClientError": FakeClientError,
        "AssistantContent": FakeAssistantContent,
        "ToolResultContent": FakeToolResultContent,
        "ToolInput": FakeToolInput,
        "ToolResult": FakeToolResult,
        "session": session,
        "updated_pipelines": updated_pipelines,
    }


def _make_fake_hass(
    wyoming_entries: list[Any] | None = None,
    wyoming_flow_results: list[dict[str, Any]] | None = None,
    pipelines: list[Any] | None = None,
    states: dict[str, list[Any]] | None = None,
    registry_entries: dict[str, Any] | None = None,
) -> Any:
    """Create a lightweight fake HomeAssistant object."""
    wyoming_list = list(wyoming_entries or [])
    flow_inits: list[dict[str, Any]] = []
    flow_aborts: list[str] = []
    forwarded_calls: list[tuple[Any, list[Any]]] = []
    unloaded_calls: list[tuple[Any, list[Any]]] = []
    updated_entries: list[dict[str, Any]] = []
    created_pipelines: list[dict[str, Any]] = []
    preferred_pipelines: list[str] = []
    flow_queue = list(wyoming_flow_results or [])

    class FakeFlowManager:
        async def async_init(
            self, domain: str, *, context: dict[str, Any], data: dict[str, Any]
        ) -> dict[str, Any]:
            flow_inits.append({"domain": domain, "context": context, "data": data})
            if flow_queue:
                return flow_queue.pop(0)
            return {"type": "create_entry", "title": f"{domain}-{data.get('port')}"}

        def async_abort(self, flow_id: str) -> None:
            flow_aborts.append(flow_id)

    class FakeConfigEntries:
        flow = FakeFlowManager()

        def async_entries(self, domain: str) -> list[Any]:
            return wyoming_list if domain == "wyoming" else []

        async def async_forward_entry_setups(self, entry: Any, platforms: list[Any]) -> None:
            forwarded_calls.append((entry, list(platforms)))

        async def async_unload_platforms(self, entry: Any, platforms: list[Any]) -> bool:
            unloaded_calls.append((entry, list(platforms)))
            return True

        def async_update_entry(self, entry: Any, *, data: dict[str, Any]) -> None:
            entry.data = data
            updated_entries.append(data)

    class FakePipelineStore:
        async def async_create_item(self, item: dict[str, Any]) -> Any:
            created = types.SimpleNamespace(id=f"pipe_{len(created_pipelines) + 1}", **item)
            created_pipelines.append(item)
            return created

        def async_set_preferred_item(self, item_id: str) -> None:
            preferred_pipelines.append(item_id)

    class FakeStates:
        def async_all(self, domain: str | None = None) -> list[Any]:
            if domain is None:
                return [s for items in (states or {}).values() for s in items]
            return list((states or {}).get(domain, []))

    async def fake_block_till_done() -> None:
        return None

    pipeline_data = types.SimpleNamespace(
        pipeline_store=FakePipelineStore(),
        pipelines=list(pipelines or []),
    )

    return types.SimpleNamespace(
        data={"assist_pipeline": pipeline_data},
        config_entries=FakeConfigEntries(),
        states=FakeStates(),
        async_block_till_done=fake_block_till_done,
        _entity_registry=types.SimpleNamespace(entities=dict(registry_entries or {})),
        _flow_inits=flow_inits,
        _flow_aborts=flow_aborts,
        _forwarded=forwarded_calls,
        _unloaded=unloaded_calls,
        _updated_entries=updated_entries,
        _created_pipelines=created_pipelines,
        _preferred_pipelines=preferred_pipelines,
    )


def test_manifest_json_marketplace_requirements() -> None:
    """Verify manifest.json has required HACS/Marketplace keys and hassfest key ordering."""
    manifest = json.loads((COMPONENT_DIR / "manifest.json").read_text(encoding="utf-8"))
    keys = list(manifest.keys())

    assert keys[:2] == ["domain", "name"]
    assert keys[2:] == sorted(keys[2:]), "manifest.json keys after domain/name must be alphabetical"

    assert manifest["domain"] == "quickwah"
    assert manifest["config_flow"] is True
    assert manifest["dependencies"] == ["conversation"]
    assert manifest["after_dependencies"] == ["assist_pipeline", "intent", "wyoming"]
    assert manifest["requirements"] == []
    assert manifest["issue_tracker"] == "https://github.com/emerconn/quickwah/issues"
    assert manifest["categories"] == ["ai_voice.voice_assistants", "ai_voice.ai_models"]
    assert manifest["connectivity"] == ["network"]
    assert manifest["version"]


def test_hacs_json_min_version() -> None:
    """Verify hacs.json sets minimum Home Assistant version to 2026.12.0."""
    hacs = json.loads((REPO_ROOT / "hacs.json").read_text(encoding="utf-8"))
    assert hacs["name"] == "Quickwah"
    assert hacs["homeassistant"] == "2026.12.0"


def test_translations_en_json() -> None:
    """Verify translations/en.json defines all config/options steps, errors, and aborts."""
    translations = json.loads(
        (COMPONENT_DIR / "translations" / "en.json").read_text(encoding="utf-8")
    )
    for step in ("user", "wyoming", "pipeline"):
        assert translations["config"]["step"][step]["title"]
        assert translations["config"]["step"][step]["description"]
        assert translations["config"]["step"][step]["data"]
    for err in (
        "cannot_connect",
        "invalid_auth",
        "unknown",
        "wyoming_stt_cannot_connect",
        "wyoming_tts_cannot_connect",
    ):
        assert translations["config"]["error"][err]
    assert translations["config"]["abort"]["already_configured"]
    assert translations["options"]["step"]["init"]["title"]
    assert translations["options"]["error"]["cannot_connect"]


def test_normalize_agent_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify agent URL normalization strips /v1 and /v1/chat/completions cleanly."""
    _install_ha_stubs(monkeypatch)
    conv_mod = importlib.import_module("custom_components.quickwah.conversation")

    assert conv_mod.normalize_agent_base_url("http://127.0.0.1:10400/") == "http://127.0.0.1:10400"
    assert (
        conv_mod.normalize_agent_base_url("http://127.0.0.1:10400/v1") == "http://127.0.0.1:10400"
    )
    assert (
        conv_mod.normalize_agent_base_url("http://127.0.0.1:10400/v1/") == "http://127.0.0.1:10400"
    )
    assert (
        conv_mod.normalize_agent_base_url("http://127.0.0.1:10400/v1/chat/completions")
        == "http://127.0.0.1:10400"
    )


def test_config_flow_llm_only_and_duplicate_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QuickwahConfigFlow supports LLM-API-only mode and aborts duplicates."""
    stubs = _install_ha_stubs(monkeypatch)
    cf_mod = importlib.import_module("custom_components.quickwah.config_flow")
    flow = cf_mod.QuickwahConfigFlow()
    flow.hass = _make_fake_hass()
    assert flow.domain == "quickwah"

    res_form = asyncio.run(flow.async_step_user(None))
    assert res_form["type"] == "form"
    assert res_form["step_id"] == "user"

    res_create = asyncio.run(flow.async_step_user({}))
    assert res_create == {"type": "create_entry", "title": "Quickwah", "data": {}}

    flow._configured_ids.add("quickwah")
    with pytest.raises(stubs["AbortFlow"], match="already_configured"):
        asyncio.run(flow.async_step_user({}))


def test_config_flow_full_three_step_wizard(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify 3-step Config Flow: Agent validation -> Wyoming reuse/init -> Pipeline config."""
    stubs = _install_ha_stubs(monkeypatch)
    cf_mod = importlib.import_module("custom_components.quickwah.config_flow")

    existing_stt = types.SimpleNamespace(data={"host": "127.0.0.1", "port": 10300})
    hass = _make_fake_hass(
        wyoming_entries=[existing_stt],
        pipelines=[types.SimpleNamespace(id="pipe_ha", name="Home Assistant")],
        states={
            "stt": [
                types.SimpleNamespace(
                    entity_id="stt.whistle",
                    attributes={"friendly_name": "Whistle"},
                )
            ],
            "tts": [
                types.SimpleNamespace(
                    entity_id="tts.quickwah_tts",
                    attributes={"friendly_name": "Quickwah TTS"},
                )
            ],
        },
    )
    flow = cf_mod.QuickwahConfigFlow()
    flow.hass = hass

    # 1. Invalid auth surfaces cleanly.
    stubs["session"].get_responses.append(_FakeResponse(401))
    res_auth = asyncio.run(
        flow.async_step_user({"url": "http://127.0.0.1:10400/v1", "api_key": "bad"})
    )
    assert res_auth["type"] == "form"
    assert res_auth["errors"] == {"base": "invalid_auth"}

    # 2. Valid agent routes to Wyoming step.
    stubs["session"].get_responses.append(_FakeResponse(200, {"data": [{"id": "quickwah-agent"}]}))
    res_step2 = asyncio.run(
        flow.async_step_user(
            {
                "url": "http://127.0.0.1:10400/v1",
                "model": "quickwah-agent",
                "setup_wyoming": True,
                "setup_pipeline": True,
            }
        )
    )
    assert res_step2["type"] == "form"
    assert res_step2["step_id"] == "wyoming"

    # 3. Wyoming step reuses existing STT (10300) and registers only new TTS (10200),
    #    then routes to Pipeline step.
    res_step3 = asyncio.run(
        flow.async_step_wyoming(
            {
                "stt_host": "127.0.0.1",
                "stt_port": 10300,
                "tts_host": "127.0.0.1",
                "tts_port": 10200,
            }
        )
    )
    assert res_step3["type"] == "form"
    assert res_step3["step_id"] == "pipeline"
    assert len(hass._flow_inits) == 1
    assert hass._flow_inits[0]["domain"] == "wyoming"
    assert hass._flow_inits[0]["data"] == {"host": "127.0.0.1", "port": 10200}

    # 4. Pipeline step creates entry with normalized URL, Quickwah LLM API, and pending pipeline.
    res_done = asyncio.run(
        flow.async_step_pipeline(
            {
                "pipeline_action": "create",
                "pipeline_name": "Quickwah",
                "language": "en",
                "stt_engine": "stt.whistle",
                "tts_engine": "tts.quickwah_tts",
                "tts_voice": "Eleanor",
                "prefer_local_intents": True,
                "set_preferred": True,
            }
        )
    )
    assert res_done["type"] == "create_entry"
    assert res_done["data"]["url"] == "http://127.0.0.1:10400"
    assert res_done["data"]["llm_hass_api"] == ["quickwah"]
    assert res_done["data"]["pending_pipeline"]["stt_engine"] == "stt.whistle"
    assert res_done["data"]["pending_pipeline"]["tts_voice"] == "Eleanor"
    assert res_done["data"]["pending_pipeline"]["prefer_local_intents"] is True


def test_wyoming_step_connection_error(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Wyoming step reports port error and aborts dangling Wyoming flow."""
    _install_ha_stubs(monkeypatch)
    cf_mod = importlib.import_module("custom_components.quickwah.config_flow")

    hass = _make_fake_hass(
        wyoming_flow_results=[
            {"type": "form", "flow_id": "w_flow_1", "errors": {"base": "cannot_connect"}}
        ]
    )
    flow = cf_mod.QuickwahConfigFlow()
    flow.hass = hass
    flow._data = {"url": "http://127.0.0.1:10400"}

    res = asyncio.run(
        flow.async_step_wyoming(
            {"stt_host": "127.0.0.1", "stt_port": 10300, "tts_host": "", "tts_port": 0}
        )
    )
    assert res["type"] == "form"
    assert res["errors"] == {"stt_port": "wyoming_stt_cannot_connect"}
    assert hass._flow_aborts == ["w_flow_1"]


def test_setup_entry_forwards_conversation_applies_pipeline_once_and_unloads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify setup registers LLM API, forwards conversation, applies one-shot pipeline, and unloads."""
    stubs = _install_ha_stubs(monkeypatch)
    init_mod = importlib.import_module("custom_components.quickwah")
    assert init_mod.CONFIG_SCHEMA == {"empty_config_schema": "quickwah"}

    conv_reg_entry = types.SimpleNamespace(
        entity_id="conversation.quickwah_agent",
        domain="conversation",
        config_entry_id="test-entry",
    )
    hass = _make_fake_hass(registry_entries={"conversation.quickwah_agent": conv_reg_entry})
    entry = types.SimpleNamespace(
        entry_id="test-entry",
        data={
            "url": "http://127.0.0.1:10400",
            "model": "quickwah-agent",
            "llm_hass_api": ["quickwah"],
            "pending_pipeline": {
                "pipeline_action": "create",
                "pipeline_name": "Quickwah",
                "language": "en",
                "stt_engine": "stt.whistle",
                "tts_engine": "tts.quickwah_tts",
                "tts_voice": "Eleanor",
                "prefer_local_intents": False,
                "set_preferred": True,
            },
        },
        options={},
    )

    # Empty YAML config does not register prematurely.
    assert asyncio.run(init_mod.async_setup(hass, {})) is True
    assert len(stubs["registered"]) == 0

    # Config entry registers LLM API, forwards conversation platform, applies pipeline once,
    # and clears pending_pipeline from entry.data.
    assert asyncio.run(init_mod.async_setup_entry(hass, entry)) is True
    assert len(stubs["registered"]) == 1
    assert stubs["registered"][0].id == "quickwah"
    assert len(hass._forwarded) == 1
    assert len(hass._created_pipelines) == 1
    assert hass._created_pipelines[0]["conversation_engine"] == "conversation.quickwah_agent"
    assert hass._created_pipelines[0]["conversation_language"] == "*"
    assert hass._created_pipelines[0]["tts_voice"] == "Eleanor"
    assert hass._preferred_pipelines == ["pipe_1"]
    assert "pending_pipeline" not in entry.data

    # Legacy YAML setup afterward does not double-register.
    assert asyncio.run(init_mod.async_setup(hass, {"quickwah": {}})) is True
    assert len(stubs["registered"]) == 1

    # Unloading cleanly unloads conversation platform and unregisters the LLM API.
    assert asyncio.run(init_mod.async_unload_entry(hass, entry)) is True
    assert len(hass._unloaded) == 1
    assert len(stubs["unregistered"]) == 1


def test_conversation_entity_two_turn_tool_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QuickwahConversationEntity calls /v1/chat/completions and executes tool loops."""
    stubs = _install_ha_stubs(monkeypatch)
    conv_mod = importlib.import_module("custom_components.quickwah.conversation")

    entry = types.SimpleNamespace(
        entry_id="e1",
        data={
            "url": "http://127.0.0.1:10400",
            "api_key": "secret-token",
            "model": "quickwah-agent",
            "llm_hass_api": ["quickwah"],
        },
        options={},
    )
    entity = conv_mod.QuickwahConversationEntity(entry)
    entity.hass = _make_fake_hass()

    # Round 1 returns tool_call; Round 2 returns confirmation text.
    stubs["session"].post_responses.extend(
        [
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "set_lights",
                                            "arguments": json.dumps(
                                                {"area": "all", "color": "red"}
                                            ),
                                        },
                                    }
                                ],
                            }
                        }
                    ]
                },
            ),
            _FakeResponse(
                200,
                {
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Set all lights to red.",
                            }
                        }
                    ]
                },
            ),
        ]
    )

    fake_tool = types.SimpleNamespace(
        name="set_lights",
        description="Set lights.",
        parameters={"area": {"type": "string"}},
    )

    class FakeChatLog:
        def __init__(self) -> None:
            self.conversation_id = "conv-123"
            self.llm_api = types.SimpleNamespace(tools=[fake_tool], custom_serializer=None)
            self.content: list[Any] = [
                types.SimpleNamespace(role="system", content="Control home."),
                types.SimpleNamespace(role="user", content="Set all lights to red."),
            ]
            self.unresponded_tool_results = False

        async def async_provide_llm_data(self, *args: Any) -> None:
            return None

        async def async_add_delta_content_stream(self, entity_id: str, stream: Any) -> Any:
            async for delta in stream:
                if delta.get("tool_calls"):
                    assistant_msg = stubs["AssistantContent"](
                        content=delta.get("content"), tool_calls=delta["tool_calls"]
                    )
                    tool_res = stubs["ToolResultContent"](
                        tool_call_id=delta["tool_calls"][0].id,
                        data={"speech": {"plain": {"speech": "Set all lights to red."}}},
                    )
                    self.content.extend([assistant_msg, tool_res])
                    self.unresponded_tool_results = True
                    yield assistant_msg
                    yield tool_res
                else:
                    assistant_msg = stubs["AssistantContent"](content=delta.get("content"))
                    self.content.append(assistant_msg)
                    self.unresponded_tool_results = False
                    yield assistant_msg

    user_input = types.SimpleNamespace(
        as_llm_context=lambda domain: types.SimpleNamespace(assistant="conversation"),
        extra_system_prompt=None,
    )
    chat_log = FakeChatLog()
    result = asyncio.run(entity._async_handle_message(user_input, chat_log))

    assert result == {"content": "Set all lights to red."}
    assert len(stubs["session"].post_calls) == 2
    assert stubs["session"].post_calls[0]["url"] == "http://127.0.0.1:10400/v1/chat/completions"
    assert stubs["session"].post_calls[0]["headers"]["Authorization"] == "Bearer secret-token"
    assert stubs["session"].post_calls[0]["json"]["tools"][0]["function"]["name"] == "set_lights"


def test_options_flow_updates_agent_options(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QuickwahOptionsFlow validates agent URL and saves updated options."""
    stubs = _install_ha_stubs(monkeypatch)
    cf_mod = importlib.import_module("custom_components.quickwah.config_flow")

    flow = cf_mod.QuickwahOptionsFlow()
    flow.hass = _make_fake_hass()
    flow.config_entry = types.SimpleNamespace(
        data={"url": "http://127.0.0.1:8080", "model": "quickwah-agent"},
        options={},
    )

    stubs["session"].get_responses.append(_FakeResponse(200, {"data": []}))
    res = asyncio.run(
        flow.async_step_init(
            {
                "url": "http://127.0.0.1:10400/v1",
                "model": "quickwah-agent",
                "llm_hass_api": ["quickwah"],
            }
        )
    )
    assert res["type"] == "create_entry"
    assert res["data"]["url"] == "http://127.0.0.1:10400"
    assert "prompt" not in res["data"]
    assert res["data"]["llm_hass_api"] == ["quickwah"]


def test_llm_api_enum_and_speech_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify small-model enum caps and ToolResult helpers in llm_api.py."""
    stubs = _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    assert llm_mod.MAX_ENUM_ITEMS == 12
    assert len(llm_mod.COLOR_SERVICE_DATA) <= llm_mod.MAX_ENUM_ITEMS
    assert len(llm_mod.DEFAULT_HVAC_MODES) <= llm_mod.MAX_ENUM_ITEMS

    ok = llm_mod._speech("Done.")
    assert isinstance(ok, stubs["ToolResult"])
    assert ok.error is False
    assert ok.data == {
        "result": "Done.",
        "speech": {"plain": {"speech": "Done."}},
    }

    err = llm_mod._error("Unknown target")
    assert isinstance(err, stubs["ToolResult"])
    assert err.error is True
    assert err.data == {"error": "Unknown target"}


def test_pipeline_entity_labels_deduplicated_and_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify STT/TTS dropdowns show clean names and only append entity_id on duplicates."""
    _install_ha_stubs(monkeypatch)
    pipe_mod = importlib.import_module("custom_components.quickwah.pipeline")

    hass = _make_fake_hass(
        states={
            "stt": [
                types.SimpleNamespace(
                    entity_id="stt.quickwah_stt",
                    attributes={"friendly_name": "quickwah-stt"},
                ),
            ],
            "tts": [
                types.SimpleNamespace(
                    entity_id="tts.piper_1",
                    attributes={"friendly_name": "Piper"},
                ),
                types.SimpleNamespace(
                    entity_id="tts.piper_2",
                    attributes={"friendly_name": "Piper"},
                ),
                types.SimpleNamespace(
                    entity_id="tts.quickwah_tts",
                    attributes={"friendly_name": "quickwah-tts"},
                ),
            ],
        }
    )

    assert pipe_mod.list_stt_entities(hass) == [("stt.quickwah_stt", "quickwah-stt")]
    assert pipe_mod.list_tts_entities(hass) == [
        ("tts.piper_1", "Piper (tts.piper_1)"),
        ("tts.piper_2", "Piper (tts.piper_2)"),
        ("tts.quickwah_tts", "quickwah-tts"),
    ]


def test_pipeline_step_prefixes_voice_name_when_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify Step 3 voice dropdown prepends voice_id unless already present in label."""
    _install_ha_stubs(monkeypatch)
    cf_mod = importlib.import_module("custom_components.quickwah.config_flow")

    monkeypatch.setattr(
        cf_mod,
        "list_tts_voices",
        lambda hass, eid, lang="en": [
            ("Eleanor", "Eleanor — Somber historian (female)"),
            ("Otis", "Rumbling blues musician (male)"),
        ],
    )

    flow = cf_mod.QuickwahConfigFlow()
    flow.hass = _make_fake_hass(
        states={
            "tts": [
                types.SimpleNamespace(
                    entity_id="tts.quickwah_tts",
                    attributes={"friendly_name": "quickwah-tts"},
                )
            ]
        }
    )
    res = asyncio.run(flow.async_step_pipeline(None))
    voice_selector = res["data_schema"]["tts_voice"]
    assert voice_selector["options"] == [
        {"value": "Eleanor", "label": "Eleanor — Somber historian (female)"},
        {"value": "Otis", "label": "Otis — Rumbling blues musician (male)"},
    ]


def test_brand_assets_transparent_marks_no_wide_logo() -> None:
    """Verify brand/ uses transparent light/dark icon marks without the wide banner logo."""
    brand_dir = COMPONENT_DIR / "brand"
    assert (brand_dir / "icon.png").is_file()
    assert (brand_dir / "icon@2x.png").is_file()
    assert (brand_dir / "dark_icon.png").is_file()
    assert (brand_dir / "dark_icon@2x.png").is_file()
    assert not (brand_dir / "logo.png").exists()


def test_update_version_picking_and_normalization(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify pick_installed_version reports the older of integration and server versions."""
    _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")

    assert upd_mod.normalize_version("v0.11.0") == "0.11.0"
    assert upd_mod.normalize_version(" 0.12.1 ") == "0.12.1"
    assert upd_mod.normalize_version("") is None

    assert upd_mod.pick_installed_version("0.11.0", "0.10.0") == "0.10.0"
    assert upd_mod.pick_installed_version("0.10.0", "0.11.0") == "0.10.0"
    assert upd_mod.pick_installed_version("0.11.0", "0.11.0") == "0.11.0"
    assert upd_mod.pick_installed_version("0.11.0", None) == "0.11.0"
    assert upd_mod.pick_installed_version(None, "0.11.0") == "0.11.0"


def test_update_coordinator_and_entity_with_etag_and_offline_resilience(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify QuickwahUpdateEntity reads /healthz + GitHub Releases, caches ETag, and survives offline."""
    stubs = _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")

    monkeypatch.setattr(upd_mod, "_read_manifest_version", lambda: "0.11.0")

    entry = types.SimpleNamespace(
        entry_id="upd-entry",
        data={"url": "http://127.0.0.1:10400"},
        options={},
    )
    hass = _make_fake_hass()

    # First refresh: server at 0.10.0, GitHub latest at v0.12.0 with ETag.
    stubs["session"].get_responses.extend(
        [
            _FakeResponse(200, {"status": "ok", "version": "0.10.0"}),
            _FakeResponse(
                200,
                {
                    "tag_name": "v0.12.0",
                    "html_url": "https://github.com/emerconn/quickwah/releases/tag/v0.12.0",
                    "body": "## Highlights\n- Added update entity\n- Improved voice labels",
                },
                headers={"ETag": '"etag-v0120"'},
            ),
        ]
    )

    added: list[Any] = []
    asyncio.run(upd_mod.async_setup_entry(hass, entry, added.extend))
    assert len(added) == 1
    entity = added[0]

    assert entity.installed_version == "0.10.0"
    assert entity.latest_version == "0.12.0"
    assert entity.release_url == "https://github.com/emerconn/quickwah/releases/tag/v0.12.0"
    assert "Added update entity" in (entity.release_summary or "")
    assert (
        asyncio.run(entity.async_release_notes())
        == "## Highlights\n- Added update entity\n- Improved voice labels"
    )
    assert entity.extra_state_attributes == {
        "integration_version": "0.11.0",
        "server_version": "0.10.0",
    }

    # Second refresh: server upgraded to 0.12.0, GitHub returns 304 Not Modified -> ETag sent & cache preserved.
    stubs["session"].get_responses.extend(
        [
            _FakeResponse(200, {"status": "ok", "version": "0.12.0"}),
            _FakeResponse(304),
        ]
    )
    entity.coordinator.data = asyncio.run(entity.coordinator._async_update_data())
    assert stubs["session"].get_calls[-1]["headers"]["If-None-Match"] == '"etag-v0120"'
    # Integration is still 0.11.0 while server is 0.12.0 -> installed_version reports 0.11.0 so update stays visible.
    assert entity.installed_version == "0.11.0"
    assert entity.latest_version == "0.12.0"

    # Third refresh: GitHub unreachable -> does not raise, retains cached latest release.
    stubs["session"].get_responses.extend(
        [
            stubs["ClientError"]("server restarting"),
            stubs["ClientError"]("offline"),
        ]
    )
    entity.coordinator.data = asyncio.run(entity.coordinator._async_update_data())
    assert entity.installed_version == "0.11.0"
    assert entity.latest_version == "0.12.0"
