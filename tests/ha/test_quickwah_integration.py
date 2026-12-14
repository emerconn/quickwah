"""Unit tests for the Quickwah Home Assistant custom integration."""

from __future__ import annotations

import asyncio
import enum
import importlib
import io
import json
import re
import stat
import sys
import tarfile
import types
import zipfile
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
        bytes_data: bytes = b"",
    ) -> None:
        self.status = status
        self._json_data = json_data if json_data is not None else {}
        self._text_data = text_data
        self._bytes_data = bytes_data
        self.headers = headers or {}

    async def __aenter__(self) -> _FakeResponse:
        return self

    async def __aexit__(self, *args: Any) -> None:
        return None

    async def json(self) -> Any:
        return self._json_data

    async def text(self) -> str:
        return self._text_data

    async def read(self) -> bytes:
        return self._bytes_data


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
    ha_data_entry_flow.FlowResult = dict  # type: ignore[attr-defined]
    ha_mod.data_entry_flow = ha_data_entry_flow  # type: ignore[attr-defined]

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
    ha_ar.async_get = lambda hass: types.SimpleNamespace(async_get_area=lambda area_id: None)  # type: ignore[attr-defined]

    ha_dr = types.ModuleType("homeassistant.helpers.device_registry")
    ha_dr.DeviceRegistry = object  # type: ignore[attr-defined]
    ha_dr.DeviceEntryType = types.SimpleNamespace(SERVICE="service")  # type: ignore[attr-defined]
    ha_dr.DeviceInfo = lambda **kw: kw  # type: ignore[attr-defined]
    ha_dr.async_get = lambda hass: types.SimpleNamespace(async_get=lambda dev_id: None)  # type: ignore[attr-defined]

    ha_er = types.ModuleType("homeassistant.helpers.entity_registry")
    ha_er.RegistryEntry = object  # type: ignore[attr-defined]
    ha_er.async_get = lambda hass: getattr(  # type: ignore[attr-defined]
        hass,
        "_entity_registry",
        types.SimpleNamespace(entities={}, async_get=lambda eid: None),
    )
    ha_er.async_entries_for_config_entry = lambda reg, entry_id: [  # type: ignore[attr-defined]
        e for e in reg.entities.values() if getattr(e, "config_entry_id", None) == entry_id
    ]

    created_issues: list[dict[str, Any]] = []

    class FakeIssueSeverity(enum.StrEnum):
        WARNING = "warning"
        ERROR = "error"
        CRITICAL = "critical"

    def fake_create_issue(hass: Any, domain: str, issue_id: str, **kwargs: Any) -> None:
        created_issues.append({"domain": domain, "issue_id": issue_id, **kwargs})

    ha_ir = types.ModuleType("homeassistant.helpers.issue_registry")
    ha_ir.IssueSeverity = FakeIssueSeverity  # type: ignore[attr-defined]
    ha_ir.async_create_issue = fake_create_issue  # type: ignore[attr-defined]

    ha_helpers.llm = ha_llm  # type: ignore[attr-defined]
    ha_helpers.config_validation = ha_cv  # type: ignore[attr-defined]
    ha_helpers.area_registry = ha_ar  # type: ignore[attr-defined]
    ha_helpers.device_registry = ha_dr  # type: ignore[attr-defined]
    ha_helpers.entity_registry = ha_er  # type: ignore[attr-defined]
    ha_helpers.issue_registry = ha_ir  # type: ignore[attr-defined]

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

    class FakeRepairsFlow:
        def __init__(self) -> None:
            self.hass: Any = None
            self.data: dict[str, Any] | None = None

        def async_show_form(
            self,
            *,
            step_id: str,
            description_placeholders: dict[str, str] | None = None,
        ) -> dict[str, Any]:
            return {
                "type": "form",
                "step_id": step_id,
                "description_placeholders": description_placeholders or {},
            }

        def async_create_entry(self, *, data: dict[str, Any]) -> dict[str, Any]:
            return {"type": "create_entry", "data": data}

    ha_repairs = types.ModuleType("homeassistant.components.repairs")
    ha_repairs.RepairsFlow = FakeRepairsFlow  # type: ignore[attr-defined]

    ha_update = types.ModuleType("homeassistant.components.update")
    ha_update.UpdateEntity = FakeUpdateEntity  # type: ignore[attr-defined]
    ha_update.UpdateEntityFeature = FakeUpdateEntityFeature  # type: ignore[attr-defined]

    ha_update_coord = types.ModuleType("homeassistant.helpers.update_coordinator")
    ha_update_coord.CoordinatorEntity = FakeCoordinatorEntity  # type: ignore[attr-defined]
    ha_update_coord.DataUpdateCoordinator = FakeDataUpdateCoordinator  # type: ignore[attr-defined]

    ha_components.conversation = ha_conversation  # type: ignore[attr-defined]
    ha_components.assist_pipeline = ha_assist_pipeline  # type: ignore[attr-defined]
    ha_components.update = ha_update  # type: ignore[attr-defined]
    ha_components.repairs = ha_repairs  # type: ignore[attr-defined]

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
        "homeassistant.helpers.issue_registry": ha_ir,
        "homeassistant.helpers.update_coordinator": ha_update_coord,
        "homeassistant.components": ha_components,
        "homeassistant.components.homeassistant": ha_comp_ha,
        "homeassistant.components.homeassistant.exposed_entities": ha_exposed,
        "homeassistant.components.conversation": ha_conversation,
        "homeassistant.components.assist_pipeline": ha_assist_pipeline,
        "homeassistant.components.assist_pipeline.const": ha_assist_pipeline_const,
        "homeassistant.components.update": ha_update,
        "homeassistant.components.repairs": ha_repairs,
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
        "issues": created_issues,
        "UpdateEntityFeature": FakeUpdateEntityFeature,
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
    assert entity._attr_name == "quickwah-agent"
    assert entity._attr_has_entity_name is False
    assert not hasattr(entity, "_attr_device_info")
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


def test_set_lights_schema_order_and_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SetLightsTool uses state/area/brightness/color, spoken colors, and legacy fallback."""
    stubs = _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    tool = llm_mod.SetLightsTool(
        targets={"all": ["light.lamp_1", "light.lamp_2"], "living room": ["light.lamp_1"]},
        labels={"all": "all", "living room": "Living Room"},
        default_target=None,
    )
    assert list(tool.parameters.keys()) == ["state", "area", "brightness", "color"]
    assert all("_" not in c for c in llm_mod.COLOR_SERVICE_DATA)
    assert "warm white" in llm_mod.COLOR_SERVICE_DATA
    assert "cool white" in llm_mod.COLOR_SERVICE_DATA

    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def fake_call(
        domain: str,
        service: str,
        service_data: dict[str, Any],
        *,
        blocking: bool = False,
        context: Any = None,
    ) -> None:
        del blocking, context
        calls.append((domain, service, service_data))

    hass = _make_fake_hass()
    hass.services = types.SimpleNamespace(async_call=fake_call)
    ctx = types.SimpleNamespace(context=None)

    res_on = asyncio.run(tool.async_call(hass, stubs["ToolInput"](tool_args={"state": "on"}), ctx))
    assert res_on.data["result"] == "Turned all lights on."
    assert calls[-1] == ("light", "turn_on", {"entity_id": ["light.lamp_1", "light.lamp_2"]})

    # Legacy `action` key still accepted as fallback for `state`.
    res_off = asyncio.run(
        tool.async_call(hass, stubs["ToolInput"](tool_args={"action": "off"}), ctx)
    )
    assert res_off.data["result"] == "Turned all lights off."
    assert calls[-1] == ("light", "turn_off", {"entity_id": ["light.lamp_1", "light.lamp_2"]})

    res_dim = asyncio.run(
        tool.async_call(
            hass,
            stubs["ToolInput"](tool_args={"area": "living room", "brightness": 50}),
            ctx,
        )
    )
    assert res_dim.data["result"] == "Set the Living Room lights to 50%."
    assert calls[-1] == ("light", "turn_on", {"entity_id": ["light.lamp_1"], "brightness_pct": 50})

    # Spoken color and legacy underscore color both resolve cleanly.
    res_color = asyncio.run(
        tool.async_call(
            hass,
            stubs["ToolInput"](tool_args={"state": "on", "color": "warm white"}),
            ctx,
        )
    )
    assert res_color.data["result"] == "Set all lights to warm white."
    assert calls[-1] == (
        "light",
        "turn_on",
        {"entity_id": ["light.lamp_1", "light.lamp_2"], "color_temp_kelvin": 2700},
    )

    res_legacy_color = asyncio.run(
        tool.async_call(
            hass,
            stubs["ToolInput"](tool_args={"state": "on", "color": "cool_white"}),
            ctx,
        )
    )
    assert res_legacy_color.data["result"] == "Set all lights to cool white."
    assert calls[-1] == (
        "light",
        "turn_on",
        {"entity_id": ["light.lamp_1", "light.lamp_2"], "color_temp_kelvin": 5000},
    )

    # Contradictory `state: "off"` paired with explicit color or positive brightness turns on.
    res_color_contradict = asyncio.run(
        tool.async_call(
            hass,
            stubs["ToolInput"](tool_args={"state": "off", "color": "blue"}),
            ctx,
        )
    )
    assert res_color_contradict.data["result"] == "Set all lights to blue."
    assert calls[-1] == (
        "light",
        "turn_on",
        {"entity_id": ["light.lamp_1", "light.lamp_2"], "rgb_color": [0, 0, 255]},
    )

    res_bright_contradict = asyncio.run(
        tool.async_call(
            hass,
            stubs["ToolInput"](tool_args={"state": "off", "brightness": 40}),
            ctx,
        )
    )
    assert res_bright_contradict.data["result"] == "Set all lights to 40%."
    assert calls[-1] == (
        "light",
        "turn_on",
        {"entity_id": ["light.lamp_1", "light.lamp_2"], "brightness_pct": 40},
    )

    res_zero = asyncio.run(
        tool.async_call(
            hass,
            stubs["ToolInput"](tool_args={"state": "on", "brightness": 0}),
            ctx,
        )
    )
    assert res_zero.data["result"] == "Turned all lights off."
    assert calls[-1] == ("light", "turn_off", {"entity_id": ["light.lamp_1", "light.lamp_2"]})


def test_select_tool_name_strips_colliding_domain_prefixes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify select helpers drop colliding domain prefixes like `thermostat_`."""
    _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    used = {"set_lights", "set_thermostat", "get_state"}
    prefixes = ("lights_", "light_", "thermostat_")
    assert llm_mod._select_tool_name("thermostat_sensor", prefixes, used) == "set_sensor"
    assert llm_mod._select_tool_name("light_scene", prefixes, used) == "set_scene"
    assert llm_mod._select_tool_name("house_mode", prefixes, used) == "set_house_mode"
    assert llm_mod._select_tool_name("thermostat", prefixes, used) == "select_thermostat"
    # Second helper with same stripped suffix falls back to its full name instead of colliding.
    used_with_sensor = used | {"set_sensor"}
    assert (
        llm_mod._select_tool_name("light_sensor", prefixes, used_with_sensor) == "set_light_sensor"
    )

    # End-to-end API registration: `input_select.thermostat_sensor` alongside `climate.thermostat`
    # registers `set_sensor` (not `set_thermostat_sensor`) before `set_thermostat`.
    all_states = [
        types.SimpleNamespace(
            entity_id="climate.thermostat",
            state="heat",
            attributes={
                "friendly_name": "Thermostat",
                "hvac_modes": ["off", "heat", "cool", "heat_cool"],
                "min_temp": 50,
                "max_temp": 90,
            },
        ),
        types.SimpleNamespace(
            entity_id="input_select.thermostat_sensor",
            state="Living room",
            attributes={
                "friendly_name": "Thermostat sensor",
                "options": ["Living room", "Bedroom"],
            },
        ),
        types.SimpleNamespace(
            entity_id="input_select.house_mode",
            state="Home",
            attributes={
                "friendly_name": "House mode",
                "options": ["Home", "Away"],
            },
        ),
    ]
    by_id = {st.entity_id: st for st in all_states}
    hass = _make_fake_hass()
    hass._entity_registry = types.SimpleNamespace(entities={}, async_get=lambda eid: None)
    hass.states = types.SimpleNamespace(
        async_all=lambda domain=None: all_states,
        get=lambda eid: by_id.get(eid),
    )

    api = llm_mod.QuickwahAssistAPI(hass=hass, id="quickwah", name="Quickwah")
    ctx = types.SimpleNamespace(assistant="conversation", device_id=None)
    inst = asyncio.run(api.async_get_api_instance(ctx))
    tool_names = [t.name for t in inst.tools]
    assert "set_sensor" in tool_names
    assert "set_thermostat_sensor" not in tool_names
    assert "set_house_mode" in tool_names
    assert "set_thermostat" in tool_names
    assert tool_names.index("set_sensor") < tool_names.index("set_thermostat")

    # SelectOptionTool attaches single-clause triggers so Needle 3 narrows grammar
    # to `set_sensor` instead of `set_thermostat` on sensor/thermometer utterances.
    by_name = {t.name: t for t in inst.tools}
    sensor_triggers = by_name["set_sensor"].triggers
    assert sensor_triggers
    for pat in sensor_triggers:
        assert re.compile(pat, re.IGNORECASE) is not None
    assert any(
        re.search(p, "Set the thermostat sensor to bedroom.", re.IGNORECASE)
        for p in sensor_triggers
    )
    assert any(
        re.search(p, "Set the thermostat sensor to the living room.", re.IGNORECASE)
        for p in sensor_triggers
    )
    assert any(re.search(p, "Use the bedroom thermometer.", re.IGNORECASE) for p in sensor_triggers)
    assert not any(
        re.search(p, "What's the temperature in the bedroom?", re.IGNORECASE)
        for p in sensor_triggers
    )
    assert not any(
        re.search(p, "Is the bedroom sensor online?", re.IGNORECASE) for p in sensor_triggers
    )
    assert not any(
        re.search(p, "What room is the thermostat sensor using?", re.IGNORECASE)
        for p in sensor_triggers
    )
    assert not any(
        re.search(p, "What does the bedroom sensor say?", re.IGNORECASE) for p in sensor_triggers
    )
    assert not any(
        re.search(p, "Which sensor is in the bedroom?", re.IGNORECASE) for p in sensor_triggers
    )
    assert not any(
        re.search(p, "Check the bedroom sensor.", re.IGNORECASE) for p in sensor_triggers
    )
    assert not any(
        re.search(p, "The bedroom thermometer is offline?", re.IGNORECASE) for p in sensor_triggers
    )
    assert not any(
        re.search(p, "Set the thermostat to 68 degrees.", re.IGNORECASE) for p in sensor_triggers
    )
    assert not any(
        re.search(p, "Set thermostat sensor to bedroom and turn off the lights.", re.IGNORECASE)
        for p in sensor_triggers
    )
    mode_triggers = by_name["set_house_mode"].triggers
    assert mode_triggers
    assert any(re.search(p, "Set house mode to away.", re.IGNORECASE) for p in mode_triggers)
    assert not any(re.search(p, "What is the house mode?", re.IGNORECASE) for p in mode_triggers)


def test_set_thermostat_rejects_out_of_range_temperature(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify SetThermostatTool ignores temperatures outside [min_temp, max_temp]."""
    _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    service_calls: list[tuple[str, str, dict[str, Any]]] = []

    async def fake_service_call(
        domain: str,
        service: str,
        data: dict[str, Any],
        *,
        blocking: bool = False,
        context: Any = None,
    ) -> None:
        service_calls.append((domain, service, data))

    hass = _make_fake_hass()
    hass.services = types.SimpleNamespace(async_call=fake_service_call)
    tool = llm_mod.SetThermostatTool(
        targets={"thermostat": ["climate.thermostat"]},
        labels={"thermostat": "Thermostat"},
        modes=["off", "heat", "cool", "auto", "fan_only"],
        default_target="thermostat",
        min_temp=50.0,
        max_temp=90.0,
    )
    llm_ctx = types.SimpleNamespace(context=None)

    # Below min_temp -> no climate.set_temperature service call.
    res_low = asyncio.run(
        tool.async_call(hass, types.SimpleNamespace(tool_args={"temperature": 20}), llm_ctx)
    )
    assert service_calls == []
    assert res_low.data["speech"]["plain"]["speech"] == "Updated the Thermostat."

    # Above max_temp with valid mode -> sets mode only, never calls set_temperature.
    res_high = asyncio.run(
        tool.async_call(
            hass,
            types.SimpleNamespace(tool_args={"mode": "heat", "temperature": 120}),
            llm_ctx,
        )
    )
    assert service_calls == [
        ("climate", "set_hvac_mode", {"entity_id": ["climate.thermostat"], "hvac_mode": "heat"})
    ]
    assert res_high.data["speech"]["plain"]["speech"] == "Set the Thermostat to heat."

    # Valid temperature inside [50, 90] -> calls climate.set_temperature.
    service_calls.clear()
    res_ok = asyncio.run(
        tool.async_call(hass, types.SimpleNamespace(tool_args={"temperature": 68}), llm_ctx)
    )
    assert service_calls == [
        ("climate", "set_temperature", {"entity_id": ["climate.thermostat"], "temperature": 68.0})
    ]
    assert res_ok.data["speech"]["plain"]["speech"] == "Set the Thermostat to 68 degrees."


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


def _build_integration_zip(
    version: str,
    include_symlink: bool = False,
    include_traversal: bool = False,
) -> bytes:
    """Create a quickwah-ha-integration.zip containing only custom_components/quickwah files."""
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr(
            "manifest.json",
            json.dumps({"domain": "quickwah", "name": "Quickwah", "version": version}),
        )
        zf.writestr("__init__.py", '"""Quickwah."""\n')
        zf.writestr("brand/icon.png", b"\x89PNG")
        if include_symlink:
            info = zipfile.ZipInfo("evil_link")
            info.external_attr = (stat.S_IFLNK | 0o777) << 16
            zf.writestr(info, "/etc/passwd")
        if include_traversal:
            zf.writestr("../escape.py", "# bad\n")
    return buf.getvalue()


def _build_release_tarball(
    version: str,
    extra_files: dict[str, bytes] | None = None,
    include_symlink: bool = False,
) -> bytes:
    """Create a gzip release tarball matching GitHub's tag archive layout."""
    buf = io.BytesIO()
    prefix = f"quickwah-{version}"
    files: dict[str, bytes] = {
        f"{prefix}/README.md": b"# quickwah\n",
        f"{prefix}/custom_components/quickwah/manifest.json": json.dumps(
            {"domain": "quickwah", "name": "Quickwah", "version": version}
        ).encode("utf-8"),
        f"{prefix}/custom_components/quickwah/__init__.py": b'"""Quickwah."""\n',
        f"{prefix}/custom_components/quickwah/brand/icon.png": b"\x89PNG",
    }
    if extra_files:
        files.update(extra_files)
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for name, content in files.items():
            info = tarfile.TarInfo(name=name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))
        if include_symlink:
            sym = tarfile.TarInfo(name=f"{prefix}/custom_components/quickwah/evil_link")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            tar.addfile(sym)
    return buf.getvalue()


def test_update_version_normalization_and_semver_validation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify normalize_version and strict semver validation."""
    _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")

    assert upd_mod.normalize_version("v0.11.0") == "v0.11.0"
    assert upd_mod.normalize_version(" 0.12.1 ") == "v0.12.1"
    assert upd_mod.normalize_version("V0.12.1") == "v0.12.1"
    assert upd_mod.normalize_version("v") is None
    assert upd_mod.normalize_version("") is None

    assert upd_mod.is_valid_semver("v0.12.1") is True
    assert upd_mod.is_valid_semver("0.12.1") is False
    assert upd_mod.is_valid_semver("../evil") is False
    assert upd_mod.is_valid_semver("v0.12.1-beta") is False


def test_update_split_entities_across_integration_and_services(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify separate update entities for Integration (installable) and Agent/STT/TTS (diagnostic)."""
    stubs = _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")
    features = stubs["UpdateEntityFeature"]

    monkeypatch.setattr(upd_mod, "_read_manifest_version", lambda _dir=None: "v0.12.0")

    async def fake_probe(host: str, port: int, timeout: float = 5.0) -> dict[str, Any] | None:
        del host, timeout
        if port == 10300:
            return {"asr": [{"name": "quickwah-stt", "version": "0.11.0"}]}
        if port == 10200:
            return {"tts": [{"name": "quickwah-tts", "version": "0.12.1"}]}
        return None

    monkeypatch.setattr(upd_mod, "async_probe_wyoming_info", fake_probe)

    entry = types.SimpleNamespace(
        entry_id="upd-entry",
        data={"url": "http://127.0.0.1:10400"},
        options={},
    )
    hass = _make_fake_hass(
        wyoming_entries=[
            types.SimpleNamespace(title="quickwah-stt", data={"host": "127.0.0.1", "port": 10300}),
            types.SimpleNamespace(title="quickwah-tts", data={"host": "127.0.0.1", "port": 10200}),
        ]
    )

    stubs["session"].get_responses.extend(
        [
            _FakeResponse(200, {"status": "ok", "version": "0.12.0"}),
            _FakeResponse(
                200,
                {
                    "tag_name": "v0.12.1",
                    "html_url": "https://github.com/emerconn/quickwah/releases/tag/v0.12.1",
                    "body": "## Highlights\n- Split update entities",
                },
                headers={"ETag": '"etag-v0121"'},
            ),
        ]
    )

    added: list[Any] = []
    asyncio.run(upd_mod.async_setup_entry(hass, entry, added.extend))
    assert len(added) == 4

    by_name = {e._attr_device_info["name"]: e for e in added}
    integ = by_name["Quickwah Integration"]
    agent = by_name["Agent"]
    stt = by_name["STT"]
    tts = by_name["TTS"]

    # Integration entity is installable; container/service entities are read-only diagnostic.
    assert integ._attr_supported_features == (features.INSTALL | features.RELEASE_NOTES)
    assert agent._attr_supported_features == features.RELEASE_NOTES
    assert stt._attr_supported_features == features.RELEASE_NOTES
    assert tts._attr_supported_features == features.RELEASE_NOTES

    # Each component gets its own service device row with its own name and live sw_version.
    assert integ._attr_device_info["name"] == "Quickwah Integration"
    assert integ._attr_device_info["identifiers"] == {("quickwah", "upd-entry_integration")}
    assert integ._attr_device_info["sw_version"] == "v0.12.0"
    assert agent._attr_device_info["name"] == "Agent"
    assert agent._attr_device_info["identifiers"] == {("quickwah", "upd-entry_agent")}
    assert agent._attr_device_info["sw_version"] == "v0.12.0"
    assert agent._attr_unique_id == "upd-entry_update_agent"
    assert stt._attr_device_info["name"] == "STT"
    assert stt._attr_device_info["identifiers"] == {("quickwah", "upd-entry_stt")}
    assert stt._attr_device_info["sw_version"] == "v0.11.0"
    assert tts._attr_device_info["name"] == "TTS"
    assert tts._attr_device_info["identifiers"] == {("quickwah", "upd-entry_tts")}
    assert tts._attr_device_info["sw_version"] == "v0.12.1"
    for entity in added:
        assert "model" not in entity._attr_device_info
        assert entity._attr_has_entity_name is True
        assert entity._attr_name is None
    assert getattr(integ, "_attr_title", None) is None
    assert agent._attr_title == "Quickwah Agent"
    assert stt._attr_title == "Quickwah STT"
    assert tts._attr_title == "Quickwah TTS"

    # Each entity independently reports its own running version against the shared latest release.
    assert integ.installed_version == "v0.12.0"
    assert agent.installed_version == "v0.12.0"
    assert stt.installed_version == "v0.11.0"
    assert tts.installed_version == "v0.12.1"
    for entity in added:
        assert entity.latest_version == "v0.12.1"
        assert entity.release_url == "https://github.com/emerconn/quickwah/releases/tag/v0.12.1"
        assert asyncio.run(entity.async_release_notes()) == "## Highlights\n- Split update entities"

    assert agent.extra_state_attributes == {
        "component": "agent",
        "endpoint": "http://127.0.0.1:10400",
    }
    assert stt.extra_state_attributes == {"component": "stt", "endpoint": "tcp://127.0.0.1:10300"}
    assert tts.extra_state_attributes == {"component": "tts", "endpoint": "tcp://127.0.0.1:10200"}

    # Second refresh: GitHub returns 304 Not Modified -> ETag sent & cached release retained.
    stubs["session"].get_responses.extend(
        [
            _FakeResponse(200, {"status": "ok", "version": "0.12.1"}),
            _FakeResponse(304),
        ]
    )
    agent.coordinator.data = asyncio.run(agent.coordinator._async_update_data())
    assert stubs["session"].get_calls[-1]["headers"]["If-None-Match"] == '"etag-v0121"'
    assert agent.installed_version == "v0.12.1"
    assert integ.installed_version == "v0.12.0"

    # Third refresh: offline resilience keeps cached latest release without raising.
    stubs["session"].get_responses.extend(
        [
            stubs["ClientError"]("server restarting"),
            stubs["ClientError"]("offline"),
        ]
    )
    agent.coordinator.data = asyncio.run(agent.coordinator._async_update_data())
    assert integ.installed_version == "v0.12.0"
    assert integ.latest_version == "v0.12.1"


def test_update_llm_api_only_registers_only_integration_entity(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LLM-API-only setup without Agent URL or Wyoming creates only Integration entity."""
    stubs = _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")
    monkeypatch.setattr(upd_mod, "_read_manifest_version", lambda _dir=None: "v0.12.0")

    entry = types.SimpleNamespace(entry_id="llm-only", data={}, options={})
    hass = _make_fake_hass()
    stubs["session"].get_responses.append(_FakeResponse(200, {"tag_name": "v0.12.1"}))

    added: list[Any] = []
    asyncio.run(upd_mod.async_setup_entry(hass, entry, added.extend))
    assert len(added) == 1
    assert getattr(added[0], "_attr_title", None) is None
    assert added[0]._attr_device_info["name"] == "Quickwah Integration"
    assert added[0]._attr_device_info["sw_version"] == "v0.12.0"
    assert "model" not in added[0]._attr_device_info


def test_integration_self_install_and_restart_repair_flow(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify QuickwahIntegrationUpdateEntity installs safely from GitHub archive and prompts restart."""
    stubs = _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")
    repairs_mod = importlib.import_module("custom_components.quickwah.repairs")

    target_dir = tmp_path / "custom_components" / "quickwah"
    target_dir.mkdir(parents=True)
    (target_dir / "manifest.json").write_text(
        json.dumps({"domain": "quickwah", "name": "Quickwah", "version": "0.12.0"}),
        encoding="utf-8",
    )
    (target_dir / "stale.py").write_text("# old file\n", encoding="utf-8")

    monkeypatch.setattr(upd_mod, "_component_dir", lambda: target_dir)

    entry = types.SimpleNamespace(entry_id="install-entry", data={}, options={})
    hass = _make_fake_hass()
    restart_calls: list[tuple[str, str, bool]] = []

    async def fake_service_call(domain: str, service: str, *, blocking: bool = True) -> None:
        restart_calls.append((domain, service, blocking))

    hass.services = types.SimpleNamespace(async_call=fake_service_call)

    stubs["session"].get_responses.extend(
        [
            _FakeResponse(200, {"tag_name": "v0.12.1"}),
            _FakeResponse(200, bytes_data=_build_integration_zip("0.12.1")),
        ]
    )

    added: list[Any] = []
    asyncio.run(upd_mod.async_setup_entry(hass, entry, added.extend))
    integ = added[0]
    assert integ.installed_version == "v0.12.0"
    assert integ.latest_version == "v0.12.1"

    asyncio.run(integ.async_install(None, False))

    assert stubs["session"].get_calls[-1]["url"] == (
        "https://github.com/emerconn/quickwah/releases/download/v0.12.1/quickwah-ha-integration.zip"
    )
    assert integ.installed_version == "v0.12.1"
    assert integ.extra_state_attributes == {"component": "integration", "restart_required": True}
    assert (
        json.loads((target_dir / "manifest.json").read_text(encoding="utf-8"))["version"]
        == "0.12.1"
    )
    assert (target_dir / "brand" / "icon.png").is_file()
    assert not (target_dir / "stale.py").exists()
    assert not (tmp_path / "README.md").exists()

    # Restart repair issue created and fix flow triggers homeassistant.restart.
    assert len(stubs["issues"]) == 1
    issue = stubs["issues"][0]
    assert issue["issue_id"] == "restart_required"
    assert issue["is_fixable"] is True
    assert issue["is_persistent"] is False
    assert issue["data"] == {"version": "v0.12.1"}

    flow = asyncio.run(repairs_mod.async_create_fix_flow(hass, "restart_required", issue["data"]))
    flow.hass = hass
    flow.data = issue["data"]
    form = asyncio.run(flow.async_step_init(None))
    assert form["step_id"] == "confirm"
    assert form["description_placeholders"] == {"version": "v0.12.1"}

    done = asyncio.run(flow.async_step_confirm({}))
    assert done["type"] == "create_entry"
    assert restart_calls == [("homeassistant", "restart", False)]


def test_integration_self_install_falls_back_to_source_tarball_on_404(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify self-installer falls back to source .tar.gz if release .zip asset returns 404."""
    stubs = _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")

    target_dir = tmp_path / "custom_components" / "quickwah"
    target_dir.mkdir(parents=True)
    (target_dir / "manifest.json").write_text(
        json.dumps({"domain": "quickwah", "name": "Quickwah", "version": "0.12.0"}),
        encoding="utf-8",
    )
    monkeypatch.setattr(upd_mod, "_component_dir", lambda: target_dir)

    entry = types.SimpleNamespace(entry_id="fallback-entry", data={}, options={})
    hass = _make_fake_hass()
    stubs["session"].get_responses.extend(
        [
            _FakeResponse(200, {"tag_name": "v0.12.1"}),
            _FakeResponse(404),
            _FakeResponse(200, bytes_data=_build_release_tarball("0.12.1")),
        ]
    )

    added: list[Any] = []
    asyncio.run(upd_mod.async_setup_entry(hass, entry, added.extend))
    asyncio.run(added[0].async_install("v0.12.1", False))

    assert stubs["session"].get_calls[-2]["url"].endswith("/quickwah-ha-integration.zip")
    assert stubs["session"].get_calls[-1]["url"].endswith("/archive/refs/tags/v0.12.1.tar.gz")
    assert added[0].installed_version == "v0.12.1"
    assert not (tmp_path / "README.md").exists()


def test_integration_install_rejects_symlinks_and_bad_semver(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify zip and tar installers reject symlinks, traversal, and invalid semver."""
    stubs = _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")

    target_dir = tmp_path / "custom_components" / "quickwah"
    target_dir.mkdir(parents=True)
    original_manifest = json.dumps({"domain": "quickwah", "name": "Quickwah", "version": "0.12.0"})
    (target_dir / "manifest.json").write_text(original_manifest, encoding="utf-8")

    with pytest.raises(stubs["HomeAssistantError"], match="symlink archive member"):
        upd_mod._install_zip_to_component_dir(
            _build_integration_zip("0.12.1", include_symlink=True),
            target_dir,
        )
    assert (target_dir / "manifest.json").read_text(encoding="utf-8") == original_manifest

    with pytest.raises(stubs["HomeAssistantError"], match="unsafe archive member"):
        upd_mod._install_zip_to_component_dir(
            _build_integration_zip("0.12.1", include_traversal=True),
            target_dir,
        )
    assert (target_dir / "manifest.json").read_text(encoding="utf-8") == original_manifest

    with pytest.raises(stubs["HomeAssistantError"], match="non-regular archive member"):
        upd_mod._install_archive_to_component_dir(
            _build_release_tarball("0.12.1", include_symlink=True),
            target_dir,
        )
    assert (target_dir / "manifest.json").read_text(encoding="utf-8") == original_manifest

    entry = types.SimpleNamespace(entry_id="bad-ver", data={}, options={})
    hass = _make_fake_hass()
    coord = upd_mod.QuickwahUpdateCoordinator(hass, entry)
    with pytest.raises(stubs["HomeAssistantError"], match="Invalid Quickwah version"):
        asyncio.run(coord.async_install_integration("../0.12.1"))


def test_sync_device_registry_updates_each_service_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _sync_device_registry updates name/sw_version per service row."""
    _install_ha_stubs(monkeypatch)
    upd_mod = importlib.import_module("custom_components.quickwah.update")

    devices = {
        ("quickwah", "entry-7_integration"): types.SimpleNamespace(
            id="dev-integ", name="Integration", sw_version="v0.12.0"
        ),
        ("quickwah", "entry-7_agent"): types.SimpleNamespace(
            id="dev-agent", name="Quickwah", sw_version=None
        ),
        ("quickwah", "entry-7_stt"): types.SimpleNamespace(
            id="dev-stt", name="STT", sw_version="v0.11.0"
        ),
    }
    updates: list[tuple[str, dict[str, Any]]] = []

    class FakeDevReg:
        def async_get_device_by_identifier(
            self, identifier: tuple[str, str], config_entry_id: str
        ) -> Any:
            assert config_entry_id == "entry-7"
            return devices.get(identifier)

        def async_update_device(self, device_id: str, **kwargs: Any) -> None:
            updates.append((device_id, kwargs))

    monkeypatch.setattr(upd_mod.dr, "async_get", lambda _hass: FakeDevReg(), raising=False)

    data = upd_mod.QuickwahUpdateData(
        integration_version="v0.13.0",
        agent_version="v0.12.0",
        stt_version="v0.12.0",
        tts_version=None,
    )
    upd_mod._sync_device_registry(_make_fake_hass(), "entry-7", data)
    assert updates == [
        ("dev-integ", {"name": "Quickwah Integration", "sw_version": "v0.13.0"}),
        ("dev-agent", {"name": "Agent", "sw_version": "v0.12.0"}),
        ("dev-stt", {"name": "STT", "sw_version": "v0.12.0"}),
    ]


def test_format_tool_forwards_triggers_and_parameter_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify _format_tool attaches triggers and overlays parameter_info without mutating schemas."""
    _install_ha_stubs(monkeypatch)
    const_mod = importlib.import_module("custom_components.quickwah.const")
    conv_mod = importlib.import_module("custom_components.quickwah.conversation")

    assert const_mod.DEFAULT_PROMPT == ""

    raw_params: dict[str, dict[str, Any]] = {
        "state": {"type": "string", "enum": ["on", "off"]},
        "brightness": {"type": "integer"},
    }
    fake_tool = types.SimpleNamespace(
        name="set_lights",
        description="Turn lights on or off.",
        parameters=raw_params,
        parameter_info={
            "state": {"description": "on or off.", "default": "on"},
            "brightness": {"description": "Percent 1-100.", "minimum": 1, "maximum": 100},
        },
        triggers=(r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\blights?\b",),
    )

    formatted = conv_mod._format_tool(fake_tool, None)
    fn = formatted["function"]
    assert fn["name"] == "set_lights"
    assert fn["triggers"] == [r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\blights?\b"]
    props = fn["parameters"]["properties"]
    assert props["state"] == {
        "type": "string",
        "enum": ["on", "off"],
        "description": "on or off.",
        "default": "on",
    }
    assert props["brightness"] == {
        "type": "integer",
        "description": "Percent 1-100.",
        "minimum": 1,
        "maximum": 100,
    }
    # Original tool.parameters dict was not mutated in place.
    assert "description" not in raw_params["state"]
    assert "minimum" not in raw_params["brightness"]


def test_cactus_parity_tools_execution_and_spoken_enums(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify AdjustLights, SetThermostatMode, AdjustThermostat, SetLock, RunScene, ControlMedia, ControlVacuum, and GetState."""
    import re

    stubs = _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    assert all("_" not in m for m in llm_mod.DEFAULT_HVAC_MODES)

    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def fake_call(
        domain: str,
        service: str,
        service_data: dict[str, Any],
        *,
        blocking: bool = False,
        context: Any = None,
    ) -> None:
        del blocking, context
        calls.append((domain, service, service_data))

    state_map = {
        "light.kitchen": types.SimpleNamespace(
            entity_id="light.kitchen", state="on", attributes={"brightness": 204}
        ),
        "climate.thermostat": types.SimpleNamespace(
            entity_id="climate.thermostat",
            state="heat",
            attributes={
                "friendly_name": "Thermostat",
                "temperature": 68,
                "current_temperature": 66,
            },
        ),
        "lock.front_door": types.SimpleNamespace(
            entity_id="lock.front_door", state="locked", attributes={"friendly_name": "Front Door"}
        ),
        "cover.blinds": types.SimpleNamespace(
            entity_id="cover.blinds",
            state="open",
            attributes={"friendly_name": "Living Room Blinds", "current_position": 50},
        ),
        "media_player.living_room": types.SimpleNamespace(
            entity_id="media_player.living_room",
            state="playing",
            attributes={"friendly_name": "Living Room Speaker", "media_title": "Kind of Blue"},
        ),
        "vacuum.roborock": types.SimpleNamespace(
            entity_id="vacuum.roborock",
            state="docked",
            attributes={"friendly_name": "Vacuum", "battery_level": 92},
        ),
    }
    hass = _make_fake_hass()
    hass.states = types.SimpleNamespace(get=lambda eid: state_map.get(eid), async_all=lambda: [])
    hass.services = types.SimpleNamespace(async_call=fake_call)
    ctx = types.SimpleNamespace(context=None)

    # 1. AdjustLightsTool: 204/255 = 80%, dim -> 45%, brighten -> 100%.
    adj_lights = llm_mod.AdjustLightsTool(
        targets={"all": ["light.kitchen"], "kitchen": ["light.kitchen"]},
        labels={"all": "all", "kitchen": "Kitchen"},
        default_target=None,
    )
    res = asyncio.run(
        adj_lights.async_call(
            hass, stubs["ToolInput"](tool_args={"direction": "dim", "area": "kitchen"}), ctx
        )
    )
    assert res.data["result"] == "Dimmed the Kitchen lights to 45%."
    assert calls[-1] == ("light", "turn_on", {"entity_id": ["light.kitchen"], "brightness_pct": 45})

    res = asyncio.run(
        adj_lights.async_call(
            hass, stubs["ToolInput"](tool_args={"direction": "brighten", "area": "kitchen"}), ctx
        )
    )
    assert res.data["result"] == "Brightened the Kitchen lights to 100%."
    assert calls[-1] == (
        "light",
        "turn_on",
        {"entity_id": ["light.kitchen"], "brightness_pct": 100},
    )

    # 2. SetThermostatModeTool: spoken "fan only" -> HA "fan_only", legacy "heat_cool" -> "heat_cool".
    mode_tool = llm_mod.SetThermostatModeTool(
        targets={"thermostat": ["climate.thermostat"]},
        labels={"thermostat": "Thermostat"},
        modes=["off", "heat", "cool", "heat_cool", "fan_only"],
        default_target="thermostat",
    )
    assert all("_" not in m for m in mode_tool.parameters["mode"])
    res = asyncio.run(
        mode_tool.async_call(hass, stubs["ToolInput"](tool_args={"mode": "fan only"}), ctx)
    )
    assert res.data["result"] == "Set the Thermostat to fan only."
    assert calls[-1] == (
        "climate",
        "set_hvac_mode",
        {"entity_id": ["climate.thermostat"], "hvac_mode": "fan_only"},
    )

    res = asyncio.run(
        mode_tool.async_call(hass, stubs["ToolInput"](tool_args={"mode": "heat_cool"}), ctx)
    )
    assert res.data["result"] == "Set the Thermostat to heat cool."
    assert calls[-1] == (
        "climate",
        "set_hvac_mode",
        {"entity_id": ["climate.thermostat"], "hvac_mode": "heat_cool"},
    )

    # 3. AdjustThermostatTool: 68 + 2 = 70, cooler by 3 = 65.
    adj_therm = llm_mod.AdjustThermostatTool(
        targets={"thermostat": ["climate.thermostat"]},
        labels={"thermostat": "Thermostat"},
        default_target="thermostat",
        min_temp=50.0,
        max_temp=90.0,
    )
    res = asyncio.run(
        adj_therm.async_call(hass, stubs["ToolInput"](tool_args={"direction": "warmer"}), ctx)
    )
    assert res.data["result"] == "Set the Thermostat to 70 degrees."
    assert calls[-1] == (
        "climate",
        "set_temperature",
        {"entity_id": ["climate.thermostat"], "temperature": 70.0},
    )

    res = asyncio.run(
        adj_therm.async_call(
            hass, stubs["ToolInput"](tool_args={"direction": "cooler", "degrees": 3}), ctx
        )
    )
    assert res.data["result"] == "Set the Thermostat to 65 degrees."
    assert calls[-1] == (
        "climate",
        "set_temperature",
        {"entity_id": ["climate.thermostat"], "temperature": 65.0},
    )

    # 4. SetLockTool
    lock_tool = llm_mod.SetLockTool(
        targets={"all": ["lock.front_door"], "front door": ["lock.front_door"]},
        labels={"all": "all", "front door": "Front Door"},
        default_target=None,
    )
    res = asyncio.run(
        lock_tool.async_call(
            hass, stubs["ToolInput"](tool_args={"state": "lock", "target": "front door"}), ctx
        )
    )
    assert res.data["result"] == "Locked the Front Door."
    assert calls[-1] == ("lock", "lock", {"entity_id": ["lock.front_door"]})

    # 5. RunSceneTool (scene + script)
    scene_tool = llm_mod.RunSceneTool(
        targets={"movie night": ["scene.movie_night"], "bedtime": ["script.bedtime"]},
        labels={"movie night": "Movie Night", "bedtime": "Bedtime"},
    )
    res = asyncio.run(
        scene_tool.async_call(hass, stubs["ToolInput"](tool_args={"name": "movie night"}), ctx)
    )
    assert res.data["result"] == "Activated Movie Night."
    assert calls[-1] == ("scene", "turn_on", {"entity_id": "scene.movie_night"})

    res = asyncio.run(
        scene_tool.async_call(hass, stubs["ToolInput"](tool_args={"name": "bedtime"}), ctx)
    )
    assert res.data["result"] == "Activated Bedtime."
    assert calls[-1] == ("script", "turn_on", {"entity_id": "script.bedtime"})

    # 6. ControlMediaTool
    media_tool = llm_mod.ControlMediaTool(
        targets={"living room speaker": ["media_player.living_room"]},
        labels={"living room speaker": "Living Room Speaker"},
        default_target="living room speaker",
    )
    res = asyncio.run(
        media_tool.async_call(hass, stubs["ToolInput"](tool_args={"action": "pause"}), ctx)
    )
    assert res.data["result"] == "Paused the Living Room Speaker."
    assert calls[-1] == (
        "media_player",
        "media_pause",
        {"entity_id": ["media_player.living_room"]},
    )

    res = asyncio.run(
        media_tool.async_call(hass, stubs["ToolInput"](tool_args={"action": "louder"}), ctx)
    )
    assert calls[-1] == (
        "media_player",
        "volume_up",
        {"entity_id": ["media_player.living_room"]},
    )

    # 7. ControlVacuumTool
    vac_tool = llm_mod.ControlVacuumTool(
        targets={"vacuum": ["vacuum.roborock"]},
        labels={"vacuum": "Vacuum"},
        default_target="vacuum",
    )
    res = asyncio.run(
        vac_tool.async_call(hass, stubs["ToolInput"](tool_args={"action": "dock"}), ctx)
    )
    assert res.data["result"] == "Sent the Vacuum to its dock."
    assert calls[-1] == ("vacuum", "return_to_base", {"entity_id": ["vacuum.roborock"]})

    # 8. GetStateTool enriched summaries
    state_tool = llm_mod.GetStateTool(
        targets={
            "front door": ["lock.front_door"],
            "blinds": ["cover.blinds"],
            "speaker": ["media_player.living_room"],
            "vacuum": ["vacuum.roborock"],
        },
        labels={
            "front door": "Front Door",
            "blinds": "Living Room Blinds",
            "speaker": "Living Room Speaker",
            "vacuum": "Vacuum",
        },
    )
    assert (
        asyncio.run(
            state_tool.async_call(hass, stubs["ToolInput"](tool_args={"target": "front door"}), ctx)
        ).data["result"]
        == "Front Door is locked."
    )
    assert (
        asyncio.run(
            state_tool.async_call(hass, stubs["ToolInput"](tool_args={"target": "blinds"}), ctx)
        ).data["result"]
        == "Living Room Blinds is open at 50%."
    )
    assert (
        asyncio.run(
            state_tool.async_call(hass, stubs["ToolInput"](tool_args={"target": "speaker"}), ctx)
        ).data["result"]
        == "Living Room Speaker is playing Kind of Blue."
    )
    assert (
        asyncio.run(
            state_tool.async_call(hass, stubs["ToolInput"](tool_args={"target": "vacuum"}), ctx)
        ).data["result"]
        == "Vacuum is docked (92% battery)."
    )

    # Verify all triggers compile cleanly, respect single-clause lookaheads, and avoid false matches.
    lights_tool = llm_mod.SetLightsTool(
        targets={
            "all": ["light.kitchen"],
            "kitchen": ["light.kitchen"],
            "office": ["light.office"],
        },
        labels={"all": "all", "kitchen": "Kitchen", "office": "Office"},
        default_target=None,
    )
    cover_tool = llm_mod.SetCoverTool(
        targets={"living room blinds": ["cover.blinds"]},
        labels={"living room blinds": "Living Room Blinds"},
    )
    for tool_obj in (
        lights_tool,
        adj_lights,
        mode_tool,
        adj_therm,
        cover_tool,
        lock_tool,
        scene_tool,
        media_tool,
        state_tool,
    ):
        assert len(tool_obj.description) <= 140
        for pat in getattr(tool_obj, "triggers", ()):
            compiled = re.compile(pat, re.IGNORECASE)
            assert compiled is not None
    assert re.search(adj_lights.triggers[0], "dim the lights", re.IGNORECASE)
    assert not re.search(adj_lights.triggers[0], "dim the lights and lock the door", re.IGNORECASE)
    assert not re.search(adj_lights.triggers[0], "dim the lights to 20%", re.IGNORECASE)
    # SetLightsTool matches known rooms / unqualified lights, never unknown rooms.
    assert any(
        re.search(p, "Turn on the office lights.", re.IGNORECASE) for p in lights_tool.triggers
    )
    assert any(re.search(p, "All lights off.", re.IGNORECASE) for p in lights_tool.triggers)
    assert not any(
        re.search(p, "Turn on the swimming pool lights.", re.IGNORECASE)
        for p in lights_tool.triggers
    )
    # GetStateTool matches home queries, never general trivia.
    assert re.search(state_tool.triggers[0], "What is the weather?", re.IGNORECASE)
    assert not re.search(state_tool.triggers[0], "What is the capital of France?", re.IGNORECASE)
    # New triggers for mode, cover, and scene match single-clause requests.
    assert any(
        re.search(p, "Set the thermostat to fan only.", re.IGNORECASE) for p in mode_tool.triggers
    )
    assert not any(re.search(p, "Set thermostat to 68.", re.IGNORECASE) for p in mode_tool.triggers)
    assert re.search(cover_tool.triggers[0], "Open the living room blinds.", re.IGNORECASE)
    assert re.search(scene_tool.triggers[0], "Activate movie night.", re.IGNORECASE)


def test_quickwah_api_dynamic_registration_and_facts_only_prompt(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify QuickwahAssistAPI registers only domains with exposed entities and emits facts-only api_prompt."""
    _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    all_states = [
        types.SimpleNamespace(
            entity_id="light.kitchen", state="on", attributes={"friendly_name": "Kitchen Light"}
        ),
        types.SimpleNamespace(
            entity_id="lock.front_door", state="locked", attributes={"friendly_name": "Front Door"}
        ),
        types.SimpleNamespace(
            entity_id="scene.movie_night",
            state="scening",
            attributes={"friendly_name": "Movie Night"},
        ),
        types.SimpleNamespace(
            entity_id="media_player.speaker",
            state="paused",
            attributes={"friendly_name": "Speaker"},
        ),
        types.SimpleNamespace(
            entity_id="vacuum.bot", state="docked", attributes={"friendly_name": "Vacuum"}
        ),
    ]
    by_id = {st.entity_id: st for st in all_states}
    hass = _make_fake_hass()
    hass._entity_registry = types.SimpleNamespace(entities={}, async_get=lambda eid: None)
    hass.states = types.SimpleNamespace(
        async_all=lambda domain=None: all_states,
        get=lambda eid: by_id.get(eid),
    )

    api = llm_mod.QuickwahAssistAPI(hass=hass, id="quickwah", name="Quickwah")

    # Without satellite area -> empty facts-only prompt.
    inst = asyncio.run(
        api.async_get_api_instance(types.SimpleNamespace(assistant="conversation", device_id=None))
    )
    names = [t.name for t in inst.tools]
    assert names == [
        "set_lights",
        "adjust_lights",
        "set_lock",
        "run_scene",
        "control_media",
        "control_vacuum",
    ]
    assert "set_thermostat" not in names
    assert "set_switch" not in names
    assert "set_cover" not in names
    assert inst.api_prompt == ""

    # With satellite device in Kitchen -> "location: Kitchen".
    monkeypatch.setattr(
        llm_mod.dr,
        "async_get",
        lambda _hass: types.SimpleNamespace(
            async_get=lambda dev_id: (
                types.SimpleNamespace(area_id="area_kitchen") if dev_id == "sat_1" else None
            )
        ),
    )
    monkeypatch.setattr(
        llm_mod.ar,
        "async_get",
        lambda _hass: types.SimpleNamespace(
            async_get_area=lambda aid: (
                types.SimpleNamespace(name="Kitchen") if aid == "area_kitchen" else None
            )
        ),
    )
    inst_sat = asyncio.run(
        api.async_get_api_instance(
            types.SimpleNamespace(assistant="conversation", device_id="sat_1")
        )
    )
    assert inst_sat.api_prompt == "location: Kitchen"


def test_multi_thermostat_and_multi_media_preserve_schema_and_resolve_omitted_target(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify multi-entity climate/media tools keep optional area/target in schema and resolve omitted args."""
    stubs = _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    all_states = [
        types.SimpleNamespace(
            entity_id="climate.kitchen",
            state="heat",
            attributes={
                "friendly_name": "Kitchen",
                "hvac_modes": ["off", "heat", "cool"],
                "temperature": 68,
                "min_temp": 50,
                "max_temp": 90,
            },
        ),
        types.SimpleNamespace(
            entity_id="climate.bedroom",
            state="heat",
            attributes={
                "friendly_name": "Bedroom",
                "hvac_modes": ["off", "heat", "cool"],
                "temperature": 66,
                "min_temp": 50,
                "max_temp": 90,
            },
        ),
        types.SimpleNamespace(
            entity_id="media_player.kitchen",
            state="playing",
            attributes={"friendly_name": "Kitchen"},
        ),
        types.SimpleNamespace(
            entity_id="media_player.bedroom",
            state="playing",
            attributes={"friendly_name": "Bedroom"},
        ),
    ]
    by_id = {st.entity_id: st for st in all_states}
    calls: list[tuple[str, str, dict[str, Any]]] = []

    async def fake_call(
        domain: str,
        service: str,
        service_data: dict[str, Any],
        *,
        blocking: bool = False,
        context: Any = None,
    ) -> None:
        del blocking, context
        calls.append((domain, service, service_data))

    hass = _make_fake_hass()
    hass._entity_registry = types.SimpleNamespace(entities={}, async_get=lambda eid: None)
    hass.states = types.SimpleNamespace(
        async_all=lambda domain=None: all_states,
        get=lambda eid: by_id.get(eid),
    )
    hass.services = types.SimpleNamespace(async_call=fake_call)

    monkeypatch.setattr(
        llm_mod.dr,
        "async_get",
        lambda _hass: types.SimpleNamespace(
            async_get=lambda dev_id: (
                types.SimpleNamespace(area_id="area_kitchen") if dev_id == "sat_kitchen" else None
            )
        ),
    )
    monkeypatch.setattr(
        llm_mod.ar,
        "async_get",
        lambda _hass: types.SimpleNamespace(
            async_get_area=lambda aid: (
                types.SimpleNamespace(name="Kitchen") if aid == "area_kitchen" else None
            )
        ),
    )

    api = llm_mod.QuickwahAssistAPI(hass=hass, id="quickwah", name="Quickwah")
    ctx_exec = types.SimpleNamespace(context=None)

    # 1. With satellite_area == "Kitchen": optional area/target stay in schema for cross-room control,
    #    while omitted area/target default to Kitchen.
    inst_sat = asyncio.run(
        api.async_get_api_instance(
            types.SimpleNamespace(assistant="conversation", device_id="sat_kitchen")
        )
    )
    by_name = {t.name: t for t in inst_sat.tools}
    assert "area" in by_name["set_thermostat"].parameters
    assert "area" in by_name["set_thermostat_mode"].parameters
    assert "area" in by_name["adjust_thermostat"].parameters
    assert "target" in by_name["control_media"].parameters

    # Omitted area/target -> defaults to Kitchen
    res_temp = asyncio.run(
        by_name["set_thermostat"].async_call(
            hass, stubs["ToolInput"](tool_args={"temperature": 70}), ctx_exec
        )
    )
    assert not res_temp.error
    assert calls[-1] == (
        "climate",
        "set_temperature",
        {"entity_id": ["climate.kitchen"], "temperature": 70.0},
    )

    res_media_default = asyncio.run(
        by_name["control_media"].async_call(
            hass, stubs["ToolInput"](tool_args={"action": "pause"}), ctx_exec
        )
    )
    assert not res_media_default.error
    assert calls[-1] == ("media_player", "media_pause", {"entity_id": ["media_player.kitchen"]})

    # Explicit cross-room target -> controls Bedroom from Kitchen satellite
    res_media_cross = asyncio.run(
        by_name["control_media"].async_call(
            hass, stubs["ToolInput"](tool_args={"action": "pause", "target": "bedroom"}), ctx_exec
        )
    )
    assert not res_media_cross.error
    assert calls[-1] == ("media_player", "media_pause", {"entity_id": ["media_player.bedroom"]})

    # 2. Without satellite_area: omitted area on multi-thermostat still resolves cleanly (never 'None').
    inst_no_sat = asyncio.run(
        api.async_get_api_instance(types.SimpleNamespace(assistant="conversation", device_id=None))
    )
    by_name_no_sat = {t.name: t for t in inst_no_sat.tools}
    for tool_name, args in (
        ("set_thermostat", {"temperature": 71}),
        ("set_thermostat_mode", {"mode": "cool"}),
        ("adjust_thermostat", {"direction": "warmer"}),
    ):
        res = asyncio.run(
            by_name_no_sat[tool_name].async_call(hass, stubs["ToolInput"](tool_args=args), ctx_exec)
        )
        assert not res.error
