"""Unit tests for the Quickwah Home Assistant custom integration."""

from __future__ import annotations

import asyncio
import importlib
import json
import sys
import types
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
COMPONENT_DIR = REPO_ROOT / "custom_components" / "quickwah"


def _install_ha_stubs(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Install lightweight Home Assistant & probatio stubs for unit tests."""
    registered_apis: list[Any] = []
    unregistered_apis: list[Any] = []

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

    class FakeAPI:
        def __init__(self, hass: Any, id: str, name: str) -> None:  # noqa: A002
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

    class FakeAbortFlow(Exception):
        def __init__(self, reason: str) -> None:
            super().__init__(reason)
            self.reason = reason

    class FakeConfigFlow:
        VERSION = 1

        def __init_subclass__(cls, *, domain: str | None = None, **kwargs: Any) -> None:
            super().__init_subclass__(**kwargs)
            cls.domain = domain

        def __init__(self) -> None:
            self._unique_id: str | None = None
            self._configured_ids: set[str] = set()

        async def async_set_unique_id(self, unique_id: str) -> None:
            self._unique_id = unique_id

        def _abort_if_unique_id_configured(self) -> None:
            if self._unique_id in self._configured_ids:
                raise FakeAbortFlow("already_configured")

        def async_create_entry(self, *, title: str, data: dict[str, Any]) -> dict[str, Any]:
            return {"type": "create_entry", "title": title, "data": data}

        def async_show_form(self, *, step_id: str) -> dict[str, Any]:
            return {"type": "form", "step_id": step_id}

    # probatio stub
    probatio_mod = types.ModuleType("probatio")
    probatio_mod.Schema = lambda d: d  # type: ignore[attr-defined]
    probatio_mod.Optional = lambda k, **kw: k  # type: ignore[attr-defined]
    probatio_mod.Required = lambda k, **kw: k  # type: ignore[attr-defined]
    probatio_mod.In = lambda vals: list(vals)  # type: ignore[attr-defined]
    probatio_mod.All = lambda *args: args  # type: ignore[attr-defined]
    probatio_mod.Coerce = lambda t: t  # type: ignore[attr-defined]
    probatio_mod.Range = lambda **kw: kw  # type: ignore[attr-defined]

    # homeassistant module hierarchy stubs
    ha_mod = types.ModuleType("homeassistant")
    ha_core = types.ModuleType("homeassistant.core")
    ha_core.HomeAssistant = object  # type: ignore[attr-defined]

    ha_config_entries = types.ModuleType("homeassistant.config_entries")
    ha_config_entries.ConfigEntry = object  # type: ignore[attr-defined]
    ha_config_entries.ConfigFlow = FakeConfigFlow  # type: ignore[attr-defined]
    ha_config_entries.ConfigFlowResult = dict  # type: ignore[attr-defined]

    ha_helpers = types.ModuleType("homeassistant.helpers")
    ha_llm = types.ModuleType("homeassistant.helpers.llm")
    ha_llm.API = FakeAPI  # type: ignore[attr-defined]
    ha_llm.APIInstance = FakeAPIInstance  # type: ignore[attr-defined]
    ha_llm.LLMContext = FakeLLMContext  # type: ignore[attr-defined]
    ha_llm.Tool = FakeTool  # type: ignore[attr-defined]
    ha_llm.ToolAnnotations = FakeToolAnnotations  # type: ignore[attr-defined]
    ha_llm.ToolInput = object  # type: ignore[attr-defined]
    ha_llm.async_register_api = fake_register_api  # type: ignore[attr-defined]

    ha_typing = types.ModuleType("homeassistant.helpers.typing")
    ha_typing.ConfigType = dict  # type: ignore[attr-defined]

    ha_ar = types.ModuleType("homeassistant.helpers.area_registry")
    ha_ar.AreaRegistry = object  # type: ignore[attr-defined]
    ha_dr = types.ModuleType("homeassistant.helpers.device_registry")
    ha_dr.DeviceRegistry = object  # type: ignore[attr-defined]
    ha_er = types.ModuleType("homeassistant.helpers.entity_registry")
    ha_er.RegistryEntry = object  # type: ignore[attr-defined]

    ha_helpers.llm = ha_llm  # type: ignore[attr-defined]
    ha_helpers.area_registry = ha_ar  # type: ignore[attr-defined]
    ha_helpers.device_registry = ha_dr  # type: ignore[attr-defined]
    ha_helpers.entity_registry = ha_er  # type: ignore[attr-defined]

    ha_components = types.ModuleType("homeassistant.components")
    ha_comp_ha = types.ModuleType("homeassistant.components.homeassistant")
    ha_exposed = types.ModuleType("homeassistant.components.homeassistant.exposed_entities")
    ha_exposed.async_should_expose = lambda hass, assistant, entity_id: True  # type: ignore[attr-defined]

    ha_util = types.ModuleType("homeassistant.util")
    ha_util_json = types.ModuleType("homeassistant.util.json")
    ha_util_json.JsonObjectType = dict  # type: ignore[attr-defined]

    modules = {
        "probatio": probatio_mod,
        "homeassistant": ha_mod,
        "homeassistant.core": ha_core,
        "homeassistant.config_entries": ha_config_entries,
        "homeassistant.helpers": ha_helpers,
        "homeassistant.helpers.llm": ha_llm,
        "homeassistant.helpers.typing": ha_typing,
        "homeassistant.helpers.area_registry": ha_ar,
        "homeassistant.helpers.device_registry": ha_dr,
        "homeassistant.helpers.entity_registry": ha_er,
        "homeassistant.components": ha_components,
        "homeassistant.components.homeassistant": ha_comp_ha,
        "homeassistant.components.homeassistant.exposed_entities": ha_exposed,
        "homeassistant.util": ha_util,
        "homeassistant.util.json": ha_util_json,
    }
    for name, mod in modules.items():
        monkeypatch.setitem(sys.modules, name, mod)

    # Ensure custom_components is importable and freshly loaded against stubs.
    if str(REPO_ROOT) not in sys.path:
        monkeypatch.syspath_prepend(str(REPO_ROOT))
    for mod_name in list(sys.modules):
        if mod_name == "custom_components" or mod_name.startswith("custom_components.quickwah"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)

    return {
        "registered": registered_apis,
        "unregistered": unregistered_apis,
        "AbortFlow": FakeAbortFlow,
    }


def test_manifest_json_marketplace_requirements() -> None:
    """Verify manifest.json has required HACS/Marketplace keys and hassfest key ordering."""
    manifest = json.loads((COMPONENT_DIR / "manifest.json").read_text(encoding="utf-8"))
    keys = list(manifest.keys())

    assert keys[:2] == ["domain", "name"]
    assert keys[2:] == sorted(keys[2:]), "manifest.json keys after domain/name must be alphabetical"

    assert manifest["domain"] == "quickwah"
    assert manifest["config_flow"] is True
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
    """Verify translations/en.json defines config flow step and abort strings."""
    translations = json.loads(
        (COMPONENT_DIR / "translations" / "en.json").read_text(encoding="utf-8")
    )
    assert translations["config"]["step"]["user"]["title"]
    assert translations["config"]["step"]["user"]["description"]
    assert translations["config"]["abort"]["already_configured"]


def test_config_flow_user_and_duplicate_abort(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify QuickwahConfigFlow shows form, creates entry, and aborts duplicates."""
    stubs = _install_ha_stubs(monkeypatch)
    cf_mod = importlib.import_module("custom_components.quickwah.config_flow")
    flow = cf_mod.QuickwahConfigFlow()
    assert flow.domain == "quickwah"

    res_form = asyncio.run(flow.async_step_user(None))
    assert res_form == {"type": "form", "step_id": "user"}

    res_create = asyncio.run(flow.async_step_user({}))
    assert res_create == {"type": "create_entry", "title": "Quickwah", "data": {}}

    flow._configured_ids.add("quickwah")
    with pytest.raises(stubs["AbortFlow"], match="already_configured"):
        asyncio.run(flow.async_step_user({}))


def test_setup_entry_unload_and_legacy_yaml(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify config entry setup/unload and backward-compatible YAML setup."""
    stubs = _install_ha_stubs(monkeypatch)
    init_mod = importlib.import_module("custom_components.quickwah")

    hass = types.SimpleNamespace(data={})
    entry = types.SimpleNamespace(entry_id="test-entry")

    # Empty YAML config does not register prematurely.
    assert asyncio.run(init_mod.async_setup(hass, {})) is True
    assert len(stubs["registered"]) == 0

    # Config entry registers once.
    assert asyncio.run(init_mod.async_setup_entry(hass, entry)) is True
    assert len(stubs["registered"]) == 1
    assert stubs["registered"][0].id == "quickwah"

    # Calling legacy YAML setup afterward does not double-register.
    assert asyncio.run(init_mod.async_setup(hass, {"quickwah": {}})) is True
    assert len(stubs["registered"]) == 1

    # Unloading cleanly unregisters the API.
    assert asyncio.run(init_mod.async_unload_entry(hass, entry)) is True
    assert len(stubs["unregistered"]) == 1


def test_llm_api_enum_and_speech_invariants(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify small-model enum caps and speech payload helper in llm_api.py."""
    _install_ha_stubs(monkeypatch)
    llm_mod = importlib.import_module("custom_components.quickwah.llm_api")

    assert llm_mod.MAX_ENUM_ITEMS == 12
    assert len(llm_mod.COLOR_SERVICE_DATA) <= llm_mod.MAX_ENUM_ITEMS
    assert len(llm_mod.DEFAULT_HVAC_MODES) <= llm_mod.MAX_ENUM_ITEMS
    assert llm_mod._speech("Done.") == {
        "result": "Done.",
        "speech": {"plain": {"speech": "Done."}},
    }
