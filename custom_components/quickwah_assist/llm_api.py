"""Compact, enum-constrained Home Assistant LLM API for small local models."""

from __future__ import annotations

from typing import Any

import probatio as vol

from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import llm
from homeassistant.util.json import JsonObjectType

MAX_ENUM_ITEMS = 12

COLOR_SERVICE_DATA: dict[str, dict[str, Any]] = {
    "red": {"rgb_color": [255, 0, 0]},
    "green": {"rgb_color": [0, 255, 0]},
    "blue": {"rgb_color": [0, 0, 255]},
    "yellow": {"rgb_color": [255, 255, 0]},
    "orange": {"rgb_color": [255, 165, 0]},
    "purple": {"rgb_color": [128, 0, 128]},
    "pink": {"rgb_color": [255, 105, 180]},
    "cyan": {"rgb_color": [0, 255, 255]},
    "magenta": {"rgb_color": [255, 0, 255]},
    "white": {"color_temp_kelvin": 4000},
    "warm_white": {"color_temp_kelvin": 2700},
    "cool_white": {"color_temp_kelvin": 5000},
}

DEFAULT_HVAC_MODES = ["heat", "cool", "heat_cool", "auto", "off"]


def _speech(text: str) -> JsonObjectType:
    return {"result": text, "speech": {"plain": {"speech": text}}}


def _entity_area_name(
    ent: er.RegistryEntry,
    dev_reg: dr.DeviceRegistry,
    area_reg: ar.AreaRegistry,
) -> str | None:
    area_id = ent.area_id
    if area_id is None and ent.device_id:
        dev = dev_reg.async_get(ent.device_id)
        if dev is not None:
            area_id = dev.area_id
    if area_id is None:
        return None
    area = area_reg.async_get_area(area_id)
    return area.name.strip() if area and area.name else None


def _entity_display_name(hass: HomeAssistant, ent: er.RegistryEntry) -> str:
    state = hass.states.get(ent.entity_id)
    if state is not None:
        fn = state.attributes.get("friendly_name")
        if isinstance(fn, str) and fn.strip():
            return fn.strip()
    if ent.name and ent.name.strip():
        return ent.name.strip()
    if ent.original_name and ent.original_name.strip():
        return ent.original_name.strip()
    return ent.entity_id.split(".", 1)[-1].replace("_", " ")


def _build_domain_targets(
    hass: HomeAssistant,
    assistant: str,
    domains: tuple[str, ...],
    include_all: bool = True,
) -> tuple[dict[str, list[str]], dict[str, str]]:
    """Return (target_key -> entity_ids, target_key -> display_label) capped at MAX_ENUM_ITEMS."""
    ent_reg = er.async_get(hass)
    dev_reg = dr.async_get(hass)
    area_reg = ar.async_get(hass)

    all_ids: list[str] = []
    by_area: dict[str, tuple[str, list[str]]] = {}
    by_entity: list[tuple[str, str, str]] = []

    for state in hass.states.async_all():
        entity_id = state.entity_id
        domain = entity_id.split(".", 1)[0]
        if domain not in domains:
            continue
        if not async_should_expose(hass, assistant, entity_id):
            continue
        all_ids.append(entity_id)
        ent = ent_reg.async_get(entity_id)
        if ent is not None:
            area_name = _entity_area_name(ent, dev_reg, area_reg)
            if area_name:
                key = area_name.lower()
                if key not in by_area:
                    by_area[key] = (area_name, [])
                by_area[key][1].append(entity_id)
            disp = _entity_display_name(hass, ent)
        else:
            disp = str(state.attributes.get("friendly_name") or entity_id)
        by_entity.append((disp.lower(), disp, entity_id))

    if not all_ids:
        return {}, {}

    targets: dict[str, list[str]] = {}
    labels: dict[str, str] = {}

    if include_all and len(all_ids) > 1:
        targets["all"] = list(all_ids)
        labels["all"] = "all"

    for key in sorted(by_area):
        if len(targets) >= MAX_ENUM_ITEMS:
            break
        disp, eids = by_area[key]
        targets[key] = eids
        labels[key] = disp

    for key, disp, eid in sorted(by_entity):
        if len(targets) >= MAX_ENUM_ITEMS:
            break
        if key not in targets:
            targets[key] = [eid]
            labels[key] = disp

    return targets, labels


def _format_target_phrase(key: str, label: str, noun_plural: str) -> str:
    if key == "all":
        return f"all {noun_plural}"
    lower = label.lower()
    if noun_plural in lower or noun_plural.rstrip("s") in lower:
        return f"the {label}"
    return f"the {label} {noun_plural}"


class SetLightsTool(llm.Tool):
    """Turn lights on or off."""

    name = "set_lights"
    description = "Turn lights on or off."

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        keys = list(targets.keys())
        target_key = (
            vol.Optional("target") if default_target is not None else vol.Required("target")
        )
        self.parameters = vol.Schema(
            {
                target_key: vol.In(keys),
                vol.Required("state"): vol.In(["on", "off"]),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args.get("target") or self._default_target or "all"
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return {"error": f"Unknown light target '{target}'"}

        label = self._labels.get(target, target)
        phrase = _format_target_phrase(target, label, "lights")
        state = args["state"]
        service = "turn_off" if state == "off" else "turn_on"
        await hass.services.async_call(
            "light",
            service,
            {"entity_id": entity_ids},
            blocking=True,
            context=llm_context.context,
        )
        verb = "Turned off" if state == "off" else "Turned on"
        return _speech(f"{verb} {phrase}.")


class SetLightColorTool(llm.Tool):
    """Set the color of lights without changing brightness."""

    name = "set_light_color"
    description = "Set the color of lights."

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        keys = list(targets.keys())
        target_key = (
            vol.Optional("target") if default_target is not None else vol.Required("target")
        )
        self.parameters = vol.Schema(
            {
                target_key: vol.In(keys),
                vol.Required("color"): vol.In(list(COLOR_SERVICE_DATA.keys())),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args.get("target") or self._default_target or "all"
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return {"error": f"Unknown light target '{target}'"}

        color = args["color"]
        service_data: dict[str, Any] = {"entity_id": entity_ids}
        service_data.update(COLOR_SERVICE_DATA[color])
        await hass.services.async_call(
            "light",
            "turn_on",
            service_data,
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = _format_target_phrase(target, label, "lights")
        return _speech(f"Set {phrase} to {color.replace('_', ' ')}.")


class SetLightBrightnessTool(llm.Tool):
    """Set the brightness percentage of lights."""

    name = "set_light_brightness"
    description = "Set the brightness percentage of lights."

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        keys = list(targets.keys())
        target_key = (
            vol.Optional("target") if default_target is not None else vol.Required("target")
        )
        self.parameters = vol.Schema(
            {
                target_key: vol.In(keys),
                vol.Required("brightness"): vol.All(vol.Coerce(int), vol.Range(min=0, max=100)),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args.get("target") or self._default_target or "all"
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return {"error": f"Unknown light target '{target}'"}

        brightness = int(args["brightness"])
        await hass.services.async_call(
            "light",
            "turn_on",
            {"entity_id": entity_ids, "brightness_pct": brightness},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = _format_target_phrase(target, label, "lights")
        return _speech(f"Set {phrase} to {brightness}%.")


class SetThermostatModeTool(llm.Tool):
    """Set thermostat HVAC mode without changing temperature."""

    name = "set_thermostat_mode"
    description = "Set thermostat mode (heat, cool, auto, off)."

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        modes: list[str],
        default_target: str | None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        schema: dict[Any, Any] = {vol.Required("mode"): vol.In(modes[:MAX_ENUM_ITEMS])}
        if default_target is None:
            schema[vol.Required("target")] = vol.In(list(targets.keys()))
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args.get("target") or self._default_target
        entity_ids = self._targets.get(target) if target else None
        if not entity_ids:
            return {"error": f"Unknown thermostat target '{target}'"}

        mode = args["mode"]
        await hass.services.async_call(
            "climate",
            "set_hvac_mode",
            {"entity_id": entity_ids, "hvac_mode": mode},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, "thermostat")
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        return _speech(f"Set {phrase} to {mode}.")


class SetThermostatTemperatureTool(llm.Tool):
    """Set thermostat target temperature."""

    name = "set_thermostat_temperature"
    description = "Set thermostat target temperature in degrees."

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
        min_temp: float,
        max_temp: float,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        schema: dict[Any, Any] = {
            vol.Required("temperature"): vol.All(
                vol.Coerce(float), vol.Range(min=min_temp, max=max_temp)
            )
        }
        if default_target is None:
            schema[vol.Required("target")] = vol.In(list(targets.keys()))
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args.get("target") or self._default_target
        entity_ids = self._targets.get(target) if target else None
        if not entity_ids:
            return {"error": f"Unknown thermostat target '{target}'"}

        temperature = float(args["temperature"])
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": entity_ids, "temperature": temperature},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, "thermostat")
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        temp_str = str(int(temperature)) if temperature.is_integer() else str(temperature)
        return _speech(f"Set {phrase} to {temp_str} degrees.")


class SetSwitchTool(llm.Tool):
    """Turn switches or fans on or off."""

    name = "set_switch"
    description = "Turn a switch or fan on or off."

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        self.parameters = vol.Schema(
            {
                vol.Required("target"): vol.In(list(targets.keys())),
                vol.Required("state"): vol.In(["on", "off"]),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args["target"]
        state = args["state"]
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return {"error": f"Unknown switch target '{target}'"}

        service = "turn_on" if state == "on" else "turn_off"
        await hass.services.async_call(
            "homeassistant",
            service,
            {"entity_id": entity_ids},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = "all switches" if target == "all" else f"the {label}"
        verb = "Turned on" if state == "on" else "Turned off"
        return _speech(f"{verb} {phrase}.")


class SetCoverTool(llm.Tool):
    """Open, close, stop, or position covers/blinds/garage doors."""

    name = "set_cover"
    description = "Open, close, or stop blinds or covers."

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        self.parameters = vol.Schema(
            {
                vol.Required("target"): vol.In(list(targets.keys())),
                vol.Required("action"): vol.In(["open", "close", "stop"]),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        args = tool_input.tool_args
        target = args["target"]
        action = args["action"]
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return {"error": f"Unknown cover target '{target}'"}

        label = self._labels.get(target, target)
        phrase = "all covers" if target == "all" else f"the {label}"
        service_map = {"open": "open_cover", "close": "close_cover", "stop": "stop_cover"}
        service = service_map.get(action, "open_cover")
        await hass.services.async_call(
            "cover",
            service,
            {"entity_id": entity_ids},
            blocking=True,
            context=llm_context.context,
        )
        past = {"open": "Opened", "close": "Closed", "stop": "Stopped"}.get(action, "Updated")
        return _speech(f"{past} {phrase}.")


class GetStateTool(llm.Tool):
    """Query the current state of an exposed device or sensor."""

    name = "get_state"
    description = "Check the current status or temperature of a device or room."

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        keys = list(targets.keys())
        target_validator: Any = vol.In(keys) if keys and len(keys) <= MAX_ENUM_ITEMS else str
        self.parameters = vol.Schema({vol.Required("target"): target_validator})

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> JsonObjectType:
        target = str(tool_input.tool_args.get("target", "")).strip().lower()
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return {"error": f"No entity matched '{target}'"}

        parts: list[str] = []
        for eid in entity_ids[:4]:
            st = hass.states.get(eid)
            if st is None:
                continue
            name = str(st.attributes.get("friendly_name") or eid)
            unit = st.attributes.get("unit_of_measurement")
            if eid.startswith("climate."):
                cur = st.attributes.get("current_temperature")
                sp = st.attributes.get("temperature")
                desc = f"{name} is set to {st.state}"
                if sp is not None:
                    desc += f" at {sp} degrees"
                if cur is not None:
                    desc += f", currently {cur} degrees"
                parts.append(desc + ".")
            elif unit:
                parts.append(f"{name} is {st.state} {unit}.")
            else:
                parts.append(f"{name} is {st.state}.")
        if not parts:
            return _speech("I could not read that state.")
        return _speech(" ".join(parts))


class QuickwahAssistAPI(llm.API):
    """Small-model-optimized Home Assistant LLM API with single-purpose enum-constrained tools."""

    async def async_get_api_instance(self, llm_context: llm.LLMContext) -> llm.APIInstance:
        assistant = llm_context.assistant or "conversation"

        satellite_area: str | None = None
        if llm_context.device_id:
            dev_reg = dr.async_get(self.hass)
            area_reg = ar.async_get(self.hass)
            dev = dev_reg.async_get(llm_context.device_id)
            if dev and dev.area_id:
                area = area_reg.async_get_area(dev.area_id)
                if area and area.name:
                    satellite_area = area.name.strip()

        tools: list[llm.Tool] = []

        # 1. Lights: split into on/off, color, and brightness so optional args are never hallucinated.
        light_targets, light_labels = _build_domain_targets(
            self.hass, assistant, ("light",), include_all=True
        )
        if light_targets:
            default_light = (
                satellite_area.lower()
                if satellite_area and satellite_area.lower() in light_targets
                else None
            )
            tools.append(SetLightsTool(light_targets, light_labels, default_light))
            tools.append(SetLightColorTool(light_targets, light_labels, default_light))
            tools.append(SetLightBrightnessTool(light_targets, light_labels, default_light))

        # 2. Climate / Thermostat: split into mode and temperature.
        climate_targets, climate_labels = _build_domain_targets(
            self.hass, assistant, ("climate",), include_all=False
        )
        if climate_targets:
            modes: list[str] = []
            min_temp = 50.0
            max_temp = 90.0
            for eids in climate_targets.values():
                for eid in eids:
                    st = self.hass.states.get(eid)
                    if st is not None:
                        for m in st.attributes.get("hvac_modes") or []:
                            if isinstance(m, str) and m not in modes:
                                modes.append(m)
                        if isinstance(st.attributes.get("min_temp"), (int, float)):
                            min_temp = float(st.attributes["min_temp"])
                        if isinstance(st.attributes.get("max_temp"), (int, float)):
                            max_temp = float(st.attributes["max_temp"])
            if not modes:
                modes = list(DEFAULT_HVAC_MODES)
            default_climate = next(iter(climate_targets)) if len(climate_targets) == 1 else None
            tools.append(
                SetThermostatModeTool(climate_targets, climate_labels, modes, default_climate)
            )
            tools.append(
                SetThermostatTemperatureTool(
                    climate_targets, climate_labels, default_climate, min_temp, max_temp
                )
            )

        # 3. Switches & Fans
        switch_targets, switch_labels = _build_domain_targets(
            self.hass, assistant, ("switch", "fan"), include_all=False
        )
        if switch_targets:
            tools.append(SetSwitchTool(switch_targets, switch_labels))

        # 4. Covers
        cover_targets, cover_labels = _build_domain_targets(
            self.hass, assistant, ("cover",), include_all=False
        )
        if cover_targets:
            tools.append(SetCoverTool(cover_targets, cover_labels))

        # 5. State queries
        query_targets, query_labels = _build_domain_targets(
            self.hass,
            assistant,
            ("climate", "light", "switch", "fan", "cover", "lock", "sensor"),
            include_all=False,
        )
        if query_targets:
            tools.append(GetStateTool(query_targets, query_labels))

        prompt = "Control the smart home using the provided tools."
        if satellite_area:
            prompt += f" Current room: {satellite_area}."

        return llm.APIInstance(
            api=self,
            api_prompt=prompt,
            llm_context=llm_context,
            tools=tools,
        )
