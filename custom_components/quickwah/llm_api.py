"""Compact, enum-constrained Home Assistant LLM API for small local models."""

from __future__ import annotations

import re
from typing import Any, ClassVar

import probatio as vol
from homeassistant.components.homeassistant.exposed_entities import async_should_expose
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er
from homeassistant.helpers import llm

MAX_ENUM_ITEMS = 12

_INTEGRATION = "quickwah"
_WRITE_ANNOTATIONS = llm.ToolAnnotations(
    read_only=False,
    destructive=False,
    idempotent=True,
    open_world=False,
)
_READ_ANNOTATIONS = llm.ToolAnnotations(
    read_only=True,
    destructive=False,
    idempotent=True,
    open_world=False,
)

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
    "warm white": {"color_temp_kelvin": 2700},
    "cool white": {"color_temp_kelvin": 5000},
}

DEFAULT_HVAC_MODES: list[str] = ["heat", "cool", "heat cool", "auto", "off"]

_HVAC_MODE_TO_SPOKEN: dict[str, str] = {
    "heat_cool": "heat cool",
    "fan_only": "fan only",
}
_SPOKEN_TO_HVAC_MODE: dict[str, str] = {
    "heat cool": "heat_cool",
    "fan only": "fan_only",
}


def _hvac_mode_to_spoken(mode: str) -> str:
    cleaned = mode.strip().lower()
    return _HVAC_MODE_TO_SPOKEN.get(cleaned, cleaned.replace("_", " "))


def _spoken_to_hvac_mode(mode: str) -> str:
    cleaned = mode.strip().lower()
    return _SPOKEN_TO_HVAC_MODE.get(cleaned, cleaned)


def _normalize_hvac_modes(modes: list[str]) -> list[str]:
    spoken: list[str] = []
    for raw in modes:
        if not isinstance(raw, str) or not raw.strip():
            continue
        label = _hvac_mode_to_spoken(raw)
        if label not in spoken:
            spoken.append(label)
        if len(spoken) >= MAX_ENUM_ITEMS:
            break
    return spoken or list(DEFAULT_HVAC_MODES)


def _normalize_color_key(color: Any) -> str | None:
    if not isinstance(color, str):
        return None
    normalized = color.strip().lower().replace("_", " ")
    return normalized if normalized in COLOR_SERVICE_DATA else None


def _speech(text: str) -> llm.ToolResult:
    return llm.ToolResult(data={"result": text, "speech": {"plain": {"speech": text}}})


def _error(message: str) -> llm.ToolResult:
    return llm.ToolResult(data={"error": message}, error=True)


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
    entities_first: bool = False,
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

    def _add_areas() -> None:
        for key in sorted(by_area):
            if len(targets) >= MAX_ENUM_ITEMS:
                break
            if key not in targets:
                disp, eids = by_area[key]
                targets[key] = eids
                labels[key] = disp

    def _add_entities() -> None:
        for key, disp, eid in sorted(by_entity):
            if len(targets) >= MAX_ENUM_ITEMS:
                break
            if key not in targets:
                targets[key] = [eid]
                labels[key] = disp

    if entities_first:
        _add_entities()
        _add_areas()
    else:
        _add_areas()
        _add_entities()

    return targets, labels


def _format_target_phrase(key: str, label: str, noun_plural: str) -> str:
    if key == "all":
        return f"all {noun_plural}"
    lower = label.lower()
    if noun_plural in lower or noun_plural.rstrip("s") in lower:
        return f"the {label}"
    return f"the {label} {noun_plural}"


def _resolve_area_target(
    raw_target: Any,
    targets: dict[str, list[str]],
    default_target: str | None,
) -> str | None:
    if isinstance(raw_target, str) and raw_target.strip():
        candidate = raw_target.strip().lower()
        if candidate == "everywhere":
            candidate = "all"
        return candidate
    if default_target and default_target in targets:
        return default_target
    if "all" in targets:
        return "all"
    return next(iter(targets), None)


def _format_temp(value: float) -> str:
    return str(int(value)) if float(value).is_integer() else f"{value:g}"


def _select_tool_name(
    obj_id: str,
    colliding_prefixes: tuple[str, ...],
    used_names: set[str],
) -> str:
    """Derive a collision-free `set_<suffix>` name so select helpers never hijack core tools."""
    slug = obj_id.strip("_")
    for prefix in colliding_prefixes:
        if slug.startswith(prefix) and len(slug) > len(prefix):
            stripped = slug[len(prefix) :].lstrip("_")
            if stripped and f"set_{stripped}" not in used_names:
                slug = stripped
                break
    candidate = f"set_{slug}"
    if candidate in used_names:
        candidate = f"select_{obj_id.strip('_')}"
    return candidate


class SetLightsTool(llm.Tool):
    """Turn lights on or off, or set an explicit brightness percentage or color."""

    name = "set_lights"
    title = "Set Lights"
    description = (
        "Turn lights on/off, or set brightness % or color "
        "(e.g. 'turn off kitchen lights', 'set bedroom to 50%'). "
        "Not for numberless dim/brighten."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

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
        room_keys = [k for k in keys if k != "all"]
        room_alt = "|".join(re.escape(k) for k in room_keys)
        room_prefix = (
            rf"(?:the\s+|all\s+|all\s+the\s+|every\s+|my\s+)?(?:(?:{room_alt})\s+)?"
            if room_alt
            else r"(?:the\s+|all\s+|all\s+the\s+|every\s+|my\s+)?"
        )
        color_or_pct = (
            r"(?:\b(?:on|off|red|green|blue|yellow|orange|purple|pink|cyan|magenta|"
            r"white|warm white|cool white)\b|\d+\s*%|\b\d+\s*percent\b)"
        )
        self.triggers: tuple[str, ...] = (
            rf"^(?![\s\S]*\b(and|then|also)\b)"
            rf"(?![\s\S]*\b(dim|dimmer|brighten|brighter|darker)\b)"
            rf"\s*(?:(?:turn|switch|set|make)\s+)?(?:(?:on|off)\s+)?"
            rf"{room_prefix}(?:lights?|lamps?|bulbs?)\s*"
            rf"(?:(?:on|off)\s*[.?!]*$|(?:to\s+)?{color_or_pct}[\s\S]*$)",
            rf"^(?![\s\S]*\b(and|then|also)\b)"
            rf"(?![\s\S]*\b(dim|dimmer|brighten|brighter|darker)\b)"
            rf"\s*(?:turn|switch|set|make)\s+(?:on|off)\s+"
            rf"{room_prefix}(?:lights?|lamps?|bulbs?)\s*[.?!]*$",
        )
        self.parameters = vol.Schema(
            {
                vol.Required(
                    "state",
                    default="on",
                    description="on or off. Brightness > 0 or a color means on.",
                ): vol.In(["on", "off"]),
                vol.Optional(
                    "area",
                    description="The room or light to control, or 'all' for every room.",
                ): vol.In(keys),
                vol.Optional(
                    "brightness",
                    description="Brightness percent 1-100, only when a number is stated.",
                ): vol.All(vol.Coerce(int), vol.Range(min=1, max=100)),
                vol.Optional(
                    "color",
                    description="Light color; include only when named.",
                ): vol.In(list(COLOR_SERVICE_DATA.keys())),
            }
        )
        self.parameter_info: dict[str, dict[str, Any]] = {
            "state": {
                "description": "on or off. Brightness > 0 or a color means on.",
                "default": "on",
            },
            "area": {
                "description": "The room or light to control, or 'all' for every room.",
            },
            "brightness": {
                "description": "Brightness percent 1-100, only when a number is stated.",
                "minimum": 1,
                "maximum": 100,
            },
            "color": {
                "description": "Light color; include only when named.",
            },
        }

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = _resolve_area_target(args.get("area"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown light target '{target}'")

        label = self._labels.get(target, target)
        phrase = _format_target_phrase(target, label, "lights")
        state = args.get("state") or args.get("action")
        brightness = (
            args.get("brightness") if args.get("brightness") is not None else args.get("level")
        )
        color_key = _normalize_color_key(args.get("color"))

        has_color = color_key is not None
        positive_brightness = brightness is not None and int(brightness) > 0
        if (state == "off" and not has_color and not positive_brightness) or (
            brightness is not None and int(brightness) <= 0
        ):
            await hass.services.async_call(
                "light",
                "turn_off",
                {"entity_id": entity_ids},
                blocking=True,
                context=llm_context.context,
            )
            return _speech(f"Turned {phrase} off.")

        service_data: dict[str, Any] = {"entity_id": entity_ids}
        if brightness is not None:
            service_data["brightness_pct"] = int(brightness)
        if color_key is not None:
            service_data.update(COLOR_SERVICE_DATA[color_key])

        await hass.services.async_call(
            "light",
            "turn_on",
            service_data,
            blocking=True,
            context=llm_context.context,
        )

        if color_key and brightness is not None:
            return _speech(f"Set {phrase} to {color_key} at {brightness}%.")
        if color_key:
            return _speech(f"Set {phrase} to {color_key}.")
        if brightness is not None:
            return _speech(f"Set {phrase} to {brightness}%.")
        return _speech(f"Turned {phrase} on.")


class AdjustLightsTool(llm.Tool):
    """Dim or brighten lights without a specific percentage."""

    name = "adjust_lights"
    title = "Adjust Lights"
    description = (
        "Dim or brighten lights without a percentage (too dark -> brighten; too bright -> dim)."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION
    triggers: tuple[str, ...] = (
        r"^(?![\s\S]*\b(and|then|also)\b)(?![\s\S]*\d)[\s\S]*"
        r"\b(dim|dimmer|brighten|brighter|darker|(more|less) light|"
        r"lights? (up|down)|too (dark|bright)|it'?s dark|(raise|lower) the lights?)\b",
    )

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
        self.parameters = vol.Schema(
            {
                vol.Required(
                    "direction",
                    description="brighten when dark or too dark; dim when bright or too bright.",
                ): vol.In(["dim", "brighten"]),
                vol.Optional(
                    "area",
                    description="The room or light to adjust, or 'all'.",
                ): vol.In(keys),
            }
        )
        self.parameter_info: dict[str, dict[str, Any]] = {
            "direction": {
                "description": "brighten when dark or too dark; dim when bright or too bright.",
            },
            "area": {
                "description": "The room or light to adjust, or 'all'.",
            },
        }

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        direction = str(args.get("direction") or "").strip().lower()
        if direction not in ("dim", "brighten"):
            return _error(f"Unknown light direction '{direction}'")

        target = _resolve_area_target(args.get("area"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown light target '{target}'")

        current_pcts: list[int] = []
        for eid in entity_ids:
            st = hass.states.get(eid)
            if st is None or st.state != "on":
                continue
            raw_b = st.attributes.get("brightness")
            if isinstance(raw_b, (int, float)):
                current_pcts.append(max(1, min(100, round(float(raw_b) * 100.0 / 255.0))))

        current_pct = round(sum(current_pcts) / len(current_pcts)) if current_pcts else 70
        new_pct = max(10, current_pct - 35) if direction == "dim" else min(100, current_pct + 35)

        await hass.services.async_call(
            "light",
            "turn_on",
            {"entity_id": entity_ids, "brightness_pct": new_pct},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = _format_target_phrase(target, label, "lights")
        verb = "Dimmed" if direction == "dim" else "Brightened"
        return _speech(f"{verb} {phrase} to {new_pct}%.")


class SetThermostatTool(llm.Tool):
    """Set thermostat target temperature (and optional HVAC mode)."""

    name = "set_thermostat"
    title = "Set Thermostat"
    description = (
        "Set thermostat to a numeric temperature (e.g. 'set thermostat to 68'). "
        "Not for mode-only or relative warmer/cooler."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        modes: list[str],
        default_target: str | None,
        min_temp: float,
        max_temp: float,
        include_area: bool | None = None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        self._min_temp = min_temp
        self._max_temp = max_temp
        spoken_modes = _normalize_hvac_modes(modes)
        schema: dict[Any, Any] = {
            vol.Required(
                "temperature",
                description="Target temperature in degrees.",
            ): vol.All(vol.Coerce(float), vol.Range(min=min_temp, max=max_temp)),
            vol.Optional(
                "mode",
                description="Optional HVAC mode when stated alongside temperature.",
            ): vol.In(spoken_modes),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "temperature": {
                "description": "Target temperature in degrees.",
                "minimum": min_temp,
                "maximum": max_temp,
            },
            "mode": {
                "description": "Optional HVAC mode when stated alongside temperature.",
            },
        }
        show_area = (default_target is None) if include_area is None else include_area
        if show_area:
            schema[
                vol.Optional(
                    "area",
                    description="The thermostat or room to control.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["area"] = {
                "description": "The thermostat or room to control.",
            }
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = _resolve_area_target(args.get("area"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown thermostat target '{target}'")

        label = self._labels.get(target, "thermostat")
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        mode = args.get("mode")
        temperature = args.get("temperature")

        if mode is not None:
            raw_mode = _spoken_to_hvac_mode(str(mode))
            await hass.services.async_call(
                "climate",
                "set_hvac_mode",
                {"entity_id": entity_ids, "hvac_mode": raw_mode},
                blocking=True,
                context=llm_context.context,
            )

        if temperature is not None:
            temp_val = float(temperature)
            if self._min_temp <= temp_val <= self._max_temp:
                await hass.services.async_call(
                    "climate",
                    "set_temperature",
                    {"entity_id": entity_ids, "temperature": temp_val},
                    blocking=True,
                    context=llm_context.context,
                )
            else:
                temperature = None

        mode_spoken = _hvac_mode_to_spoken(mode) if isinstance(mode, str) else None
        temp_str = _format_temp(float(temperature)) if isinstance(temperature, (int, float)) else ""
        if mode_spoken is not None and temperature is not None:
            return _speech(f"Set {phrase} to {mode_spoken} at {temp_str} degrees.")
        if mode_spoken is not None:
            return _speech(f"Set {phrase} to {mode_spoken}.")
        if temperature is not None:
            return _speech(f"Set {phrase} to {temp_str} degrees.")
        return _speech(f"Updated {phrase}.")


class SetThermostatModeTool(llm.Tool):
    """Set thermostat or AC HVAC mode without changing numeric temperature."""

    name = "set_thermostat_mode"
    title = "Set Thermostat Mode"
    description = (
        "Set thermostat or AC mode (e.g. 'set thermostat to cool', 'set to fan only'). "
        "Not for numeric temperatures."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        modes: list[str],
        default_target: str | None,
        include_area: bool | None = None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        spoken_modes = _normalize_hvac_modes(modes)
        escaped_modes = "|".join(re.escape(m) for m in spoken_modes)
        self.triggers: tuple[str, ...] = (
            rf"^(?![\s\S]*\b(and|then|also)\b)(?![\s\S]*\d)[\s\S]*"
            rf"\b(thermostat|hvac|ac|air conditioning|heating|cooling)\b[\s\S]*"
            rf"\b({escaped_modes})\b",
            r"^(?![\s\S]*\b(and|then|also)\b)(?![\s\S]*\d)[\s\S]*"
            r"\b(turn|switch)\s+off\b[\s\S]*"
            r"\b(thermostat|hvac|ac|air conditioning|heating|cooling)\b",
        )
        schema: dict[Any, Any] = {
            vol.Required("mode", description="HVAC mode to set."): vol.In(spoken_modes),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "mode": {"description": "HVAC mode to set."},
        }
        show_area = (default_target is None) if include_area is None else include_area
        if show_area:
            schema[
                vol.Optional(
                    "area",
                    description="The thermostat or room to control.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["area"] = {
                "description": "The thermostat or room to control.",
            }
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = _resolve_area_target(args.get("area"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown thermostat target '{target}'")

        raw_mode = _spoken_to_hvac_mode(str(args["mode"]))
        await hass.services.async_call(
            "climate",
            "set_hvac_mode",
            {"entity_id": entity_ids, "hvac_mode": raw_mode},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, "thermostat")
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        return _speech(f"Set {phrase} to {_hvac_mode_to_spoken(raw_mode)}.")


class AdjustThermostatTool(llm.Tool):
    """Make the home warmer or cooler relative to the current setpoint."""

    name = "adjust_thermostat"
    title = "Adjust Thermostat"
    description = (
        "Make the home warmer or cooler relative to current setpoint "
        "(e.g. 'make it warmer', 'make it cooler'). Not for exact numbers."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION
    triggers: tuple[str, ...] = (
        r"^(?![\s\S]*\b(and|then|also)\b)"
        r"(?![\s\S]*\b(lights?|lamps?|bulbs?|colou?r|white)\b)"
        r"(?![\s\S]*\d)[\s\S]*"
        r"\b(warmer|cooler|colder|hotter|too (cold|hot|warm|chilly)|"
        r"turn (up|down) the (heat|ac|air|thermostat|temp|temperature)|"
        r"(raise|lower) the (heat|thermostat|temp|temperature))\b",
    )

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
        min_temp: float,
        max_temp: float,
        include_area: bool | None = None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        self._min_temp = min_temp
        self._max_temp = max_temp
        schema: dict[Any, Any] = {
            vol.Required(
                "direction",
                description="warmer to raise temperature, cooler to lower it.",
            ): vol.In(["warmer", "cooler"]),
            vol.Optional(
                "degrees",
                default=2,
                description="Degrees to change by, only when stated.",
            ): vol.All(vol.Coerce(int), vol.Range(min=1, max=10)),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "direction": {
                "description": "warmer to raise temperature, cooler to lower it.",
            },
            "degrees": {
                "description": "Degrees to change by, only when stated.",
                "default": 2,
                "minimum": 1,
                "maximum": 10,
            },
        }
        show_area = (default_target is None) if include_area is None else include_area
        if show_area:
            schema[
                vol.Optional(
                    "area",
                    description="The thermostat or room to adjust.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["area"] = {
                "description": "The thermostat or room to adjust.",
            }
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        direction = str(args.get("direction") or "").strip().lower()
        if direction not in ("warmer", "cooler"):
            return _error(f"Unknown thermostat direction '{direction}'")

        target = _resolve_area_target(args.get("area"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown thermostat target '{target}'")

        raw_degrees = args.get("degrees", 2)
        delta = max(1, min(10, abs(int(raw_degrees))))
        signed_delta = delta if direction == "warmer" else -delta

        current: float | None = None
        for eid in entity_ids:
            st = hass.states.get(eid)
            if st is None:
                continue
            sp = st.attributes.get("temperature")
            if isinstance(sp, (int, float)):
                current = float(sp)
                break
            cur = st.attributes.get("current_temperature")
            if isinstance(cur, (int, float)):
                current = float(cur)
                break
        if current is None:
            current = (self._min_temp + self._max_temp) / 2.0

        new_temp = max(self._min_temp, min(self._max_temp, current + signed_delta))
        await hass.services.async_call(
            "climate",
            "set_temperature",
            {"entity_id": entity_ids, "temperature": new_temp},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, "thermostat")
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        return _speech(f"Set {phrase} to {_format_temp(new_temp)} degrees.")


class SetSwitchTool(llm.Tool):
    """Turn switches or fans on or off."""

    name = "set_switch"
    title = "Set Switch"
    description = (
        "Turn a switch, outlet, or fan on or off (e.g. 'turn on the coffee maker'). "
        "Not for lights, blinds, locks, or thermostat."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        self.parameters = vol.Schema(
            {
                vol.Required("target", description="The switch or fan to control."): vol.In(
                    list(targets.keys())
                ),
                vol.Required("state", description="on or off."): vol.In(["on", "off"]),
            }
        )
        self.parameter_info: dict[str, dict[str, Any]] = {
            "target": {"description": "The switch or fan to control."},
            "state": {"description": "on or off."},
        }
        escaped = "|".join(re.escape(k) for k in targets if k != "all")
        self.triggers: tuple[str, ...] = (
            (
                rf"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*"
                rf"\b(turn|switch)\s+(on|off)\b[\s\S]*\b({escaped})\b",
                rf"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\b({escaped})\b[\s\S]*\b(on|off)\b",
            )
            if escaped
            else ()
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = args["target"]
        state = args["state"]
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return _error(f"Unknown switch target '{target}'")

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
        return _speech(f"Turned {phrase} {state}.")


class SetCoverTool(llm.Tool):
    """Open, close, or stop covers/blinds/garage doors."""

    name = "set_cover"
    title = "Set Cover"
    description = (
        "Open, close, or stop blinds, shades, or garage doors "
        "(e.g. 'open living room blinds'). Not for lights or locks."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        self.parameters = vol.Schema(
            {
                vol.Required(
                    "target", description="The blinds, shade, or door to control."
                ): vol.In(list(targets.keys())),
                vol.Required("action", description="open, close, or stop."): vol.In(
                    ["open", "close", "stop"]
                ),
            }
        )
        self.parameter_info: dict[str, dict[str, Any]] = {
            "target": {"description": "The blinds, shade, or door to control."},
            "action": {"description": "open, close, or stop."},
        }
        escaped_covers = "|".join(re.escape(k) for k in targets if k != "all")
        self.triggers: tuple[str, ...] = (
            (
                rf"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*"
                rf"\b(open|close|stop)\b[\s\S]*\b({escaped_covers})\b",
            )
            if escaped_covers
            else ()
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = args["target"]
        action = args["action"]
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return _error(f"Unknown cover target '{target}'")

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


class SetLockTool(llm.Tool):
    """Lock or unlock exposed door locks."""

    name = "set_lock"
    title = "Set Lock"
    description = (
        "Lock or unlock a door lock (e.g. 'lock the front door', 'unlock back door'). "
        "Not for blinds, lights, or switches."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION
    triggers: tuple[str, ...] = (
        r"^(?![\s\S]*\b(and|then|also)\b)"
        r"(?![\s\S]*\b(blinds?|lights?|music)\b)"
        r"\s*(lock|unlock)\b",
    )

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        schema: dict[Any, Any] = {
            vol.Required("state", description="lock or unlock."): vol.In(["lock", "unlock"]),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "state": {"description": "lock or unlock."},
        }
        if default_target is None:
            schema[
                vol.Required(
                    "target",
                    description="The door lock to control, or 'all' for every lock.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["target"] = {
                "description": "The door lock to control, or 'all' for every lock.",
            }
        else:
            schema[
                vol.Optional(
                    "target",
                    default=default_target,
                    description="The door lock to control.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["target"] = {
                "description": "The door lock to control.",
                "default": default_target,
            }
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        state = str(args.get("state") or "").strip().lower()
        if state not in ("lock", "unlock"):
            return _error(f"Unknown lock state '{state}'")

        target = args.get("target") or self._default_target
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown lock target '{target}'")

        await hass.services.async_call(
            "lock",
            state,
            {"entity_id": entity_ids},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = "all locks" if target == "all" else f"the {label}"
        verb = "Locked" if state == "lock" else "Unlocked"
        return _speech(f"{verb} {phrase}.")


class RunSceneTool(llm.Tool):
    """Activate an exposed Home Assistant scene or script."""

    name = "run_scene"
    title = "Run Scene"
    description = (
        "Activate a smart home scene or routine (e.g. 'activate movie night', 'good morning'). "
        "Not for direct device control."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        self.parameters = vol.Schema(
            {
                vol.Required("name", description="The scene or routine to activate."): vol.In(
                    list(targets.keys())
                ),
            }
        )
        self.parameter_info: dict[str, dict[str, Any]] = {
            "name": {"description": "The scene or routine to activate."},
        }
        escaped_scenes = "|".join(re.escape(k) for k in targets)
        self.triggers: tuple[str, ...] = (
            (rf"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*\b({escaped_scenes})\b",)
            if escaped_scenes
            else ()
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        name = str(tool_input.tool_args.get("name") or "").strip().lower()
        entity_ids = self._targets.get(name)
        if not entity_ids:
            return _error(f"Unknown scene '{name}'")

        for eid in entity_ids:
            domain = eid.split(".", 1)[0]
            service_domain = "script" if domain == "script" else "scene"
            await hass.services.async_call(
                service_domain,
                "turn_on",
                {"entity_id": eid},
                blocking=True,
                context=llm_context.context,
            )
        label = self._labels.get(name, name)
        return _speech(f"Activated {label}.")


class ControlMediaTool(llm.Tool):
    """Control playback and volume on exposed media players."""

    name = "control_media"
    title = "Control Media"
    description = (
        "Control music or media playback and volume (e.g. 'pause the music', 'next song', "
        "'louder'). Not for lights or switches."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION
    triggers: tuple[str, ...] = (
        r"^(?![\s\S]*\b(and|then|also)\b)[\s\S]*"
        r"\b(pause|resume|skip|next (song|track)|previous (song|track)|"
        r"louder|quieter|volume (up|down)|stop (the )?(music|playback))\b",
    )

    _ACTION_TO_SERVICE: ClassVar[dict[str, str]] = {
        "pause": "media_pause",
        "resume": "media_play",
        "stop": "media_stop",
        "next": "media_next_track",
        "previous": "media_previous_track",
        "louder": "volume_up",
        "quieter": "volume_down",
    }

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
        include_target: bool | None = None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        schema: dict[Any, Any] = {
            vol.Required(
                "action",
                description=(
                    "Playback or volume action: pause, resume, stop, next, previous, "
                    "louder, or quieter."
                ),
            ): vol.In(list(self._ACTION_TO_SERVICE.keys())),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "action": {
                "description": (
                    "Playback or volume action: pause, resume, stop, next, previous, "
                    "louder, or quieter."
                ),
            },
        }
        show_target = (default_target is None) if include_target is None else include_target
        if show_target:
            schema[
                vol.Optional(
                    "target",
                    description="The speaker or media player to control.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["target"] = {
                "description": "The speaker or media player to control.",
            }
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        action = str(args.get("action") or "").strip().lower()
        service = self._ACTION_TO_SERVICE.get(action)
        if not service:
            return _error(f"Unknown media action '{action}'")

        target = _resolve_area_target(args.get("target"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown media target '{target}'")

        await hass.services.async_call(
            "media_player",
            service,
            {"entity_id": entity_ids},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = f"the {label}"
        speech_map = {
            "pause": f"Paused {phrase}.",
            "resume": f"Resumed {phrase}.",
            "stop": f"Stopped {phrase}.",
            "next": f"Skipped to the next track on {phrase}.",
            "previous": f"Went back to the previous track on {phrase}.",
            "louder": f"Turned up the volume on {phrase}.",
            "quieter": f"Turned down the volume on {phrase}.",
        }
        return _speech(speech_map[action])


class ControlVacuumTool(llm.Tool):
    """Start, stop, or dock an exposed robot vacuum."""

    name = "control_vacuum"
    title = "Control Vacuum"
    description = (
        "Start, stop, or dock a robot vacuum (e.g. 'start the vacuum', 'dock the vacuum'). "
        "Not for switches or media."
    )
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    _ACTION_TO_SERVICE: ClassVar[dict[str, str]] = {
        "start": "start",
        "stop": "stop",
        "dock": "return_to_base",
    }

    def __init__(
        self,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        default_target: str | None,
        include_target: bool | None = None,
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        schema: dict[Any, Any] = {
            vol.Required(
                "action",
                description="start to clean, stop to halt, or dock to return to base.",
            ): vol.In(["start", "stop", "dock"]),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "action": {
                "description": "start to clean, stop to halt, or dock to return to base.",
            },
        }
        show_target = (default_target is None) if include_target is None else include_target
        if show_target:
            schema[
                vol.Optional(
                    "target",
                    description="The vacuum to control.",
                )
            ] = vol.In(list(targets.keys()))
            self.parameter_info["target"] = {
                "description": "The vacuum to control.",
            }
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        action = str(args.get("action") or "").strip().lower()
        service = self._ACTION_TO_SERVICE.get(action)
        if not service:
            return _error(f"Unknown vacuum action '{action}'")

        target = _resolve_area_target(args.get("target"), self._targets, self._default_target)
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown vacuum target '{target}'")

        await hass.services.async_call(
            "vacuum",
            service,
            {"entity_id": entity_ids},
            blocking=True,
            context=llm_context.context,
        )
        label = self._labels.get(target, target)
        phrase = f"the {label}"
        if action == "start":
            return _speech(f"Started {phrase}.")
        if action == "stop":
            return _speech(f"Stopped {phrase}.")
        return _speech(f"Sent {phrase} to its dock.")


def _build_select_triggers(
    tool_name: str,
    labels: dict[str, str],
    options: list[str],
) -> tuple[str, ...]:
    """Build single-clause trigger regexes from a select helper's labels and options."""
    target_terms: list[str] = []
    for label in labels.values():
        cleaned = label.strip().lower()
        if cleaned and cleaned not in target_terms:
            target_terms.append(cleaned)

    suffix = ""
    if tool_name.startswith("set_"):
        suffix = tool_name[len("set_") :].replace("_", " ").strip().lower()
    elif tool_name.startswith("select_"):
        suffix = tool_name[len("select_") :].replace("_", " ").strip().lower()
    if suffix and suffix != "option" and suffix not in target_terms:
        target_terms.append(suffix)

    has_thermo_label = any("thermostat" in t or "temp" in t for t in target_terms)
    has_sensor_term = any("sensor" in t for t in target_terms)
    if has_thermo_label and has_sensor_term and "thermometer" not in target_terms:
        target_terms.append("thermometer")

    option_terms: list[str] = []
    for opt in options[:MAX_ENUM_ITEMS]:
        cleaned = opt.strip().lower()
        if cleaned and cleaned not in option_terms:
            option_terms.append(cleaned)

    if not target_terms or not option_terms:
        return ()

    escaped_targets = "|".join(re.escape(t) for t in target_terms)
    escaped_options = "|".join(re.escape(o) for o in option_terms)
    prefix = (
        r"^(?![\s\S]*\b(and|then|also)\b)"
        r"(?![\s\S]*\?\s*$)"
        r"(?!\s*(?:is|are|what|what's|whats|which|where|when|why|who|how|does|do|did|can|check)\b)"
    )
    return (
        rf"{prefix}[\s\S]*\b({escaped_targets})\b[\s\S]*\b({escaped_options})\b",
        rf"{prefix}[\s\S]*\b({escaped_options})\b[\s\S]*\b({escaped_targets})\b",
    )


class SelectOptionTool(llm.Tool):
    """Select an option on an exposed select or input_select entity."""

    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(
        self,
        tool_name: str,
        targets: dict[str, list[str]],
        labels: dict[str, str],
        options: list[str],
        default_target: str | None,
    ) -> None:
        self.name = tool_name
        self.title = tool_name.replace("_", " ").title()
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        names_hint = ", ".join(list(labels.values())[:4])
        opts_hint = ", ".join(options[:6])
        self.description = (
            f"Set {names_hint} to one of: {opts_hint} "
            f"(e.g. 'set {names_hint.lower()} to {options[0]}'). "
            "Never use this for lights, thermostat temperature/mode, locks, or switches."
        )
        schema: dict[Any, Any] = {
            vol.Required("option", description="Option value to select."): vol.In(
                options[:MAX_ENUM_ITEMS]
            ),
        }
        self.parameter_info: dict[str, dict[str, Any]] = {
            "option": {"description": "Option value to select."},
        }
        if default_target is None:
            schema[vol.Required("target", description="The selector entity to update.")] = vol.In(
                list(targets.keys())
            )
            self.parameter_info["target"] = {"description": "The selector entity to update."}
        self.parameters = vol.Schema(schema)
        self.triggers: tuple[str, ...] = _build_select_triggers(tool_name, labels, options)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = args.get("target") or self._default_target
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown selector target '{target}'")

        option = str(args["option"])
        for eid in entity_ids:
            domain = eid.split(".", 1)[0]
            service_domain = "input_select" if domain == "input_select" else "select"
            await hass.services.async_call(
                service_domain,
                "select_option",
                {"entity_id": eid, "option": option},
                blocking=True,
                context=llm_context.context,
            )
        label = self._labels.get(target, target)
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        return _speech(f"Set {phrase} to {option}.")


class GetStateTool(llm.Tool):
    """Query the current state of an exposed device or sensor."""

    name = "get_state"
    title = "Get State"
    description = (
        "Check current device status, temperature, lock state, or weather "
        "(e.g. 'what is the weather?'). Never use to control devices."
    )
    annotations = _READ_ANNOTATIONS
    integration = _INTEGRATION

    def __init__(self, targets: dict[str, list[str]], labels: dict[str, str]) -> None:
        self._targets = targets
        self._labels = labels
        keys = list(targets.keys())
        target_validator: Any = vol.In(keys) if keys and len(keys) <= MAX_ENUM_ITEMS else str
        self.parameters = vol.Schema(
            {
                vol.Required(
                    "target", description="The device, room, or weather to check."
                ): target_validator
            }
        )
        self.parameter_info: dict[str, dict[str, Any]] = {
            "target": {"description": "The device, room, or weather to check."},
        }
        escaped_targets = "|".join(re.escape(k) for k in keys)
        target_part = f"{escaped_targets}|" if escaped_targets else ""
        self.triggers: tuple[str, ...] = (
            rf"^(?![\s\S]*\b(and|then|also)\b)\s*(is|are|what's|what is|whats|how (warm|cold|hot))\b"
            rf"[\s\S]*\b({target_part}temp|temperature|thermostat|weather|outside|"
            rf"lights?|doors?|locks?|locked|blinds?|music|playing|vacuum|status|state)\b",
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        target = str(tool_input.tool_args.get("target", "")).strip().lower()
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return _error(f"No entity matched '{target}'")

        parts: list[str] = []
        light_states: list[str] = []
        for eid in entity_ids:
            st = hass.states.get(eid)
            if st is None:
                continue
            if eid.startswith("light."):
                light_states.append(st.state)
                continue
            if len(parts) >= 3:
                continue
            name = str(st.attributes.get("friendly_name") or eid)
            unit = st.attributes.get("unit_of_measurement")
            if eid.startswith("weather."):
                temp = st.attributes.get("temperature")
                temp_unit = st.attributes.get("temperature_unit") or "degrees"
                cond = st.state.replace("_", " ").replace("-", " ")
                if temp is not None:
                    parts.append(f"Outside is {temp} {temp_unit} and {cond}.")
                else:
                    parts.append(f"Outside is {cond}.")
            elif eid.startswith("climate."):
                cur = st.attributes.get("current_temperature")
                sp = st.attributes.get("temperature")
                mode_spoken = _hvac_mode_to_spoken(st.state)
                desc = f"{name} is set to {mode_spoken}"
                if sp is not None:
                    desc += f" at {sp} degrees"
                if cur is not None:
                    desc += f", currently {cur} degrees"
                parts.append(desc + ".")
            elif eid.startswith("lock."):
                parts.append(f"{name} is {st.state.replace('_', ' ')}.")
            elif eid.startswith("cover."):
                pos = st.attributes.get("current_position")
                if isinstance(pos, (int, float)) and 0 < pos < 100:
                    parts.append(f"{name} is {st.state.replace('_', ' ')} at {int(pos)}%.")
                else:
                    parts.append(f"{name} is {st.state.replace('_', ' ')}.")
            elif eid.startswith("media_player."):
                media_title = st.attributes.get("media_title")
                if st.state == "playing" and isinstance(media_title, str) and media_title.strip():
                    parts.append(f"{name} is playing {media_title.strip()}.")
                else:
                    parts.append(f"{name} is {st.state.replace('_', ' ')}.")
            elif eid.startswith("vacuum."):
                battery = st.attributes.get("battery_level")
                state_spoken = st.state.replace("_", " ")
                if isinstance(battery, (int, float)):
                    parts.append(f"{name} is {state_spoken} ({int(battery)}% battery).")
                else:
                    parts.append(f"{name} is {state_spoken}.")
            elif unit:
                parts.append(f"{name} is {st.state} {unit}.")
            else:
                parts.append(f"{name} is {st.state.replace('_', ' ')}.")
        if light_states:
            label = self._labels.get(target, target)
            phrase = _format_target_phrase(target, label, "lights")
            phrase = phrase[0].upper() + phrase[1:]
            on_count = sum(1 for s in light_states if s == "on")
            if on_count == 0:
                parts.append(f"{phrase} are off.")
            elif on_count == len(light_states):
                parts.append(f"{phrase} are on.")
            else:
                parts.append(f"{on_count} of {len(light_states)} {label} lights are on.")
        if not parts:
            return _speech("I could not read that state.")
        return _speech(" ".join(parts))


class QuickwahAssistAPI(llm.API):
    """Small-model-optimized Home Assistant LLM API with enum-constrained tools."""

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

        # 1. Lights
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
            tools.append(AdjustLightsTool(light_targets, light_labels, default_light))

        # Precompute domain targets so select helpers strip colliding domain prefixes.
        climate_targets, climate_labels = _build_domain_targets(
            self.hass, assistant, ("climate",), include_all=False, entities_first=True
        )
        switch_targets, switch_labels = _build_domain_targets(
            self.hass, assistant, ("switch", "fan"), include_all=False, entities_first=True
        )
        cover_targets, cover_labels = _build_domain_targets(
            self.hass, assistant, ("cover",), include_all=False, entities_first=True
        )
        lock_targets, lock_labels = _build_domain_targets(
            self.hass, assistant, ("lock",), include_all=True, entities_first=True
        )
        scene_targets, scene_labels = _build_domain_targets(
            self.hass, assistant, ("scene", "script"), include_all=False, entities_first=True
        )
        media_targets, media_labels = _build_domain_targets(
            self.hass, assistant, ("media_player",), include_all=False, entities_first=True
        )
        vacuum_targets, vacuum_labels = _build_domain_targets(
            self.hass, assistant, ("vacuum",), include_all=False, entities_first=True
        )

        # 1b. Select / Input Select helpers (registered before climate with colliding domain
        #     prefixes stripped, e.g. `thermostat_sensor` -> `set_sensor`, so Needle 3 routes
        #     HVAC commands to `set_thermostat` and sensor commands to `set_sensor`).
        ent_reg_sel = er.async_get(self.hass)
        exposed_selects: list[tuple[str, str, list[str]]] = []
        for state in self.hass.states.async_all():
            eid = state.entity_id
            if eid.split(".", 1)[0] not in ("select", "input_select"):
                continue
            if not async_should_expose(self.hass, assistant, eid):
                continue
            opts = [o for o in (state.attributes.get("options") or []) if isinstance(o, str)]
            if not opts:
                continue
            ent = ent_reg_sel.async_get(eid)
            disp = (
                _entity_display_name(self.hass, ent)
                if ent is not None
                else str(state.attributes.get("friendly_name") or eid)
            )
            exposed_selects.append((eid, disp, opts))

        if 1 <= len(exposed_selects) <= 3:
            colliding_prefixes_list: list[str] = []
            used_names: set[str] = {"get_state"}
            if light_targets:
                colliding_prefixes_list.extend(("lights_", "light_"))
                used_names.update({"set_lights", "adjust_lights"})
            if climate_targets:
                colliding_prefixes_list.append("thermostat_")
                used_names.update({"set_thermostat", "set_thermostat_mode", "adjust_thermostat"})
            if switch_targets:
                colliding_prefixes_list.extend(("switch_", "fan_"))
                used_names.add("set_switch")
            if cover_targets:
                colliding_prefixes_list.append("cover_")
                used_names.add("set_cover")
            if lock_targets:
                colliding_prefixes_list.append("lock_")
                used_names.add("set_lock")
            if scene_targets:
                colliding_prefixes_list.extend(("scene_", "script_"))
                used_names.add("run_scene")
            if media_targets:
                colliding_prefixes_list.append("media_")
                used_names.add("control_media")
            if vacuum_targets:
                colliding_prefixes_list.append("vacuum_")
                used_names.add("control_vacuum")
            colliding_prefixes = tuple(colliding_prefixes_list)
            for eid, disp, opts in exposed_selects:
                obj_id = eid.split(".", 1)[-1]
                tool_name = _select_tool_name(obj_id, colliding_prefixes, used_names)
                used_names.add(tool_name)
                key = disp.lower()
                tools.append(
                    SelectOptionTool(tool_name, {key: [eid]}, {key: disp}, opts, default_target=key)
                )
        elif exposed_selects:
            select_targets = {
                disp.lower(): [eid] for eid, disp, _ in exposed_selects[:MAX_ENUM_ITEMS]
            }
            select_labels = {disp.lower(): disp for _, disp, _ in exposed_selects[:MAX_ENUM_ITEMS]}
            all_opts: list[str] = []
            for _, _, opts in exposed_selects:
                for opt in opts:
                    if opt not in all_opts:
                        all_opts.append(opt)
            if all_opts:
                tools.append(
                    SelectOptionTool(
                        "select_option",
                        select_targets,
                        select_labels,
                        all_opts,
                        default_target=None,
                    )
                )

        # 2. Climate / Thermostat
        if climate_targets:
            modes: list[str] = []
            min_temp = 50.0
            max_temp = 90.0
            unique_eids: set[str] = set()
            for eids in climate_targets.values():
                for eid in eids:
                    unique_eids.add(eid)
                    st = self.hass.states.get(eid)
                    if st is not None:
                        for m in st.attributes.get("hvac_modes") or []:
                            if isinstance(m, str) and m not in modes:
                                modes.append(m)
                        if isinstance(st.attributes.get("min_temp"), (int, float)):
                            min_temp = float(st.attributes["min_temp"])
                        if isinstance(st.attributes.get("max_temp"), (int, float)):
                            max_temp = float(st.attributes["max_temp"])
            spoken_modes = _normalize_hvac_modes(modes)
            include_climate_area = len(unique_eids) > 1
            default_climate = (
                satellite_area.lower()
                if satellite_area and satellite_area.lower() in climate_targets
                else (next(iter(climate_targets)) if len(unique_eids) == 1 else None)
            )
            tools.append(
                SetThermostatTool(
                    climate_targets,
                    climate_labels,
                    spoken_modes,
                    default_climate,
                    min_temp,
                    max_temp,
                    include_area=include_climate_area,
                )
            )
            tools.append(
                SetThermostatModeTool(
                    climate_targets,
                    climate_labels,
                    spoken_modes,
                    default_climate,
                    include_area=include_climate_area,
                )
            )
            tools.append(
                AdjustThermostatTool(
                    climate_targets,
                    climate_labels,
                    default_climate,
                    min_temp,
                    max_temp,
                    include_area=include_climate_area,
                )
            )

        # 3. Switches & Fans
        if switch_targets:
            tools.append(SetSwitchTool(switch_targets, switch_labels))

        # 4. Covers
        if cover_targets:
            tools.append(SetCoverTool(cover_targets, cover_labels))

        # 5. Locks
        if lock_targets:
            unique_lock_eids = {eid for eids in lock_targets.values() for eid in eids}
            default_lock = next(iter(lock_targets)) if len(unique_lock_eids) == 1 else None
            tools.append(SetLockTool(lock_targets, lock_labels, default_lock))

        # 6. Scenes & Scripts
        if scene_targets:
            tools.append(RunSceneTool(scene_targets, scene_labels))

        # 7. Media Players
        if media_targets:
            unique_media_eids = {eid for eids in media_targets.values() for eid in eids}
            include_media_target = len(unique_media_eids) > 1
            default_media = (
                satellite_area.lower()
                if satellite_area and satellite_area.lower() in media_targets
                else (next(iter(media_targets)) if len(unique_media_eids) == 1 else None)
            )
            tools.append(
                ControlMediaTool(
                    media_targets,
                    media_labels,
                    default_media,
                    include_target=include_media_target,
                )
            )

        # 8. Vacuums
        if vacuum_targets:
            unique_vac_eids = {eid for eids in vacuum_targets.values() for eid in eids}
            include_vac_target = len(unique_vac_eids) > 1
            default_vacuum = (
                satellite_area.lower()
                if satellite_area and satellite_area.lower() in vacuum_targets
                else (next(iter(vacuum_targets)) if len(unique_vac_eids) == 1 else None)
            )
            tools.append(
                ControlVacuumTool(
                    vacuum_targets,
                    vacuum_labels,
                    default_vacuum,
                    include_target=include_vac_target,
                )
            )

        # 9. State queries: expose climate and weather entities first, then areas.
        query_targets: dict[str, list[str]] = {}
        query_labels: dict[str, str] = {}
        clim_t, clim_l = _build_domain_targets(
            self.hass, assistant, ("climate",), include_all=False, entities_first=True
        )
        for k, eids in clim_t.items():
            if len(query_targets) >= MAX_ENUM_ITEMS:
                break
            query_targets[k] = list(eids)
            query_labels[k] = clim_l[k]

        for state in self.hass.states.async_all():
            if state.entity_id.startswith("weather.") and async_should_expose(
                self.hass, assistant, state.entity_id
            ):
                for alias in ("weather", "outside"):
                    if len(query_targets) < MAX_ENUM_ITEMS and alias not in query_targets:
                        query_targets[alias] = [state.entity_id]
                        query_labels[alias] = alias
                break

        ent_reg = er.async_get(self.hass)
        dev_reg = dr.async_get(self.hass)
        area_reg = ar.async_get(self.hass)
        area_entities: dict[str, tuple[str, list[str]]] = {}
        for dom_pass in (
            ("climate", "sensor"),
            ("light", "switch", "fan", "cover", "lock", "media_player", "vacuum"),
        ):
            for state in self.hass.states.async_all():
                eid = state.entity_id
                if eid.split(".", 1)[0] not in dom_pass:
                    continue
                if not async_should_expose(self.hass, assistant, eid):
                    continue
                ent = ent_reg.async_get(eid)
                if ent is None:
                    continue
                area_name = _entity_area_name(ent, dev_reg, area_reg)
                if not area_name:
                    continue
                key = area_name.lower()
                if key not in area_entities:
                    area_entities[key] = (area_name, [])
                if eid not in area_entities[key][1]:
                    area_entities[key][1].append(eid)
        for key in sorted(area_entities):
            if len(query_targets) >= MAX_ENUM_ITEMS:
                break
            if key not in query_targets:
                disp, eids = area_entities[key]
                query_targets[key] = eids
                query_labels[key] = disp

        if query_targets:
            tools.append(GetStateTool(query_targets, query_labels))

        prompt = f"location: {satellite_area}" if satellite_area else ""

        return llm.APIInstance(
            api=self,
            api_prompt=prompt,
            llm_context=llm_context,
            tools=tools,
        )
