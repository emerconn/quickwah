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
    "warm_white": {"color_temp_kelvin": 2700},
    "cool_white": {"color_temp_kelvin": 5000},
}

DEFAULT_HVAC_MODES = ["heat", "cool", "heat_cool", "auto", "off"]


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
    """Turn lights on or off, or set their brightness or color.

    Uses `action`, `area`, `brightness`, `color` (alphabetical order) with optional
    properties so Needle 3's GBNF decoder offers `action` and `brightness` before
    the 12-item `color` enum—preventing color hallucinations on on/off and dimming
    commands.
    """

    name = "set_lights"
    title = "Set Lights"
    description = "Turn lights on or off, or set their brightness (0-100) or color."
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
        self.parameters = vol.Schema(
            {
                vol.Optional("action"): vol.In(["on", "off"]),
                vol.Optional("area"): vol.In(keys),
                vol.Optional("brightness"): vol.All(vol.Coerce(int), vol.Range(min=0, max=100)),
                vol.Optional("color"): vol.In(list(COLOR_SERVICE_DATA.keys())),
            }
        )

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = args.get("area") or self._default_target or "all"
        entity_ids = self._targets.get(target)
        if not entity_ids:
            return _error(f"Unknown light target '{target}'")

        label = self._labels.get(target, target)
        phrase = _format_target_phrase(target, label, "lights")
        action = args.get("action") or args.get("state")
        brightness = (
            args.get("brightness") if args.get("brightness") is not None else args.get("level")
        )
        color = args.get("color")

        has_color = isinstance(color, str) and color in COLOR_SERVICE_DATA
        positive_brightness = brightness is not None and int(brightness) > 0
        if (action == "off" and not has_color and not positive_brightness) or (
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
        if color is not None and color in COLOR_SERVICE_DATA:
            service_data.update(COLOR_SERVICE_DATA[color])

        await hass.services.async_call(
            "light",
            "turn_on",
            service_data,
            blocking=True,
            context=llm_context.context,
        )

        color_spoken = color.replace("_", " ") if isinstance(color, str) else None
        if color_spoken and brightness is not None:
            return _speech(f"Set {phrase} to {color_spoken} at {brightness}%.")
        if color_spoken:
            return _speech(f"Set {phrase} to {color_spoken}.")
        if brightness is not None:
            return _speech(f"Set {phrase} to {brightness}%.")
        return _speech(f"Turned {phrase} on.")


class SetThermostatTool(llm.Tool):
    """Set thermostat target temperature and/or HVAC mode."""

    name = "set_thermostat"
    title = "Set Thermostat"
    description = "Set HVAC mode (heat, cool, auto, off) or target temperature in degrees."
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
    ) -> None:
        self._targets = targets
        self._labels = labels
        self._default_target = default_target
        self._min_temp = min_temp
        self._max_temp = max_temp
        schema: dict[Any, Any] = {
            vol.Optional("mode"): vol.In(modes[:MAX_ENUM_ITEMS]),
            vol.Optional("temperature"): vol.All(
                vol.Coerce(float), vol.Range(min=min_temp, max=max_temp)
            ),
        }
        if default_target is None:
            schema[vol.Optional("area")] = vol.In(list(targets.keys()))
        self.parameters = vol.Schema(schema)

    async def async_call(
        self,
        hass: HomeAssistant,
        tool_input: llm.ToolInput,
        llm_context: llm.LLMContext,
    ) -> llm.ToolResult:
        args = tool_input.tool_args
        target = args.get("area") or self._default_target
        entity_ids = self._targets.get(target) if target else None
        if not target or not entity_ids:
            return _error(f"Unknown thermostat target '{target}'")

        label = self._labels.get(target, "thermostat")
        phrase = f"the {label}" if not label.lower().startswith("the ") else label
        mode = args.get("mode")
        temperature = args.get("temperature")

        if mode is not None:
            await hass.services.async_call(
                "climate",
                "set_hvac_mode",
                {"entity_id": entity_ids, "hvac_mode": mode},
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

        mode_spoken = mode.replace("_", " ") if isinstance(mode, str) else None
        temp_str = (
            str(int(temperature))
            if isinstance(temperature, (int, float)) and float(temperature).is_integer()
            else str(temperature)
        )
        if mode_spoken is not None and temperature is not None:
            return _speech(f"Set {phrase} to {mode_spoken} at {temp_str} degrees.")
        if mode_spoken is not None:
            return _speech(f"Set {phrase} to {mode_spoken}.")
        if temperature is not None:
            return _speech(f"Set {phrase} to {temp_str} degrees.")
        return _speech(f"Updated {phrase}.")


class SetSwitchTool(llm.Tool):
    """Turn switches or fans on or off."""

    name = "set_switch"
    title = "Set Switch"
    description = "Turn a switch or fan on or off."
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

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
    description = "Open, close, or stop blinds or covers."
    annotations = _WRITE_ANNOTATIONS
    integration = _INTEGRATION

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
        self.description = f"Set {names_hint} to one of: {opts_hint}."
        schema: dict[Any, Any] = {
            vol.Required("option"): vol.In(options[:MAX_ENUM_ITEMS]),
        }
        if default_target is None:
            schema[vol.Required("target")] = vol.In(list(targets.keys()))
        self.parameters = vol.Schema(schema)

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
    description = "Check the current status, temperature, or weather."
    annotations = _READ_ANNOTATIONS
    integration = _INTEGRATION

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
                mode_spoken = st.state.replace("_", " ")
                desc = f"{name} is set to {mode_spoken}"
                if sp is not None:
                    desc += f" at {sp} degrees"
                if cur is not None:
                    desc += f", currently {cur} degrees"
                parts.append(desc + ".")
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

        # Precompute climate targets so select helpers strip colliding `thermostat_` prefixes.
        climate_targets, climate_labels = _build_domain_targets(
            self.hass, assistant, ("climate",), include_all=False, entities_first=True
        )
        switch_targets, switch_labels = _build_domain_targets(
            self.hass, assistant, ("switch", "fan"), include_all=False, entities_first=True
        )
        cover_targets, cover_labels = _build_domain_targets(
            self.hass, assistant, ("cover",), include_all=False, entities_first=True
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
                used_names.add("set_lights")
            if climate_targets:
                colliding_prefixes_list.append("thermostat_")
                used_names.add("set_thermostat")
            if switch_targets:
                colliding_prefixes_list.extend(("switch_", "fan_"))
                used_names.add("set_switch")
            if cover_targets:
                colliding_prefixes_list.append("cover_")
                used_names.add("set_cover")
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
            if not modes:
                modes = list(DEFAULT_HVAC_MODES)
            default_climate = next(iter(climate_targets)) if len(unique_eids) == 1 else None
            tools.append(
                SetThermostatTool(
                    climate_targets,
                    climate_labels,
                    modes,
                    default_climate,
                    min_temp,
                    max_temp,
                )
            )

        # 3. Switches & Fans
        if switch_targets:
            tools.append(SetSwitchTool(switch_targets, switch_labels))

        # 4. Covers
        if cover_targets:
            tools.append(SetCoverTool(cover_targets, cover_labels))

        # 5. State queries: expose climate and weather entities first, then areas.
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
        for dom_pass in (("climate", "sensor"), ("light", "switch", "fan", "cover", "lock")):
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

        prompt = "Control the smart home using the provided tools."
        if satellite_area:
            prompt += f" Current room: {satellite_area}."

        return llm.APIInstance(
            api=self,
            api_prompt=prompt,
            llm_context=llm_context,
            tools=tools,
        )
