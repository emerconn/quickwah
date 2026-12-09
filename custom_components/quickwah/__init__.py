"""Quickwah Assist — compact LLM API, native Conversation Agent, and Assist Pipeline setup."""

from __future__ import annotations

from collections.abc import Callable

from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_URL, Platform
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er, llm
from homeassistant.helpers.typing import ConfigType

from .const import CONF_PENDING_PIPELINE, DOMAIN
from .llm_api import QuickwahAssistAPI
from .pipeline import async_apply_pipeline_config

PLATFORMS: list[Platform] = [Platform.CONVERSATION]

_DATA_UNREGISTER = f"{DOMAIN}_unregister_api"
_DATA_FORWARDED_ENTRIES = f"{DOMAIN}_forwarded_entries"


def _ensure_api_registered(hass: HomeAssistant) -> Callable[[], None]:
    """Register the Quickwah Assist LLM API once and return its unregister callback."""
    existing: Callable[[], None] | None = hass.data.get(_DATA_UNREGISTER)
    if existing is not None:
        return existing

    api = QuickwahAssistAPI(
        hass=hass,
        id=DOMAIN,
        name="Quickwah",
    )
    unregister = llm.async_register_api(hass, api)
    hass.data[_DATA_UNREGISTER] = unregister
    return unregister


def _unregister_api(hass: HomeAssistant) -> None:
    """Unregister the Quickwah Assist LLM API if registered."""
    unregister: Callable[[], None] | None = hass.data.pop(_DATA_UNREGISTER, None)
    if unregister is not None:
        unregister()


def _find_conversation_entity_id(hass: HomeAssistant, entry_id: str) -> str | None:
    """Look up the conversation entity_id registered for this config entry."""
    try:
        ent_reg = er.async_get(hass)
        for ent in er.async_entries_for_config_entry(ent_reg, entry_id):
            if ent.domain == "conversation":
                return ent.entity_id
    except Exception:
        return None
    return None


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Support legacy YAML configuration (`quickwah:` in configuration.yaml)."""
    if DOMAIN in config:
        _ensure_api_registered(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Quickwah LLM API, optional native Conversation Agent, and one-shot Pipeline."""
    _ensure_api_registered(hass)

    data = getattr(entry, "data", None) or {}
    options = getattr(entry, "options", None) or {}
    merged = {**data, **options}

    if str(merged.get(CONF_URL) or "").strip():
        await hass.config_entries.async_forward_entry_setups(entry, PLATFORMS)
        forwarded: set[str] = hass.data.setdefault(_DATA_FORWARDED_ENTRIES, set())
        forwarded.add(entry.entry_id)

    pending_pipeline = data.get(CONF_PENDING_PIPELINE)
    if isinstance(pending_pipeline, dict):
        conv_entity_id = _find_conversation_entity_id(hass, entry.entry_id)
        await async_apply_pipeline_config(hass, pending_pipeline, conv_entity_id)
        cleaned = dict(data)
        cleaned.pop(CONF_PENDING_PIPELINE, None)
        hass.config_entries.async_update_entry(entry, data=cleaned)

    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a Quickwah config entry."""
    forwarded: set[str] = hass.data.get(_DATA_FORWARDED_ENTRIES, set())
    unload_ok = True
    if entry.entry_id in forwarded:
        unload_ok = await hass.config_entries.async_unload_platforms(entry, PLATFORMS)
        if unload_ok:
            forwarded.discard(entry.entry_id)

    if unload_ok:
        _unregister_api(hass)
    return unload_ok
