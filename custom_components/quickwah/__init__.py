"""Quickwah Assist — compact, enum-constrained LLM API for small local models."""

from __future__ import annotations

from collections.abc import Callable

from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from homeassistant.helpers.typing import ConfigType

from .const import DOMAIN
from .llm_api import QuickwahAssistAPI

_DATA_UNREGISTER = f"{DOMAIN}_unregister_api"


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


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Support legacy YAML configuration (`quickwah:` in configuration.yaml)."""
    if DOMAIN in config:
        _ensure_api_registered(hass)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up Quickwah from a config entry."""
    _ensure_api_registered(hass)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a Quickwah config entry."""
    _unregister_api(hass)
    return True
