"""Quickwah Assist — compact, enum-constrained LLM API for small local models."""

from __future__ import annotations

from homeassistant.core import HomeAssistant
from homeassistant.helpers import llm
from homeassistant.helpers.typing import ConfigType

from .llm_api import QuickwahAssistAPI

DOMAIN = "quickwah_assist"


async def async_setup(hass: HomeAssistant, config: ConfigType) -> bool:
    """Register the Quickwah Assist LLM API."""
    api = QuickwahAssistAPI(
        hass=hass,
        id=DOMAIN,
        name="Quickwah Assist",
    )
    llm.async_register_api(hass, api)
    return True
