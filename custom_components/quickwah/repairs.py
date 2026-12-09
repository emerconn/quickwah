"""Repairs flows for the Quickwah integration."""

from __future__ import annotations

from typing import Any

from homeassistant import data_entry_flow
from homeassistant.components.repairs import RepairsFlow
from homeassistant.core import HomeAssistant

from .const import RESTART_REQUIRED_ISSUE_ID


class QuickwahRestartRepairFlow(RepairsFlow):
    """Repair flow prompting the user to restart Home Assistant after updating Quickwah."""

    async def async_step_init(
        self,
        user_input: dict[str, Any] | None = None,
    ) -> data_entry_flow.FlowResult:
        """Start the restart confirmation step."""
        return await self.async_step_confirm(user_input)

    async def async_step_confirm(
        self,
        user_input: dict[str, Any] | None = None,
    ) -> data_entry_flow.FlowResult:
        """Confirm and restart Home Assistant."""
        if user_input is not None:
            await self.hass.services.async_call("homeassistant", "restart", blocking=False)
            return self.async_create_entry(data={})

        version = str((self.data or {}).get("version") or "latest")
        return self.async_show_form(
            step_id="confirm",
            description_placeholders={"version": version},
        )


async def async_create_fix_flow(
    hass: HomeAssistant,
    issue_id: str,
    data: dict[str, str | int | float | None] | None,
) -> RepairsFlow:
    """Create a repair flow for Quickwah issues."""
    if issue_id == RESTART_REQUIRED_ISSUE_ID:
        return QuickwahRestartRepairFlow()
    raise ValueError(f"Unsupported Quickwah repair issue: {issue_id}")
