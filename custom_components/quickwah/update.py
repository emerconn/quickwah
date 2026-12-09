"""Update platform for checking new Quickwah releases."""

from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

import aiohttp
from homeassistant.components.update import UpdateEntity, UpdateEntityFeature
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import (
    CoordinatorEntity,
    DataUpdateCoordinator,
)

from .const import (
    AGENT_PROBE_TIMEOUT_SECONDS,
    DOMAIN,
    GITHUB_RELEASES_LATEST_URL,
    RELEASE_SUMMARY_MAX_CHARS,
    UPDATE_REQUEST_TIMEOUT_SECONDS,
    UPDATE_SCAN_INTERVAL_HOURS,
)
from .conversation import normalize_agent_base_url

_LOGGER = logging.getLogger(__name__)

_SEMVER_RE = re.compile(r"^v?(\d+)\.(\d+)\.(\d+)")


@dataclass(slots=True)
class QuickwahUpdateData:
    """Snapshot of installed and latest Quickwah versions."""

    integration_version: str | None = None
    server_version: str | None = None
    latest_version: str | None = None
    release_url: str | None = None
    release_notes: str | None = None
    release_summary: str | None = None


def normalize_version(raw: str | None) -> str | None:
    """Strip whitespace and a leading 'v' from a version string."""
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith(("v", "V")):
        cleaned = cleaned[1:]
    return cleaned or None


def _version_sort_key(version: str) -> tuple[int, int, int, str] | None:
    """Parse a semver string into a comparable tuple."""
    match = _SEMVER_RE.match(version.strip())
    if not match:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)), version)


def pick_installed_version(
    integration_version: str | None,
    server_version: str | None,
) -> str | None:
    """Return the effective installed version (the older of integration and server).

    Reporting the older version ensures an update notification appears whenever
    either the Quickwah container/binary or the HA integration is behind.
    """
    integ = normalize_version(integration_version)
    srv = normalize_version(server_version)
    if integ and srv:
        k_integ = _version_sort_key(integ)
        k_srv = _version_sort_key(srv)
        if k_integ is not None and k_srv is not None:
            return srv if k_srv[:3] <= k_integ[:3] else integ
        return srv
    return srv or integ


def _summarize_release_notes(body: str | None) -> str | None:
    """Produce a concise plain-text summary capped for HA's release_summary field."""
    if not body:
        return None
    text = " ".join(line.strip() for line in body.splitlines() if line.strip())
    if not text:
        return None
    if len(text) <= RELEASE_SUMMARY_MAX_CHARS:
        return text
    return text[: RELEASE_SUMMARY_MAX_CHARS - 1].rstrip() + "…"


def _read_manifest_version() -> str | None:
    """Read the installed custom_components/quickwah version from manifest.json."""
    manifest_path = Path(__file__).with_name("manifest.json")
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return normalize_version(str(data.get("version") or ""))


class QuickwahUpdateCoordinator(DataUpdateCoordinator[QuickwahUpdateData]):
    """Polls local Quickwah server /healthz and GitHub Releases for update availability."""

    def __init__(self, hass: HomeAssistant, entry: ConfigEntry) -> None:
        """Initialize the Quickwah update coordinator."""
        super().__init__(
            hass,
            _LOGGER,
            config_entry=entry,
            name=f"{DOMAIN}_update",
            update_interval=timedelta(hours=UPDATE_SCAN_INTERVAL_HOURS),
        )
        self.entry = entry
        self._etag: str | None = None
        self._integration_version: str | None = None
        self._cached_release: tuple[str | None, str | None, str | None, str | None] = (
            None,
            None,
            None,
            None,
        )

    async def _async_fetch_server_version(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
    ) -> str | None:
        """Read the live Quickwah server version from GET /healthz."""
        timeout = aiohttp.ClientTimeout(total=AGENT_PROBE_TIMEOUT_SECONDS)
        try:
            async with session.get(f"{base_url}/healthz", timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                payload = await resp.json()
        except Exception as err:
            _LOGGER.debug(
                "Could not read Quickwah server version from %s/healthz: %s", base_url, err
            )
            return None
        if not isinstance(payload, dict):
            return None
        return normalize_version(
            str(payload.get("version")) if payload.get("version") is not None else None
        )

    async def _async_fetch_latest_release(
        self,
        session: aiohttp.ClientSession,
        user_agent_version: str,
    ) -> tuple[str | None, str | None, str | None, str | None]:
        """Fetch latest release metadata from GitHub Releases with ETag caching."""
        headers: dict[str, str] = {
            "Accept": "application/vnd.github+json",
            "User-Agent": f"Quickwah-HomeAssistant/{user_agent_version}",
        }
        if self._etag:
            headers["If-None-Match"] = self._etag

        timeout = aiohttp.ClientTimeout(total=UPDATE_REQUEST_TIMEOUT_SECONDS)
        try:
            async with session.get(
                GITHUB_RELEASES_LATEST_URL,
                headers=headers,
                timeout=timeout,
            ) as resp:
                if resp.status == 304:
                    return self._cached_release
                if resp.status != 200:
                    _LOGGER.debug(
                        "GitHub release check returned HTTP %s; keeping cached state",
                        resp.status,
                    )
                    return self._cached_release
                etag = resp.headers.get("ETag")
                if etag:
                    self._etag = etag
                payload = await resp.json()
        except Exception as err:
            _LOGGER.debug("Could not check GitHub for Quickwah updates: %s", err)
            return self._cached_release

        if not isinstance(payload, dict):
            return self._cached_release

        latest = normalize_version(str(payload.get("tag_name") or ""))
        url = str(payload.get("html_url") or "") or None
        notes = str(payload.get("body") or "") or None
        summary = _summarize_release_notes(notes)
        self._cached_release = (latest, url, notes, summary)
        return self._cached_release

    async def _async_update_data(self) -> QuickwahUpdateData:
        """Fetch installed (integration + server) and latest GitHub Release versions."""
        if self._integration_version is None:
            if hasattr(self.hass, "async_add_executor_job"):
                self._integration_version = await self.hass.async_add_executor_job(
                    _read_manifest_version
                )
            else:
                self._integration_version = _read_manifest_version()

        session = async_get_clientsession(self.hass)
        merged = {**(self.entry.data or {}), **(self.entry.options or {})}
        raw_url = str(merged.get(CONF_URL) or "").strip()
        server_version: str | None = None
        if raw_url:
            base_url = normalize_agent_base_url(raw_url)
            if base_url:
                server_version = await self._async_fetch_server_version(session, base_url)

        (
            latest,
            release_url,
            release_notes,
            release_summary,
        ) = await self._async_fetch_latest_release(
            session,
            self._integration_version or "unknown",
        )

        return QuickwahUpdateData(
            integration_version=self._integration_version,
            server_version=server_version,
            latest_version=latest,
            release_url=release_url,
            release_notes=release_notes,
            release_summary=release_summary,
        )


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up the Quickwah update entity."""
    coordinator = QuickwahUpdateCoordinator(hass, config_entry)
    await coordinator.async_config_entry_first_refresh()
    async_add_entities([QuickwahUpdateEntity(coordinator, config_entry)])


class QuickwahUpdateEntity(CoordinatorEntity[QuickwahUpdateCoordinator], UpdateEntity):
    """Update entity reporting when a newer Quickwah release is available."""

    _attr_has_entity_name = True
    _attr_name = None
    _attr_title = "Quickwah"
    _attr_supported_features = UpdateEntityFeature.RELEASE_NOTES

    def __init__(
        self,
        coordinator: QuickwahUpdateCoordinator,
        entry: ConfigEntry,
    ) -> None:
        """Initialize the Quickwah update entity."""
        super().__init__(coordinator)
        merged = {**(entry.data or {}), **(entry.options or {})}
        has_agent = bool(str(merged.get(CONF_URL) or "").strip())
        self._attr_unique_id = f"{entry.entry_id}_update"
        self._attr_device_info = dr.DeviceInfo(
            identifiers={(DOMAIN, entry.entry_id)},
            name="Quickwah Agent" if has_agent else "Quickwah",
            manufacturer="Quickwah",
            entry_type=dr.DeviceEntryType.SERVICE,
        )

    @property
    def installed_version(self) -> str | None:
        """Return the installed Quickwah version."""
        data = self.coordinator.data
        if data is None:
            return None
        return pick_installed_version(data.integration_version, data.server_version)

    @property
    def latest_version(self) -> str | None:
        """Return the latest Quickwah release version from GitHub."""
        data = self.coordinator.data
        return data.latest_version if data is not None else None

    @property
    def release_summary(self) -> str | None:
        """Return a short summary of the latest release."""
        data = self.coordinator.data
        return data.release_summary if data is not None else None

    @property
    def release_url(self) -> str | None:
        """Return the GitHub release URL."""
        data = self.coordinator.data
        return data.release_url if data is not None else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose individual server and integration versions for clarity."""
        data = self.coordinator.data
        if data is None:
            return {}
        attrs: dict[str, Any] = {}
        if data.integration_version is not None:
            attrs["integration_version"] = data.integration_version
        if data.server_version is not None:
            attrs["server_version"] = data.server_version
        return attrs

    async def async_release_notes(self) -> str | None:
        """Return full markdown release notes for the latest GitHub Release."""
        data = self.coordinator.data
        return data.release_notes if data is not None else None
