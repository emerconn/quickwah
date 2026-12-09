"""Update platform for Quickwah integration and running Quickwah services."""

from __future__ import annotations

import asyncio
import contextlib
import io
import json
import logging
import re
import shutil
import stat
import tarfile
import tempfile
import zipfile
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path, PurePosixPath
from typing import Any, Literal

import aiohttp
from homeassistant.components.update import UpdateEntity, UpdateEntityFeature
from homeassistant.config_entries import ConfigEntry
from homeassistant.const import CONF_HOST, CONF_PORT, CONF_URL
from homeassistant.core import HomeAssistant
from homeassistant.exceptions import HomeAssistantError
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import issue_registry as ir
from homeassistant.helpers.aiohttp_client import async_get_clientsession
from homeassistant.helpers.entity_platform import AddConfigEntryEntitiesCallback
from homeassistant.helpers.update_coordinator import (
    CoordinatorEntity,
    DataUpdateCoordinator,
)

from .const import (
    AGENT_PROBE_TIMEOUT_SECONDS,
    DOMAIN,
    GITHUB_ARCHIVE_URL_TEMPLATE,
    GITHUB_INTEGRATION_ZIP_URL_TEMPLATE,
    GITHUB_RELEASES_LATEST_URL,
    RELEASE_SUMMARY_MAX_CHARS,
    RESTART_REQUIRED_ISSUE_ID,
    UPDATE_ARCHIVE_MAX_BYTES,
    UPDATE_DOWNLOAD_TIMEOUT_SECONDS,
    UPDATE_REQUEST_TIMEOUT_SECONDS,
    UPDATE_SCAN_INTERVAL_HOURS,
    WYOMING_PROBE_TIMEOUT_SECONDS,
)
from .conversation import normalize_agent_base_url

_LOGGER = logging.getLogger(__name__)

_SEMVER_EXACT_RE = re.compile(r"^\d+\.\d+\.\d+$")
_WYOMING_MAX_DATA_BYTES = 256 * 1024
_COMPONENT_SUBPATH = ("custom_components", "quickwah")

ServiceKind = Literal["agent", "stt", "tts"]
ComponentKind = Literal["integration", "agent", "stt", "tts"]

_SERVICE_TITLES: dict[ServiceKind, str] = {
    "agent": "Quickwah Agent",
    "stt": "Quickwah STT",
    "tts": "Quickwah TTS",
}

_DEVICE_NAMES: dict[ComponentKind, str] = {
    "integration": "Integration",
    "agent": "Agent",
    "stt": "STT",
    "tts": "TTS",
}


@dataclass(slots=True)
class QuickwahUpdateData:
    """Snapshot of installed Quickwah integration/service versions and latest release."""

    integration_version: str | None = None
    agent_version: str | None = None
    agent_endpoint: str | None = None
    stt_version: str | None = None
    stt_endpoint: str | None = None
    tts_version: str | None = None
    tts_endpoint: str | None = None
    latest_version: str | None = None
    release_url: str | None = None
    release_notes: str | None = None
    release_summary: str | None = None
    restart_required: bool = False


def normalize_version(raw: str | None) -> str | None:
    """Strip whitespace and a leading 'v' from a version string."""
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith(("v", "V")):
        cleaned = cleaned[1:]
    return cleaned or None


def is_valid_semver(version: str | None) -> bool:
    """Return True if version is a strict MAJOR.MINOR.PATCH string."""
    return bool(version and _SEMVER_EXACT_RE.match(version))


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


def _component_dir() -> Path:
    """Return the installed custom_components/quickwah directory path."""
    return Path(__file__).resolve().parent


def _read_manifest_version(component_dir: Path | None = None) -> str | None:
    """Read the installed custom_components/quickwah version from manifest.json."""
    manifest_path = (component_dir or _component_dir()) / "manifest.json"
    try:
        data = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return normalize_version(str(data.get("version") or ""))


def _discover_wyoming_endpoints(
    hass: HomeAssistant,
) -> tuple[tuple[str, int] | None, tuple[str, int] | None]:
    """Find configured Home Assistant Wyoming entries for Quickwah STT and TTS."""
    stt_endpoint: tuple[str, int] | None = None
    tts_endpoint: tuple[str, int] | None = None

    config_entries = getattr(hass, "config_entries", None)
    if config_entries is None or not hasattr(config_entries, "async_entries"):
        return (None, None)

    for entry in config_entries.async_entries("wyoming"):
        data = getattr(entry, "data", None) or {}
        host = str(data.get(CONF_HOST) or "").strip()
        raw_port = data.get(CONF_PORT)
        if not host or raw_port is None:
            continue
        try:
            port = int(raw_port)
        except (TypeError, ValueError):
            continue
        if port <= 0:
            continue

        title = str(getattr(entry, "title", "") or "").strip().lower()
        if stt_endpoint is None and (
            "quickwah-stt" in title
            or "whistle" in title
            or ("quickwah" in title and "stt" in title)
        ):
            stt_endpoint = (host, port)
        elif tts_endpoint is None and (
            "quickwah-tts" in title or "kitten" in title or ("quickwah" in title and "tts" in title)
        ):
            tts_endpoint = (host, port)

    return (stt_endpoint, tts_endpoint)


async def async_probe_wyoming_info(
    host: str,
    port: int,
    timeout: float = WYOMING_PROBE_TIMEOUT_SECONDS,
) -> dict[str, Any] | None:
    """Send a Wyoming describe event over TCP and return the parsed info payload."""
    writer: asyncio.StreamWriter | None = None
    try:
        reader, conn_writer = await asyncio.wait_for(
            asyncio.open_connection(host, port),
            timeout=timeout,
        )
        writer = conn_writer
        conn_writer.write(b'{"type":"describe"}\n')
        await asyncio.wait_for(conn_writer.drain(), timeout=timeout)
        header_line = await asyncio.wait_for(reader.readline(), timeout=timeout)
        if not header_line:
            return None
        header = json.loads(header_line.decode("utf-8"))
        if not isinstance(header, dict) or header.get("type") != "info":
            return None

        data_length = int(header.get("data_length") or 0)
        if data_length < 0 or data_length > _WYOMING_MAX_DATA_BYTES:
            return None
        if data_length > 0:
            raw_data = await asyncio.wait_for(
                reader.readexactly(data_length),
                timeout=timeout,
            )
            payload = json.loads(raw_data.decode("utf-8"))
        else:
            payload = header.get("data")
        return payload if isinstance(payload, dict) else None
    except Exception as err:
        _LOGGER.debug("Could not probe Wyoming info at %s:%s: %s", host, port, err)
        return None
    finally:
        if writer is not None:
            writer.close()
            with contextlib.suppress(Exception):
                await asyncio.wait_for(writer.wait_closed(), timeout=1.0)


def _extract_wyoming_service_version(
    info: dict[str, Any] | None,
    kind: Literal["asr", "tts"],
) -> str | None:
    """Extract the Quickwah version string from a Wyoming info payload."""
    if not isinstance(info, dict):
        return None
    programs = info.get(kind)
    if not isinstance(programs, list) or not programs:
        return None

    preferred_names = ("quickwah-stt", "whistle") if kind == "asr" else ("quickwah-tts", "kitten")
    for prog in programs:
        if not isinstance(prog, dict):
            continue
        name = str(prog.get("name") or "").lower()
        if any(token in name for token in preferred_names):
            ver = normalize_version(
                str(prog.get("version")) if prog.get("version") is not None else None
            )
            if ver:
                return ver

    first = programs[0]
    if isinstance(first, dict) and first.get("version") is not None:
        return normalize_version(str(first.get("version")))
    return None


def _extract_component_rel_parts(member_name: str) -> tuple[str, ...] | None:
    """Return relative path parts inside custom_components/quickwah/ or None."""
    raw_path = PurePosixPath(member_name)
    if raw_path.is_absolute():
        return None
    parts = raw_path.parts
    if any(part in ("", ".", "..") for part in parts):
        return None
    # Expected archive structure: <repo>-<tag>/custom_components/quickwah/<rel...>
    if len(parts) < 4 or parts[1:3] != _COMPONENT_SUBPATH:
        return None
    return parts[3:]


def _extract_zip_rel_parts(member_name: str) -> tuple[str, ...] | None:
    """Return validated relative path parts for an entry inside quickwah-ha-integration.zip."""
    if "\\" in member_name:
        return None
    raw_path = PurePosixPath(member_name)
    if raw_path.is_absolute():
        return None
    parts = raw_path.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        return None
    return parts


def _validate_and_swap_staging(
    staging_dir: Path,
    target_dir: Path,
    extracted_files: int,
) -> str:
    """Validate staged manifest.json and atomically swap staging_dir into target_dir."""
    if extracted_files == 0:
        raise HomeAssistantError(
            "Release archive did not contain custom_components/quickwah files."
        )

    manifest_path = staging_dir / "manifest.json"
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except Exception as err:
        raise HomeAssistantError(
            f"Downloaded Quickwah archive is missing a valid manifest.json: {err}"
        ) from err

    if not isinstance(manifest, dict) or manifest.get("domain") != DOMAIN:
        raise HomeAssistantError("Downloaded manifest.json domain does not match quickwah.")

    installed_version = normalize_version(str(manifest.get("version") or ""))
    if not installed_version:
        raise HomeAssistantError("Downloaded manifest.json is missing a valid version.")

    parent_dir = target_dir.parent
    backup_dir: Path | None = None
    swapped = False
    try:
        backup_dir = Path(tempfile.mkdtemp(prefix=".quickwah-backup-", dir=parent_dir))
        backup_dir.rmdir()
        if target_dir.exists():
            target_dir.rename(backup_dir)
        staging_dir.rename(target_dir)
        swapped = True
        if backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
        return installed_version
    except Exception:
        if (
            not swapped
            and backup_dir is not None
            and backup_dir.exists()
            and not target_dir.exists()
        ):
            backup_dir.rename(target_dir)
        raise


def _install_zip_to_component_dir(
    archive_bytes: bytes,
    target_dir: Path,
) -> str:
    """Safely extract quickwah-ha-integration.zip and swap it into target_dir."""
    staging_dir = Path(tempfile.mkdtemp(prefix=".quickwah-update-", dir=target_dir.parent))
    try:
        staging_root = staging_dir.resolve()
        extracted_files = 0
        total_bytes = 0
        with zipfile.ZipFile(io.BytesIO(archive_bytes), mode="r") as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                mode = info.external_attr >> 16
                if stat.S_ISLNK(mode):
                    raise HomeAssistantError(
                        f"Refusing to install symlink archive member: {info.filename}"
                    )
                rel_parts = _extract_zip_rel_parts(info.filename)
                if rel_parts is None:
                    raise HomeAssistantError(
                        f"Refusing to install unsafe archive member: {info.filename}"
                    )
                dest = staging_dir.joinpath(*rel_parts)
                dest_resolved = dest.resolve()
                if not dest_resolved.is_relative_to(staging_root):
                    raise HomeAssistantError(
                        f"Refusing to install archive member outside target: {info.filename}"
                    )
                with archive.open(info, mode="r") as src:
                    payload = src.read(UPDATE_ARCHIVE_MAX_BYTES + 1)
                total_bytes += len(payload)
                if total_bytes > UPDATE_ARCHIVE_MAX_BYTES:
                    raise HomeAssistantError(
                        "Extracted Quickwah archive exceeded maximum allowed size."
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
                extracted_files += 1

        return _validate_and_swap_staging(staging_dir, target_dir, extracted_files)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _install_archive_to_component_dir(
    archive_bytes: bytes,
    target_dir: Path,
) -> str:
    """Safely extract custom_components/quickwah from a release tarball and swap it in."""
    staging_dir = Path(tempfile.mkdtemp(prefix=".quickwah-update-", dir=target_dir.parent))
    try:
        staging_root = staging_dir.resolve()
        extracted_files = 0
        total_bytes = 0
        with tarfile.open(fileobj=io.BytesIO(archive_bytes), mode="r:gz") as archive:
            for member in archive.getmembers():
                rel_parts = _extract_component_rel_parts(member.name)
                if rel_parts is None:
                    continue
                if member.isdir():
                    continue
                if not member.isfile():
                    raise HomeAssistantError(
                        f"Refusing to install non-regular archive member: {member.name}"
                    )
                dest = staging_dir.joinpath(*rel_parts)
                dest_resolved = dest.resolve()
                if not dest_resolved.is_relative_to(staging_root):
                    raise HomeAssistantError(
                        f"Refusing to install archive member outside target: {member.name}"
                    )
                src = archive.extractfile(member)
                if src is None:
                    continue
                with src:
                    payload = src.read(UPDATE_ARCHIVE_MAX_BYTES + 1)
                total_bytes += len(payload)
                if total_bytes > UPDATE_ARCHIVE_MAX_BYTES:
                    raise HomeAssistantError(
                        "Extracted Quickwah archive exceeded maximum allowed size."
                    )
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(payload)
                extracted_files += 1

        return _validate_and_swap_staging(staging_dir, target_dir, extracted_files)
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)


def _clear_custom_components_cache(hass: HomeAssistant) -> None:
    """Clear HA's custom component cache if available so manifest updates are visible."""
    try:
        from homeassistant import loader

        clear_fn = getattr(loader, "async_clear_custom_components_cache", None)
        if callable(clear_fn):
            clear_fn(hass)
    except Exception:
        _LOGGER.debug("Could not clear Home Assistant custom_components cache", exc_info=True)


class QuickwahUpdateCoordinator(DataUpdateCoordinator[QuickwahUpdateData]):
    """Polls Quickwah integration manifest, running services, and GitHub Releases."""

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
        self._restart_required: bool = False
        self._cached_release: tuple[str | None, str | None, str | None, str | None] = (
            None,
            None,
            None,
            None,
        )

    async def _async_fetch_agent_version(
        self,
        session: aiohttp.ClientSession,
        base_url: str,
    ) -> str | None:
        """Read the live Quickwah Agent version from GET /healthz."""
        timeout = aiohttp.ClientTimeout(total=AGENT_PROBE_TIMEOUT_SECONDS)
        try:
            async with session.get(f"{base_url}/healthz", timeout=timeout) as resp:
                if resp.status != 200:
                    return None
                payload = await resp.json()
        except Exception as err:
            _LOGGER.debug(
                "Could not read Quickwah Agent version from %s/healthz: %s", base_url, err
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
        """Fetch installed integration + running service versions and latest GitHub Release."""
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
        agent_endpoint: str | None = None
        agent_version: str | None = None
        if raw_url:
            base_url = normalize_agent_base_url(raw_url)
            if base_url:
                agent_endpoint = base_url
                agent_version = await self._async_fetch_agent_version(session, base_url)

        stt_hp, tts_hp = _discover_wyoming_endpoints(self.hass)
        stt_endpoint: str | None = None
        stt_version: str | None = None
        if stt_hp is not None:
            stt_host, stt_port = stt_hp
            stt_endpoint = f"tcp://{stt_host}:{stt_port}"
            stt_info = await async_probe_wyoming_info(stt_host, stt_port)
            stt_version = _extract_wyoming_service_version(stt_info, "asr")

        tts_endpoint: str | None = None
        tts_version: str | None = None
        if tts_hp is not None:
            tts_host, tts_port = tts_hp
            tts_endpoint = f"tcp://{tts_host}:{tts_port}"
            tts_info = await async_probe_wyoming_info(tts_host, tts_port)
            tts_version = _extract_wyoming_service_version(tts_info, "tts")

        (
            latest,
            release_url,
            release_notes,
            release_summary,
        ) = await self._async_fetch_latest_release(
            session,
            self._integration_version or "unknown",
        )

        data = QuickwahUpdateData(
            integration_version=self._integration_version,
            agent_version=agent_version,
            agent_endpoint=agent_endpoint,
            stt_version=stt_version,
            stt_endpoint=stt_endpoint,
            tts_version=tts_version,
            tts_endpoint=tts_endpoint,
            latest_version=latest,
            release_url=release_url,
            release_notes=release_notes,
            release_summary=release_summary,
            restart_required=self._restart_required,
        )
        _sync_device_registry(self.hass, self.entry.entry_id, data)
        return data

    async def _async_download_bytes(
        self,
        session: aiohttp.ClientSession,
        url: str,
        headers: dict[str, str],
        timeout: aiohttp.ClientTimeout,
    ) -> tuple[int, bytes]:
        """Download up to UPDATE_ARCHIVE_MAX_BYTES from url, returning (status, bytes)."""
        async with session.get(url, headers=headers, timeout=timeout) as resp:
            if resp.status != 200:
                return (resp.status, b"")
            content = getattr(resp, "content", None)
            if content is not None and hasattr(content, "iter_chunked"):
                chunks = bytearray()
                async for chunk in content.iter_chunked(65536):
                    chunks.extend(chunk)
                    if len(chunks) > UPDATE_ARCHIVE_MAX_BYTES:
                        raise HomeAssistantError(
                            "Downloaded Quickwah archive exceeded maximum allowed size."
                        )
                return (200, bytes(chunks))
            archive_bytes = await resp.read()
            if len(archive_bytes) > UPDATE_ARCHIVE_MAX_BYTES:
                raise HomeAssistantError(
                    "Downloaded Quickwah archive exceeded maximum allowed size."
                )
            return (200, archive_bytes)

    async def async_install_integration(self, target_version: str) -> str:
        """Download and install custom_components/quickwah from the GitHub release asset."""
        normalized = normalize_version(target_version)
        if not is_valid_semver(normalized) or normalized is None:
            raise HomeAssistantError(f"Invalid Quickwah version: {target_version!r}")

        zip_url = GITHUB_INTEGRATION_ZIP_URL_TEMPLATE.format(version=normalized)
        tar_url = GITHUB_ARCHIVE_URL_TEMPLATE.format(version=normalized)
        headers = {"User-Agent": f"Quickwah-HomeAssistant/{self._integration_version or 'unknown'}"}
        timeout = aiohttp.ClientTimeout(total=UPDATE_DOWNLOAD_TIMEOUT_SECONDS)
        session = async_get_clientsession(self.hass)

        installer = _install_zip_to_component_dir
        try:
            status, archive_bytes = await self._async_download_bytes(
                session, zip_url, headers, timeout
            )
            if status == 404:
                _LOGGER.debug(
                    "Integration zip asset not found at %s (HTTP 404); falling back to source tarball",
                    zip_url,
                )
                installer = _install_archive_to_component_dir
                status, archive_bytes = await self._async_download_bytes(
                    session, tar_url, headers, timeout
                )
            if status != 200:
                raise HomeAssistantError(
                    f"Failed to download Quickwah v{normalized} archive (HTTP {status})."
                )
        except HomeAssistantError:
            raise
        except Exception as err:
            raise HomeAssistantError(
                f"Failed to download Quickwah v{normalized} archive: {err}"
            ) from err

        target_dir = _component_dir()
        if hasattr(self.hass, "async_add_executor_job"):
            installed_version = await self.hass.async_add_executor_job(
                installer,
                archive_bytes,
                target_dir,
            )
        else:
            installed_version = installer(archive_bytes, target_dir)

        _clear_custom_components_cache(self.hass)
        self._integration_version = installed_version
        self._restart_required = True

        current: QuickwahUpdateData = getattr(self, "data", None) or QuickwahUpdateData()
        updated = QuickwahUpdateData(
            integration_version=installed_version,
            agent_version=current.agent_version,
            agent_endpoint=current.agent_endpoint,
            stt_version=current.stt_version,
            stt_endpoint=current.stt_endpoint,
            tts_version=current.tts_version,
            tts_endpoint=current.tts_endpoint,
            latest_version=current.latest_version,
            release_url=current.release_url,
            release_notes=current.release_notes,
            release_summary=current.release_summary,
            restart_required=True,
        )
        if hasattr(self, "async_set_updated_data"):
            self.async_set_updated_data(updated)
        else:
            self.data = updated
        _sync_device_registry(self.hass, self.entry.entry_id, updated)

        ir.async_create_issue(
            self.hass,
            DOMAIN,
            RESTART_REQUIRED_ISSUE_ID,
            is_fixable=True,
            is_persistent=False,
            severity=ir.IssueSeverity.WARNING,
            translation_key=RESTART_REQUIRED_ISSUE_ID,
            translation_placeholders={"version": installed_version},
            data={"version": installed_version},
        )
        return installed_version


def _component_version(data: QuickwahUpdateData | None, component: ComponentKind) -> str | None:
    """Return the installed version for a specific Quickwah component."""
    if data is None:
        return None
    if component == "integration":
        return data.integration_version
    if component == "agent":
        return data.agent_version
    if component == "stt":
        return data.stt_version
    return data.tts_version


def _sync_device_registry(
    hass: HomeAssistant,
    entry_id: str,
    data: QuickwahUpdateData,
) -> None:
    """Keep each Quickwah service device name and sw_version synced."""
    get_reg = getattr(dr, "async_get", None)
    if not callable(get_reg):
        return
    try:
        dev_reg = get_reg(hass)
        by_ident = getattr(dev_reg, "async_get_device_by_identifier", None)
        for component, device_name in _DEVICE_NAMES.items():
            identifier = (DOMAIN, f"{entry_id}_{component}")
            if callable(by_ident):
                device = by_ident(identifier, entry_id)
            else:
                device = dev_reg.async_get_device(identifiers={identifier})
            if device is None:
                continue
            version = _component_version(data, component)
            sw_version = f"v{version}" if version else None
            if (
                getattr(device, "name", None) != device_name
                or getattr(device, "sw_version", None) != sw_version
            ):
                dev_reg.async_update_device(
                    device.id,
                    name=device_name,
                    sw_version=sw_version,
                )
    except Exception:
        _LOGGER.debug("Could not sync Quickwah device registry metadata", exc_info=True)


def _build_device_info(
    entry: ConfigEntry,
    component: ComponentKind,
    version: str | None = None,
) -> dr.DeviceInfo:
    """Return DeviceInfo for an individual Quickwah service device row."""
    sw_version = f"v{version}" if version else None
    return dr.DeviceInfo(
        identifiers={(DOMAIN, f"{entry.entry_id}_{component}")},
        name=_DEVICE_NAMES[component],
        manufacturer="Quickwah",
        sw_version=sw_version,
        entry_type=dr.DeviceEntryType.SERVICE,
    )


async def async_setup_entry(
    hass: HomeAssistant,
    config_entry: ConfigEntry,
    async_add_entities: AddConfigEntryEntitiesCallback,
) -> None:
    """Set up Quickwah integration and running service update entities."""
    coordinator = QuickwahUpdateCoordinator(hass, config_entry)
    await coordinator.async_config_entry_first_refresh()

    entities: list[UpdateEntity] = [
        QuickwahIntegrationUpdateEntity(coordinator, config_entry),
    ]
    data = coordinator.data
    merged = {**(config_entry.data or {}), **(config_entry.options or {})}
    if str(merged.get(CONF_URL) or "").strip() or (data and data.agent_endpoint):
        entities.append(QuickwahServiceUpdateEntity(coordinator, config_entry, "agent"))
    if data and data.stt_endpoint:
        entities.append(QuickwahServiceUpdateEntity(coordinator, config_entry, "stt"))
    if data and data.tts_endpoint:
        entities.append(QuickwahServiceUpdateEntity(coordinator, config_entry, "tts"))

    async_add_entities(entities)


class _BaseQuickwahUpdateEntity(CoordinatorEntity[QuickwahUpdateCoordinator], UpdateEntity):
    """Shared release metadata properties for Quickwah update entities."""

    _attr_has_entity_name = False

    def __init__(
        self,
        coordinator: QuickwahUpdateCoordinator,
        entry: ConfigEntry,
        component: ComponentKind,
    ) -> None:
        """Initialize shared coordinator and per-component service device metadata."""
        super().__init__(coordinator)
        version = _component_version(coordinator.data, component)
        self._attr_device_info = _build_device_info(entry, component, version)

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

    async def async_release_notes(self) -> str | None:
        """Return full markdown release notes for the latest GitHub Release."""
        data = self.coordinator.data
        return data.release_notes if data is not None else None


class QuickwahIntegrationUpdateEntity(_BaseQuickwahUpdateEntity):
    """Installable update entity for the Home Assistant Quickwah custom integration."""

    _attr_name = "Quickwah Integration"
    _attr_title = "Quickwah Integration"
    _attr_supported_features = UpdateEntityFeature.INSTALL | UpdateEntityFeature.RELEASE_NOTES

    def __init__(
        self,
        coordinator: QuickwahUpdateCoordinator,
        entry: ConfigEntry,
    ) -> None:
        """Initialize the Quickwah Integration update entity."""
        super().__init__(coordinator, entry, "integration")
        self._attr_unique_id = f"{entry.entry_id}_update_integration"

    @property
    def installed_version(self) -> str | None:
        """Return the installed custom_components/quickwah manifest version."""
        data = self.coordinator.data
        return data.integration_version if data is not None else None

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose component identity and pending-restart status."""
        data = self.coordinator.data
        return {
            "component": "integration",
            "restart_required": bool(data.restart_required) if data is not None else False,
        }

    async def async_install(
        self,
        version: str | None,
        backup: bool,
        **kwargs: Any,
    ) -> None:
        """Download and install the latest Quickwah HA integration from GitHub."""
        del backup, kwargs
        target = normalize_version(version) or self.latest_version
        if not target:
            raise HomeAssistantError("No target Quickwah version available to install.")

        self._attr_in_progress = True
        if getattr(self, "hass", None) is not None and hasattr(self, "async_write_ha_state"):
            self.async_write_ha_state()
        try:
            await self.coordinator.async_install_integration(target)
        finally:
            self._attr_in_progress = False
            if getattr(self, "hass", None) is not None and hasattr(self, "async_write_ha_state"):
                self.async_write_ha_state()


class QuickwahServiceUpdateEntity(_BaseQuickwahUpdateEntity):
    """Read-only diagnostic update entity for a running Quickwah container/service."""

    _attr_supported_features = UpdateEntityFeature.RELEASE_NOTES

    def __init__(
        self,
        coordinator: QuickwahUpdateCoordinator,
        entry: ConfigEntry,
        service: ServiceKind,
    ) -> None:
        """Initialize a Quickwah running-service update entity."""
        super().__init__(coordinator, entry, service)
        title = _SERVICE_TITLES[service]
        self._service: ServiceKind = service
        self._attr_name = title
        self._attr_title = title
        self._attr_unique_id = f"{entry.entry_id}_update_{service}"

    @property
    def installed_version(self) -> str | None:
        """Return the live version reported by this running Quickwah service."""
        data = self.coordinator.data
        if data is None:
            return None
        if self._service == "agent":
            return data.agent_version
        if self._service == "stt":
            return data.stt_version
        return data.tts_version

    @property
    def extra_state_attributes(self) -> dict[str, Any]:
        """Expose component identity and endpoint."""
        data = self.coordinator.data
        attrs: dict[str, Any] = {"component": self._service}
        if data is None:
            return attrs
        endpoint = (
            data.agent_endpoint
            if self._service == "agent"
            else data.stt_endpoint
            if self._service == "stt"
            else data.tts_endpoint
        )
        if endpoint is not None:
            attrs["endpoint"] = endpoint
        return attrs
