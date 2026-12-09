"""Helpers for Assist Pipeline discovery and configuration."""

from __future__ import annotations

import logging
from typing import Any

from homeassistant.components import assist_pipeline
from homeassistant.components.assist_pipeline.const import DOMAIN as ASSIST_PIPELINE_DOMAIN
from homeassistant.core import HomeAssistant
from homeassistant.helpers import entity_registry as er

from .const import (
    CONF_LANGUAGE,
    CONF_PIPELINE_ACTION,
    CONF_PIPELINE_NAME,
    CONF_PREFER_LOCAL_INTENTS,
    CONF_SET_PREFERRED,
    CONF_STT_ENGINE,
    CONF_TARGET_PIPELINE,
    CONF_TTS_ENGINE,
    CONF_TTS_VOICE,
    DEFAULT_LANGUAGE,
    DEFAULT_PIPELINE_NAME,
    PIPELINE_ACTION_CREATE,
    PIPELINE_ACTION_SKIP,
    PIPELINE_ACTION_UPDATE,
)

_LOGGER = logging.getLogger(__name__)


def _list_domain_entities(hass: HomeAssistant, domain: str) -> list[tuple[str, str]]:
    """Return sorted (entity_id, display_name) pairs for a domain.

    Shows the entity's name cleanly without repeating the entity_id, appending
    ``(entity_id)`` only when two entities share the exact same display name.
    """
    raw_items: list[tuple[str, str]] = []
    seen: set[str] = set()

    for state in hass.states.async_all(domain):
        eid = state.entity_id
        seen.add(eid)
        label = str(state.attributes.get("friendly_name") or eid)
        raw_items.append((eid, label))

    ent_reg = er.async_get(hass)
    for entry in ent_reg.entities.values():
        if entry.domain == domain and entry.entity_id not in seen and not entry.disabled:
            label = entry.name or entry.original_name or entry.entity_id
            raw_items.append((entry.entity_id, label))

    raw_items.sort(key=lambda pair: pair[0])
    counts: dict[str, int] = {}
    for _, label in raw_items:
        counts[label] = counts.get(label, 0) + 1

    return [
        (eid, f"{label} ({eid})" if counts[label] > 1 else label)
        for eid, label in raw_items
    ]


def list_stt_entities(hass: HomeAssistant) -> list[tuple[str, str]]:
    """List available speech-to-text entities."""
    return _list_domain_entities(hass, "stt")


def list_tts_entities(hass: HomeAssistant) -> list[tuple[str, str]]:
    """List available text-to-speech entities."""
    return _list_domain_entities(hass, "tts")


def pick_preferred_entity(
    entities: list[tuple[str, str]],
    keywords: tuple[str, ...],
) -> str | None:
    """Pick the first entity whose ID or label contains one of the preferred keywords."""
    for kw in keywords:
        for eid, label in entities:
            if kw in eid.lower() or kw in label.lower():
                return eid
    return entities[0][0] if entities else None


def list_tts_voices(
    hass: HomeAssistant,
    tts_entity_id: str | None,
    language: str = DEFAULT_LANGUAGE,
) -> list[tuple[str, str]]:
    """Return available (voice_id, voice_name) pairs for a TTS entity, if supported."""
    if not tts_entity_id:
        return []
    try:
        from homeassistant.components.tts.helper import get_engine_instance

        engine = get_engine_instance(hass, tts_entity_id)
    except Exception:
        return []
    if engine is None or not hasattr(engine, "async_get_supported_voices"):
        return []
    try:
        voices = engine.async_get_supported_voices(language) or []
    except Exception:
        return []
    return [(v.voice_id, v.name) for v in voices]


def list_existing_pipelines(hass: HomeAssistant) -> list[tuple[str, str]]:
    """Return existing (pipeline_id, pipeline_name) pairs."""
    try:
        pipelines = assist_pipeline.async_get_pipelines(hass)
    except Exception:
        return []
    return [(p.id, p.name) for p in pipelines]


async def async_apply_pipeline_config(
    hass: HomeAssistant,
    cfg: dict[str, Any],
    conversation_entity_id: str | None,
) -> str | None:
    """Create or update an Assist Pipeline according to saved Config Flow settings.

    Returns the created/updated pipeline ID, or None if skipped/unavailable.
    """
    action = str(cfg.get(CONF_PIPELINE_ACTION) or PIPELINE_ACTION_SKIP)
    if action == PIPELINE_ACTION_SKIP:
        return None

    pipeline_data = hass.data.get(ASSIST_PIPELINE_DOMAIN)
    if pipeline_data is None:
        _LOGGER.warning(
            "assist_pipeline is not loaded; skipping automatic Quickwah pipeline setup"
        )
        return None

    pipeline_store = pipeline_data.pipeline_store
    language = str(cfg.get(CONF_LANGUAGE) or DEFAULT_LANGUAGE)
    conv_engine = conversation_entity_id or "conversation.home_assistant"
    conv_lang = "*" if conversation_entity_id else language
    stt_engine = cfg.get(CONF_STT_ENGINE) or None
    stt_lang = language if stt_engine else None
    tts_engine = cfg.get(CONF_TTS_ENGINE) or None
    tts_lang = language if tts_engine else None
    tts_voice = (cfg.get(CONF_TTS_VOICE) or None) if tts_engine else None
    prefer_local = bool(cfg.get(CONF_PREFER_LOCAL_INTENTS, False))
    set_preferred = bool(cfg.get(CONF_SET_PREFERRED, True))

    if action == PIPELINE_ACTION_UPDATE:
        target_id = cfg.get(CONF_TARGET_PIPELINE)
        pipelines = assist_pipeline.async_get_pipelines(hass)
        target = next((p for p in pipelines if p.id == target_id), None)
        if target is None and pipelines:
            target = pipelines[0]
        if target is not None:
            await assist_pipeline.async_update_pipeline(
                hass,
                target,
                language=language,
                conversation_engine=conv_engine,
                conversation_language=conv_lang,
                stt_engine=stt_engine,
                stt_language=stt_lang,
                tts_engine=tts_engine,
                tts_language=tts_lang,
                tts_voice=tts_voice,
                prefer_local_intents=prefer_local,
            )
            if set_preferred:
                pipeline_store.async_set_preferred_item(target.id)
            _LOGGER.info("Updated Assist pipeline '%s' (%s) for Quickwah", target.name, target.id)
            return target.id

    # Create a new pipeline (also fallback if target pipeline for update no longer exists).
    name = str(cfg.get(CONF_PIPELINE_NAME) or DEFAULT_PIPELINE_NAME).strip() or DEFAULT_PIPELINE_NAME
    created = await pipeline_store.async_create_item(
        {
            "name": name,
            "language": language,
            "conversation_engine": conv_engine,
            "conversation_language": conv_lang,
            "stt_engine": stt_engine,
            "stt_language": stt_lang,
            "tts_engine": tts_engine,
            "tts_language": tts_lang,
            "tts_voice": tts_voice,
            "wake_word_entity": None,
            "wake_word_id": None,
            "prefer_local_intents": prefer_local,
        }
    )
    if set_preferred:
        pipeline_store.async_set_preferred_item(created.id)
    _LOGGER.info("Created Assist pipeline '%s' (%s) for Quickwah", created.name, created.id)
    return created.id
