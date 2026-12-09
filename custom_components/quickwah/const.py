"""Constants for the Quickwah integration."""

from __future__ import annotations

DOMAIN = "quickwah"

CONF_SETUP_WYOMING = "setup_wyoming"
CONF_SETUP_PIPELINE = "setup_pipeline"

CONF_STT_HOST = "stt_host"
CONF_STT_PORT = "stt_port"
CONF_TTS_HOST = "tts_host"
CONF_TTS_PORT = "tts_port"

CONF_PENDING_PIPELINE = "pending_pipeline"
CONF_PIPELINE_ACTION = "pipeline_action"
CONF_PIPELINE_NAME = "pipeline_name"
CONF_TARGET_PIPELINE = "target_pipeline"
CONF_LANGUAGE = "language"
CONF_STT_ENGINE = "stt_engine"
CONF_TTS_ENGINE = "tts_engine"
CONF_TTS_VOICE = "tts_voice"
CONF_PREFER_LOCAL_INTENTS = "prefer_local_intents"
CONF_SET_PREFERRED = "set_preferred"

PIPELINE_ACTION_CREATE = "create"
PIPELINE_ACTION_UPDATE = "update"
PIPELINE_ACTION_SKIP = "skip"

DEFAULT_AGENT_URL = "http://127.0.0.1:8080"
DEFAULT_MODEL = "quickwah-agent"
DEFAULT_PROMPT = "You are a Home Assistant voice assistant."
DEFAULT_STT_PORT = 10300
DEFAULT_TTS_PORT = 10200
DEFAULT_PIPELINE_NAME = "Quickwah"
DEFAULT_LANGUAGE = "en"

MAX_TOOL_ITERATIONS = 10
AGENT_REQUEST_TIMEOUT_SECONDS = 60.0
AGENT_PROBE_TIMEOUT_SECONDS = 10.0

GITHUB_RELEASES_LATEST_URL = "https://api.github.com/repos/emerconn/quickwah/releases/latest"
GITHUB_INTEGRATION_ZIP_URL_TEMPLATE = (
    "https://github.com/emerconn/quickwah/releases/download/v{version}/quickwah-ha-integration.zip"
)
GITHUB_ARCHIVE_URL_TEMPLATE = (
    "https://github.com/emerconn/quickwah/archive/refs/tags/v{version}.tar.gz"
)
UPDATE_SCAN_INTERVAL_HOURS = 6
UPDATE_REQUEST_TIMEOUT_SECONDS = 15.0
UPDATE_DOWNLOAD_TIMEOUT_SECONDS = 30.0
UPDATE_ARCHIVE_MAX_BYTES = 20 * 1024 * 1024
WYOMING_PROBE_TIMEOUT_SECONDS = 5.0
RELEASE_SUMMARY_MAX_CHARS = 240
RESTART_REQUIRED_ISSUE_ID = "restart_required"
