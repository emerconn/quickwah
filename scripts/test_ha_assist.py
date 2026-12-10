#!/usr/bin/env python3
"""Test Home Assistant Assist and quickwah-agent conversation turns.

Modes:
  Live HA (default)      POST <HA_URL>/api/conversation/process
                         Runs read-only prompts by default so devices are not modified.
                         Pass --include-writes (or explicit prompts) to run write commands.
  Dry-run (--dry-run)    POST <QUICKWAH_AGENT_URL>/v1/chat/completions
                         Calls quickwah-agent directly with zero Home Assistant side effects.
                         Runs the full suite (writes + reads) and prints emitted tool calls.

Configuration (CLI flags override environment variables, which override ~/.config/quickwah/ha.env):
  HA_URL                 Base URL of Home Assistant (e.g. https://ha.example.com or http://127.0.0.1:8123)
  HA_TOKEN               Long-Lived Access Token (also checks QUICKWAH_HA_TOKEN)
  HA_AGENT_ID            Conversation agent entity ID (default: conversation.quickwah_agent)
  QUICKWAH_AGENT_URL     Base URL of quickwah-agent for --dry-run (also checks AGENT_URL)
  QUICKWAH_AGENT_API_KEY Optional Bearer API key for quickwah-agent (also checks AGENT_API_KEY)

Examples:
  ./scripts/test_ha_assist.py
  ./scripts/test_ha_assist.py --dry-run --agent-url http://127.0.0.1:8080
  ./scripts/test_ha_assist.py --dry-run "Set all lights to red." "Set thermostat to 68."
  ./scripts/test_ha_assist.py --include-writes
  ./scripts/test_ha_assist.py --url https://ha.example.com --wait
  ./scripts/test_ha_assist.py --file prompts.txt
"""

from __future__ import annotations

import argparse
import contextlib
import http.client
import json
import os
import re
import sys
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

MAX_ENUM_ITEMS = 12

READ_ONLY_PROMPTS: list[str] = [
    "What is the thermostat set to?",
    "What is the weather?",
    "What is the temperature outside?",
    "What is the status of the kitchen?",
]

WRITE_PROMPTS: list[str] = [
    "All lights on.",
    "All lights off.",
    "Turn kitchen lights on.",
    "Turn bedroom lights off.",
    "Set all lights to red.",
    "Set kitchen lights to blue at 20 percent.",
    "Set all lights to 1 percent.",
    "Set all lights to 50 percent brightness.",
    "Set the thermostat to cool.",
    "Set the thermostat to heat.",
    "Set the thermostat to fan only.",
    "Set thermostat to 68.",
    "Turn on the coffee maker.",
    "Turn off the bedroom fan.",
    "Open the living room blinds.",
    "Close the garage door.",
    "Set the thermostat sensor to bedroom.",
]

ALL_PROMPTS: list[str] = WRITE_PROMPTS + READ_ONLY_PROMPTS

# Backwards-compatible alias for any callers importing DEFAULT_PROMPTS.
DEFAULT_PROMPTS: list[str] = ALL_PROMPTS

DRY_RUN_SYSTEM_PROMPT = (
    "You are a Home Assistant voice assistant. Control smart home devices using the provided tools.\n"
    "Control the smart home using the provided tools."
)

QUICKWAH_COLORS: list[str] = [
    "red",
    "green",
    "blue",
    "yellow",
    "orange",
    "purple",
    "pink",
    "cyan",
    "magenta",
    "white",
    "warm_white",
    "cool_white",
]

DEFAULT_HVAC_MODES: list[str] = ["off", "heat", "cool", "auto", "fan_only"]
DEFAULT_LIGHT_AREAS: list[str] = [
    "all",
    "bedroom",
    "garage",
    "hallway",
    "kitchen",
    "living room",
    "office",
]
DEFAULT_SWITCH_TARGETS: list[str] = ["coffee maker", "bedroom fan", "desk fan"]
DEFAULT_COVER_TARGETS: list[str] = ["living room blinds", "garage door"]
DEFAULT_SELECTOR_OPTIONS: list[str] = ["Living room", "Bedroom"]


@dataclass
class AssertionCase:
    """Single prompt + expected assertions + optional latency budget."""

    prompt: str
    read_only: bool = False
    expect_contains: list[str] = field(default_factory=list)
    expect_regex: str | None = None
    expect_tool: str | None = None
    expect_args: dict[str, Any] = field(default_factory=dict)
    forbid_args: list[str] = field(default_factory=list)
    max_latency_ms: float | None = None


def load_assertion_file(path: Path) -> list[AssertionCase]:
    """Load a JSON assertion suite file into typed AssertionCase entries."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    defaults: dict[str, Any] = {}
    if isinstance(raw, dict):
        defaults = raw.get("defaults") or {}
        items = raw.get("cases")
    elif isinstance(raw, list):
        items = raw
    else:
        raise ValueError("Assertion file must be a JSON list or an object with a 'cases' list")

    if not isinstance(items, list):
        raise ValueError("Assertion file 'cases' must be a list")

    default_max_ms = defaults.get("max_latency_ms")
    cases: list[AssertionCase] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict) or not isinstance(item.get("prompt"), str):
            raise ValueError(f"Assertion case #{idx} must be an object with a string 'prompt'")
        raw_contains = item.get("expect_contains")
        if isinstance(raw_contains, str):
            contains = [raw_contains]
        elif isinstance(raw_contains, list) and all(isinstance(x, str) for x in raw_contains):
            contains = list(raw_contains)
        elif raw_contains is None:
            contains = []
        else:
            raise ValueError(f"Case #{idx} 'expect_contains' must be a string or list of strings")

        raw_forbid = item.get("forbid_args") or []
        if not isinstance(raw_forbid, list) or not all(isinstance(x, str) for x in raw_forbid):
            raise ValueError(f"Case #{idx} 'forbid_args' must be a list of strings")

        raw_args = item.get("expect_args") or {}
        if not isinstance(raw_args, dict):
            raise ValueError(f"Case #{idx} 'expect_args' must be an object")

        max_ms_val = item.get("max_latency_ms", default_max_ms)
        max_ms = float(max_ms_val) if max_ms_val is not None else None
        cases.append(
            AssertionCase(
                prompt=item["prompt"],
                read_only=bool(item.get("read_only", False)),
                expect_contains=contains,
                expect_regex=item.get("expect_regex"),
                expect_tool=item.get("expect_tool"),
                expect_args=dict(raw_args),
                forbid_args=list(raw_forbid),
                max_latency_ms=max_ms,
            )
        )
    return cases


def _parse_first_tool_call(tool_calls: list[dict[str, Any]]) -> tuple[str | None, dict[str, Any]]:
    if not tool_calls:
        return None, {}
    fn = tool_calls[0].get("function") or {}
    name = fn.get("name")
    raw_args = fn.get("arguments", "{}")
    if isinstance(raw_args, str):
        try:
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        except json.JSONDecodeError:
            parsed = {}
    elif isinstance(raw_args, dict):
        parsed = raw_args
    else:
        parsed = {}
    return (str(name) if name is not None else None), (parsed if isinstance(parsed, dict) else {})


def evaluate_assertion(
    case: AssertionCase,
    *,
    elapsed_ms: float,
    text_output: str,
    tool_calls: list[dict[str, Any]] | None = None,
    dry_run: bool = False,
) -> list[str]:
    """Return a list of human-readable failure reasons (empty means PASS)."""
    failures: list[str] = []
    if case.max_latency_ms is not None and elapsed_ms > case.max_latency_ms:
        failures.append(f"latency {elapsed_ms:.0f}ms > budget {case.max_latency_ms:.0f}ms")

    if dry_run:
        if case.expect_tool is not None or case.expect_args or case.forbid_args:
            got_tool, got_args = _parse_first_tool_call(tool_calls or [])
            if case.expect_tool is not None and got_tool != case.expect_tool:
                failures.append(f"expected tool {case.expect_tool!r}, got {got_tool!r}")
            for key, expected_val in case.expect_args.items():
                got_val = got_args.get(key)
                if isinstance(expected_val, str) and isinstance(got_val, str):
                    if got_val.lower() != expected_val.lower():
                        failures.append(f"arg {key!r}: expected {expected_val!r}, got {got_val!r}")
                elif got_val != expected_val:
                    failures.append(f"arg {key!r}: expected {expected_val!r}, got {got_val!r}")
            for forbidden in case.forbid_args:
                if forbidden in got_args:
                    failures.append(
                        f"forbidden arg {forbidden!r} present ({got_args[forbidden]!r})"
                    )
        else:
            lower = text_output.lower()
            for sub in case.expect_contains:
                if sub.lower() not in lower:
                    failures.append(f"missing substring {sub!r}")
            if case.expect_regex and not re.search(case.expect_regex, text_output, re.IGNORECASE):
                failures.append(f"regex {case.expect_regex!r} did not match")
    else:
        lower = text_output.lower()
        for sub in case.expect_contains:
            if sub.lower() not in lower:
                failures.append(f"missing substring {sub!r}")
        if case.expect_regex and not re.search(case.expect_regex, text_output, re.IGNORECASE):
            failures.append(f"regex {case.expect_regex!r} did not match")

    return failures


def load_env_file(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        values[key.strip()] = val.strip().strip('"').strip("'")
    return values


def _ha_headers(token: str) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }


def _agent_headers(api_key: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def build_quickwah_tools(
    light_areas: list[str] | None = None,
    hvac_modes: list[str] | None = None,
    min_temp: float = 50.0,
    max_temp: float = 90.0,
    thermostat_areas: list[str] | None = None,
    query_targets: list[str] | None = None,
    switch_targets: list[str] | None = None,
    cover_targets: list[str] | None = None,
    selector_options: list[str] | None = None,
    include_extras: bool = True,
) -> list[dict[str, Any]]:
    """Build OpenAI function schemas matching custom_components/quickwah/llm_api.py."""
    areas = (light_areas or list(DEFAULT_LIGHT_AREAS))[:MAX_ENUM_ITEMS]
    modes = (hvac_modes or list(DEFAULT_HVAC_MODES))[:MAX_ENUM_ITEMS]

    if query_targets is None:
        query_targets = ["thermostat", "weather", "outside"] + [a for a in areas if a != "all"]
    q_targets = list(dict.fromkeys(query_targets))[:MAX_ENUM_ITEMS]

    thermostat_props: dict[str, Any] = {
        "mode": {"type": "string", "enum": modes},
        "temperature": {
            "type": "number",
            "minimum": min_temp,
            "maximum": max_temp,
        },
    }
    if thermostat_areas and len(thermostat_areas) > 1:
        thermostat_props["area"] = {
            "type": "string",
            "enum": thermostat_areas[:MAX_ENUM_ITEMS],
        }

    tools: list[dict[str, Any]] = [
        {
            "type": "function",
            "function": {
                "name": "set_lights",
                "description": "Turn lights on or off, or set their brightness (0-100) or color.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": {"type": "string", "enum": ["on", "off"]},
                        "area": {"type": "string", "enum": areas},
                        "brightness": {"type": "integer", "minimum": 0, "maximum": 100},
                        "color": {"type": "string", "enum": list(QUICKWAH_COLORS)},
                    },
                    "required": [],
                },
            },
        },
    ]

    sel_opts = (
        selector_options
        if selector_options is not None
        else (list(DEFAULT_SELECTOR_OPTIONS) if include_extras else [])
    )[:MAX_ENUM_ITEMS]
    if sel_opts:
        opts_hint = ", ".join(sel_opts[:6])
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "set_sensor",
                    "description": f"Set Thermostat sensor to one of: {opts_hint}.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "option": {"type": "string", "enum": sel_opts},
                        },
                        "required": ["option"],
                    },
                },
            }
        )

    tools.append(
        {
            "type": "function",
            "function": {
                "name": "set_thermostat",
                "description": (
                    "Set HVAC mode (heat, cool, auto, off) or target temperature in degrees."
                ),
                "parameters": {
                    "type": "object",
                    "properties": thermostat_props,
                    "required": [],
                },
            },
        }
    )

    sw_targets = (
        switch_targets
        if switch_targets is not None
        else (list(DEFAULT_SWITCH_TARGETS) if include_extras else [])
    )[:MAX_ENUM_ITEMS]
    if sw_targets:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "set_switch",
                    "description": "Turn a switch or fan on or off.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "enum": sw_targets},
                            "state": {"type": "string", "enum": ["on", "off"]},
                        },
                        "required": ["target", "state"],
                    },
                },
            }
        )

    cv_targets = (
        cover_targets
        if cover_targets is not None
        else (list(DEFAULT_COVER_TARGETS) if include_extras else [])
    )[:MAX_ENUM_ITEMS]
    if cv_targets:
        tools.append(
            {
                "type": "function",
                "function": {
                    "name": "set_cover",
                    "description": "Open, close, or stop blinds or covers.",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "target": {"type": "string", "enum": cv_targets},
                            "action": {"type": "string", "enum": ["open", "close", "stop"]},
                        },
                        "required": ["target", "action"],
                    },
                },
            }
        )

    tools.append(
        {
            "type": "function",
            "function": {
                "name": "get_state",
                "description": "Check the current status, temperature, or weather.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "target": {"type": "string", "enum": q_targets},
                    },
                    "required": ["target"],
                },
            },
        }
    )
    return tools


class _HttpStatusError(Exception):
    def __init__(self, code: int, reason: str) -> None:
        super().__init__(f"HTTP {code}: {reason}")
        self.code = code
        self.reason = reason


def _http_request(
    url: str,
    *,
    method: str = "GET",
    headers: dict[str, str] | None = None,
    body: bytes | None = None,
    timeout_s: int = 30,
    raise_for_status: bool = True,
) -> tuple[int, str]:
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError(f"Unsupported URL (expected http:// or https://): {url!r}")
    target = parsed.path or "/"
    if parsed.query:
        target = f"{target}?{parsed.query}"
    conn_cls = (
        http.client.HTTPSConnection if parsed.scheme == "https" else http.client.HTTPConnection
    )
    conn = conn_cls(parsed.hostname, parsed.port, timeout=timeout_s)
    try:
        conn.request(method, target, body=body, headers=headers or {})
        resp = conn.getresponse()
        raw = resp.read().decode("utf-8")
        if raise_for_status and not (200 <= resp.status < 300):
            raise _HttpStatusError(resp.status, resp.reason)
        return resp.status, raw
    finally:
        conn.close()


def _fetch_ha_json(
    url: str,
    headers: dict[str, str],
    timeout_s: int,
    body: dict[str, Any] | None = None,
) -> Any:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    _, raw = _http_request(
        url,
        method="POST" if data is not None else "GET",
        headers=headers,
        body=data,
        timeout_s=timeout_s,
    )
    return json.loads(raw)


def fetch_tools_from_ha(
    ha_url: str,
    ha_token: str,
    timeout_s: int,
) -> list[dict[str, Any]] | None:
    """Read-only lookup of live HA states/areas to mirror Quickwah tool enums."""
    base = ha_url.rstrip("/")
    headers = _ha_headers(ha_token)
    try:
        states = _fetch_ha_json(f"{base}/api/states", headers, min(timeout_s, 10))
    except Exception:
        return None
    if not isinstance(states, list):
        return None

    # Best-effort read-only area lookup via /api/template.
    light_area_set: set[str] = set()
    with contextlib.suppress(Exception):
        tmpl = (
            "{% set ns = namespace(names=[]) %}"
            "{% for s in states.light %}"
            "{% set a = area_name(s.entity_id) %}"
            "{% if a and a | lower not in ns.names %}"
            "{% set ns.names = ns.names + [a | lower] %}"
            "{% endif %}"
            "{% endfor %}"
            "{{ ns.names | sort | tojson }}"
        )
        parsed = _fetch_ha_json(
            f"{base}/api/template",
            headers,
            min(timeout_s, 10),
            body={"template": tmpl},
        )
        if isinstance(parsed, list):
            for item in parsed:
                if isinstance(item, str) and item.strip():
                    light_area_set.add(item.strip().lower())

    light_entities: list[str] = []
    climate_names: list[str] = []
    switch_entities: list[str] = []
    cover_entities: list[str] = []
    selector_options: list[str] = []
    hvac_modes: list[str] = []
    min_temp = 50.0
    max_temp = 90.0
    has_weather = False

    for st in states:
        if not isinstance(st, dict):
            continue
        eid = str(st.get("entity_id") or "")
        raw_attrs = st.get("attributes")
        attrs: dict[str, Any] = raw_attrs if isinstance(raw_attrs, dict) else {}
        friendly = str(
            attrs.get("friendly_name") or eid.split(".", 1)[-1].replace("_", " ")
        ).strip()
        if eid.startswith("light."):
            light_entities.append(friendly.lower())
        elif eid.startswith("climate."):
            climate_names.append(friendly.lower())
            for mode in attrs.get("hvac_modes") or []:
                if isinstance(mode, str) and mode not in hvac_modes:
                    hvac_modes.append(mode)
            if isinstance(attrs.get("min_temp"), (int, float)):
                min_temp = float(attrs["min_temp"])
            if isinstance(attrs.get("max_temp"), (int, float)):
                max_temp = float(attrs["max_temp"])
        elif eid.startswith(("switch.", "fan.")):
            switch_entities.append(friendly.lower())
        elif eid.startswith("cover."):
            cover_entities.append(friendly.lower())
        elif eid.startswith(("select.", "input_select.")) and not selector_options:
            opts = [o for o in (attrs.get("options") or []) if isinstance(o, str)]
            if opts:
                selector_options = opts[:MAX_ENUM_ITEMS]
        elif eid.startswith("weather."):
            has_weather = True

    light_targets: list[str] = []
    if len(light_entities) > 1 or light_area_set:
        light_targets.append("all")
    for area in sorted(light_area_set):
        if len(light_targets) >= MAX_ENUM_ITEMS:
            break
        if area not in light_targets:
            light_targets.append(area)
    for name in sorted(set(light_entities)):
        if len(light_targets) >= MAX_ENUM_ITEMS:
            break
        if name not in light_targets:
            light_targets.append(name)

    query_targets: list[str] = []
    for name in dict.fromkeys(climate_names):
        if len(query_targets) < MAX_ENUM_ITEMS:
            query_targets.append(name)
    if not query_targets:
        query_targets.append("thermostat")
    if has_weather:
        for alias in ("weather", "outside"):
            if len(query_targets) < MAX_ENUM_ITEMS and alias not in query_targets:
                query_targets.append(alias)
    for area in sorted(light_area_set):
        if len(query_targets) >= MAX_ENUM_ITEMS:
            break
        if area not in query_targets:
            query_targets.append(area)

    return build_quickwah_tools(
        light_areas=light_targets or None,
        hvac_modes=hvac_modes or None,
        min_temp=min_temp,
        max_temp=max_temp,
        thermostat_areas=list(dict.fromkeys(climate_names)) or None,
        query_targets=query_targets or None,
        switch_targets=sorted(set(switch_entities))[:MAX_ENUM_ITEMS],
        cover_targets=sorted(set(cover_entities))[:MAX_ENUM_ITEMS],
        selector_options=selector_options,
        include_extras=False,
    )


def wait_for_agent(base_url: str, headers: dict[str, str], agent_id: str, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url}/api/states/{agent_id}"
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            status, _ = _http_request(url, headers=headers, timeout_s=3, raise_for_status=False)
            if status == 200:
                return
        # Intentional readiness-poll backoff until deadline.
        time.sleep(1)  # nosemgrep
    raise SystemExit(f"Timed out waiting {timeout_s}s for {agent_id} at {base_url}")


def wait_for_agent_health(agent_url: str, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{agent_url}/healthz"
    while time.monotonic() < deadline:
        with contextlib.suppress(Exception):
            status, _ = _http_request(url, timeout_s=3, raise_for_status=False)
            if status == 200:
                return
        # Intentional readiness-poll backoff until deadline.
        time.sleep(1)  # nosemgrep
    raise SystemExit(f"Timed out waiting {timeout_s}s for {url}")


def run_prompt(
    base_url: str,
    headers: dict[str, str],
    agent_id: str,
    text: str,
    timeout_s: int,
) -> tuple[str | None, float, dict[str, Any]]:
    body = json.dumps({"text": text, "agent_id": agent_id}).encode("utf-8")
    t0 = time.perf_counter()
    _, raw = _http_request(
        f"{base_url}/api/conversation/process",
        method="POST",
        headers=headers,
        body=body,
        timeout_s=timeout_s,
    )
    payload = json.loads(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    speech = payload.get("response", {}).get("speech", {}).get("plain", {}).get("speech")
    return speech, elapsed_ms, payload


def format_tool_calls(tool_calls: list[dict[str, Any]]) -> str:
    formatted: list[str] = []
    for tc in tool_calls:
        fn = tc.get("function") or {}
        name = str(fn.get("name") or "?")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                formatted.append(f"{name}({raw_args})")
                continue
        elif isinstance(raw_args, dict):
            parsed = raw_args
        else:
            parsed = {}
        if isinstance(parsed, dict):
            arg_str = ", ".join(f"{k}={json.dumps(v)}" for k, v in parsed.items())
            formatted.append(f"{name}({arg_str})")
        else:
            formatted.append(f"{name}({json.dumps(parsed)})")
    return ", ".join(formatted)


def run_dry_run_prompt(
    agent_url: str,
    headers: dict[str, str],
    model: str,
    tools: list[dict[str, Any]],
    text: str,
    timeout_s: int,
) -> tuple[list[dict[str, Any]], str | None, float, dict[str, Any]]:
    body = json.dumps(
        {
            "model": model,
            "messages": [
                {"role": "system", "content": DRY_RUN_SYSTEM_PROMPT},
                {"role": "user", "content": text},
            ],
            "tools": tools,
        }
    ).encode("utf-8")
    t0 = time.perf_counter()
    _, raw = _http_request(
        f"{agent_url}/v1/chat/completions",
        method="POST",
        headers=headers,
        body=body,
        timeout_s=timeout_s,
    )
    payload = json.loads(raw)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    choices = payload.get("choices") or []
    message = choices[0].get("message", {}) if choices else {}
    tool_calls = message.get("tool_calls") or []
    content = message.get("content")
    return tool_calls, content, elapsed_ms, payload


def main() -> int:
    env_file = load_env_file(Path.home() / ".config" / "quickwah" / "ha.env")

    def default_env(*keys: str, fallback: str = "") -> str:
        for k in keys:
            if os.environ.get(k):
                return os.environ[k]
            if env_file.get(k):
                return env_file[k]
        return fallback

    parser = argparse.ArgumentParser(
        description=(
            "Test Home Assistant Assist (/api/conversation/process) or dry-run "
            "quickwah-agent directly (/v1/chat/completions) with zero device changes."
        )
    )
    parser.add_argument(
        "prompts",
        nargs="*",
        help=(
            "Command(s) to send. When omitted: runs read-only prompts against live HA, "
            "or the full suite (writes + reads) with --dry-run / --include-writes."
        ),
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Read commands from a text file (one per line, # comments ignored).",
    )
    parser.add_argument(
        "--assertions",
        type=Path,
        help=(
            "Path to a JSON assertion fixture file (prompt + expected substring/regex/"
            "tool/args + max_latency_ms) returning pass/fail exit status."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help=(
            "Call quickwah-agent POST /v1/chat/completions directly instead of HA "
            "/api/conversation/process (no devices are modified)."
        ),
    )
    parser.add_argument(
        "--include-writes",
        action="store_true",
        help=(
            "Include state-mutating prompts (lights/thermostat) when running the built-in "
            "suite against live Home Assistant."
        ),
    )
    parser.add_argument(
        "--agent-url",
        default=default_env("QUICKWAH_AGENT_URL", "AGENT_URL"),
        help=(
            "quickwah-agent base URL for --dry-run (e.g. http://127.0.0.1:8080; "
            "or set QUICKWAH_AGENT_URL in env / ~/.config/quickwah/ha.env)."
        ),
    )
    parser.add_argument(
        "--api-key",
        default=default_env("QUICKWAH_AGENT_API_KEY", "AGENT_API_KEY"),
        help="Optional Bearer API key for quickwah-agent in --dry-run mode.",
    )
    parser.add_argument(
        "--model",
        default=default_env("QUICKWAH_AGENT_MODEL", fallback="quickwah-agent"),
        help="Model name sent to /v1/chat/completions in --dry-run mode (default: quickwah-agent).",
    )
    parser.add_argument(
        "--tools-file",
        type=Path,
        help="Path to a JSON file containing OpenAI tool definitions for --dry-run.",
    )
    parser.add_argument(
        "--no-ha-schemas",
        action="store_true",
        help="In --dry-run mode, skip read-only HA state lookup and use built-in tool schemas.",
    )
    parser.add_argument(
        "--url",
        default=default_env("HA_URL", "QUICKWAH_HA_URL"),
        help="Home Assistant base URL (or set HA_URL in env / ~/.config/quickwah/ha.env).",
    )
    parser.add_argument(
        "--token",
        default=default_env("HA_TOKEN", "QUICKWAH_HA_TOKEN"),
        help="Home Assistant Long-Lived Access Token (or set HA_TOKEN / QUICKWAH_HA_TOKEN).",
    )
    parser.add_argument(
        "--agent",
        default=default_env("HA_AGENT_ID", fallback="conversation.quickwah_agent"),
        help="Conversation agent entity ID (default: conversation.quickwah_agent).",
    )
    parser.add_argument(
        "--wait",
        type=int,
        nargs="?",
        const=45,
        default=0,
        metavar="SECONDS",
        help="Wait up to SECONDS (default 45) for the target endpoint to become ready before testing.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=30,
        help="Per-request HTTP timeout in seconds (default: 30).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Print raw JSON responses instead of formatted lines.",
    )
    args = parser.parse_args()

    cases: list[AssertionCase] = []
    if args.assertions:
        try:
            cases = load_assertion_file(args.assertions)
        except Exception as exc:
            print(f"Error loading --assertions {args.assertions}: {exc}", file=sys.stderr)
            return 2

    prompts: list[str] = []
    if args.file:
        for line in args.file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)
    prompts.extend(args.prompts)
    if not cases:
        if not prompts:
            if args.dry_run or args.include_writes:
                prompts = list(ALL_PROMPTS)
            else:
                prompts = list(READ_ONLY_PROMPTS)
        cases = [AssertionCase(prompt=p, read_only=True) for p in prompts]
    else:
        for extra in prompts:
            cases.append(AssertionCase(prompt=extra, read_only=True))

    if args.dry_run:
        if not args.agent_url:
            print(
                "Error: --dry-run requires --agent-url, QUICKWAH_AGENT_URL, or "
                "QUICKWAH_AGENT_URL in ~/.config/quickwah/ha.env (e.g. http://127.0.0.1:8080)",
                file=sys.stderr,
            )
            return 2

        agent_url = args.agent_url.rstrip("/")
        headers = _agent_headers(args.api_key)

        if args.wait > 0:
            wait_for_agent_health(agent_url, args.wait)

        tools: list[dict[str, Any]] | None = None
        if args.tools_file:
            loaded = json.loads(args.tools_file.read_text(encoding="utf-8"))
            if not isinstance(loaded, list):
                print("Error: --tools-file must contain a JSON array of tools", file=sys.stderr)
                return 2
            tools = loaded
        elif not args.no_ha_schemas and args.url and args.token:
            tools = fetch_tools_from_ha(args.url, args.token, args.timeout)
        if tools is None:
            tools = build_quickwah_tools()

        errors = 0
        passed = 0
        for case in cases:
            text = case.prompt
            try:
                tool_calls, content, elapsed_ms, payload = run_dry_run_prompt(
                    agent_url, headers, args.model, tools, text, args.timeout
                )
                if tool_calls:
                    summary = format_tool_calls(tool_calls)
                elif content:
                    summary = f"(text) {content}"
                else:
                    summary = "(empty)"
                failures = (
                    evaluate_assertion(
                        case,
                        elapsed_ms=elapsed_ms,
                        text_output=summary,
                        tool_calls=tool_calls,
                        dry_run=True,
                    )
                    if args.assertions
                    else []
                )
                if failures:
                    errors += 1
                else:
                    passed += 1
                if args.json:
                    print(
                        json.dumps(
                            {
                                "prompt": text,
                                "mode": "dry-run",
                                "elapsed_ms": round(elapsed_ms, 1),
                                "tool_calls": tool_calls,
                                "content": content,
                                "passed": not failures,
                                "failures": failures,
                                "response": payload,
                            }
                        )
                    )
                else:
                    status_tag = "FAIL" if failures else ("PASS" if args.assertions else "    ")
                    suffix = f"  [{'; '.join(failures)}]" if failures else ""
                    print(f"[{status_tag} {elapsed_ms:5.0f} ms] {text:<44} => {summary}{suffix}")
            except _HttpStatusError as exc:
                errors += 1
                print(
                    f"[  ERROR  ] {text:<44} => HTTP {exc.code}: {exc.reason}",
                    file=sys.stderr,
                )
            except Exception as exc:
                errors += 1
                print(f"[  ERROR  ] {text:<44} => {exc}", file=sys.stderr)

        if args.assertions and not args.json:
            print(f"Summary: {passed} passed, {errors} failed (dry-run)")
        return 1 if errors else 0

    if not args.url:
        print(
            "Error: set --url, HA_URL, or HA_URL in ~/.config/quickwah/ha.env",
            file=sys.stderr,
        )
        return 2
    if not args.token:
        print(
            "Error: set --token, HA_TOKEN, QUICKWAH_HA_TOKEN, or ~/.config/quickwah/ha.env",
            file=sys.stderr,
        )
        return 2

    base_url = args.url.rstrip("/")
    headers = _ha_headers(args.token)

    if args.wait > 0:
        wait_for_agent(base_url, headers, args.agent, args.wait)

    errors = 0
    passed = 0
    skipped = 0
    for case in cases:
        if args.assertions and not case.read_only and not args.include_writes:
            skipped += 1
            continue
        text = case.prompt
        try:
            speech, elapsed_ms, payload = run_prompt(
                base_url, headers, args.agent, text, args.timeout
            )
            speech_str = speech or ""
            failures = (
                evaluate_assertion(
                    case,
                    elapsed_ms=elapsed_ms,
                    text_output=speech_str,
                    dry_run=False,
                )
                if args.assertions
                else []
            )
            if failures:
                errors += 1
            else:
                passed += 1
            if args.json:
                print(
                    json.dumps(
                        {
                            "prompt": text,
                            "elapsed_ms": round(elapsed_ms, 1),
                            "passed": not failures,
                            "failures": failures,
                            "response": payload,
                        }
                    )
                )
            else:
                status_tag = "FAIL" if failures else ("PASS" if args.assertions else "    ")
                suffix = f"  [{'; '.join(failures)}]" if failures else ""
                print(f"[{status_tag} {elapsed_ms:5.0f} ms] {text:<44} => {speech}{suffix}")
        except _HttpStatusError as exc:
            errors += 1
            print(
                f"[  ERROR  ] {text:<44} => HTTP {exc.code}: {exc.reason}",
                file=sys.stderr,
            )
        except Exception as exc:
            errors += 1
            print(f"[  ERROR  ] {text:<44} => {exc}", file=sys.stderr)

    if args.assertions and not args.json:
        print(f"Summary: {passed} passed, {errors} failed, {skipped} skipped (write cases)")
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
