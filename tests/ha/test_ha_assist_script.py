"""Unit tests for scripts/test_ha_assist.py assertion runner and tool schemas."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts"))

import test_ha_assist as assist  # noqa: E402


def test_default_smoke_fixture_loads_and_covers_all_domains() -> None:
    fixture = REPO_ROOT / "tests" / "fixtures" / "ha_assist_smoke.json"
    cases = assist.load_assertion_file(fixture)
    assert len(cases) >= 15
    assert any(c.read_only for c in cases)
    assert any(not c.read_only for c in cases)

    tools_covered = {c.expect_tool for c in cases if c.expect_tool}
    assert {
        "get_state",
        "set_lights",
        "set_thermostat",
        "set_switch",
        "set_cover",
        "set_sensor",
    }.issubset(tools_covered)
    assert all(c.max_latency_ms == 5000.0 for c in cases)


def test_build_quickwah_tools_enforces_enum_cap() -> None:
    tools = assist.build_quickwah_tools(
        light_areas=[f"area_{i}" for i in range(25)],
        switch_targets=[f"sw_{i}" for i in range(20)],
        cover_targets=[f"cov_{i}" for i in range(20)],
        selector_options=[f"opt_{i}" for i in range(20)],
    )
    names = [t["function"]["name"] for t in tools]
    assert names == [
        "set_lights",
        "set_sensor",
        "set_thermostat",
        "set_switch",
        "set_cover",
        "get_state",
    ]
    for tool in tools:
        props = tool["function"]["parameters"]["properties"]
        for prop_schema in props.values():
            if "enum" in prop_schema:
                assert len(prop_schema["enum"]) <= assist.MAX_ENUM_ITEMS


def test_evaluate_assertion_live_and_dry_run_pass_and_fail() -> None:
    # Live HA speech assertion: substring + regex + latency budget.
    live_case = assist.AssertionCase(
        prompt="What is the weather?",
        read_only=True,
        expect_contains=["outside", "34"],
        expect_regex=r"34\s*°F",
        max_latency_ms=1000.0,
    )
    assert (
        assist.evaluate_assertion(
            live_case,
            elapsed_ms=420.0,
            text_output="Outside is 34 °F and clear night.",
            dry_run=False,
        )
        == []
    )
    failures = assist.evaluate_assertion(
        live_case,
        elapsed_ms=1500.0,
        text_output="Sorry, I could not read that.",
        dry_run=False,
    )
    assert len(failures) == 4
    assert any("latency" in f for f in failures)
    assert any("regex" in f for f in failures)

    # Dry-run tool assertion: expected tool + args + forbidden args.
    dry_case = assist.AssertionCase(
        prompt="Set all lights to red.",
        expect_tool="set_lights",
        expect_args={"color": "red"},
        forbid_args=["brightness", "level"],
        max_latency_ms=2000.0,
    )
    ok_call = [
        {
            "function": {
                "name": "set_lights",
                "arguments": json.dumps({"action": "on", "area": "all", "color": "red"}),
            }
        }
    ]
    assert (
        assist.evaluate_assertion(
            dry_case,
            elapsed_ms=250.0,
            text_output="set_lights(...)",
            tool_calls=ok_call,
            dry_run=True,
        )
        == []
    )
    bad_call = [
        {
            "function": {
                "name": "set_lights",
                "arguments": json.dumps({"color": "blue", "brightness": 100}),
            }
        }
    ]
    dry_failures = assist.evaluate_assertion(
        dry_case,
        elapsed_ms=250.0,
        text_output="set_lights(...)",
        tool_calls=bad_call,
        dry_run=True,
    )
    assert any("color" in f for f in dry_failures)
    assert any("forbidden arg 'brightness'" in f for f in dry_failures)


def test_load_assertion_file_rejects_invalid_json(tmp_path: Path) -> None:
    bad = tmp_path / "bad.json"
    bad.write_text('{"cases": [{"not_prompt": 1}]}', encoding="utf-8")
    with pytest.raises(ValueError, match="prompt"):
        assist.load_assertion_file(bad)
