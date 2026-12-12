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
    }.issubset(tools_covered)
    assert all(c.max_latency_ms == 5000.0 for c in cases)


def test_build_quickwah_tools_enforces_enum_cap() -> None:
    assert assist.DRY_RUN_SYSTEM_PROMPT == ""
    assert "office" in assist.DEFAULT_LIGHT_AREAS
    assert all("_" not in c for c in assist.QUICKWAH_COLORS)
    assert all("_" not in m for m in assist.DEFAULT_HVAC_MODES)

    tools = assist.build_quickwah_tools(
        light_areas=[f"area_{i}" for i in range(25)],
        switch_targets=[f"sw_{i}" for i in range(20)],
        cover_targets=[f"cov_{i}" for i in range(20)],
        lock_targets=[f"lock_{i}" for i in range(20)],
        scene_names=[f"scene_{i}" for i in range(20)],
        media_targets=[f"media_{i}" for i in range(20)],
        vacuum_targets=[f"vac_{i}" for i in range(20)],
        selector_options=[f"opt_{i}" for i in range(20)],
    )
    names = [t["function"]["name"] for t in tools]
    assert names == [
        "set_lights",
        "adjust_lights",
        "set_sensor",
        "set_thermostat",
        "set_thermostat_mode",
        "adjust_thermostat",
        "set_switch",
        "set_cover",
        "set_lock",
        "run_scene",
        "control_media",
        "control_vacuum",
        "get_state",
    ]
    for tool in tools:
        fn = tool["function"]
        assert fn["description"]
        props = fn["parameters"]["properties"]
        for prop_schema in props.values():
            assert prop_schema.get("description")
            if "enum" in prop_schema:
                assert len(prop_schema["enum"]) <= assist.MAX_ENUM_ITEMS

    by_name = {t["function"]["name"]: t["function"] for t in tools}
    assert by_name["set_lights"]["parameters"]["required"] == ["state"]
    assert by_name["set_lights"]["parameters"]["properties"]["state"]["default"] == "on"
    assert by_name["set_lights"]["parameters"]["properties"]["brightness"]["minimum"] == 1
    assert by_name["adjust_lights"]["triggers"]
    assert by_name["adjust_thermostat"]["parameters"]["properties"]["degrees"]["default"] == 2
    assert by_name["set_lock"]["triggers"]
    assert by_name["control_media"]["triggers"]
    assert by_name["get_state"]["triggers"]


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


def test_evaluate_assertion_no_call_and_parallel_calls(tmp_path: Path) -> None:
    # 1. Refusal (expect_no_call=True)
    refusal_case = assist.AssertionCase(
        prompt="What is the capital of France?",
        category="irrelevant",
        expect_no_call=True,
    )
    assert (
        assist.evaluate_assertion(
            refusal_case, elapsed_ms=100.0, text_output="(text) Paris.", tool_calls=[], dry_run=True
        )
        == []
    )
    unexpected = [
        {"function": {"name": "get_state", "arguments": json.dumps({"target": "weather"})}}
    ]
    refusal_failures = assist.evaluate_assertion(
        refusal_case,
        elapsed_ms=100.0,
        text_output="get_state(...)",
        tool_calls=unexpected,
        dry_run=True,
    )
    assert any("expected no tool call" in f for f in refusal_failures)

    # 2. Parallel multi-call (order-independent matching)
    parallel_case = assist.AssertionCase(
        prompt="Turn off the kitchen lights and lock the front door.",
        category="parallel",
        expect_calls=[
            {"tool": "set_lights", "args": {"state": "off", "area": "kitchen"}},
            {"tool": "set_lock", "args": {"state": "lock", "target": "front door"}},
        ],
    )
    reversed_calls = [
        {
            "function": {
                "name": "set_lock",
                "arguments": json.dumps({"state": "lock", "target": "front door"}),
            }
        },
        {
            "function": {
                "name": "set_lights",
                "arguments": json.dumps({"state": "off", "area": "kitchen"}),
            }
        },
    ]
    assert (
        assist.evaluate_assertion(
            parallel_case,
            elapsed_ms=200.0,
            text_output="set_lock(...), set_lights(...)",
            tool_calls=reversed_calls,
            dry_run=True,
        )
        == []
    )
    single_only = reversed_calls[:1]
    parallel_failures = assist.evaluate_assertion(
        parallel_case,
        elapsed_ms=200.0,
        text_output="set_lock(...)",
        tool_calls=single_only,
        dry_run=True,
    )
    assert any("expected 2 tool calls" in f for f in parallel_failures)

    # 3. Built-in DRY_RUN_ASSERTION_CASES covers all 6 Cactus categories.
    categories = {c.category for c in assist.DRY_RUN_ASSERTION_CASES}
    assert categories == {"positive", "relative", "irrelevant", "negation", "invalid", "parallel"}

    # 4. JSON loader supports expect_no_call and expect_calls.
    fixture = tmp_path / "cactus.json"
    fixture.write_text(
        json.dumps(
            {
                "cases": [
                    {"prompt": "Tell me a joke.", "expect_no_call": True},
                    {
                        "prompt": "Lights off and lock up.",
                        "expect_calls": [
                            {"tool": "set_lights", "args": {"state": "off"}},
                            {"tool": "set_lock", "args": {"state": "lock"}},
                        ],
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    loaded = assist.load_assertion_file(fixture)
    assert loaded[0].expect_no_call is True
    assert len(loaded[1].expect_calls) == 2
