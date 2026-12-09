#!/usr/bin/env python3
"""Smoke-test Home Assistant Assist conversation turns via POST /api/conversation/process.

Configuration (CLI flags override environment variables, which override ~/.config/quickwah/ha.env):
  HA_URL             Base URL of Home Assistant (e.g. https://ha.example.com or http://127.0.0.1:8123)
  HA_TOKEN           Long-Lived Access Token (also checks QUICKWAH_HA_TOKEN)
  HA_AGENT_ID        Conversation agent entity ID (default: conversation.quickwah_agent)

Examples:
  ./scripts/test_ha_assist.py
  ./scripts/test_ha_assist.py "Turn all lights blue." "What is the weather?"
  ./scripts/test_ha_assist.py --url https://ha.example.com --wait
  ./scripts/test_ha_assist.py --file prompts.txt
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_PROMPTS: list[str] = [
    "Set all lights to red.",
    "Set all lights to blue.",
    "Set all lights to 1 percent.",
    "Set all lights to 50 percent brightness.",
    "Turn all lights off.",
    "Set the thermostat to cool.",
    "Set the thermostat to heat.",
    "Set thermostat to 68.",
    "What is the thermostat set to?",
    "What is the weather?",
    "What is the temperature outside?",
]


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


def wait_for_agent(base_url: str, headers: dict[str, str], agent_id: str, timeout_s: int) -> None:
    deadline = time.monotonic() + timeout_s
    url = f"{base_url}/api/states/{agent_id}"
    while time.monotonic() < deadline:
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=3) as resp:
                if resp.status == 200:
                    return
        except Exception:
            time.sleep(1)
    raise SystemExit(f"Timed out waiting {timeout_s}s for {agent_id} at {base_url}")


def run_prompt(
    base_url: str,
    headers: dict[str, str],
    agent_id: str,
    text: str,
    timeout_s: int,
) -> tuple[str | None, float, dict]:
    body = json.dumps({"text": text, "agent_id": agent_id}).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/api/conversation/process",
        data=body,
        headers=headers,
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        payload = json.loads(resp.read().decode("utf-8"))
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    speech = payload.get("response", {}).get("speech", {}).get("plain", {}).get("speech")
    return speech, elapsed_ms, payload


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
        description="Test Home Assistant Assist commands against /api/conversation/process."
    )
    parser.add_argument(
        "prompts",
        nargs="*",
        help="Command(s) to send. Runs the built-in suite when omitted.",
    )
    parser.add_argument(
        "--file",
        type=Path,
        help="Read commands from a text file (one per line, # comments ignored).",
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
        help="Wait up to SECONDS (default 45) for the agent entity to become ready before testing.",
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

    prompts: list[str] = []
    if args.file:
        for line in args.file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                prompts.append(line)
    prompts.extend(args.prompts)
    if not prompts:
        prompts = list(DEFAULT_PROMPTS)

    base_url = args.url.rstrip("/")
    headers = {
        "Authorization": f"Bearer {args.token}",
        "Content-Type": "application/json",
    }

    if args.wait > 0:
        wait_for_agent(base_url, headers, args.agent, args.wait)

    errors = 0
    for text in prompts:
        try:
            speech, elapsed_ms, payload = run_prompt(
                base_url, headers, args.agent, text, args.timeout
            )
            if args.json:
                print(json.dumps({"prompt": text, "elapsed_ms": round(elapsed_ms, 1), "response": payload}))
            else:
                print(f"[{elapsed_ms:6.0f} ms] {text:<44} => {speech}")
        except urllib.error.HTTPError as exc:
            errors += 1
            print(f"[  ERROR  ] {text:<44} => HTTP {exc.code}: {exc.reason}", file=sys.stderr)
        except Exception as exc:
            errors += 1
            print(f"[  ERROR  ] {text:<44} => {exc}", file=sys.stderr)

    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
