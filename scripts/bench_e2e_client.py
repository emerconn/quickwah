#!/usr/bin/env python3
"""Dev-only end-to-end voice pipeline benchmark client (never used at runtime).

Supports benchmarking standalone containers (`quickwah-stt`, `quickwah-agent`,
`quickwah-tts`) and the all-in-one container (`quickwah`) over their native
wire protocols (Wyoming TCP for STT/TTS, HTTP/1.1 `/v1/chat/completions` for
the Conversation Agent) with zero third-party Python dependencies.

Subcommands:
  wait-wyoming <port> [--timeout 30]
  wait-http    <port> [--path /healthz] [--timeout 30]
  stt          <port> <wav> <runs> [live|burst] [--warmup N] [--chunk-ms MS]
  agent        <port> <runs> [--prompt ha_assist_multi|kitchen_lights]
                      [--cold-runs N] [--max-tokens N]
  tts          <port> <runs> [--warmup N] [--voice NAME] [--text TEXT]
  e2e          --stt-port P --agent-port P --tts-port P --wav PATH
               [--runs N] [--stt-mode burst|live] [--voice NAME]
               [--prompt ha_assist_multi|kitchen_lights] [--tts-text TEXT]
"""

import argparse
import http.client
import json
import socket
import statistics
import time
import wave

# Exact 6-tool HA Assist schema matching `crates/needle-engine/examples/bench_needle.rs`.
SET_LIGHTS_TOOL = {
    "type": "function",
    "function": {
        "name": "set_lights",
        "description": "Turn lights on or off in a room, optionally setting brightness.",
        "parameters": {
            "type": "object",
            "properties": {
                "room": {"type": "string", "description": "Room name"},
                "state": {"type": "string", "enum": ["on", "off"]},
                "brightness": {"type": "integer", "description": "Brightness 0-100"},
            },
            "required": ["room", "state"],
        },
    },
}

HA_ASSIST_TOOLS = [
    SET_LIGHTS_TOOL,
    {
        "type": "function",
        "function": {
            "name": "set_temperature",
            "description": "Set target temperature on a thermostat in a room.",
            "parameters": {
                "type": "object",
                "properties": {
                    "room": {"type": "string", "description": "Room or zone name"},
                    "temperature": {"type": "number", "description": "Target temperature"},
                    "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
                },
                "required": ["room", "temperature"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_cover_position",
            "description": "Open, close, or set position of blinds, shades, or garage doors.",
            "parameters": {
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "Cover or room name"},
                    "position": {"type": "integer", "description": "0 closed to 100 open"},
                },
                "required": ["name", "position"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_lock",
            "description": "Lock or unlock a door lock.",
            "parameters": {
                "type": "object",
                "properties": {
                    "door": {"type": "string", "description": "Door name"},
                    "locked": {"type": "boolean"},
                },
                "required": ["door", "locked"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_timer",
            "description": "Start a countdown timer with an optional label.",
            "parameters": {
                "type": "object",
                "properties": {
                    "duration_seconds": {
                        "type": "integer",
                        "description": "Timer length in seconds",
                    },
                    "label": {"type": "string", "description": "Optional timer name"},
                },
                "required": ["duration_seconds"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "control_media",
            "description": "Control media playback or volume on a speaker or TV.",
            "parameters": {
                "type": "object",
                "properties": {
                    "device": {"type": "string", "description": "Speaker or TV name"},
                    "action": {
                        "type": "string",
                        "enum": ["play", "pause", "stop", "next", "volume"],
                    },
                    "volume": {"type": "integer", "description": "Volume 0-100"},
                },
                "required": ["device", "action"],
            },
        },
    },
]

QUICKWAH_COMPACT_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "set_lights",
            "description": "Turn lights on or off, or set their brightness (0-100) or color.",
            "parameters": {
                "type": "object",
                "properties": {
                    "action": {"type": "string", "enum": ["on", "off"]},
                    "area": {
                        "type": "string",
                        "enum": [
                            "all",
                            "bedroom",
                            "garage",
                            "hallway",
                            "kitchen",
                            "living room",
                            "office",
                        ],
                    },
                    "brightness": {"type": "integer", "minimum": 0, "maximum": 100},
                    "color": {
                        "type": "string",
                        "enum": [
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
                        ],
                    },
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "set_thermostat",
            "description": "Set HVAC mode (heat, cool, auto, off) or target temperature in degrees.",
            "parameters": {
                "type": "object",
                "properties": {
                    "mode": {"type": "string", "enum": ["off", "heat", "cool", "auto", "fan_only"]},
                    "temperature": {"type": "number", "minimum": 50, "maximum": 90},
                },
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_state",
            "description": "Check the current status, temperature, or weather.",
            "parameters": {
                "type": "object",
                "properties": {
                    "target": {
                        "type": "string",
                        "enum": ["thermostat", "weather", "outside", "kitchen", "bedroom"],
                    }
                },
                "required": ["target"],
            },
        },
    },
]

PROMPTS = {
    "kitchen_lights": {
        "system": "date: 2026-09-18 Fri 09:41",
        "tools": [SET_LIGHTS_TOOL],
        "utterance": "turn on the kitchen lights",
        "reply": "Turned on the kitchen lights.",
    },
    "quickwah_compact": {
        "system": "You are a Home Assistant voice assistant.\nControl the smart home using the provided tools.",
        "tools": QUICKWAH_COMPACT_TOOLS,
        "utterance": "Set all lights to 1 percent.",
        "reply": "Set all lights to 1%.",
    },
    "ha_assist_multi": {
        "system": "date: 2026-09-18 Fri 09:41",
        "tools": HA_ASSIST_TOOLS,
        "utterance": "set the living room thermostat to 70 degrees fahrenheit",
        "reply": "The living room thermostat is set to seventy degrees.",
    },
}


# ---------------------------------------------------------------------------
# Wyoming wire helpers (STT & TTS)
# ---------------------------------------------------------------------------


def wyoming_send(sock, typ, data=None, payload=b""):
    body = json.dumps(data).encode() if data else b""
    header = {"type": typ}
    if body:
        header["data_length"] = len(body)
    if payload:
        header["payload_length"] = len(payload)
    sock.sendall(json.dumps(header).encode() + b"\n" + body + payload)


def wyoming_recv(stream):
    line = stream.readline()
    if not line:
        return None, {}, b""
    header = json.loads(line)
    if header.get("data_length"):
        data = json.loads(stream.read(header["data_length"]))
    else:
        data = header.get("data", {})
    payload = stream.read(header["payload_length"]) if header.get("payload_length") else b""
    return header["type"], data, payload


def wait_wyoming(port, timeout):
    t0 = time.perf_counter()
    deadline = time.monotonic() + timeout
    last_err: str | OSError | None = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.settimeout(5.0)
                stream = sock.makefile("rb")
                wyoming_send(sock, "describe")
                typ, _, _ = wyoming_recv(stream)
                if typ == "info":
                    return (time.perf_counter() - t0) * 1000.0
        except OSError as exc:
            last_err = exc
        # Intentional readiness-poll backoff until deadline.
        time.sleep(0.05)  # nosemgrep
    raise SystemExit(f"timed out waiting for Wyoming server on 127.0.0.1:{port} ({last_err})")


def wait_http(port, path, timeout):
    t0 = time.perf_counter()
    deadline = time.monotonic() + timeout
    last_err: str | OSError | None = None
    while time.monotonic() < deadline:
        try:
            conn = http.client.HTTPConnection("127.0.0.1", port, timeout=2.0)
            conn.request("GET", path)
            resp = conn.getresponse()
            resp.read()
            conn.close()
            if 200 <= resp.status < 300:
                return (time.perf_counter() - t0) * 1000.0
            last_err = f"HTTP {resp.status}"
        except OSError as exc:
            last_err = exc
        # Intentional readiness-poll backoff until deadline.
        time.sleep(0.05)  # nosemgrep
    raise SystemExit(f"timed out waiting for HTTP server on 127.0.0.1:{port}{path} ({last_err})")


# ---------------------------------------------------------------------------
# Stage runners
# ---------------------------------------------------------------------------


def run_stt_once(port, pcm, rate, realtime, chunk_ms):
    fmt = {"rate": rate, "width": 2, "channels": 1}
    chunk_bytes = max(2, int(rate * chunk_ms / 1000)) * 2
    with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
        sock.settimeout(60.0)
        stream = sock.makefile("rb")
        wyoming_send(sock, "transcribe", {"language": "en"})
        wyoming_send(sock, "audio-start", fmt)
        t0 = time.perf_counter()
        for i in range(0, len(pcm), chunk_bytes):
            chunk = pcm[i : i + chunk_bytes]
            if realtime:
                target = t0 + (i + len(chunk)) / (2 * rate)
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            wyoming_send(sock, "audio-chunk", fmt, chunk)
        t1 = time.perf_counter()
        wyoming_send(sock, "audio-stop")
        while True:
            typ, data, _ = wyoming_recv(stream)
            if typ == "transcript" or typ is None:
                return (time.perf_counter() - t1) * 1000.0, data.get("text", "")


def run_agent_once(port, prompt_name, max_tokens=128, system_override=None):
    spec = PROMPTS[prompt_name]
    system_text = system_override if system_override is not None else spec["system"]
    payload = {
        "model": "needle-3",
        "messages": [
            {"role": "system", "content": system_text},
            {"role": "user", "content": spec["utterance"]},
        ],
        "tools": spec["tools"],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    body = json.dumps(payload).encode()
    conn = http.client.HTTPConnection("127.0.0.1", port, timeout=180.0)
    t0 = time.perf_counter()
    conn.request(
        "POST",
        "/v1/chat/completions",
        body=body,
        headers={"Content-Type": "application/json"},
    )
    resp = conn.getresponse()
    raw = resp.read()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    conn.close()
    if resp.status != 200:
        raise RuntimeError(f"agent returned HTTP {resp.status}: {raw.decode(errors='replace')}")
    data = json.loads(raw)
    usage = data.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message", {})
    tool_calls = msg.get("tool_calls") or []
    return {
        "ms": elapsed_ms,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "tool_calls": len(tool_calls),
        "finish_reason": choice.get("finish_reason", ""),
    }


def run_tts_once(port, text, voice=None):
    req = {"text": text}
    if voice:
        req["voice"] = {"name": voice}
    with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
        sock.settimeout(120.0)
        stream = sock.makefile("rb")
        t0 = time.perf_counter()
        wyoming_send(sock, "synthesize", req)
        rate = 24000
        width = 2
        channels = 1
        total_bytes = 0
        first_chunk_ms = None
        while True:
            typ, data, payload = wyoming_recv(stream)
            if typ == "audio-start":
                rate = data.get("rate", 24000)
                width = data.get("width", 2)
                channels = data.get("channels", 1)
            elif typ == "audio-chunk":
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - t0) * 1000.0
                total_bytes += len(payload)
            elif typ == "audio-stop" or typ is None:
                total_ms = (time.perf_counter() - t0) * 1000.0
                break
        denom = max(1, rate * width * channels)
        audio_s = total_bytes / denom
        rtf = (total_ms / 1000.0) / audio_s if audio_s > 0 else 0.0
        return {
            "ms": total_ms,
            "first_chunk_ms": first_chunk_ms if first_chunk_ms is not None else total_ms,
            "audio_s": audio_s,
            "rtf": rtf,
            "bytes": total_bytes,
            "rate": rate,
        }


# ---------------------------------------------------------------------------
# CLI subcommands
# ---------------------------------------------------------------------------


def cmd_wait_wyoming(ns):
    ms = wait_wyoming(ns.port, ns.timeout)
    print(json.dumps({"ready_ms": round(ms, 1)}))


def cmd_wait_http(ns):
    ms = wait_http(ns.port, ns.path, ns.timeout)
    print(json.dumps({"ready_ms": round(ms, 1)}))


def cmd_stt(ns):
    with wave.open(ns.wav) as w:
        pcm = w.readframes(w.getnframes())
        rate = w.getframerate()
    realtime = ns.mode == "live"
    for _ in range(ns.warmup):
        run_stt_once(ns.port, pcm, rate, realtime, ns.chunk_ms)
    results = [run_stt_once(ns.port, pcm, rate, realtime, ns.chunk_ms) for _ in range(ns.runs)]
    ms = [r[0] for r in results]
    print(
        json.dumps(
            {
                "stage": "stt",
                "mode": ns.mode,
                "wav": ns.wav.rsplit("/", 1)[-1],
                "median_ms": round(statistics.median(ms), 1),
                "runs": [round(m, 1) for m in ms],
                "text": results[-1][1],
            }
        )
    )


def cmd_agent(ns):
    # Cold runs: vary system prompt slightly per cold run to guarantee a fresh prefix cache miss.
    cold_results = []
    for idx in range(ns.cold_runs):
        sys_prompt = f"{PROMPTS[ns.prompt]['system']} [cold-{idx}-{time.monotonic_ns()}]"
        cold_results.append(run_agent_once(ns.port, ns.prompt, ns.max_tokens, sys_prompt))

    # Prime the canonical prefix once (also counts as a cold run if cold_runs == 0).
    prime = run_agent_once(ns.port, ns.prompt, ns.max_tokens)
    if ns.cold_runs == 0:
        cold_results.append(prime)

    # Cached-prefix runs: reuse the exact same system + tools prefix.
    cached_results = [run_agent_once(ns.port, ns.prompt, ns.max_tokens) for _ in range(ns.runs)]

    cold_ms = [r["ms"] for r in cold_results]
    cached_ms = [r["ms"] for r in cached_results]
    comp_toks = [r["completion_tokens"] for r in cached_results]
    med_cached = statistics.median(cached_ms)
    med_toks = statistics.median(comp_toks) if comp_toks else 0
    # Approximate effective turn tok/s on cached turns (completion_tokens / cached_turn_s).
    eff_tok_s = (med_toks / (med_cached / 1000.0)) if med_cached > 0 and med_toks > 0 else 0.0

    print(
        json.dumps(
            {
                "stage": "agent",
                "prompt": ns.prompt,
                "cold_median_ms": round(statistics.median(cold_ms), 1),
                "cold_runs": [round(m, 1) for m in cold_ms],
                "cached_median_ms": round(med_cached, 1),
                "cached_runs": [round(m, 1) for m in cached_ms],
                "prompt_tokens": cached_results[-1]["prompt_tokens"],
                "completion_tokens": int(med_toks),
                "cached_tok_s": round(eff_tok_s, 1),
                "tool_calls": cached_results[-1]["tool_calls"],
            }
        )
    )


def cmd_tts(ns):
    text = ns.text or PROMPTS["ha_assist_multi"]["reply"]
    for _ in range(ns.warmup):
        run_tts_once(ns.port, text, ns.voice)
    results = [run_tts_once(ns.port, text, ns.voice) for _ in range(ns.runs)]
    ms = [r["ms"] for r in results]
    first_ms = [r["first_chunk_ms"] for r in results]
    rtfs = [r["rtf"] for r in results]
    print(
        json.dumps(
            {
                "stage": "tts",
                "text": text,
                "voice": ns.voice or "default",
                "median_ms": round(statistics.median(ms), 1),
                "first_chunk_median_ms": round(statistics.median(first_ms), 1),
                "audio_s": round(results[-1]["audio_s"], 2),
                "median_rtf": round(statistics.median(rtfs), 3),
                "runs": [round(m, 1) for m in ms],
            }
        )
    )


def cmd_e2e(ns):
    with wave.open(ns.wav) as w:
        pcm = w.readframes(w.getnframes())
        rate = w.getframerate()
    realtime = ns.stt_mode == "live"
    reply_text = ns.tts_text or PROMPTS[ns.prompt]["reply"]

    # 1. Cold E2E turn (fresh agent prefix + STT + TTS).
    stt_cold_ms, stt_text = run_stt_once(ns.stt_port, pcm, rate, realtime, ns.chunk_ms)
    agent_cold = run_agent_once(
        ns.agent_port,
        ns.prompt,
        ns.max_tokens,
        system_override=f"{PROMPTS[ns.prompt]['system']} [e2e-cold-{time.monotonic_ns()}]",
    )
    tts_cold = run_tts_once(ns.tts_port, reply_text, ns.voice)
    cold_total_ms = stt_cold_ms + agent_cold["ms"] + tts_cold["ms"]

    # 2. Prime the canonical agent prefix once (so subsequent turns hit PrefixKvCache).
    run_agent_once(ns.agent_port, ns.prompt, ns.max_tokens)

    # 3. Measured cached-prefix E2E turns (STT -> Agent -> TTS sequentially).
    stt_list, agent_list, tts_list, total_list, tok_list = [], [], [], [], []
    for _ in range(ns.runs):
        s_ms, stt_text = run_stt_once(ns.stt_port, pcm, rate, realtime, ns.chunk_ms)
        a_res = run_agent_once(ns.agent_port, ns.prompt, ns.max_tokens)
        t_res = run_tts_once(ns.tts_port, reply_text, ns.voice)
        stt_list.append(s_ms)
        agent_list.append(a_res["ms"])
        tts_list.append(t_res["ms"])
        total_list.append(s_ms + a_res["ms"] + t_res["ms"])
        tok_list.append(a_res["completion_tokens"])

    med_stt = statistics.median(stt_list)
    med_agent = statistics.median(agent_list)
    med_tts = statistics.median(tts_list)
    med_total = statistics.median(total_list)
    med_toks = statistics.median(tok_list) if tok_list else 0

    print(
        json.dumps(
            {
                "stage": "e2e",
                "prompt": ns.prompt,
                "stt_mode": ns.stt_mode,
                "wav": ns.wav.rsplit("/", 1)[-1],
                "cold_stt_ms": round(stt_cold_ms, 1),
                "cold_agent_ms": round(agent_cold["ms"], 1),
                "cold_tts_ms": round(tts_cold["ms"], 1),
                "cold_total_ms": round(cold_total_ms, 1),
                "cached_stt_median_ms": round(med_stt, 1),
                "cached_agent_median_ms": round(med_agent, 1),
                "cached_tts_median_ms": round(med_tts, 1),
                "cached_total_median_ms": round(med_total, 1),
                "agent_completion_tokens": int(med_toks),
                "tts_audio_s": round(tts_cold["audio_s"], 2),
                "stt_text": stt_text,
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description="Quickwah end-to-end benchmark client")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("wait-wyoming")
    p.add_argument("port", type=int)
    p.add_argument("--timeout", type=float, default=30.0)
    p.set_defaults(func=cmd_wait_wyoming)

    p = sub.add_parser("wait-http")
    p.add_argument("port", type=int)
    p.add_argument("--path", default="/healthz")
    p.add_argument("--timeout", type=float, default=30.0)
    p.set_defaults(func=cmd_wait_http)

    p = sub.add_parser("stt")
    p.add_argument("port", type=int)
    p.add_argument("wav")
    p.add_argument("runs", type=int)
    p.add_argument("mode", nargs="?", default="burst", choices=("burst", "live"))
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--chunk-ms", type=int, default=64)
    p.set_defaults(func=cmd_stt)

    p = sub.add_parser("agent")
    p.add_argument("port", type=int)
    p.add_argument("runs", type=int)
    p.add_argument("--prompt", default="ha_assist_multi", choices=tuple(PROMPTS.keys()))
    p.add_argument("--cold-runs", type=int, default=3)
    p.add_argument("--max-tokens", type=int, default=128)
    p.set_defaults(func=cmd_agent)

    p = sub.add_parser("tts")
    p.add_argument("port", type=int)
    p.add_argument("runs", type=int)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--voice", default=None)
    p.add_argument("--text", default=None)
    p.set_defaults(func=cmd_tts)

    p = sub.add_parser("e2e")
    p.add_argument("--stt-port", type=int, required=True)
    p.add_argument("--agent-port", type=int, required=True)
    p.add_argument("--tts-port", type=int, required=True)
    p.add_argument("--wav", required=True)
    p.add_argument("--runs", type=int, default=5)
    p.add_argument("--stt-mode", default="burst", choices=("burst", "live"))
    p.add_argument("--chunk-ms", type=int, default=64)
    p.add_argument("--prompt", default="ha_assist_multi", choices=tuple(PROMPTS.keys()))
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--voice", default=None)
    p.add_argument("--tts-text", default=None)
    p.set_defaults(func=cmd_e2e)

    ns = parser.parse_args()
    ns.func(ns)


if __name__ == "__main__":
    main()
