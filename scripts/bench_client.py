#!/usr/bin/env python3
"""Dev-only Wyoming benchmark client (never used at runtime).

Usage:
  bench_client.py --wait-ready <port> [--timeout 30]
  bench_client.py <port> <wav> <runs> [live|burst] [--warmup N] [--chunk-ms MS]

Measures `audio-stop` -> final `transcript` latency (median of <runs>).
`live` paces realistic chunks (default 64 ms, matching Wyoming/Home Assistant)
in real time; `burst` sends all audio immediately. Prints one JSON line.
"""

import argparse
import json
import socket
import statistics
import time
import wave


def send(sock, typ, data=None, payload=b""):
    body = json.dumps(data).encode() if data else b""
    header = {"type": typ}
    if body:
        header["data_length"] = len(body)
    if payload:
        header["payload_length"] = len(payload)
    sock.sendall(json.dumps(header).encode() + b"\n" + body + payload)


def recv(stream):
    line = stream.readline()
    if not line:
        return None, {}
    header = json.loads(line)
    if header.get("data_length"):
        data = json.loads(stream.read(header["data_length"]))
    else:
        data = header.get("data", {})
    if header.get("payload_length"):
        stream.read(header["payload_length"])
    return header["type"], data


def wait_ready(port, timeout):
    deadline = time.monotonic() + timeout
    last_err = None
    while time.monotonic() < deadline:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=2.0) as sock:
                sock.settimeout(5.0)
                stream = sock.makefile("rb")
                send(sock, "describe")
                typ, _ = recv(stream)
                if typ == "info":
                    return
        except OSError as exc:
            last_err = exc
        # Intentional readiness-poll backoff until deadline.
        time.sleep(0.05)  # nosemgrep
    raise SystemExit(f"timed out waiting for Wyoming server on 127.0.0.1:{port} ({last_err})")


def one_run(port, pcm, rate, realtime, chunk_ms):
    fmt = {"rate": rate, "width": 2, "channels": 1}
    chunk_bytes = max(2, int(rate * chunk_ms / 1000)) * 2
    with socket.create_connection(("127.0.0.1", port), timeout=10.0) as sock:
        sock.settimeout(60.0)
        stream = sock.makefile("rb")
        send(sock, "transcribe", {"language": "en"})
        send(sock, "audio-start", fmt)
        t0 = time.perf_counter()
        for i in range(0, len(pcm), chunk_bytes):
            chunk = pcm[i : i + chunk_bytes]
            if realtime:
                # A chunk is only available once its audio duration has elapsed.
                target = t0 + (i + len(chunk)) / (2 * rate)
                delay = target - time.perf_counter()
                if delay > 0:
                    time.sleep(delay)
            send(sock, "audio-chunk", fmt, chunk)
        t1 = time.perf_counter()
        send(sock, "audio-stop")
        while True:
            typ, data = recv(stream)
            if typ == "transcript" or typ is None:
                return (time.perf_counter() - t1) * 1000.0, data.get("text", "")


def main():
    parser = argparse.ArgumentParser(description="Wyoming STT benchmark client")
    parser.add_argument(
        "--wait-ready", type=int, metavar="PORT", help="Wait for Wyoming server readiness"
    )
    parser.add_argument("--timeout", type=float, default=30.0, help="Readiness timeout in seconds")
    parser.add_argument(
        "--warmup", type=int, default=0, help="Unmeasured warmup runs before timing"
    )
    parser.add_argument(
        "--chunk-ms", type=int, default=64, help="Chunk size in ms for live/burst (default: 64)"
    )
    parser.add_argument("args", nargs="*", help="<port> <wav> <runs> [live|burst]")
    ns = parser.parse_args()

    if ns.wait_ready is not None:
        wait_ready(ns.wait_ready, ns.timeout)
        return

    if len(ns.args) < 3:
        parser.error("expected <port> <wav> <runs> [live|burst]")

    port = int(ns.args[0])
    path = ns.args[1]
    runs = int(ns.args[2])
    mode = ns.args[3] if len(ns.args) > 3 else "live"
    if mode not in ("live", "burst"):
        parser.error(f"invalid mode {mode!r}; expected 'live' or 'burst'")

    with wave.open(path) as w:
        pcm = w.readframes(w.getnframes())
        rate = w.getframerate()

    realtime = mode == "live"
    for _ in range(ns.warmup):
        one_run(port, pcm, rate, realtime, ns.chunk_ms)

    results = [one_run(port, pcm, rate, realtime, ns.chunk_ms) for _ in range(runs)]
    ms = [r[0] for r in results]
    print(
        json.dumps(
            {
                "mode": mode,
                "wav": path.rsplit("/", 1)[-1],
                "median_ms": round(statistics.median(ms), 1),
                "runs": [round(m, 1) for m in ms],
                "text": results[-1][1],
            }
        )
    )


if __name__ == "__main__":
    main()
