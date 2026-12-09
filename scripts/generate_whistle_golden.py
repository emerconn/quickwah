#!/usr/bin/env python3
"""Generate golden reference outputs for Whistle from the official cactus-compute engine.

Dev-only script. Requires `cactus-compute` (installable via `uv` with Python 3.12):

    uv venv --python 3.12 /tmp/cactus-venv
    uv pip install --python /tmp/cactus-venv/bin/python cactus-compute
    /tmp/cactus-venv/bin/python scripts/generate_whistle_golden.py
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import cactus


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def wav_info(path: Path) -> dict:
    with wave.open(str(path), "rb") as w:
        nframes = w.getnframes()
        rate = w.getframerate()
        return {
            "channels": w.getnchannels(),
            "sample_width_bytes": w.getsampwidth(),
            "sample_rate": rate,
            "num_samples": nframes,
            "duration_s": round(nframes / rate, 4),
        }


def save_embed_f32(path: Path, values: list[float]) -> tuple[str, float]:
    raw = struct.pack(f"<{len(values)}f", *values)
    path.write_bytes(raw)
    digest = hashlib.sha256(raw).hexdigest()
    l2 = math.sqrt(sum(v * v for v in values))
    return digest, l2


def strip_timing(res: dict) -> dict:
    out = {"text": res.get("text", ""), "language": res.get("language", "")}
    if "words" in res:
        out["words"] = res["words"]
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=repo_root / "models" / "whistle.cact",
        help="Path to whistle.cact",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=repo_root / "tests" / "fixtures",
        help="Directory containing input WAV fixtures",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=repo_root / "tests" / "fixtures" / "golden.json",
        help="Output JSON path",
    )
    args = parser.parse_args()

    model_path = args.model.resolve()
    fixtures_dir = args.fixtures_dir.resolve()
    out_path = args.out.resolve()

    whistle = cactus.Whistle(weights=str(model_path))

    try:
        pkg_version = importlib.metadata.version("cactus-compute")
    except importlib.metadata.PackageNotFoundError:
        pkg_version = "unknown"

    specs: list[dict[str, Any]] = [
        {
            "name": "jfk_short",
            "wav": "jfk_short.wav",
            "speech": True,
            "forced_languages": ["en", "pl"],
            "keyword_sets": [["Americans"], ["fellow Americans", "country"]],
        },
        {
            "name": "jfk",
            "wav": "jfk.wav",
            "speech": True,
            "forced_languages": ["en"],
            "keyword_sets": [["fellow Americans", "country"]],
        },
        {
            "name": "silence",
            "wav": "silence.wav",
            "speech": False,
            "forced_languages": [],
            "keyword_sets": [["hello"]],
        },
    ]

    fixtures_out = {}
    for spec in specs:
        wav_path = fixtures_dir / spec["wav"]
        if not wav_path.is_file():
            raise FileNotFoundError(f"Missing fixture: {wav_path}")

        info = wav_info(wav_path)
        embed = whistle.embed(str(wav_path))
        embed_width = 512
        embed_frames = len(embed) // embed_width
        if len(embed) != embed_frames * embed_width:
            raise ValueError(f"Unexpected embed length {len(embed)} for {spec['wav']}")

        embed_filename = f"{spec['name']}.embed.f32"
        embed_sha256, embed_l2 = save_embed_f32(fixtures_dir / embed_filename, embed)

        entry = {
            "wav": spec["wav"],
            "wav_sha256": sha256_file(wav_path),
            **info,
            "embed_file": embed_filename,
            "embed_frames": embed_frames,
            "embed_width": embed_width,
            "embed_sha256": embed_sha256,
            "embed_l2_norm": round(embed_l2, 6),
            "embed_head_16": [round(v, 6) for v in embed[:16]],
            "transcribe_default": strip_timing(whistle.transcribe(str(wav_path))),
            "transcribe_forced": {},
            "transcribe_keywords": [],
        }

        for lang in spec["forced_languages"]:
            entry["transcribe_forced"][lang] = strip_timing(
                whistle.transcribe(str(wav_path), language=lang)
            )

        for kws in spec["keyword_sets"]:
            res = strip_timing(whistle.transcribe(str(wav_path), keywords=kws))
            entry["transcribe_keywords"].append({"keywords": kws, **res})

        if spec["speech"]:
            entry["transcribe_word_timestamps"] = strip_timing(
                whistle.transcribe(str(wav_path), word_timestamps=True)
            )

        fixtures_out[spec["name"]] = entry

    golden = {
        "model": {
            "repo": "Cactus-Compute/whistle",
            "file": "whistle.cact",
            "size_bytes": model_path.stat().st_size,
            "sha256": sha256_file(model_path),
        },
        "oracle": {
            "package": "cactus-compute",
            "version": pkg_version,
        },
        "fixtures": fixtures_out,
    }

    out_path.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(fixtures_out)} fixtures)")


if __name__ == "__main__":
    main()
