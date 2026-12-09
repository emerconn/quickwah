#!/usr/bin/env python3
"""Generate pinned golden fixtures for Cactus Needle 3 (Issue #115).

Computes deterministic reference outputs directly from `models/needle3.cact` using:
  1. `RefTokenizer` (exact port of `cactus-compute/cactus` `cactus/model/export.py`).
  2. Quantized float32 (`quant=True`) forward pass (exact port of `cactus/model/architecture.py`
     and `cactus/model/quantize.py` with CQ2/CQ4 unpacked weights, int8 activation fake-quant,
     per-head int8 Q/K/V fake-quant, sliding-window=1024 + global mask, engrams, and
     subnetwork mHC lane bias across ladder depths L=8, 12, 16, 20).
  3. Optional cross-check against the official `cactus-compute` native runtime at L=20.

Usage:
    /tmp/cactus-venv/bin/python scripts/generate_needle_golden.py
    /tmp/cactus-venv/bin/python scripts/generate_needle_golden.py --cross-check-cactus
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any

import numpy as np

# ---------------------------------------------------------------------------
# Constants matching cactus/model/export.py, config.py, architecture.py
# ---------------------------------------------------------------------------

EXPECTED_MODEL_SIZE = 35_335_380
EXPECTED_MODEL_SHA256 = "c9d915eca282ed42d1a09b143b592adb4cc6744ffe2d294adf5cfc5548170c38"
CACT_TAG = 0x05E12A84
HDR_FMT = "<48If"
REC_FMT = "<BBHIIIIQQII"
FP16, FP32, CQ, RAW = 1, 2, 3, 4

TK_HDR_FMT = "<IIIIIBBH"
TK_REC_FMT = "<fBH"
TK_NORMAL, TK_UNKNOWN, TK_CONTROL, TK_USER_DEFINED, TK_BYTE = 0, 1, 2, 3, 4
SP_META_SPACE = "\u2581"

PAD_ID = 0
EOS_ID = 1
BOS_ID = 2
UNK_ID = 3
IM_START_ID = 4
IM_END_ID = 5
THINK_START_ID = 6
THINK_END_ID = 7
TOOLS_START_ID = 8
TOOLS_END_ID = 9
TOOL_CALL_START_ID = 10
TOOL_CALL_END_ID = 11

ENGRAM_SEED = 0x9E3779B9
ENGRAM_PRIME = 0x01000193

NEEDLE3_LADDER_ORDER = (
    0,
    19,
    9,
    14,
    4,
    6,
    11,
    16,
    2,
    7,
    12,
    17,
    1,
    3,
    5,
    8,
    10,
    13,
    15,
    18,
)
LADDER_DEPTHS = (8, 12, 16, 20)
MAX_DECODE_TOKENS = 128


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# ---------------------------------------------------------------------------
# .cact loader + CQ unpacker (matching cactus/model/export.py)
# ---------------------------------------------------------------------------


def _walsh_hadamard(group: int) -> np.ndarray:
    h = np.array([[1.0]], dtype=np.float32)
    while h.shape[0] < group:
        h = np.block([[h, h], [h, -h]])
    return (h / math.sqrt(group)).astype(np.float32)


def _unpack_lsb(packed: np.ndarray, bits: int, in_pad: int) -> np.ndarray:
    out = packed.shape[0]
    chunks = packed.reshape(out, in_pad // 8, bits).astype(np.uint64)
    word = np.zeros(chunks.shape[:-1], dtype=np.uint64)
    for b in range(bits):
        word |= chunks[..., b] << (8 * b)
    idx = np.empty((out, in_pad // 8, 8), dtype=np.uint8)
    mask = (1 << bits) - 1
    for i in range(8):
        idx[..., i] = (word >> (i * bits)) & mask
    return idx.reshape(out, in_pad)


def _cq_unpack(
    packed: np.ndarray,
    norms: np.ndarray,
    out: int,
    in_dim: int,
    bits: int,
    group: int,
    cb_full: np.ndarray,
    h_mat: np.ndarray,
) -> np.ndarray:
    if bits == 2:
        cb = cb_full[0:4]
    elif bits == 3:
        cb = cb_full[4:12]
    elif bits == 4:
        cb = cb_full[12:28]
    else:
        raise ValueError(f"Unsupported CQ bits={bits}")
    in_pad = (in_dim + group - 1) // group * group
    idx = _unpack_lsb(packed, bits, in_pad)
    unit = cb[idx].reshape(out, in_pad // group, group)
    rot = unit * norms.reshape(out, in_pad // group, 1).astype(np.float32)
    w = (rot @ h_mat).reshape(out, in_pad)
    return w[:, :in_dim].astype(np.float32, copy=False)


def load_cact(path: Path) -> tuple[dict[str, Any], list[Any]]:
    raw = path.read_bytes()
    hdr = struct.unpack_from(HDR_FMT, raw, 0)
    tag, num_tensors, cb_n, kv_window, kv_bits = hdr[:5]
    if tag != CACT_TAG:
        raise ValueError(f"unexpected tag 0x{tag:08x}")
    geom_keys = (
        "vocab_size",
        "out_vocab",
        "d_model",
        "num_heads",
        "num_kv_heads",
        "num_layers",
        "qk_head_dim",
        "v_head_dim",
        "max_seq_len",
        "hada_n",
        "mhc_lanes",
        "sliding_window",
        "global_mask_lo",
        "global_mask_hi",
        "qkv_conv_taps",
        "engram_slots",
        "engram_sub_dim",
        "num_engram_tables",
        "engram_conv_taps",
        "engram_conv_dilation",
        "engram_seed_heads",
    )
    geom = dict(zip(geom_keys, hdr[5:26], strict=True))
    gmask = geom.pop("global_mask_lo") | (geom.pop("global_mask_hi") << 32)
    geom["global_layers"] = tuple(i for i in range(geom["num_layers"]) if (gmask >> i) & 1)
    num_orders, orders4 = hdr[26], hdr[27:31]
    num_sites, sites16 = hdr[31], hdr[32:48]
    geom["engram_orders"] = tuple(orders4[:num_orders])
    geom["engram_layers"] = tuple(sites16[:num_sites])
    geom["rope_theta"] = hdr[48]

    off = struct.calcsize(HDR_FMT)
    cb_full = np.frombuffer(raw[off : off + cb_n * 4], dtype=np.float32).copy()
    off += cb_n * 4

    h_cache: dict[int, np.ndarray] = {}
    rec_size = struct.calcsize(REC_FMT)
    tensors: list[Any] = []
    for _ in range(num_tensors):
        rec = struct.unpack_from(REC_FMT, raw, off)
        off += rec_size
        dtype, ndim = rec[0], rec[1]
        shape = tuple(rec[3 : 3 + ndim])
        offset, nbytes, group, bits = rec[7], rec[8], rec[9], rec[10]
        blob = raw[offset : offset + nbytes]
        if dtype == FP16:
            tensors.append(np.frombuffer(blob, dtype=np.float16).reshape(shape).astype(np.float32))
        elif dtype == FP32:
            tensors.append(np.frombuffer(blob, dtype=np.float32).reshape(shape).copy())
        elif dtype == CQ:
            out, in_dim = shape
            in_pad = (in_dim + group - 1) // group * group
            n_packed = out * (in_pad * bits // 8)
            packed = np.frombuffer(blob[:n_packed], dtype=np.uint8).reshape(out, -1)
            norms = np.frombuffer(blob[n_packed:], dtype=np.float16).reshape(out, in_pad // group)
            if group not in h_cache:
                h_cache[group] = _walsh_hadamard(group)
            tensors.append(
                _cq_unpack(packed, norms, out, in_dim, bits, group, cb_full, h_cache[group])
            )
        elif dtype == RAW:
            tensors.append(blob)
        else:
            raise ValueError(f"Unknown tensor dtype={dtype}")

    meta = {
        "num_tensors": num_tensors,
        "kv_window": kv_window,
        "kv_bits": kv_bits,
        **geom,
    }
    return meta, tensors


# ---------------------------------------------------------------------------
# RefTokenizer (exact port of cactus/model/export.py:RefTokenizer)
# ---------------------------------------------------------------------------


class RefTokenizer:
    def __init__(self, blob: bytes) -> None:
        off = struct.calcsize(TK_HDR_FMT)
        n, pad, eos, bos, unk, add_dummy, byte_fb, _ = struct.unpack_from(TK_HDR_FMT, blob, 0)
        rec_size = struct.calcsize(TK_REC_FMT)
        pieces: list[str] = []
        scores: list[float] = []
        types: list[int] = []
        for _ in range(n):
            score, t, ln = struct.unpack_from(TK_REC_FMT, blob, off)
            off += rec_size
            pieces.append(blob[off : off + ln].decode("utf-8"))
            scores.append(score)
            types.append(t)
            off += ln
        self.pieces = pieces
        self.scores = scores
        self.types = types
        self.pad_id = pad
        self.eos_id = eos
        self.bos_id = bos
        self.unk_id = unk
        self.add_dummy = bool(add_dummy)
        self.byte_fallback = bool(byte_fb)
        self.p2id = {p: i for i, p in enumerate(pieces)}
        self.byte_id = {
            int(p[3:5], 16): i
            for i, (p, t) in enumerate(zip(pieces, types, strict=True))
            if t == TK_BYTE
        }
        self.markers = sorted(
            (p for p, t in zip(pieces, types, strict=True) if t == TK_USER_DEFINED),
            key=len,
            reverse=True,
        )

    def _bpe(self, seg: str) -> list[int]:
        if not seg:
            return []
        syms = list(seg)
        while len(syms) > 1:
            best_score: float | None = None
            best_j = -1
            for j in range(len(syms) - 1):
                idx = self.p2id.get(syms[j] + syms[j + 1])
                if idx is not None and (best_score is None or self.scores[idx] > best_score):
                    best_score = self.scores[idx]
                    best_j = j
            if best_j < 0:
                break
            syms[best_j : best_j + 2] = [syms[best_j] + syms[best_j + 1]]
        ids: list[int] = []
        for s in syms:
            idx = self.p2id.get(s)
            if idx is not None:
                ids.append(idx)
            elif self.byte_fallback:
                ids.extend(self.byte_id[b] for b in s.encode("utf-8"))
            else:
                ids.append(self.unk_id)
        return ids

    def encode(self, text: str) -> list[int]:
        if not text:
            return []
        esc = text.replace(" ", SP_META_SPACE)
        if self.add_dummy:
            esc = SP_META_SPACE + esc
        ids: list[int] = []
        buf: list[str] = []
        i, n = 0, len(esc)
        while i < n:
            marker = next((m for m in self.markers if esc.startswith(m, i)), None)
            if marker is not None:
                ids.extend(self._bpe("".join(buf)))
                buf = []
                ids.append(self.p2id[marker])
                i += len(marker)
            else:
                buf.append(esc[i])
                i += 1
        ids.extend(self._bpe("".join(buf)))
        return ids

    def decode(self, ids: list[int]) -> str:
        buf = bytearray()
        for i in ids:
            t = self.types[i]
            if t == TK_BYTE:
                buf.append(int(self.pieces[i][3:5], 16))
            elif t in (TK_CONTROL, TK_UNKNOWN):
                continue
            else:
                buf.extend(self.pieces[i].encode("utf-8"))
        text = buf.decode("utf-8", "replace").replace(SP_META_SPACE, " ")
        if self.add_dummy and text.startswith(" "):
            text = text[1:]
        return text


# ---------------------------------------------------------------------------
# Quantized float32 (quant=True) Needle 3 forward pass (NumPy)
# ---------------------------------------------------------------------------


def fake_quant8(x: np.ndarray) -> np.ndarray:
    """Symmetric int8 fake quantization along the last axis (qmax=127)."""
    absmax = np.max(np.abs(x), axis=-1, keepdims=True)
    scale = np.where(absmax > 0.0, absmax / 127.0, 1.0)
    q = np.clip(np.round(x / scale), -128.0, 127.0) * scale
    return q.astype(np.float32, copy=False)


def zc_rms_norm(x: np.ndarray, scale: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return ((1.0 + scale) * x / rms).astype(np.float32, copy=False)


def rms_unit(x: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)).astype(
        np.float32, copy=False
    )


def sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(x, -80.0, 80.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32, copy=False)


def softmax(x: np.ndarray, axis: int = -1) -> np.ndarray:
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return (e / np.sum(e, axis=axis, keepdims=True)).astype(np.float32, copy=False)


def silu(x: np.ndarray) -> np.ndarray:
    return (x * sigmoid(x)).astype(np.float32, copy=False)


def sinkhorn(logits: np.ndarray, iters: int = 20) -> np.ndarray:
    log_k = logits.astype(np.float32, copy=True)
    for _ in range(iters):
        m1 = np.max(log_k, axis=-1, keepdims=True)
        log_k = log_k - (m1 + np.log(np.sum(np.exp(log_k - m1), axis=-1, keepdims=True)))
        m2 = np.max(log_k, axis=-2, keepdims=True)
        log_k = log_k - (m2 + np.log(np.sum(np.exp(log_k - m2), axis=-2, keepdims=True)))
    return np.exp(log_k).astype(np.float32, copy=False)


def _shift_right(x: np.ndarray, offset: int) -> np.ndarray:
    if offset == 0:
        return x
    if offset >= x.shape[0]:
        return np.zeros_like(x)
    out = np.zeros_like(x)
    out[offset:] = x[:-offset]
    return out


class NeedleQuantF32Oracle:
    """Pure-NumPy float32 reference with quant=True matching architecture.py."""

    def __init__(self, meta: dict[str, Any], tensors: list[Any]) -> None:
        self.meta = meta
        self.d_model = meta["d_model"]
        self.num_heads = meta["num_heads"]
        self.num_kv_heads = meta["num_kv_heads"]
        self.num_layers = meta["num_layers"]
        self.qk_hd = meta["qk_head_dim"]
        self.v_hd = meta["v_head_dim"]
        self.hada_n = meta["hada_n"]
        self.mhc_lanes = meta["mhc_lanes"]
        self.sliding_window = meta["sliding_window"]
        self.global_layers = set(meta["global_layers"])
        self.qkv_conv_taps = meta["qkv_conv_taps"]
        self.engram_slots = meta["engram_slots"]
        self.engram_sub_dim = meta["engram_sub_dim"]
        self.num_engram_tables = meta["num_engram_tables"]
        self.engram_orders = meta["engram_orders"]
        self.engram_layers = meta["engram_layers"]
        self.engram_conv_dilation = meta["engram_conv_dilation"]
        self.engram_seed_heads = meta["engram_seed_heads"]
        self.engram_heads = self.num_engram_tables // len(self.engram_orders)
        self.out_vocab = meta["out_vocab"] or meta["vocab_size"]
        self.rope_theta = float(meta["rope_theta"])
        self.embed_scale = math.sqrt(self.d_model)

        self.embedding = tensors[0]  # [8192, 768]
        self.blocks = []
        for layer_idx in range(self.num_layers):
            b = 1 + 27 * layer_idx
            self.blocks.append(
                {
                    "norm_in": tensors[b + 0],
                    "q_proj": tensors[b + 1],
                    "k_proj": tensors[b + 2],
                    "v_proj": tensors[b + 3],
                    "q_taps": tensors[b + 4],
                    "k_taps": tensors[b + 5],
                    "v_taps": tensors[b + 6],
                    "q_norm": tensors[b + 7],
                    "k_norm": tensors[b + 8],
                    "gate_proj": tensors[b + 9],
                    "out_proj": tensors[b + 10],
                    "post_norm": tensors[b + 11],
                    "attn_gate": float(tensors[b + 12][0]),
                    "pre_hada": tensors[b + 13],
                    "d1": tensors[b + 14],
                    "d2": tensors[b + 15],
                    "b2": tensors[b + 16],
                    "d3": tensors[b + 17],
                    "d4": tensors[b + 18],
                    "w1a": tensors[b + 19],
                    "w1b": tensors[b + 20],
                    "w2a": tensors[b + 21],
                    "w2b": tensors[b + 22],
                    "w3a": tensors[b + 23],
                    "w3b": tensors[b + 24],
                    "cond_v": tensors[b + 25],
                    "cond_u": tensors[b + 26],
                }
            )
        mhc_base = 1 + 27 * self.num_layers
        self.mhc_a_pre = tensors[mhc_base + 0]
        self.mhc_a_post = tensors[mhc_base + 1]
        self.mhc_a_res = tensors[mhc_base + 2]
        self.mhc_b_pre = tensors[mhc_base + 3]
        self.mhc_b_post = tensors[mhc_base + 4]
        self.mhc_b_res = tensors[mhc_base + 5]
        self.mhc_phi_pre = tensors[mhc_base + 6].reshape(self.num_layers, self.mhc_lanes, -1)
        self.mhc_phi_post = tensors[mhc_base + 7].reshape(self.num_layers, self.mhc_lanes, -1)
        self.mhc_phi_res = tensors[mhc_base + 8].reshape(
            self.num_layers, self.mhc_lanes * self.mhc_lanes, -1
        )
        self.hada_p1 = tensors[mhc_base + 9].astype(np.int64)
        self.hada_p2 = tensors[mhc_base + 10].astype(np.int64)

        eg_base = mhc_base + 11
        self.engrams: dict[int, dict[str, np.ndarray]] = {}
        for s, layer in enumerate(self.engram_layers):
            eb = eg_base + 4 * s
            self.engrams[layer] = {
                "tables": tensors[eb + 0].reshape(
                    self.num_engram_tables, self.engram_slots, self.engram_sub_dim
                ),
                "key_proj": tensors[eb + 1],
                "value_proj": tensors[eb + 2],
                "taps": tensors[eb + 3],
            }
        self.final_norm = tensors[eg_base + 4 * len(self.engram_layers)]
        self.tokenizer = RefTokenizer(tensors[-1])

        # Precompute RoPE tables up to 2048 tokens
        freqs = 1.0 / (
            self.rope_theta ** (np.arange(0, self.qk_hd, 2, dtype=np.float32) / self.qk_hd)
        )
        t = np.arange(2048, dtype=np.float32)
        angles = np.outer(t, freqs)
        self.rope_cos = np.cos(angles).astype(np.float32)
        self.rope_sin = np.sin(angles).astype(np.float32)

    def _apply_rope(self, x: np.ndarray, pos_start: int = 0) -> np.ndarray:
        # x: [H, T, qk_hd]
        t_len = x.shape[1]
        half = x.shape[-1] // 2
        cos = self.rope_cos[pos_start : pos_start + t_len][None, :, :]
        sin = self.rope_sin[pos_start : pos_start + t_len][None, :, :]
        x1 = x[..., :half]
        x2 = x[..., half:]
        return np.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)

    def _engram_indices(self, tokens: np.ndarray) -> np.ndarray:
        u = tokens.astype(np.uint32)
        stride = self.engram_seed_heads or self.engram_heads
        cols = []
        for oi, order in enumerate(self.engram_orders):
            for h in range(self.engram_heads):
                seed = np.uint32((ENGRAM_SEED * (oi * stride + h + 1)) & 0xFFFFFFFF)
                acc = np.full(u.shape, seed, dtype=np.uint32)
                for j in range(order):
                    shifted = _shift_right(u, j)
                    acc = (acc ^ shifted) * np.uint32(ENGRAM_PRIME)
                acc = acc ^ (acc >> np.uint32(15))
                cols.append((acc % np.uint32(self.engram_slots)).astype(np.int64))
        return np.stack(cols, axis=-1)  # [T, num_tables]

    def _compute_engram_kv(
        self, layer: int, tokens: np.ndarray, indices: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        eg = self.engrams[layer]
        t_len = len(tokens)
        fetched = eg["tables"][np.arange(self.num_engram_tables)[None, :], indices]
        # ngram_ok: position t valid iff t >= order - 1
        t_idx = np.arange(t_len)
        ok_cols = [
            (t_idx >= (o - 1)).astype(np.float32)
            for o in self.engram_orders
            for _ in range(self.engram_heads)
        ]
        ngram_ok = np.stack(ok_cols, axis=-1)  # [T, num_tables]
        fetched = fetched * ngram_ok[:, :, None]
        e = fake_quant8(fetched.reshape(t_len, self.d_model))
        k = e @ eg["key_proj"].T
        v = e @ eg["value_proj"].T
        taps = eg["taps"]
        v_conv = np.zeros_like(v)
        for j in range(4):
            off = j * self.engram_conv_dilation
            v_conv += taps[j] * _shift_right(v, off)
        return k, v_conv

    def _hada_mlp(self, x: np.ndarray, blk: dict[str, Any]) -> np.ndarray:
        t_len = x.shape[0]
        cond = 1.0 + softmax(x @ blk["cond_v"], axis=-1) @ blk["cond_u"]
        z = np.zeros((t_len, self.hada_n), dtype=np.float32)
        z[:, : self.d_model] = x

        def kron(inp: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
            r = inp.reshape(t_len, 32, 32)
            y = np.einsum("tij,ik,jl->tkl", r, a, b, optimize=True)
            return y.reshape(t_len, 1024)

        z = kron(blk["d1"] * z, blk["w1a"], blk["w1b"])[:, self.hada_p1]
        z = kron(silu(blk["d2"] * cond * z + blk["b2"]), blk["w2a"], blk["w2b"])[:, self.hada_p2]
        z = kron(blk["d3"] * z, blk["w3a"], blk["w3b"])
        return (blk["d4"] * z)[:, : self.d_model]

    def forward_full(self, token_ids: list[int], depth: int) -> np.ndarray:
        """Full-sequence forward pass matching architecture.py (quant=True).

        Returns logits of shape [T, out_vocab] in float32.
        """
        tokens = np.asarray(token_ids, dtype=np.int64)
        t_len = len(tokens)
        active_layers = sorted(NEEDLE3_LADDER_ORDER[:depth])
        indices = self._engram_indices(tokens)

        x = self.embedding[tokens] * self.embed_scale  # [T, 768]
        stream = np.broadcast_to(x[:, None, :], (t_len, self.mhc_lanes, self.d_model)).copy()

        pos = np.arange(t_len)
        causal_mask = pos[:, None] >= pos[None, :]
        local_mask = causal_mask & ((pos[:, None] - pos[None, :]) < self.sliding_window)

        inv_sqrt_qk = 1.0 / math.sqrt(self.qk_hd)
        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        repeats = self.num_heads // self.num_kv_heads

        for sub_pos, layer_idx in enumerate(active_layers):
            blk = self.blocks[layer_idx]
            nx = fake_quant8(rms_unit(stream.reshape(t_len, self.mhc_lanes * self.d_model)))

            lane = sub_pos % self.mhc_lanes
            oh = np.zeros(self.mhc_lanes, dtype=np.float32)
            oh[lane] = 1.0
            pre_off = 8.0 * oh - 4.0
            post_off = -4.0 * (1.0 - oh)

            hpre = sigmoid(
                self.mhc_a_pre[layer_idx] * (nx @ self.mhc_phi_pre[layer_idx].T)
                + self.mhc_b_pre[layer_idx]
                + pre_off
            )
            u = np.einsum("tn,tnc->tc", hpre, stream)
            u_in = u

            # Engram site if active
            if layer_idx in self.engrams:
                ek, ev = self._compute_engram_kv(layer_idx, tokens, indices)
                alpha = sigmoid(np.sum(rms_unit(u) * rms_unit(ek), axis=-1) * inv_sqrt_d)
                u = u + alpha[:, None] * ev

            # Self-attention block
            skip = u
            h = fake_quant8(zc_rms_norm(u, blk["norm_in"]))
            q = h @ blk["q_proj"].T
            k = h @ blk["k_proj"].T
            v = h @ blk["v_proj"].T

            if self.qkv_conv_taps:
                q_c = np.zeros_like(q)
                k_c = np.zeros_like(k)
                v_c = np.zeros_like(v)
                for j in range(self.qkv_conv_taps):
                    q_c += blk["q_taps"][j] * _shift_right(q, j)
                    k_c += blk["k_taps"][j] * _shift_right(k, j)
                    v_c += blk["v_taps"][j] * _shift_right(v, j)
                q, k, v = q_c, k_c, v_c

            q = q.reshape(t_len, self.num_heads, self.qk_hd).transpose(1, 0, 2)
            k = k.reshape(t_len, self.num_kv_heads, self.qk_hd).transpose(1, 0, 2)
            v = v.reshape(t_len, self.num_kv_heads, self.v_hd).transpose(1, 0, 2)

            q = self._apply_rope(zc_rms_norm(q, blk["q_norm"]))
            k = self._apply_rope(zc_rms_norm(k, blk["k_norm"]))

            q = fake_quant8(q)
            k = fake_quant8(k)
            v = fake_quant8(v)

            k_rep = np.repeat(k, repeats, axis=0)
            v_rep = np.repeat(v, repeats, axis=0)

            scores = np.matmul(q, k_rep.transpose(0, 2, 1)) * inv_sqrt_qk
            mask = causal_mask if layer_idx in self.global_layers else local_mask
            scores = np.where(mask[None, :, :], scores, -1e30)
            attn = softmax(scores, axis=-1)
            out = np.matmul(attn, v_rep).transpose(1, 0, 2).reshape(t_len, -1)

            out = out * sigmoid(h @ blk["gate_proj"].T)
            out = fake_quant8(out) @ blk["out_proj"].T
            out = zc_rms_norm(out, blk["post_norm"])
            u = skip + float(1.0 / (1.0 + math.exp(-blk["attn_gate"]))) * out

            # Hadamard MLP block
            skip = u
            u = skip + self._hada_mlp(zc_rms_norm(u, blk["pre_hada"]), blk)

            # mHC post + res
            y = u - u_in
            hpost = 2.0 * sigmoid(
                self.mhc_a_post[layer_idx] * (nx @ self.mhc_phi_post[layer_idx].T)
                + self.mhc_b_post[layer_idx]
                + post_off
            )
            res = (nx @ self.mhc_phi_res[layer_idx].T).reshape(
                t_len, self.mhc_lanes, self.mhc_lanes
            )
            hres = sinkhorn(self.mhc_a_res[layer_idx] * res + self.mhc_b_res[layer_idx])
            stream = np.einsum("tij,tjc->tic", hres, stream) + hpost[:, :, None] * y[:, None, :]

        out_h = zc_rms_norm(np.mean(stream, axis=1), self.final_norm)
        return fake_quant8(out_h) @ self.embedding[: self.out_vocab].T

    def greedy_decode(
        self, prompt_ids: list[int], depth: int, max_new_tokens: int = MAX_DECODE_TOKENS
    ) -> tuple[np.ndarray, list[int]]:
        """Prefill + incremental KV-cached greedy decode with forced <think>=6.

        Returns (final_prompt_logits [8192], generated_token_ids).
        """
        active_layers = sorted(NEEDLE3_LADDER_ORDER[:depth])
        inv_sqrt_qk = 1.0 / math.sqrt(self.qk_hd)
        inv_sqrt_d = 1.0 / math.sqrt(self.d_model)
        repeats = self.num_heads // self.num_kv_heads

        # Per-layer caches: raw QKV conv history (last 2), quantized K/V cache
        q_hist: dict[int, np.ndarray] = {}
        k_hist: dict[int, np.ndarray] = {}
        v_hist: dict[int, np.ndarray] = {}
        k_cache: dict[int, list[np.ndarray]] = {layer_idx: [] for layer_idx in active_layers}
        v_cache: dict[int, list[np.ndarray]] = {layer_idx: [] for layer_idx in active_layers}
        # Per-engram-site raw v history for dilated conv (need last 3*dilation=9)
        eg_v_hist: dict[int, np.ndarray] = {}
        all_tokens: list[int] = list(prompt_ids)

        def run_step(new_tokens: list[int], pos_start: int) -> np.ndarray:
            t_len = len(new_tokens)
            tok_arr = np.asarray(new_tokens, dtype=np.int64)
            x = self.embedding[tok_arr] * self.embed_scale
            stream = np.broadcast_to(x[:, None, :], (t_len, self.mhc_lanes, self.d_model)).copy()

            # Engram indices over full prefix up to pos_start + t_len
            full_toks = np.asarray(all_tokens, dtype=np.int64)
            stride = self.engram_seed_heads or self.engram_heads
            step_indices = np.empty((t_len, self.num_engram_tables), dtype=np.int64)
            step_ok = np.empty((t_len, self.num_engram_tables), dtype=np.float32)
            col = 0
            for oi, order in enumerate(self.engram_orders):
                for h_i in range(self.engram_heads):
                    seed = (ENGRAM_SEED * (oi * stride + h_i + 1)) & 0xFFFFFFFF
                    for dt in range(t_len):
                        pos_t = pos_start + dt
                        acc = seed
                        for j in range(order):
                            tv = int(full_toks[pos_t - j]) if pos_t >= j else 0
                            acc = ((acc ^ tv) * ENGRAM_PRIME) & 0xFFFFFFFF
                        acc = (acc ^ (acc >> 15)) & 0xFFFFFFFF
                        step_indices[dt, col] = acc % self.engram_slots
                        step_ok[dt, col] = 1.0 if pos_t >= (order - 1) else 0.0
                    col += 1

            for sub_pos, layer_idx in enumerate(active_layers):
                blk = self.blocks[layer_idx]
                nx = fake_quant8(rms_unit(stream.reshape(t_len, self.mhc_lanes * self.d_model)))
                lane = sub_pos % self.mhc_lanes
                oh = np.zeros(self.mhc_lanes, dtype=np.float32)
                oh[lane] = 1.0
                pre_off = 8.0 * oh - 4.0
                post_off = -4.0 * (1.0 - oh)

                hpre = sigmoid(
                    self.mhc_a_pre[layer_idx] * (nx @ self.mhc_phi_pre[layer_idx].T)
                    + self.mhc_b_pre[layer_idx]
                    + pre_off
                )
                u = np.einsum("tn,tnc->tc", hpre, stream)
                u_in = u

                if layer_idx in self.engrams:
                    eg = self.engrams[layer_idx]
                    fetched = eg["tables"][np.arange(self.num_engram_tables)[None, :], step_indices]
                    fetched = fetched * step_ok[:, :, None]
                    e = fake_quant8(fetched.reshape(t_len, self.d_model))
                    ek = e @ eg["key_proj"].T
                    ev_raw = e @ eg["value_proj"].T
                    prev_v = eg_v_hist.get(layer_idx)
                    if prev_v is None:
                        v_cat = ev_raw
                        base_off = 0
                    else:
                        v_cat = np.concatenate([prev_v, ev_raw], axis=0)
                        base_off = prev_v.shape[0]
                    eg_v_hist[layer_idx] = v_cat[-(3 * self.engram_conv_dilation) :]
                    ev = np.zeros_like(ev_raw)
                    taps = eg["taps"]
                    for j in range(4):
                        off = j * self.engram_conv_dilation
                        for dt in range(t_len):
                            src = base_off + dt - off
                            if src >= 0:
                                ev[dt] += taps[j] * v_cat[src]
                    alpha = sigmoid(np.sum(rms_unit(u) * rms_unit(ek), axis=-1) * inv_sqrt_d)
                    u = u + alpha[:, None] * ev

                skip = u
                h = fake_quant8(zc_rms_norm(u, blk["norm_in"]))
                q_raw = h @ blk["q_proj"].T
                k_raw = h @ blk["k_proj"].T
                v_raw = h @ blk["v_proj"].T

                if self.qkv_conv_taps:

                    def conv_step(
                        raw: np.ndarray,
                        taps: np.ndarray,
                        hist: dict[int, np.ndarray],
                        layer: int = layer_idx,
                    ) -> np.ndarray:
                        prev = hist.get(layer)
                        if prev is None:
                            cat = raw
                            b_off = 0
                        else:
                            cat = np.concatenate([prev, raw], axis=0)
                            b_off = prev.shape[0]
                        hist[layer] = cat[-(self.qkv_conv_taps - 1) :]
                        out_c = np.zeros_like(raw)
                        for j in range(self.qkv_conv_taps):
                            for dt in range(t_len):
                                src = b_off + dt - j
                                if src >= 0:
                                    out_c[dt] += taps[j] * cat[src]
                        return out_c

                    q_raw = conv_step(q_raw, blk["q_taps"], q_hist)
                    k_raw = conv_step(k_raw, blk["k_taps"], k_hist)
                    v_raw = conv_step(v_raw, blk["v_taps"], v_hist)

                q = q_raw.reshape(t_len, self.num_heads, self.qk_hd).transpose(1, 0, 2)
                k = k_raw.reshape(t_len, self.num_kv_heads, self.qk_hd).transpose(1, 0, 2)
                v = v_raw.reshape(t_len, self.num_kv_heads, self.v_hd).transpose(1, 0, 2)

                q = self._apply_rope(zc_rms_norm(q, blk["q_norm"]), pos_start)
                k = self._apply_rope(zc_rms_norm(k, blk["k_norm"]), pos_start)

                q = fake_quant8(q)
                k = fake_quant8(k)
                v = fake_quant8(v)

                k_cache[layer_idx].append(k)
                v_cache[layer_idx].append(v)
                k_all = np.concatenate(k_cache[layer_idx], axis=1)  # [KVH, total_T, qk_hd]
                v_all = np.concatenate(v_cache[layer_idx], axis=1)  # [KVH, total_T, v_hd]
                total_t = k_all.shape[1]

                k_rep = np.repeat(k_all, repeats, axis=0)
                v_rep = np.repeat(v_all, repeats, axis=0)

                scores = np.matmul(q, k_rep.transpose(0, 2, 1)) * inv_sqrt_qk
                q_pos = np.arange(pos_start, pos_start + t_len)[:, None]
                k_pos = np.arange(total_t)[None, :]
                mask = q_pos >= k_pos
                if layer_idx not in self.global_layers:
                    mask = mask & ((q_pos - k_pos) < self.sliding_window)
                scores = np.where(mask[None, :, :], scores, -1e30)
                attn = softmax(scores, axis=-1)
                out = np.matmul(attn, v_rep).transpose(1, 0, 2).reshape(t_len, -1)

                out = out * sigmoid(h @ blk["gate_proj"].T)
                out = fake_quant8(out) @ blk["out_proj"].T
                out = zc_rms_norm(out, blk["post_norm"])
                u = skip + float(1.0 / (1.0 + math.exp(-blk["attn_gate"]))) * out

                skip = u
                u = skip + self._hada_mlp(zc_rms_norm(u, blk["pre_hada"]), blk)

                y = u - u_in
                hpost = 2.0 * sigmoid(
                    self.mhc_a_post[layer_idx] * (nx @ self.mhc_phi_post[layer_idx].T)
                    + self.mhc_b_post[layer_idx]
                    + post_off
                )
                res = (nx @ self.mhc_phi_res[layer_idx].T).reshape(
                    t_len, self.mhc_lanes, self.mhc_lanes
                )
                hres = sinkhorn(self.mhc_a_res[layer_idx] * res + self.mhc_b_res[layer_idx])
                stream = np.einsum("tij,tjc->tic", hres, stream) + hpost[:, :, None] * y[:, None, :]

            out_h = zc_rms_norm(np.mean(stream, axis=1), self.final_norm)
            return fake_quant8(out_h) @ self.embedding[: self.out_vocab].T

        # Prefill prompt
        prefill_logits = run_step(prompt_ids, 0)
        final_prompt_logits = prefill_logits[-1].copy()

        # Force <think> (token 6) as first generated token
        generated: list[int] = [THINK_START_ID]
        pos = len(prompt_ids)
        next_tok = THINK_START_ID
        for _ in range(max_new_tokens - 1):
            all_tokens.append(next_tok)
            step_logits = run_step([next_tok], pos)
            pos += 1
            next_tok = int(np.argmax(step_logits[-1]))
            generated.append(next_tok)
            if next_tok in (EOS_ID, IM_END_ID, TOOL_CALL_END_ID):
                break
        return final_prompt_logits, generated


# ---------------------------------------------------------------------------
# Prompt formatting & tool-call parsing (per docs/NEEDLE_SPEC.md §6)
# ---------------------------------------------------------------------------


def format_wire_prompt(system: str, tools: list[dict[str, Any]], utterance: str) -> str:
    tools_min = json.dumps(tools, separators=(",", ":"), ensure_ascii=False)
    parts = []
    if system:
        parts.append(f"<|im_start|>system\n{system}<|im_end|>\n")
    parts.append(
        f"<|im_start|>user\n<tools>{tools_min}</tools>\n{utterance}<|im_end|>\n<|im_start|>assistant\n"
    )
    return "".join(parts)


def parse_assistant_output(text: str) -> dict[str, Any]:
    think_m = re.search(r"<think>(.*?)</think>", text, re.DOTALL)
    reasoning = think_m.group(1) if think_m else None
    tc_m = re.search(r"<tool_call>(.*?)</tool_call>", text, re.DOTALL)
    tool_calls: list[Any] | None = None
    if tc_m:
        try:
            parsed = json.loads(tc_m.group(1).strip())
            if isinstance(parsed, list):
                tool_calls = parsed
        except json.JSONDecodeError:
            tool_calls = None
    return {
        "reasoning": reasoning,
        "tool_calls": tool_calls,
        "is_refusal": tool_calls == [],
    }


# ---------------------------------------------------------------------------
# Test cases
# ---------------------------------------------------------------------------

SET_LIGHTS_TOOL = {
    "name": "set_lights",
    "description": "Turn lights on or off in a room",
    "parameters": {
        "type": "object",
        "properties": {
            "room": {"type": "string", "description": "Room name"},
            "state": {"type": "string", "enum": ["on", "off"]},
        },
        "required": ["room", "state"],
    },
}

HA_ASSIST_TOOLS = [
    {
        "name": "turn_on",
        "description": "Turn on a device, light, or fan in a room",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Device or entity name"},
                "area": {"type": "string", "description": "Room or area name"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "turn_off",
        "description": "Turn off a device, light, or fan in a room",
        "parameters": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Device or entity name"},
                "area": {"type": "string", "description": "Room or area name"},
            },
            "required": ["name"],
        },
    },
    {
        "name": "set_temperature",
        "description": "Set target temperature on a thermostat",
        "parameters": {
            "type": "object",
            "properties": {
                "area": {"type": "string", "description": "Room or area name"},
                "temperature": {"type": "number", "description": "Target temperature"},
            },
            "required": ["temperature"],
        },
    },
    {
        "name": "set_cover_position",
        "description": "Set cover, blinds, or shade position percentage",
        "parameters": {
            "type": "object",
            "properties": {
                "area": {"type": "string", "description": "Room or area name"},
                "position": {"type": "integer", "description": "Position from 0 to 100"},
            },
            "required": ["position"],
        },
    },
]

DEFAULT_SYSTEM = "date: 2026-09-18 Fri 09:41"

PROMPT_SPECS: list[dict[str, Any]] = [
    {
        "name": "kitchen_lights",
        "system": DEFAULT_SYSTEM,
        "tools": [SET_LIGHTS_TOOL],
        "utterance": "turn on the kitchen lights",
    },
    {
        "name": "ha_thermostat",
        "system": DEFAULT_SYSTEM,
        "tools": HA_ASSIST_TOOLS,
        "utterance": "set the living room thermostat to 72 degrees",
    },
    {
        "name": "ha_blinds",
        "system": DEFAULT_SYSTEM,
        "tools": HA_ASSIST_TOOLS,
        "utterance": "set the bedroom blinds to 50 percent",
    },
    {
        "name": "refusal_weather",
        "system": DEFAULT_SYSTEM,
        "tools": [SET_LIGHTS_TOOL],
        "utterance": "what is the weather in Tokyo?",
    },
]


def build_tokenizer_cases(tok: RefTokenizer) -> list[dict[str, Any]]:
    minified_tool = json.dumps([SET_LIGHTS_TOOL], separators=(",", ":"))
    raw_cases = [
        ("empty", ""),
        ("simple_ascii", "turn on the kitchen lights"),
        ("special_markers_4_to_15", "".join(tok.pieces[i] for i in range(4, 16))),
        (
            "control_text_not_special",
            "<pad></s><s><unk>",
        ),
        (
            "markers_adjacent_to_text",
            "<|im_start|>user\n<tools>[]</tools>\nhello<|im_end|>\n<|im_start|>assistant\n<think>ok</think>\n<tool_call>[]</tool_call>",
        ),
        ("minified_tool_json", f"<tools>{minified_tool}</tools>"),
        (
            "unicode_multilingual",
            "café naïve résumé — 日本語テスト 🏠💡 22°C",
        ),
        (
            "punctuation_whitespace",
            "  Hello,   world!\tLine 2:\n\"quoted\" & 'single' (72.5%) [a/b=c+d-e_f]  ",
        ),
        (
            "context_and_tool_result",
            '<context>area: kitchen</context>\n<tool_result>{"ok":true}</tool_result>',
        ),
    ]
    out = []
    for name, text in raw_cases:
        ids = tok.encode(text)
        out.append(
            {
                "name": name,
                "text": text,
                "token_ids": ids,
                "decoded": tok.decode(ids),
            }
        )
    return out


def main() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        type=Path,
        default=repo_root / "models" / "needle3.cact",
        help="Path to needle3.cact",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=repo_root / "crates" / "needle-engine" / "tests" / "fixtures",
        help="Output fixtures directory",
    )
    parser.add_argument(
        "--cross-check-cactus",
        action="store_true",
        help="Cross-check L=20 greedy tool calls against official cactus-compute runtime",
    )
    args = parser.parse_args()

    model_path = args.model.resolve()
    fixtures_dir = args.fixtures_dir.resolve()
    fixtures_dir.mkdir(parents=True, exist_ok=True)

    size_bytes = model_path.stat().st_size
    model_sha256 = sha256_file(model_path)
    if size_bytes != EXPECTED_MODEL_SIZE:
        raise ValueError(f"Unexpected needle3.cact size {size_bytes} != {EXPECTED_MODEL_SIZE}")
    if model_sha256 != EXPECTED_MODEL_SHA256:
        raise ValueError(
            f"Unexpected needle3.cact sha256 {model_sha256} != {EXPECTED_MODEL_SHA256}"
        )

    t0 = time.perf_counter()
    meta, tensors = load_cact(model_path)
    oracle = NeedleQuantF32Oracle(meta, tensors)
    print(f"Loaded needle3.cact in {time.perf_counter() - t0:.2f}s")

    tok = oracle.tokenizer

    # Verify KV-cached incremental decode matches full-sequence forward_full on 1 prompt
    check_prompt = format_wire_prompt(
        PROMPT_SPECS[0]["system"], PROMPT_SPECS[0]["tools"], PROMPT_SPECS[0]["utterance"]
    )
    check_ids = [BOS_ID, *tok.encode(check_prompt)]
    full_logits = oracle.forward_full(check_ids, depth=8)[-1]
    inc_logits, _ = oracle.greedy_decode(check_ids, depth=8, max_new_tokens=1)
    max_diff = float(np.max(np.abs(full_logits - inc_logits)))
    if max_diff >= 1e-4:
        raise ValueError(f"Incremental vs full prefill mismatch: {max_diff}")
    print(f"Verified incremental vs full prefill parity (max_abs_diff={max_diff:.2e})")

    tokenizer_cases = build_tokenizer_cases(tok)
    special_tokens_table = [
        {"id": i, "piece": tok.pieces[i], "type": tok.types[i]} for i in range(16)
    ]

    prompts_out: dict[str, Any] = {}
    for spec in PROMPT_SPECS:
        name = spec["name"]
        wire = format_wire_prompt(spec["system"], spec["tools"], spec["utterance"])
        prompt_ids = [BOS_ID, *tok.encode(wire)]
        depths_out: dict[str, Any] = {}
        for depth in LADDER_DEPTHS:
            td = time.perf_counter()
            final_logits, gen_ids = oracle.greedy_decode(prompt_ids, depth=depth)
            top1_id = int(np.argmax(final_logits))
            top1_val = float(final_logits[top1_id])
            decoded = tok.decode(gen_ids)
            parsed = parse_assistant_output(decoded)

            logits_filename = f"{name}.L{depth}.logits.f32"
            logits_bytes = final_logits.astype("<f4").tobytes()
            (fixtures_dir / logits_filename).write_bytes(logits_bytes)

            depths_out[str(depth)] = {
                "logits_file": logits_filename,
                "logits_len": int(final_logits.shape[0]),
                "logits_sha256": sha256_bytes(logits_bytes),
                "top1_token_id": top1_id,
                "top1_logit": round(top1_val, 6),
                "logits_head_8": [round(float(v), 6) for v in final_logits[:8]],
                "generated_token_ids": gen_ids,
                "decoded_text": decoded,
                "reasoning": parsed["reasoning"],
                "tool_calls": parsed["tool_calls"],
                "is_refusal": parsed["is_refusal"],
            }
            print(
                f"  {name:22s} L={depth:2d} top1={top1_id:4d} "
                f"gen_len={len(gen_ids):3d} calls={parsed['tool_calls']} "
                f"({time.perf_counter() - td:.2f}s)"
            )

        entry: dict[str, Any] = {
            "system": spec["system"],
            "tools": spec["tools"],
            "utterance": spec["utterance"],
            "wire_prompt": wire,
            "prompt_token_ids": prompt_ids,
            "depths": depths_out,
        }

        if args.cross_check_cactus:
            import cactus

            agent = cactus.Cactus(
                tools=spec["tools"],
                system=spec["system"],
                weights=str(model_path),
                auto_date=False,
            )
            res = agent.complete(spec["utterance"])
            agent.close()
            entry["cactus_runtime_l20"] = {
                "type": res.get("type"),
                "function_calls": res.get("function_calls"),
                "reasoning": res.get("reasoning"),
                "confidence": res.get("confidence"),
            }
            print(
                f"  [cactus L=20] {name:22s} calls={res.get('function_calls')} "
                f"reasoning={res.get('reasoning')!r}"
            )

        prompts_out[name] = entry

    golden = {
        "model": {
            "repo": "Cactus-Compute/needle3",
            "revision": "c95d25b4efa1e9601e785d92438e4ade0dbddbf8",
            "file": "needle3.cact",
            "size_bytes": size_bytes,
            "sha256": model_sha256,
        },
        "oracle": {
            "mode": "quantized_float32_quant_true",
            "ladder_order": list(NEEDLE3_LADDER_ORDER),
            "ladder_depths": list(LADDER_DEPTHS),
            "forced_first_token_id": THINK_START_ID,
            "max_decode_tokens": MAX_DECODE_TOKENS,
        },
        "tokenizer": {
            "vocab_size": len(tok.pieces),
            "pad_id": tok.pad_id,
            "eos_id": tok.eos_id,
            "bos_id": tok.bos_id,
            "unk_id": tok.unk_id,
            "add_dummy_prefix": tok.add_dummy,
            "byte_fallback": tok.byte_fallback,
            "special_tokens_0_to_15": special_tokens_table,
            "cases": tokenizer_cases,
        },
        "prompts": prompts_out,
    }

    out_path = fixtures_dir / "golden.json"
    out_path.write_text(json.dumps(golden, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} and {len(PROMPT_SPECS) * len(LADDER_DEPTHS)} .logits.f32 files")


if __name__ == "__main__":
    main()
