"""Precomputed latents integrity without torch: the safetensors header read with the standard library.

A safetensors file starts with an 8-byte little-endian unsigned header length N, followed by N bytes of JSON that map
each tensor name to ``{"dtype", "shape", "data_offsets": [begin, end]}`` (offsets relative to the end of the header).
Only the header is read; tensor data is never loaded.

Checks per row (facts, never raises):
  - the file exists and its header parses;
  - the tensor (``key``, default ``latents``) is present, and its byte span matches dtype x shape and fits in the file
    (a truncated copy fails here);
  - the frame count along ``axis`` matches ``duration x frame_rate`` within ``tol_frames`` (default 1.5 frames, so
    floor / ceil / round conventions of an encoder all pass while a latents file of another utterance does not).
"""
from __future__ import annotations

import json
import os
import struct

DTYPE_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1,
               "F8_E4M3": 1, "F8_E5M2": 1, "U16": 2, "U32": 4, "U64": 8}
MAX_HEADER = 100 * 1024 * 1024
TOL_FRAMES = 1.5


class HeaderError(ValueError):
    pass


def read_header(path: str) -> dict:
    """The parsed JSON header of a safetensors file (raises HeaderError / OSError)."""
    with open(path, "rb") as f:
        raw = f.read(8)
        if len(raw) != 8:
            raise HeaderError("file shorter than the 8-byte header length")
        (n,) = struct.unpack("<Q", raw)
        if n == 0 or n > MAX_HEADER:
            raise HeaderError(f"implausible header length {n}")
        body = f.read(n)
    if len(body) != n:
        raise HeaderError("header truncated")
    try:
        h = json.loads(body.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        raise HeaderError(f"header is not JSON ({e})") from e
    if not isinstance(h, dict):
        raise HeaderError("header is not a JSON object")
    h["__header_bytes__"] = n
    return h


def check(path: str, duration: float | None, frame_rate: float | None, key: str = "latents", axis: int = 0,
          tol_frames: float = TOL_FRAMES) -> dict:
    """Facts of one latents file (see the module docstring). ``problem`` is set when something is wrong."""
    out: dict = {"exists": os.path.exists(path)}
    if not out["exists"]:
        return {**out, "problem": "missing"}
    try:
        h = read_header(path)
        size = os.path.getsize(path)
    except (OSError, HeaderError) as e:
        return {**out, "problem": "unreadable", "error": f"{type(e).__name__}: {e}"[:200]}
    t = h.get(key)
    if not isinstance(t, dict) or "shape" not in t:
        return {**out, "problem": "key_missing", "keys": sorted(k for k in h if not k.startswith("__"))[:8]}
    shape = [int(x) for x in t["shape"]]
    out["shape"] = shape
    off = t.get("data_offsets") or [0, 0]
    need = DTYPE_BYTES.get(str(t.get("dtype")), 0)
    count = 1
    for s in shape:
        count *= s
    if need and off[1] - off[0] != count * need:
        return {**out, "problem": "size_mismatch", "error": f"data span {off[1] - off[0]} B != {count * need} B"}
    if 8 + h["__header_bytes__"] + off[1] > size:
        return {**out, "problem": "truncated", "error": f"file {size} B < {8 + h['__header_bytes__'] + off[1]} B"}
    if not shape or not -len(shape) <= axis < len(shape):
        return {**out, "problem": "bad_shape"}
    frames = shape[axis]
    out["frames"] = frames
    if duration is not None and frame_rate:
        exp = duration * frame_rate
        out["expected_frames"] = round(exp, 2)
        out["frame_diff"] = round(frames - exp, 2)
        if abs(frames - exp) > tol_frames:
            out["problem"] = "frame_mismatch"
    return out
