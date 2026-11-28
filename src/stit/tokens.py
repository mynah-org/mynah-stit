"""Label-dependent second layer over ``stit.features/0``: token spans and pooled vectors (``stit.tokens/0``) (pure).

A token is a span (or an anchor) of one audio file with a class, the word, the speaker and corpus when known, the
context and the LABEL POLICY that placed it (``own``: the item's requested phones; ``blind-A`` / ``blind-B``: the
same spelling for both classes; ``label-free``: anchors found without the transcript). It references the feature
records it was cut from by their ids; it never changes them. ``stit.contrast.validate`` consumes the same shape
(``cls``, ``value``, ``word``, ``corpus``, ``context``); a pooled vector is the ``value`` of a probe or ABX input.

Frame selection is by integer indices: a frame belongs to [t0, t1) when its centre does, and a span shorter than
one hop gets the single frame nearest to its midpoint (never zero frames, never a float threshold on times).
"""
from __future__ import annotations

import numpy as np

SCHEMA = "stit.tokens/0"
POLICIES = ("own", "blind-A", "blind-B", "label-free")
POOLS = ("mean", "thirds", "centre")


def frame_range(info: dict, n: int, t0: float, t1: float) -> tuple:
    """[i0, i1) frame indices of a track whose frame centres lie in [t0, t1) seconds (pure)."""
    hop, off = info["hop_s"], info["offset_s"]
    if hop is None:
        raise ValueError("an event track has no frames")
    if n <= 0:
        return 0, 0
    # centre_i = off + i * hop ; i0 = first i with centre >= t0, i1 = first i with centre >= t1
    i0 = int(np.ceil(round((t0 - off) / hop, 9)))
    i1 = int(np.ceil(round((t1 - off) / hop, 9)))
    i0, i1 = max(0, i0), min(n, i1)
    if i1 <= i0:
        mid = int(round(((t0 + t1) / 2 - off) / hop))
        mid = min(max(mid, 0), n - 1)
        return mid, mid + 1
    return i0, i1


def pool(a: np.ndarray, info: dict, t0: float, t1: float, how: str = "mean") -> np.ndarray:
    """Pooled vector of a frame track over [t0, t1): ``mean``; ``thirds`` = the means of three equal parts
    concatenated (keeps the coarse time shape); ``centre`` = the frame nearest to the midpoint. NaN-aware (pure)."""
    if how not in POOLS:
        raise ValueError(f"pool must be one of {POOLS}")
    a = np.asarray(a, dtype=np.float64)
    a2 = a.reshape(len(a), -1)
    i0, i1 = frame_range(info, len(a2), t0, t1)
    seg = a2[i0:i1]
    if how == "centre":
        return seg[len(seg) // 2]
    if how == "mean":
        return _nanmean(seg)
    out = []
    for k, p in enumerate(np.array_split(np.arange(len(seg)), 3)):
        if not len(p):                                      # fewer than 3 frames: the frame under that third
            p = [min(len(seg) - 1, int((k + 0.5) * len(seg) / 3))]
        out.append(_nanmean(seg[p]))
    return np.concatenate(out)


def _nanmean(seg: np.ndarray) -> np.ndarray:
    ok = np.isfinite(seg)
    cnt = ok.sum(0)
    s = np.where(ok, seg, 0.0).sum(0)
    return np.where(cnt > 0, s / np.maximum(cnt, 1), np.nan)


def make_token(cls: str, audio_sha256: str, t0: float, t1: float, policy: str, features: list, word: str | None = None,
               speaker: str | None = None, corpus: str | None = None, context: str | None = None,
               recording: str | None = None, **extra) -> dict:
    """One ``stit.tokens/0`` line. ``features`` = the ids of the feature records the token is cut from."""
    tok = {"schema": SCHEMA, "cls": cls, "audio_sha256": audio_sha256, "t0": float(t0), "t1": float(t1),
           "policy": policy, "features": list(features), "word": word, "speaker": speaker, "corpus": corpus,
           "context": context, "recording": recording}
    tok.update(extra)
    p = validate_token(tok)
    if p:
        raise ValueError("; ".join(p))
    return tok


def validate_token(tok: dict) -> list:
    p = []
    if tok.get("schema") != SCHEMA:
        p.append(f"schema is {tok.get('schema')!r}")
    if tok.get("policy") not in POLICIES:
        p.append(f"policy must be one of {POLICIES}")
    if not isinstance(tok.get("cls"), str) or not tok.get("cls"):
        p.append("cls missing")
    if not (isinstance(tok.get("t0"), float) and isinstance(tok.get("t1"), float)) or not tok["t1"] > tok["t0"] >= 0:
        p.append("span must satisfy 0 <= t0 < t1")
    if not tok.get("features"):
        p.append("a token must name the feature records it was cut from")
    return p


def group_key(tok: dict, unit: str) -> str:
    """The resampling / split unit of a token: ``speaker`` when known, else the ``recording``; ``word`` for word
    folds. A missing speaker is never invented: FLEURS-like data has recordings, not speakers (pure)."""
    if unit == "speaker":
        return f"spk:{tok['speaker']}" if tok.get("speaker") else f"rec:{tok.get('recording') or tok['audio_sha256']}"
    if unit == "recording":
        return f"rec:{tok.get('recording') or tok['audio_sha256']}"
    if unit == "word":
        return f"word:{tok.get('word')}"
    raise ValueError(f"unknown unit {unit!r}")
