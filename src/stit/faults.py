"""Deterministic audio faults for evaluator self-tests, with provenance (numpy only).

RESEARCH SLICE (docs/research/evaluation-slice.md). A check that claims to catch a fault must be shown to catch it
when the fault is planted in real audio, with a known type, severity and position, and must stay quiet on the clean
original. These transformations are deliberately simple and reproducible: they model ENGINEERING faults (a cut, a
dropout, a repeat, silence, clipping, a discontinuity, a joint tempo / pitch change). They are not models of natural
pronunciation errors, and a check validated on them is validated for these faults only; phonetic evaluators are
calibrated separately on real speech (``stit.contrast``).

Every function returns ``(audio, record)``; the record holds the fault type, its severity, the affected time span
in seconds of the OUTPUT and of the SOURCE, the parameters, and the source audio's sha256 (``fault_record``), so an
observation on the faulty clip can always be traced to the clean one.

Positions are relative to the SPEECH span (``speech_span``: first to last frame within ``floor_db`` of the peak),
not to the file, because real recordings carry leading and trailing silence of very different lengths.
"""
from __future__ import annotations

import hashlib

import numpy as np

SCHEMA = "stit.fault/0"


def audio_sha256(x: np.ndarray) -> str:
    """sha256 of the float32 samples (independent of the container format) (pure)."""
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.float32).tobytes()).hexdigest()


def speech_span(x: np.ndarray, sr: int, floor_db: float = 35.0, frame: float = 0.02) -> tuple:
    """(start, end) in seconds of the frames within ``floor_db`` of the loudest frame (pure)."""
    n = max(1, int(frame * sr))
    k = len(x) // n
    if k == 0:
        return 0.0, len(x) / sr
    e = np.sqrt(np.mean(np.asarray(x[:k * n], dtype=np.float64).reshape(k, n) ** 2, axis=1) + 1e-12)
    loud = np.flatnonzero(20 * np.log10(e / e.max()) > -floor_db)
    if not len(loud):
        return 0.0, len(x) / sr
    return loud[0] * frame, (loud[-1] + 1) * frame


def fault_record(fault: str, severity, src: np.ndarray, sr: int, span_src, span_out, params: dict) -> dict:
    return {"schema": SCHEMA, "fault": fault, "severity": severity, "source_sha256": audio_sha256(src), "sr": sr,
            "span_source_s": [round(float(v), 4) for v in span_src],
            "span_output_s": [round(float(v), 4) for v in span_out], "params": params}


def _fade(x: np.ndarray, sr: int, ms: float, at_end: bool = True) -> np.ndarray:
    n = min(len(x), int(sr * ms / 1000))
    if n <= 0:
        return x
    y = x.copy()
    ramp = np.linspace(1.0, 0.0, n, dtype=np.float32)
    if at_end:
        y[-n:] *= ramp
    else:
        y[:n] *= ramp[::-1]
    return y


def cut_tail(x: np.ndarray, sr: int, share: float, fade_ms: float = 0.0, pad_s: float = 0.0) -> tuple:
    """Remove the last ``share`` of the SPEECH span (and everything after it); optional fade-out at the cut and
    ``pad_s`` of digital silence after it (pure)."""
    s, e = speech_span(x, sr)
    cut = s + (1 - share) * (e - s)
    i = int(round(cut * sr))
    y = _fade(x[:i].astype(np.float32), sr, fade_ms) if fade_ms else x[:i].astype(np.float32)
    if pad_s:
        y = np.concatenate([y, np.zeros(int(pad_s * sr), np.float32)])
    return y, fault_record("cut_tail", share, x, sr, (cut, len(x) / sr), (cut, cut),
                           {"fade_ms": fade_ms, "pad_s": pad_s, "speech_span_s": [round(s, 4), round(e, 4)]})


def drop_segment(x: np.ndarray, sr: int, at: float, dur_s: float) -> tuple:
    """Remove ``dur_s`` seconds starting at relative position ``at`` of the speech span (missing content) (pure)."""
    s, e = speech_span(x, sr)
    a = s + at * (e - s)
    i, j = int(a * sr), int(min(len(x), (a + dur_s) * sr))
    y = np.concatenate([x[:i], x[j:]]).astype(np.float32)
    return y, fault_record("drop_segment", dur_s, x, sr, (a, j / sr), (a, a), {"at": at})


def insert_silence(x: np.ndarray, sr: int, at: float, dur_s: float) -> tuple:
    """Insert ``dur_s`` seconds of digital silence at relative position ``at`` of the speech span (pause) (pure)."""
    s, e = speech_span(x, sr)
    a = s + at * (e - s)
    i = int(a * sr)
    y = np.concatenate([x[:i], np.zeros(int(dur_s * sr), np.float32), x[i:]]).astype(np.float32)
    return y, fault_record("insert_silence", dur_s, x, sr, (a, a), (a, a + dur_s), {"at": at})


def repeat_segment(x: np.ndarray, sr: int, at: float, dur_s: float) -> tuple:
    """Say ``dur_s`` seconds again right after themselves, starting at relative position ``at`` (a loop) (pure)."""
    s, e = speech_span(x, sr)
    a = s + at * (e - s)
    i, j = int(a * sr), int(min(len(x), (a + dur_s) * sr))
    y = np.concatenate([x[:j], x[i:j], x[j:]]).astype(np.float32)
    return y, fault_record("repeat_segment", dur_s, x, sr, (a, j / sr), (j / sr, j / sr + (j - i) / sr), {"at": at})


def clip(x: np.ndarray, sr: int, gain_db: float) -> tuple:
    """Amplify by ``gain_db`` and hard-clip at full scale (pure)."""
    y = np.clip(x.astype(np.float32) * (10 ** (gain_db / 20)), -1.0, 1.0)
    share = float(np.mean(np.abs(y) >= 0.999))
    return y, fault_record("clip", gain_db, x, sr, (0, len(x) / sr), (0, len(y) / sr),
                           {"clipped_share": round(share, 5)})


def dropout(x: np.ndarray, sr: int, at: float, dur_s: float) -> tuple:
    """Zero ``dur_s`` seconds at relative position ``at`` without changing the length (a discontinuity) (pure)."""
    s, e = speech_span(x, sr)
    a = s + at * (e - s)
    i, j = int(a * sr), int(min(len(x), (a + dur_s) * sr))
    y = x.astype(np.float32).copy()
    y[i:j] = 0.0
    return y, fault_record("dropout", dur_s, x, sr, (a, j / sr), (a, j / sr), {"at": at})


def speed(x: np.ndarray, sr: int, factor: float) -> tuple:
    """Play ``factor`` times faster by linear-interpolation resampling: tempo AND pitch change together (a crude,
    explicit joint change; independent F0 or duration edits need a vocoder and are out of scope here) (pure)."""
    n = int(round(len(x) / factor))
    t = np.linspace(0, len(x) - 1, n)
    y = np.interp(t, np.arange(len(x)), x.astype(np.float64)).astype(np.float32)
    return y, fault_record("speed", factor, x, sr, (0, len(x) / sr), (0, n / sr),
                           {"note": "tempo and pitch scaled together"})


def prepend_echo(x: np.ndarray, sr: int, prefix: np.ndarray, gap_s: float = 0.15) -> tuple:
    """Put another recording (``prefix``, same rate, e.g. the voice prompt) before the utterance with a short gap: a
    planted prompt echo / continuation, the positive control of a prompt-leak measure (pure)."""
    p = np.asarray(prefix, dtype=np.float32)
    y = np.concatenate([p, np.zeros(int(gap_s * sr), np.float32), x.astype(np.float32)]).astype(np.float32)
    return y, fault_record("prepend_echo", round(len(p) / sr, 3), x, sr, (0, 0), (0, len(p) / sr),
                           {"gap_s": gap_s, "prefix_sha256": audio_sha256(p)})


FAULTS = {"cut_tail": cut_tail, "drop_segment": drop_segment, "insert_silence": insert_silence,
          "repeat_segment": repeat_segment, "clip": clip, "dropout": dropout, "speed": speed,
          "prepend_echo": prepend_echo}
