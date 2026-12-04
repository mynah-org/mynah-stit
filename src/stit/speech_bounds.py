"""Speech-boundary ESTIMATES that do not depend on the absolute output level (experimental, ``stit.speech_bounds/0``).

Why: ``stit.acoustic`` marks a frame active only above an absolute floor (-55 dBFS). Generated speech follows the
voice prompt's level, so a quiet but complete output can be counted as all silence, and its "trailing silence"
then equals its whole duration (``case:quiet-output-counted-as-silence``). A length comparison between two systems
also needs to separate speech from the silence a system appends after it: trailing silence is not content
(``case:trailing-silence-is-not-length``).

Method (pure numpy, deterministic): 20 ms frames, frame RMS level e (dBFS). Robust levels: ``peak`` = 99th
percentile of e, ``noise`` = 10th percentile of e. A frame is a speech candidate when
``e > max(noise + noise_margin_db, peak - rel_range_db)``. The speech span starts at the first and ends at the last
run of at least ``min_run_frames`` candidate frames. No speech is reported (``speech_found`` False) only when
``peak < digital_silence_dbfs`` or ``peak - noise < min_dynamic_db``; a quiet clip is measured like a loud one
(the method is invariant to a gain change as long as the noise floor scales with it).

Measures: ``total_s``, ``speech_start_s_est``, ``speech_end_s_est``, ``effective_speech_s_est`` (end - start,
internal pauses included), ``lead_s_est``, ``trail_s_est``, ``speech_found``, ``peak_dbfs_p99``,
``noise_floor_dbfs_p10``. They are energy ESTIMATES, not voice activity detection: validate them against a
reference (recogniser end times, forced alignment) on the audio they are applied to before letting them decide.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

SCHEMA = "stit.speech_bounds/0"
CFG = {"frame_s": 0.02, "rel_range_db": 45.0, "noise_margin_db": 10.0, "min_run_frames": 2,
       "digital_silence_dbfs": -90.0, "min_dynamic_db": 12.0}
MEASURES = ("total_s", "speech_start_s_est", "speech_end_s_est", "effective_speech_s_est", "lead_s_est",
            "trail_s_est", "speech_found", "peak_dbfs_p99", "noise_floor_dbfs_p10")
EPS = 1e-12


def config(cfg: dict | None = None) -> dict:
    return {**CFG, **(cfg or {})}


def config_sha256(cfg: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(config(cfg), sort_keys=True).encode()).hexdigest()


def evaluator(cfg: dict | None = None) -> dict:
    return {"name": "speech_bounds", "version": "0", "config_sha256": config_sha256(cfg), "weights_sha256": None}


def frame_levels(x: np.ndarray, sr: int, frame_s: float) -> np.ndarray:
    """Frame RMS levels in dBFS of a mono clip (pure)."""
    n = max(1, int(round(frame_s * sr)))
    k = len(x) // n
    if k == 0:
        return np.zeros(0)
    fr = np.asarray(x[: k * n], dtype=np.float64).reshape(k, n)
    return 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + EPS)


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    out, start = [], None
    for i, v in enumerate(mask):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask)))
    return out


def measure(x: np.ndarray, sr: int, cfg: dict | None = None) -> dict:
    """Speech-boundary estimates of one mono clip (float samples at ``sr``); values rounded for reports (pure)."""
    c = config(cfg)
    x = np.asarray(x, dtype=np.float64)
    total = len(x) / sr if sr else 0.0
    out = {m: None for m in MEASURES}
    out["total_s"] = round(total, 3)
    e = frame_levels(x, sr, c["frame_s"])
    fs = c["frame_s"]
    if not len(e):
        out.update(speech_found=False, effective_speech_s_est=0.0, lead_s_est=round(total, 3),
                   trail_s_est=round(total, 3))
        return out
    peak, noise = float(np.percentile(e, 99)), float(np.percentile(e, 10))
    out.update(peak_dbfs_p99=round(peak, 2), noise_floor_dbfs_p10=round(noise, 2))
    runs = []
    if peak >= c["digital_silence_dbfs"] and peak - noise >= c["min_dynamic_db"]:
        thr = max(noise + c["noise_margin_db"], peak - c["rel_range_db"])
        runs = [r for r in _runs(e > thr) if r[1] - r[0] >= c["min_run_frames"]]
    if not runs:
        out.update(speech_found=False, effective_speech_s_est=0.0, lead_s_est=round(total, 3),
                   trail_s_est=round(total, 3))
        return out
    s, t = runs[0][0] * fs, runs[-1][1] * fs
    t = min(t, total)
    out.update(speech_found=True, speech_start_s_est=round(s, 3), speech_end_s_est=round(t, 3),
               effective_speech_s_est=round(t - s, 3), lead_s_est=round(s, 3),
               trail_s_est=round(max(0.0, total - t), 3))
    return out


def measure_file(path: str, cfg: dict | None = None) -> dict:
    """Reads an audio file (channel mean) and measures it."""
    import soundfile as sf
    x, sr = sf.read(str(path), dtype="float64", always_2d=True)
    return measure(x.mean(axis=1), sr, cfg)


HYBRID_CFG = {"ext_margin_db": 6.0, "noise_pct": 10.0}


def hybrid_evaluator(cfg: dict | None = None) -> dict:
    c = {**CFG, **HYBRID_CFG, **(cfg or {})}
    return {"name": "speech_bounds_hybrid", "version": "0",
            "config_sha256": hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(), "weights_sha256": None}


def measure_hybrid(x: np.ndarray, sr: int, content_start_s: float | None, content_end_s: float | None,
                   cfg: dict | None = None) -> dict:
    """Content-aware speech boundaries (pure; the content span comes from an external recogniser runner).

    ``content_start_s`` / ``content_end_s``: start of the first and end of the last frame in which a phone recogniser
    emitted a non-blank phone (None when it emitted nothing). Rule: speech end = the later of the content end (a) and
    the energy end of ``measure`` (b), but (b) may extend (a) only through CONTIGUOUS frames above
    ``noise + ext_margin_db``, where noise = the ``noise_pct`` percentile of the clip's own frame levels:
    end = max(a, min(b, end of the contiguous above-floor run starting at a)). The start is symmetric:
    start = min(a_start, max(b_start, start of the contiguous run ending at a_start)). No recognised content gives
    ``speech_found`` False (the output counts as empty). Energy alone can no longer cut inside recognised content, and
    noise added after the content cannot move the end beyond the contiguous run.
    """
    c = {**CFG, **HYBRID_CFG, **(cfg or {})}
    x = np.asarray(x, dtype=np.float64)
    m = measure(x, sr, {k: v for k, v in c.items() if k in CFG})
    total = m["total_s"]
    out = {**m, "content_start_s": content_start_s, "content_end_s": content_end_s, "boundary": "hybrid"}
    if content_end_s is None or content_start_s is None:
        out.update(speech_found=False, speech_start_s_est=None, speech_end_s_est=None, effective_speech_s_est=0.0,
                   lead_s_est=round(total, 3), trail_s_est=round(total, 3))
        return out
    fs = c["frame_s"]
    e = frame_levels(x, sr, fs)
    a_s, a_e = max(0.0, float(content_start_s)), min(total, float(content_end_s))
    if len(e):
        thr = float(np.percentile(e, c["noise_pct"])) + c["ext_margin_db"]
        k = int(np.ceil(a_e / fs - 1e-9))
        while k < len(e) and e[k] > thr:
            k += 1
        run_end = k * fs
        j = int(np.floor(a_s / fs + 1e-9)) - 1
        while j >= 0 and e[j] > thr:
            j -= 1
        run_start = (j + 1) * fs
    else:
        run_end, run_start = a_e, a_s
    b_e = m["speech_end_s_est"] if m["speech_found"] else a_e
    b_s = m["speech_start_s_est"] if m["speech_found"] else a_s
    end = min(total, max(a_e, min(b_e, run_end)))
    start = max(0.0, min(a_s, max(b_s, run_start)))
    out.update(speech_found=True, speech_start_s_est=round(start, 3), speech_end_s_est=round(end, 3),
               effective_speech_s_est=round(end - start, 3), lead_s_est=round(start, 3),
               trail_s_est=round(max(0.0, total - end), 3))
    return out
