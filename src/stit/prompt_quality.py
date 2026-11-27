"""Voice-prompt (and training-clip) level and activity as research observations (numpy only; RESEARCH SLICE).

What it measures, on the window a model actually conditions on (default: the first 5 s, the Pocket TTS clone
prompt length; ``window_s=None`` for a whole training clip):

- ``peak_dbfs``, ``rms_dbfs``: sample peak and RMS level of the window (dBFS, float scale).
- ``clip_frac``: share of samples with ``|x| >= 0.999`` (``stit.audio.CLIP_LEVEL``).
- ``active_rel_s_est``: seconds of 20 ms frames within 35 dB of the window's loudest frame (``stit.audio.speech_mask``,
  the floor pocket_tts's own ``end_on_pause`` uses). Gain-invariant.
- ``active_abs_s_est``: seconds of frames above -50 dBFS. Gain-DEPENDENT: with the relative value it separates "quiet"
  from "sparse".
- ``silence_ratio_est`` = 1 - active_rel / window; ``dyn_range_db`` = 95th - 10th percentile of the frame levels
  (a crude SNR proxy).
- ``window_s`` (seconds analysed) and ``source_s`` (file length).

Every activity value is an ENERGY ESTIMATE (``stit.audio``): noise above the floor counts as speech, so a noisy or
very quiet recording can look active; the ``_est`` suffix carries that caveat. The definitions are those of the P0
retrospective's ``prompt_stats.py`` (lab, 2026-11-27), except that this extractor reads the file's first channel at
its native rate (the lab script averaged channels and resampled to 24 kHz first: identical on mono files up to the
resampler's effect on the peak, well under 0.5 dB on speech).

No threshold, no verdict. ``screen`` gives INFO or INVESTIGATE notes only, and only relative to a REFERENCE set the
caller supplies (for example the other prompts of the same corpus and language): a value below the reference's
lower quantile is INVESTIGATE, never FAIL. Which levels actually harm a model is an open, model-specific research
question (the P0 association was found in one language; a controlled intervention is the evidence), so no universal
prompt-rejection threshold is defined here on purpose.

Layers: ``prompt_level()`` is a ``stit.features/0`` extractor (identity, content key, store, canary); ``summary()``
turns its arrays into the named measures; ``observations()`` writes them as ``stit.observation/0`` records.
"""
from __future__ import annotations

import numpy as np

from . import observation as obs
from .audio import CLIP_LEVEL, FLOOR_DB, FRAME_SEC, speech_mask
from .features import Extractor, track_info

EPS = 1e-12
CFG = {"window_s": 5.0, "frame_s": FRAME_SEC, "rel_floor_db": FLOOR_DB, "abs_floor_dbfs": -50.0,
       "clip_level": CLIP_LEVEL, "dyn_pct": [10, 95]}
MEASURES = ("peak_dbfs", "rms_dbfs", "clip_frac", "active_rel_s_est", "active_abs_s_est", "silence_ratio_est",
            "dyn_range_db", "window_s", "source_s")
UNITS = {"peak_dbfs": "dBFS", "rms_dbfs": "dBFS", "clip_frac": None, "active_rel_s_est": "s", "active_abs_s_est": "s",
         "silence_ratio_est": None, "dyn_range_db": "dB", "window_s": "s", "source_s": "s"}
# measures where a LOW value is the unusual direction for a voice prompt (screen); clipping is the high direction
LOW_SIDE = ("peak_dbfs", "rms_dbfs", "active_rel_s_est", "active_abs_s_est", "dyn_range_db")
HIGH_SIDE = ("clip_frac", "silence_ratio_est")


# --------------------------------------------------------------------------------------------- measurement (pure)
def measure(x: np.ndarray, sr: int, cfg: dict | None = None) -> dict:
    """The named measures of one mono clip (pure). ``x`` float samples at ``sr``."""
    c = dict(CFG, **(cfg or {}))
    x = np.asarray(x, dtype=np.float64)
    src = len(x) / sr
    w = x if c["window_s"] is None else x[: int(c["window_s"] * sr)]
    n = max(1, int(c["frame_s"] * sr))
    k = len(w) // n
    fr = w[: k * n].reshape(k, n)
    fdb = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + EPS) if k else np.zeros(0)
    mask = speech_mask(w.astype(np.float32), sr, c["rel_floor_db"], c["frame_s"]) if k else np.zeros(0, bool)
    rel = float(mask.sum() * c["frame_s"])
    dur = len(w) / sr
    lo, hi = c["dyn_pct"]
    return {"peak_dbfs": float(20 * np.log10(np.abs(w).max() + EPS)) if len(w) else None,
            "rms_dbfs": float(20 * np.log10(np.sqrt(np.mean(w ** 2)) + EPS)) if len(w) else None,
            "clip_frac": float(np.mean(np.abs(w) >= c["clip_level"])) if len(w) else None,
            "active_rel_s_est": rel, "active_abs_s_est": float((fdb > c["abs_floor_dbfs"]).sum() * c["frame_s"]),
            "silence_ratio_est": float(1 - rel / dur) if dur else None,
            "dyn_range_db": float(np.percentile(fdb, hi) - np.percentile(fdb, lo)) if k else None,
            "window_s": float(dur), "source_s": float(src)}


def _tracks(x: np.ndarray, sr: int, cfg: dict) -> dict:
    """Extractor function: the frame levels (dBFS, 20 ms) of the window and the summary vector."""
    m = measure(x, sr, cfg)
    w = x if cfg["window_s"] is None else x[: int(cfg["window_s"] * sr)]
    n = max(1, int(cfg["frame_s"] * sr))
    k = len(w) // n
    fdb = (20 * np.log10(np.sqrt(np.mean(np.asarray(w[: k * n], np.float64).reshape(k, n) ** 2, axis=1)) + EPS)
           if k else np.zeros(0)).astype(np.float32)
    s = np.array([np.nan if m[q] is None else m[q] for q in MEASURES], dtype=np.float64)
    return {"frame_dbfs": (fdb, track_info(fdb, cfg["frame_s"], cfg["frame_s"] / 2, "dBFS")),
            "summary": (s, track_info(s, None, None, None, list(MEASURES)))}


def prompt_level(cfg: dict | None = None) -> Extractor:
    """The ``dsp:prompt-level`` extractor (``stit.features/0``). The window is part of the identity: a 5 s prompt
    view and a whole-clip view of the same file are different records."""
    c = dict(CFG, **(cfg or {}))
    win = "whole-file" if c["window_s"] is None else f"head:{c['window_s']}s"
    inp = {"samplerate": "native", "channel": 0, "normalize": None, "window": win}
    return Extractor("dsp:prompt-level", "1", "dsp", c, inp, _tracks, code={"package": "stit"},
                     licence={"code": "MIT (STIT, numpy)", "weights": "none (signal processing)"})


def summary(arrays: dict) -> dict:
    """{measure: value | None} from a record's arrays (pure)."""
    s = arrays["summary"]
    return {q: (None if not np.isfinite(s[i]) else float(s[i])) for i, q in enumerate(MEASURES)}


# --------------------------------------------------------------------------------------------- observations (pure)
def evaluator(ex: Extractor) -> dict:
    return {"name": "prompt_level", "version": "1", "weights_sha256": None,
            "config_sha256": obs.config_sha256(ex.config), "upstream": [ex.id]}


def observations(rec: dict, arrays: dict, item: str, system: str, ex: Extractor, lang=None, condition=None) -> list:
    """``stit.observation/0`` records, one per measure, of one feature record. A record that is not MEASURED gives
    the same status and reason on every measure (ABSTAINED stays in the denominator, never a pass)."""
    ev = evaluator(ex)
    if rec["status"] != "MEASURED":
        return [obs.make(item, system, ev, q, None, rec["status"], rec.get("reason") or rec["status"].lower(),
                         UNITS[q], lang, None, condition) for q in MEASURES]
    m = summary(arrays)
    out = []
    for q in MEASURES:
        v = m[q]
        if v is None:
            out.append(obs.make(item, system, ev, q, None, obs.ABSTAINED, "not defined on an empty window", UNITS[q],
                                lang, None, condition))
        else:
            out.append(obs.make(item, system, ev, q, round(v, 6), obs.MEASURED, "", UNITS[q], lang, None, condition))
    return out


# --------------------------------------------------------------------------------------------- screen (pure)
def _quantile(vals: list, q: float) -> float:
    return float(np.quantile(np.asarray(vals, dtype=np.float64), q))


def screen(items: dict, reference: dict | None = None, q: float = 0.02, min_reference: int = 20) -> list:
    """INFO / INVESTIGATE notes (never a verdict). ``items`` and ``reference``: {key: {measure: value}}.

    Without a reference (or one with fewer than ``min_reference`` values of a measure) every note is INFO: the value
    is recorded, nothing is judged. With a reference, a value beyond the reference's ``q`` quantile on the unusual
    side (low level / activity / dynamic range, high silence ratio / clipping) is INVESTIGATE: "unusual for this
    reference", to be looked at or tested, not rejected. Clipped samples are reported as INFO with their share when
    the reference cannot place them. The quantile is a triage parameter, not a validated harm threshold."""
    notes = []
    for key in sorted(items):
        for m in MEASURES:
            v = items[key].get(m)
            if v is None:
                continue
            ref = [r[m] for r in (reference or {}).values() if r.get(m) is not None]
            note = {"item": key, "measure": m, "value": v, "triage": "INFO", "basis": "no reference", "reason": ""}
            if len(ref) >= min_reference and (m in LOW_SIDE or m in HIGH_SIDE):
                if m in LOW_SIDE:
                    lim = _quantile(ref, q)
                    hit = v < lim
                    side = f"below the reference {q:g} quantile {lim:.3g}"
                else:
                    lim = _quantile(ref, 1 - q)
                    hit = v > lim
                    side = f"above the reference {1 - q:g} quantile {lim:.3g}"
                note.update(basis=f"reference n={len(ref)}, quantile {q:g}", reference_limit=round(lim, 4))
                if hit:
                    note.update(triage="INVESTIGATE", reason=f"{m} {v:.3g} {side}: unusual for this reference "
                                                             "(not a rejection rule)")
            elif m == "clip_frac" and v > 0:
                note["reason"] = f"{v:.4%} of the samples at full scale"
            notes.append(note)
    return notes
