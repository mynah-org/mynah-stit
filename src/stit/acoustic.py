"""Audio-only acoustic quality measures of one clip (numpy only; EXPERIMENTAL, evaluator ``acoustic`` v1).

One definition shared by the generated-audio regression (``stit.genaudio``) and the training-audio scan
(``stit.scan``). It ports the campaign scripts that measured timing and level on generated speech and voice
references (``short_diag.timing``, ``vb_metrics.measure``, ``audio_audit.measure``) into one tested function:

- 20 ms frames; a frame is ACTIVE when its RMS level is within ``rel_floor_db`` (35 dB) of the loudest frame AND
  above ``abs_floor_dbfs`` (-55 dBFS). The absolute floor is what separates a near-silent clip (nothing above
  -55 dBFS) from a quiet one; the relative floor is ``stit.audio.speech_mask``'s.
- ``active_s_est``, ``speech_share_est``, ``lead_s_est``, ``trail_s_est``, ``speech_end_s_est``,
  ``max_internal_pause_s_est`` (longest inactive run between the first and last active frame) and
  ``internal_silence_s_est`` (all inactive frames inside that span);
- ``active_level_dbfs`` (RMS of the active frames), ``noise_floor_dbfs_est`` (median of the quieter half of the
  inactive frames; the lowest tenth of all frames when fewer than three are inactive), ``snr_db_est`` (active level
  minus noise floor), ``peak_dbfs``, ``rms_dbfs``, ``clip_frac`` (share of samples at or above 0.999);
- ``silent``: no active frame, or the loudest frame below ``silent_dbfs`` (-60 dBFS).

Every boundary and the SNR are ENERGY ESTIMATES (``_est``): noise above the floors counts as speech, so a noisy
recording looks active and its SNR is underestimated; a breathy or very quiet ending can count as silence. They are
not voice activity detection and not a listening check. A neural VAD (e.g. Silero) can replace them behind the same
field names as an external runner writing observations.
"""
from __future__ import annotations

import hashlib
import json

import numpy as np

NAME, VERSION = "acoustic", "1"
CFG = {"frame_s": 0.02, "rel_floor_db": 35.0, "abs_floor_dbfs": -55.0, "silent_dbfs": -60.0, "clip_level": 0.999,
       "window_s": None}
MEASURES = ("duration_s", "peak_dbfs", "rms_dbfs", "clip_frac", "active_s_est", "speech_share_est", "lead_s_est",
            "trail_s_est", "speech_end_s_est", "max_internal_pause_s_est", "internal_silence_s_est",
            "active_level_dbfs", "noise_floor_dbfs_est", "snr_db_est", "silent")
UNITS = {"duration_s": "s", "peak_dbfs": "dBFS", "rms_dbfs": "dBFS", "clip_frac": None, "active_s_est": "s",
         "speech_share_est": None, "lead_s_est": "s", "trail_s_est": "s", "speech_end_s_est": "s",
         "max_internal_pause_s_est": "s", "internal_silence_s_est": "s", "active_level_dbfs": "dBFS",
         "noise_floor_dbfs_est": "dBFS", "snr_db_est": "dB", "silent": None}
EPS = 1e-10


def config(cfg: dict | None = None) -> dict:
    return dict(CFG, **(cfg or {}))


def config_sha256(cfg: dict | None = None) -> str:
    return hashlib.sha256(json.dumps(config(cfg), sort_keys=True).encode()).hexdigest()


def evaluator(cfg: dict | None = None) -> dict:
    """The evaluator identity of these measures (``stit.observation/0``)."""
    return {"name": NAME, "version": VERSION, "weights_sha256": None, "config_sha256": config_sha256(cfg)}


def _db(v: float) -> float:
    return float(20 * np.log10(max(float(v), EPS)))


def measure(x: np.ndarray, sr: int, cfg: dict | None = None) -> dict:
    """The measures of one mono clip ``x`` (float samples at ``sr``) (pure). Values are rounded for reports."""
    c = config(cfg)
    x = np.asarray(x, dtype=np.float64)
    if c["window_s"] is not None:
        x = x[: int(c["window_s"] * sr)]
    dur = len(x) / sr if sr else 0.0
    out = {m: None for m in MEASURES}
    out["duration_s"] = round(dur, 3)
    if not len(x):
        out.update(silent=True, active_s_est=0.0, speech_share_est=0.0)
        return out
    a = np.abs(x)
    out.update(peak_dbfs=round(_db(a.max()), 2), rms_dbfs=round(_db(np.sqrt(np.mean(x ** 2))), 2),
               clip_frac=round(float(np.mean(a >= c["clip_level"])), 6))
    n = max(1, int(round(c["frame_s"] * sr)))
    k = len(x) // n
    if k == 0:
        out.update(silent=True, active_s_est=0.0, speech_share_est=0.0)
        return out
    fr = x[: k * n].reshape(k, n)
    e = 20 * np.log10(np.sqrt(np.mean(fr ** 2, axis=1)) + EPS)
    act = e > max(float(e.max()) - c["rel_floor_db"], c["abs_floor_dbfs"])
    idx = np.flatnonzero(act)
    fs = c["frame_s"]
    if not len(idx) or float(e.max()) < c["silent_dbfs"]:
        out.update(silent=True, active_s_est=0.0, speech_share_est=0.0, lead_s_est=round(k * fs, 3),
                   trail_s_est=round(k * fs, 3))
        return out
    inner = ~act[idx[0]: idx[-1] + 1]
    runs, cur = [], 0
    for v in inner:
        if v:
            cur += 1
        elif cur:
            runs.append(cur)
            cur = 0
    active = float(20 * np.log10(np.sqrt(np.mean(fr[act] ** 2)) + EPS))
    quiet = np.sort(e[~act]) if (~act).sum() >= 3 else np.sort(e)[: max(3, k // 10)]
    noise = float(np.median(quiet[: max(1, len(quiet) // 2)]))
    out.update(silent=False, active_s_est=round(float(act.sum()) * fs, 3), speech_share_est=round(float(act.mean()), 3),
               lead_s_est=round(float(idx[0]) * fs, 3), trail_s_est=round(float(k - 1 - idx[-1]) * fs, 3),
               speech_end_s_est=round(float(idx[-1] + 1) * fs, 3),
               max_internal_pause_s_est=round(max(runs, default=0) * fs, 3),
               internal_silence_s_est=round(float(inner.sum()) * fs, 3), active_level_dbfs=round(active, 2),
               noise_floor_dbfs_est=round(noise, 2), snr_db_est=round(active - noise, 2))
    return out


def read(path: str) -> tuple:
    """(mono float64 samples = channel mean, sample rate, problem or "") of an audio file (reads the file)."""
    import soundfile as sf
    try:
        x, sr = sf.read(path, dtype="float64", always_2d=True)
    except Exception as e:                                  # noqa: BLE001 (reported per file)
        return None, None, f"unreadable: {type(e).__name__}: {str(e)[:160]}"
    x = x.mean(1)
    if not np.all(np.isfinite(x)):
        return x, int(sr), "NaN or inf samples"
    return x, int(sr), ""
