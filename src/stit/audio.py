"""Audio reading and energy-based measurements (numpy + soundfile, read-only).

Every silence / speech boundary here is an ENERGY ESTIMATE, not voice activity detection and not a listening check:
a 20 ms frame counts as "speech" when its RMS is within ``floor_db`` of the analysed window's loudest frame. Noise
above the floor counts as speech, so on noisy recordings silence is UNDER-estimated, never over-estimated; breathy
or very quiet word endings can be counted as silence. Field names ending in ``_est`` carry that caveat.
"""
from __future__ import annotations

import numpy as np
import soundfile as sf

FRAME_SEC = 0.02
FLOOR_DB = 35.0
PAUSE_SEC = 0.3          # a gap between energy islands at least this long counts as a pause
CLIP_LEVEL = 0.999       # |sample| at or above this counts as clipped (float scale)


def info(path: str) -> dict:
    """Header facts without decoding: sample rate, channels, frames, seconds, format."""
    i = sf.info(path)
    return {"samplerate": int(i.samplerate), "channels": int(i.channels), "frames": int(i.frames),
            "seconds": float(i.frames) / float(i.samplerate) if i.samplerate else 0.0,
            "format": i.format, "subtype": i.subtype}


def read_window(path: str, t0: float, t1: float | None, samplerate: int | None = None) -> tuple:
    """(mono float32 samples, samplerate) of [t0, t1) seconds; t1 None = to the end. The sample indices are
    int(t * sr), the same rounding as the reference tools."""
    sr = samplerate or sf.info(path).samplerate
    start = int(t0 * sr)
    stop = None if t1 is None else int(t1 * sr)
    x, sr = sf.read(path, start=start, stop=stop, dtype="float32", always_2d=False)
    if x.ndim > 1:
        x = x.mean(1)
    return x, sr


def frame_db(x: np.ndarray, sr: int, frame: float = FRAME_SEC) -> np.ndarray:
    """Per-frame RMS level in dB relative to the loudest frame of ``x`` (0 = loudest). Computed in the dtype of
    ``x`` (float32 from read_window) with a 1e-12 floor, as the reference tools do."""
    n = max(1, int(frame * sr))
    k = len(x) // n
    if k == 0:
        return np.zeros(0)
    e = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    return 20 * np.log10(e / e.max())


def speech_mask(x: np.ndarray, sr: int, floor_db: float = FLOOR_DB, frame: float = FRAME_SEC) -> np.ndarray:
    """Boolean per frame: within ``floor_db`` of the loudest frame (an energy estimate of speech)."""
    return frame_db(x, sr, frame) > -floor_db


def silence_profile(mask: np.ndarray, frame: float = FRAME_SEC, pause_sec: float = PAUSE_SEC) -> dict:
    """Leading / trailing / internal silence of a frame mask (pure). All values are energy estimates."""
    k = len(mask)
    idx = np.flatnonzero(mask)
    if not len(idx):
        return {"speech_start_est": None, "speech_end_est": None, "lead_sil_est": round(k * frame, 3),
                "trail_sil_est": round(k * frame, 3), "internal_pauses_est": 0, "max_internal_pause_est": 0.0,
                "internal_pause_sec_est": 0.0, "speech_share_est": 0.0}
    gaps = (np.diff(idx) - 1) * frame                    # silent seconds between speech frames
    long_gaps = gaps[gaps >= pause_sec]
    return {"speech_start_est": round(float(idx[0]) * frame, 3),
            "speech_end_est": round(float(idx[-1] + 1) * frame, 3),
            "lead_sil_est": round(float(idx[0]) * frame, 3),
            "trail_sil_est": round(float(k - 1 - idx[-1]) * frame, 3),
            "internal_pauses_est": int(len(long_gaps)),
            "max_internal_pause_est": round(float(long_gaps.max()), 3) if len(long_gaps) else 0.0,
            "internal_pause_sec_est": round(float(long_gaps.sum()), 3),
            "speech_share_est": round(float(mask.mean()), 3)}


def level_stats(x: np.ndarray) -> dict:
    """Peak / RMS level (dBFS) and clipping rate of a mono clip (pure)."""
    if not len(x):
        return {"peak_dbfs": None, "rms_dbfs": None, "clip_rate": None}
    a = np.abs(x.astype(np.float64))
    peak = float(a.max())
    rms = float(np.sqrt(np.mean(a ** 2)))
    return {"peak_dbfs": round(20 * np.log10(max(peak, 1e-12)), 2),
            "rms_dbfs": round(20 * np.log10(max(rms, 1e-12)), 2),
            "clip_rate": round(float(np.mean(a >= CLIP_LEVEL)), 6)}


def analyze(path: str, start: float = 0.0, duration: float | None = None, floor_db: float = FLOOR_DB,
            frame: float = FRAME_SEC, pause_sec: float = PAUSE_SEC) -> dict:
    """Level and silence statistics of an utterance (the [start, start + duration) window of the file)."""
    x, sr = read_window(path, start, None if duration is None else start + duration)
    out = {"analysed_sec": round(len(x) / sr, 3) if sr else 0.0, **level_stats(x)}
    out.update(silence_profile(speech_mask(x, sr, floor_db, frame), frame, pause_sec))
    return out
