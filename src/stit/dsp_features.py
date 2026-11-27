"""Numpy DSP extractors for ``stit.features/0``: frame energy and envelope, spectral balance, LPC formants and
energy-based speech spans (numpy only, pure functions of the samples).

Time base: every frame track states ``hop_s`` and ``offset_s`` (the centre of frame 0). Frame ``i`` covers
``[i * hop, i * hop + win)`` samples, so its centre is ``i * hop_s + win_s / 2``. Consumers convert through seconds
and compare frame indices as integers (``stit.tokens``).

Every speech / silence decision here is an ENERGY ESTIMATE (as in ``stit.audio``): not voice activity detection and
not a listening check. Formants from LPC roots are estimates with a per-frame reliability flag; the method is a single
analysis ceiling (version 1), not the multi-ceiling smoothness choice, which is a later version.
"""
from __future__ import annotations

import numpy as np

from .audio import frame_db
from .features import Extractor, track_info

EPS = 1e-12
BANDS = ((0, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000))


# --------------------------------------------------------------------------------------------- framing (pure)
def frames(x: np.ndarray, sr: int, win_s: float, hop_s: float) -> tuple:
    """(frames [n, win] float64, win samples, hop samples). No padding: a clip shorter than one window gives 0
    frames."""
    win, hop = max(1, int(round(win_s * sr))), max(1, int(round(hop_s * sr)))
    if len(x) < win:
        return np.zeros((0, win)), win, hop
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    return np.asarray(x, dtype=np.float64)[idx], win, hop


def power_spectrum(fr: np.ndarray, nfft: int, preemph: float = 0.0) -> np.ndarray:
    if preemph:
        fr = np.concatenate([fr[:, :1], fr[:, 1:] - preemph * fr[:, :-1]], axis=1)
    return np.abs(np.fft.rfft(fr * np.hanning(fr.shape[1])[None, :], nfft, axis=1)) ** 2


def _nfft(win: int) -> int:
    return int(2 ** np.ceil(np.log2(max(win, 256))))


def fft_bandpass(x: np.ndarray, sr: int, lo: float, hi: float) -> np.ndarray:
    """Zero-phase band-pass by zeroing rfft bins outside [lo, hi] of the whole signal (pure)."""
    X = np.fft.rfft(np.asarray(x, dtype=np.float64))
    f = np.fft.rfftfreq(len(x), 1.0 / sr)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, len(x))


def fft_resample(x: np.ndarray, sr: int, target: int) -> np.ndarray:
    """Band-limited resampling by rfft truncation / zero-padding (pure; numpy only, used for formant analysis)."""
    if sr == target:
        return np.asarray(x, dtype=np.float64)
    n = int(round(len(x) * target / sr))
    X = np.fft.rfft(np.asarray(x, dtype=np.float64))
    m = n // 2 + 1
    Y = np.zeros(m, dtype=complex)
    k = min(m, len(X))
    Y[:k] = X[:k]
    return np.fft.irfft(Y, n) * (n / len(x))


# --------------------------------------------------------------------------------------------- energy (pure)
def energy_tracks(x: np.ndarray, sr: int, cfg: dict) -> dict:
    """RMS level (dBFS) and band levels at ``hop_s``; band-limited envelope (dBFS) at ``env_hop_s``."""
    fr, win, hop = frames(x, sr, cfg["win_s"], cfg["hop_s"])
    hop_s, off = hop / sr, win / sr / 2
    rms_db = 10 * np.log10(np.mean(fr ** 2, axis=1) + EPS) if len(fr) else np.zeros(0)
    nfft = _nfft(win)
    P = power_spectrum(fr, nfft) if len(fr) else np.zeros((0, nfft // 2 + 1))
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    norm = float(np.sum(np.hanning(win) ** 2)) * nfft / 2.0      # so a full-band level matches rms_db closely
    bands = np.full((len(fr), len(cfg["bands"])), np.nan)
    for j, (lo, hi) in enumerate(cfg["bands"]):
        if lo >= sr / 2:                                            # band above Nyquist: missing, not zero
            continue
        m = (f >= lo) & (f < min(hi, sr / 2))
        bands[:, j] = 10 * np.log10(P[:, m].sum(axis=1) / norm + EPS)
    lo, hi = cfg["env_band"]
    y = fft_bandpass(x, sr, lo, min(hi, sr / 2))
    efr, ewin, ehop = frames(y, sr, cfg["env_win_s"], cfg["env_hop_s"])
    env = 10 * np.log10(np.mean(efr ** 2, axis=1) + EPS) if len(efr) else np.zeros(0)
    cols = [f"{lo}-{hi}Hz" for lo, hi in cfg["bands"]]
    return {"rms_db": (rms_db.astype(np.float32), track_info(rms_db.astype(np.float32), hop_s, off, "dBFS")),
            "band_db": (bands.astype(np.float32), track_info(bands.astype(np.float32), hop_s, off, "dB", cols)),
            "envelope_db": (env.astype(np.float32),
                            track_info(env.astype(np.float32), ehop / sr, ewin / sr / 2, "dBFS"))}


# --------------------------------------------------------------------------------------------- balance (pure)
def balance_tracks(x: np.ndarray, sr: int, cfg: dict) -> dict:
    """Spectral balance at ``hop_s``: high minus low band level (dB), spectral centroid above ``centroid_lo``
    (pre-emphasis 0.97 + Hann, the recipe of the validated label-free ř cue, per frame here), and the regression
    slope of the log power spectrum over [0, ``slope_hi``] in dB per kHz."""
    fr, win, hop = frames(x, sr, cfg["win_s"], cfg["hop_s"])
    hop_s, off = hop / sr, win / sr / 2
    nfft = _nfft(win)
    f = np.fft.rfftfreq(nfft, 1.0 / sr)
    P = power_spectrum(fr, nfft, preemph=0.97) if len(fr) else np.zeros((0, len(f)))
    (llo, lhi), (hlo, hhi) = cfg["low_band"], cfg["high_band"]
    lm = (f >= llo) & (f < lhi)
    hm = (f >= hlo) & (f < min(hhi, sr / 2))
    tilt = (10 * np.log10(P[:, hm].sum(1) + EPS) - 10 * np.log10(P[:, lm].sum(1) + EPS)) if hm.any() \
        else np.full(len(fr), np.nan)
    cm = f >= cfg["centroid_lo"]
    cen = (P[:, cm] * f[cm]).sum(1) / np.maximum(P[:, cm].sum(1), EPS)
    sm = (f > 0) & (f <= min(cfg["slope_hi"], sr / 2))
    fk = f[sm] / 1000.0
    L = 10 * np.log10(P[:, sm] + EPS)
    fc = fk - fk.mean()
    slope = ((L - L.mean(1, keepdims=True)) @ fc) / max(float(fc @ fc), EPS)
    out = {}
    for name, a, unit in (("tilt_db", tilt, "dB"), ("centroid_hz", cen, "Hz"), ("slope_db_per_khz", slope, "dB/kHz")):
        a = np.asarray(a, dtype=np.float32)
        out[name] = (a, track_info(a, hop_s, off, unit))
    return out


# --------------------------------------------------------------------------------------------- formants (pure)
def lpc(frame: np.ndarray, order: int) -> np.ndarray | None:
    """LPC coefficients [1, a1..ap] by the autocorrelation method (Levinson-Durbin); None when the frame has no
    energy (pure)."""
    r = np.correlate(frame, frame, "full")[len(frame) - 1:len(frame) + order]
    if r[0] <= EPS:
        return None
    a = np.zeros(order + 1)
    a[0], err = 1.0, r[0]
    for i in range(1, order + 1):
        k = -(r[i] + a[1:i] @ r[i - 1:0:-1]) / err
        a[1:i + 1] = a[1:i + 1] + k * np.concatenate([a[i - 1:0:-1], [1.0]])
        err *= (1 - k * k)
        if err <= EPS:
            return None
    return a


def formant_tracks(x: np.ndarray, sr: int, cfg: dict) -> dict:
    """F1..Fn and bandwidths (Hz) from LPC roots after resampling to twice ``ceiling_hz``; NaN where fewer roots
    qualify. ``reliable`` marks frames within ``floor_db`` of the loudest frame with all n formants found."""
    fs = int(2 * cfg["ceiling_hz"])
    y = fft_resample(x, sr, fs)
    fr, win, hop = frames(y, fs, cfg["win_s"], cfg["hop_s"])
    n_f, order = cfg["n_formants"], cfg["order"]
    F = np.full((len(fr), n_f), np.nan)
    B = np.full((len(fr), n_f), np.nan)
    if len(fr):
        w = np.hanning(win)
        lev = 10 * np.log10(np.mean(fr ** 2, axis=1) + EPS)
        for i in range(len(fr)):
            s = fr[i]
            s = np.concatenate([s[:1], s[1:] - cfg["preemph"] * s[:-1]]) * w
            a = lpc(s, order)
            if a is None:
                continue
            rts = np.roots(a)
            rts = rts[np.imag(rts) > 0]
            fq = np.angle(rts) * fs / (2 * np.pi)
            bw = -np.log(np.maximum(np.abs(rts), EPS)) * fs / np.pi
            ok = (fq > cfg["min_hz"]) & (fq < cfg["ceiling_hz"] - 50) & (bw < cfg["max_bw_hz"])
            o = np.argsort(fq[ok])[:n_f]
            F[i, :len(o)] = fq[ok][o]
            B[i, :len(o)] = bw[ok][o]
        rel = (lev > lev.max() - cfg["floor_db"]) & np.all(np.isfinite(F), axis=1)
    else:
        rel = np.zeros(0, bool)
    hop_s, off = hop / fs, win / fs / 2
    cols = [f"F{k + 1}" for k in range(n_f)]
    F, B = F.astype(np.float32), B.astype(np.float32)
    return {"formant_hz": (F, track_info(F, hop_s, off, "Hz", cols)),
            "bandwidth_hz": (B, track_info(B, hop_s, off, "Hz", cols)),
            "reliable": (rel, track_info(rel, hop_s, off, None))}


# --------------------------------------------------------------------------------------------- VAD by energy (pure)
def energy_spans(x: np.ndarray, sr: int, cfg: dict) -> dict:
    """Speech span ESTIMATES: frames within ``floor_db`` of the loudest frame (``stit.audio.frame_db``), gaps shorter
    than ``merge_gap_s`` closed, islands shorter than ``min_span_s`` dropped. Spans in seconds [start, end)."""
    frame = cfg["frame_s"]
    m = frame_db(np.asarray(x, dtype=np.float32), sr, frame) > -cfg["floor_db"]
    spans = []
    i = 0
    while i < len(m):
        if m[i]:
            j = i
            while j < len(m) and m[j]:
                j += 1
            spans.append([i, j])
            i = j
        else:
            i += 1
    merged = []
    for s, e in spans:
        if merged and (s - merged[-1][1]) * frame < cfg["merge_gap_s"]:
            merged[-1][1] = e
        else:
            merged.append([s, e])
    out = np.array([[s * frame, e * frame] for s, e in merged if (e - s) * frame >= cfg["min_span_s"]],
                   dtype=np.float64).reshape(-1, 2)
    mask = m.astype(bool)
    return {"spans_s": (out, track_info(out, None, None, "s", ["start", "end"])),
            "speech_mask": (mask, track_info(mask, frame, frame / 2, None))}


# --------------------------------------------------------------------------------------------- built-in extractors
NATIVE = {"samplerate": "native", "channel": 0, "normalize": None, "window": "whole-file"}
LICENCE = {"code": "MIT (STIT, numpy)", "weights": "none (signal processing)"}

ENERGY_CFG = {"win_s": 0.025, "hop_s": 0.005, "bands": [list(b) for b in BANDS], "env_band": [300, 3000],
              "env_win_s": 0.002, "env_hop_s": 0.001}
BALANCE_CFG = {"win_s": 0.025, "hop_s": 0.005, "low_band": [0, 1000], "high_band": [2000, 8000],
               "centroid_lo": 1000.0, "slope_hi": 8000.0}
FORMANT_CFG = {"ceiling_hz": 5000, "order": 10, "n_formants": 3, "win_s": 0.025, "hop_s": 0.005, "preemph": 0.97,
               "min_hz": 90.0, "max_bw_hz": 500.0, "floor_db": 30.0}
VAD_CFG = {"frame_s": 0.02, "floor_db": 35.0, "merge_gap_s": 0.1, "min_span_s": 0.06}


def energy(cfg: dict | None = None) -> Extractor:
    return Extractor("dsp:energy", "1", "dsp", dict(ENERGY_CFG, **(cfg or {})), NATIVE, energy_tracks,
                     code={"package": "stit"}, licence=LICENCE)


def balance(cfg: dict | None = None) -> Extractor:
    return Extractor("dsp:balance", "1", "dsp", dict(BALANCE_CFG, **(cfg or {})), NATIVE, balance_tracks,
                     code={"package": "stit"}, licence=LICENCE)


def formants(cfg: dict | None = None) -> Extractor:
    c = dict(FORMANT_CFG, **(cfg or {}))
    inp = dict(NATIVE, resampler=f"numpy-rfft-to-{int(2 * c['ceiling_hz'])}")
    return Extractor("dsp:formants-lpc", "1", "dsp", c, inp, formant_tracks, code={"package": "stit"},
                     licence=LICENCE)


def vad_energy(cfg: dict | None = None) -> Extractor:
    return Extractor("dsp:vad-energy", "1", "dsp", dict(VAD_CFG, **(cfg or {})), NATIVE, energy_spans,
                     code={"package": "stit"}, licence=LICENCE)


def builtin() -> list:
    """The numpy extractors of the core, default configuration."""
    return [energy(), balance(), formants(), vad_energy()]
