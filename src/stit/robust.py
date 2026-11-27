"""Skew-aware intervals for a mean over a few heavy-tailed units (numpy; research slice).

RESEARCH SLICE. Candidates studied against the plain t interval on real per-sentence CER differences (skewed, with a
few catastrophic sentences): each returns a two-sided 95 % (``conf``) interval of the mean, or (None, None).
- ``hall``:   Hall's (1992) cubic transformation of the studentised mean, which removes the first-order skewness term,
              inverted in closed form; t quantile with n - 1 df.
- ``bca``:    bias-corrected and accelerated percentile bootstrap (Efron 1987; acceleration from the jackknife).
- ``boot_t``: studentised (bootstrap-t) interval.
- ``t_floor``: the t interval with the unit sd floored at ``sd_floor`` (e.g. the seed-to-seed sd measured in A/A
              replays): a sample that missed its rare large values cannot claim more precision than seed noise allows.
- ``sign_flip``: not an interval: an exact / Monte Carlo sign-flip test of H0 mean = m (assumes symmetry around m).
- ``trimmed``: Yuen's 20 % trimmed-mean interval: a DIFFERENT estimand (not the mean), descriptive only.
All are pure functions of their inputs and a seed.
"""
from __future__ import annotations

import math
from statistics import NormalDist

import numpy as np

_N = NormalDist()


def _tq(p: float, df: int) -> float:
    from .paired import t_quantile
    return t_quantile(p, df)


def hall(values, conf: float = 0.95) -> tuple:
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3:
        return None, None
    m, s = float(x.mean()), float(x.std(ddof=1))
    if s == 0:
        return round(m, 6), round(m, 6)
    g = float(((x - m) ** 3).mean()) / s ** 3
    q = _tq(1 - (1 - conf) / 2, n - 1)

    def inv(t):                                   # S with Hall's T(S) = t, T = sqrt(n)(S + gS^2/3 + g^2S^3/27 + g/6n)
        u = t / math.sqrt(n) - g / (6 * n)
        if abs(g) < 1e-9:
            return u
        z = 1 + g * u
        return 3 / g * (math.copysign(abs(z) ** (1 / 3), z) - 1)
    # mean = m - s * S; T increases with S
    return round(m - s * inv(q), 6), round(m - s * inv(-q), 6)


def bca(values, conf: float = 0.95, n_boot: int = 1999, seed: int = 7) -> tuple:
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3:
        return None, None
    m = float(x.mean())
    rng = np.random.default_rng(seed)
    bs = x[rng.integers(0, n, size=(n_boot, n))].mean(axis=1)
    if np.all(bs == m):
        return round(m, 6), round(m, 6)
    prop = (np.sum(bs < m) + 0.5 * np.sum(bs == m)) / n_boot
    prop = min(max(prop, 1 / (2 * n_boot)), 1 - 1 / (2 * n_boot))
    z0 = _N.inv_cdf(prop)
    jack = (x.sum() - x) / (n - 1)
    dj = jack.mean() - jack
    den = 6 * float((dj ** 2).sum()) ** 1.5
    a = float((dj ** 3).sum()) / den if den > 0 else 0.0
    out = []
    for p in ((1 - conf) / 2, 1 - (1 - conf) / 2):
        z = _N.inv_cdf(p)
        adj = _N.cdf(z0 + (z0 + z) / (1 - a * (z0 + z)))
        out.append(round(float(np.quantile(bs, adj)), 6))
    return tuple(out)


def boot_t(values, conf: float = 0.95, n_boot: int = 1999, seed: int = 7) -> tuple:
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 3:
        return None, None
    m, s = float(x.mean()), float(x.std(ddof=1))
    if s == 0:
        return round(m, 6), round(m, 6)
    rng = np.random.default_rng(seed)
    xb = x[rng.integers(0, n, size=(n_boot, n))]
    sb = xb.std(axis=1, ddof=1)
    ok = sb > 0
    t = (xb.mean(axis=1)[ok] - m) / (sb[ok] / math.sqrt(n))
    # resamples with sd 0 (one value repeated) have an infinite |t|: keep them at the extremes, signed
    zero = ~ok
    if zero.any():
        sgn = np.sign(xb.mean(axis=1)[zero] - m)
        t = np.concatenate([t, np.where(sgn == 0, 0.0, sgn * np.inf)])
    lo_q, hi_q = np.quantile(t, [(1 - conf) / 2, 1 - (1 - conf) / 2])
    se = s / math.sqrt(n)
    lo, hi = m - hi_q * se, m - lo_q * se
    return (round(float(lo), 6) if np.isfinite(lo) else -math.inf, round(float(hi), 6) if np.isfinite(hi) else math.inf)


def t_floor(values, sd_floor: float, conf: float = 0.95) -> tuple:
    x = np.asarray(values, dtype=float)
    n = len(x)
    if n < 2:
        return None, None
    m = float(x.mean())
    s = max(float(x.std(ddof=1)), float(sd_floor))
    h = _tq(1 - (1 - conf) / 2, n - 1) * s / math.sqrt(n)
    return round(m - h, 6), round(m + h, 6)


def trimmed(values, conf: float = 0.95, trim: float = 0.2) -> tuple:
    """Yuen's trimmed-mean interval: (trimmed mean, lo, hi) (descriptive; not an interval of the mean)."""
    x = np.sort(np.asarray(values, dtype=float))
    n = len(x)
    g = int(math.floor(trim * n))
    h = n - 2 * g
    if h < 2:
        return None, None, None
    tm = float(x[g:n - g].mean())
    w = x.copy()
    w[:g], w[n - g:] = x[g], x[n - g - 1]
    sw = float(w.std(ddof=1))
    se = sw * (n - 1) / ((h - 1) * math.sqrt(n)) if h > 1 else float("nan")
    q = _tq(1 - (1 - conf) / 2, h - 1)
    return round(tm, 6), round(tm - q * se, 6), round(tm + q * se, 6)


def sign_flip_p(values, m: float = 0.0, side: str = "greater", n_flip: int = 4000, seed: int = 7) -> float:
    """One-sided p of mean(values) - m under random sign flips of (values - m) (exact enumeration for n <= 12)."""
    x = np.asarray(values, dtype=float) - m
    n = len(x)
    if n == 0:
        return 1.0
    obs = float(x.mean())
    if n <= 12:
        signs = ((np.arange(2 ** n)[:, None] >> np.arange(n)) & 1) * 2 - 1
    else:
        signs = np.random.default_rng(seed).choice([-1, 1], size=(n_flip, n))
    sim = (signs * np.abs(x)).mean(axis=1)
    if side == "greater":
        return float(np.mean(sim >= obs - 1e-12))
    return float(np.mean(sim <= obs + 1e-12))


def interval(values, method: str, conf: float = 0.95, sd_floor: float | None = None, n_boot: int = 1999,
             seed: int = 7) -> tuple:
    """Dispatch by name (pure)."""
    if method == "hall":
        return hall(values, conf)
    if method == "bca":
        return bca(values, conf, n_boot, seed)
    if method == "boot_t":
        return boot_t(values, conf, n_boot, seed)
    if method == "t_floor":
        if sd_floor is None:
            raise ValueError("t_floor needs sd_floor")
        return t_floor(values, sd_floor, conf)
    raise ValueError(f"unknown interval method {method}")
