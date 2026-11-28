"""Small statistics helpers: quantiles, per-group summaries, robust outliers, distribution shift (KS, PSI)."""
from __future__ import annotations

import numpy as np

QUANTILES = (5, 25, 50, 75, 90, 95)


def q(xs, p: float, nd: int = 3):
    """Percentile with numpy's default (linear) interpolation, rounded; None for no data (pure)."""
    xs = [x for x in xs if x is not None]
    return round(float(np.percentile(xs, p)), nd) if xs else None


def share(xs, pred, nd: int = 3):
    xs = [x for x in xs if x is not None]
    return round(sum(1 for x in xs if pred(x)) / len(xs), nd) if xs else None


def describe(xs) -> dict:
    """n, mean, min, max and the standard quantiles (pure)."""
    xs = [float(x) for x in xs if x is not None]
    if not xs:
        return {"n": 0}
    a = np.asarray(xs)
    d = {"n": len(xs), "mean": round(float(a.mean()), 4), "min": round(float(a.min()), 4),
         "max": round(float(a.max()), 4)}
    d.update({f"p{p}": round(float(np.percentile(a, p)), 4) for p in QUANTILES})
    return d


def robust_outliers(groups: dict, z: float = 3.5) -> list:
    """Groups whose value is far from the other groups' median: [(group, value, robust z)] with the modified z-score
    0.6745 (x - median) / MAD (Iglewicz & Hoaglin). Needs >= 4 groups; a zero MAD gives no outliers (pure)."""
    items = [(g, v) for g, v in groups.items() if v is not None]
    if len(items) < 4:
        return []
    vals = np.array([v for _, v in items], dtype=float)
    med = float(np.median(vals))
    mad = float(np.median(np.abs(vals - med)))
    if mad == 0:
        return []
    out = []
    for g, v in items:
        rz = 0.6745 * (v - med) / mad
        if abs(rz) > z:
            out.append((g, round(float(v), 4), round(rz, 2)))
    return out


def ks_statistic(a, b) -> float | None:
    """Two-sample Kolmogorov-Smirnov statistic D = max |F_a - F_b| (pure; no p-value)."""
    a = np.sort(np.asarray([x for x in a if x is not None], dtype=float))
    b = np.sort(np.asarray([x for x in b if x is not None], dtype=float))
    if not len(a) or not len(b):
        return None
    grid = np.concatenate([a, b])
    fa = np.searchsorted(a, grid, side="right") / len(a)
    fb = np.searchsorted(b, grid, side="right") / len(b)
    return round(float(np.max(np.abs(fa - fb))), 4)


def ks_critical(n: int, m: int, alpha: float = 0.01) -> float:
    """Asymptotic two-sample KS critical value c(alpha) sqrt((n + m) / (n m)) (pure)."""
    c = {0.1: 1.224, 0.05: 1.358, 0.01: 1.628, 0.001: 1.949}.get(alpha, 1.628)
    return round(c * ((n + m) / (n * m)) ** 0.5, 4)


def psi(base, cand, bins: int = 10, eps: float = 1e-4) -> float | None:
    """Population stability index over the baseline's quantile bins (pure). Rule of thumb: < 0.1 stable,
    0.1-0.25 moderate shift, > 0.25 large shift."""
    a = np.asarray([x for x in base if x is not None], dtype=float)
    b = np.asarray([x for x in cand if x is not None], dtype=float)
    if len(a) < bins or not len(b):
        return None
    edges = np.unique(np.percentile(a, np.linspace(0, 100, bins + 1)))
    if len(edges) < 3:
        return None
    edges[0], edges[-1] = -np.inf, np.inf
    pa = np.histogram(a, edges)[0] / len(a)
    pb = np.histogram(b, edges)[0] / len(b)
    pa, pb = np.clip(pa, eps, None), np.clip(pb, eps, None)
    return round(float(np.sum((pb - pa) * np.log(pb / pa))), 4)


def binom_cdf(k: int, n: int, p: float) -> float:
    """P(X <= k) for X ~ Binomial(n, p) (pure)."""
    from math import comb
    return sum(comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, conf: float = 0.95) -> tuple:
    """Exact two-sided interval of a binomial proportion (pure, bisection; no scipy)."""
    if n == 0:
        return (None, None)
    a = (1 - conf) / 2

    def solve(f):
        lo, hi = 0.0, 1.0
        for _ in range(60):
            mid = (lo + hi) / 2
            if f(mid):
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else solve(lambda p: 1 - binom_cdf(k - 1, n, p) >= a)
    upper = 1.0 if k == n else solve(lambda p: binom_cdf(k, n, p) <= a)
    return (round(lower, 4), round(upper, 4))
