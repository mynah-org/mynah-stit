"""One paired-comparison core for every regression verdict of the research slice (stdlib only).

RESEARCH SLICE. Candidate vs baseline on the SAME items, clustered into units (a unit is what is independent: e.g. text
x voice, so the seeds of one text and voice are one observation). Two kinds of per-item values:
- ``binary``: True = the failure the test is about (or None = unknown: excluded and counted);
- ``numeric``: a value where higher is worse (``higher_is_worse=False`` flips it), None = unknown.
Per unit the candidate - baseline difference is averaged over the unit's items. Outputs:
- the exact two-sided sign test over units that changed (``recurrence.mcnemar_exact`` is the same binomial test);
- a seeded bootstrap 95 % interval of the mean per-unit difference (over units);
- for binary values with no unit changing at all, the exact zero-count bound (rule of three: 3 / n items) instead of a
  degenerate [0, 0] interval.
Verdict against a declared non-inferiority ``margin`` (the largest acceptable worsening):
  PASS          the whole interval is below the margin AND the minimum evidence holds;
  FAIL          the whole interval is above the margin (a worsening beyond the margin is demonstrated);
  INCONCLUSIVE  otherwise, or when there is less evidence than ``min_units`` / ``min_items`` (never a PASS).
Without a margin, only the sign test can FAIL (worse with p < alpha); everything else is INCONCLUSIVE. Unknown items
are reported with their causes by the caller; this module only excludes them and counts them.
"""
from __future__ import annotations

import random

from .recurrence import mcnemar_exact

PASS, FAIL, INCONCLUSIVE, NOT_MEASURED = "PASS", "FAIL", "INCONCLUSIVE", "NOT_MEASURED"


def unit_differences(pairs: list, higher_is_worse: bool = True) -> tuple:
    """pairs: [(unit, cand, base)] -> ({unit: mean(cand - base)}, n_items_used, n_unknown) (pure)."""
    acc: dict = {}
    used = unknown = 0
    for u, c, b in pairs:
        if c is None or b is None:
            unknown += 1
            continue
        d = float(c) - float(b)
        if not higher_is_worse:
            d = -d
        s, k = acc.get(u, (0.0, 0))
        acc[u] = (s + d, k + 1)
        used += 1
    return {u: s / k for u, (s, k) in acc.items()}, used, unknown


def bootstrap_mean(values: list, n: int = 2000, seed: int = 7) -> tuple:
    """95 % interval of the mean, resampling the values (units) with replacement (pure, seeded)."""
    if not values:
        return None, None
    rng, out = random.Random(seed), []
    for _ in range(n):
        s = [rng.choice(values) for _ in values]
        out.append(sum(s) / len(s))
    out.sort()
    return round(out[int(0.025 * n)], 6), round(out[int(0.975 * n) - 1], 6)


def compare(pairs: list, kind: str = "binary", margin: float | None = None, alpha: float = 0.05,
            min_units: int = 10, min_items: int = 30, higher_is_worse: bool = True, boot: int = 2000) -> dict:
    """The paired verdict and its evidence (pure). See the module docstring."""
    per_unit, used, unknown = unit_differences(pairs, higher_is_worse)
    vals = list(per_unit.values())
    worse, better = sum(v > 0 for v in vals), sum(v < 0 for v in vals)
    out = {"kind": kind, "units": len(vals), "items": used, "items_unknown": unknown, "units_worse": worse,
           "units_better": better, "mean_change": round(sum(vals) / len(vals), 6) if vals else None,
           "p_sign": float(f"{mcnemar_exact(worse, better):.3g}"), "margin": margin, "alpha": alpha,
           "min_units": min_units, "min_items": min_items}
    if not vals:
        out.update(verdict=NOT_MEASURED, reason="no item measured in both systems")
        return out
    if kind == "binary" and worse + better == 0:
        lo, hi = 0.0, round(3 / used, 6)                        # rule of three: no failure difference observed
        out["bound"] = "rule of three (no unit changed)"
    else:
        lo, hi = bootstrap_mean(vals, boot)
        if kind == "binary":                                   # per unit -> per item
            per = used / len(vals)
            lo, hi = round(lo / per, 6), round(hi / per, 6)
    out["interval95"] = [lo, hi]
    enough = len(vals) >= min_units and used >= min_items
    if margin is not None:
        if lo > margin:
            v, why = FAIL, f"the whole interval is above the margin {margin}"
        elif hi <= margin and enough:
            v, why = PASS, f"the whole interval is under the margin {margin}"
        elif hi <= margin:
            v, why = INCONCLUSIVE, f"interval under the margin but only {len(vals)} units / {used} items " \
                                   f"(minimum {min_units} / {min_items})"
        else:
            v, why = INCONCLUSIVE, f"the interval {[lo, hi]} straddles the margin {margin}"
    elif worse > better and out["p_sign"] < alpha:
        v, why = FAIL, f"worse in {worse} of {worse + better} changed units, p {out['p_sign']}"
    else:
        v, why = INCONCLUSIVE, "no margin declared: only a significant worsening can be shown"
    out.update(verdict=v, reason=why)
    return out
