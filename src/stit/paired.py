"""One paired-comparison core for every regression verdict of the research slice (stdlib only).

RESEARCH SLICE. Candidate vs baseline on the SAME items, clustered into units (a unit is what is independent: e.g. text
x voice, so the seeds of one text and voice are one observation). Two kinds of per-item values:
- ``binary``: True = the failure the test is about (or None = unknown: excluded and counted);
- ``numeric``: a value where higher is worse (``higher_is_worse=False`` flips it), None = unknown.
Per unit the candidate - baseline difference is averaged over the unit's items. Outputs:
- the exact two-sided sign test over units that changed (``recurrence.mcnemar_exact`` is the same binomial test);
- a 95 % t interval of the mean per-unit difference over units (default; the percentile bootstrap ``boot``,
  optional, over-rejects with few units; ``hall`` / ``bca`` / ``boot_t`` / ``t_floor`` are the skew-aware
  candidates of ``stit.robust``, ``t_floor`` with a per-unit ``sd_floor``);
- for binary values with no unit changing at all, the exact zero-count bound (rule of three: 3 / n UNITS) instead of a
  degenerate [0, 0] interval.
Verdict against a declared non-inferiority ``margin`` (the largest acceptable worsening):
  PASS          the whole interval is below the margin AND the minimum evidence holds;
  FAIL          the whole interval is above the margin (a worsening beyond the margin is demonstrated);
  INCONCLUSIVE  otherwise, or when there is less evidence than ``min_units`` / ``min_items`` (never a PASS).
Without a margin, only the sign test on BINARY values can FAIL (worse with p < alpha); a numeric comparison needs a
margin, because the sign test tests the median and a mean-zero change can still fail it; everything else is
INCONCLUSIVE. Unknown items
are reported with their causes by the caller; this module excludes them and counts them per side. Unequal abstention:
excluding the candidate's extra unknown items can hide a worsening of up to (their share) x (the largest worsening one
item can carry, ``unknown_bound``: 1 for binary values and for a CER capped at 1). A PASS therefore also needs
upper bound + excess unknown share x ``unknown_bound`` <= margin; otherwise it is INCONCLUSIVE (``unknown_bound=None``
turns the check off for values without a known bound).
"""
from __future__ import annotations

import math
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


def t_quantile(p: float, df: int) -> float:
    """Student t quantile by the Cornish-Fisher expansion around the normal (pure; accurate to ~1e-3 for df >= 3)."""
    from statistics import NormalDist
    z = NormalDist().inv_cdf(p)
    g1 = (z ** 3 + z) / 4
    g2 = (5 * z ** 5 + 16 * z ** 3 + 3 * z) / 96
    g3 = (3 * z ** 7 + 19 * z ** 5 + 17 * z ** 3 - 15 * z) / 384
    return z + g1 / df + g2 / df ** 2 + g3 / df ** 3


def t_interval(values: list, conf: float = 0.95) -> tuple:
    """Mean +- t * sd / sqrt(n) over units (pure). Used instead of the percentile bootstrap, which over-rejects with
    few units (measured: 9.5 % FAIL at delta = margin against a nominal 2.5 %)."""
    import math
    n = len(values)
    if n < 2:
        return None, None
    m = sum(values) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in values) / (n - 1))
    h = t_quantile(1 - (1 - conf) / 2, n - 1) * sd / math.sqrt(n)
    return round(m - h, 6), round(m + h, 6)


def compare(pairs: list, kind: str = "binary", margin: float | None = None, alpha: float = 0.05,
            min_units: int = 10, min_items: int = 20, higher_is_worse: bool = True, boot: int = 2000,
            interval: str = "t", unknown_bound: float | None = 1.0, sd_floor: float | None = None,
            missing: str = "excess", value_range: tuple | None = None) -> dict:
    """The paired verdict and its evidence (pure). See the module docstring."""
    per_unit, used, unknown = unit_differences(pairs, higher_is_worse)
    unk_c = sum(1 for _, c, b in pairs if c is None and b is not None)
    unk_b = sum(1 for _, c, b in pairs if b is None and c is not None)
    excess = max(0, unk_c - unk_b) / len(pairs) if pairs else 0.0
    if missing not in ("excess", "attempted"):
        raise ValueError(
            "missing: 'excess' (the candidate's extra abstentions) or "
            "'attempted' (every pair without both values)"
        )
    vals = list(per_unit.values())
    worse, better = sum(v > 0 for v in vals), sum(v < 0 for v in vals)
    out = {"kind": kind, "units": len(vals), "items": used, "items_unknown": unknown, "units_worse": worse,
           "units_better": better, "mean_change": round(sum(vals) / len(vals), 6) if vals else None,
           "p_sign": float(f"{mcnemar_exact(worse, better):.3g}"), "margin": margin, "alpha": alpha,
           "min_units": min_units, "min_items": min_items, "items_unknown_candidate": unk_c,
           "items_unknown_baseline": unk_b, "unknown_excess": round(excess, 6)}
    if not vals:
        out.update(verdict=NOT_MEASURED, reason="no item measured in both systems")
        return out
    if kind == "binary" and worse + better == 0:
        # rule of three on the INDEPENDENT sampling units, not on the items: repeating an unchanged unit k times adds
        # no evidence (20 unchanged sentences x 10 repetitions bound the change at 3 / 20, not 3 / 200). A unit whose
        # items changed in opposite directions has a zero mean too: it is counted and reported, and the bound still
        # rests on the units (corrected 2026-12-13; before, 3 / items: see docs/paired.md "version 2").
        lo, hi = 0.0, round(3 / len(vals), 6)
        out["bound"] = "rule of three (no unit changed)"
        out["items_changed_inside_unchanged_units"] = sum(
            1 for _, c, b in pairs if c is not None and b is not None and float(c) != float(b)
        )
    else:
        if interval == "t":
            lo, hi = t_interval(vals)
        elif interval == "boot":
            lo, hi = bootstrap_mean(vals, boot)
        else:                                                   # skew-aware candidates (stit.robust)
            from .robust import interval as robust_interval
            lo, hi = robust_interval(vals, interval, sd_floor=sd_floor, n_boot=boot)
        if lo is None:
            out.update(verdict=INCONCLUSIVE, reason="fewer than 2 units: no interval")
            return out
        # the per-unit values are already per-item means (unit_differences averages over the unit's items), so the
        # interval is on the per-item scale for binary and numeric values alike; an earlier version divided binary
        # bounds again by the items per unit, which shrank them k-fold for units of k items (fixed 2026-11-27)
    out["interval95"] = [lo, hi]
    # over the ATTEMPTED population (version 3 of this field, 2026-12-13): every unit that was attempted, each missing
    # value replaced by the end of the value range that is WORST for the candidate (a missing candidate value = the
    # worst value, a missing baseline value = the best one), then the same interval over those per-unit means. One
    # population (units), one interval. Binary values have the range (0, 1); numeric values need `value_range`, and
    # without it there is no bound (None) — a missing numeric value has no finite worst case by default.
    rng = value_range if value_range is not None else ((0.0, 1.0) if kind == "binary" else None)
    out["attempted_population_upper"] = None
    if pairs and rng is not None:
        try:
            lo_v, hi_v = float(rng[0]), float(rng[1])
        except (IndexError, TypeError, ValueError) as exc:
            raise ValueError("value_range must contain two finite numbers with low < high") from exc
        if not math.isfinite(lo_v) or not math.isfinite(hi_v) or lo_v >= hi_v:
            raise ValueError("value_range must contain two finite numbers with low < high")
        observed = [float(v) for _, c, b in pairs for v in (c, b) if v is not None]
        if any(v < lo_v or v > hi_v for v in observed):
            raise ValueError("value_range must contain every observed value")
        wacc: dict = {}
        for u, c, b in pairs:
            if higher_is_worse:
                d = (hi_v if c is None else float(c)) - (lo_v if b is None else float(b))
            else:
                d = (hi_v if b is None else float(b)) - (lo_v if c is None else float(c))
            sw, kw = wacc.get(u, (0.0, 0))
            wacc[u] = (sw + d, kw + 1)
        wvals = [sw / kw for sw, kw in wacc.values()]
        if all(v == 0 for v in wvals):
            out["attempted_population_upper"] = round(3 / len(wvals), 6)
        elif len(wvals) >= 2:
            wl, wh = (bootstrap_mean(wvals, boot) if interval == "boot" else t_interval(wvals))
            out["attempted_population_upper"] = wh
        out["attempted_units"] = len(wvals)
    out["paired_version"] = 3
    enough = len(vals) >= min_units and used >= min_items
    if margin is not None:
        if lo > margin:
            v, why = FAIL, f"the whole interval is above the margin {margin}"
        elif (
            hi <= margin
            and enough
            and missing == "attempted"
            and unknown
            and out["attempted_population_upper"] is None
        ):
            v, why = INCONCLUSIVE, (
                f"{unknown} of {len(pairs)} pairs lack a value and no value range bounds them "
                "(numeric values need value_range)"
            )
        elif hi <= margin and enough and missing == "attempted" and out["attempted_population_upper"] is not None \
                and out["attempted_population_upper"] > margin:
            v, why = INCONCLUSIVE, (
                f"{unknown} of {len(pairs)} pairs lack a value in one system or both: assigned adversely, "
                f"the change could reach {out['attempted_population_upper']}, beyond the margin {margin}"
            )
        elif hi <= margin and enough and unknown_bound is not None and hi + excess * unknown_bound > margin:
            v, why = INCONCLUSIVE, f"the candidate abstains on {excess:.1%} more items than the baseline, " \
                                   f"which could hide a worsening beyond the margin {margin}"
        elif hi <= margin and enough:
            v, why = PASS, f"the whole interval is under the margin {margin}"
        elif hi <= margin:
            v, why = INCONCLUSIVE, f"interval under the margin but only {len(vals)} units / {used} items " \
                                   f"(minimum {min_units} / {min_items})"
        else:
            v, why = INCONCLUSIVE, f"the interval {[lo, hi]} straddles the margin {margin}"
    elif kind == "binary" and worse > better and out["p_sign"] < alpha:
        v, why = FAIL, f"worse in {worse} of {worse + better} changed units, p {out['p_sign']}"
    elif kind != "binary":                                      # a sign test tests the median, not the mean
        v, why = INCONCLUSIVE, "numeric change without a margin: no verdict on the mean (a sign test tests the median)"
    else:
        v, why = INCONCLUSIVE, "no margin declared: only a significant worsening can be shown"
    out.update(verdict=v, reason=why)
    return out
