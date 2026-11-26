"""Recurrence of per-item failures across evaluation runs, and EMA inertia (pure Python, stdlib only).

Failed items recur. Free-running generation failures (for example a no-EOS cap) tend to fall on the same items (the
same text, voice prompt and seed) in different runs: raw and EMA weights, milestones, arms, the parent checkpoint.
So a cap rate measured on one item set mixes checkpoint quality with item difficulty, and two runs should be
compared on matched items. ``overlap`` measures it; ``hard_case_suite`` turns it into a pre-registered suite.

Input: one JSON file per run, ``{item_key: failed_bool}`` (or ``{"items": {...}}``). Pairs are compared on the items
both runs evaluated. Give the attempted universe (``stit.universe``) so that an item without a result (a failed
generation, no audio) stays in the comparison as a failure (or as unknown, which is then excluded from the pair and
counted); without it, a run that silently lost items looks better than it is. Chance overlap is the independence
expectation |A| x |B| / n; ``p_upper`` is the hypergeometric probability of an overlap at least as large under
independence.

EMA inertia. A run that resumes with the parent's EMA (decay d) keeps the parent's share d^n of the EMA weights
after n steps (0.999: .78 at +250, .61 at +500, .37 at +1000). An EMA milestone of a short run therefore mostly
reflects the parent, and should not be the primary measure of an intervention.
"""
from __future__ import annotations

import json
from collections import Counter
from math import comb
from pathlib import Path

EMA_PARENT_WARN = 0.5


def load_run(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(d, dict) and isinstance(d.get("items"), dict):
        d = d["items"]
    if not isinstance(d, dict) or not all(isinstance(v, bool) for v in d.values()):
        raise ValueError(f"{path}: expected {{item_key: failed_bool}}")
    return d


def hypergeom_upper(n: int, a: int, b: int, k: int) -> float:
    """P(overlap >= k) when b of n items are drawn at random and a of the n are marked (pure)."""
    tot = comb(n, b)
    if tot == 0:
        return 1.0
    return min(1.0, sum(comb(a, i) * comb(n - a, b - i) for i in range(k, min(a, b) + 1)) / tot)


def mcnemar_exact(only_a: int, only_b: int) -> float:
    """Exact two-sided McNemar p-value from the discordant counts (binomial, p = 0.5) (pure)."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    k = min(only_a, only_b)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def pair(a: dict, b: dict) -> dict:
    """Overlap of the failed sets of two runs on their shared items (pure)."""
    shared = set(a) & set(b)
    keys = {k for k in shared if a[k] is not None and b[k] is not None}
    n = len(keys)
    fa = {k for k in keys if a[k]}
    fb = {k for k in keys if b[k]}
    inter, union = len(fa & fb), len(fa | fb)
    exp = len(fa) * len(fb) / n if n else 0.0
    return {"shared_items": n, "unknown_excluded": len(shared) - n, "failed_a": len(fa), "failed_b": len(fb),
            "both": inter, "only_a": len(fa - fb), "only_b": len(fb - fa),
            "p_mcnemar": float(f"{mcnemar_exact(len(fa - fb), len(fb - fa)):.3g}") if n else None,
            "jaccard": round(inter / union, 3) if union else None,
            "expected_both": round(exp, 2), "observed_over_chance": round(inter / exp, 2) if exp else None,
            "p_upper": float(f"{hypergeom_upper(n, len(fa), len(fb), inter):.3g}") if n else None}


def overlap(runs: dict) -> dict:
    """Pairwise overlap of every pair of runs, {name: {key: failed}} in a stable order (pure)."""
    names = list(runs)
    out = []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            out.append({"a": names[i], "b": names[j], **pair(runs[names[i]], runs[names[j]])})
    return {"runs": names, "pairs": out}


def hard_case_suite(runs: dict, k: int) -> dict:
    """Items failed in at least ``k`` runs (counting only runs that evaluated them), with counts (pure)."""
    fails, seen = Counter(), Counter()
    for r in runs.values():
        for key, f in r.items():
            if f is None:            # unknown (no result, missing_as="unknown"): not evaluated in this run
                continue
            seen[key] += 1
            fails[key] += bool(f)
    items = {key: {"failed": fails[key], "evaluated": seen[key]} for key in sorted(seen) if fails[key] >= k}
    return {"rule": f"failed in >= {k} of the runs that evaluated the item", "k": k, "n_runs": len(runs),
            "runs": list(runs), "items_evaluated": len(seen), "suite_size": len(items), "items": items}


def ema_parent_weight(decay: float, steps: int) -> float:
    """Share of the parent's weights left in an EMA after ``steps`` updates with ``decay`` (pure)."""
    if not 0.0 <= decay < 1.0:
        raise ValueError("decay must be in [0, 1)")
    if steps < 0:
        raise ValueError("steps must be >= 0")
    return decay ** steps


def ema_table(decay: float, steps: list) -> list:
    return [{"steps": s, "parent_weight": round(ema_parent_weight(decay, s), 3),
             "mostly_parent": ema_parent_weight(decay, s) > EMA_PARENT_WARN} for s in steps]
