"""Dataset-versus-dataset comparison: per-group distribution shift of the row metrics of two profile reports.

Shift is reported, not judged as good or bad: a new corpus is expected to differ. WARNING marks a large shift
(PSI > 0.25, or a KS statistic above both its 1 % critical value and 0.1) so someone looks at it before mixing or
replacing data. Groups present in only one dataset are listed.
"""
from __future__ import annotations

from collections import defaultdict

from . import __version__
from .stats import describe, ks_critical, ks_statistic, psi
from .verdict import INFO, WARNING, Finding, overall

METRICS = ("duration", "lead_sil_est", "trail_sil_est", "max_internal_pause_est", "speech_share_est", "rms_dbfs",
           "clip_rate", "late_end_bias_est")
PSI_WARN = 0.25
KS_MIN = 0.1


def _by_group(rows: list, key: str) -> dict:
    g = defaultdict(lambda: defaultdict(list))
    for r in rows:
        for m in METRICS:
            if r.get(m) is not None:
                g[r[key]][m].append(r[m])
                g["*all*"][m].append(r[m])
    return g


def compare_rows(a_rows: list, b_rows: list, key: str = "lang", metrics=METRICS) -> tuple:
    """({group: {metric: shift facts}}, findings) (pure)."""
    A, B = _by_group(a_rows, key), _by_group(b_rows, key)
    out, fs = {}, []
    for g in sorted(set(A) | set(B)):
        if g not in A or g not in B:
            fs.append(Finding("compare.group_only_in_one", INFO, f"{key} {g}: only in "
                              f"{'A' if g in A else 'B'}", "expected when the mix changes", kind="info", group=g))
            continue
        out[g] = {}
        for m in metrics:
            a, b = A[g].get(m, []), B[g].get(m, [])
            if not a or not b:
                continue
            da, db = describe(a), describe(b)
            d = ks_statistic(a, b)
            crit = ks_critical(len(a), len(b))
            p = psi(a, b)
            out[g][m] = {"a": da, "b": db, "delta_p50": round(db["p50"] - da["p50"], 4), "ks": d,
                         "ks_crit_1pct": crit, "psi": p}
            big = (p is not None and p > PSI_WARN) or (d is not None and d > crit and d > KS_MIN)
            if big:
                fs.append(Finding("compare.shift", WARNING,
                                  f"{key} {g}, {m}: median {da['p50']} -> {db['p50']} (KS {d}, PSI {p})",
                                  "a large distribution shift: check it is intended before mixing or replacing data",
                                  kind="statistical", group=g, value={"ks": d, "psi": p}))
    return out, fs


def compare_profiles(a: dict, b: dict, key: str = "lang") -> dict:
    """Comparison report of two ``stit profile`` reports (they must have been written with their rows)."""
    if "rows" not in a or "rows" not in b:
        raise ValueError("both reports need per-row metrics: run `stit profile` without --no-rows")
    shift, fs = compare_rows(a["rows"], b["rows"], key)
    return {"tool": "stit", "version": __version__, "kind": "compare", "a": a.get("manifest"),
            "b": b.get("manifest"), "group_key": key, "shift": shift, "findings": [f.to_dict() for f in fs],
            "verdict": overall(fs)}
