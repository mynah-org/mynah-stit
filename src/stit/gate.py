"""Post-training promotion gate: a candidate's metrics against absolute thresholds and against a baseline.

Inputs are generic metric JSON files (any nesting; a gate names its metric by a dotted path such as
``eos.afr.clone.cap_rate``), written by whatever evaluation produced them. Gate spec (JSON):

    {"version": 1,
     "gates": [
       {"name": "EOS cap rate", "metric": "eos.cap_rate", "max": 0.01, "light": true,
        "derivation": "where the threshold comes from"},
       {"name": "speaker margin", "metric": "spk.margin", "min": 0.10},
       {"name": "WER vs baseline", "metric": "wer.macro", "max_increase": 0.005},
       {"name": "recall vs baseline", "metric": "eos_probe.recall", "max_decrease": 0.02}
     ]}

``max`` / ``min`` are absolute; ``max_increase`` / ``max_decrease`` compare with the baseline (absolute
difference; add ``"relative": true`` for a fraction of the baseline value). ``light: false`` gates are skipped at
``--level light`` (milestones) and run at ``full`` (promotion). A metric missing from the candidate (or, for a
relative gate, from the baseline) is NOT_MEASURED, which blocks promotion exactly like FAIL: the absence of
evidence is never a pass. A passing gate says the measured capability did not regress on the measured set; it does
not say that nothing else regressed.

EMA inertia: when the candidate is an EMA milestone of a run resumed from a parent's EMA, pass ``ema={"decay": d,
"steps": n}`` (or put ``"ema": {"decay": d, "steps_since_parent": n}`` in the candidate JSON). If the parent still
holds more than half of the EMA weights (d^n > 0.5) the report gets a WARNING: the milestone mostly measures the
parent, so it should not be the primary measure of an intervention (stit.recurrence).
"""
from __future__ import annotations

from . import __version__
from .recurrence import EMA_PARENT_WARN, ema_parent_weight
from .verdict import FAIL, NOT_MEASURED, PASS, WARNING, Finding, overall


def lookup(metrics: dict, path: str):
    """Value at a dotted path (a literal key containing dots is tried first); None when absent (pure)."""
    if path in metrics:
        v = metrics[path]
        return v if isinstance(v, (int, float)) and not isinstance(v, bool) else None
    cur = metrics
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur if isinstance(cur, (int, float)) and not isinstance(cur, bool) else None


def check(g: dict, cand: dict, base: dict | None) -> dict:
    """One gate's verdict (pure)."""
    v = lookup(cand, g["metric"])
    row = {"gate": g.get("name", g["metric"]), "metric": g["metric"], "value": v}
    if "max" in g or "min" in g:
        lim = g.get("max", g.get("min"))
        row["threshold"] = {"max": lim} if "max" in g else {"min": lim}
        if v is None:
            return {**row, "verdict": NOT_MEASURED}
        ok = v <= g["max"] if "max" in g else v >= g["min"]
        return {**row, "verdict": PASS if ok else FAIL}
    if "max_increase" in g or "max_decrease" in g:
        b = lookup(base or {}, g["metric"])
        row["baseline"] = b
        if v is None or b is None:
            return {**row, "verdict": NOT_MEASURED}
        delta = v - b
        rel = g.get("relative", False)
        if "max_increase" in g:
            lim = g["max_increase"] * (abs(b) if rel else 1.0)
            ok = delta <= lim
            row["threshold"] = {"max_increase": g["max_increase"], "relative": rel}
        else:
            lim = g["max_decrease"] * (abs(b) if rel else 1.0)
            ok = -delta <= lim
            row["threshold"] = {"max_decrease": g["max_decrease"], "relative": rel}
        return {**row, "delta": round(delta, 6), "verdict": PASS if ok else FAIL}
    raise ValueError(f"gate {row['gate']}: needs max, min, max_increase or max_decrease")


def ema_findings(candidate: dict, ema: dict | None) -> list:
    """WARNING when the candidate EMA still mostly holds the parent's weights (pure)."""
    e = ema or (candidate.get("ema") if isinstance(candidate.get("ema"), dict) else None)
    if not e:
        return []
    d = e.get("decay")
    n = e.get("steps", e.get("steps_since_parent"))
    if d is None or n is None:
        return []
    w = ema_parent_weight(float(d), int(n))
    if w <= EMA_PARENT_WARN:
        return []
    return [Finding("gate.ema_inertia", WARNING,
                    f"EMA milestone {n} steps after resuming from the parent's EMA (decay {d}): the parent still "
                    f"holds {w:.2f} of the weights", "do not use this EMA milestone as the primary measure of the "
                    "intervention: gate on the raw weights, or on an EMA milestone with parent weight <= 0.5",
                    kind="statistical", value=round(w, 3), threshold=EMA_PARENT_WARN)]


def evaluate(spec: dict, candidate: dict, baseline: dict | None = None, level: str = "full",
             ema: dict | None = None) -> dict:
    """Gate report: every applicable gate's verdict and the overall verdict (FAIL > NOT_MEASURED > PASS), plus an
    EMA-inertia WARNING when it applies (pure)."""
    rows = [check(g, candidate, baseline) for g in spec["gates"] if level == "full" or g.get("light", True)]
    fs = ema_findings(candidate, ema)
    verdict = overall([{"level": r["verdict"]} for r in rows] + fs) if rows else NOT_MEASURED
    return {"tool": "stit", "version": __version__, "kind": "gate", "level": level, "gates": rows,
            "findings": [f.to_dict() for f in fs], "verdict": verdict,
            "failed": [r["gate"] for r in rows if r["verdict"] == FAIL],
            "not_measured": [r["gate"] for r in rows if r["verdict"] == NOT_MEASURED],
            "note": "NOT_MEASURED blocks like FAIL; a PASS covers only the measured gates"}
