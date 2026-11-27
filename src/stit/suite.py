"""Declarative capability suites over observations (schema ``stit.suite/1``; stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). A suite is data, not code:

    {"schema": "stit.suite/1", "name": "release tails", "fp_budget": 0.05,
     "tests": [
       {"id": "tail.missing", "measure": "tail_missing", "evaluator": "text_content",
        "by": "lang",                     # one row per language ("lang"), per condition ("condition") or "all"
        "langs": ["*"], "condition": null,
        "max_rate": 0.02, "warn_rate": 0.01,          # absolute, on the candidate (rate of value == true)
        "compare": {"max_increase": 0.01, "alpha": 0.05},   # paired against the baseline (optional)
        "min_n": 20, "max_abstain": 0.2, "missing_as": "failed",
        "needs": ["clean_fp", "sensitivity"]}]}      # calibration tests the evaluator must have passed

Per test and group the report keeps the complete denominators: attempted (the universe), measured, abstained,
error, missing. ``missing_as``: "failed" (default; no observation counts as a failure) or "unknown" (the rate is
reported as bounds). Verdicts:
- NOT_MEASURED: no usable calibration for the evaluator identity and scope, fewer than ``min_n`` measured items, or
  more than ``max_abstain`` of the attempted items abstained / errored (an evaluator that abstains is not a pass);
- FAIL / WARNING / PASS: the candidate's rate against ``max_rate`` / ``warn_rate``; the paired comparison FAILs when
  the increase over the baseline exceeds ``max_increase`` with an exact McNemar p < ``alpha`` on the discordant
  pairs, and WARNs when it exceeds it without significance (too few discordant pairs to tell).
Boolean measures only in this slice (value true = the failure the test is about).
Suite-level: the sum of the clean false-positive rates of the calibrated checks is compared with ``fp_budget``
(independent checks at 2 % each flag ~8 % of clean items together); over budget -> WARNING.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import __version__
from .calibration import lookup
from .observation import ABSTAINED, ERROR, MEASURED, evaluator_id
from .recurrence import mcnemar_exact
from .verdict import FAIL, NOT_MEASURED, PASS, WARNING, Finding, overall

SCHEMA = "stit.suite/1"


def load(path: str) -> dict:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    return d


def _group(scope: dict, by: str) -> str:
    return "all" if by == "all" else str(scope.get(by) or "?")


def _select(obs: list, t: dict, system: str | None) -> dict:
    out = {}
    for o in obs:
        if o["measure"] != t["measure"] or o["evaluator"]["name"] != t.get("evaluator", o["evaluator"]["name"]):
            continue
        if system and o["system"] != system:
            continue
        if t.get("condition") and o["scope"].get("condition") != t["condition"]:
            continue
        langs = t.get("langs", ["*"])
        if "*" not in langs and o["scope"].get("lang") not in langs:
            continue
        if o["item"] in out:
            raise ValueError(f"two observations of {t['measure']} for item {o['item']} ({o['system']})")
        out[o["item"]] = o
    return out


def run_test(t: dict, cand: list, base: list | None, attempted: dict | None, reg: dict | None,
             cand_system: str | None = None, base_system: str | None = None) -> list:
    """Rows of one test (pure). ``attempted``: {item: {"lang", "condition"}}; None -> the candidate's observed items
    (flagged in the row: the denominator then cannot see lost items)."""
    by = t.get("by", "lang")
    co = _select(cand, t, cand_system)
    bo = _select(base, t, base_system) if base is not None else None
    universe_given = attempted is not None
    uni = attempted if universe_given else {k: o["scope"] for k, o in co.items()}
    extra = sorted(set(co) - set(uni))
    if extra:
        raise ValueError(f"{t['id']}: observations for items never attempted: {extra[:3]}")
    groups: dict = {}
    for item, scope in uni.items():
        langs = t.get("langs", ["*"])
        if "*" not in langs and scope.get("lang") not in langs:
            continue
        if t.get("condition") and scope.get("condition") != t["condition"]:
            continue
        groups.setdefault(_group(scope, by), []).append(item)
    rows = []
    idents = sorted({evaluator_id(o["evaluator"]) for o in co.values()})
    for g in sorted(groups):
        items = groups[g]
        n = len(items)
        meas = [i for i in items if i in co and co[i]["status"] == MEASURED]
        abst = sum(1 for i in items if i in co and co[i]["status"] == ABSTAINED)
        err = sum(1 for i in items if i in co and co[i]["status"] == ERROR)
        miss = sum(1 for i in items if i not in co)
        bad = sum(1 for i in meas if co[i]["value"] is True)
        row = {"test": t["id"], "group": g, "attempted": n, "measured": len(meas), "abstained": abst, "error": err,
               "missing": miss, "bad": bad, "evaluators": idents, "universe_given": universe_given}
        if t.get("missing_as", "failed") == "failed":
            row["rate"] = round((bad + miss) / n, 4) if n else None
        else:
            row["rate_bounds"] = [round(bad / n, 4), round((bad + miss) / n, 4)] if n else None
        rate = row.get("rate", (row.get("rate_bounds") or [None, None])[1])
        ev = next(iter(co.values()))["evaluator"] if co else {"name": t.get("evaluator")}
        lang = g if by == "lang" else None
        cond = g if by == "condition" else t.get("condition")
        ok, c, why = lookup(reg, ev, t["measure"], t.get("needs", []), lang=lang, condition=cond)
        row["calibration"] = why
        if c is not None:
            row["clean_fp"] = (c["tests"].get("clean_fp") or {}).get("rate")
        if not ok:
            row.update(verdict=NOT_MEASURED, reason=why)
        elif len(meas) < t.get("min_n", 1):
            row.update(verdict=NOT_MEASURED, reason=f"{len(meas)} measured items (< {t.get('min_n', 1)})")
        elif n and (abst + err) / n > t.get("max_abstain", 0.2):
            row.update(verdict=NOT_MEASURED, reason=f"{abst + err} of {n} items abstained or errored "
                                                    f"(> {t.get('max_abstain', 0.2):.0%})")
        else:
            v = PASS
            if t.get("max_rate") is not None and rate > t["max_rate"]:
                v = FAIL
            elif t.get("warn_rate") is not None and rate > t["warn_rate"]:
                v = WARNING
            row["verdict"] = v
        if bo is not None and t.get("compare") and row["verdict"] != NOT_MEASURED:
            pairs = [i for i in meas if i in bo and bo[i]["status"] == MEASURED]
            oc = sum(1 for i in pairs if co[i]["value"] is True and bo[i]["value"] is not True)
            ob = sum(1 for i in pairs if bo[i]["value"] is True and co[i]["value"] is not True)
            both = sum(1 for i in pairs if co[i]["value"] is True and bo[i]["value"] is True)
            p = mcnemar_exact(oc, ob)
            inc = (oc - ob) / len(pairs) if pairs else None
            cmp_ = {"paired": len(pairs), "cand_only": oc, "base_only": ob, "both": both,
                    "increase": None if inc is None else round(inc, 4), "p_mcnemar": float(f"{p:.3g}"),
                    "unpaired": len(meas) - len(pairs)}
            lim = t["compare"].get("max_increase", 0.0)
            if not pairs:
                cmp_["verdict"] = NOT_MEASURED
            elif inc > lim and p < t["compare"].get("alpha", 0.05):
                cmp_["verdict"] = FAIL
            elif inc > lim:
                cmp_["verdict"] = WARNING
            else:
                cmp_["verdict"] = PASS
            row["compare"] = cmp_
            row["verdict"] = overall([{"level": row["verdict"]}, {"level": cmp_["verdict"]}])
        rows.append(row)
    if not rows:
        rows.append({"test": t["id"], "group": "-", "attempted": 0, "verdict": NOT_MEASURED,
                     "reason": "no attempted item in scope"})
    return rows


def evaluate(suite: dict, cand: list, base: list | None = None, attempted: dict | None = None, reg: dict | None = None,
             cand_system: str | None = None, base_system: str | None = None) -> dict:
    """The suite report (pure)."""
    rows = [r for t in suite["tests"] for r in run_test(t, cand, base, attempted, reg, cand_system, base_system)]
    findings = []
    if attempted is None:
        findings.append(Finding("suite.no_universe", WARNING, "no attempted-item universe given: denominators are "
                                "the observed items, so items that produced nothing are invisible",
                                "pass the attempted items (stit.universe format)", kind="statistical"))
    fps = {}
    for r in rows:
        if r.get("clean_fp") is not None and r.get("verdict") != NOT_MEASURED:
            fps[r["test"]] = max(fps.get(r["test"], 0.0), r["clean_fp"])
    budget = suite.get("fp_budget")
    if budget is not None and sum(fps.values()) > budget:
        findings.append(Finding("suite.fp_budget", WARNING, f"the calibrated checks together may flag "
                                f"{sum(fps.values()):.3f} of clean items (budget {budget})",
                                "raise thresholds, drop a redundant check, or accept a larger listening load",
                                kind="statistical", value=round(sum(fps.values()), 4), threshold=budget))
    verdict = overall([{"level": r["verdict"]} for r in rows] + findings)
    return {"tool": "stit", "version": __version__, "kind": "suite", "suite": suite.get("name"),
            "rows": rows, "findings": [f.to_dict() for f in findings], "verdict": verdict,
            "not_measured": sorted({f"{r['test']}|{r['group']}" for r in rows if r["verdict"] == NOT_MEASURED}),
            "note": "NOT_MEASURED blocks like FAIL; ABSTAINED items are counted, never dropped"}


def load_attempted(path: str) -> dict:
    """{item: {"lang", "condition"}} from JSONL / a JSON list of {"item" (or "key"), "lang", "condition"} (reads)."""
    txt = Path(path).read_text(encoding="utf-8").strip()
    rows = json.loads(txt) if txt.startswith("[") else [json.loads(x) for x in txt.splitlines() if x.strip()]
    out = {}
    for r in rows:
        k = str(r.get("item", r.get("key")))
        if k in out:
            raise ValueError(f"{path}: item {k} listed twice")
        out[k] = {"lang": r.get("lang"), "condition": r.get("condition")}
    return out


def text_lines(rep: dict, table) -> list:
    return render(rep).splitlines()


def render(rep: dict) -> str:
    """Human-readable summary of a suite report (pure)."""
    lines = [f"suite {rep.get('suite')}: {rep['verdict']}", ""]
    for r in rep["rows"]:
        rate = r.get("rate", r.get("rate_bounds"))
        s = (f"{r['verdict']:12s} {r['test']} [{r['group']}] attempted {r.get('attempted')} measured "
             f"{r.get('measured')} abstained {r.get('abstained')} missing {r.get('missing')} bad {r.get('bad')} "
             f"rate {rate}")
        if r.get("compare"):
            c = r["compare"]
            s += (f" | vs baseline: cand-only {c['cand_only']} base-only {c['base_only']} of {c['paired']} pairs, "
                  f"p {c['p_mcnemar']} ({c['verdict']})")
        if r.get("reason"):
            s += f" | {r['reason']}"
        lines.append(s)
    for f in rep["findings"]:
        lines.append(f"{f['level']}: {f['message']} -> {f.get('action', '')}")
    return "\n".join(lines) + "\n"
