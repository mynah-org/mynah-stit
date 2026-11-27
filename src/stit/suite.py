"""Declarative capability suites over observations (schema ``stit.suite/0``; stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). A suite is data, not code:

    {"schema": "stit.suite/0", "name": "release tails", "fp_budget": 0.05,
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

SCHEMA = "stit.suite/0"
INCONCLUSIVE = "INCONCLUSIVE"     # a row-level outcome; it blocks like NOT_MEASURED (never a pass)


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


def _state(o) -> str:
    """bad | ok | abstained | error | missing of one item's observation (pure)."""
    if o is None:
        return "missing"
    if o["status"] == ABSTAINED:
        return "abstained"
    if o["status"] == ERROR:
        return "error"
    return "bad" if o["value"] is True else "ok"


def _failed(st: str, t: dict):
    """True / False / None (unknown) for one item state under the test's policies (pure)."""
    if st == "bad":
        return True
    if st == "ok":
        return False
    if st == "abstained":
        return True if t.get("abstain_as", "failed") == "failed" else None
    if st == "missing":
        return True if t.get("missing_as", "failed") == "failed" else None
    return None                                           # runner error: unknown


def _identity(obs: dict) -> list:
    return sorted({evaluator_id(o["evaluator"]) for o in obs.values()})


def _compare(t: dict, items: list, co: dict, bo: dict, unit_of) -> dict:
    """Paired comparison over the WHOLE group (pure): the state table of every attempted item and a sign test over
    clusters (units: e.g. text x voice, so seeds of one unit are one observation of the effect)."""
    table: dict = {}
    per_unit: dict = {}
    unknown = 0
    for i in items:
        sc, sb = _state(co.get(i)), _state(bo.get(i))
        table[f"{sc}|{sb}"] = table.get(f"{sc}|{sb}", 0) + 1
        fc, fb = _failed(sc, t), _failed(sb, t)
        if fc is None or fb is None:
            unknown += 1
            continue
        u = unit_of(i)
        per_unit[u] = per_unit.get(u, 0) + int(fc) - int(fb)
    up = sum(d > 0 for d in per_unit.values())
    down = sum(d < 0 for d in per_unit.values())
    n_items = len(items) - unknown
    inc = sum(per_unit.values()) / n_items if n_items else None
    p = mcnemar_exact(up, down)                        # exact sign test on the discordant units
    out = {"table": dict(sorted(table.items())), "units": len(per_unit), "units_worse": up, "units_better": down,
           "items_unknown": unknown, "increase": None if inc is None else round(inc, 4),
           "p_sign_units": float(f"{p:.3g}")}
    lim = t["compare"].get("max_increase", 0.0)
    margin = t["compare"].get("margin")
    if not per_unit:
        out["verdict"] = NOT_MEASURED
    elif margin is not None and up + down == 0:
        # no discordant unit: the bootstrap interval degenerates to [0, 0]; the exact 95 % upper bound of a zero count
        # (rule of three, 3 / n) is the honest bound on the per-item increase
        hi = round(3 / max(1, n_items), 4)
        out.update(interval95=[0.0, hi], margin=margin, bound="rule of three (no discordant unit)")
        out["verdict"] = PASS if hi <= margin else INCONCLUSIVE
    elif margin is not None:
        # non-inferiority on an interval: the per-item increase, bootstrapped over units (seeded); PASS only when the
        # whole interval is under the declared margin, FAIL when it is entirely above, otherwise INCONCLUSIVE
        # (insufficient evidence is never a pass)
        lo, hi = _boot_increase(per_unit, n_items, t["compare"].get("boot", 2000))
        out.update(interval95=[lo, hi], margin=margin)
        out["verdict"] = PASS if hi <= margin else FAIL if lo > margin else INCONCLUSIVE
    elif inc > lim and p < t["compare"].get("alpha", 0.05):
        out["verdict"] = FAIL
    elif inc > lim:
        out["verdict"] = WARNING
    elif up + down == 0 and t["compare"].get("min_discordant", 1) > 0:
        out["verdict"] = INCONCLUSIVE                  # 0 vs 0 discordant units: no evidence either way
    else:
        out["verdict"] = PASS
    return out


def _boot_increase(per_unit: dict, n_items: int, n: int = 2000, seed: int = 7) -> tuple:
    import random
    d = list(per_unit.values())
    per = n_items / max(1, len(d))                      # items per unit, to express the result per item
    rng, vals = random.Random(seed), []
    for _ in range(n):
        s = [rng.choice(d) for _ in d]
        vals.append(sum(s) / (len(s) * per))
    vals.sort()
    return round(vals[int(0.025 * n)], 4), round(vals[int(0.975 * n) - 1], 4)


def run_test(t: dict, cand: list, base: list | None, attempted: dict | None, reg: dict | None,
             cand_system: str | None = None, base_system: str | None = None) -> list:
    """Rows of one test (pure). ``attempted``: {item: {"lang", "condition", "unit"?}}; None -> the candidate's
    observed items (flagged: the denominator then cannot see lost items).

    Policies: ``abstain_as`` / ``missing_as`` "failed" (default: an untranscribable or missing output counts as a
    failure of the system) or "unknown" (the rate is then given as bounds). Runner errors are always unknown.
    ``role``: "confirmatory" (default) rows decide the suite verdict; "descriptive" rows are reported only (a
    per-language breakdown with ~50 items per cell has little power and many comparisons)."""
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
    ids_c = _identity(co)
    ids_b = _identity(bo) if bo is not None else None
    nonbool = sorted(i for i, o in co.items() if o["status"] == MEASURED and not isinstance(o["value"], bool))

    def unit_of(i):                                 # the statistical unit: attempted "unit", else the observation's
        o = co.get(i) or (bo or {}).get(i)
        return (uni.get(i) or {}).get("unit") or (o["scope"].get("unit") if o else None) or i
    rows = []
    for g in sorted(groups):
        items = groups[g]
        n = len(items)
        st = [_state(co.get(i)) for i in items]
        cnt = {k: st.count(k) for k in ("bad", "ok", "abstained", "error", "missing")}
        fails = [_failed(x, t) for x in st]
        lo = sum(f is True for f in fails) / n if n else None
        hi = sum(f is not False for f in fails) / n if n else None
        row = {"test": t["id"], "group": g, "role": t.get("role", "confirmatory"), "attempted": n,
               "measured": cnt["bad"] + cnt["ok"], **cnt, "abstain_as": t.get("abstain_as", "failed"),
               "missing_as": t.get("missing_as", "failed"), "evaluators": ids_c, "universe_given": universe_given,
               "rate": round(lo, 4) if lo == hi and n else None,
               "rate_bounds": None if lo == hi or not n else [round(lo, 4), round(hi, 4)],
               "failed_items": sorted(i for i, f in zip(items, fails) if f)[:50]}
        rate = hi
        langs_here = sorted({(uni.get(i) or {}).get("lang") for i in items}, key=str)
        reasons = []
        if nonbool:
            reasons.append(f"non-boolean values for a rate test (e.g. {nonbool[0]})")
        if len(ids_c) > 1:
            reasons.append("candidate observations come from several evaluator identities: " + ", ".join(ids_c))
        ev = next(iter(co.values()))["evaluator"] if co else {"name": t.get("evaluator")}
        cond = g if by == "condition" else t.get("condition")
        cal_langs = [g] if by == "lang" else langs_here
        whys, fps = [], []
        for lg in cal_langs:                       # a pooled row needs a usable cell for EVERY language in it
            ok, c, why = lookup(reg, ev, t["measure"], t.get("needs", []), lang=lg, condition=cond)
            if not ok:
                whys.append(f"{lg}: {why}")
            elif c is not None and (c["tests"].get("clean_fp") or {}).get("rate") is not None:
                fps.append(c["tests"]["clean_fp"]["rate"])
        if whys:
            reasons.append("not calibrated: " + "; ".join(whys[:6]) + (" ..." if len(whys) > 6 else ""))
        row["calibration"] = "ok" if not whys else "missing for " + ", ".join(w.split(":")[0] for w in whys)
        if fps:
            row["clean_fp"] = max(fps)
        if cnt["bad"] + cnt["ok"] < t.get("min_n", 1):
            reasons.append(f"{cnt['bad'] + cnt['ok']} measured items (< {t.get('min_n', 1)})")
        if t.get("abstain_as", "failed") == "unknown" and n and (cnt["abstained"] + cnt["error"]) / n > \
                t.get("max_abstain", 0.2):
            reasons.append(f"{cnt['abstained'] + cnt['error']} of {n} items abstained or errored")
        if reasons:
            row.update(verdict=NOT_MEASURED, reason="; ".join(reasons))
        else:
            v = PASS
            if t.get("max_rate") is not None and rate > t["max_rate"]:
                v = FAIL
            elif t.get("warn_rate") is not None and rate > t["warn_rate"]:
                v = WARNING
            row["verdict"] = v
        if bo is not None and t.get("compare") and row["verdict"] != NOT_MEASURED:
            if ids_b != ids_c:
                row["compare"] = {"verdict": NOT_MEASURED, "reason": f"baseline evaluator {ids_b} differs from "
                                                                     f"the candidate's {ids_c}"}
            else:
                row["compare"] = _compare(t, items, co, bo, unit_of)
            cv = row["compare"]["verdict"]
            row["verdict"] = overall([{"level": row["verdict"]}, {"level": NOT_MEASURED if cv == INCONCLUSIVE else cv}])
            if cv == INCONCLUSIVE:
                row["inconclusive"] = True
        rows.append(row)
    if not rows:
        rows.append({"test": t["id"], "group": "-", "role": t.get("role", "confirmatory"), "attempted": 0,
                     "verdict": NOT_MEASURED, "reason": "no attempted item in scope"})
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
    verdict = overall([{"level": r["verdict"]} for r in rows if r.get("role", "confirmatory") == "confirmatory"]
                      + findings)
    return {"tool": "stit", "version": __version__, "kind": "suite", "suite": suite.get("name"),
            "rows": rows, "findings": [f.to_dict() for f in findings], "verdict": verdict,
            "not_measured": sorted({f"{r['test']}|{r['group']}" for r in rows if r["verdict"] == NOT_MEASURED}),
            "descriptive_rows_do_not_decide": True,
            "note": "NOT_MEASURED blocks like FAIL; ABSTAINED items are counted, never dropped"}


def load_attempted(path: str) -> dict:
    """{item: {"lang", "condition", "unit"}} from JSONL / a JSON list of {"item" (or "key"), "lang", "condition",
    "unit"} (reads). ``unit`` is the statistical cluster (e.g. text x voice); without it each item is its own unit."""
    txt = Path(path).read_text(encoding="utf-8").strip()
    rows = json.loads(txt) if txt.startswith("[") else [json.loads(x) for x in txt.splitlines() if x.strip()]
    out = {}
    for r in rows:
        k = str(r.get("item", r.get("key")))
        if k in out:
            raise ValueError(f"{path}: item {k} listed twice")
        out[k] = {"lang": r.get("lang"), "condition": r.get("condition"), "unit": r.get("unit")}
    return out


def text_lines(rep: dict, table) -> list:
    return render(rep).splitlines()


def render(rep: dict) -> str:
    """Human-readable summary of a suite report (pure)."""
    lines = [f"suite {rep.get('suite')}: {rep['verdict']}", ""]
    for r in rep["rows"]:
        rate = r.get("rate") if r.get("rate") is not None else r.get("rate_bounds")
        tag = "" if r.get("role", "confirmatory") == "confirmatory" else " (descriptive)"
        s = (f"{r['verdict']:12s} {r['test']}{tag} [{r['group']}] attempted {r.get('attempted')} bad {r.get('bad')} "
             f"abstained {r.get('abstained')} missing {r.get('missing')} error {r.get('error')} rate {rate}")
        if r.get("compare"):
            c = r["compare"]
            if "table" in c:
                s += (f" | vs baseline: units worse {c['units_worse']} better {c['units_better']} of {c['units']}, "
                      f"p {c['p_sign_units']} ({c['verdict']}); table {c['table']}")
            else:
                s += f" | vs baseline: {c['verdict']} ({c.get('reason')})"
        if r.get("reason"):
            s += f" | {r['reason']}"
        lines.append(s)
    for f in rep["findings"]:
        lines.append(f"{f['level']}: {f['message']} -> {f.get('action', '')}")
    return "\n".join(lines) + "\n"
