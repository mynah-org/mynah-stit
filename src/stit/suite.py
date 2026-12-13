"""Declarative capability suites over observations (schema ``stit.suite/0``; stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). A suite is data, not code:

    {"schema": "stit.suite/0", "name": "release tails", "fp_budget": 0.05,
     "tests": [
       {"id": "tail.missing", "measure": "tail_missing", "evaluator": "text_content",
        "by": "lang",                     # one row per language ("lang"), per condition ("condition") or "all"
        "langs": ["*"], "condition": null,
        "max_rate": 0.02, "warn_rate": 0.01,          # absolute, on the candidate (rate of value == true)
        "compare": {"max_increase": 0.01, "alpha": 0.05, "missing": "excess"},  # paired (optional)
        "min_n": 20, "max_abstain": 0.2, "missing_as": "failed",
        "needs": ["clean_fp", "sensitivity"]}]}      # calibration tests the evaluator must have passed

Per test and group the report keeps the complete denominators: attempted (the universe), measured, abstained,
error, missing. ``missing_as``: "failed" (default; no observation counts as a failure) or "unknown" (the rate is
reported as bounds).

Three classes of rows, kept apart in code (``row["class"]``, ``row["compare"]["class"]``) and in the report:
- DETERMINISTIC CONTRACT (``"deterministic_contract"``): a fact about the inputs that is true or false without
  sampling. The measurement contract of every row: no usable calibration for the evaluator identity and scope, fewer
  than ``min_n`` measured items, more than ``max_abstain`` of the attempted items abstained / errored, runner ERRORs
  above ``max_error`` (default 0, infrastructure), non-boolean values, several evaluator identities, a baseline
  evaluator that differs, no item measured in both systems -> NOT_MEASURED (blocks like FAIL, never a pass). A test
  declared ``"class": "contract"`` (e.g. missing audio, manifest integrity: deterministic measures, never a
  detector with false positives) also judges the candidate's rate against ``max_rate`` / ``warn_rate``:
  FAIL / WARNING / PASS.
- ENGINEERING TOLERANCE (``"engineering_tolerance"``, the default for the rate of a test that is not declared a
  contract): ``max_rate`` / ``warn_rate`` are owner tolerances on an observed rate, not calibrated thresholds:
  above ``max_rate`` -> PRIORITY_WARNING, above ``warn_rate`` -> INVESTIGATE (both suite level WARNING, non-blocking),
  else WITHIN_TOLERANCE (level NOT_CALIBRATED: neither a pass nor a block); ``would_be`` keeps FAIL / WARNING / PASS.
- STATISTICAL INFERENCE (``"statistical_inference"``): the paired comparison (``stit.paired`` over units: sign test,
  interval, rule of three, ``compare.margin``, minimum evidence). ``compare.missing: attempted`` opts into the
  attempted-population bound; the default ``excess`` preserves earlier reports. Uncalibrated by default: core FAIL
  -> INVESTIGATE
  (WARNING, non-blocking), core PASS / INCONCLUSIVE -> NOT_CALIBRATED; ``would_be`` keeps the core verdict and the
  interval stays in the row. Only ``compare.confirmatory: true`` with a ``compare.calibrated_by`` reference (the
  calibration study that licenses this row) restores PASS / FAIL / INCONCLUSIVE (INCONCLUSIVE then blocks like
  NOT_MEASURED). Rows keep proven failures, unknowns by cause (abstained / error / missing) and the policy rate.
Boolean measures (value true = the failure the test is about), numeric measures turned into a failure flag by
``fail_if`` (``{"op": "<", "value": 0.5}``), and ``"kind": "content"``
tests: numeric CER / WER observations reported by ``stit.gross`` and screened by ``stit.tolerance`` against the
owner engineering tolerance profile (``run_content``): non-blocking warnings and information only, never PASS / FAIL /
HOLD from an uncalibrated interval.
Suite-level: the sum of the clean false-positive rates of the calibrated checks is compared with ``fp_budget``
(independent checks at 2 % each flag ~8 % of clean items together); over budget -> WARNING.
"""
from __future__ import annotations

import json
from pathlib import Path

from . import __version__
from .calibration import lookup
from .observation import ABSTAINED, ERROR, MEASURED, evaluator_id
from .verdict import FAIL, INFO, NOT_CALIBRATED, NOT_MEASURED, PASS, WARNING, Finding, overall

SCHEMA = "stit.suite/0"
INCONCLUSIVE = "INCONCLUSIVE"     # a confirmatory row-level outcome; it blocks like NOT_MEASURED (never a pass)
STATISTICAL, CONTRACT, TOLERANCE = "statistical_inference", "deterministic_contract", "engineering_tolerance"
PRIORITY_WARNING, INVESTIGATE, WITHIN_TOLERANCE = "PRIORITY_WARNING", "INVESTIGATE", "WITHIN_TOLERANCE"
# decisions of non-confirmatory statistical rows and tolerance rows -> suite levels (never PASS / FAIL / HOLD)
DECISION_LEVEL = {PRIORITY_WARNING: WARNING, INVESTIGATE: WARNING, NOT_CALIBRATED: NOT_CALIBRATED,
                  WITHIN_TOLERANCE: NOT_CALIBRATED, NOT_MEASURED: NOT_MEASURED}


def _statistical_decision(res: dict, c: dict) -> dict:
    """Class and decision of a paired (statistical inference) row, in place (pure). ``would_be`` keeps the core
    verdict; without a declared calibration the row never PASSes or FAILs."""
    core = res["verdict"]
    res["class"], res["would_be"] = STATISTICAL, core
    if c.get("confirmatory"):
        res["calibration"] = c["calibrated_by"]
        res["confirmatory"] = True
        return res
    res["confirmatory"] = False
    res["calibration"] = NOT_CALIBRATED
    if core == NOT_MEASURED:                              # no item measured in both systems: a measurement defect
        return res
    res["verdict"] = INVESTIGATE if core == FAIL else NOT_CALIBRATED
    res["reason"] = (f"{res.get('reason')}; " if res.get("reason") else "") + (
        "FAIL evidence from an uncalibrated paired row, not confirmed" if core == FAIL else
        "no confirmatory verdict from an uncalibrated paired row")
    return res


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


OPS = {">": lambda v, t: v > t, ">=": lambda v, t: v >= t, "<": lambda v, t: v < t, "<=": lambda v, t: v <= t}


def _state(o, t: dict | None = None) -> str:
    """bad | ok | abstained | error | missing of one item's observation (pure). A test with ``fail_if``
    (``{"op": "<", "value": 0.5}``) turns a numeric value into a failure flag (e.g. a speaker similarity below a
    threshold); a boolean value is used as it is."""
    if o is None:
        return "missing"
    if o["status"] == ABSTAINED:
        return "abstained"
    if o["status"] == ERROR:
        return "error"
    fi = (t or {}).get("fail_if")
    if fi and not isinstance(o["value"], bool):
        return "bad" if OPS[fi["op"]](float(o["value"]), float(fi["value"])) else "ok"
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
    """Paired comparison over the WHOLE group (pure): the state table of every attempted item, then the shared paired
    core (``stit.paired``: units, sign test, interval, rule of three, margin, minimum evidence)."""
    from . import paired
    table: dict = {}
    pairs = []
    for i in items:
        sc, sb = _state(co.get(i), t), _state(bo.get(i), t)
        table[f"{sc}|{sb}"] = table.get(f"{sc}|{sb}", 0) + 1
        fc, fb = _failed(sc, t), _failed(sb, t)
        pairs.append((unit_of(i), None if fc is None else int(fc), None if fb is None else int(fb)))
    c = t["compare"]
    if c.get("confirmatory") and not isinstance(c.get("calibrated_by"), str):
        raise ValueError(f"{t['id']}: compare.confirmatory needs compare.calibrated_by (the calibration study)")
    res = paired.compare(pairs, "binary", margin=c.get("margin"), alpha=c.get("alpha", 0.05),
                         min_units=c.get("min_units", 10), min_items=c.get("min_items", 20), boot=c.get("boot", 2000),
                         interval=c.get("interval", "t"), missing=c.get("missing", "excess"),
                         value_range=c.get("value_range"))
    res["table"] = dict(sorted(table.items()))
    res["p_sign_units"] = res["p_sign"]                    # name kept for readers of earlier reports
    res["increase"] = res.get("mean_change")
    if res["items_unknown"] and res["items_unknown"] / max(1, len(items)) > c.get("max_unknown", 0.1) \
            and res["verdict"] == PASS:
        res.update(verdict=INCONCLUSIVE, reason=f"{res['items_unknown']} of {len(items)} pairs unknown "
                                                f"(> {c.get('max_unknown', 0.1):.0%})")
    return _statistical_decision(res, c)


def run_test(t: dict, cand: list, base: list | None, attempted: dict | None, reg: dict | None,
             cand_system: str | None = None, base_system: str | None = None) -> list:
    """Rows of one test (pure). ``attempted``: {item: {"lang", "condition", "unit"?}}; None -> the candidate's
    observed items (flagged: the denominator then cannot see lost items).

    Policies: ``abstain_as`` / ``missing_as`` "failed" (default: an untranscribable or missing output counts as a
    failure of the system) or "unknown" (the rate is then given as bounds). Runner errors are always unknown.
    ``role``: "confirmatory" (default) rows decide the suite verdict; "descriptive" rows are reported only (a
    per-language breakdown with ~50 items per cell has little power and many comparisons). ``class``: "contract"
    (the rate is a deterministic integrity contract: PASS / FAIL) or "tolerance" (default: an engineering tolerance,
    warnings only); see the module docstring for the three row classes."""
    if t.get("class", "tolerance") not in ("contract", "tolerance"):
        raise ValueError(f"{t['id']}: class must be 'contract' or 'tolerance', not {t.get('class')!r}")
    rate_class = CONTRACT if t.get("class") == "contract" else TOLERANCE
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
    if t.get("fail_if") and t["fail_if"].get("op") not in OPS:
        raise ValueError(f"{t['id']}: fail_if.op must be one of {sorted(OPS)}")
    nonbool = [] if t.get("fail_if") else \
        sorted(i for i, o in co.items() if o["status"] == MEASURED and not isinstance(o["value"], bool))

    def unit_of(i):                                 # the statistical unit: attempted "unit", else the observation's
        o = co.get(i) or (bo or {}).get(i)
        return (uni.get(i) or {}).get("unit") or (o["scope"].get("unit") if o else None) or i
    rows = []
    for g in sorted(groups):
        items = groups[g]
        n = len(items)
        st = [_state(co.get(i), t) for i in items]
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
        row["proven_failures"] = cnt["bad"]
        row["unknown_by_cause"] = {"abstained": cnt["abstained"], "error": cnt["error"], "missing": cnt["missing"]}
        row["rate_proven"] = round(cnt["bad"] / n, 4) if n else None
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
        if cnt["error"] > t.get("max_error", 0):           # an evaluator / runner failure is not a model result
            reasons.append(f"{cnt['error']} runner errors (> max_error {t.get('max_error', 0)}): infrastructure, "
                           "not a model defect")
        if cnt["bad"] + cnt["ok"] < t.get("min_n", 1):
            reasons.append(f"{cnt['bad'] + cnt['ok']} measured items (< {t.get('min_n', 1)})")
        if t.get("abstain_as", "failed") == "unknown" and n and (cnt["abstained"] + cnt["error"]) / n > \
                t.get("max_abstain", 0.2):
            reasons.append(f"{cnt['abstained'] + cnt['error']} of {n} items abstained or errored")
        row["class"] = rate_class
        row["measurement_contract"] = "violated: " + "; ".join(reasons) if reasons else "ok"
        if reasons:                                   # deterministic measurement contract: blocks
            row.update(verdict=NOT_MEASURED, reason="; ".join(reasons))
        else:
            v = PASS
            if t.get("max_rate") is not None and rate > t["max_rate"]:
                v = FAIL
            elif t.get("warn_rate") is not None and rate > t["warn_rate"]:
                v = WARNING
            row["would_be"] = v
            if rate_class == CONTRACT:
                row["verdict"] = row["decision"] = v
            else:                                     # engineering tolerance on an observed rate: warnings only
                row["decision"] = {FAIL: PRIORITY_WARNING, WARNING: INVESTIGATE, PASS: WITHIN_TOLERANCE}[v]
                row["verdict"] = DECISION_LEVEL[row["decision"]]
        if bo is not None and t.get("compare") and row["verdict"] != NOT_MEASURED:
            if ids_b != ids_c:
                row["compare"] = {"class": CONTRACT, "verdict": NOT_MEASURED, "reason": f"baseline evaluator {ids_b} "
                                  f"differs from the candidate's {ids_c}"}
            else:
                row["compare"] = _compare(t, items, co, bo, unit_of)
            cv = row["compare"]["verdict"]
            lv = NOT_MEASURED if cv == INCONCLUSIVE else DECISION_LEVEL.get(cv, cv)
            row["verdict"] = overall([{"level": row["verdict"]}, {"level": lv}])
            if cv == INCONCLUSIVE:
                row["inconclusive"] = True
        rows.append(row)
    if not rows:
        rows.append({"test": t["id"], "group": "-", "role": t.get("role", "confirmatory"), "attempted": 0,
                     "verdict": NOT_MEASURED, "reason": "no attempted item in scope"})
    return rows


# stit.tolerance statuses -> suite levels: warnings never block; no PASS / FAIL / HOLD from uncalibrated intervals
LEVEL = {"PRIORITY_WARNING": WARNING, "INVESTIGATE": WARNING, "NOT_CALIBRATED": NOT_CALIBRATED,
         "NOT_MEASURED": NOT_MEASURED}
LEGACY_CONTENT_KEYS = ("margin", "pooled_margin", "warn_point", "gross_warn_net", "max_mde")


def _content_rows(t: dict, obs: list | None, system: str | None, uni: dict) -> tuple:
    """stit.gross item rows from CER / WER observations over the attempted items (pure). No observation for an
    attempted item = missing audio unless the universe says ``"audio": "failed"`` (the generator reported none)."""
    measures = (t.get("cer_measure", "cer"), t.get("wer_measure", "wer"))
    sel = {m: _select(obs, dict(t, measure=m), system) for m in measures}
    rows, evs = [], set()
    for item, scope in uni.items():
        oc, ow = sel[measures[0]].get(item), sel[measures[1]].get(item)
        r = {"item": item, "lang": scope.get("lang"), "unit": f"{scope.get('lang')}|{scope.get('unit') or item}",
             "subgroup": scope.get("subgroup") or scope.get("condition"), "audio": scope.get("audio", "ok"),
             "evaluator": "measured", "cer": None, "wer": None}
        if oc is None:
            if r["audio"] == "ok":
                r["audio"] = "missing"
        else:
            evs.add(evaluator_id(oc["evaluator"]))
            r["evaluator"] = {MEASURED: "measured", ABSTAINED: "abstained", ERROR: "error"}[oc["status"]]
            r["cer"] = oc["value"] if oc["status"] == MEASURED else None
            r["wer"] = ow["value"] if ow is not None and ow["status"] == MEASURED else r["cer"]
        rows.append(r)
    ev = next(iter(sel[measures[0]].values()))["evaluator"] if sel[measures[0]] else {"name": t.get("evaluator")}
    return rows, sorted(evs), ev


def run_content(t: dict, cand: list, base: list | None, attempted: dict | None, reg: dict | None,
                cand_system: str | None = None, base_system: str | None = None) -> list:
    """Rows of a ``"kind": "content"`` test (pure): the descriptive ``stit.gross.report`` rows (per language, per
    subgroup, pooled) and, with a baseline, the ``stit.tolerance.screen`` rows: one per language, one macro row and
    the overall row.

    Keys: ``tolerance`` (a profile dict; default ``stit.tolerance.PROFILE``, the owner engineering tolerance, NOT
    calibrated), ``min_units`` (20), ``method`` (interval, default "t"; "t_floor" uses ``sd_floor`` {lang: per-unit
    A/A sd} and falls back to "t" for a language without one), ``not_established`` ({lang: reason}; default
    ``stit.tolerance.POWER_NOT_ESTABLISHED``), ``needs`` (calibration tests per language), ``langs``, ``condition``.
    Margins and warnings come only from the profile: the earlier keys (``margin``, ``pooled_margin``,
    ``warn_point``, ``gross_warn_net``, ``max_mde``) are refused.
    Levels: PRIORITY_WARNING and INVESTIGATE -> WARNING (non-blocking); NOT_CALIBRATED -> NOT_CALIBRATED (neither a
    pass nor a block); no sentence measured in both systems or a baseline evaluator that differs -> NOT_MEASURED
    (blocks, as before). No row of this kind is ever PASS, FAIL or HOLD."""
    from . import gross, tolerance
    bad = [k for k in LEGACY_CONTENT_KEYS if k in t]
    if bad:
        raise ValueError(f"content test {t.get('id')}: {bad} replaced by a tolerance profile (stit.tolerance)")
    uni = attempted if attempted is not None else {
        o["item"]: o["scope"] for o in cand if o["measure"] == t.get("cer_measure", "cer")}
    langs = t.get("langs", ["*"])
    uni = {i: s for i, s in uni.items() if ("*" in langs or s.get("lang") in langs)
           and (not t.get("condition") or s.get("condition") == t["condition"])}
    crows, ids_c, ev = _content_rows(t, cand, cand_system, uni)
    out = [dict(r, test=t["id"], role="descriptive", verdict=INFO, evaluators=ids_c, universe_given=attempted
                is not None) for r in gross.report(crows)]
    if base is None:
        return out
    brows, ids_b, _ = _content_rows(t, base, base_system, uni)
    if ids_b != ids_c:
        return out + [{"test": t["id"], "group": "decision", "role": "confirmatory", "verdict": NOT_MEASURED,
                       "reason": f"baseline evaluator {ids_b} differs from the candidate's {ids_c}"}]
    cal = {}
    for lg in sorted({r["lang"] for r in crows}, key=str):
        ok, _, _ = lookup(reg, ev, t.get("cer_measure", "cer"), t.get("needs", []), lang=lg,
                          condition=t.get("condition"))
        cal[str(lg)] = ok
    sc = tolerance.screen(crows, brows, t.get("tolerance"), method=t.get("method", "t"), sd_floor=t.get("sd_floor"),
                          min_units=t.get("min_units", 20), calibrated=cal, not_established=t.get("not_established"))
    for lg, r in sc["languages"].items():
        out.append({"test": t["id"], "group": lg, "role": "confirmatory", "verdict": LEVEL[r["status"]],
                    "decision": r["status"], "reason": r["reason"], "calibration": "ok" if cal[lg] else "missing",
                    "established": r["established"], "not_established": r["not_established"],
                    "screen": {k: r[k] for k in ("cer", "gross_rate", "units", "mde80", "interval_method")}})
    macro_st = tolerance.PRIORITY_WARNING if "macro" in sc["priority_warnings"] else (
        tolerance.INVESTIGATE if any(m["would_be"] == "FAIL-evidence" for m in sc["macro"].values())
        else tolerance.NOT_CALIBRATED)
    out.append({"test": t["id"], "group": "macro", "role": "confirmatory", "verdict": LEVEL[macro_st],
                "decision": macro_st, "reason": "; ".join(f"{k} {m['would_be']} ({m['reason']})"
                                                          for k, m in sc["macro"].items()),
                "screen": sc["macro"]})
    out.append({"test": t["id"], "group": "overall", "role": "confirmatory", "verdict": LEVEL[sc["status"]],
                "decision": sc["status"], "reason": sc["reason"], "not_established": sc["not_established"],
                "priority_warnings": sc["priority_warnings"], "profile": sc["profile"],
                "profile_status": sc["profile_status"], "profile_sha256": sc["profile_sha256"],
                "definition_sha256": sc["definition_sha256"]})
    return out


def evaluate(suite: dict, cand: list, base: list | None = None, attempted: dict | None = None, reg: dict | None = None,
             cand_system: str | None = None, base_system: str | None = None) -> dict:
    """The suite report (pure)."""
    rows = [r for t in suite["tests"] for r in (run_content if t.get("kind") == "content" else run_test)(
        t, cand, base, attempted, reg, cand_system, base_system)]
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
        for opt in ("audio", "subgroup"):                  # used by "kind": "content" tests
            if r.get(opt) is not None:
                out[k][opt] = r[opt]
    return out


def text_lines(rep: dict, table) -> list:
    return render(rep).splitlines()


def render(rep: dict) -> str:
    """Human-readable summary of a suite report (pure)."""
    lines = [f"suite {rep.get('suite')}: {rep['verdict']}", ""]
    for r in rep["rows"]:
        if "counts" in r or "decision" in r:                  # "kind": "content" rows (stit.gross)
            if "counts" in r:
                c = r["counts"]
                lines.append(f"{'INFO':12s} {r['test']} (descriptive) [{r['group']}] attempted {r['attempted']} "
                             f"units {r['units']} CER {r['cer']} WER {r['wer']} gross {r['gross_rate']} missing "
                             f"{c['missing']} failed {c['failed']} abstained {c['abstained']} error {c['error']} | "
                             f"conditional CER {r['conditional']['cer']} (DESCRIPTIVE)")
            else:
                lines.append(f"{r['verdict']:12s} {r['test']} [{r['group']}] {r['decision']} | {r.get('reason')}")
            continue
        rate = r.get("rate") if r.get("rate") is not None else r.get("rate_bounds")
        tag = "" if r.get("role", "confirmatory") == "confirmatory" else " (descriptive)"
        if r.get("class"):
            wb = r.get("would_be")
            tag += f" [{r['class']}" + (f", would be {wb}" if wb not in (None, r["verdict"]) else "") + "]"
        s = (f"{r['verdict']:12s} {r['test']}{tag} [{r['group']}] attempted {r.get('attempted')} bad {r.get('bad')} "
             f"abstained {r.get('abstained')} missing {r.get('missing')} error {r.get('error')} rate {rate}")
        if r.get("compare"):
            c = r["compare"]
            if "table" in c:
                s += (f" | vs baseline ({c.get('class')}): units worse {c['units_worse']} better {c['units_better']}"
                      f" of {c['units']}, p {c['p_sign_units']}, interval {c.get('interval95')} ({c['verdict']}, "
                      f"would be {c.get('would_be')}); table {c['table']}")
            else:
                s += f" | vs baseline: {c['verdict']} ({c.get('reason')})"
        if r.get("reason"):
            s += f" | {r['reason']}"
        lines.append(s)
    for f in rep["findings"]:
        lines.append(f"{f['level']}: {f['message']} -> {f.get('action', '')}")
    return "\n".join(lines) + "\n"
