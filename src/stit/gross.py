"""Gross-content failures next to ordinary CER / WER, and the per-language decision rule (stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). Three layers:

1. ``DEFINITION``: a frozen, versioned item rule for a gross content failure. It was fixed from historical DEV data
   only (see ``derived_from``) and hashed (``DEFINITION_SHA256``, checked by a test) before any confirmatory use.
   A change is a new version, never an edit.
2. ``report``: descriptive rows per language, per subgroup (e.g. voice) and pooled. Every attempted item stays in
   the denominator of the unconditional CER / WER; missing audio and generation failures are scored as an empty
   hypothesis (CER = WER = 1, the lab's existing rule) AND counted in their own rates; evaluator abstentions and
   errors are not model results: excluded from every CER / WER mean and counted separately. Conditional CER / WER
   over the non-gross scored items is DESCRIPTIVE only (it hides the gross failures by construction).
3. ``compare`` + ``decide``: per language, a paired mean-CER row (``stit.paired``, sentence units, CER capped at
   ``cer_cap``) and a paired binary gross-failure row (exact sign test over sentences whose gross count changed),
   then the eligibility rules (``min_units`` independent sentences, power, calibrated evaluator) and the overall
   verdict, where a confirmed, calibrated per-language FAIL blocks an overall PASS and a pooled row never replaces
   the per-language rows.

Input rows (one per attempted item and system):
    {"item", "lang", "unit" (the sentence; seeds / voices of one sentence share it), "subgroup"? (e.g. voice),
     "audio": "ok" | "missing" | "failed",            # failed = the generator reported no output
     "evaluator": "measured" | "abstained" | "error",  # the recogniser / scorer on an existing audio
     "cer", "wer" (None unless measured), "tail_defect"?, "partial_content"? (True / False / None)}
"""
from __future__ import annotations

import hashlib
import json
import math

from . import paired

PASS, FAIL, INCONCLUSIVE, INVESTIGATE, NOT_MEASURED = "PASS", "FAIL", "INCONCLUSIVE", "INVESTIGATE", "NOT_MEASURED"
NOT_CALIBRATED = "NOT_CALIBRATED"

DEFINITION = {
    "name": "gross_content_failure",
    "version": 1,
    "rule": "a scored item (audio present, recogniser MEASURED) whose character error rate against the reference is "
            ">= threshold",
    "threshold": 0.5,
    "metric": "cer, uncapped, computed by the evaluation's own recogniser and text normaliser",
    "not_gross": "missing audio and generation failures (own rates; scored CER = WER = 1 in the unconditional "
                 "means); evaluator abstentions and errors (own rates; excluded from every mean)",
    "cer_cap": 1.0,
    "unit": "a sentence within a language; seeds and voices of one sentence are items of one unit",
    "derived_from": "DEV only: historical light + full FLEURS evaluation sets, 10,920 items, 21 languages; the "
                    "per-bin count falls from 108 in [.4,.5) to 65 / 18 / 10 / 19 / 18 in [.5,1) and rises again to "
                    "75 at >= 1 (output unrelated to the reference); 1.88 % of DEV items are >= .5 and 97 % of them "
                    "also have WER >= .8; gross is mostly a per-generation event (130 sentences gross in some "
                    "observations only, 3 in all). The final sets were not used to choose the threshold.",
    "frozen_at": "2026-11-27T18:21:00Z",
}


def definition_sha256(d: dict | None = None) -> str:
    """sha256 of the canonical JSON of a definition (pure)."""
    return hashlib.sha256(json.dumps(d or DEFINITION, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# checked by tests/test_gross.py: any change to DEFINITION needs a new version, never an edit
DEFINITION_SHA256 = "f57cf0078b4e3434eeaafcf21b4072595ef7d53ed173880e50d5a27d41d5377a"


def state(r: dict, d: dict | None = None) -> str:
    """missing | failed | abstained | error | gross | ok for one item row (pure)."""
    d = d or DEFINITION
    if r.get("audio", "ok") == "missing":
        return "missing"
    if r.get("audio", "ok") == "failed":
        return "failed"
    ev = r.get("evaluator", "measured")
    if ev == "abstained":
        return "abstained"
    if ev == "error" or r.get("cer") is None:
        return "error"
    return "gross" if r["cer"] >= d["threshold"] else "ok"


def scored_value(r: dict, key: str = "cer", cap: float | None = None, d: dict | None = None):
    """The unconditional per-item value: missing / failed -> 1.0, abstained / error -> None (unknown) (pure)."""
    st = state(r, d)
    if st in ("missing", "failed"):
        return 1.0
    if st in ("abstained", "error"):
        return None
    v = float(r[key])
    return min(v, cap) if cap is not None else v


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 4) if xs else None


def _rate(k, n):
    return round(k / n, 4) if n else None


def _flag_rate(rows, key):
    vals = [r.get(key) for r in rows if state(r) in ("ok", "gross")]
    known = [v for v in vals if v is not None]
    return {"rate": _rate(sum(bool(v) for v in known), len(known)), "n": len(known),
            "unknown": len(vals) - len(known)} if any(key in r for r in rows) else None


def group_row(rows: list, group: str, role: str, d: dict | None = None) -> dict:
    """The reporting row of one group of item rows (pure). See the module docstring for the denominators."""
    d = d or DEFINITION
    st = [state(r, d) for r in rows]
    n = len(rows)
    cnt = {k: st.count(k) for k in ("ok", "gross", "missing", "failed", "abstained", "error")}
    scored = cnt["ok"] + cnt["gross"]
    known = n - cnt["abstained"] - cnt["error"]                  # attempted items with a model result
    nongross = [r for r, s in zip(rows, st) if s == "ok"]
    return {
        "group": group, "role": role, "attempted": n, "units": len({r.get("unit", r["item"]) for r in rows}),
        "counts": cnt,
        "cer": _mean(scored_value(r, "cer", None, d) for r in rows),
        "wer": _mean(scored_value(r, "wer", None, d) for r in rows),
        "cer_capped": _mean(scored_value(r, "cer", d["cer_cap"], d) for r in rows),
        "denominator": f"{known} of {n} attempted items (missing / failed scored 1; "
                       f"{cnt['abstained'] + cnt['error']} evaluator unknowns excluded)",
        "gross_rate": _rate(cnt["gross"], scored), "gross_rate_attempted": _rate(cnt["gross"], known),
        "missing_audio_rate": _rate(cnt["missing"], n), "generation_failure_rate": _rate(cnt["failed"], n),
        "evaluator_abstain_rate": _rate(cnt["abstained"], n - cnt["missing"] - cnt["failed"]),
        "evaluator_error_rate": _rate(cnt["error"], n - cnt["missing"] - cnt["failed"]),
        "tail_defect": _flag_rate(rows, "tail_defect"), "partial_content": _flag_rate(rows, "partial_content"),
        "conditional": {"role": "DESCRIPTIVE", "note": "non-gross scored items only; never a decision row",
                        "n": len(nongross), "cer": _mean(r["cer"] for r in nongross),
                        "wer": _mean(r["wer"] for r in nongross)},
        "definition": f"{d['name']}/{d['version']}",
    }


def report(rows: list, subgroup: str | None = "subgroup", d: dict | None = None) -> list:
    """Per-language rows, per language x subgroup rows and one pooled row (pure). The pooled row is labelled and
    never replaces the per-language rows."""
    by: dict = {}
    for r in rows:
        by.setdefault(str(r.get("lang")), []).append(r)
    out = []
    for lang in sorted(by):
        out.append(group_row(by[lang], lang, "language", d))
        if subgroup:
            sub: dict = {}
            for r in by[lang]:
                if r.get(subgroup) is not None:
                    sub.setdefault(str(r[subgroup]), []).append(r)
            for s in sorted(sub):
                out.append(group_row(sub[s], f"{lang}|{s}", "subgroup", d))
    if len(by) > 1:
        out.append(group_row(rows, "pooled", "pooled (does not replace the language rows)", d))
    return out


def _pairs(cand: list, base: list, value, d: dict | None = None) -> list:
    """[(unit, cand value, base value)] over the items both systems attempted (pure)."""
    b = {r["item"]: r for r in base}
    missing = sorted(r["item"] for r in cand if r["item"] not in b)
    if missing:
        raise ValueError(f"items attempted by the candidate only: {missing[:3]}")
    return [(r.get("unit", r["item"]), value(r, d), value(b[r["item"]], d)) for r in cand]


def _gross01(r, d):
    s = state(r, d)
    return None if s in ("abstained", "error") else int(s == "gross")


def mde80(sd: float | None, n: int, alpha: float = 0.05) -> float | None:
    """Smallest true mean change a two-sided t test over ``n`` units with this sd FAILs with 80 % power (pure)."""
    if sd is None or n < 2:
        return None
    return round((paired.t_quantile(1 - alpha / 2, n - 1) + 0.8416) * sd / math.sqrt(n), 4)


def sign_test_min_discordant(alpha: float = 0.05) -> int:
    """Fewest worse-only discordant units with which the exact two-sided sign test can reject (pure)."""
    k = 1
    while 2 * 0.5 ** k >= alpha:
        k += 1
    return k


def compare(cand: list, base: list, margin: float = 0.03, alpha: float = 0.05, method: str = "t",
            min_units: int = 20, d: dict | None = None, **kw) -> dict:
    """Paired rows for one group (pure): ``mean`` (capped unconditional CER, the declared margin) and ``gross`` (binary,
    exact sign test over units, no margin: it FAILs only on a significant increase)."""
    d = d or DEFINITION
    pm = _pairs(cand, base, lambda r, dd: scored_value(r, "cer", (dd or DEFINITION)["cer_cap"], dd), d)
    mean = paired.compare(pm, "numeric", margin=margin, alpha=alpha, min_units=min_units, min_items=min_units,
                          interval=method, **kw)
    per, _, _ = paired.unit_differences(pm)
    vals = list(per.values())
    sd = None
    if len(vals) > 1:
        m = sum(vals) / len(vals)
        sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1))
    mean["mde80"] = mde80(sd, len(vals), alpha)
    gross = paired.compare(_pairs(cand, base, _gross01, d), "binary", margin=None, alpha=alpha,
                           min_units=min_units, min_items=min_units)
    gross["min_discordant_for_fail"] = sign_test_min_discordant(alpha)
    gross["rate_candidate"] = _rate(sum(_gross01(r, d) or 0 for r in cand), sum(_gross01(r, d) is not None
                                                                                  for r in cand))
    b = {r["item"]: r for r in base}
    gross["rate_baseline"] = _rate(sum(_gross01(b[r["item"]], d) or 0 for r in cand),
                                   sum(_gross01(b[r["item"]], d) is not None for r in cand))
    return {"mean": mean, "gross": gross, "method": method, "margin": margin, "definition_sha256":
            definition_sha256(d)}


def language_status(c: dict, calibrated: bool = True, min_units: int = 20, max_mde: float | None = None,
                    warn_point: bool | float = False, gross_warn_net: int | None = None,
                    confirmatory: bool = False) -> dict:
    """Decision of one language from ``compare`` output (pure).

    FAIL         confirmed: >= ``min_units`` sentences, calibrated evaluator, and the mean row FAILs (interval above
                 the margin) or the gross row FAILs (significant increase);
    INVESTIGATE  the same FAIL evidence below ``min_units`` or without calibration, or a warning: the mean change is
                 above the margin (``warn_point``; a number k warns above k x margin) or the candidate has
                 >= ``gross_warn_net`` more gross-failure sentences than the baseline;
    PASS         the mean row PASSes with >= ``min_units`` sentences, a calibrated evaluator, MDE80 <= ``max_mde``
                 (when declared) and no warning;
    INCONCLUSIVE otherwise (not established; never a defect).
    Defaults: no point-estimate or gross-count warnings. Simulated on real per-sentence CER (P4 gross-failure study):
    warnings at 1 x margin / net 2 sent 68-84 % of null 21-language evaluations to INVESTIGATE; at 2 x margin (no
    gross-count warning) 11-30 %, catching more localised degradations: an owner-chosen watch, not a default.

    ``confirmatory`` (default False): the rules above give confirmed FAIL / PASS only when the interval methods are
    calibrated for the rows. None is as of 2026-11-27 (owner decision: no statistical HOLD / STOP or confirmatory PASS
    from uncalibrated intervals), so by default FAIL becomes INVESTIGATE (non-blocking, "FAIL evidence, not
    confirmed") and PASS becomes NOT_CALIBRATED; ``would_be`` keeps the confirmatory verdict as information. The
    owner tolerance screening is ``stit.tolerance.screen``."""
    m, g = c["mean"], c["gross"]
    units = m.get("units", 0)
    eligible = units >= min_units
    powered = max_mde is None or (m.get("mde80") is not None and m["mde80"] <= max_mde)
    fail_ev = [k for k, r in (("mean", m), ("gross", g)) if r.get("verdict") == FAIL]
    warns = []
    k = 1.0 if warn_point is True else float(warn_point or 0)
    if warn_point and m.get("mean_change") is not None and m["mean_change"] > k * c["margin"]:
        warns.append(f"mean change {m['mean_change']} above {k:g} x the margin {c['margin']}")
    if gross_warn_net is not None and g.get("units_worse", 0) - g.get("units_better", 0) >= gross_warn_net:
        warns.append(f"{g['units_worse']} sentences more often gross vs {g['units_better']} less often")
    why = []
    if fail_ev and eligible and calibrated:
        v = FAIL
        why.append("confirmed FAIL on " + " and ".join(fail_ev))
    elif fail_ev or warns:
        v = INVESTIGATE
        if fail_ev:
            why.append(f"FAIL evidence on {' and '.join(fail_ev)} but " + ", ".join(
                x for x, bad in ((f"{units} sentences < {min_units}", not eligible),
                                 ("evaluator not calibrated", not calibrated)) if bad))
        why += warns
    elif m.get("verdict") == PASS and eligible and calibrated and powered:
        v = PASS
        why.append(m["reason"])
    else:
        v = INCONCLUSIVE
        why.append(m.get("reason") or "no mean row")
        if not eligible:
            why.append(f"{units} sentences < {min_units}: not eligible for a confirmatory PASS")
        if not calibrated:
            why.append("evaluator not calibrated")
        if not powered:
            why.append(f"MDE80 {m.get('mde80')} > {max_mde}: underpowered")
    would = v
    if not confirmatory and v == FAIL:
        v = INVESTIGATE
        why.append("not confirmed: the interval methods are not calibrated (confirmatory=False)")
    elif not confirmatory and v == PASS:
        v = NOT_CALIBRATED
        why.append("PASS evidence only: the interval methods are not calibrated (confirmatory=False)")
    return {"verdict": v, "would_be": would, "reason": "; ".join(why), "units": units, "eligible": eligible,
            "calibrated": calibrated, "confirmatory": confirmatory}


def decide(per_lang: dict, pooled: dict | None = None, calibrated: dict | None = None, **kw) -> dict:
    """Overall verdict from per-language ``compare`` outputs (pure). Without ``confirmatory=True`` (the default, see
    ``language_status``): INVESTIGATE when any language or the pooled row has FAIL evidence or a warning, else
    NOT_CALIBRATED; never FAIL or PASS. With it: FAIL if any language is a confirmed FAIL;
    otherwise INVESTIGATE if any language is; otherwise PASS only if the pooled mean row PASSes (when given) and no
    language FAILs or INVESTIGATEs; otherwise INCONCLUSIVE. Every language row is returned; the pooled row is an
    extra line, never a replacement."""
    calibrated = calibrated or {}
    conf = kw.get("confirmatory", False)
    rows = {lg: language_status(c, calibrated.get(lg, True), **kw) for lg, c in sorted(per_lang.items())}
    fails = [lg for lg, r in rows.items() if r["verdict"] == FAIL]
    inv = [lg for lg, r in rows.items() if r["verdict"] == INVESTIGATE]
    pv = pooled["mean"]["verdict"] if pooled else None
    pooled_ev = pooled is not None and pv == FAIL and pooled["mean"].get("units", 0) >= kw.get("min_units", 20)
    pooled_fail = pooled_ev and conf
    if not conf:                                                # no confirmatory verdict from uncalibrated intervals
        if inv or pooled_ev:
            v, why = INVESTIGATE, "; ".join(x for x in ("FAIL evidence or warnings (not confirmed): " + ", ".join(inv)
                                                        if inv else "", "pooled mean row FAIL evidence (not "
                                                        "confirmed)" if pooled_ev else "") if x)
        else:
            v, why = NOT_CALIBRATED, "no confirmatory verdict: the interval methods are not calibrated"
    elif fails or pooled_fail:
        v, why = FAIL, "; ".join(x for x in ("confirmed per-language FAIL: " + ", ".join(fails) if fails else "",
                                             "pooled mean row FAILs" if pooled_fail else "") if x)
    elif inv:
        v, why = INVESTIGATE, "per-language warnings: " + ", ".join(inv)
    elif pooled is None or pv == PASS:
        ok = [lg for lg, r in rows.items() if r["verdict"] == PASS]
        v, why = (PASS, f"pooled PASS, {len(ok)} of {len(rows)} languages PASS, none FAILs or warns") \
            if pooled is not None else (INCONCLUSIVE, "no pooled row")
    else:
        v, why = INCONCLUSIVE, f"pooled mean row {pv}"
    return {"verdict": v, "reason": why, "languages": rows,
            "not_established": [lg for lg, r in rows.items() if r["verdict"] == INCONCLUSIVE],
            "pooled": None if pooled is None else {"verdict": pv, "interval95": pooled["mean"].get("interval95")}}
