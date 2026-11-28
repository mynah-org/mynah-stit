"""Owner engineering tolerances for content rows and non-blocking priority warnings (stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md, "Engineering tolerances"). ``screen`` compares a candidate with a
baseline on the rows of ``stit.gross`` (unconditional CER capped at 1 and the frozen ``gross_content_failure`` rate;
gross failures stay in the CER denominator) against a named, versioned tolerance profile, per language and as an
unweighted macro over languages. It NEVER returns PASS, FAIL, HOLD or STOP:

    PRIORITY_WARNING  a point change above ``warning_multiple`` x the tolerance (per language or macro, CER or gross
                      rate): look at this first. Non-blocking (suite level WARNING).
    INVESTIGATE       no priority warning, but an interval lies wholly above a tolerance, or the exact sign test shows
                      more sentences gross: FAIL evidence from an uncalibrated row, not a confirmed failure.
                      Non-blocking (suite level WARNING).
    NOT_CALIBRATED    otherwise, including an interval wholly below the tolerance (PASS evidence, never a PASS).
    NOT_MEASURED      no sentence measured in both systems (the evaluator produced nothing): a measurement defect,
                      which blocks like before.

Every row keeps the interval and the verdict it would give (``would_be``: PASS-evidence / FAIL-evidence /
INCONCLUSIVE). A language is ``established: False`` (NOT ESTABLISHED) below ``min_units`` sentences or when listed
in ``not_established`` with a reason (default ``POWER_NOT_ESTABLISHED``, simulated on the current evaluation sets).
Power comes from a power study, never from the comparison itself: the row's MDE80 is information only (a real
regression inflates the observed spread it is computed from). CER >= .5 (``gross_content_failure`` v1) is an
operational ASR-based definition: a gross row is never reported as a confirmed acoustic failure.

Profiles: ``PROFILE`` (v1) is the default. ``PROFILE_V2`` is a CANDIDATE (not the default, pending owner review):
the same tolerances and CER rows, plus a gross-rate warning rule that needs the 2 x point change AND at least three
net additional gross items clustered by text (``gross_net``). A suppressed warning never removes information: the row
keeps ``change``, ``interval95``, ``would_be``, ``point_warning`` (the 2 x point rule alone), ``net_gross`` and
``warning_suppressed`` (why), and the screen lists ``suppressed_warnings``. Select with ``profile=PROFILE_V2`` or
``profile="content_engineering_tolerance/2"``. Gross failures stay in the CER / WER denominators under every profile.

Row classes (docs/research/evaluation-slice.md, "Three classes of rows"): this module produces ENGINEERING TOLERANCE
warnings and uncalibrated STATISTICAL information; the only blocking outcome (NOT_MEASURED) is a DETERMINISTIC
measurement contract (no sentence measured in both systems).

The four questions behind a tolerance are kept apart (E1): margin selection (``PROFILE``, an owner choice),
measurement uncertainty (the interval and its ``interval_status``), training variability (an A/A floor, ``sd_floor``,
optional, measured separately) and statistical power (``mde80``, ``established``). None of them is derived from another
here.
"""
from __future__ import annotations

import hashlib
import json
import math

from . import gross, paired

PRIORITY_WARNING, INVESTIGATE, NOT_CALIBRATED, NOT_MEASURED, INCONCLUSIVE = (
    "PRIORITY_WARNING", "INVESTIGATE", "NOT_CALIBRATED", "NOT_MEASURED", "INCONCLUSIVE")

PROFILE = {
    "name": "content_engineering_tolerance",
    "version": 1,
    "status": "engineering_tolerance, not calibrated",
    "source": "owner-proposed provisional engineering margins for investigation, 2026-11-27",
    "tolerances": {
        "cer": {"macro": 0.01, "language": 0.03,
                "metric": "paired change of the unconditional CER (every attempted item, gross failures included, "
                          "missing / failed audio scored 1), capped at 1, sentence units"},
        "gross_rate": {"macro": 0.01, "language": 0.03,
                       "metric": "paired absolute change of the gross_content_failure/1 rate over attempted items "
                                 "with a model result (missing / failed audio are not gross), sentence units"},
    },
    "macro": "unweighted mean over languages of the per-language change",
    "warning_multiple": 2.0,
    "warning_role": "non-blocking priority for investigation; never HOLD / STOP / FAIL / PASS",
    "gross_definition_sha256": gross.DEFINITION_SHA256,
    "is_not": ["a calibrated statistical threshold",
               "a confirmed acoustic failure (gross = CER >= .5 by the recogniser: an operational ASR-based "
               "definition)",
               "an empirically established universal threshold (E1: the .03 per-language tolerance is an engineering "
               "tolerance pending further validation)"],
    "set_at": "2026-11-27",
}


def profile_sha256(p: dict | None = None) -> str:
    """sha256 of the canonical JSON of a profile (pure)."""
    return hashlib.sha256(json.dumps(p or PROFILE, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


# checked by tests/test_tolerance.py: a change of PROFILE is a new version, never an edit
PROFILE_SHA256 = "f1b34f4986048968d0090227995558e5d9b0fd2ae736d204f8f5a740ba7fd42e"

# CANDIDATE, not the default (owner review pending): v1 plus a minimum clustered net count for the gross-rate
# priority warnings. Tolerances, warning multiple and the gross definition are those of v1; CER rows are unchanged.
PROFILE_V2 = {
    "name": "content_engineering_tolerance",
    "version": 2,
    "status": "candidate engineering_tolerance, not calibrated; not the default (pending owner review)",
    "source": "v1 (owner-proposed provisional engineering margins, 2026-11-27) + a minimum net count for gross "
              "warnings, evaluated against v1 in a frozen simulation (2026-11-27)",
    "tolerances": json.loads(json.dumps(PROFILE["tolerances"])),
    "macro": PROFILE["macro"],
    "warning_multiple": 2.0,
    "gross_warning": {
        "min_net_clustered": 3,
        "net_clustered": "number of text clusters with more gross_content_failure items in the candidate than in "
                         "the baseline minus the number with fewer, over item pairs with a model result in both "
                         "systems; a cluster is the row's text_cluster when every row has one (e.g. the source "
                         "sentence of a translation set), else its unit (a sentence within a language: its seeds and "
                         "voices are items of one cluster); per language: the clusters of that language; macro: all",
        "rule": "a gross-rate priority warning (per language or macro) needs the point change above "
                "warning_multiple x the tolerance AND net_clustered >= min_net_clustered; otherwise the warning is "
                "suppressed and the row keeps its change, interval, would_be, point_warning and net counts",
    },
    "warning_role": PROFILE["warning_role"],
    "gross_definition_sha256": gross.DEFINITION_SHA256,
    "is_not": PROFILE["is_not"] + ["the default profile (v1 stays the default until the owner reviews v2)"],
    "set_at": "2026-11-27",
}
# tests pin it. 0.1.0 re-pinned it (was bc696767...dddb6 in pre-release research builds): the `source` text changed
# before any release use; the rule, tolerances and every other field are unchanged
PROFILE_V2_SHA256 = "d58c0e424e56e6614c6079c5e70cd665f21b1e175caa7b45e134c108cb19be0d"
PROFILES = {(PROFILE["name"], 1): PROFILE, (PROFILE_V2["name"], 2): PROFILE_V2}


def get_profile(ref) -> dict:
    """A profile dict from a dict (returned as is), a "name/version" string or a (name, version) pair (pure)."""
    if isinstance(ref, dict):
        return ref
    if isinstance(ref, str):
        name, _, ver = ref.partition("/")
        ref = (name, int(ver) if ver.isdigit() else ver)
    try:
        return PROFILES[tuple(ref)]
    except (KeyError, TypeError):
        raise ValueError(f"unknown tolerance profile {ref}") from None


def gross_net(cand: list, base: list, d: dict | None = None) -> dict:
    """Net count of additional gross_content_failure items, raw and clustered by text (pure).

    Over item pairs with a model result in both systems (``gross._gross01`` not None): ``net_items`` = candidate gross
    items - baseline gross items (raw, descriptive); per cluster (``text_cluster`` of the rows when every row has
    one, else ``unit``) the summed item difference; ``net_clustered`` = clusters with a positive sum - clusters with a
    negative sum. With cluster = unit this equals the sign test's units_worse - units_better."""
    d = d or gross.DEFINITION
    b = {r["item"]: r for r in base}
    key = "text_cluster" if cand and all(r.get("text_cluster") is not None for r in cand) else "unit"
    per: dict = {}
    nc = nb = 0
    for r in cand:
        rb = b.get(r["item"])
        if rb is None:
            continue
        gc, gb = gross._gross01(r, d), gross._gross01(rb, d)
        if gc is None or gb is None:
            continue
        nc, nb = nc + gc, nb + gb
        cl = str(r.get(key, r["item"]))
        per[cl] = per.get(cl, 0) + gc - gb
    worse, better = sum(v > 0 for v in per.values()), sum(v < 0 for v in per.values())
    return {"items_candidate": nc, "items_baseline": nb, "net_items": nc - nb, "clusters": len(per),
            "clusters_worse": worse, "clusters_better": better, "net_clustered": worse - better, "cluster_key": key}


def _gate_gross_warning(row: dict, net: dict, p: dict) -> None:
    """Apply the profile's gross-warning count rule to one gross-rate row in place (pure). The raw point rule stays
    in ``point_warning`` and the net counts are always reported, whether or not the warning is suppressed."""
    row["point_warning"] = row["priority_warning"]
    row["net_gross"] = net
    row["warning_suppressed"] = None
    gmin = (p.get("gross_warning") or {}).get("min_net_clustered")
    if gmin is not None and row["priority_warning"] and net["net_clustered"] < gmin:
        row["priority_warning"] = False
        row["warning_suppressed"] = (f"point change {row['change']} > {row['warn_above']} but net clustered gross "
                                     f"count {net['net_clustered']} < {gmin} ({p['name']}/{p['version']})")

# statistical power, kept apart from the margins: languages whose current evaluation sets cannot see the warning
# level (SIMULATED on real per-sentence CER, P4 gross-failure study, 2026-11-27); a suite can replace the list
POWER_NOT_ESTABLISHED = {
    "hi": "12 sentences: below the 20-sentence minimum; overall PASS up to .54 with +.10 CER in hi (close pairs)",
    "rw": "24 sentences: 19-31 % power to show +.10 CER in its own row",
    "am": "24 sentences: cannot show +.10 CER at the measured noise",
}

WOULD = {"PASS": "PASS-evidence", "FAIL": "FAIL-evidence"}


def _row(r: dict, tol: float, k: float) -> dict:
    """One information row from a ``stit.paired`` result (pure)."""
    ch = r.get("mean_change")
    return {"change": ch, "interval95": r.get("interval95"), "tolerance": tol, "warn_above": round(k * tol, 6),
            "would_be": WOULD.get(r.get("verdict"), r.get("verdict")), "priority_warning": ch is not None
            and ch > k * tol, "interval_status": "NOT_CALIBRATED", "units": r.get("units", 0),
            "unknown_excess": r.get("unknown_excess"), "reason": r.get("reason")}


def _unit_stats(vals: list, floor: float | None):
    n = len(vals)
    if n < 2:
        return None
    m = sum(vals) / n
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1))
    return n, m, max(sd, floor or 0.0)


def macro_row(per_unit: dict, tol: float, k: float, excess: dict | None = None, floors: dict | None = None,
              min_units: int = 20) -> dict:
    """Unweighted macro over languages (pure): mean of the per-language mean changes, standard error
    sqrt(sum s_l^2 / n_l) / L (languages independent), t quantile with Welch-Satterthwaite df. ``per_unit``:
    {lang: [per-sentence differences]}; ``floors``: optional per-language unit sd floors; ``excess``: per-language
    unknown excess share (its mean bounds what unequal abstention can hide, as in ``stit.paired``)."""
    st = {lg: _unit_stats(v, (floors or {}).get(lg)) for lg, v in per_unit.items()}
    used = {lg: s for lg, s in st.items() if s is not None}
    out = {"languages": sorted(used), "languages_without_interval": sorted(lg for lg, s in st.items() if s is None),
           "tolerance": tol, "warn_above": round(k * tol, 6), "interval_status": "NOT_CALIBRATED"}
    if not used:
        return dict(out, change=None, interval95=None, would_be=NOT_MEASURED, priority_warning=False,
                    reason="no language with two measured sentences")
    L = len(used)
    m = sum(s[1] for s in used.values()) / L
    a = {lg: s[2] ** 2 / s[0] for lg, s in used.items()}
    se = math.sqrt(sum(a.values())) / L
    den = sum(a[lg] ** 2 / (used[lg][0] - 1) for lg in used)
    df = max(1, int((sum(a.values()) ** 2 / den) if den > 0 else sum(s[0] - 1 for s in used.values())))
    h = paired.t_quantile(0.975, max(df, 3)) * se
    lo, hi = round(m - h, 6), round(m + h, 6)
    ex = sum((excess or {}).get(lg) or 0.0 for lg in used) / L
    enough = all(s[0] >= min_units for s in used.values())
    if lo > tol:
        would, why = "FAIL-evidence", f"the whole macro interval is above the tolerance {tol}"
    elif hi <= tol and hi + ex > tol:
        would, why = INCONCLUSIVE, f"unequal abstention ({ex:.1%} mean excess) could hide a worsening"
    elif hi <= tol and enough:
        would, why = "PASS-evidence", f"the whole macro interval is under the tolerance {tol}"
    elif hi <= tol:
        would, why = INCONCLUSIVE, f"macro interval under the tolerance but a language has < {min_units} sentences"
    else:
        would, why = INCONCLUSIVE, f"the macro interval {[lo, hi]} straddles the tolerance {tol}"
    return dict(out, change=round(m, 6), interval95=[lo, hi], df=df, would_be=would, priority_warning=m > k * tol,
                unknown_excess=round(ex, 6), reason=why)


def _per_unit(cand: list, base: list, value, d: dict) -> tuple:
    pairs = gross._pairs(cand, base, value, d)
    per, _, _ = paired.unit_differences(pairs)
    return list(per.values()), pairs


def _cer_value(r, d):
    return gross.scored_value(r, "cer", (d or gross.DEFINITION)["cer_cap"], d)


def screen(cand: list, base: list, profile: dict | None = None, method: str = "t", sd_floor: dict | None = None,
           min_units: int = 20, calibrated: dict | None = None, not_established: dict | None = None,
           d: dict | None = None) -> dict:
    """Per-language and macro tolerance screening of item rows (``stit.gross`` format) (pure). See the module
    docstring for the statuses; never PASS / FAIL / HOLD. ``sd_floor`` {lang: unit sd} turns on ``t_floor`` for a
    language when ``method`` is "t_floor" (training-variability floor from an A/A replay; else plain t)."""
    p = get_profile(profile) if profile is not None else PROFILE
    d = d or gross.DEFINITION
    if p.get("gross_definition_sha256") != gross.definition_sha256(d):
        raise ValueError("the tolerance profile names another gross_content_failure definition")
    k = float(p["warning_multiple"])
    tc, tg = p["tolerances"]["cer"], p["tolerances"]["gross_rate"]
    ne = POWER_NOT_ESTABLISHED if not_established is None else not_established
    calibrated = calibrated or {}
    langs = sorted({str(r.get("lang")) for r in cand})
    rows, units_c, units_g, ex_c, ex_g, floors = {}, {}, {}, {}, {}, {}
    for lg in langs:
        cl = [r for r in cand if str(r.get("lang")) == lg]
        bl = [r for r in base if str(r.get("lang")) == lg]
        floor = (sd_floor or {}).get(lg) if method == "t_floor" else None
        mth = "t_floor" if floor is not None else ("t" if method == "t_floor" else method)
        kw = {"sd_floor": floor} if floor is not None else {}
        c = gross.compare(cl, bl, margin=tc["language"], method=mth, min_units=min_units, d=d, **kw)
        vg, pg = _per_unit(cl, bl, gross._gross01, d)
        # rate difference; rule of three when nothing changed. The A/A floor is a CER sd: never applied to the rate
        gr = paired.compare(pg, "binary", margin=tg["language"], min_units=min_units, min_items=min_units,
                            interval="t" if mth == "t_floor" else mth)
        vc, _ = _per_unit(cl, bl, _cer_value, d)
        units_c[lg], units_g[lg] = vc, vg
        ex_c[lg], ex_g[lg] = c["mean"].get("unknown_excess"), gr.get("unknown_excess")
        if floor is not None:
            floors[lg] = floor
        rc, rg = _row(c["mean"], tc["language"], k), _row(gr, tg["language"], k)
        _gate_gross_warning(rg, gross_net(cl, bl, d), p)
        rg["rate_candidate"], rg["rate_baseline"] = c["gross"]["rate_candidate"], c["gross"]["rate_baseline"]
        sign = c["gross"]
        rg["sign_test"] = {"units_worse": sign.get("units_worse"), "units_better": sign.get("units_better"),
                           "p": sign.get("p_sign"), "would_be": WOULD.get(sign.get("verdict"), sign.get("verdict")),
                           "note": "exact test of 'no change', not of the tolerance"}
        units = c["mean"].get("units", 0)
        why_ne = []
        if units < min_units:
            why_ne.append(f"{units} sentences < {min_units}")
        mde = c["mean"].get("mde80")      # information: from the observed spread, which a real change inflates
        if lg in ne:
            why_ne.append(ne[lg])
        warns = [f"{nm} change {r['change']} > {r['warn_above']} ({k:g} x tolerance {r['tolerance']})"
                 for nm, r in (("CER", rc), ("gross rate", rg)) if r["priority_warning"]]
        fail_ev = [nm for nm, r in (("CER", rc), ("gross rate", rg)) if r["would_be"] == "FAIL-evidence"]
        if sign.get("verdict") == "FAIL":
            fail_ev.append("gross sign test")
        if units == 0:
            st, why = NOT_MEASURED, "no sentence measured in both systems"
        elif warns:
            st, why = PRIORITY_WARNING, "; ".join(warns)
        elif fail_ev:
            st, why = INVESTIGATE, "FAIL evidence (uncalibrated, not confirmed) on " + ", ".join(fail_ev)
        else:
            st, why = NOT_CALIBRATED, f"CER {rc['would_be']}, gross rate {rg['would_be']} (information only)"
        if rg["warning_suppressed"]:
            why += "; gross-rate warning suppressed: " + rg["warning_suppressed"]
        if calibrated.get(lg, True) is False:
            why += "; evaluator not calibrated for this language"
        rows[lg] = {"status": st, "reason": why, "units": units, "mde80": mde, "established": not why_ne,
                    "not_established": "; ".join(why_ne) or None, "evaluator_calibrated": calibrated.get(lg, True),
                    "cer": rc, "gross_rate": rg, "interval_method": mth,
                    "gross_interval_method": "t" if mth == "t_floor" else mth}
    mc = macro_row(units_c, tc["macro"], k, ex_c, floors, min_units)
    mg = macro_row(units_g, tg["macro"], k, ex_g, None, min_units)          # CER floors do not apply to the rate
    _gate_gross_warning(mg, gross_net(cand, base, d), p)
    suppressed = [lg for lg, r in rows.items() if r["gross_rate"]["warning_suppressed"]] + (
        ["macro"] if mg["warning_suppressed"] else [])
    macro_warn = [f"macro {nm} change {r['change']} > {r['warn_above']}" for nm, r in (("CER", mc), ("gross rate", mg))
                  if r["priority_warning"]]
    macro_fail = [f"macro {nm}" for nm, r in (("CER", mc), ("gross rate", mg)) if r["would_be"] == "FAIL-evidence"]
    pw = [lg for lg, r in rows.items() if r["status"] == PRIORITY_WARNING]
    inv = [lg for lg, r in rows.items() if r["status"] == INVESTIGATE]
    nm_ = [lg for lg, r in rows.items() if r["status"] == NOT_MEASURED]
    if nm_:
        st, why = NOT_MEASURED, "no paired measurement in: " + ", ".join(nm_)
    elif pw or macro_warn:
        st, why = PRIORITY_WARNING, "; ".join(x for x in ("priority warnings: " + ", ".join(pw) if pw else "",
                                                          "; ".join(macro_warn)) if x)
    elif inv or macro_fail:
        st, why = INVESTIGATE, "; ".join(x for x in ("uncalibrated FAIL evidence: " + ", ".join(inv) if inv else "",
                                                     ", ".join(macro_fail)) if x)
    else:
        st, why = NOT_CALIBRATED, "no priority warning; no confirmatory verdict from uncalibrated intervals"
    return {"status": st, "reason": why, "languages": rows, "macro": {"cer": mc, "gross_rate": mg},
            "priority_warnings": pw + (["macro"] if macro_warn else []), "suppressed_warnings": suppressed,
            "not_established": sorted(lg for lg, r in rows.items() if not r["established"]),
            "profile": f"{p['name']}/{p['version']}", "profile_status": p["status"], "profile_sha256":
            profile_sha256(p), "definition_sha256": gross.definition_sha256(d),
            "note": "information and non-blocking warnings only: no PASS, FAIL, HOLD or STOP from uncalibrated "
                    "intervals; gross = CER >= .5 by the recogniser, not a confirmed acoustic failure"}
