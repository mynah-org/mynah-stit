"""Baseline-vs-candidate regression gates for generated audio (EXPERIMENTAL; stdlib + the suite engine).

Input: a generation manifest (``stit.genaudio``), observations (audio-only measures computed here, recogniser-based
content measures from ``stit.recognition``, anything else from external runners) and a gate spec in the
``stit.suite/0`` format. Every gate is one suite test; ``stit.suite.run_test`` keeps the denominators (attempted,
measured, abstained, error, missing, with matched keys = item + seed and units = items) and the calibration lookup;
this module turns each row into one of five outcomes, with its reason:

    PASS          the gate's evidence meets its threshold (and, against a baseline, the paired interval is under the
                  non-inferiority margin)
    WARN          above the warning threshold, or above the failure threshold with an interval that still includes it
    FAIL          the threshold is exceeded beyond the interval (or deterministically, for integrity gates); against a
                  baseline, a worsening beyond the margin is demonstrated by the paired interval
    INCONCLUSIVE  the evidence cannot decide: too few items, abstentions or runner errors over the limit, an interval
                  that straddles the threshold or margin, a calibration cell that was never tested
    UNSUPPORTED   the evaluator has no calibration cell for this language / condition, or its cell was rejected (it
                  was shown not to measure this on real speech): no statement about the model is possible

Sections are kept apart: ``integrity`` (hard, deterministic: a missing or unreadable generated file is FAIL and is
never weighed statistically), ``preconditions`` (voice prompts), ``generation`` (audio-only measures), ``content``
(recogniser-based, calibration required), ``speaker`` and ``preservation`` (normal sentences, existing languages).

A gate with a baseline has two parts, kept in ``outcome_parts``: the ABSOLUTE part (the candidate's own rate against
the release thresholds ``max_rate`` / ``warn_rate``) and the PAIRED part (the change against the baseline on matched
keys). The row's outcome is the worse of the two: a candidate better than its baseline can still fail a release
threshold. ``"absolute": false`` in a gate keeps only the paired part.

Statistics. Absolute rates carry an exact Clopper-Pearson 95 % interval. Paired comparisons use ``stit.paired``
(per-unit mean differences, t interval, rule of three, minimum evidence, the abstention-excess guard). The paired
interval method itself is NOT CALIBRATED on real checkpoint pairs (measured 6-8 % false FAIL at the margin against
2.5 % nominal, docs/capabilities.md): every paired row says so, unless the gate declares
``compare.calibrated_by``. An EFFECT gate (``"expect": "improvement"``, e.g. acquisition of a sound) must
declare ``needs``; without a usable cell its outcome is UNSUPPORTED with ``conclusion: refused``: a "no effect"
reading from an absent or below-bar evaluator is never produced. ``--exploratory`` reports every outcome and promotes
nothing (verdict INFO, exit 0).
"""
from __future__ import annotations

from . import __version__
from . import calibration as C
from . import suite as S
from .stats import clopper_pearson
from .verdict import FAIL, NOT_MEASURED, PASS, WARNING

OUT_PASS, OUT_WARN, OUT_FAIL, INCONCLUSIVE, UNSUPPORTED = "PASS", "WARN", "FAIL", "INCONCLUSIVE", "UNSUPPORTED"
ORDER = {OUT_PASS: 0, OUT_WARN: 1, UNSUPPORTED: 2, INCONCLUSIVE: 3, OUT_FAIL: 4}
TO_LEVEL = {OUT_PASS: PASS, OUT_WARN: WARNING, OUT_FAIL: FAIL, INCONCLUSIVE: NOT_MEASURED, UNSUPPORTED: NOT_MEASURED}
SECTIONS = ("integrity", "preconditions", "generation", "content", "content_asr", "speaker", "preservation",
            "eos", "adaptation")
PAIRED_NOTE = ("paired interval method not calibrated on real checkpoint pairs (6-8 % false FAIL at the margin vs "
               "2.5 % nominal); declare compare.calibrated_by to cite a calibration study")

# Backbone adaptation (a LoRA / adapter on a frozen multilingual backbone, or any change to backbone weights): the
# dimensions a readout must measure before it can PASS. Voice similarity and frame-cap rate alone are not enough: an
# adaptation readout that reported only those missed a paired per-language content loss on the other languages
# (case:adapter-readout-without-preservation). A gate names its dimension with "dimension" in the spec; the default
# gates below carry one by id.
ADAPTATION_DIMENSIONS = {
    "content_preservation": "paired per-language content preservation (phone error / gross content) of the existing "
                            "languages against the immutable baseline",
    "contrast_preservation": "preservation of the phonetic contrasts of the existing languages (a calibrated contrast "
                             "probe or recogniser cell; spec gates with \"dimension\": \"contrast_preservation\")",
    "completeness": "the requested content is complete (missing content / missing tail)",
    "prompt_leakage": "the voice prompt's content does not leak into the output",
    "speaker_similarity": "speaker similarity to the voice prompt",
    "eos_calibration": "stopping after the adaptation, paired against the baseline on the same items: empty outputs, "
                       "stop before the last reference phone, frame cap and long trailing silence, with a mandatory "
                       "SHORT-utterance stratum (items of at most N requested phones)",
}
# Post-adaptation EOS calibration (case:post-adaptation-eos-short-utterances). A trainer that keeps the EOS head frozen
# still moves the states the head reads; the failure found was a stop at frame 1-2 (an empty output) on short items
# only, invisible in per-language pooled rates and in a bounded phone error. Every measure must be read on the short
# stratum, paired against the immutable baseline; a missing stratum or measure leaves the dimension NOT MEASURED.
EOS_MEASURES = ("empty", "last_phone_missing", "cap_hit", "long_trail")
SHORT_PHONES = 16
STRATUM_FIELD = "length"
DEFAULT_DIMENSION = {"preservation.existing_languages": "content_preservation",
                     "preservation.sentences": "content_preservation", "content.missing": "completeness",
                     "asr.missing_tail": "completeness", "content.prompt_leak": "prompt_leakage",
                     "asr.prompt_leak": "prompt_leakage", "speaker.preservation": "speaker_similarity"}
ADAPTATION_KINDS = ("backbone", "table", "none")
EXPLORATORY_NOTE = ("EXPLORATORY: the evaluator has no usable calibration cell for this language, so it is outside "
                    "the calibrated set and never decides a backbone-adaptation readout")


def dimension(t: dict) -> str | None:
    """The adaptation dimension a gate measures (pure)."""
    return t.get("dimension") or DEFAULT_DIMENSION.get(t["id"])


def eos_gates(short_phones: int = SHORT_PHONES, content_langs: list | None = None) -> list:
    """The default gates of the ``eos_calibration`` dimension (pure): one per measure of ``EOS_MEASURES``, by length
    stratum (``short`` = at most ``short_phones`` requested phones, ``long`` = more), PAIRED only (no absolute
    release threshold: the release thresholds stay in the generation section). Margins are engineering defaults, not
    calibrated harm thresholds: with no changed unit the paired bound is the rule of three, so a 0.02 margin needs
    150 independent short items to PASS (fewer give INCONCLUSIVE ``low_power`` with the items needed). The
    content-end measure needs a recogniser with a clean false-positive cell; ``content_langs`` restricts it to the
    recogniser's calibrated languages (a pooled row needs a cell for every language in it)."""
    def cmp(m):
        return {"margin": m, "alpha": 0.05, "min_units": 10, "min_items": 20}
    common = dict(by=STRATUM_FIELD, dimension="eos_calibration", absolute=False, min_n=10,
                  short_phones=short_phones)
    lp = dict(common, needs=["clean_fp"], abstain_as="unknown", max_abstain=1.0, compare=cmp(0.02))
    if content_langs:
        lp["langs"] = list(content_langs)
    return [_t("eos.empty", "eos", "empty", "genaudio", **dict(common, compare=cmp(0.02))),
            _t("eos.last_phone_missing", "eos", "last_phone_missing", "phone_content", **lp),
            _t("eos.cap_hit", "eos", "cap_hit", "genaudio",
               **dict(common, abstain_as="unknown", max_abstain=1.0, compare=cmp(0.02))),
            _t("eos.long_trail", "eos", "long_trail", "genaudio",
               **dict(common, abstain_as="unknown", max_abstain=1.0, compare=cmp(0.05)))]


def stratify(attempted: dict, short_phones: int = SHORT_PHONES) -> dict:
    """A copy of the attempted universe with ``length`` = short | long from ``n_phones`` (None without a requested
    IPA: such an item belongs to no stratum) (pure)."""
    return {k: dict(v, **{STRATUM_FIELD: None if v.get("n_phones") is None else
                          "short" if v["n_phones"] <= short_phones else "long"}) for k, v in attempted.items()}


def parse_acquired(spec) -> list:
    """Acquired contrasts ``[{lang, marked, unmarked}]`` from ``LANG:MARKED|UNMARKED,...`` or a list of dicts
    (pure)."""
    if not spec:
        return []
    if isinstance(spec, list):
        out = [dict(x) for x in spec]
    else:
        out = []
        for part in str(spec).split(","):
            lang, _, pair = part.strip().partition(":")
            mk, _, un = pair.partition("|")
            out.append({"lang": lang, "marked": mk, "unmarked": un})
    for x in out:
        if not x.get("lang") or not x.get("marked") or not x.get("unmarked"):
            raise ValueError(f"acquired contrast {x}: expected LANG:MARKED|UNMARKED (e.g. kab:ħ|h)")
    return out


def power(row: dict, t: dict) -> dict | None:
    """Why an INCONCLUSIVE gate row is inconclusive (pure): ``low_power`` (the estimate is inside the pass region but
    the interval is too wide or the evidence too small; ``units_needed`` = independent items at which, with the same
    estimate and spread, the interval would close: approximate, scaling the half-width as 1 / sqrt(n)) or
    ``possible_effect`` (the estimate itself is outside the pass region: more items may confirm a real effect).
    None when neither applies (calibration, measurement contract, effect gates)."""
    if t.get("expect") == "improvement" or row.get("measurement_contract", "ok") != "ok":
        return None
    parts = row.get("outcome_parts") or {}
    c = row.get("compare") or {}
    iv, m = c.get("interval95"), c.get("margin")
    if parts.get("paired") == INCONCLUSIVE and iv and iv[0] is not None and m is not None \
            and c.get("mean_change") is not None:
        est, lo, hi, n = c["mean_change"], iv[0], iv[1], c.get("units") or 0
        base = {"basis": "paired", "estimate": est, "interval95": iv, "margin": m, "units": n}
        if est >= m:
            return dict(base, status="possible_effect", note="the estimate is at or beyond the margin: not a "
                        "low-power pass; more independent items may confirm a real worsening")
        if hi <= m:                                   # under the margin, below the minimum evidence
            return dict(base, status="low_power", units_needed=max(n, c.get("min_units") or 0),
                        items_needed=c.get("min_items"), note="interval under the margin but below the minimum "
                                                              "evidence")
        if str(c.get("bound", "")).startswith("rule of three"):
            need = -(-3 // m) if m > 0 else None
            return dict(base, status="low_power", units_needed=int(need) if need else None,
                        note="no unit changed: rule of three, 3 / margin items")
        half = hi - est
        need = int(-(-n * (half / (m - est)) ** 2 // 1)) if m > est and n else None
        return dict(base, status="low_power", units_needed=need,
                    note="approximate: same estimate and spread, half-width scaled as 1 / sqrt(n)")
    if parts.get("absolute") == INCONCLUSIVE and row.get("rate_ci95") and t.get("max_rate") is not None:
        k_n = row.get("rate_basis", "").split(" of ")
        n = int(k_n[1].split()[0]) if len(k_n) > 1 else row.get("measured") or 0
        lo, hi = row["rate_ci95"]
        mx = t["max_rate"]
        rate = round(int(k_n[0]) / n, 6) if len(k_n) > 1 and n else None
        if rate is None:
            return None
        base = {"basis": "absolute", "estimate": rate, "interval95": [lo, hi], "max_rate": mx, "items": n}
        if rate > mx:
            return dict(base, status="possible_effect", note="the observed rate is above max_rate")
        need = int(-(-3 // mx)) if rate == 0 and mx > 0 else \
            int(-(-n * ((hi - rate) / (mx - rate)) ** 2 // 1)) if mx > rate else None
        return dict(base, status="low_power", items_needed=need,
                    note="approximate (rule of three at a zero rate, else the half-width scaled as 1 / sqrt(n))")
    return None


def _paired_ok(r: dict) -> bool:
    return ((r.get("compare") or {}).get("interval95") or [None])[0] is not None


def _requirement(d: str, conf: list, mine: list, base, acquired: list, attempted: dict | None,
                 short_phones: int) -> str:
    """'' when dimension ``d`` is measured, else why not (pure)."""
    if d == "content_preservation":
        if base is None:
            return "no baseline system: paired preservation against the immutable baseline cannot be measured"
        if not [r for r in conf if r.get("by", "lang") == "lang" and _paired_ok(r)]:
            return "no per-language confirmatory row with a computed paired interval" if mine else ""
    if d == "eos_calibration":
        if base is None:
            return "no baseline system: the stopping measures must be paired against the immutable baseline"
        if attempted is not None and not any(v.get(STRATUM_FIELD) == "short" for v in attempted.values()):
            return (f"no short-utterance stratum: no attempted item has at most {short_phones} requested phones "
                    "(or no requested IPA to count them); the early-stop failure appears on short items only")
        miss = []
        for m in EOS_MEASURES:
            ok = [r for r in conf if r.get("measure") == m and str(r.get("group")) == "short" and _paired_ok(r)]
            if not ok:
                got = [r for r in mine if r.get("measure") == m and str(r.get("group")) == "short"]
                miss.append(f"{m} ({got[0].get('outcome')}: {str(got[0].get('reason', ''))[:120]})" if got
                            else f"{m} (no gate / no short row)")
        if miss:
            return "short stratum not measured with a paired interval for: " + "; ".join(miss)
    if d == "contrast_preservation" and acquired:
        miss = []
        for a in acquired:
            ok = [r for r in conf if (r.get("twin") or {}).get("marked") == a["marked"]
                  and (r.get("twin") or {}).get("unmarked") == a["unmarked"] and _paired_ok(r)
                  and (r.get("by", "lang") != "lang" or str(r.get("group")) == a["lang"])]
            if not ok:
                miss.append(f"{a['lang']}: {a['unmarked']} judged {a['marked']}")
        if miss:
            return ("twin confusion of the acquired contrasts not measured (acquiring a marked phone must not raise "
                    "the rate at which its unmarked twin is judged marked; a gate with \"twin\": {marked, unmarked} "
                    "paired against the baseline): " + "; ".join(miss))
    return ""


def adaptation_rows(rows: list, base: str | None, acquired: list | None = None, attempted: dict | None = None,
                    short_phones: int = SHORT_PHONES) -> list:
    """One row per required backbone-adaptation dimension (pure). A dimension is MEASURED when at least one
    confirmatory row of a gate of that dimension has attempted items, a usable calibration and a kept measurement
    contract; content preservation also needs a baseline, a per-language gate and a computed PAIRED interval;
    eos_calibration needs a baseline, a short-utterance stratum and a paired row of every ``EOS_MEASURES`` measure in
    it; contrast_preservation, when acquired contrasts are declared, needs a paired twin-confusion row for each. An
    unmeasured dimension is INCONCLUSIVE (NOT MEASURED). A measured dimension's outcome is the worst outcome of its
    confirmatory gate rows; an INCONCLUSIVE one says whether it is ``low_power`` (with the independent items needed)
    or a ``possible_effect``."""
    out = []
    for d, what in ADAPTATION_DIMENSIONS.items():
        mine = [r for r in rows if r.get("dimension") == d]
        conf = [r for r in mine if r.get("role", "confirmatory") == "confirmatory" and r.get("attempted")
                and r.get("outcome") != UNSUPPORTED and r.get("measurement_contract") == "ok"]
        expl = sorted({str(r.get("group")) for r in mine if r.get("role") == "exploratory"})
        why = _requirement(d, conf, mine, base, acquired or [], attempted, short_phones)
        if not why and not mine:
            why = "no gate of this dimension in the spec / no observation for it"
        elif not why and not conf:
            why = "no confirmatory group was measured (" + "; ".join(
                sorted({f"{r['test']}[{r.get('group')}]: {r.get('outcome')}" for r in mine})[:6]) + ")"
        row = {"test": f"adaptation.{d}", "section": "adaptation", "group": "-", "dimension": d,
               "role": "confirmatory", "attempted": len(mine), "what": what,
               "exploratory_groups": expl}
        if why:
            row.update(outcome=INCONCLUSIVE, status=NOT_MEASURED, reason_code="not_measured",
                       reason=f"NOT MEASURED: {what}: {why}; a backbone-adaptation readout without it cannot pass")
        else:
            langs = sorted({str(r.get("group")) for r in conf})
            deciding = [r for r in mine if r.get("role", "confirmatory") == "confirmatory" and r.get("attempted")]
            worst = max((r["outcome"] for r in deciding), key=lambda o: ORDER[o])
            row.update(outcome=worst, status="MEASURED", measured_groups=langs,
                       gate_outcomes={f"{r['test']}[{r.get('group')}]": r["outcome"] for r in deciding})
            note = (f"measured by {sorted({r['test'] for r in conf})} for {langs}"
                    + (f"; exploratory (never decides): {expl}" if expl else ""))
            if worst == INCONCLUSIVE:
                inc = [r for r in deciding if r["outcome"] == INCONCLUSIVE]
                pw = [r.get("power") or {} for r in inc]
                if pw and all(p.get("status") == "low_power" for p in pw):
                    need = [p.get("units_needed") or p.get("items_needed") for p in pw]
                    need = max([x for x in need if x] or [None], key=lambda x: x or 0)
                    row.update(reason_code="low_power", units_needed=need)
                    note = (f"INCONCLUSIVE (low_power): every undecided gate has its estimate inside the pass region "
                            f"with an interval too wide; about {need} independent items (units) needed at the same "
                            f"estimate and spread (approximate): more independent evaluation items, not more "
                            f"training; " + note)
                elif any(p.get("status") == "possible_effect" for p in pw):
                    row["reason_code"] = "possible_effect"
                    note = ("INCONCLUSIVE (possible_effect): an estimate is at or beyond its threshold; this is not "
                            "low power; " + note)
                else:
                    row["reason_code"] = "inconclusive"
            elif worst == OUT_FAIL:
                row["reason_code"] = "effect"
            row["reason"] = note + "; the gates' own outcomes are in their sections"
        out.append(row)
    return out


def _t(id_, section, measure, evaluator, **kw) -> dict:
    return {"id": id_, "section": section, "measure": measure, "evaluator": evaluator, **kw}


def default_spec(existing_langs: list | None = None) -> dict:
    """The default gate set (a ``stit.suite/0`` document). Thresholds are engineering defaults to be set by the
    owner of a release; they are not calibrated harm thresholds."""
    gen = dict(by="lang", max_rate=0.05, warn_rate=0.02, min_n=10,
               compare={"margin": 0.05, "alpha": 0.05, "min_units": 10, "min_items": 20})
    con = dict(by="lang", max_rate=0.2, warn_rate=0.1, min_n=10, needs=["clean_fp", "chance"],
               compare={"margin": 0.05, "alpha": 0.05, "min_units": 10, "min_items": 20})
    tests = [
        _t("integrity.audio_missing", "integrity", "audio_missing", "genaudio", by="all", **{"class": "contract"},
           max_rate=0.0),
        _t("integrity.audio_unreadable", "integrity", "audio_unreadable", "genaudio", by="all",
           **{"class": "contract"}, max_rate=0.0),
        _t("integrity.audio_nonfinite", "integrity", "audio_nonfinite", "genaudio", by="all", **{"class": "contract"},
           max_rate=0.0),
        _t("prompt.near_silent", "preconditions", "prompt_near_silent", "genaudio", by="all",
           **{"class": "contract"}, max_rate=0.0, missing_as="unknown", abstain_as="unknown", max_abstain=1.0),
        _t("prompt.level_out_of_range", "preconditions", "prompt_level_out_of_range", "genaudio", by="all",
           max_rate=0.5, warn_rate=0.0, missing_as="unknown", abstain_as="unknown", max_abstain=1.0),
        _t("gen.empty", "generation", "empty", "genaudio", **gen),
        _t("gen.near_silent", "generation", "near_silent", "genaudio", **gen),
        _t("gen.cap_hit", "generation", "cap_hit", "genaudio", **dict(gen, abstain_as="unknown", max_abstain=1.0)),
        _t("gen.overlong", "generation", "overlong", "genaudio", **dict(gen, abstain_as="unknown")),
        _t("gen.premature_end", "generation", "premature_end", "genaudio", **dict(gen, abstain_as="unknown")),
        _t("gen.long_lead", "generation", "long_lead", "genaudio", **dict(gen, abstain_as="unknown")),
        _t("gen.long_trail", "generation", "long_trail", "genaudio", **dict(gen, abstain_as="unknown")),
        _t("gen.internal_pause", "generation", "internal_pause", "genaudio", **dict(gen, abstain_as="unknown")),
        _t("gen.clipped", "generation", "clipped", "genaudio", **gen),
        _t("content.missing", "content", "content_missing", "phone_content", chance="content_missing@chance", **con),
        _t("content.first_phone_by_position", "content", "first_phone_bad", "phone_content",
           chance="first_phone_bad@chance", **dict(con, by="condition")),
        _t("content.extra_material", "content", "extra_material", "phone_content", **dict(con, needs=["clean_fp"])),
        _t("content.prompt_leak", "content", "prompt_leak_flag", "phone_content",
           **dict(con, needs=["clean_fp"], abstain_as="unknown")),
        _t("asr.missing_tail", "content_asr", "tail_missing", "text_content",
           **dict(con, needs=["clean_fp", "sensitivity"], abstain_as="unknown")),
        _t("asr.repeated_tail", "content_asr", "tail_repeat", "text_content",
           **dict(con, needs=["clean_fp", "sensitivity"])),
        _t("asr.inserted_head", "content_asr", "asr_extra_head", "asr_text",
           **dict(con, needs=["clean_fp", "sensitivity"])),
        _t("asr.prompt_leak", "content_asr", "asr_prompt_leak_flag", "asr_text",
           **dict(con, needs=["clean_fp", "sensitivity"], abstain_as="unknown")),
        _t("asr.gross_content", "content_asr", "asr_gross", "asr_text", **dict(con, needs=["clean_fp"])),
        _t("speaker.preservation", "speaker", "speaker_sim", None, fail_if={"op": "<", "value": 0.5},
           **dict(con, needs=["real_speech"])),
        _t("preservation.sentences", "preservation", "gross_content", "phone_content", kinds=["sentence"],
           **dict(con, needs=["clean_fp"])),
    ]
    if existing_langs:
        tests.append(_t("preservation.existing_languages", "preservation", "gross_content", "phone_content",
                        langs=list(existing_langs), **dict(con, needs=["clean_fp"])))
    for t in tests:
        if t["evaluator"] is None:
            del t["evaluator"]
    return {"schema": S.SCHEMA, "name": "generated-audio regression (default gates)", "tests": tests}


# --------------------------------------------------------------------------------------------- outcome (pure)
def _cal_outcome(reg, obs_for_test: list, t: dict, langs: list, cond) -> tuple | None:
    """(UNSUPPORTED | INCONCLUSIVE, reason) when the evaluator may not be used for this group, else None."""
    if not t.get("needs"):
        return None
    if not obs_for_test:
        return None
    ev = obs_for_test[0]["evaluator"]
    worst, whys = None, []
    for lg in langs:
        ok, cell, why = C.lookup(reg, ev, t["measure"], t["needs"], lang=lg, condition=cond)
        if ok:
            continue
        if cell is None or C.derive(cell) == C.REJECTED:
            o = UNSUPPORTED
        else:
            o = INCONCLUSIVE
        whys.append(f"{lg}: {why}")
        worst = o if worst is None or ORDER[o] > ORDER[worst] else worst
    return (worst, "evaluator " + ev["name"] + " not usable here: " + "; ".join(whys[:6])) if worst else None


def _absolute(row: dict, t: dict) -> tuple:
    if row.get("rate") is not None:                 # no unknown item: the rate over every attempted item
        n, k, over = row["attempted"], round(row["rate"] * row["attempted"]), "attempted"
    else:                                           # unknowns by policy: proven failures over the measured items
        n, k, over = row.get("measured", 0), row.get("bad", 0), "measured (unknowns excluded)"
    if not n:
        return INCONCLUSIVE, "no measured item"
    lo, hi = clopper_pearson(k, n)
    row["rate_ci95"] = [round(lo, 4), round(hi, 4)]
    row["rate_basis"] = f"{k} of {n} {over}"
    mx, wr = t.get("max_rate"), t.get("warn_rate")
    rate = k / n
    if t.get("class") == "contract":
        if mx is not None and rate > mx:
            return OUT_FAIL, f"{k} of {n} ({rate:.1%}) > max_rate {mx} (deterministic)"
        if wr is not None and rate > wr:
            return OUT_WARN, f"{k} of {n} ({rate:.1%}) > warn_rate {wr}"
        return OUT_PASS, f"{k} of {n} ({rate:.1%}) within max_rate {mx}"
    if mx is not None and lo > mx:
        return OUT_FAIL, f"{k} of {n} ({rate:.1%}), 95 % interval [{lo:.3f}, {hi:.3f}] above max_rate {mx}"
    if mx is not None and rate > mx:
        return OUT_WARN, f"{k} of {n} ({rate:.1%}) > max_rate {mx}, but the 95 % interval [{lo:.3f}, {hi:.3f}] " \
                         f"includes it"
    if wr is not None and rate > wr:
        return OUT_WARN, f"{k} of {n} ({rate:.1%}) > warn_rate {wr}"
    if mx is not None and hi > mx:
        return INCONCLUSIVE, f"{k} of {n} ({rate:.1%}): the 95 % interval [{lo:.3f}, {hi:.3f}] still includes " \
                             f"max_rate {mx} ({n} items are too few to show the rate is under it)"
    return OUT_PASS, f"{k} of {n} ({rate:.1%}), 95 % interval [{lo:.3f}, {hi:.3f}] under max_rate {mx}"


def _paired(row: dict) -> tuple | None:
    c = row.get("compare")
    if not c:
        return None
    core = c.get("would_be", c.get("verdict"))
    if core not in (PASS, FAIL):
        return INCONCLUSIVE, f"paired: {c.get('reason', 'no matched item measured in both systems')} " \
                             f"(units {c.get('units')}, interval {c.get('interval95')}, margin {c.get('margin')})"
    return {PASS: OUT_PASS, FAIL: OUT_FAIL}[core], \
        f"paired over {c.get('units')} units / {c.get('items')} items, mean change {c.get('mean_change')}, " \
        f"95 % interval {c.get('interval95')}, margin {c.get('margin')}: {c.get('reason', '')}"


def _effect(row: dict, t: dict) -> dict:
    """An effect gate (``"expect": "improvement"``): did the candidate fail LESS than the baseline by at least
    ``compare.margin``? PASS = effect shown (the whole paired interval below -margin); FAIL = no effect of that size
    (the whole interval above -margin); otherwise INCONCLUSIVE. Reached only with a usable calibration."""
    c = row.get("compare") or {}
    iv, m = c.get("interval95"), (t.get("compare") or {}).get("margin", 0.05)
    if not iv or iv[0] is None:
        row.update(outcome=INCONCLUSIVE, conclusion="undecided", reason=f"no paired interval: {c.get('reason')}")
    elif iv[1] < -m:
        row.update(outcome=OUT_PASS, conclusion="effect_shown",
                   reason=f"paired interval {iv} entirely below -{m}: the candidate fails less by at least {m}")
    elif iv[0] > -m:
        row.update(outcome=OUT_FAIL, conclusion="no_effect",
                   reason=f"paired interval {iv} entirely above -{m}: no improvement of {m} or more, with a "
                          "calibrated evaluator")
    else:
        row.update(outcome=INCONCLUSIVE, conclusion="undecided", reason=f"paired interval {iv} straddles -{m}")
    return row


def outcome(row: dict, t: dict, cal: tuple | None) -> dict:
    """The outcome of one suite row (pure, in place)."""
    reasons = []
    if cal is not None:
        out, why = cal
        row.update(outcome=out, reason=why)
        if t.get("expect") == "improvement":
            row.update(conclusion="refused", reason=why + "; an evaluator without a usable calibration cell can show "
                                                          "neither an effect nor its absence ('no effect' refused)")
        return row
    if t.get("expect") == "improvement" and row.get("measurement_contract", "ok") == "ok":
        return _effect(row, t)
    if row.get("verdict") == NOT_MEASURED and row.get("measurement_contract", "ok") != "ok":
        row.update(outcome=INCONCLUSIVE, reason=row["measurement_contract"])
        return row
    if row.get("verdict") == NOT_MEASURED and "measurement_contract" not in row:
        row.update(outcome=INCONCLUSIVE, reason=row.get("reason", "no attempted item in scope"))
        return row
    outs, parts = [], {}
    if t.get("absolute", True) and (t.get("max_rate") is not None or t.get("warn_rate") is not None):
        o, why = _absolute(row, t)
        outs.append(o)
        parts["absolute"] = o
        reasons.append(f"absolute: {why}")
    p = _paired(row)
    if p is not None:
        parts["paired"] = p[0]
        outs.append(p[0])
        reasons.append(p[1])
        if not (t.get("compare") or {}).get("calibrated_by"):
            row["paired_interval_calibration"] = "NOT_CALIBRATED"
            reasons.append(PAIRED_NOTE)
    if not outs:
        row.update(outcome=INCONCLUSIVE, reason="the gate declares no threshold and no comparison")
        return row
    worst = max(outs, key=lambda o: ORDER[o])
    row.update(outcome=worst, outcome_parts=parts, reason="; ".join(reasons))
    return row


def run(spec: dict, obs: list, attempted: dict, reg: dict | None, cand: str, base: str | None = None,
        exploratory: bool = False, matching: dict | None = None, adaptation: str | None = None,
        short_phones: int | None = None, acquired=None, eos_content_langs: list | None = None) -> dict:
    """The regression report (pure). ``attempted``: ``stit.genaudio.attempted`` output. ``adaptation="backbone"``:
    the candidate changes backbone weights; every dimension of ``ADAPTATION_DIMENSIONS`` must be measured (else the
    readout is INCONCLUSIVE), and language rows an evaluator has no usable cell for are exploratory (never decide).
    In backbone mode the default ``eos_gates`` are added when the spec has no ``eos_calibration`` gate;
    ``short_phones`` sets the short stratum (default ``SHORT_PHONES``, or the spec's ``short_phones``);
    ``acquired`` (``LANG:MARKED|UNMARKED,...`` or the spec's ``acquired`` list) makes a paired twin-confusion gate per
    acquired contrast part of contrast preservation."""
    if adaptation not in (None,) + ADAPTATION_KINDS:
        raise ValueError(f"adaptation must be one of {ADAPTATION_KINDS}")
    backbone = adaptation == "backbone"
    short_phones = int(short_phones or spec.get("short_phones") or SHORT_PHONES)
    acq = parse_acquired(acquired or spec.get("acquired"))
    attempted = stratify(attempted, short_phones)
    tests = list(spec["tests"])
    eos_source = "spec"
    if backbone and not any(dimension(t) == "eos_calibration" for t in tests):
        tests += eos_gates(short_phones, eos_content_langs)
        eos_source = "default eos_gates (added for a backbone adaptation)"
    rows_out = []
    for t in tests:
        if t.get("expect") == "improvement" and not t.get("needs"):
            raise ValueError(f"{t['id']}: an effect gate must declare the calibration tests it needs (needs): a "
                             "'no effect' conclusion from an uncalibrated evaluator is refused")
        uni = {k: v for k, v in attempted.items()
               if not t.get("kinds") or v.get("kind") in t["kinds"]}
        if not uni:
            rows_out.append({"test": t["id"], "section": t.get("section", "generation"), "group": "-",
                             "outcome": INCONCLUSIVE, "reason": "no attempted item of this kind / scope",
                             "attempted": 0, "dimension": dimension(t)})
            continue
        sel = [o for o in obs if o["item"] in uni]
        tt = {k: v for k, v in t.items() if k not in ("section", "kinds", "chance", "absolute", "expect",
                                                         "dimension", "twin", "short_phones")}
        try:
            rows = S.run_test(tt, sel, sel if base else None, uni, reg, cand, base)
        except ValueError as e:
            rows_out.append({"test": t["id"], "section": t.get("section"), "group": "-", "outcome": INCONCLUSIVE,
                             "reason": f"input problem: {e}", "attempted": len(uni), "dimension": dimension(t)})
            continue
        mine = [o for o in sel if o["measure"] == t["measure"] and o["system"] == cand
                and (not t.get("evaluator") or o["evaluator"]["name"] == t["evaluator"])]
        anyone = [o for o in sel if o["measure"] == t["measure"]
                  and (not t.get("evaluator") or o["evaluator"]["name"] == t["evaluator"])]
        for r in rows:
            r["section"] = t.get("section", "generation")
            by = t.get("by", "lang")
            lsel = t.get("langs") or ["*"]
            items = [k for k, v in uni.items() if (by == "all" or str(v.get(by) or "?") == r["group"])
                     and ("*" in lsel or v.get("lang") in lsel)]
            langs = sorted({uni[k].get("lang") for k in items}, key=str) if by != "lang" else [r["group"]]
            cond = r["group"] if by == "condition" else t.get("condition")
            cal = _cal_outcome(reg, mine, t, langs, cond) if r.get("attempted") else None
            if r.get("attempted") and not anyone:
                others = sorted({o["evaluator"]["name"] for o in sel if o["measure"] == t["measure"]})
                cal = (UNSUPPORTED, f"no {t['measure']} observation from evaluator {t.get('evaluator') or '(any)'}"
                       + (f" (observations from {others} exist; name one of them in the gate to use it, with its own "
                          "calibration)" if others else " (no runner, or no input such as a voice prompt or a "
                                                         "recognition record)") + ": the gate cannot be evaluated")
            outcome(r, t, cal)
            r["dimension"], r["by"], r["measure"] = dimension(t), by, t["measure"]
            if t.get("twin"):
                r["twin"] = dict(t["twin"])
            if r["outcome"] == INCONCLUSIVE:
                pw = power(r, t)
                if pw:
                    r["power"], r["reason_code"] = pw, pw["status"]
            if backbone and by == "lang" and t.get("needs") and r["outcome"] == UNSUPPORTED:
                r["role"] = "exploratory"
                r["reason"] = f"{EXPLORATORY_NOTE}; {r.get('reason', '')}"
            if t.get("chance"):
                ch = [o for o in sel if o["measure"] == t["chance"] and o["system"] == cand and o["item"] in items
                      and o["status"] == "MEASURED"]
                if ch:
                    r["chance_rate"] = round(sum(o["value"] is True for o in ch) / len(ch), 4)
                    r["chance_n"] = len(ch)
            rows_out.append(r)
    if backbone:
        rows_out += adaptation_rows(rows_out, base, acq, attempted, short_phones)
    secs = {}
    for r in rows_out:
        if r.get("role", "confirmatory") != "confirmatory":
            continue
        s = secs.setdefault(r["section"], OUT_PASS)
        secs[r["section"]] = max(s, r["outcome"], key=lambda o: ORDER[o])
    overall = max(secs.values(), key=lambda o: ORDER[o]) if secs else INCONCLUSIVE
    rep = {"tool": "stit", "version": __version__, "kind": "regress", "suite": spec.get("name"),
           "candidate": cand, "baseline": base, "exploratory": exploratory, "matching": matching,
           "adaptation": {"kind": adaptation or "none", "required": list(ADAPTATION_DIMENSIONS) if backbone else [],
                          "missing": [r["dimension"] for r in rows_out if r.get("section") == "adaptation"
                                      and r.get("status") == NOT_MEASURED],
                          "low_power": [r["dimension"] for r in rows_out if r.get("section") == "adaptation"
                                        and r.get("reason_code") == "low_power"],
                          "short_phones": short_phones, "eos_gates": eos_source if backbone else None,
                          "acquired": acq,
                          "short_stratum_items": sum(v.get(STRATUM_FIELD) == "short" for v in attempted.values())},
           "sections": {s: secs[s] for s in SECTIONS if s in secs}, "would_be": overall, "rows": rows_out,
           "counts": {o: sum(r["outcome"] == o for r in rows_out) for o in ORDER},
           "findings": [], "verdict": "INFO" if exploratory else TO_LEVEL[overall]}
    if exploratory:
        rep["note"] = "exploratory: outcomes are reported, nothing is promoted"
    return rep


def text_lines(rep: dict, T) -> list:
    cmp_ = rep.get("comparison") or {}
    out = [f"candidate {rep['candidate']} vs baseline {rep['baseline']} ({cmp_.get('type', 'same backbone')})"
           + (f"; filter: {cmp_['filter_items']} items" if cmp_.get("filter_items") else "")
           + ("  (EXPLORATORY: nothing is promoted)" if rep["exploratory"] else "")]
    m = rep.get("matching") or {}
    if m:
        out.append(f"matched keys {m.get('matched')} of {m.get('keys')}; missing per system {m.get('missing_counts')}")
    rows = [{"section": r["section"], "gate": r["test"], "group": r.get("group"), "n": r.get("attempted"),
             "rate": r.get("rate") if r.get("rate") is not None else r.get("rate_bounds"),
             "ci95": r.get("rate_ci95"), "paired": (r.get("compare") or {}).get("interval95"),
             "chance": r.get("chance_rate"), "outcome": r["outcome"] + ("" if r.get("role", "confirmatory") ==
                                                                       "confirmatory" else f" ({r['role']})")}
            for r in rep["rows"]]
    out += T(rows, ["section", "gate", "group", "n", "rate", "ci95", "paired", "chance", "outcome"])
    for r in rep["rows"]:
        if r["outcome"] != OUT_PASS:
            pw = r.get("power") or {}
            tag = f" ({pw['status']}, units needed ~{pw.get('units_needed') or pw.get('items_needed')})" \
                if pw.get("status") == "low_power" else f" ({pw['status']})" if pw else ""
            out.append(f"  {r['outcome']:<12} {r['test']} [{r.get('group')}]{tag}: {r.get('reason', '')[:300]}")
    ad = rep.get("adaptation") or {}
    if ad.get("kind") == "backbone":
        out.append(f"backbone adaptation: required dimensions {ad['required']}; NOT MEASURED: {ad['missing'] or 'none'}"
                   f"; low power: {ad.get('low_power') or 'none'}; short stratum <= {ad.get('short_phones')} phones: "
                   f"{ad.get('short_stratum_items')} items; voice similarity and cap rate alone never pass")
    out.append(f"sections: {rep['sections']}; would be: {rep['would_be']}")
    return out
