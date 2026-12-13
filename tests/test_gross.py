"""Gross-content failures, unconditional / conditional CER rows, skew-aware intervals and the decision rule."""
import pytest

from stit import gross, paired, robust, tolerance


def _row(item, lang="it", unit=None, cer=0.0, audio="ok", evaluator="measured", **kw):
    return {"item": item, "lang": lang, "unit": unit or item, "cer": cer, "wer": cer, "audio": audio,
            "evaluator": evaluator, **kw}


def test_definition_is_frozen_by_hash():
    assert gross.definition_sha256() == gross.DEFINITION_SHA256          # a change needs a new version
    assert gross.DEFINITION["version"] == 1 and gross.DEFINITION["threshold"] == 0.5
    assert gross.DEFINITION["frozen_at"].startswith("2026-11-27")


def test_states_and_unconditional_values():
    assert gross.state(_row("a", cer=0.49)) == "ok" and gross.state(_row("a", cer=0.5)) == "gross"
    assert gross.state(_row("a", audio="missing")) == "missing"
    assert gross.state(_row("a", audio="failed")) == "failed"
    assert gross.state(_row("a", cer=None, evaluator="abstained")) == "abstained"
    assert gross.scored_value(_row("a", audio="missing")) == 1.0                     # stays in the denominator
    assert gross.scored_value(_row("a", cer=None, evaluator="abstained")) is None    # not a model result
    assert gross.scored_value(_row("a", cer=2.5), cap=1.0) == 1.0


def test_report_keeps_gross_failures_in_the_primary_mean_and_separates_every_rate():
    rows = [_row(f"i{k}", cer=0.1) for k in range(6)] + [_row("g", cer=0.9), _row("m", audio="missing"),
                                                          _row("f", audio="failed"),
                                                          _row("x", cer=None, evaluator="abstained"),
                                                          _row("e", cer=None, evaluator="error")]
    r = gross.report(rows, subgroup=None)[0]
    assert r["attempted"] == 11 and r["counts"]["gross"] == 1
    assert r["cer"] == round((0.6 + 0.9 + 1 + 1) / 9, 4)                 # 9 attempted items with a model result
    assert r["conditional"]["role"] == "DESCRIPTIVE" and r["conditional"]["cer"] == 0.1
    assert r["gross_rate"] == round(1 / 7, 4) and r["missing_audio_rate"] == round(1 / 11, 4)
    assert r["generation_failure_rate"] == round(1 / 11, 4)
    assert r["evaluator_abstain_rate"] == round(1 / 9, 4) and r["evaluator_error_rate"] == round(1 / 9, 4)


def test_language_and_subgroup_rows_are_always_present_next_to_the_pooled_row():
    rows = [_row(f"{lg}{k}", lang=lg, cer=0.1, subgroup=v) for lg in ("it", "sw") for k in range(4)
            for v in ("native", "clone")]
    rep = gross.report(rows)
    groups = [r["group"] for r in rep]
    assert groups == ["it", "it|clone", "it|native", "sw", "sw|clone", "sw|native", "pooled"]
    assert rep[-1]["role"].startswith("pooled")


def test_tail_and_partial_content_rates_count_unknowns():
    rows = [_row("a", tail_defect=True), _row("b", tail_defect=False), _row("c", tail_defect=None)]
    t = gross.report(rows, subgroup=None)[0]["tail_defect"]
    assert t == {"rate": 0.5, "n": 2, "unknown": 1}


def _pair(n, cand_cer, base_cer=0.05, per=2, lang="it"):
    c, b = [], []
    for u in range(n):
        for s in range(per):
            k = f"{lang}{u}s{s}"
            c.append(_row(k, lang, f"{lang}{u}", cand_cer(u, s)))
            b.append(_row(k, lang, f"{lang}{u}", base_cer))
    return c, b


def test_twelve_sentences_never_confirm_even_a_clear_fail_but_investigate():
    c, b = _pair(12, lambda u, s: 0.5 if u < 6 else 0.05)
    r = gross.language_status(gross.compare(c, b), min_units=20, confirmatory=True)
    assert r["verdict"] == "INVESTIGATE" and "12 sentences < 20" in r["reason"]
    c, b = _pair(24, lambda u, s: 0.5 if u < 12 else 0.05)
    assert gross.language_status(gross.compare(c, b), confirmatory=True)["verdict"] == "FAIL"
    assert gross.language_status(gross.compare(c, b), calibrated=False, confirmatory=True)["verdict"] == "INVESTIGATE"


def test_pass_needs_twenty_sentences_calibration_and_power():
    c, b = _pair(24, lambda u, s: 0.05 + (0.004 if u % 2 else -0.004))
    cmp_ = gross.compare(c, b)
    assert gross.language_status(cmp_, confirmatory=True)["verdict"] == "PASS"
    assert gross.language_status(cmp_, calibrated=False, confirmatory=True)["verdict"] == "INCONCLUSIVE"
    assert gross.language_status(cmp_, max_mde=1e-6, confirmatory=True)["verdict"] == "INCONCLUSIVE"
    c, b = _pair(12, lambda u, s: 0.05)
    assert gross.language_status(gross.compare(c, b), confirmatory=True)["verdict"] == "INCONCLUSIVE"


def test_sparse_gross_failures_fail_on_the_gross_row():
    c, b = _pair(24, lambda u, s: 0.9 if u < 8 else 0.05)
    cmp_ = gross.compare(c, b, margin=0.5)                     # the mean row alone would not FAIL at this margin
    assert cmp_["gross"]["verdict"] == "FAIL" and cmp_["mean"]["verdict"] != "FAIL"
    assert gross.language_status(cmp_, confirmatory=True)["verdict"] == "FAIL"
    assert cmp_["gross"]["rate_candidate"] == round(16 / 48, 4) and cmp_["gross"]["rate_baseline"] == 0.0


def test_a_localised_fail_blocks_a_pooled_pass_and_warnings_investigate():
    per, allc, allb = {}, [], []
    for lg in ("en", "it", "sw"):
        bad = lg == "sw"
        c, b = _pair(24, (lambda u, s: 0.5 if u < 12 else 0.05) if bad else
                     (lambda u, s: 0.05 + (0.004 if u % 2 else -0.004)), lang=lg)
        per[lg] = gross.compare(c, b)
        allc += c
        allb += b
    good = {lg: per[lg] for lg in ("en", "it")}
    pooled_good = gross.compare([r for r in allc if r["lang"] != "sw"], [r for r in allb if r["lang"] != "sw"],
                                margin=0.01)
    assert gross.decide(good, pooled_good, confirmatory=True)["verdict"] == "PASS"
    d = gross.decide(per, pooled_good, confirmatory=True)    # even with a pooled PASS
    assert d["verdict"] == "FAIL" and d["languages"]["sw"]["verdict"] == "FAIL" and set(d["languages"]) == set(per)
    d = gross.decide(per, pooled_good, calibrated={"sw": False}, confirmatory=True)
    assert d["verdict"] == "INVESTIGATE"


def test_without_calibrated_intervals_no_confirmed_fail_or_pass():
    c, b = _pair(24, lambda u, s: 0.5 if u < 12 else 0.05)
    r = gross.language_status(gross.compare(c, b))                       # default: confirmatory=False
    assert r["verdict"] == "INVESTIGATE" and r["would_be"] == "FAIL" and "not confirmed" in r["reason"]
    c, b = _pair(24, lambda u, s: 0.05 + (0.004 if u % 2 else -0.004))
    r = gross.language_status(gross.compare(c, b))
    assert r["verdict"] == "NOT_CALIBRATED" and r["would_be"] == "PASS"
    good = {"en": gross.compare(c, b)}
    assert gross.decide(good, gross.compare(c, b, margin=0.01))["verdict"] == "NOT_CALIBRATED"
    cb, bb = _pair(24, lambda u, s: 0.5 if u < 12 else 0.05, lang="sw")
    d = gross.decide(dict(good, sw=gross.compare(cb, bb)), gross.compare(c + cb, b + bb, margin=0.01))
    assert d["verdict"] == "INVESTIGATE" and {r["verdict"] for r in d["languages"].values()} <= {
        "INVESTIGATE", "NOT_CALIBRATED", "INCONCLUSIVE"}


def test_unequal_abstention_keeps_a_pass_from_hiding_failures():
    c, b = _pair(24, lambda u, s: 0.05 + (0.004 if u % 2 else -0.004))
    for r in c[:6]:
        r.update(cer=None, evaluator="abstained")
    assert gross.compare(c, b)["mean"]["verdict"] == "INCONCLUSIVE"


def test_power_helpers():
    assert gross.sign_test_min_discordant(0.05) == 6
    assert gross.mde80(0.1, 24) == pytest.approx((paired.t_quantile(0.975, 23) + 0.8416) * 0.1 / 24 ** 0.5, abs=1e-4)
    assert gross.mde80(None, 24) is None


def test_skew_aware_intervals_move_with_the_skew():
    x = [0.0] * 10 + [0.01, 0.02, 0.03, 0.5, 0.9]
    t = paired.t_interval(x)
    h = robust.hall(x)
    assert h[1] > t[1] and h[0] > t[0]                        # positive skew: shifted to the right
    b = robust.bca(x)
    assert b[0] <= sum(x) / len(x) <= b[1]
    assert robust.t_floor(x, 1.0)[1] > t[1] and robust.t_floor(x, 0.0) == t
    tm, lo, hi = robust.trimmed(x)
    assert lo <= tm <= hi and tm < sum(x) / len(x)            # a different estimand
    assert robust.sign_flip_p([0.1] * 12, 0.0) == pytest.approx(1 / 4096)
    with pytest.raises(ValueError):
        robust.interval(x, "t_floor")


def test_paired_core_accepts_the_robust_methods():
    pairs = [(f"u{i}", 0.05 + (0.01 if i % 2 else 0), 0.05) for i in range(30)]
    for m in ("hall", "bca", "boot_t"):
        assert paired.compare(pairs, "numeric", margin=0.03, interval=m)["verdict"] == "PASS"
    assert paired.compare(pairs, "numeric", margin=0.03, interval="t_floor", sd_floor=0.2)["verdict"] == "INCONCLUSIVE"


def _obs(item, system, lang, cer, status="MEASURED"):
    from stit import observation
    ev = {"name": "asr_cer", "version": "1", "weights_sha256": None, "config_sha256": None}
    return [observation.make(item, system, ev, m, None if status != "MEASURED" else cer, status=status,
                             reason="" if status == "MEASURED" else "unreadable", lang=lang)
            for m in ("cer", "wer")]


def test_suite_content_kind_reports_and_decides_per_language():
    from stit import calibration, suite
    att, cand, base = {}, [], []
    for lg in ("it", "sw"):
        for u in range(24):
            for s in (5, 6):
                k = f"{lg}/{u}/s{s}"
                att[k] = {"lang": lg, "unit": f"t{u}", "condition": "clone"}
                bad = lg == "sw" and u < 12
                if not (lg == "it" and u == 0 and s == 5):          # one item without audio in it
                    cand += _obs(k, "cand", lg, 0.6 if bad else 0.05 + (0.004 if u % 2 else -0.004))
                base += _obs(k, "base", lg, 0.05)
    ev = cand[0]["evaluator"]
    reg = calibration.registry([calibration.cell(ev, "cer", {"clean_fp": {"pass": True, "rate": 0.0}}, lang=lg)
                                for lg in ("it", "sw")])
    t = {"id": "content", "kind": "content", "evaluator": "asr_cer", "needs": ["clean_fp"]}
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, cand, base, att, reg, "cand", "base")
    by = {(r["group"], r["role"]): r for r in rep["rows"]}
    assert by[("it", "descriptive")]["counts"]["missing"] == 1 and by[("it|clone", "descriptive")]["attempted"] == 48
    assert by[("pooled", "descriptive")]["attempted"] == 96
    # sw: +.55 CER on half its sentences -> priority warning (non-blocking), never FAIL / HOLD
    assert by[("sw", "confirmatory")]["decision"] == "PRIORITY_WARNING" and by[("sw", "confirmatory")]["verdict"] \
        == "WARNING"
    assert by[("overall", "confirmatory")]["decision"] == "PRIORITY_WARNING" and rep["verdict"] == "WARNING"
    assert by[("it", "confirmatory")]["decision"] in ("NOT_CALIBRATED", "INVESTIGATE", "PRIORITY_WARNING")
    assert by[("macro", "confirmatory")]["decision"] == "PRIORITY_WARNING"
    assert by[("overall", "confirmatory")]["profile_sha256"] == tolerance.PROFILE_SHA256
    assert {r["verdict"] for r in rep["rows"]} <= {"INFO", "WARNING", "NOT_CALIBRATED"}
    assert "sw" not in by[("overall", "confirmatory")]["not_established"]
    suite.render(rep)
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, cand, base, att, None, "cand", "base")
    assert {r["decision"] for r in rep["rows"] if r.get("decision") and r["group"] == "sw"} == {"PRIORITY_WARNING"}
    assert "evaluator not calibrated" in next(r for r in rep["rows"] if r["group"] == "sw" and "decision" in r)[
        "reason"]
    with pytest.raises(ValueError, match="tolerance profile"):
        suite.evaluate({"schema": suite.SCHEMA, "tests": [dict(t, margin=0.05)]}, cand, base, att, reg, "cand", "base")


def test_warnings_are_opt_in_and_scale_with_the_margin():
    c, b = _pair(24, lambda u, s: 0.05 + 0.045 + (0.05 if u % 2 else -0.05))     # mean +.045, wide interval
    cmp_ = gross.compare(c, b)
    assert gross.language_status(cmp_)["verdict"] == "INCONCLUSIVE"                # default: no warning
    assert gross.language_status(cmp_, warn_point=True)["verdict"] == "INVESTIGATE"
    assert gross.language_status(cmp_, warn_point=2.0)["verdict"] == "INCONCLUSIVE"


def test_suite_can_opt_into_attempted_population_bound_without_changing_default():
    from stit import suite
    items = [f"s{i}" for i in range(200)] + [f"u{i}" for i in range(10)] + [f"v{i}" for i in range(10)]
    ev = {"name": "test", "version": "1"}
    co = {i: {"status": "MEASURED", "value": False, "evaluator": ev, "scope": {}}
          for i in items[:200] + items[200:210]}
    bo = {i: {"status": "MEASURED", "value": False, "evaluator": ev, "scope": {}}
          for i in items[:200] + items[210:]}
    base = {"id": "x", "missing_as": "unknown",
            "compare": {"margin": 0.02, "min_units": 10, "min_items": 20}}
    old = suite._compare(base, items, co, bo, lambda i: i)
    assert old["would_be"] == "PASS"
    strict = dict(base, compare=dict(base["compare"], missing="attempted"))
    new = suite._compare(strict, items, co, bo, lambda i: i)
    assert new["would_be"] == "INCONCLUSIVE" and new["attempted_units"] == 220
