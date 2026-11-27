"""Research slice: observations, calibration registry, evaluator self-tests, declarative suites (pure Python).
Includes the independent review's probes (abstentions, dropped pairs, pooled cells, identities) as regression tests."""
import json

import pytest

from stit import calibration, content, observation, selftest, suite
from stit.cli import main
from stit.stats import clopper_pearson

REF = "the quick brown fox jumps over the lazy dog near the river bank today"
ASR = [{"name": "asr-x", "version": "1", "weights_sha256": "ab" * 32}]
EV = content.evaluator(upstream=ASR)


def test_observation_schema_rejects_silent_abstention_missing_values_and_nan():
    o = observation.make("a", "sys", EV, "tail_missing", value=True, lang="en")
    assert observation.validate(o) == []
    for bad in (dict(status=observation.ABSTAINED), dict(value=None), dict(value=float("nan"))):
        with pytest.raises(ValueError):
            observation.make("a", "sys", EV, "tail_missing", **bad)
    assert "+u:" in observation.evaluator_id(EV)
    assert observation.evaluator_id(EV) != observation.evaluator_id(content.evaluator(upstream=[{"name": "y",
                                                                                                 "version": "1"}]))


def test_tail_verdicts_and_the_old_rule_blind_spot():
    assert content.tail(REF, REF)["verdict"] == "ok"
    cut = "the quick brown fox jumps over the lazy dog"
    t = content.tail(REF, cut)
    assert t["verdict"] == "missing" and 0.25 < t["frac"] < 0.45
    assert not content.prefix_truncation(REF, cut)                     # a 30 % cut is invisible to the old rule
    assert content.tail(REF, "ахой як се маш")["verdict"] == "unreadable"
    assert content.tail(REF, "zzzz qqqq")["verdict"] == "unreadable"       # short garbage is not a "cut"
    assert content.tail(REF, REF.replace("quick", "quack").replace("bank", "bonk"))["verdict"] == "ok"
    assert content.tail_repeat("a b c d", "a b c d c d") and not content.tail_repeat("a b c d", "a b c d")


def test_observe_needs_the_recogniser_and_abstains_on_unreadable():
    rows = [{"item": "1", "system": "s", "lang": "en", "ref": REF, "hyp": "zzzz qqqq", "unit": "t1"},
            {"item": "2", "system": "s", "lang": "en", "ref": REF, "hyp": "", "failed": True}]
    with pytest.raises(ValueError):
        content.observe(rows)
    obs = {(o["item"], o["measure"]): o for o in content.observe(rows, upstream=ASR)}
    assert obs[("1", "tail_missing")]["status"] == observation.ABSTAINED
    assert obs[("1", "tail_missing")]["scope"]["unit"] == "t1"
    assert obs[("2", "tail_missing")]["value"] is True and obs[("2", "prefix_truncation")]["value"] is True


def test_exact_interval():
    lo, hi = clopper_pearson(0, 12)
    assert lo == 0.0 and 0.25 < hi < 0.27                              # 0 of 12 bounds the rate only below ~26 %
    lo, hi = clopper_pearson(5, 10)
    assert 0.18 < lo < 0.19 and 0.81 < hi < 0.82


def test_selftest_cells_per_language_on_bounds_with_level_and_blind_spots():
    rows = [{"ref": REF, "hyp": REF, "lang": "en"}] * 200 + [{"ref": REF, "hyp": REF, "lang": "yo"}] * 12
    reg = selftest.cells_by_lang(rows, "tail_missing", 0.3, 0.02, 0.8, [0.1, 0.3], upstream=ASR, pooled=True)
    by = {c["scope"]["lang"]: c for c in reg["cells"]}
    assert set(by) == {"en", "yo", "*"} and "sensitivity_text" in by["en"]["tests"]
    assert by["en"]["status"] == calibration.VALIDATED
    assert by["yo"]["status"] == calibration.REJECTED                    # 0 / 12 does not bound FP under 2 %
    assert by["*"]["pooled_langs"] == ["en", "yo"]
    assert by["*"]["blind_spots"]["other_end"]["detected"] == 0           # a replaced end is NOT seen (pinned)
    r = selftest.run([{"ref": REF, "hyp": REF}] * 20, "tail_missing", [0.1])
    assert r["sensitivity"]["0.1"]["rate"] == 0.0                         # 10 % cuts are under the threshold


def test_calibration_lookup_rules():
    ok = dict(calibration.cell(EV, "m", {"clean_fp": {"pass": True}, "sensitivity_text": {"pass": True}}),
              pooled_langs=["en", "yo"])
    bad_lang = calibration.cell(EV, "m", {"clean_fp": {"pass": False}}, lang="yo")
    reg = calibration.registry([ok, bad_lang])
    assert calibration.lookup(reg, EV, "m", ["clean_fp", "sensitivity_text"], lang="en")[0]
    assert "rejected" in calibration.lookup(reg, EV, "m", ["clean_fp"], lang="yo")[2]
    assert "lacks" in calibration.lookup(reg, EV, "m", ["sensitivity_audio"], lang="en")[2]   # level matters
    other = content.evaluator(upstream=[{"name": "asr-y", "version": "1"}])
    assert "another version" in calibration.lookup(reg, other, "m", ["clean_fp"], lang="en")[2]
    pooled = dict(ok, pooled_langs=["en"])
    assert not calibration.lookup(calibration.registry([pooled]), EV, "m", ["clean_fp"], lang="sw")[0]
    bare = calibration.cell(EV, "m", {"clean_fp": {"pass": True}})            # "*" listing no language: covers none
    assert not calibration.lookup(calibration.registry([bare]), EV, "m", ["clean_fp"], lang="en")[0]
    dup = calibration.registry([ok, dict(ok)])
    assert "ambiguous" in calibration.lookup(dup, EV, "m", ["clean_fp"], lang="en")[2]


def test_registry_load_rederives_a_hand_written_status(tmp_path):
    c = calibration.cell(EV, "m", {"clean_fp": {"pass": False}})
    c["status"] = "validated"
    (tmp_path / "r.json").write_text(json.dumps(calibration.registry([c])))
    assert calibration.load(str(tmp_path / "r.json"))["cells"][0]["status"] == calibration.REJECTED


def _obs(system, values, lang="en", ev=EV, units=None):
    out = []
    for k, v in values.items():
        u = (units or {}).get(k)
        if v == "abst":
            out.append(observation.make(k, system, ev, "tail_missing", status=observation.ABSTAINED,
                                        reason="unreadable", lang=lang, cluster=u))
        else:
            out.append(observation.make(k, system, ev, "tail_missing", value=v, lang=lang, cluster=u))
    return out


def _reg(langs=("en",)):
    return calibration.registry([calibration.cell(EV, "tail_missing", {"clean_fp": {"pass": True, "rate": 0.01},
                                                                       "sensitivity_text": {"pass": True}}, lang=lg)
                                 for lg in langs])


TEST = {"id": "t", "measure": "tail_missing", "evaluator": "text_content", "by": "lang", "max_rate": 0.1,
        "warn_rate": 0.05, "min_n": 5, "needs": ["clean_fp", "sensitivity_text"],
        "compare": {"max_increase": 0.0, "alpha": 0.05}}


def _run(t, cand, base=None, att=None, reg=None):
    return suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, cand, base, att, reg if reg is not None else _reg())


def test_abstentions_and_missing_items_count_as_failures_by_default():
    att = {str(i): {"lang": "en"} for i in range(100)}
    cand = _obs("c", {**{str(i): False for i in range(81)}, **{str(i): "abst" for i in range(81, 100)}})
    r = _run(dict(TEST, compare=None, max_rate=0.02), cand, att=att)["rows"][0]
    assert (r["abstained"], r["rate"], r["would_be"]) == (19, 0.19, "FAIL")    # was PASS before the fix
    assert (r["class"], r["decision"], r["verdict"]) == ("engineering_tolerance", "PRIORITY_WARNING", "WARNING")
    r = _run(dict(TEST, compare=None, max_rate=0.02, **{"class": "contract"}), cand, att=att)["rows"][0]
    assert (r["class"], r["verdict"]) == ("deterministic_contract", "FAIL")
    r = _run(dict(TEST, compare=None, abstain_as="unknown", max_abstain=0.5), cand, att=att)["rows"][0]
    assert r["rate"] is None and r["rate_bounds"] == [0.0, 0.19]
    miss = _obs("c", {str(i): False for i in range(90)})
    r = _run(dict(TEST, compare=None), miss, att=att)["rows"][0]
    assert (r["missing"], r["rate"]) == (10, 0.1) and len(r["failed_items"]) == 10


def test_paired_table_keeps_abstained_and_missing_items():
    att = {str(i): {"lang": "en"} for i in range(60)}
    base = _obs("b", {str(i): False for i in range(60)})
    cand = _obs("c", {**{str(i): False for i in range(50)}, **{str(i): "abst" for i in range(50, 60)}})
    c = _run(dict(TEST, max_rate=0.5, warn_rate=None), cand, base, att)["rows"][0]["compare"]
    assert c["table"]["abstained|ok"] == 10 and c["units_worse"] == 10 and c["would_be"] == "FAIL"
    assert c["verdict"] == "INVESTIGATE" and c["class"] == "statistical_inference" and not c["confirmatory"]


def test_clustered_units_are_one_observation():
    att = {f"{u}/s{s}": {"lang": "en", "unit": f"u{u}"} for u in range(30) for s in range(2)}
    base = _obs("b", {k: False for k in att})
    worse = {k: k.startswith(("0/", "1/", "2/", "3/")) for k in att}        # 4 units, both seeds each
    c = _run(dict(TEST, max_rate=0.5, warn_rate=None), _obs("c", worse), base, att)["rows"][0]["compare"]
    assert c["units_worse"] == 4 and c["p_sign_units"] == 0.125 and c["would_be"] == "INCONCLUSIVE"  # 8 items, 4 units
    assert c["verdict"] == "NOT_CALIBRATED"


def test_identity_mismatch_and_mixed_identities_are_not_measured():
    att = {str(i): {"lang": "en"} for i in range(20)}
    other = content.evaluator({"min_frac": 0.2}, upstream=ASR)
    base = _obs("b", {str(i): False for i in range(20)}, ev=other)
    cand = _obs("c", {str(i): False for i in range(20)})
    r = _run(TEST, cand, base, att)["rows"][0]
    assert r["compare"]["verdict"] == "NOT_MEASURED" and "differs" in r["compare"]["reason"]
    mixed = _obs("c", {str(i): False for i in range(10)}) + _obs("c", {str(i): False for i in range(10, 20)}, ev=other)
    r = _run(dict(TEST, compare=None), mixed, att=att)["rows"][0]
    assert r["verdict"] == "NOT_MEASURED" and "several evaluator identities" in r["reason"]


def test_pooled_row_needs_every_language_calibrated_and_descriptive_rows_do_not_decide():
    att = {**{f"e{i}": {"lang": "en"} for i in range(20)}, **{f"y{i}": {"lang": "yo"} for i in range(20)}}
    cand = _obs("c", {f"e{i}": False for i in range(20)}) + _obs("c", {f"y{i}": False for i in range(20)}, lang="yo")
    r = _run(dict(TEST, by="all", compare=None), cand, att=att, reg=_reg(("en",)))["rows"][0]
    assert r["verdict"] == "NOT_MEASURED" and "yo" in r["reason"]
    rep = _run(dict(TEST, compare=None, role="descriptive"), cand, att=att, reg=_reg(("en",)))
    assert {x["group"]: x["verdict"] for x in rep["rows"]} == {"en": "NOT_CALIBRATED", "yo": "NOT_MEASURED"}
    assert rep["verdict"] == "PASS"                                     # descriptive rows are reported only


def test_non_boolean_values_are_not_a_pass():
    att = {str(i): {"lang": "en"} for i in range(10)}
    num = [observation.make(str(i), "c", EV, "tail_missing", value=0.9, lang="en") for i in range(10)]
    assert _run(dict(TEST, compare=None), num, att=att)["rows"][0]["verdict"] == "NOT_MEASURED"


def test_items_never_attempted_and_fp_budget():
    att = {str(i): {"lang": "en"} for i in range(10)}
    with pytest.raises(ValueError):
        _run(TEST, _obs("c", {"x": False}), att=att)
    reg = calibration.registry([calibration.cell(EV, "tail_missing", {"clean_fp": {"pass": True, "rate": 0.08},
                                                                      "sensitivity_text": {"pass": True}}, lang="en")])
    rep = suite.evaluate({"schema": suite.SCHEMA, "fp_budget": 0.05, "tests": [dict(TEST, compare=None)]},
                         _obs("c", {str(i): False for i in range(10)}), None, att, reg)
    assert any(f["check"] == "suite.fp_budget" for f in rep["findings"])


def test_cli_observe_selftest_suite_end_to_end(tmp_path):
    rows = [{"item": str(i), "system": "c", "lang": "en", "condition": "clone", "ref": REF,
             "hyp": REF if i % 10 else "the quick brown fox jumps"} for i in range(30)]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    (tmp_path / "real.json").write_text(json.dumps([{"ref": REF, "hyp": REF, "lang": "en"}] * 200))
    asr = "asr-x@1#" + "ab" * 32
    assert main(["observe-text", str(tmp_path / "rows.json"), "--asr", asr, "--obs-out", str(tmp_path / "obs.jsonl"),
                 "--quiet"]) == 0
    assert main(["selftest-text", str(tmp_path / "real.json"), "--asr", asr, "--registry-out",
                 str(tmp_path / "reg.json"), "--operating", "0.3", "--quiet"]) == 0
    (tmp_path / "att.jsonl").write_text("".join(json.dumps({"item": str(i), "lang": "en"}) + "\n" for i in range(30)))
    (tmp_path / "suite.json").write_text(json.dumps({"schema": suite.SCHEMA, "name": "x", "tests": [
        {"id": "tail", "measure": "tail_missing", "max_rate": 0.05, "min_n": 10,
         "needs": ["clean_fp", "sensitivity_text"]}]}))
    rc = main(["suite", str(tmp_path / "suite.json"), "--candidate", str(tmp_path / "obs.jsonl"), "--attempted",
               str(tmp_path / "att.jsonl"), "--registry", str(tmp_path / "reg.json"), "--out",
               str(tmp_path / "rep.json"), "--quiet"])
    rep = json.loads((tmp_path / "rep.json").read_text())
    row = rep["rows"][0]                           # 3 / 30 > .05: an engineering tolerance, warnings only
    assert rc == 0 and rep["verdict"] == "WARNING" and row["bad"] == 3 and row["would_be"] == "FAIL"
    assert rep["header"]["inputs"] and all(i["sha256"] for i in rep["header"]["inputs"])


def test_tail_error_rate_sees_replaced_ends_that_tail_missing_does_not():
    other = "the quick brown fox jumps over the lazy dog under a grey sky again"
    assert content.tail(REF, other)["verdict"] != "missing"              # replaced end: no deletion
    assert content.tail_error_rate(REF, other) > 0.6
    assert content.tail_error_rate(REF, REF) == 0.0
    assert content.tail_error_rate(REF, "the quick brown fox jumps over the lazy dog") == 1.0
    assert content.tail_error_rate(REF, "") == 1.0 and content.tail_error_rate("", "x") is None


def test_no_power_is_inconclusive_never_pass(tmp_path):
    att = {str(i): {"lang": "en"} for i in range(48)}
    same = _obs("c", {str(i): False for i in range(48)})
    r = _run(dict(TEST, warn_rate=None), same, _obs("b", {str(i): False for i in range(48)}), att)["rows"][0]
    assert r["compare"]["would_be"] == "INCONCLUSIVE" and r["verdict"] == "NOT_CALIBRATED"   # 0 vs 0 discordant
    conf = dict(TEST, warn_rate=None, compare=dict(TEST["compare"], confirmatory=True, calibrated_by="study-x"))
    r = _run(conf, same, _obs("b", {str(i): False for i in range(48)}), att)["rows"][0]
    assert r["compare"]["verdict"] == "INCONCLUSIVE" and r["verdict"] == "NOT_MEASURED"   # confirmatory: blocks
    att = {str(i): {"lang": "en", "unit": f"u{i // 2}"} for i in range(400)}
    base = _obs("b", {str(i): i % 50 == 0 for i in range(400)})
    cand = _obs("c", {str(i): i % 50 == 3 for i in range(400)})
    t = dict(TEST, max_rate=0.5, warn_rate=None, compare={"margin": 0.02})
    c = _run(t, cand, base, att)["rows"][0]["compare"]
    assert c["interval95"][0] <= 0 <= c["interval95"][1] and c["would_be"] in ("PASS", "INCONCLUSIVE")
    c = _run(dict(t, compare={"margin": 0.001}), cand, base, att)["rows"][0]["compare"]
    assert c["would_be"] == "INCONCLUSIVE" and c["verdict"] == "NOT_CALIBRATED"
    (tmp_path / "a.jsonl").write_text(json.dumps({"item": "x", "lang": "en", "unit": "t1"}) + "\n")
    assert suite.load_attempted(str(tmp_path / "a.jsonl"))["x"]["unit"] == "t1"


def test_margin_with_no_discordant_units_needs_enough_items():
    small = {str(i): {"lang": "en"} for i in range(5)}
    t = dict(TEST, min_n=1, max_rate=0.5, warn_rate=None, compare={"margin": 0.02})
    r = _run(t, _obs("c", {k: False for k in small}), _obs("b", {k: False for k in small}), small)["rows"][0]
    assert r["compare"]["would_be"] == "INCONCLUSIVE"                      # 3 / 5 = .6 > .02
    big = {str(i): {"lang": "en"} for i in range(200)}
    r = _run(t, _obs("c", {k: False for k in big}), _obs("b", {k: False for k in big}), big)["rows"][0]
    assert r["compare"]["would_be"] == "PASS" and r["compare"]["interval95"][1] == 0.015  # 3 / 200
    assert r["compare"]["verdict"] == "NOT_CALIBRATED" and r["verdict"] == "NOT_CALIBRATED"  # never a PASS


def test_runner_errors_are_infrastructure_not_a_pass():
    att = {str(i): {"lang": "en"} for i in range(20)}
    obs = _obs("c", {str(i): False for i in range(18)})
    obs += [observation.make(str(i), "c", EV, "tail_missing", status=observation.ERROR, reason="runner crashed",
                             lang="en") for i in (18, 19)]
    r = _run(dict(TEST, compare=None, max_rate=0.95), obs, att=att)["rows"][0]
    assert r["verdict"] == "NOT_MEASURED" and "infrastructure" in r["reason"]
    assert r["unknown_by_cause"] == {"abstained": 0, "error": 2, "missing": 0} and r["proven_failures"] == 0


# ---------------------------------------------------------------- three row classes (no confirmatory statistics)
def _pair_world(n_units=40, worse=0, per=2):
    att = {f"{u}/s{s}": {"lang": "en", "unit": f"u{u}"} for u in range(n_units) for s in range(per)}
    base = _obs("b", {k: False for k in att})
    cand = _obs("c", {k: int(k.split("/")[0]) < worse for k in att})
    return att, cand, base


def test_uncalibrated_paired_rows_never_pass_or_fail_and_keep_would_be():
    att, cand, base = _pair_world(worse=12)                    # 12 of 40 units worse: core FAIL (sign test)
    t = dict(TEST, max_rate=0.9, warn_rate=None)
    rep = _run(t, cand, base, att)
    r = rep["rows"][0]
    c = r["compare"]
    assert (c["class"], c["would_be"], c["verdict"], c["calibration"]) == (
        "statistical_inference", "FAIL", "INVESTIGATE", "NOT_CALIBRATED")
    assert "not confirmed" in c["reason"] and c["interval95"] is not None
    assert r["verdict"] == "WARNING" and rep["verdict"] == "WARNING"          # non-blocking
    att, cand, base = _pair_world(n_units=200, worse=0, per=1)
    c = _run(dict(t, compare={"margin": 0.02}), cand, base, att)["rows"][0]["compare"]
    assert c["would_be"] == "PASS" and c["verdict"] == "NOT_CALIBRATED"       # PASS evidence, never a PASS


def test_confirmatory_paired_rows_need_a_declared_calibration():
    att, cand, base = _pair_world(worse=12)
    t = dict(TEST, max_rate=0.9, warn_rate=None, compare={"alpha": 0.05, "confirmatory": True})
    with pytest.raises(ValueError, match="calibrated_by"):
        _run(t, cand, base, att)
    t["compare"]["calibrated_by"] = "reviews/calibration-study-x"
    rep = _run(dict(t, **{"class": "contract"}), cand, base, att)
    c = rep["rows"][0]["compare"]
    assert c["verdict"] == c["would_be"] == "FAIL" and c["confirmatory"] and c["calibration"].endswith("study-x")
    assert rep["verdict"] == "FAIL"


def test_deterministic_contracts_keep_pass_and_fail():
    att = {str(i): {"lang": "en"} for i in range(30)}
    t = dict(TEST, compare=None, max_rate=0.0, warn_rate=None, **{"class": "contract"})
    ok = _run(t, _obs("c", {str(i): False for i in range(30)}), att=att)
    assert ok["rows"][0]["class"] == "deterministic_contract" and ok["verdict"] == "PASS"
    bad = _run(t, _obs("c", {str(i): False for i in range(29)}), att=att)    # one attempted item has no output
    r = bad["rows"][0]
    assert (r["missing"], r["verdict"], bad["verdict"]) == (1, "FAIL", "FAIL")
    # the measurement contract blocks whatever the class: too few measured items
    r = _run(dict(TEST, compare=None, min_n=50), _obs("c", {str(i): False for i in range(30)}), att=att)["rows"][0]
    assert r["verdict"] == "NOT_MEASURED" and r["measurement_contract"].startswith("violated")


def test_engineering_tolerance_rows_only_warn():
    att = {str(i): {"lang": "en"} for i in range(100)}
    vals = lambda k: {str(i): i < k for i in range(100)}                              # noqa: E731
    t = dict(TEST, compare=None, max_rate=0.10, warn_rate=0.05)
    got = {k: _run(t, _obs("c", vals(k)), att=att) for k in (2, 7, 20)}
    rows = {k: r["rows"][0] for k, r in got.items()}
    assert {k: (r["decision"], r["would_be"], r["verdict"]) for k, r in rows.items()} == {
        2: ("WITHIN_TOLERANCE", "PASS", "NOT_CALIBRATED"), 7: ("INVESTIGATE", "WARNING", "WARNING"),
        20: ("PRIORITY_WARNING", "FAIL", "WARNING")}
    assert all(r["class"] == "engineering_tolerance" for r in rows.values())
    assert got[2]["verdict"] == "NOT_CALIBRATED" and got[20]["verdict"] == "WARNING"
    assert verdict_exit(got[20]["verdict"]) == 0 and verdict_exit(got[2]["verdict"]) == 0
    with pytest.raises(ValueError, match="class must be"):
        _run(dict(t, **{"class": "statistical"}), _obs("c", vals(2)), att=att)


def test_evaluator_identity_mismatch_is_a_contract_and_blocks():
    att = {str(i): {"lang": "en"} for i in range(20)}
    other = content.evaluator({"min_frac": 0.2}, upstream=ASR)
    rep = _run(TEST, _obs("c", {str(i): False for i in range(20)}), _obs("b", {str(i): False for i in range(20)},
                                                                         ev=other), att)
    c = rep["rows"][0]["compare"]
    assert (c["class"], c["verdict"], rep["verdict"]) == ("deterministic_contract", "NOT_MEASURED", "NOT_MEASURED")


def verdict_exit(level):
    from stit.verdict import EXIT_CODES
    return EXIT_CODES[level]
