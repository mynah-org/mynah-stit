"""Research slice: observations, calibration registry, evaluator self-tests, declarative suites (pure Python)."""
import json

import pytest

from stit import calibration, content, observation, selftest, suite
from stit.cli import main

REF = "the quick brown fox jumps over the lazy dog near the river bank today"


def test_observation_schema_rejects_silent_abstention_and_missing_values():
    ev = content.evaluator()
    o = observation.make("a", "sys", ev, "tail_missing", value=True, lang="en")
    assert observation.validate(o) == []
    with pytest.raises(ValueError):
        observation.make("a", "sys", ev, "tail_missing", status=observation.ABSTAINED)       # no reason
    with pytest.raises(ValueError):
        observation.make("a", "sys", ev, "tail_missing", value=None)                        # MEASURED, no value
    assert observation.evaluator_id(ev).startswith("text_content@1+c:")


def test_tail_verdicts_and_the_old_rule_blind_spot():
    assert content.tail(REF, REF)["verdict"] == "ok"
    cut = "the quick brown fox jumps over the lazy dog"
    t = content.tail(REF, cut)
    assert t["verdict"] == "missing" and 0.25 < t["frac"] < 0.45
    assert not content.prefix_truncation(REF, cut)                     # a 30 % cut is invisible to the old rule
    assert content.tail(REF, "ахой як се маш")["verdict"] == "unreadable"
    assert content.tail(REF, REF.replace("quick", "quack").replace("bank", "bonk"))["verdict"] == "ok"
    assert content.tail_repeat("a b c d", "a b c d c d") and not content.tail_repeat("a b c d", "a b c d")


def test_observe_abstains_on_unreadable_and_measures_failed_generations():
    rows = [{"item": "1", "system": "s", "lang": "en", "ref": REF, "hyp": "zzzz qqqq"},
            {"item": "2", "system": "s", "lang": "en", "ref": REF, "hyp": "", "failed": True}]
    obs = {(o["item"], o["measure"]): o for o in content.observe(rows)}
    assert obs[("1", "tail_missing")]["status"] == observation.ABSTAINED
    assert obs[("2", "tail_missing")]["value"] is True and obs[("2", "prefix_truncation")]["value"] is True


def test_selftest_floor_and_cell_status_follows_the_tests():
    clean = [{"ref": REF, "hyp": REF}] * 20 + [{"ref": REF, "hyp": "zzzz"}]
    r = selftest.run(clean, "tail_missing", [0.1, 0.3])
    assert r["n"] == 21 and r["abstained"] == 1 and r["clean_fp"] == 0
    assert r["sensitivity"]["0.3"]["rate"] == 1.0 and r["sensitivity"]["0.1"]["rate"] == 0.0
    assert selftest.to_cell(r, 0.3, 0.02, 0.8)["status"] == calibration.VALIDATED
    assert selftest.to_cell(r, 0.1, 0.02, 0.8)["status"] == calibration.REJECTED   # a 10 % cut is not caught
    rr = selftest.run([{"ref": "a b c d", "hyp": "a b c d"}] * 5, "tail_repeat", [2])
    assert rr["clean_fp"] == 0 and rr["sensitivity"]["2"]["rate"] == 1.0


def test_calibration_lookup_refuses_other_versions_missing_tests_and_prefers_specific_scope():
    ev = content.evaluator()
    ok = calibration.cell(ev, "m", {"clean_fp": {"pass": True}, "sensitivity": {"pass": True}})
    bad_lang = calibration.cell(ev, "m", {"clean_fp": {"pass": False}}, lang="yo")
    reg = calibration.registry([ok, bad_lang])
    assert calibration.lookup(reg, ev, "m", ["clean_fp", "sensitivity"], lang="en")[0]
    usable, _, why = calibration.lookup(reg, ev, "m", ["clean_fp"], lang="yo")
    assert not usable and "rejected" in why
    assert "lacks" in calibration.lookup(reg, ev, "m", ["wrong_label"], lang="en")[2]
    other = dict(ev, config_sha256="0" * 64)
    assert "another version" in calibration.lookup(reg, other, "m", ["clean_fp"], lang="en")[2]
    assert calibration.cell(ev, "m", {})["status"] == calibration.NOT_TESTED


def _obs(system, values, lang="en"):
    ev = content.evaluator()
    out = []
    for k, v in values.items():
        if v == "abst":
            out.append(observation.make(k, system, ev, "tail_missing", status=observation.ABSTAINED,
                                        reason="unreadable", lang=lang))
        else:
            out.append(observation.make(k, system, ev, "tail_missing", value=v, lang=lang))
    return out


def _reg():
    return calibration.registry([calibration.cell(content.evaluator(), "tail_missing",
                                                  {"clean_fp": {"pass": True, "rate": 0.01},
                                                   "sensitivity": {"pass": True}})])


TEST = {"id": "t", "measure": "tail_missing", "evaluator": "text_content", "by": "lang", "max_rate": 0.1,
        "warn_rate": 0.05, "min_n": 5, "needs": ["clean_fp", "sensitivity"],
        "compare": {"max_increase": 0.0, "alpha": 0.05}}


def test_suite_denominators_count_missing_items_as_failures():
    att = {str(i): {"lang": "en"} for i in range(20)}
    cand = _obs("c", {str(i): False for i in range(18)})                 # 2 attempted items produced nothing
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [dict(TEST, compare=None)]}, cand, None, att, _reg())
    r = rep["rows"][0]
    assert (r["attempted"], r["measured"], r["missing"], r["bad"], r["rate"]) == (20, 18, 2, 0, 0.1)
    assert r["verdict"] == "WARNING"
    no_uni = suite.evaluate({"schema": suite.SCHEMA, "tests": [dict(TEST, compare=None)]}, cand, None, None, _reg())
    assert no_uni["rows"][0]["rate"] == 0.0 and any(f["check"] == "suite.no_universe" for f in no_uni["findings"])


def test_suite_not_measured_without_calibration_or_with_too_many_abstentions():
    att = {str(i): {"lang": "en"} for i in range(10)}
    cand = _obs("c", {str(i): False for i in range(10)})
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [TEST]}, cand, None, att, None)
    assert rep["rows"][0]["verdict"] == "NOT_MEASURED" and rep["verdict"] == "NOT_MEASURED"
    cand = _obs("c", {**{str(i): False for i in range(6)}, **{str(i): "abst" for i in range(6, 10)}})
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [TEST]}, cand, None, att, _reg())
    assert rep["rows"][0]["verdict"] == "NOT_MEASURED" and "abstained" in rep["rows"][0]["reason"]


def test_suite_paired_comparison_fails_only_with_significance():
    att = {str(i): {"lang": "en"} for i in range(60)}
    base = _obs("b", {str(i): False for i in range(60)})
    worse = _obs("c", {str(i): i < 9 for i in range(60)})              # 9 new failures, 0 fixed
    t = dict(TEST, max_rate=0.5, warn_rate=None)
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, worse, base, att, _reg())
    c = rep["rows"][0]["compare"]
    assert (c["cand_only"], c["base_only"], c["verdict"]) == (9, 0, "FAIL") and rep["verdict"] == "FAIL"
    slight = _obs("c", {str(i): i < 2 for i in range(60)})
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, slight, base, att, _reg())
    assert rep["rows"][0]["compare"]["verdict"] == "WARNING"


def test_suite_fp_budget_and_items_never_attempted():
    att = {str(i): {"lang": "en"} for i in range(10)}
    cand = _obs("c", {str(i): False for i in range(10)})
    reg = calibration.registry([calibration.cell(content.evaluator(), "tail_missing",
                                                 {"clean_fp": {"pass": True, "rate": 0.08},
                                                  "sensitivity": {"pass": True}})])
    rep = suite.evaluate({"schema": suite.SCHEMA, "fp_budget": 0.05, "tests": [dict(TEST, compare=None)]},
                         cand, None, att, reg)
    assert any(f["check"] == "suite.fp_budget" for f in rep["findings"])
    with pytest.raises(ValueError):
        suite.evaluate({"schema": suite.SCHEMA, "tests": [TEST]}, _obs("c", {"x": False}), None, att, reg)


def test_cli_observe_selftest_suite_end_to_end(tmp_path):
    rows = [{"item": str(i), "system": "c", "lang": "en", "condition": "clone", "ref": REF,
             "hyp": REF if i % 10 else "the quick brown fox jumps"} for i in range(30)]
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    (tmp_path / "real.json").write_text(json.dumps([{"ref": REF, "hyp": REF}] * 30))
    assert main(["observe-text", str(tmp_path / "rows.json"), "--obs-out", str(tmp_path / "obs.jsonl"), "--quiet"]) == 0
    assert main(["selftest-text", str(tmp_path / "real.json"), "--registry-out", str(tmp_path / "reg.json"),
                 "--operating", "0.3", "--quiet"]) == 0
    (tmp_path / "att.jsonl").write_text("".join(json.dumps({"item": str(i), "lang": "en"}) + "\n" for i in range(30)))
    (tmp_path / "suite.json").write_text(json.dumps({"schema": suite.SCHEMA, "name": "x", "tests": [
        {"id": "tail", "measure": "tail_missing", "max_rate": 0.05, "min_n": 10,
         "needs": ["clean_fp", "sensitivity"]}]}))
    rc = main(["suite", str(tmp_path / "suite.json"), "--candidate", str(tmp_path / "obs.jsonl"), "--attempted",
               str(tmp_path / "att.jsonl"), "--registry", str(tmp_path / "reg.json"), "--out",
               str(tmp_path / "rep.json"), "--quiet"])
    rep = json.loads((tmp_path / "rep.json").read_text())
    assert rc == 1 and rep["verdict"] == "FAIL" and rep["rows"][0]["bad"] == 3
    assert rep["header"]["inputs"] and all(i["sha256"] for i in rep["header"]["inputs"])
