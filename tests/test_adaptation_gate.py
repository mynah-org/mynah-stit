"""Backbone-adaptation gate dimensions added after the first readouts: the post-adaptation EOS check with its
short-utterance stratum (case:post-adaptation-eos-short-utterances), twin confusion inside contrast preservation
(case:twin-confusion-after-acquisition) and the low-power reading of an undecided dimension. Synthetic observations
only."""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from test_training_contract import EV, _full_spec, _readout

from stit import calibration, genaudio, recognition, regress
from stit import observation as O
from stit.cli import main

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "cases" / "adaptation"
SR = 16000


def _rows(rep, prefix):
    return {(r["test"], r.get("group")): r for r in rep["rows"] if r["test"].startswith(prefix)}


def _dim(rep, d):
    return next(r for r in rep["rows"] if r["test"] == f"adaptation.{d}")


# --------------------------------------------------------------------------------------------- EOS calibration
def test_case_post_adaptation_eos_short_utterances():
    """case:post-adaptation-eos-short-utterances: an adapter whose frozen EOS head fires at frame 1-2 on a few short
    items. Per language the empty rate stays inside the generation gate; the short stratum, paired against the
    baseline, fails."""
    obs, uni, reg = _readout(cand_empty_short=8)             # 8 of 160 short items per language, 0 of 160 long
    spec = _full_spec()
    spec["tests"].append(dict(regress.default_spec()["tests"][5]))          # gen.empty, per language
    assert spec["tests"][-1]["id"] == "gen.empty"
    rep = regress.run(spec, obs, uni, reg, "cand", "base", adaptation="backbone")
    pooled = _rows(rep, "gen.empty")
    assert pooled and all(r["outcome"] != "FAIL" and r["outcome_parts"]["paired"] == "PASS"
                          for r in pooled.values())                        # diluted over 320 items per language
    eos = _rows(rep, "eos.")
    assert eos[("eos.empty", "short")]["outcome"] == "FAIL"
    assert eos[("eos.empty", "long")]["outcome"] == "PASS"
    d = _dim(rep, "eos_calibration")
    assert d["status"] == "MEASURED" and d["outcome"] == "FAIL" and d["reason_code"] == "effect"
    assert rep["would_be"] == "FAIL" and rep["adaptation"]["short_stratum_items"] == 320
    # the same readout without the failure passes the dimension
    ok = regress.run(_full_spec(), *_readout()[:2], reg, "cand", "base", adaptation="backbone")
    assert _dim(ok, "eos_calibration")["outcome"] == "PASS" and ok["would_be"] == "PASS"


def test_eos_dimension_needs_short_stratum_every_measure_and_baseline():
    obs, uni, reg = _readout()
    # no short stratum: every item is longer than N phones
    long_only = {k: dict(v, n_phones=30) for k, v in uni.items()}
    rep = regress.run(_full_spec(), obs, long_only, reg, "cand", "base", adaptation="backbone")
    d = _dim(rep, "eos_calibration")
    assert d["outcome"] == "INCONCLUSIVE" and "no short-utterance stratum" in d["reason"]
    # N is configurable: with N = 4 the 6-phone items are long, so there is no short stratum either
    rep4 = regress.run(_full_spec(), obs, uni, reg, "cand", "base", adaptation="backbone", short_phones=4)
    assert "eos_calibration" in rep4["adaptation"]["missing"] and rep4["adaptation"]["short_phones"] == 4
    # a missing measure (no recogniser: last phone not reached) leaves the dimension NOT MEASURED
    no_lp = [o for o in obs if o["measure"] != "last_phone_missing"]
    rep = regress.run(_full_spec(), no_lp, uni, reg, "cand", "base", adaptation="backbone")
    d = _dim(rep, "eos_calibration")
    assert d["status"] == "NOT_MEASURED" and "last_phone_missing" in d["reason"]
    assert rep["would_be"] == "INCONCLUSIVE"
    # no baseline: nothing is paired
    rep = regress.run(_full_spec(), obs, uni, reg, "cand", None, adaptation="backbone")
    assert "eos_calibration" in rep["adaptation"]["missing"]
    # a spec without EOS gates gets the defaults in backbone mode (and only there)
    spec = _full_spec()
    spec["tests"] = [t for t in spec["tests"] if not t["id"].startswith("eos.")]
    rep = regress.run(spec, obs, uni, reg, "cand", "base", adaptation="backbone", eos_content_langs=["aa"])
    assert rep["adaptation"]["eos_gates"].startswith("default") and _dim(rep, "eos_calibration")["outcome"] == "PASS"
    plain = regress.run(spec, obs, uni, reg, "cand", "base")
    assert not any(r["test"].startswith("eos.") for r in plain["rows"])


def test_eos_fixture_is_the_default_gate_set():
    fx = json.loads((CASES / "eos_calibration.suite.json").read_text(encoding="utf-8"))
    assert fx["tests"] == json.loads(json.dumps(regress.eos_gates(16), ensure_ascii=False))
    assert {t["measure"] for t in fx["tests"]} == set(regress.EOS_MEASURES)


def test_frames_mark_an_empty_output_and_last_phone_is_measured():
    m = {"active_s_est": 0.9, "active_level_dbfs": -20.0, "lead_s_est": 0.1, "trail_s_est": 0.1,
         "max_internal_pause_s_est": 0.0, "clip_frac": 0.0}
    assert genaudio.flags(m, {"ipa": "kata", "frames": 2}, None)["empty"] is True
    assert genaudio.flags(m, {"ipa": "kata", "frames": 3}, None)["empty"] is False
    assert genaudio.flags(m, {"ipa": "kata"}, None)["empty"] is False
    assert genaudio.attempted([{"key": "k", "item": "k", "system": "a", "ipa": "pinnʌr"}])["k"]["n_phones"] == 6
    rows = [{"key": f"w{i}", "item": f"w{i}", "system": "cand", "ipa": "kata", "lang": "aa"} for i in range(3)]
    rec = {"name": "rec", "version": "1"}
    recs = [recognition.make("w0", "cand", rec, ["k", "a", "t", "a"]),
            recognition.make("w1", "cand", rec, ["k", "a"]),
            recognition.make("w2", "cand", rec, ["k", "a", "t", "o"])]
    got = {o["item"]: o["value"] for o in recognition.observe(rows, recs) if o["measure"] == "last_phone_missing"}
    assert got == {"w0": False, "w1": True, "w2": False}           # a substitution reached the last phone


def test_regress_cli_eos_short_phones(tmp_path):
    def wav(p, seconds, amp=0.2):
        p.parent.mkdir(parents=True, exist_ok=True)
        t = np.arange(int(seconds * SR)) / SR
        x = (amp * np.sin(2 * np.pi * 220 * t) + 1e-5 * np.random.default_rng(0).standard_normal(len(t)))
        sf.write(str(p), x.astype(np.float32), SR)
    rows = []
    for i in range(12):
        for sy in ("base", "cand"):
            wav(tmp_path / f"wav/{sy}_{i}.wav", 1.0)
            rows.append({"item": f"w{i}", "system": sy, "seed": 1, "audio": f"wav/{sy}_{i}.wav", "lang": "aa",
                         "ipa": "kata" if i < 6 else "kata kata kata kata kata", "hit_cap": False,
                         "frames": 1 if sy == "cand" and i < 3 else 20,
                         "settings": {"adaptation": "backbone"} if sy == "cand" else {}})
    (tmp_path / "gen.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(["regress", str(tmp_path / "gen.jsonl"), "--candidate-system", "cand", "--baseline-system",
                     "base", "--spec", str(CASES / "eos_calibration.suite.json"), "--eos-short-phones", "4",
                     "--format", "json"])
    rep = json.loads(buf.getvalue())
    assert code == 1 and rep["adaptation"]["short_phones"] == 4 and rep["adaptation"]["short_stratum_items"] == 6
    row = next(r for r in rep["rows"] if r["test"] == "eos.empty" and r["group"] == "short")
    assert row["rate"] == 0.5                                     # 3 of 6 short candidate outputs stop at frame 1
    assert "eos_calibration" in rep["adaptation"]["missing"]      # 6 short items, no recogniser: not measured


# --------------------------------------------------------------------------------------------- twin confusion
def _twin(n=44, base_true=18, cand_up=0, cand_down=0):
    """Twin-cell observations on n items of language aa: base judges the unmarked twin marked on base_true items;
    the candidate adds cand_up and removes cand_down of them."""
    obs, uni = [], {}
    for i in range(n):
        k = f"t{i}#s1"
        uni[k] = {"lang": "aa", "condition": "twin", "unit": f"t{i}", "kind": "twin", "n_phones": 20}
        b = i < base_true
        c = (b and not (i < cand_down)) or (base_true <= i < base_true + cand_up)
        for sy, v in (("base", b), ("cand", c)):
            obs.append(O.make(k, sy, EV["probe"], "twin_judged_marked:ħ|h", v, lang="aa", cluster=f"t{i}"))
    reg = calibration.registry([calibration.cell(EV["probe"], "twin_judged_marked:ħ|h",
                                                 {"real_speech": {"pass": True, "auc": 0.95}}, lang="aa")])
    return obs, uni, reg


def test_case_twin_confusion_after_acquisition():
    """case:twin-confusion-after-acquisition: an adapter that learned a marked phone pulls its unmarked twin
    towards it (h judged ħ .41 -> .64 on 44 items): contrast preservation FAILs, even when the marked member's own
    rate rose as intended."""
    spec = json.loads((CASES / "twin_confusion.suite.json").read_text(encoding="utf-8"))
    obs, uni, reg = _twin(cand_up=10)
    rep = regress.run(spec, obs, uni, reg, "cand", "base", adaptation="backbone")
    gate = _rows(rep, "twin.")[("twin.aa.h_judged_ħ", "aa")]
    assert gate["outcome"] == "FAIL" and gate["compare"]["mean_change"] > 0.2
    d = _dim(rep, "contrast_preservation")
    assert d["status"] == "MEASURED" and d["outcome"] == "FAIL" and d["reason_code"] == "effect"
    assert rep["adaptation"]["acquired"] == [{"lang": "aa", "marked": "ħ", "unmarked": "h"}]
    # declared acquisition without a twin gate: contrast preservation is NOT MEASURED, whatever else is measured
    no_twin = {**spec, "tests": [dict(spec["tests"][0], id="marked.rate", twin=None)]}
    rep = regress.run(no_twin, obs, uni, reg, "cand", "base", adaptation="backbone")
    d = _dim(rep, "contrast_preservation")
    assert d["status"] == "NOT_MEASURED" and "h judged ħ" in d["reason"]
    # the acquisition can also be declared on the command line form
    rep = regress.run({**spec, "acquired": None}, obs, uni, reg, "cand", "base", adaptation="backbone",
                      acquired="aa:ħ|h")
    assert _dim(rep, "contrast_preservation")["outcome"] == "FAIL"
    # balanced exposure of the twin: no rise, the gate passes
    obs_b, uni_b, _ = _twin(cand_down=1)
    rep = regress.run(spec, obs_b, uni_b, reg, "cand", "base", adaptation="backbone")
    assert _dim(rep, "contrast_preservation")["outcome"] == "PASS"


def test_low_power_is_reported_apart_from_a_real_effect():
    spec = json.loads((CASES / "twin_confusion.suite.json").read_text(encoding="utf-8"))
    # estimate inside the pass region, interval too wide: INCONCLUSIVE low_power with the units needed
    obs, uni, reg = _twin(cand_up=5, cand_down=6)
    rep = regress.run(spec, obs, uni, reg, "cand", "base", adaptation="backbone")
    gate = _rows(rep, "twin.")[("twin.aa.h_judged_ħ", "aa")]
    assert gate["outcome"] == "INCONCLUSIVE" and gate["power"]["status"] == "low_power"
    assert gate["power"]["units_needed"] > 44 and gate["reason_code"] == "low_power"
    d = _dim(rep, "contrast_preservation")
    assert d["outcome"] == "INCONCLUSIVE" and d["reason_code"] == "low_power" and d["units_needed"] > 44
    assert "contrast_preservation" in rep["adaptation"]["low_power"]
    assert "contrast_preservation" not in rep["adaptation"]["missing"]
    # estimate beyond the margin but interval reaching it: possible effect, not low power
    obs, uni, reg = _twin(cand_up=8, cand_down=4)
    rep = regress.run(spec, obs, uni, reg, "cand", "base", adaptation="backbone")
    gate = _rows(rep, "twin.")[("twin.aa.h_judged_ħ", "aa")]
    assert gate["outcome"] == "INCONCLUSIVE" and gate["power"]["status"] == "possible_effect"
    assert _dim(rep, "contrast_preservation")["reason_code"] == "possible_effect"
    # absolute part: a zero rate on too few items is low power by the rule of three
    row = {"outcome": "INCONCLUSIVE", "outcome_parts": {"absolute": "INCONCLUSIVE"}, "rate_ci95": [0.0, 0.31],
           "rate_basis": "0 of 10 attempted", "measurement_contract": "ok"}
    pw = regress.power(row, {"max_rate": 0.05})
    assert pw["status"] == "low_power" and pw["items_needed"] == 60
