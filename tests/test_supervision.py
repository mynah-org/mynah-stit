"""Effective supervision, the Pocket EOS-positive adapter, attempted universes, partitions and EOS margins.

Synthetic inputs only (no audio, no model)."""
import json

import pytest

from stit.cli import main
from stit.verdict import Finding, hypothesis

# ---------------------------------------------------------------- evidence classes


def test_findings_carry_their_evidence_class():
    assert Finding("a", "FAIL", "m").to_dict()["evidence"] == "MEASURED"
    assert Finding("a", "WARNING", "m", kind="statistical").to_dict()["evidence"] == "STATISTICAL"
    h = hypothesis("a", "m").to_dict()
    assert h["evidence"] == "HYPOTHESIS" and h["level"] == "INFO"
    with pytest.raises(ValueError):
        Finding("a", "HOLD", "m", kind="hypothesis")          # a hypothesis never changes a verdict


# ---------------------------------------------------------------- generic funnel


def _records():
    r = []
    for lg, n in (("en", 100), ("sw", 100), ("zu", 100)):
        r += [{"stage": "nominal", "lang": lg, "seconds": 4.0}] * n
    r += [{"stage": "sampled", "lang": "en", "seconds": 4.0, "count": 120},
          {"stage": "sampled", "lang": "sw", "seconds": 4.0 * 100, "count": 100},
          {"stage": "sampled", "lang": "zu", "seconds": 12.0 * 80, "count": 80}]
    r += [{"stage": "loss_masked", "lang": "en", "count": 120, "seconds": 480.0},
          {"stage": "loss_masked", "lang": "sw", "count": 20, "seconds": 80.0},
          {"stage": "loss_masked", "lang": "zu", "drop": "no_valid_cut", "count": 80}]
    return r


def test_funnel_stages_shares_and_findings():
    from stit.supervision import bucket_of, funnel
    assert bucket_of(3.0, [2, 5]) == "2-5" and bucket_of(9, [2, 5]) == ">=5" and bucket_of(None, [2]) == "?"
    rep = funnel(_records(), bucket_edges=[5, 10])
    assert rep["order"] == ["nominal", "sampled", "loss_masked"]
    st = {s["stage"]: s for s in rep["stages"]}
    assert st["nominal"]["count"] == 300 and st["sampled"]["count"] == 300 and st["loss_masked"]["count"] == 140
    assert st["loss_masked"]["drops"] == {"no_valid_cut": 80} and st["loss_masked"]["count_vs_prev"] == 0.4667
    lv = {f["group"]: f["level"] for f in rep["findings"]}
    assert lv["lang:zu"] == "FAIL"                          # present nominally, never reached the loss
    assert lv["lang:sw"] == "HOLD"                          # share 1/3 -> 1/7: x0.43
    assert lv["lang:en"] == "WARNING"                       # share 1/3 -> 6/7: over-exposed (x2.57)
    assert rep["by"]["bucket"][">=10"]["stages"]["nominal"]["count"] == 0
    assert rep["by"]["bucket"][">=10"]["stages"]["sampled"]["count"] == 80
    assert rep["verdict"] == "FAIL"


def test_funnel_reference_stage_and_lost_level():
    from stit.supervision import funnel
    rep = funnel(_records(), reference="sampled", lost_level="HOLD")
    assert rep["reference"] == "sampled"
    zu = [f for f in rep["findings"] if f["group"] == "lang:zu"][0]
    assert zu["level"] == "HOLD" and zu["kind"] == "statistical"
    with pytest.raises(ValueError):
        funnel(_records(), stages=["nominal", "sampled"])   # a record of an unlisted stage is an error


def test_supervision_cli(tmp_path):
    p = tmp_path / "stages.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in _records()))
    out = tmp_path / "sup.json"
    assert main(["supervision", str(p), "--out", str(out), "--quiet"]) == 1
    rep = json.loads(out.read_text())
    assert rep["kind"] == "supervision" and rep["header"]["inputs"][0]["path"] == str(p)


# ---------------------------------------------------------------- Pocket TTS EOS positives


def test_eos_positive_rule_single_tied_mixed_cropped():
    from stit.profiles.pocket_eos_positives import row_status
    assert row_status([90]) == ["missing_positive"]                                  # single-row batch
    assert row_status([90, 90, 40]) == ["missing_positive", "missing_positive", "positive"]   # tied maxima
    assert row_status([30, 90, 60]) == ["positive", "missing_positive", "positive"]  # mixed lengths
    assert row_status([30, 60], T=61) == ["positive", "positive"]                    # padded: every row completes
    assert row_status([375, 100], [True, False]) == ["cropped_no_positive", "positive"]   # crop = the longest
    assert row_status([375, 100], [True, False], T=376) == ["cropped_positive", "positive"]  # false end event
    assert row_status([0, 5]) == ["empty", "missing_positive"]
    with pytest.raises(ValueError):
        row_status([10, 20], T=15)


def _batches(n=40):
    out = []
    for i in range(n):
        out.append({"frames": [40, 80, 120, 260 if i % 2 else 120], "lang": ["en", "sw", "zu", "zu"]})
    out.append({"frames": [375, 200], "cropped": [True, False], "lang": ["zu", "sw"]})
    return out


def test_eos_positive_analysis_groups_and_hypothesis():
    from stit.profiles.pocket_eos_positives import analyze, parse_batch
    rep = analyze([parse_batch(b) for b in _batches()], min_rows=10)
    t = rep["totals"]
    assert t["cropped_no_positive"] == 1 and t["cropped_positive"] == 0
    assert t["missing_positive"] == 60 and rep["tied_max_batches"] == 20     # 120 tied with 120 in 20 batches
    zu = rep["by"]["lang"]["zu"]
    assert zu["complete"] == 80 and zu["missing_positive"] == 60 and zu["missing_share"] == 0.75
    assert rep["by"]["lang"]["en"]["missing_share"] == 0.0
    assert rep["by"]["bucket"][">=300"]["cropped_no_positive"] == 1
    lv = {f["check"] + "|" + f.get("group", ""): f for f in rep["findings"]}
    assert lv["pocket.eos_missing_positive_lang|lang:zu"]["level"] == "HOLD"
    hyp = [f for f in rep["findings"] if f["evidence"] == "HYPOTHESIS"]
    assert len(hyp) == 1 and hyp[0]["level"] == "INFO"
    sup = {s["stage"]: s["count"] for s in rep["supervision"]["stages"]}
    assert sup == {"loss_masked": 162, "complete_target": 161, "eos_positive": 101}
    assert rep["verdict"] == "HOLD"


def test_eos_positive_on_cropped_is_fail_and_cli(tmp_path):
    p = tmp_path / "batches.jsonl"
    lines = [json.dumps(b) for b in _batches(4)]
    lines.append(json.dumps({"schema": "stit.telemetry/1", "step": 9, "kind": "batch",
                             "data": {"rows": [{"frames": 300, "cropped": True, "lang": "zu"},
                                               {"frames": 50, "lang": "en"}], "T": 301}}))
    lines.append(json.dumps({"schema": "stit.telemetry/1", "step": 9, "kind": "exposure", "data": {}}))
    p.write_text("\n".join(lines) + "\n")
    out = tmp_path / "ep.json"
    assert main(["eos-positives", str(p), "--out", str(out), "--quiet"]) == 1
    rep = json.loads(out.read_text())
    assert rep["totals"]["cropped_positive"] == 1 and rep["batches"] == 6
    assert rep["header"]["profile"] == "pocket_tts_phonemic"
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"frames": [375, 100]}) + "\n")
    rep2 = tmp_path / "m.json"
    assert main(["eos-positives", str(m), "--max-frames", "375", "--out", str(rep2), "--quiet"]) == 0
    assert json.loads(rep2.read_text())["totals"]["cropped_no_positive"] == 1


# ---------------------------------------------------------------- attempted universes


def test_universe_keeps_missing_items_in_the_denominator():
    from stit.universe import complete, rate, report
    att = {f"i{k}": ("rw" if k < 2 else "sw") for k in range(10)}
    res = {f"i{k}": k == 5 for k in range(2, 10)}                  # i0, i1: generation wrote no audio
    done = complete(att, res)
    assert done["i0"] is True and rate(done)["rate"] == 0.3        # 3 / 10, not 1 / 8
    unk = rate(complete(att, res, "unknown"))
    assert unk["rate"] is None and (unk["rate_lower"], unk["rate_upper"]) == (0.1, 0.3)
    with pytest.raises(ValueError):
        complete(att, {**res, "zz": True})                         # a result nobody attempted
    rep = report(att, {"run": res})
    r = rep["runs"]["run"]
    assert r["rate"] == 0.3 and r["rate_over_results_only"] == 0.125 and r["by_group"]["rw"]["failed"] == 2
    assert rep["verdict"] == "WARNING" and rep["findings"][0]["check"] == "universe.missing_results"


def test_overlap_with_attempted_universe(tmp_path):
    from stit.recurrence import hard_case_suite, pair
    a = {"x": True, "y": None, "z": False}
    assert pair(a, {"x": True, "y": True, "z": False})["unknown_excluded"] == 1
    assert hard_case_suite({"a": a}, 1)["items_evaluated"] == 2
    att = tmp_path / "att.jsonl"
    att.write_text("".join(json.dumps({"key": f"i{k}", "lang": "sw"}) + "\n" for k in range(20)))
    r1, r2 = tmp_path / "r1.json", tmp_path / "r2.json"
    r1.write_text(json.dumps({f"i{k}": k < 4 for k in range(20)}))
    r2.write_text(json.dumps({f"i{k}": k < 4 for k in range(2, 20)}))       # i0, i1 lost (no audio)
    out = tmp_path / "ov.json"
    assert main(["gate", "--overlap", str(r1), str(r2), "--out", str(out), "--quiet"]) == 0
    rep = json.loads(out.read_text())
    assert rep["pairs"][0]["shared_items"] == 18
    assert any(f["check"] == "overlap.universe_incomplete" for f in rep["findings"])
    main(["gate", "--overlap", str(r1), str(r2), "--attempted", str(att), "--out", str(out), "--quiet"])
    rep = json.loads(out.read_text())
    assert rep["pairs"][0]["shared_items"] == 20 and rep["pairs"][0]["both"] == 4
    assert rep["universe"]["missing_results"][str(r2)] == 2
    assert main(["universe", str(r1), str(r2), "--attempted", str(att), "--quiet"]) == 0


# ---------------------------------------------------------------- partitions


def test_partitions_refuse_shared_text_or_clip(tmp_path):
    from stit.partitions import assert_disjoint, check, norm_text
    assert norm_text("Ahantu.") == norm_text("  ahantu ") and norm_text("kw'ibumoso") == "kw ibumoso"
    fit = [{"key": "f1", "text": "Habari ya leo?", "clip": "a.wav", "prompt": "v1.wav"}]
    cal = [{"key": "c1", "text": "Asante sana", "clip": "b.wav", "prompt": "v2.wav"}]
    fin = [{"key": "z1", "text": "habari ya leo", "clip": "c.wav", "prompt": "v3.wav"},
           {"key": "z2", "text": "Nyumba", "clip": "b.wav", "prompt": "v4.wav"}]
    rep = check({"fit": fit, "calibration": cal, "final": fin})
    fails = sorted((f["group"], f["check"]) for f in rep["findings"] if f["level"] == "FAIL")
    assert fails == [("calibration|final", "partition.shared_clip"), ("fit|final", "partition.shared_text")]
    with pytest.raises(ValueError):
        assert_disjoint({"fit": fit, "final": fin})
    assert_disjoint({"fit": fit, "calibration": cal})
    rep = check({"fit": fit, "final": [{"key": "q", "text": "Mpya"}]})
    assert rep["verdict"] == "WARNING"                         # clip and prompt unchecked for 'final'
    paths = []
    for n, items in (("fit", fit), ("final", fin)):
        paths.append(tmp_path / f"{n}.jsonl")
        paths[-1].write_text("".join(json.dumps(x) + "\n" for x in items))
    assert main(["partitions", *map(str, paths), "--names", "fit,final", "--quiet"]) == 1
    assert main(["partitions", *map(str, paths), "--names", "fit", "--quiet"]) == 3


# ---------------------------------------------------------------- EOS margins and censoring


def _items():
    its = []
    for i in range(12):                                  # stop 0.2 s after a verified end of 8 s
        its.append({"key": f"s{i}", "lang": "sw", "logits": [-6.0] * 102 + [-0.4], "speech_end": 8.0})
    for i in range(12):                                  # capped, peak -1.5 after a verified end of 12 s
        its.append({"key": f"c{i}", "lang": "zu", "logits": [-6.0] * 160 + [-1.5] * 5 + [-4.0] * 210,
                    "speech_end": 12.0, "capped": True})
    its.append({"key": "p", "lang": "sw", "logits": [-6.0] * 50 + [0.0], "speech_end": 8.0})   # premature
    its.append({"key": "n", "lang": "zu", "logits": None, "speech_end": None})                  # no output
    its.append({"key": "u", "lang": "zu", "logits": [-6.0] * 50 + [0.0], "speech_end": None})   # unverified
    return its


def test_eos_item_facts_and_censoring():
    from stit.eos_margin import item_facts
    s = item_facts(_items()[0])
    assert s["status"] == "crossed" and s["first_cross_rel"] == 0.16 and s["end_margin_censored"]
    assert s["cross_value"] == -0.4 and "max" not in s           # a stopped item has no uncensored maximum
    c = item_facts(_items()[12])
    assert c["status"] == "never_crossed" and c["max"] == -1.5 and c["end_margin"] == -0.5
    assert "cross_value" not in c
    hi = item_facts(_items()[0], thr=0.0, decoder_threshold=-1.0)
    assert hi["status"] == "censored_by_stop"                    # unobservable above the decoder's threshold
    assert item_facts({"logits": [], "speech_end": 3.0})["status"] == "no_logits"


def test_eos_margin_groups_keep_every_attempted_item():
    from stit.eos_margin import analyze
    rep = analyze(_items(), min_n=5)
    zu, sw = rep["by"]["lang"]["zu"], rep["by"]["lang"]["sw"]
    assert zu["attempted"] == 14 and zu["no_logits"] == 1 and zu["unverified"] == 1 and zu["verified"] == 12
    assert zu["end_margin_below_0_share"] == 1.0 and zu["capped_max_q"]["p50"] == -1.5
    assert zu["stopped_cross_value_q"]["n"] == 1                 # the unverified item crossed; kept apart from caps
    assert sw["premature"] == 1 and sw["verified"] == 13
    assert "mean" not in json.dumps(rep)                         # no pooled means of censored quantities
    checks = {(f["check"], f.get("group")) for f in rep["findings"]}
    assert ("eos.end_margin_below_threshold_lang", "lang:zu") in checks
    assert ("eos.no_logits", None) in checks                     # the empty generation is named, not just counted
    assert rep["overall"]["premature_share_upper"] > rep["overall"]["premature_share"]
    assert ("eos.premature_lang", "lang:sw") in checks
    assert rep["attempted"] == 27 and rep["verdict"] == "WARNING"


def test_eos_margin_length_trend_is_a_hypothesis(tmp_path):
    from stit.eos_margin import analyze
    its = []
    for end, bad in ((4.0, 0), (8.0, 3), (13.0, 8)):
        for i in range(10):
            lg = [-6.0] * int(end * 12.5 + 30) if i < bad else [-6.0] * int(end * 12.5 + 2) + [0.0]
            its.append({"lang": "xx", "logits": lg, "speech_end": end, "capped": i < bad})
    rep = analyze(its, min_n=5)
    h = [f for f in rep["findings"] if f["evidence"] == "HYPOTHESIS"]
    assert h and h[0]["check"] == "eos.length_dependent_margin" and rep["verdict"] == "WARNING"
    p = tmp_path / "items.jsonl"
    p.write_text("".join(json.dumps(x) + "\n" for x in its))
    assert main(["eos-margin", str(p), "--min-n", "5", "--quiet"]) == 0


def test_eos_margin_keeps_a_stop_just_before_the_end_in_the_denominator():
    from stit.eos_margin import analyze, item_facts
    # crosses 1 frame (0.08 s) before the verified end, within the 0.1 s tolerance: a good stop, not premature
    lg = [-6.0] * 49 + [0.5]
    f = item_facts({"logits": lg, "speech_end": 4.0, "capped": False})
    assert f["premature"] is False and f["end_margin"] == 1.5 and f["end_margin_censored"] is True
    good = [{"lang": "xx", "logits": lg, "speech_end": 4.0, "capped": False}] * 9
    bad = [{"lang": "xx", "logits": [-6.0] * 80, "speech_end": 4.0, "capped": True}]
    s = analyze(good + bad, min_n=5)["by"]["lang"]["xx"]
    assert s["end_margin_n"] == 10 and s["end_margin_below_0_share"] == 0.1


def test_mcnemar_on_matched_items():
    from stit.recurrence import mcnemar_exact, pair
    assert mcnemar_exact(0, 0) == 1.0 and mcnemar_exact(5, 5) == 1.0
    assert abs(mcnemar_exact(0, 6) - 2 / 64) < 1e-12                # exact binomial, two-sided
    a = {f"i{k}": k < 30 for k in range(100)}                      # 30 failures
    b = {f"i{k}": k < 10 or 30 <= k < 32 for k in range(100)}      # 12 failures, 10 shared
    p = pair(a, b)
    assert (p["both"], p["only_a"], p["only_b"]) == (10, 20, 2)
    assert p["p_mcnemar"] == float(f"{mcnemar_exact(20, 2):.3g}") and p["p_mcnemar"] < 0.001


def test_overlap_without_attempted_always_warns(tmp_path):
    # the same item is missing from both runs: the item sets agree, yet the denominator is still incomplete
    a = {f"i{k}": k < 5 for k in range(1, 40)}
    b = {f"i{k}": k < 7 for k in range(1, 40)}
    fa, fb, att, out = (tmp_path / x for x in ("a.json", "b.json", "att.json", "ov.json"))
    fa.write_text(json.dumps(a))
    fb.write_text(json.dumps(b))
    assert main(["gate", "--overlap", str(fa), str(fb), "--out", str(out), "--quiet"]) == 0
    checks = [f["check"] for f in json.loads(out.read_text())["findings"]]
    assert "overlap.universe_unchecked" in checks
    att.write_text(json.dumps([f"i{k}" for k in range(40)]))
    assert main(["gate", "--overlap", str(fa), str(fb), "--attempted", str(att), "--out", str(out), "--quiet"]) == 0
    rep = json.loads(out.read_text())
    assert not any(f["check"].startswith("overlap.universe") for f in rep["findings"])
    assert rep["pairs"][0]["failed_a"] == 5 and rep["pairs"][0]["failed_b"] == 7    # i0 counted as failed in both


def test_bundled_accounting_examples_show_their_planted_problems(tmp_path):
    import importlib.util
    from pathlib import Path
    src = Path(__file__).resolve().parents[1] / "examples" / "make_synthetic.py"
    spec = importlib.util.spec_from_file_location("make_synthetic", src)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    d = tmp_path / "acc"
    mod.accounting(d)
    out = tmp_path / "r.json"

    def run(*args):
        code = main([*map(str, args), "--out", str(out), "--quiet"])
        return code, {f["check"] for f in json.loads(out.read_text())["findings"]}

    code, ch = run("eos-positives", d / "batches.jsonl")
    assert code == 1 and "pocket.eos_positive_on_cropped" in ch
    code, ch = run("supervision", d / "stages.jsonl")
    assert code == 1 and "supervision.lang_unsupervised" in ch
    code, ch = run("universe", d / "run_a.json", d / "run_b.json", "--attempted", d / "attempted.json")
    rep = json.loads(out.read_text())
    assert code == 0 and "universe.missing_results" in ch
    assert {r["rate"] for r in rep["runs"].values()} == {0.2}                 # both 8 / 40 over the attempted items
    code, ch = run("partitions", d / "fit.jsonl", d / "final.jsonl", "--names", "fit,final")
    assert code == 1 and "partition.shared_text" in ch
    code, ch = run("eos-margin", d / "margin.jsonl")
    assert code == 0 and "eos.no_logits" in ch
