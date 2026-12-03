"""Generated-audio regression, recognition interface, scan, atlas, capability discovery and the permanent cases.
Synthetic fixtures only (sine tones and silence written with soundfile)."""
import json
import os
import re
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stit import acoustic, atlas, calibration, capabilities, genaudio, recognition, regress, scan
from stit.cli import build_parser, main

SR = 16000
ROOT = Path(__file__).resolve().parents[1]


def tone(seconds, level_db=-20.0, lead=0.1, trail=0.1, gap=None, sr=SR, f=220.0):
    """lead silence + tone (+ an internal gap) + trail silence, with a faint noise floor."""
    rng = np.random.default_rng(1)
    a = 10 ** (level_db / 20) * np.sqrt(2)
    t = np.arange(int(seconds * sr)) / sr
    x = a * np.sin(2 * np.pi * f * t)
    if gap:
        at, d = gap
        x[int(at * sr):int((at + d) * sr)] = 0.0
    x = np.concatenate([np.zeros(int(lead * sr)), x, np.zeros(int(trail * sr))])
    return (x + 1e-4 * rng.standard_normal(len(x))).astype(np.float32)


def write(p: Path, x, sr=SR):
    p.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(p), x, sr)
    return p


# --------------------------------------------------------------------------------------------- acoustic measures
def test_acoustic_measures_timing_level_and_silence():
    m = acoustic.measure(tone(1.0, -20, lead=0.3, trail=0.5, gap=(0.4, 0.4)), SR)
    assert abs(m["lead_s_est"] - 0.3) <= 0.04 and abs(m["trail_s_est"] - 0.5) <= 0.04
    assert abs(m["max_internal_pause_s_est"] - 0.4) <= 0.04
    assert abs(m["active_level_dbfs"] - (-20)) < 1.0
    assert m["snr_db_est"] > 40 and not m["silent"]
    q = acoustic.measure(np.zeros(SR, np.float32), SR)
    assert q["silent"] and q["active_s_est"] == 0.0
    near = acoustic.measure(tone(1.0, -70), SR)                 # below the -60 dBFS silence floor
    assert near["silent"]
    clip = acoustic.measure(np.clip(tone(1.0, 0), -1, 1), SR)
    assert clip["clip_frac"] > 0.001


# --------------------------------------------------------------------------------------------- generation fixture
def _gen(tmp_path, n=30, cand_empty=0.5, quiet_prompt=False, missing=0):
    """A manifest with a good baseline and a candidate that loses part of its outputs."""
    rows = []
    write(tmp_path / "voices" / "v.wav", tone(4.0, -60 if quiet_prompt else -22, lead=0.05, trail=0.2))
    for i in range(n):
        for system in ("base", "cand"):
            empty = system == "cand" and i < int(cand_empty * n)
            x = np.zeros(int(0.8 * SR), np.float32) if empty else tone(0.5, -20, lead=0.1, trail=0.15)
            rel = f"wav/{system}_{i}.wav"
            if not (system == "cand" and i >= n - missing):
                write(tmp_path / rel, x)
            rows.append({"item": f"w{i}", "system": system, "seed": 11, "audio": rel, "lang": "sw",
                         "ipa": "kitabu", "condition": "isolated", "kind": "word", "voice_prompt": "voices/v.wav",
                         "hit_cap": False})
    m = tmp_path / "gen.jsonl"
    m.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return m


def _by(rep, test, group=None):
    return [r for r in rep["rows"] if r["test"] == test and (group is None or r["group"] == group)]


def test_regress_empty_outputs_fail_with_matched_pairs(tmp_path, capsys):
    m = _gen(tmp_path)
    out = tmp_path / "rep.json"
    code = main(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base", "--out", str(out),
                 "--quiet"])
    rep = json.loads(out.read_text())
    e = _by(rep, "gen.empty", "sw")[0]
    assert e["outcome"] == "FAIL" and e["rate"] == 0.5 and e["rate_ci95"][0] > 0.05
    assert e["compare"]["units"] == 30 and e["paired_interval_calibration"] == "NOT_CALIBRATED"
    assert rep["matching"]["matched"] == 30
    # recogniser-based gates without recognition records: nothing measured them -> UNSUPPORTED, never PASS / FAIL
    assert {r["outcome"] for r in _by(rep, "content.missing")} == {"UNSUPPORTED"}
    assert _by(rep, "speaker.preservation")[0]["outcome"] == "UNSUPPORTED"
    assert rep["sections"]["generation"] == "FAIL" and code == 1
    # the same inputs with the candidate equal to the baseline pass the audio gates
    rep2 = json.loads(_run_json(["regress", str(m), "--candidate-system", "base", "--baseline-system", "base"]))
    assert _by(rep2, "gen.empty", "sw")[0]["outcome"] in ("PASS", "INCONCLUSIVE")
    assert _by(rep2, "gen.empty", "sw")[0]["compare"]["verdict"] != "FAIL"


def _run_json(argv):
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main(argv + ["--format", "json"])
    return buf.getvalue()


def test_regress_exploratory_reports_without_promoting(tmp_path):
    m = _gen(tmp_path)
    rep = json.loads(_run_json(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base",
                                "--exploratory"]))
    assert rep["verdict"] == "INFO" and rep["would_be"] == "FAIL" and rep["exploratory"]
    assert main(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base", "--exploratory",
                 "--quiet"]) == 0


def test_missing_generated_audio_is_a_hard_integrity_failure(tmp_path):
    m = _gen(tmp_path, cand_empty=0.0, missing=2)
    rep = json.loads(_run_json(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base"]))
    r = _by(rep, "integrity.audio_missing")[0]
    assert r["outcome"] == "FAIL" and r["section"] == "integrity"
    assert any(f["check"] == "integrity.audio_missing" and f["level"] == "FAIL" for f in rep["findings"])
    assert rep["verdict"] == "FAIL"


def test_case_quiet_voice_prompt_is_an_input_defect(tmp_path):
    """case:quiet-voice-prompt: a near-silent prompt fails the prompt precondition gate."""
    m = _gen(tmp_path, cand_empty=0.0, quiet_prompt=True)
    rep = json.loads(_run_json(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base"]))
    assert _by(rep, "prompt.near_silent")[0]["outcome"] == "FAIL"
    assert rep["sections"]["preconditions"] == "FAIL"
    good = _gen(tmp_path / "ok", cand_empty=0.0)
    rep = json.loads(_run_json(["regress", str(good), "--candidate-system", "cand", "--baseline-system", "base"]))
    assert _by(rep, "prompt.near_silent")[0]["outcome"] == "PASS"


def test_case_cwd_relative_manifest(tmp_path, monkeypatch):
    """case:cwd-relative-manifest: paths written relative to a working directory, not to the manifest."""
    write(tmp_path / "data" / "a.wav", tone(0.5))
    sub = tmp_path / "manifests"
    sub.mkdir()
    (sub / "m.jsonl").write_text(json.dumps({"path": "data/a.wav", "duration": 0.7, "transcript": "a"}) + "\n")
    from stit import manifest as mf
    monkeypatch.chdir(tmp_path)                             # the directory the author ran from: the file exists
    _, fs = mf.load(str(sub / "m.jsonl"))
    assert any(f.check == "integrity.path_cwd_only" and f.level == "FAIL" for f in fs)
    monkeypatch.chdir(sub)                                  # from the manifest's own directory nothing resolves
    _, fs = mf.load(str(sub / "m.jsonl"))
    assert not any(f.check.startswith("integrity.path_") for f in fs)
    # generation manifests use the same check
    (sub / "g.jsonl").write_text(json.dumps({"item": "a", "system": "s", "audio": "data/a.wav"}) + "\n")
    monkeypatch.chdir(tmp_path)
    _, fs = genaudio.load(str(sub / "g.jsonl"))
    assert any(f.check == "integrity.path_cwd_only" for f in fs)


# --------------------------------------------------------------------------------------------- recognition
REC = {"name": "test-ctc", "version": "1", "weights_sha256": "0" * 64}


def test_recognition_window_leak_and_alignment():
    assert recognition.window("ninasemakitabu", "kitabu") == (0.0, True)
    d, first = recognition.window("pitabu", "kitabu")
    assert first is False and 0 < d < 0.35
    assert recognition.window("", "kitabu") == (1.0, False)
    assert recognition.leak("habarikitabu", "kitabu", "habari yako") > 0.3
    r = recognition.make("x", "s", REC, ["k", "i", "t", "a", "b"], [[0, .1], [.1, .2], [.2, .3], [.3, .4], [.4, .5]],
                         [.9, .8, .7, .9, .9])
    c = recognition.compare("kitabu", r)
    assert c["counts"]["del"] == 1 and c["ops"][-1]["op"] == "del" and c["ops"][0]["time"] == [0, .1]
    assert c["expected_g2p"] != c["observed_recognition"]          # two separate fields, never merged
    with pytest.raises(ValueError):
        recognition.make("x", "s", REC, ["k"], [[0, 1], [1, 2]])
    assert recognition.unemittable(["a", "k", "ɬ", "tʃ"], ["ǃ", "ǀ", "ɬ", "k", "tʃ"]) == ["ǃ", "ǀ"]


def _real_and_gen(tmp_path, n=25):
    words = [f"ka{c}u" for c in "bdfglmnprstvz"] + [f"mi{c}o" for c in "bdfglmnprstv"]
    real, gen, recs = [], [], []
    for i, w in enumerate(words[:n]):
        real.append({"item": f"r{i}", "system": "real", "audio": "x.wav", "lang": "sw", "ipa": w})
        recs.append(recognition.make(f"r{i}", "real", REC, list(w)))
        for system, hyp in (("base", w), ("cand", w if i % 2 else "")):
            gen.append({"item": f"w{i}", "system": system, "seed": 1, "audio": "x.wav", "lang": "sw", "ipa": w,
                        "condition": "isolated", "kind": "word", "key": f"w{i}#s1"})
            recs.append(recognition.make(f"w{i}#s1", system, REC, list(hyp)))
    for r in real:
        r["key"] = r["item"]
    return real, gen, recs


def test_case_content_gate_needs_real_speech_calibration(tmp_path):
    real, gen, recs = _real_and_gen(tmp_path)
    reg = recognition.calibrate(real, recs, min_n=20)
    cell = next(c for c in reg["cells"] if c["measure"] == "content_missing")
    assert cell["status"] == "validated" and cell["tests"]["clean_fp"]["rate"] == 0.0
    assert cell["tests"]["chance"]["gap"] >= 0.3
    o = recognition.observe(gen, recs)
    uni = genaudio.attempted(gen)
    spec = {"schema": "stit.suite/0", "tests": [t for t in regress.default_spec()["tests"]
                                                if t["id"] == "content.missing"]}
    rep = regress.run(spec, o, uni, reg, "cand", "base")
    r = _by(rep, "content.missing", "sw")[0]
    assert r["outcome"] == "FAIL" and r["chance_rate"] > 0.5
    # no cell for this language -> UNSUPPORTED, never a model result
    rep = regress.run(spec, o, uni, calibration.registry([]), "cand", "base")
    assert _by(rep, "content.missing", "sw")[0]["outcome"] == "UNSUPPORTED"
    # a cell that was never tested -> INCONCLUSIVE
    nt = calibration.registry([dict(cell, tests={}, status="not_tested")])
    rep = regress.run(spec, o, uni, nt, "cand", "base")
    assert _by(rep, "content.missing", "sw")[0]["outcome"] == "INCONCLUSIVE"


def test_case_unemittable_phones_are_unsupported():
    """case:unemittable-phones: a recogniser without click tokens can never judge clicks."""
    ev = recognition.evaluator(REC)
    reg = recognition.unsupported_cells(ev, "phone_emitted", "xh", ["a", "k", "ɬ"], ["ǃ", "ǀ", "ɬ"])
    assert {c["scope"]["feature"]: c["status"] for c in reg["cells"]} == {"ǃ": "rejected", "ǀ": "rejected"}
    ok, cell, why = calibration.lookup(reg, ev, "phone_emitted", ["representable"], lang="xh", feature="ǃ")
    assert not ok and calibration.derive(cell) == "rejected"
    # emitted in the vocabulary but never on real speech: rejected from the real-speech test
    rows = [{"ref": "ɬala", "hyp": ["l", "a", "l", "a"]}] * 25
    reg2 = recognition.emission_cells(ev, "xh", rows, ["ɬ"])
    c = reg2["cells"][0]
    assert c["status"] == "rejected" and c["tests"]["real_speech"]["recall"] == 0.0


# --------------------------------------------------------------------------------------------- inventory case
def test_case_tamil_geminate_orthography_rule():
    """case:tamil-geminate-label: the uncorrected labels give a finding, the corrected ones do not."""
    from stit.inventory import audit
    rules = json.loads((ROOT / "cases" / "inventory" / "ta_orthography.json").read_text())
    words = [("பற்றி", "pʌʈri", "pʌtri"), ("வெற்றி", "veʈri", "vetri"), ("குற்றம்", "kuʈrʌm", "kutrʌm"),
             ("பள்ளி", "pʌɭɭi", "pʌɭɭi"), ("மழை", "mʌɻaɪ", "mʌɻaɪ"), ("கண்", "kʌɳ", "kʌɳ"), ("பட்டம்", "pʌʈʈʌm", "pʌʈʈʌm")]

    def rows(fixed):
        return [{"lang": "ta", "key": f"{i}", "spelling": " ".join(w[0] for w in words),
                 "ipa": " ".join(w[2] if fixed else w[1] for w in words)} for i in range(30)]
    bad = audit(rows(False), orthography={k: v for k, v in rules.items() if not k.startswith("_")})
    good = audit(rows(True), orthography={k: v for k, v in rules.items() if not k.startswith("_")})
    hits = [f for f in bad["findings"] if f["group"] == "ta" and "ற்ற" in f["message"]]
    assert hits and hits[0]["triage"] == "INVESTIGATE"
    excess = [f for f in bad["findings"] if f["check"] == "inventory.count_excess"]
    assert excess and "ʈ/ɖ" in excess[0]["message"]                   # the retroflex count catches it too
    assert not [f for f in good["findings"] if f["group"] == "ta"]
    o = good["languages"]["ta"]["orthography"]
    assert o["rules"]["ற்ற"]["miss_share"] == 0.0 and o["count_rules"]["ள"]["excess_words"] == 0


# --------------------------------------------------------------------------------------------- scan, atlas
def test_scan_is_cached_and_resumable(tmp_path):
    rows = []
    for i in range(6):
        p = write(tmp_path / "a" / f"{i}.wav", tone(0.5, -20 - 10 * (i == 0)))
        rows.append({"path": str(p), "duration": 0.7, "transcript": "x", "lang": "xh" if i % 2 else "zu"})
    m = tmp_path / "m.jsonl"
    m.write_text("".join(json.dumps(r) + "\n" for r in rows + rows[:2]))     # repeated rows are measured once
    out = tmp_path / "scan"
    s1 = scan.scan(str(m), str(out), workers=1, limit=3, log=lambda _: None)
    assert s1["rows"] == 3
    s2 = scan.scan(str(m), str(out), workers=2, log=lambda _: None)
    assert s2["rows"] == 6 and s2["runtime"]["skipped_done"] == 3 and s2["runtime"]["measured_this_run"] == 3
    with open(out / "records.jsonl", "a") as f:                # a torn line from an interrupted run is ignored
        f.write('{"schema": "stit.scan/0", "pa')
    s3 = scan.scan(str(m), str(out), workers=1, log=lambda _: None)
    assert s3["runtime"]["measured_this_run"] == 0 and s3["rows"] == 6
    assert set(s3["by_lang"]) == {"xh", "zu"} and s3["all"]["errors"] == 0


def test_atlas_classes_single_language_and_thin_support():
    rows = [{"lang": "xh", "ipa": "ǃala kʰaɬa"}] * 150 + [{"lang": "hi", "ipa": "ʈaːl kala"}] * 150 + \
           [{"lang": "sw", "ipa": "kala"}] * 150
    a = atlas.build(rows, lang_min=100, thin=200)
    assert a["phones"]["k"]["n_langs_min"] == 2 and a["phones"]["k"]["initial_share"] == 1.0
    assert "ǃ" in a["single_language"] and "ɬ" in a["thin_support"]
    assert "click" in a["classes"] and "retroflex" in a["classes"] and "lateral_fricative" in a["classes"]
    c = atlas.compare(a, {"phones": {"k": {"tokens": a["phones"]["k"]["tokens"]}, "x": {"tokens": 1}}})
    assert c["identical_phones"] == 1 and c["only_b"] == ["x"]


# --------------------------------------------------------------------------------------------- capability discovery
def test_capabilities_cover_every_command_schema_and_runner():
    names = {c["name"] for c in capabilities.CAPABILITIES}
    sub = next(a for a in build_parser()._actions if a.__class__.__name__ == "_SubParsersAction")
    assert set(sub.choices) - names == set(), "a CLI command without a capability entry"
    src = " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "src" / "stit").rglob("*.py"))
    src += " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "examples" / "runners").glob("*.py"))
    schemas = set(re.findall(r"stit\.[a-z_]+/[0-9]+", src))
    assert schemas - names == set(), "a schema without a capability entry"
    runners = {f"examples/runners/{p.name}" for p in (ROOT / "examples" / "runners").glob("*.py")}
    assert runners - names == set()
    for c in capabilities.CAPABILITIES:
        assert c["kind"] in capabilities.KINDS and c["status"] in (capabilities.STABLE, capabilities.DEVCAL,
                                                                    capabilities.EXPERIMENTAL, capabilities.RESEARCH)
    rep = json.loads(_run_json(["capabilities", "--search", "retroflex"]))
    assert rep["count"] >= 1 and all("retroflex" in json.dumps(c, ensure_ascii=False).lower()
                                     for c in rep["capabilities"])


def test_runner_scripts_have_help():
    for p in ("phone_recognizer_runner.py", "hidden_state_probe_runner.py", "vad_runner.py", "omni_asr_runner.py"):
        r = subprocess.run([sys.executable, str(ROOT / "examples" / "runners" / p), "--help"], capture_output=True,
                           text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
        assert r.returncode == 0 and "usage" in r.stdout


# --------------------------------------------------------------------------------------------- later cases
def test_case_heldout_config_selection_is_rejected():
    """case:heldout-config-selection: a configuration chosen on the held-out data cannot validate a cell."""
    import random

    from stit import contrast
    rng = random.Random(3)
    toks = [{"cls": c, "value": rng.gauss(1.0 if c == "marked" else 0.0, 0.3), "word": f"w{i % 40}",
             "corpus": "AB"[i % 2], "context": "medial"} for i, c in enumerate(["marked", "plain"] * 100)]
    ev = contrast.evaluator("probe:L12")
    ok = contrast.validate(toks, ev, "score", "ta", "retroflex", selected_on="prespecified")
    bad = contrast.validate(toks, ev, "score", "ta", "retroflex", selected_on="heldout")
    assert {c["status"] for c in ok["cells"] if c["tests"]} == {"validated"}
    assert {c["status"] for c in bad["cells"] if c["tests"]} == {"rejected"}
    assert all(not c["tests"]["config_fixed_before_heldout"]["pass"] for c in bad["cells"] if c["tests"])


def _effect_obs(cand_rate, n=60):
    from stit import observation as O
    ev = {"name": "probe", "version": "1", "config_sha256": None, "weights_sha256": None}
    obs, uni = [], {}
    for i in range(n):
        k = f"w{i}#s1"
        uni[k] = {"lang": "ta", "condition": "novel_word", "unit": f"w{i}"}
        obs.append(O.make(k, "base", ev, "target_missed", True, lang="ta", cluster=f"w{i}"))
        obs.append(O.make(k, "cand", ev, "target_missed", i >= cand_rate * n, lang="ta", cluster=f"w{i}"))
    return obs, uni, ev


def test_case_no_effect_from_uncalibrated_evaluator_is_refused():
    """case:no-effect-from-uncalibrated: an effect gate gives no 'no effect' reading without a usable cell."""
    t = {"id": "acq.target", "section": "content", "measure": "target_missed", "evaluator": "probe", "by": "lang",
         "expect": "improvement", "needs": ["real_speech"], "min_n": 10,
         "compare": {"margin": 0.1, "min_units": 10, "min_items": 20}}
    spec = {"schema": "stit.suite/0", "tests": [t]}
    obs, uni, ev = _effect_obs(0.0)                       # the candidate never improves
    weak = calibration.registry([calibration.cell(ev, "target_missed", {"real_speech": {"auc": 0.72, "pass": False}},
                                                  lang="ta")])
    r = regress.run(spec, obs, uni, weak, "cand", "base")["rows"][0]
    assert r["outcome"] == "UNSUPPORTED" and r["conclusion"] == "refused"
    r = regress.run(spec, obs, uni, None, "cand", "base")["rows"][0]
    assert r["conclusion"] == "refused"
    good = calibration.registry([calibration.cell(ev, "target_missed", {"real_speech": {"auc": 0.99, "pass": True}},
                                                  lang="ta")])
    r = regress.run(spec, obs, uni, good, "cand", "base")["rows"][0]
    assert r["outcome"] == "FAIL" and r["conclusion"] == "no_effect"
    obs2, uni2, _ = _effect_obs(0.6)                       # 60 % of the target words now realised
    r = regress.run(spec, obs2, uni2, good, "cand", "base")["rows"][0]
    assert r["outcome"] == "PASS" and r["conclusion"] == "effect_shown"
    with pytest.raises(ValueError):
        regress.run({"schema": "stit.suite/0", "tests": [dict(t, needs=[])]}, obs, uni, good, "cand", "base")


def test_preflight_fails_on_hard_integrity_and_speaker_overlap(tmp_path):
    from stit import preflight
    for i in range(4):
        write(tmp_path / f"a{i}.wav", tone(0.5))
    tr = [{"audio": f"a{i}.wav", "duration": 0.7, "ipa": "pʌʈri", "text": "பற்றி", "language": "ta",
           "speaker": f"s{i % 2}"} for i in range(3)]
    ev = [{"audio": "a3.wav", "duration": 0.7, "ipa": "kʌɳ", "text": "கண்", "language": "ta", "speaker": "s9"}]
    (tmp_path / "train.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in tr))
    (tmp_path / "eval.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ev))
    from stit.manifest import GroupRule
    rule = GroupRule(field_map={"path": "audio", "transcript": "ipa"})
    rules = str(ROOT / "cases" / "inventory" / "ta_orthography.json")
    ro = [{"name": "ta retroflex probe", "evaluator": {"name": "probe", "version": "1"}, "measure": "score",
           "lang": "ta", "feature": "ɭ|l"}]
    ok = preflight.run(str(tmp_path / "train.jsonl"), str(tmp_path / "eval.jsonl"), rule, orthography=rules,
                       readout_spec=ro)
    assert not ok["hard_fail"] and ok["readouts"][0]["status"] == "INCONCLUSIVE_IN_ADVANCE"
    assert ok["labels"]["ta"]["orthography"]["ட"]["excess_words"] == 3
    ev[0]["speaker"] = "s0"                                 # a training speaker in eval
    ev.append({"audio": "missing.wav", "duration": 0.7, "ipa": "a", "language": "ta", "speaker": "s9"})
    (tmp_path / "eval.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ev))
    bad = preflight.run(str(tmp_path / "train.jsonl"), str(tmp_path / "eval.jsonl"), rule)
    checks = {f["check"] for f in bad["findings"] if f["level"] == "FAIL"}
    assert bad["hard_fail"] and "preflight.speaker_overlap" in checks
    assert main(["preflight", str(tmp_path / "train.jsonl"), "--valid", str(tmp_path / "eval.jsonl"),
                 "--field-map", "path=audio,transcript=ipa", "--quiet"]) == 1


def test_prompt_leak_calibration_from_planted_echo():
    from stit import faults
    y, rec = faults.prepend_echo(np.ones(10, np.float32), 10, np.zeros(5, np.float32), gap_s=0.2)
    assert len(y) == 17 and rec["fault"] == "prepend_echo"
    neg, pos, recs = [], [], []
    for i in range(12):
        w = ["kitabu", "nyumba", "rafiki"][i % 3]
        for system, hyp in (("real", w), ("echo", "habariyakoasubuhi" + w)):
            row = {"item": f"r{i}", "system": system, "key": f"r{i}", "lang": "sw", "ipa": w,
                   "voice_prompt": "p.wav"}
            (neg if system == "real" else pos).append(row)
            recs.append(recognition.make(f"r{i}", system, REC, list(hyp)))
    recs.append(recognition.make("p.wav", "prompt", REC, list("habariyakoasubuhi")))
    reg = recognition.calibrate_leak(neg, pos, recs)
    c = reg["cells"][0]
    assert c["status"] == "validated" and c["tests"]["sensitivity"]["rate"] == 1.0


def test_vad_segments_hysteresis_and_minimums():
    import importlib.util
    spec = importlib.util.spec_from_file_location("vad_runner", ROOT / "examples" / "runners" / "vad_runner.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    pr = [0.1] * 10 + [0.9] * 20 + [0.4] * 2 + [0.9] * 10 + [0.1] * 2 + [0.9] * 3 + [0.1] * 10
    segs = m.segments(pr)              # 0.4 stays speech (hysteresis); a 64 ms gap is filled, so one segment
    assert len(segs) == 1 and abs(segs[0][0] - 0.32) < 1e-9 and abs(segs[0][1] - 47 * 0.032) < 1e-9


def test_speaker_similarity_pair_cell():
    ev = {"name": "spk", "version": "1"}
    same, diff = [0.8 + 0.001 * i for i in range(40)], [0.3 + 0.002 * i for i in range(40)]
    c = calibration.pair_cell(ev, "speaker_sim", same, diff, lang="en")
    assert c["status"] == "validated" and 0.3 < c["threshold"] <= 0.8
    weak = calibration.pair_cell(ev, "speaker_sim", [0.5] * 40, [0.5] * 40, lang="en")
    assert weak["status"] == "rejected"
    assert calibration.pair_cell(ev, "speaker_sim", [0.9] * 5, [0.1] * 5)["status"] == "not_tested"


# --------------------------------------------------------------------------------------------- orthographic ASR
ASR = {"name": "test-ctc-asr", "version": "1", "weights_sha256": "1" * 64}
SENT = ["the cat sat on the warm mat today", "a small boat crossed the quiet river", "we planted three tall trees",
        "she wrote a long letter home", "the train left before noon again", "children played near the old well"]


def _asr_set(n=12):
    from stit import asrtext
    rows, recs = [], []
    for i in range(n):
        ref, other = SENT[i % len(SENT)], SENT[(i + 1) % len(SENT)]
        w = ref.split()
        hyps = {"real": ref, "cut_tail": " ".join(w[: int(len(w) * 0.6)]),
                "repeat_tail": ref + " " + " ".join(w[-3:]), "prepend_echo": " ".join(other.split()[:4]) + " " + ref}
        for system, hyp in hyps.items():
            row = {"item": f"s{i}", "key": f"s{i}", "system": system, "lang": "en", "text": ref,
                   "prompt_text": other, "kind": "sentence"}
            if system != "real":
                row["fault"] = system
            rows.append(row)
            recs.append({"schema": asrtext.SCHEMA, "item": f"s{i}", "system": system, "asr": ASR,
                         "status": "MEASURED", "reason": "", "text": hyp.upper() + ".", "words": None})
    return rows, recs


def test_asr_text_measures_and_family_separation():
    from stit import asrtext
    assert asrtext.wer_cer("The cat sat.", "the cat sat") == (0.0, 0.0)
    assert asrtext.wer_cer("the cat sat", "the cat")[0] == round(1 / 3, 4)
    assert asrtext.extra_head("the cat sat on the mat", "hello there friend the cat sat on the mat")[2] is True
    assert asrtext.extra_head("the cat sat on the mat", "the cat sat on the mat")[2] is False
    assert asrtext.prompt_leak("good morning to you the cat sat", "the cat sat", "good morning to you all") > 0.4
    bad = {"schema": asrtext.SCHEMA, "item": "x", "system": "s", "asr": ASR, "status": "MEASURED", "text": "a",
           "phones": ["a"]}
    assert any("never phones" in p for p in asrtext.validate(bad))          # ASR text is never a phone observation
    rows, recs = _asr_set()
    o = asrtext.observe(rows, recs)
    names = {x["measure"] for x in o}
    assert {"asr_wer", "asr_cer", "asr_extra_head", "asr_prompt_leak_flag", "tail_missing", "tail_repeat"} <= names
    assert not names & {"content_missing", "first_phone_bad", "per"}       # no phone-family measure from text
    up = {x["evaluator"]["name"]: x["evaluator"]["upstream"][0]["name"] for x in o}
    assert up == {"asr_text": "test-ctc-asr", "text_content": "test-ctc-asr"}


def test_asr_calibration_with_planted_faults_and_gates():
    from stit import asrtext
    rows, recs = _asr_set()
    reg = asrtext.calibrate([r for r in rows if "fault" not in r], [r for r in rows if "fault" in r], recs)
    st = {c["measure"]: c for c in reg["cells"]}
    assert st["tail_missing"]["status"] == "validated" and st["tail_missing"]["tests"]["sensitivity"]["rate"] >= 0.7
    assert st["tail_repeat"]["status"] == "validated" and st["asr_extra_head"]["status"] == "validated"
    assert st["asr_prompt_leak_flag"]["tests"]["clean_fp"]["rate"] == 0.0
    gen = [dict(r, system={"real": "base", "cut_tail": "cand"}[r["system"]], item=r["item"])
           for r in rows if r["system"] in ("real", "cut_tail")]
    grecs = [dict(x, system={"real": "base", "cut_tail": "cand"}[x["system"]]) for x in recs
             if x["system"] in ("real", "cut_tail")]
    o = asrtext.observe(gen, grecs)
    uni = genaudio.attempted([dict(r, key=r["key"]) for r in gen])
    spec = {"schema": "stit.suite/0", "tests": [t for t in regress.default_spec()["tests"]
                                                if t["id"] == "asr.missing_tail"]}
    r = regress.run(spec, o, uni, reg, "cand", "base")["rows"][0]
    assert r["outcome"] == "FAIL" and r["section"] == "content_asr"
    r = regress.run(spec, o, uni, None, "cand", "base")["rows"][0]
    assert r["outcome"] == "UNSUPPORTED"                                   # an uncalibrated language: no verdict


def test_omni_runner_decode_words_times_confidence():
    import importlib.util
    spec = importlib.util.spec_from_file_location("omni", ROOT / "examples" / "runners" / "omni_asr_runner.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    tok = {0: "<s>", 4: " ", 5: "h", 6: "i", 7: "o"}
    ids = [0, 5, 5, 6, 0, 4, 4, 7, 0, 0]
    lg = np.full((len(ids), 8), -10.0)
    for t, k in enumerate(ids):
        lg[t, k] = 10.0
    d = m.decode(lg, tok)
    assert d["text"] == "hi o" and d["words"][0]["t0"] == 0.02 and d["words"][0]["t1"] == 0.08
    assert d["words"][1]["w"] == "o" and d["mean_confidence"] > 0.99
    assert m.frames_for(16000) == 49


def test_asr_cascade_selection_and_comparison():
    from stit import asrtext
    rows, recs = _asr_set(6)
    rows = [r for r in rows if r["system"] == "real"]
    recs = [dict(x, mean_confidence=0.95) for x in recs if x["system"] == "real"]
    recs[0] = dict(recs[0], mean_confidence=0.5)                       # an uncertain first pass
    recs[1] = dict(recs[1], text="")                                    # an empty one
    assert asrtext.uncertain(rows[0], recs[0]) and asrtext.uncertain(rows[1], recs[1])
    assert asrtext.uncertain(rows[2], recs[2]) == []
    second = [dict(x, text=rows[i]["text"]) for i, x in enumerate(recs)]  # the large model gets them right
    c = asrtext.cascade_compare(rows, recs, second)
    assert c["groups"]["uncertain"]["items"] == 2 and c["groups"]["uncertain"]["items_with_a_changed_flag"] == 1
    assert c["groups"]["certain"]["items_with_a_changed_flag"] == 0


# --------------------------------------------------------------------------------------------- segmenter contract
def _base_only(s):
    import unicodedata as U
    return [c for c in U.normalize("NFD", s) if not U.combining(c) and U.category(c) not in ("Lm", "Sk")]


def test_case_segmenter_drops_contrastive_modifier():
    """case:segmenter-drops-modifier: a segmenter that maps tˤ to t FAILS, with the lost mark and token counts."""
    from stit import contrast, segcheck
    inv = {"t": 1000, "tˤ": 50, "kʼ": 20, "k": 300, "ã": 7, "a": 900, "ᵻ": 3}
    rep = segcheck.check(_base_only, inv, "base_only")
    assert rep["verdict"] == "FAIL"
    t = next(c for c in rep["collapses"] if c["segment"] == ["t"])
    assert t["into"] == "t" and t["tokens_merged"] == 50 and "ˤ" in t["marks_lost"]["tˤ"][0]
    marks = {m["mark"].split()[0]: m["tokens"] for m in rep["marks"]}
    assert marks["ˤ"] == 50 and marks["ʼ"] == 20 and marks["̃"] == 7
    good = segcheck.check(lambda s: [s], inv, "identity")
    assert good["verdict"] == "PASS" and not good["collapses"]
    assert segcheck.refuses(_base_only, "tˤ", "t") and segcheck.refuses(lambda s: [s], "tˤ", "t") is None
    toks = [{"cls": c, "value": float(i % 2 == 0) + (1.0 if c == "marked" else 0.0), "word": f"w{i % 30}",
             "corpus": "AB"[i % 2], "context": "x"} for i, c in enumerate(["marked", "plain"] * 60)]
    reg = contrast.validate(toks, contrast.evaluator("cue"), "m", "kab", "pharyngeal", segmenter=_base_only,
                            pair=("tˤ", "t"))
    assert {c["status"] for c in reg["cells"] if c["tests"]} == {"rejected"}


def test_segmenter_check_cli_with_command(tmp_path):
    m = tmp_path / "m.jsonl"
    m.write_text(json.dumps({"path": "a.wav", "duration": 1, "transcript": "tˤat ta"}, ensure_ascii=False) + "\n")
    script = tmp_path / "seg.py"
    script.write_text("import sys, unicodedata as U\n"
                      "for line in sys.stdin:\n"
                      "    print(' '.join(c for c in U.normalize('NFD', line.strip())\n"
                      "                   if not U.combining(c) and U.category(c) not in ('Lm', 'Sk')))\n")
    cmd = f"{sys.executable} {script}"
    out = tmp_path / "rep.json"
    assert main(["segmenter-check", "--segmenter-cmd", cmd, "--manifest", str(m), "--out", str(out), "--quiet"]) == 1
    rep = json.loads(out.read_text())
    assert rep["collapses"][0]["phones"] == ["t", "tˤ"]


# --------------------------------------------------------------------------------------------- coverage levels
def test_atlas_three_coverage_levels_and_label_value_suspect():
    """case:label-is-not-a-sound: label exposure alone never implies acoustic or generative coverage."""
    rows = [{"lang": "ko", "ipa": "t͡ɕoɾiqɛsoqto hɐqi"}] * 200 + [{"lang": "sw", "ipa": "kitabu"}] * 200
    a = atlas.build(rows)
    q = a["phones"]["q"]["coverage"]
    assert q["label"]["status"] == "present" and q["acoustic"]["status"] == "not_verified"
    assert q["generative"]["status"] == "not_measured" and a["coverage_levels"]["known"] == ["label"]
    lines = atlas.text_lines(a, lambda rows, cols: [])
    assert lines[0].startswith("ONLY LEVEL (a) IS KNOWN")
    ev = {"name": "probe", "version": "1"}
    reg = calibration.registry([calibration.cell(ev, "score", {"real_speech": {"pass": True}}, lang="sw",
                                                 feature="k")])
    cite = {"evaluator": ev, "measure": "score", "scope": {"lang": "sw", "feature": "k"}}
    evidence = [{"level": "acoustic", "phone": "k", "lang": "sw", "status": "verified", "n": 250, "cell": cite},
                {"level": "acoustic", "phone": "q", "lang": "ko", "status": "verified", "n": 9,
                 "cell": dict(cite, scope={"lang": "ko", "feature": "q"})},          # no such cell: downgraded
                {"level": "generative", "phone": "k", "lang": "sw", "status": "shown", "n": 40, "cell": cite}]
    b = atlas.build(rows, evidence=evidence, registry=reg,
                    reference={"ko": {"phonemes": ["k", "ɡ", "t", "ɾ", "s", "h", "t͡ɕ", "kʰ", "k͈", "i", "ɛ", "o", "ɐ"]}})
    k = b["phones"]["k"]["coverage"]
    assert k["acoustic"]["status"] == "verified" and k["generative"]["status"] == "shown"
    qa = b["phones"]["q"]["coverage"]["acoustic"]
    assert qa["status"] == "not_verified" and qa["by_lang"]["ko"]["reason"]
    sus = [f for f in b["findings"] if f["check"] == "atlas.label_value_suspect"]
    assert [f["group"] for f in sus] == ["ko"] and b["phones"]["q"]["label_value_suspect"]
    assert atlas.text_lines(b, lambda rows, cols: [])[0].startswith("coverage levels with evidence")


def test_filter_at_scoring_time_and_declared_cross_backbone(tmp_path):
    """case:filter-not-derived-plan and case:declared-cross-backbone."""
    m = _gen(tmp_path, n=12, cand_empty=0.5)
    (tmp_path / "ids.txt").write_text("w0\nw1\nw2\nw3\n")
    rep = json.loads(_run_json(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base",
                                "--filter", str(tmp_path / "ids.txt")]))
    assert rep["matching"]["keys"] == 4 and rep["comparison"]["filter_items"] == 4
    assert any(i["path"].endswith("ids.txt") for i in rep["header"]["inputs"])          # the filter is recorded
    rows = [json.loads(x) for x in m.read_text().splitlines()]
    for r in rows:
        r["settings"] = {"base_model_sha256": "a" * 64 if r["system"] == "base" else "b" * 64}
    m.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert main(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base", "--quiet"]) == 3
    rep = json.loads(_run_json(["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base",
                                "--cross-backbone"]))
    assert rep["comparison"]["type"] == "cross-backbone (declared)"


# --------------------------------------------------------------------------------------------- segmentation contract
MARKED = ["tʰ", "bʱ", "kʼ", "tʲ", "kʷ", "lˠ", "tˤ", "ã", "n̩", "r̝", "r̝̊", "t̪", "ç", "ä", "ǃʰ", "ǃʱ", "ᵑǃ", "ᶢǃ", "tː",
          "aˑ", "t͡ʃ", "k͡p", "ⁿd", "ɫ", "ɲ̊", "ə̃", "e̞", "ɛ̰", "ɔ̤", "dˤː", "ŋ̩", "t͡sʼ", "ᵑǃʰ"]


def test_contract_keeps_every_mark_and_round_trips():
    from stit import segmentation as SEG
    for m in MARKED:
        segs = SEG.segment_word(f"a{m}a")
        assert segs == ["a", unicodedata.normalize("NFC", m), "a"], (m, segs)
        assert "".join(segs) == unicodedata.normalize("NFC", f"a{m}a")
    assert SEG.segment_word("ˈa˥tʰa˩") == ["ˈ", "a", "˥", "tʰ", "a", "˩"]        # stress and tone: own items
    assert SEG.segment_word(unicodedata.normalize("NFD", "ça")) == ["ç", "a"]    # NFD input, NFC segments
    assert SEG.segments("aⁿda ᵑǃa") == ["a", "ⁿd", "a", "ᵑǃ", "a"]


def test_contract_equivalences_are_explicit_and_recorded():
    from stit import segmentation as SEG
    assert SEG.segments("ˈɡaːt͡ʃ˥") == ["ˈ", "ɡ", "aː", "t͡ʃ", "˥"]
    assert SEG.segments("ˈgaːt͡ʃ˥", ["ascii_g", "ignore_length", "untie", "ignore_tone", "ignore_stress"]) == \
        ["ɡ", "a", "tʃ"]
    assert SEG.segments("bʱa", ["strip_marks:ʱ"]) == ["b", "a"]
    assert SEG.contract_header(["untie"]) == {"segmentation": "stit.ipa-seg/1", "equivalences": ["untie"]}
    with pytest.raises(ValueError):
        SEG.segments("a", ["forgive_everything"])
    assert SEG.recogniser_blind_marks(["kʰ", "a", "tʲ"], ["kʰ", "bʱ", "tʲ", "kʼ"]) == "ʱʼ"


def test_contract_keeps_the_collapsed_real_inventories_distinct():
    """The groups a base-letter scorer merged in real label inventories stay distinct; deleted symbols stay present."""
    from stit import segcheck
    from stit import segmentation as SEG
    d = json.loads((ROOT / "tests" / "data" / "collapsed_inventory.json").read_text(encoding="utf-8"))
    for group in d["collapsed_groups"]:
        nfc = {unicodedata.normalize("NFC", p) for p in group}
        assert len({tuple(SEG.segment_word(f"a{p}a")) for p in nfc}) == len(nfc), group
    for p in d["deleted"]:
        assert unicodedata.normalize("NFC", p) in "".join(SEG.segment_word(f"a{p}a"))
    inv = {unicodedata.normalize("NFC", p): 1 for g in d["collapsed_groups"] for p in g}
    rep = segcheck.check(lambda s: SEG.segment_word(s), inv, "contract")
    assert rep["verdict"] == "PASS"
    diff = segcheck.contract_diff(_base_only, sorted(inv))
    assert diff["by_kind"].get("drops") and diff["agree"] < len(inv)
    assert segcheck.contract_diff(SEG.segment_word, sorted(inv))["disagreements"] == []


def test_recognition_comparison_uses_the_contract():
    rec = recognition.make("x", "s", REC, ["a", "tʃ", "a", "kʰ"])
    c = recognition.compare("at͡ʃakʰ", rec)
    assert c["counts"]["per"] == 0.0 and c["segmentation"] == "stit.ipa-seg/1" and "untie" in c["equivalences"]
    c2 = recognition.compare("at͡ʃak", rec)                         # aspiration is no longer forgiven
    assert c2["counts"]["sub"] == 1
    assert recognition.window(["k", "a"], "kʰa")[0] > 0                   # nor in the window match


def test_rescore_stops_forgiving_marked_phones():
    from stit import rescore
    results = {"records": [{"condition": "teacher@heldout", "filename": "f1", "seed": 1, "language": "hi",
                            "ipa": "kʰaːnaː"},
                           {"condition": "enc@heldout", "filename": "f1", "seed": 1, "language": "hi",
                            "ipa": "kʰaːnaː"}],
               "references": [{"filename": "f1", "language": "hi", "ipa": "kʰaːnaː"}]}
    per = {"items": [{"condition": "teacher@heldout", "filename": "f1", "seed": 1, "edits": 0, "ref_len": 6},
                     {"condition": "enc@heldout", "filename": "f1", "seed": 1, "edits": 0, "ref_len": 6}],
           "real_speech_floor": {"hi": {"per": 0.0}}}
    recs = [recognition.make("teacher@heldout|f1|1", "gen", REC, ["kʰ", "aː", "n", "aː"]),
            recognition.make("enc@heldout|f1|1", "gen", REC, ["k", "aː", "n", "aː"]),      # aspiration lost
            recognition.make("ref|f1", "real", REC, ["kʰ", "aː", "n", "aː"])]
    rep = rescore.rescore(results, per, recs, ["kʰ", "k", "aː", "n"], "teacher")
    rows = {(r["condition"], r["language"]): r for r in rep["rows"]}
    assert rows[("enc@heldout", "hi")]["per_old"] == 0.0 and rows[("enc@heldout", "hi")]["per_new"] > 0
    assert rows[("teacher@heldout", "hi")]["per_new"] == 0.0
    assert rep["differences"][0]["diff_new"] > rep["differences"][0]["diff_old"]
    blind = rescore.rescore({"records": [], "references": [{"filename": "g", "language": "xh", "ipa": "ǃʰa"}]},
                            None, [recognition.make("ref|g", "real", REC, ["a"])], ["a", "k"], None)
    assert "ʰ" in blind["recogniser_blind_marks"] and blind["rows"][0]["unsupported_positions"] == 1
