"""Prompt-target training contract (stit training-contract) and the backbone-adaptation readout requirements of
stit regress: case:replay-self-prompt, case:mixed-relation-in-role, case:adapter-readout-without-preservation.
Synthetic fixtures only (sine-tone audio generated here, placeholder paths in cases/)."""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from stit import calibration, regress
from stit import observation as O
from stit import training_contract as TC
from stit.cli import main

SR = 16000
ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "cases"


def _json(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(argv + ["--format", "json"])
    return json.loads(buf.getvalue()), code


def _wav(p: Path, seconds: float, pauses=(), f=220.0):
    """A tone over the whole file except the (start, end) pauses (digital near-silence)."""
    p.parent.mkdir(parents=True, exist_ok=True)
    t = np.arange(int(seconds * SR)) / SR
    x = 0.2 * np.sin(2 * np.pi * f * t)
    for a, b in pauses:
        x[(t >= a) & (t < b)] = 0.0
    x = (x + 1e-5 * np.random.default_rng(0).standard_normal(len(x))).astype(np.float32)
    sf.write(str(p), x, SR)
    return p


def _manifest(p: Path, rows: list) -> Path:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def _rels(cls):
    return [c["relation"] for c in cls]


# --------------------------------------------------------------------------------------------- classification
def test_relation_classes_from_paths_intervals_and_speakers(tmp_path):
    rows = [
        {"filename": "a.wav", "prompt_audio": "a.wav", "speaker": "s1", "language": "aa", "ipa": "ka"},  # whole
        {"filename": "a.wav", "prompt_audio": "a.wav", "speaker": "s1", "language": "aa", "ipa": "ka",
         "prompt_start": 0, "prompt_end": 5, "target_start": 0, "duration": 8},                     # inside target
        {"filename": "a.wav", "prompt_audio": "a.wav", "speaker": "s1", "language": "aa", "ipa": "ka",
         "prompt_end": 5, "target_start": 5.0, "duration": 3},                                       # continuation
        {"filename": "a.wav", "prompt_audio": "a.wav", "speaker": "s1", "language": "aa", "ipa": "ka",
         "prompt_start": 6, "prompt_end": 8, "target_start": 0, "duration": 5},                     # reversed
        {"filename": "a.wav", "prompt_audio": "b.wav", "speaker": "s1", "language": "aa", "ipa": "ka"},  # via row
        {"filename": "b.wav", "prompt_audio": "c.wav", "speaker": "s1", "prompt_speaker": "s9", "language": "aa",
         "ipa": "ka"},                                                                               # different
        {"filename": "c.wav", "prompt_audio": "zz.wav", "speaker": "s9", "language": "aa", "ipa": "ka"},  # unknown
        {"filename": "d.wav", "language": "aa", "ipa": "ka"},                                       # no prompt
        {"filename": "e.wav", "speaker": "s1", "self_prompt": True, "language": "aa", "ipa": "ka"},  # declared
        {"filename": "e.wav", "prompt_audio": "e.wav", "language": "aa", "ipa": "ka", "prompt_end": 4},  # no target iv
    ]
    m = _manifest(tmp_path / "m.jsonl", rows)
    rep, cls = TC.run(str(m), audio=False)
    assert _rels(cls) == ["overlapping", "overlapping", "continuation", "reversed_segments",
                          "independent_same_speaker", "different_speaker", "unknown", "no_prompt", "overlapping",
                          "unknown"]
    assert cls[2]["gap_s"] == 0.0 and cls[2]["prompt_s"] == 5.0 and cls[2]["target_s"] == 3.0
    assert "inside" in cls[1]["reason"]
    assert rep["verdict"] == "FAIL"                  # overlapping and different_speaker fail the backbone policy
    lv = {f["check"]: f["level"] for f in rep["findings"]}
    assert lv["relation.overlapping"] == "FAIL" and lv["relation.different_speaker"] == "FAIL"
    assert lv["relation.unknown"] == "NOT_MEASURED" and lv["relation.reversed_segments"] == "WARNING"
    assert "relation.no_prompt" not in lv
    assert {c["check"]: c["outcome"] for c in rep["checks"]}["audio_measures"] == "UNSUPPORTED"
    assert rep["mode"] == "manifest-only" and rep["not_measured"]
    # the evaluation policy allows a different-speaker prompt; unknown is still never a pass
    rep_e, _ = TC.run(str(m), policy="evaluation", audio=False)
    assert not any(f["check"] == "relation.different_speaker" for f in rep_e["findings"])
    with pytest.raises(ValueError):
        TC.run(str(m), allow=["unknown"], audio=False)


def test_unknown_relations_are_never_a_pass(tmp_path):
    m = _manifest(tmp_path / "m.jsonl", [{"filename": f"x{i}.wav", "prompt_audio": f"p{i}.wav", "language": "aa",
                                          "ipa": "ka"} for i in range(4)])
    rep, code = _json(["training-contract", str(m), "--manifest-only"])
    assert rep["relations"]["unknown"] == 4 and rep["verdict"] == "NOT_MEASURED" and code == 1
    assert {c["check"]: c["outcome"] for c in rep["checks"]}["speaker"] == "INCONCLUSIVE"


def test_configurable_field_names(tmp_path):
    m = _manifest(tmp_path / "m.jsonl", [{"wav": "a.wav", "ref": "a.wav", "spk": "s", "loc": "aa", "txt": "ka",
                                          "p_end": 4.0, "t_start": 4.0, "t_dur": 2.0, "kind": "replay"}])
    _, cls = TC.run(str(m), {"target": "wav", "prompt": "ref", "speaker": "spk", "language": "loc",
                             "transcript": "txt", "prompt_end": "p_end", "target_start": "t_start",
                             "duration": "t_dur", "role": "kind"}, audio=False)
    assert cls[0]["relation"] == "continuation" and cls[0]["role"] == "replay" and cls[0]["lang"] == "aa"
    with pytest.raises(ValueError):
        TC.fields({"nonsense": "x"})


# --------------------------------------------------------------------------------------------- audio mode
def test_audio_mode_content_identity_cut_and_duration(tmp_path):
    _wav(tmp_path / "rec.wav", 8.0, pauses=[(4.9, 5.2)])
    (tmp_path / "copy.wav").write_bytes((tmp_path / "rec.wav").read_bytes())
    _wav(tmp_path / "other.wav", 3.0, f=330.0)
    rows = [
        {"filename": "rec.wav", "prompt_audio": "copy.wav", "speaker": "s", "language": "aa", "ipa": "ka"},
        {"filename": "rec.wav", "prompt_audio": "rec.wav", "speaker": "s", "language": "aa", "ipa": "kata",
         "prompt_end": 5.05, "target_start": 5.05},                                   # cut at a pause
        {"filename": "rec.wav", "prompt_audio": "rec.wav", "speaker": "s", "language": "aa", "ipa": "kata",
         "prompt_end": 3.0, "target_start": 3.0, "duration": 8.0},                    # cut in speech, too long
        {"filename": "rec.wav", "prompt_audio": "other.wav", "speaker": "s", "language": "aa", "ipa": "ka"},
        {"filename": "other.wav", "speaker": "s", "language": "aa", "ipa": "ka"},
    ]
    m = _manifest(tmp_path / "m.jsonl", rows)
    rep, cls = TC.run(str(m), audio=True)
    assert cls[0]["relation"] == "overlapping" and "sha256" in cls[0]["reason"]
    assert cls[1]["relation"] == "continuation" and cls[1]["cut_in_speech_est"] is False
    assert abs(cls[1]["target_s"] - 2.95) < 1e-6                    # the target end taken from the file
    assert cls[2]["cut_in_speech_est"] is True
    assert "transcript.duration_exceeds_recording_heuristic" in cls[2]["flags"]
    assert cls[3]["relation"] == "independent_same_speaker"
    lv = {f["check"]: f["level"] for f in rep["findings"]}
    assert lv["boundary.cut_in_speech_est"] == "WARNING"
    assert lv["transcript.duration_exceeds_recording_heuristic"] == "WARNING"
    assert "HEURISTIC" in next(f["message"] for f in rep["findings"]
                               if f["check"] == "transcript.duration_exceeds_recording_heuristic")
    assert "estimate" in next(f["message"] for f in rep["findings"] if f["check"] == "boundary.cut_in_speech_est")
    assert rep["mode"] == "audio" and not rep["not_measured"]
    # a missing audio file is a hard integrity failure in audio mode
    _manifest(tmp_path / "m2.jsonl", [{"filename": "nope.wav", "language": "aa", "ipa": "ka"}])
    rep2, _ = TC.run(str(tmp_path / "m2.jsonl"), audio=True)
    assert any(f["check"] == "integrity.audio_missing" and f["level"] == "FAIL" for f in rep2["findings"])


def test_transcript_heuristics_warn_never_fail(tmp_path):
    rows = [{"filename": "r.wav", "language": "aa", "ipa": "ka ta ma la", "speaker": "s"},
            {"filename": "r.wav", "prompt_audio": "r.wav", "language": "aa", "ipa": "ka ta ma la",
             "prompt_end": 2.0, "target_start": 2.0, "duration": 2.0, "speaker": "s"},
            {"filename": "q.wav", "prompt_audio": "q.wav", "language": "aa", "ipa": "ka ta ma la",
             "prompt_ipa": "ka ta", "prompt_end": 2.0, "target_start": 2.0, "duration": 2.0, "speaker": "s"}]
    rows += [{"filename": f"n{i}.wav", "prompt_audio": "r.wav", "language": "aa", "ipa": "kata", "duration": 2.0,
              "speaker": "s"} for i in range(8)]
    rows.append({"filename": "fast.wav", "prompt_audio": "r.wav", "language": "aa", "ipa": "katamalakatamala" * 2,
                 "duration": 2.0, "speaker": "s"})
    rep, cls = TC.run(str(_manifest(tmp_path / "m.jsonl", rows)), audio=False)
    assert "transcript.same_as_prompt_heuristic" in cls[1]["flags"]
    assert "transcript.includes_prompt_heuristic" in cls[2]["flags"]
    assert "transcript.rate_outlier_heuristic" in cls[-1]["flags"]
    tf = [f for f in rep["findings"] if f["check"].startswith("transcript.")]
    assert tf and all(f["level"] == "WARNING" and "HEURISTIC" in f["message"] for f in tf)


# --------------------------------------------------------------------------------------------- permanent cases
def test_case_replay_self_prompt_and_rebuilt_rows(tmp_path):
    """case:replay-self-prompt: replay rows whose prompt is the target recording FAIL; rebuilt as prompt = start,
    target = rest, the same rows are continuation and pass."""
    rep, code = _json(["training-contract", str(CASES / "training_contract" / "replay_mixed_self_prompt.jsonl"),
                       "--manifest-only", "--rows-out", str(tmp_path / "rows.jsonl")])
    assert code == 1 and rep["verdict"] == "FAIL" and rep["relations"]["overlapping"] == 9
    by = {(r["role"], r["lang"]): r for r in rep["composition"]}
    assert all(by[("replay", lg)]["overlapping_share"] == 1.0 for lg in ("aa", "bb", "cc"))
    rows = [json.loads(x) for x in (tmp_path / "rows.jsonl").read_text().splitlines()]
    assert len(rows) == 18 and {r["relation"] for r in rows if r["lang"] == "aa"} == {"overlapping"}
    assert main(["training-contract", str(CASES / "training_contract" / "replay_mixed_self_prompt.jsonl"),
                 "--manifest-only", "--rows-out", str(tmp_path / "rows.jsonl"), "--quiet"]) == 3   # no overwrite
    rep2, code2 = _json(["training-contract", str(CASES / "training_contract" /
                                                  "replay_rebuilt_continuation.jsonl"), "--manifest-only"])
    assert rep2["relations"]["overlapping"] == 0 and rep2["relations"]["continuation"] == 15
    assert rep2["verdict"] == "WARNING" and code2 == 0         # WARNING only: manifest-only, audio not measured
    assert [f["check"] for f in rep2["findings"]] == ["contract.not_measured_manifest_only"]


def test_case_mixed_relation_classes_inside_one_role():
    """case:mixed-relation-in-role: one role built differently per language is flagged by name."""
    rep, _ = TC.run(str(CASES / "training_contract" / "replay_mixed_self_prompt.jsonl"), audio=False)
    f = next(x for x in rep["findings"] if x["check"] == "composition.mixed_relation_in_role")
    assert f["level"] == "FAIL" and f["group"] == "replay"
    assert "3 of 5 languages mostly overlapping: aa, bb, cc" in f["message"]
    assert "2 of 5 languages mostly continuation: dd, ee" in f["message"]
    # without an overlapping class (continuation vs independent) the mix is a WARNING
    cls = [{"role": "replay", "lang": "aa", "relation": "continuation"},
           {"role": "replay", "lang": "bb", "relation": "independent_same_speaker"}]
    _, fs = TC.composition(cls, TC.POLICIES["backbone"])
    assert fs[0].level == "WARNING"


# --------------------------------------------------------------------------------------------- adaptation readouts
EV = {"phone": {"name": "phone_content", "version": "1"}, "spk": {"name": "spk", "version": "1"},
      "probe": {"name": "probe", "version": "1"}}


def _readout(n=320, cand_gross=0.0, langs=("aa", "zz"), short=160, cand_empty_short=0, twin=None):
    """Observations of a backbone-adaptation readout for a calibrated language (aa) and an uncalibrated one (zz):
    items i < ``short`` are short (6 requested phones), the others long (30). ``cand_empty_short``: short items the
    candidate stops at once (empty, last phone missing). ``twin``: (base_rate, cand_rate) of the unmarked twin judged
    marked in aa (measure twin_judged_marked:ħ|h)."""
    obs, uni = [], {}
    for lg in langs:
        for i in range(n):
            k = f"{lg}{i}#s1"
            uni[k] = {"lang": lg, "condition": "sentence", "unit": f"{lg}{i}", "kind": "sentence",
                      "n_phones": 6 if i < short else 30}
            for sy in ("base", "cand"):
                stop = sy == "cand" and i < min(cand_empty_short, short)
                for m in ("empty", "cap_hit", "long_trail"):
                    obs.append(O.make(k, sy, {"name": "genaudio", "version": "1"}, m, stop and m == "empty",
                                      lang=lg, cluster=f"{lg}{i}") if m != "cap_hit" else None)
                obs = [x for x in obs if x is not None]
                obs.append(O.make(k, sy, EV["phone"], "last_phone_missing", stop, lang=lg, cluster=f"{lg}{i}"))
                if twin and lg == "aa":
                    rate = twin[0] if sy == "base" else twin[1]
                    obs.append(O.make(k, sy, EV["probe"], "twin_judged_marked:ħ|h", i < rate * n, lang=lg,
                                      cluster=f"{lg}{i}"))
                bad = sy == "cand" and i < cand_gross * n
                obs.append(O.make(k, sy, EV["phone"], "gross_content", bad, lang=lg, cluster=f"{lg}{i}"))
                obs.append(O.make(k, sy, EV["phone"], "content_missing", False, lang=lg, cluster=f"{lg}{i}"))
                obs.append(O.make(k, sy, EV["phone"], "prompt_leak_flag", False, lang=lg, cluster=f"{lg}{i}"))
                obs.append(O.make(k, sy, EV["spk"], "speaker_sim", 0.8, lang=lg, cluster=f"{lg}{i}"))
                obs.append(O.make(k, sy, EV["probe"], "contrast_lost", False, lang=lg, cluster=f"{lg}{i}"))
                obs.append(O.make(k, sy, {"name": "genaudio", "version": "1"}, "cap_hit", False, lang=lg,
                                  cluster=f"{lg}{i}"))
    ok = {"pass": True, "rate": 0.02, "n": 50}
    reg = calibration.registry([
        calibration.cell(EV["phone"], "gross_content", {"clean_fp": ok}, lang="aa"),
        calibration.cell(EV["phone"], "content_missing", {"clean_fp": ok, "chance": {"pass": True, "gap": 0.5}},
                         lang="aa"),
        calibration.cell(EV["phone"], "prompt_leak_flag", {"clean_fp": ok}, lang="aa"),
        calibration.cell(EV["phone"], "last_phone_missing", {"clean_fp": ok}, lang="aa"),
        calibration.cell(EV["probe"], "twin_judged_marked:ħ|h", {"real_speech": {"pass": True, "auc": 0.95}},
                         lang="aa"),
        calibration.cell(EV["spk"], "speaker_sim", {"real_speech": {"pass": True, "auc": 0.99}}, lang="aa"),
        calibration.cell(EV["probe"], "contrast_lost", {"real_speech": {"pass": True, "auc": 0.95}}, lang="aa")])
    return obs, uni, reg


def _full_spec():
    spec = regress.default_spec(["aa", "zz"])
    keep = {"gen.cap_hit", "content.missing", "content.prompt_leak", "speaker.preservation",
            "preservation.existing_languages"}
    tests = [t for t in spec["tests"] if t["id"] in keep]
    for t in tests:                                    # a cited calibration study lets the paired part decide
        if t.get("compare"):
            t["compare"] = dict(t["compare"], calibrated_by="synthetic test")
    tests.append({"id": "contrast.preservation", "section": "content", "measure": "contrast_lost",
                  "evaluator": "probe", "by": "lang", "max_rate": 0.2, "warn_rate": 0.1, "min_n": 10,
                  "needs": ["real_speech"], "dimension": "contrast_preservation",
                  "compare": {"margin": 0.05, "alpha": 0.05, "min_units": 10, "min_items": 20,
                              "calibrated_by": "synthetic test"}})
    tests += regress.eos_gates(content_langs=["aa"])
    return {"schema": spec["schema"], "name": "backbone adaptation readout", "tests": tests}


def test_case_adapter_readout_without_preservation_is_inconclusive():
    """case:adapter-readout-without-preservation: voice similarity + cap rate alone never PASS a backbone
    adaptation; with every dimension measured it can; uncalibrated languages are exploratory."""
    obs, uni, reg = _readout()
    voice_only = json.loads((CASES / "adaptation" / "voice_only_readout.suite.json").read_text())
    loose = regress.run(voice_only, obs, uni, reg, "cand", "base", adaptation=None)
    assert loose["adaptation"]["kind"] == "none"
    rep = regress.run(voice_only, obs, uni, reg, "cand", "base", adaptation="backbone")
    assert rep["would_be"] == "INCONCLUSIVE" and rep["verdict"] == "NOT_MEASURED"
    assert set(rep["adaptation"]["missing"]) == {"content_preservation", "contrast_preservation", "completeness",
                                                 "prompt_leakage", "eos_calibration"}
    assert all("NOT MEASURED" in r["reason"] for r in rep["rows"] if r["section"] == "adaptation"
               and r["outcome"] != "PASS")
    full = regress.run(_full_spec(), obs, uni, reg, "cand", "base", adaptation="backbone")
    assert full["adaptation"]["missing"] == [] and full["would_be"] == "PASS"
    zz = [r for r in full["rows"] if r.get("group") == "zz" and r["section"] != "generation"]
    assert zz and all(r["role"] == "exploratory" and r["outcome"] == "UNSUPPORTED" for r in zz)
    # without a baseline, paired preservation cannot be measured
    nob = regress.run(_full_spec(), obs, uni, reg, "cand", None, adaptation="backbone")
    assert "content_preservation" in nob["adaptation"]["missing"] and nob["would_be"] == "INCONCLUSIVE"
    # only the uncalibrated language has preservation data: exploratory, so the dimension stays NOT MEASURED
    obs_z, uni_z, _ = _readout(langs=("zz",))
    only_z = regress.run(_full_spec(), obs_z, uni_z, reg, "cand", "base", adaptation="backbone")
    assert "content_preservation" in only_z["adaptation"]["missing"]
    # a demonstrated per-language content loss against the baseline fails the readout
    obs_b, uni_b, _ = _readout(cand_gross=0.5)
    bad = regress.run(_full_spec(), obs_b, uni_b, reg, "cand", "base", adaptation="backbone")
    row = next(r for r in bad["rows"] if r["test"] == "preservation.existing_languages" and r["group"] == "aa")
    assert row["outcome"] == "FAIL" and bad["would_be"] == "FAIL"


def test_regress_cli_reads_declared_backbone_adaptation(tmp_path):
    n = 12
    rows, obs = [], []
    _wav(tmp_path / "v.wav", 3.0)
    for i in range(n):
        for sy in ("base", "cand"):
            rel = f"wav/{sy}_{i}.wav"
            _wav(tmp_path / rel, 1.0)
            rows.append({"item": f"w{i}", "system": sy, "seed": 1, "audio": rel, "lang": "aa", "ipa": "kata",
                         "kind": "sentence", "voice_prompt": "v.wav", "hit_cap": False,
                         "settings": {"adaptation": "backbone"} if sy == "cand" else {}})
            obs.append(O.make(f"w{i}#s1", sy, EV["spk"], "speaker_sim", 0.8, lang="aa", cluster=f"w{i}"))
    m = _manifest(tmp_path / "gen.jsonl", rows)
    O.dump(obs, str(tmp_path / "obs.jsonl"))
    reg = calibration.registry([calibration.cell(EV["spk"], "speaker_sim", {"real_speech": {"pass": True}},
                                                 lang="aa")])
    (tmp_path / "reg.json").write_text(json.dumps(reg))
    base = ["regress", str(m), "--candidate-system", "cand", "--baseline-system", "base", "--spec",
            str(CASES / "adaptation" / "voice_only_readout.suite.json"), "--observations", str(tmp_path / "obs.jsonl"),
            "--registry", str(tmp_path / "reg.json")]
    rep, code = _json(base)
    assert rep["adaptation"]["kind"] == "backbone" and code == 1 and rep["verdict"] == "NOT_MEASURED"
    assert "speaker_similarity" not in rep["adaptation"]["missing"]
    assert "content_preservation" in rep["adaptation"]["missing"]
    assert main(base + ["--adaptation", "none", "--quiet"]) == 3          # a declared backbone cannot be switched off
