import json
import os

import numpy as np
import pytest
from conftest import tone_wav, write_manifest

from stit import alignment, audio
from stit import manifest as mf
from stit.cli import main
from stit.compare import compare_rows
from stit.gate import evaluate
from stit.integrity import measure_row
from stit.phonemes import phones
from stit.phonemes import report as phon_report
from stit.profile import run
from stit.stats import ks_statistic, psi, robust_outliers
from stit.telemetry import event, pr_auc, read, roc_auc, summarize


def checks(rep, level=None):
    return {f["check"] for f in rep["findings"] if level is None or f["level"] == level}


# ---------------------------------------------------------------- audio estimates

def test_silence_profile_on_known_islands(tmp_path):
    p = tone_wav(tmp_path / "a.wav", 6.0, [(0.5, 2.0), (3.0, 4.0)])
    a = audio.analyze(p)
    assert a["lead_sil_est"] == pytest.approx(0.5, abs=0.03)
    assert a["speech_end_est"] == pytest.approx(4.0, abs=0.03)
    assert a["trail_sil_est"] == pytest.approx(2.0, abs=0.03)
    assert a["internal_pauses_est"] == 1
    assert a["max_internal_pause_est"] == pytest.approx(1.0, abs=0.03)
    assert a["clip_rate"] == 0.0
    assert -14 < a["peak_dbfs"] < -10


def test_clipping_is_measured(tmp_path):
    p = tone_wav(tmp_path / "c.wav", 1.0, [(0.0, 1.0)], amp=1.5)
    assert audio.analyze(p)["clip_rate"] > 0.1


def test_window_of_a_long_recording(tmp_path):
    p = tone_wav(tmp_path / "long.wav", 10.0, [(5.5, 7.0)])
    a = audio.analyze(p, start=5.0, duration=3.0)
    assert a["analysed_sec"] == pytest.approx(3.0, abs=0.01)
    assert a["lead_sil_est"] == pytest.approx(0.5, abs=0.03)
    assert a["trail_sil_est"] == pytest.approx(1.0, abs=0.03)


# ---------------------------------------------------------------- alignment

def test_last_spoken_end_skips_punctuation_and_respects_unaligned_last_word():
    w = [{"word": "a", "start": 0.1, "end": 0.5}, {"word": "b", "start": 0.6, "end": 1.0},
         {"word": "»", "start": None, "end": None}]
    assert alignment.last_spoken_end(w) == 1.0
    w2 = [{"word": "a", "start": 0.1, "end": 0.5}, {"word": "1943", "start": None, "end": None}]
    assert alignment.last_spoken_end(w2) is None
    assert alignment.last_spoken_end(None) is None


def test_word_checks():
    w = [{"word": "a", "start": 0.5, "end": 0.4}, {"word": "b", "start": 0.3, "end": 9.0},
         {"word": "c", "start": None, "end": None}]
    c = alignment.check_words(w, duration=2.0)
    assert c["inverted"] == 1 and c["non_monotonic"] == 1 and c["out_of_bounds"] == 1 and c["missing_times"] == 1
    assert c["last_word_unaligned"]


# ---------------------------------------------------------------- integrity

def test_missing_audio_with_latents_is_a_hard_fail(tmp_path):
    lat = tmp_path / "lat_0.safetensors"
    lat.write_bytes(b"x")
    m = write_manifest(tmp_path / "m.jsonl", [{"path": str(tmp_path / "gone.wav"), "duration": 3.0,
                                               "transcript": "a b", "latents_file": lat.name, "lang": "aa"}])
    rep = run(m)
    f = [x for x in rep["findings"] if x["check"] == "integrity.audio_missing_with_latents"]
    assert f and f[0]["level"] == "FAIL" and "silently" in f[0]["action"]
    assert rep["verdict"] == "FAIL"
    assert rep["counts"]["audio_missing_with_latents"] == 1


def test_unreadable_and_duration_mismatch(tmp_path):
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"RIFF0000WAVEjunkjunk")
    good = tone_wav(tmp_path / "g.wav", 2.0, [(0.2, 1.8)])
    m = write_manifest(tmp_path / "m.jsonl", [
        {"path": str(bad), "duration": 1.0, "transcript": "a"},
        {"path": good, "duration": 3.0, "transcript": "a"},          # declared longer than the audio
        {"path": good, "duration": 1.0, "transcript": "a", "start": 0.0, "lang": "x"}])
    rep = run(m)
    assert {"integrity.audio_unreadable", "integrity.duration_exceeds_audio"} <= checks(rep, "FAIL")
    assert "manifest.conflicting_duplicates" in checks(rep, "FAIL")


def test_schema_errors(tmp_path):
    p = tmp_path / "m.jsonl"
    p.write_text('{"path": "a.wav"}\nnot json\n{"path": "b.wav", "duration": -1, "transcript": ""}\n')
    rows, f = mf.load(str(p))
    got = {x.check for x in f}
    assert {"schema.required", "schema.json", "schema.duration", "schema.transcript"} <= got


def test_relative_paths_resolve_against_the_manifest(tmp_path):
    (tmp_path / "sub").mkdir()
    tone_wav(tmp_path / "sub" / "a.wav", 1.5, [(0.2, 1.3)])
    m = write_manifest(tmp_path / "m.jsonl", [{"path": "sub/a.wav", "duration": 1.5, "transcript": "a"}])
    rows, _ = mf.load(m)
    assert measure_row(rows[0].__dict__, analyze=False)["readable"]


def test_train_valid_overlap(data, tmp_path):
    _, rows = data
    tm = write_manifest(tmp_path / "train.jsonl", rows)
    vm = write_manifest(tmp_path / "valid.jsonl", rows[:1] + [{**rows[1], "path": rows[7]["path"]}])
    rep = run(tm, valid=vm)
    assert "split.audio_overlap" in checks(rep, "FAIL")


def test_group_from_path_regex(tmp_path):
    rule = mf.GroupRule(lang_field=(), lang_regex=(r"/data/([a-z]+)[./]",), corpus_regex=(r"/data/[a-z]+\.([a-z]+)/",))
    d = {"path": "/x/data/sw.cv/clips/1.wav"}
    assert rule.lang(d, d["path"]) == "sw" and rule.corpus(d, d["path"]) == "cv"
    assert rule.corpus({"path": "/x/data/sw/1.wav"}, "/x/data/sw/1.wav") == "unknown"


# ---------------------------------------------------------------- profile

def test_profile_reports_late_bias_per_group_and_pauses_as_information(data, tmp_path):
    _, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    rep = run(m)
    assert rep["verdict"] == "WARNING"
    late = [f for f in rep["findings"] if f["check"] == "alignment.late_end_bias"]
    assert [f["group"] for f in late] == ["bb/clips"]
    assert late[0]["value"] == pytest.approx(0.5, abs=0.05)
    assert rep["by_lang"]["bb"]["trail_sil_est"]["p50"] == pytest.approx(2.0, abs=0.05)
    assert rep["by_lang"]["aa"]["late_end_bias_est"]["p50"] == pytest.approx(0.0, abs=0.05)
    assert not any(f["level"] in ("FAIL", "HOLD") for f in rep["findings"])


def test_profile_parallel_and_cache(data, tmp_path):
    _, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    cache = str(tmp_path / "out" / "cache.json")
    a = run(m, workers=1)
    b = run(m, workers=2, cache=cache)
    assert a["by_lang"] == b["by_lang"] and b["cache"]["misses"] == 12
    c = run(m, cache=cache)
    assert c["cache"]["hits"] == 12 and c["by_lang"] == a["by_lang"]
    p = rows[0]["path"]
    tone_wav(p, 4.3, [(0.3, 4.0)])
    os.utime(p, ns=(1, 1))      # new mtime -> new key
    d = run(m, cache=cache)
    assert d["cache"]["misses"] == 1


def test_profile_never_writes_into_the_dataset(data, tmp_path):
    root, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    before = sorted(os.listdir(root / "data"))
    run(m, cache=str(tmp_path / "c.json"))
    assert sorted(os.listdir(root / "data")) == before


# ---------------------------------------------------------------- stats / compare

def test_shift_statistics():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 500).tolist()
    assert ks_statistic(a, a) == 0.0 and psi(a, a) == pytest.approx(0.0, abs=1e-9)
    b = rng.normal(1.5, 1, 500).tolist()
    assert ks_statistic(a, b) > 0.4 and psi(a, b) > 0.25
    assert [g for g, _, _ in robust_outliers({"a": 1.0, "b": 1.1, "c": 0.9, "d": 1.05, "e": 5.0})] == ["e"]


def test_compare_flags_a_shift_and_new_groups():
    a = [{"lang": "aa", "trail_sil_est": 0.1 + 0.001 * i} for i in range(50)]
    b = [{"lang": "aa", "trail_sil_est": 1.0 + 0.001 * i} for i in range(50)] + [{"lang": "zz", "trail_sil_est": 0}]
    shift, fs = compare_rows(a, b)
    assert shift["aa"]["trail_sil_est"]["ks"] == 1.0
    assert {(f.check, f.group) for f in fs} >= {("compare.shift", "aa"), ("compare.group_only_in_one", "zz")}


# ---------------------------------------------------------------- gate

SPEC = {"gates": [{"name": "cap", "metric": "eos.cap_rate", "max": 0.01},
                  {"name": "spk", "metric": "spk.margin", "min": 0.1, "light": False},
                  {"name": "wer", "metric": "wer", "max_increase": 0.005},
                  {"name": "rec", "metric": "probe.recall", "max_decrease": 0.05, "relative": True}]}


def test_gate_pass_fail_and_not_measured():
    base = {"wer": 0.20, "probe": {"recall": 0.9}}
    good = {"eos": {"cap_rate": 0.0}, "spk": {"margin": 0.12}, "wer": 0.203, "probe": {"recall": 0.88}}
    assert evaluate(SPEC, good, base)["verdict"] == "PASS"
    bad = {**good, "wer": 0.25}
    r = evaluate(SPEC, bad, base)
    assert r["verdict"] == "FAIL" and r["failed"] == ["wer"]
    missing = {k: v for k, v in good.items() if k != "spk"}
    r = evaluate(SPEC, missing, base)
    assert r["verdict"] == "NOT_MEASURED" and r["not_measured"] == ["spk"]
    assert evaluate(SPEC, missing, base, level="light")["verdict"] == "PASS"
    assert evaluate(SPEC, good, None)["verdict"] == "NOT_MEASURED"       # relative gates need the baseline


def test_gate_cli_exit_codes(tmp_path):
    spec = tmp_path / "s.json"
    spec.write_text(json.dumps({"gates": [{"metric": "x", "max": 1}]}))
    ok, ko = tmp_path / "ok.json", tmp_path / "ko.json"
    ok.write_text('{"x": 0.5}')
    ko.write_text('{"y": 0.5}')
    assert main(["gate", "--spec", str(spec), "--candidate", str(ok), "--quiet"]) == 0
    assert main(["gate", "--spec", str(spec), "--candidate", str(ko), "--quiet"]) == 1


# ---------------------------------------------------------------- telemetry

def test_auc_helpers():
    assert roc_auc([2, 3], [0, 1]) == 1.0 and roc_auc([0], [0]) == 0.5 and roc_auc([], [1]) is None
    assert pr_auc([3, 1], [2]) == pytest.approx((1 + 2 / 3) / 2)


def test_telemetry_reader(tmp_path):
    f = tmp_path / "t.jsonl"
    lines = [event(100, "exposure", {"by_lang": {"en": 90, "sw": 10}}),
             event(200, "exposure", {"by_lang": {"en": 90, "sw": 10}}),
             event(100, "eos_probe", {"branch": "cfg", "auc_end_vs_pause": 0.95}),
             event(200, "eos_probe", {"branch": "cfg", "auc_end_vs_pause": 0.85}),
             event(200, "metric", {"name": "valid_loss", "value": 0.2}), "garbage"]
    f.write_text("\n".join(lines) + "\n")
    ev, bad = read(str(f))
    rep = summarize(ev, {"en": 0.5, "sw": 0.3, "ha": 0.2}, bad_lines=bad)
    got = {(x["check"], x["level"], x.get("group")) for x in rep["findings"]}
    assert ("telemetry.never_consumed", "FAIL", "ha") in got
    assert ("telemetry.low_share", "HOLD", "sw") in got
    assert ("telemetry.eos_probe_drop", "WARNING", "cfg|*") in got
    assert rep["exposure"]["total"] == 200 and rep["verdict"] == "FAIL" and bad == [6]


# ---------------------------------------------------------------- phonemes

def test_phone_segmentation():
    assert phones("t͡ʃaːˈo") == ["t͡ʃ", "aː", "ˈ", "o"]
    assert phones("ɓãʰ") == ["ɓ", "ãʰ"]


def test_phoneme_report():
    rows = [("xx", 1, "pa ta"), ("xx", 1, "pa ta"), ("xx", 2, "ka Привет"), ("yy", 3, "ɡa")]
    rep = phon_report(rows, reference={"xx": ["p", "t", "k", "b", "a"]}, consumed={"xx": 10, "yy": 0},
                      contrast_pairs=[("ɡa", "ga"), ("pa", "ba")], transform=lambda s: s.replace("ɡ", "g"))
    L = rep["languages"]["xx"]
    assert L["utts"] == 2 and L["lines"] == 3
    assert L["coverage"]["missing"] == ["b"]
    got = {(f["check"], f["level"]) for f in rep["findings"]}
    assert ("phonemes.foreign_script", "HOLD") in got
    assert ("phonemes.language_not_consumed", "FAIL") in got
    assert ("phonemes.contrast_collapsed", "FAIL") in got
    assert rep["contrast_pairs"]["collapsed"] == [("ɡa", "ga")]


def test_cli_profile_writes_json(data, tmp_path):
    _, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    out = tmp_path / "o" / "p.json"
    rc = main(["profile", m, "--out", str(out), "--quiet"])
    assert rc == 0 and json.loads(out.read_text())["verdict"] == "WARNING"
    assert main(["profile", str(tmp_path / "nope.jsonl"), "--quiet"]) == 3
