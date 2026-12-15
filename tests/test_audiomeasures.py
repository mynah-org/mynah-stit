"""stit.audiomeasures: combined records, sha-keyed dedup, error records, byte-identical CLI (synthetic WAVs only)."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

# The development machine has a stale non-editable install of stit (missing HEAD modules entirely), so put the
# checkout's src/ first: this test must measure the code in this tree under the plain pytest command. When the
# package is installed from this same checkout the inserted path holds identical code, so the import below is
# still the usual ``from stit import ...`` pattern of tests/test_core.py.
_SRC = Path(__file__).resolve().parent.parent / "src"
if (_SRC / "stit" / "audiomeasures.py").is_file() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from conftest import tone_wav  # noqa: E402

from stit import acoustic, audiomeasures, prompt_quality, speech_bounds  # noqa: E402

SR = 16000
RECORD_KEYS = {"schema", "audio_sha256", "path", "paths", "status", "reason", "samplerate", "channels", "frames",
               "evaluators", "measures"}


def _sha(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _write(path, x, subtype=None):
    kw = {"subtype": subtype} if subtype else {}
    sf.write(str(path), np.asarray(x), SR, **kw)
    return path


def test_silence_file(tmp_path):
    p = _write(tmp_path / "silence.wav", np.zeros(2 * SR))
    rec = audiomeasures.measure_file(p)
    assert set(rec) == RECORD_KEYS and rec["schema"] == "stit.audiomeasures/0"
    assert rec["status"] == "MEASURED" and rec["reason"] == ""
    assert rec["audio_sha256"] == _sha(p) and rec["path"] == str(p) and rec["paths"] == [str(p)]
    assert rec["samplerate"] == SR and rec["channels"] == 1 and rec["frames"] == 2 * SR
    assert rec["measures"]["acoustic"]["silent"] is True
    bounds = rec["measures"]["speech_bounds"]
    assert bounds["speech_found"] is False and bounds["effective_speech_s_est"] == 0.0
    assert bounds["lead_s_est"] == pytest.approx(2.0, abs=0.04)
    assert bounds["trail_s_est"] == pytest.approx(2.0, abs=0.04)
    pq = rec["measures"]["prompt_quality"]
    assert pq["peak_dbfs"] < -100 and pq["active_abs_s_est"] == pytest.approx(0.0, abs=0.04)
    # prompt_quality's relative activity is degenerate on digital silence (every frame ties for loudest, so
    # active_rel_s_est reports the whole window): no expectation is set on it here, only on the absolute ones.


def test_loud_sine_burst_bounds(tmp_path):
    p = tone_wav(tmp_path / "burst.wav", 4.0, [(0.5, 2.5)], amp=0.5)
    rec = audiomeasures.measure_file(p)
    assert rec["status"] == "MEASURED"
    ac, bounds, pq = (rec["measures"][k] for k in ("acoustic", "speech_bounds", "prompt_quality"))
    assert ac["silent"] is False
    assert ac["lead_s_est"] == pytest.approx(0.5, abs=0.04) and ac["trail_s_est"] == pytest.approx(1.5, abs=0.04)
    assert bounds["speech_found"] is True
    assert bounds["speech_start_s_est"] == pytest.approx(0.5, abs=0.04)
    assert bounds["speech_end_s_est"] == pytest.approx(2.5, abs=0.04)
    assert bounds["lead_s_est"] == pytest.approx(0.5, abs=0.04)
    assert bounds["trail_s_est"] == pytest.approx(1.5, abs=0.04)
    assert bounds["effective_speech_s_est"] == pytest.approx(2.0, abs=0.06)
    assert pq["window_s"] == pytest.approx(4.0, abs=0.01) and pq["source_s"] == pytest.approx(4.0, abs=0.01)
    assert pq["active_rel_s_est"] == pytest.approx(2.0, abs=0.04)


def test_record_measures_are_the_module_measures(tmp_path):
    """No reimplementation and no extra derived fields: each nested block is that module's own measure output."""
    p = tone_wav(tmp_path / "burst.wav", 3.0, [(0.4, 1.9)], amp=0.4)
    rec = audiomeasures.measure_file(p)
    x, sr = sf.read(str(p), dtype="float64", always_2d=True)
    x = x.mean(1)
    assert rec["measures"]["acoustic"] == acoustic.measure(x, sr)
    assert rec["measures"]["speech_bounds"] == speech_bounds.measure(x, sr)
    expected = prompt_quality.measure(x, sr)
    assert set(rec["measures"]["prompt_quality"]) == set(expected)
    for k, v in expected.items():
        assert rec["measures"]["prompt_quality"][k] == pytest.approx(v, abs=1e-6)
    assert set(rec["measures"]["acoustic"]) == set(acoustic.MEASURES)
    assert set(rec["measures"]["speech_bounds"]) == set(speech_bounds.MEASURES)


def test_clipped_signal(tmp_path):
    t = np.arange(SR) / SR
    p = _write(tmp_path / "clipped.wav", 1.5 * np.sin(2 * np.pi * 220 * t), subtype="FLOAT")
    rec = audiomeasures.measure_file(p)
    assert rec["status"] == "MEASURED"
    assert rec["measures"]["acoustic"]["clip_frac"] > 0.1
    assert rec["measures"]["prompt_quality"]["clip_frac"] > 0.1


def test_batch_dedup_measures_each_content_once(tmp_path, monkeypatch):
    a = tone_wav(tmp_path / "a.wav", 2.0, [(0.2, 1.8)])
    b = tmp_path / "b_copy.wav"
    b.write_bytes(Path(a).read_bytes())                      # same content, different path
    c = tone_wav(tmp_path / "c.wav", 2.0, [(0.2, 1.0)], amp=0.2)
    calls = {"n": 0}
    orig = acoustic.measure

    def counting(x, sr, cfg=None):
        calls["n"] += 1
        return orig(x, sr, cfg)

    monkeypatch.setattr(acoustic, "measure", counting)
    recs = audiomeasures.measure_files([str(a), str(b), str(c)])
    assert calls["n"] == 2                                  # a/b measured once, c once
    assert len(recs) == 2                                   # first-appearance order: a-content, then c
    assert recs[0]["audio_sha256"] == _sha(a) == _sha(b)
    assert recs[0]["path"] == str(a) and recs[0]["paths"] == [str(a), str(b)]
    assert recs[1]["audio_sha256"] == _sha(c) and recs[1]["paths"] == [str(c)]
    same = audiomeasures.measure_files([str(a), str(a)])    # the same path twice: one record, two references
    assert len(same) == 1 and same[0]["paths"] == [str(a), str(a)]


def test_workers_give_the_same_records_in_the_same_order(tmp_path):
    paths = [str(tone_wav(tmp_path / f"w{i}.wav", 1.5, [(0.1 * i, 1.0 + 0.1 * i)])) for i in range(3)]
    assert audiomeasures.measure_files(paths, workers=1) == audiomeasures.measure_files(paths, workers=2)


def test_unreadable_and_missing_files_are_error_records_not_crashes(tmp_path):
    good = tone_wav(tmp_path / "good.wav", 1.5, [(0.2, 1.3)])
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"not an audio file")
    missing = tmp_path / "missing.wav"
    rec = audiomeasures.measure_file(bad)                   # must not raise
    assert rec["status"] == "ERROR" and rec["reason"] and rec["audio_sha256"] == _sha(bad)
    assert rec["measures"] == {"acoustic": None, "speech_bounds": None, "prompt_quality": None}
    recs = audiomeasures.measure_files([str(good), str(bad), str(missing)])
    assert [r["status"] for r in recs] == ["MEASURED", "ERROR", "ERROR"]
    assert recs[1]["audio_sha256"] == _sha(bad) and recs[2]["audio_sha256"] is None
    assert "FileNotFoundError" in recs[2]["reason"] and recs[1]["reason"]


def test_short_audio_is_an_error_record(tmp_path):
    p = _write(tmp_path / "short.wav", 0.3 * np.sin(2 * np.pi * 220 * np.arange(80) / SR))   # 5 ms < one 20 ms frame
    rec = audiomeasures.measure_file(p)
    assert rec["status"] == "ERROR" and "too short" in rec["reason"]
    assert rec["audio_sha256"] == _sha(p) and rec["samplerate"] == SR and rec["frames"] == 80
    assert set(rec["measures"].values()) == {None} and set(rec["evaluators"]) == set(audiomeasures.MEASURE_NAMES)


def test_evaluator_identities_present_and_stable(tmp_path):
    a = tone_wav(tmp_path / "a.wav", 2.0, [(0.2, 1.8)])
    b = tone_wav(tmp_path / "b.wav", 2.0, [(0.2, 1.0)], amp=0.2)
    ra, rb = audiomeasures.measure_file(a), audiomeasures.measure_file(b)
    expected = {"acoustic": acoustic.evaluator(), "speech_bounds": speech_bounds.evaluator(),
                "prompt_quality": prompt_quality.evaluator(prompt_quality.prompt_level())}
    assert ra["evaluators"] == expected == rb["evaluators"] == audiomeasures.measure_file(a)["evaluators"]
    for ev in ra["evaluators"].values():
        assert ev["name"] and ev["version"] and ev["weights_sha256"] is None
        assert len(ev["config_sha256"]) == 64 and int(ev["config_sha256"], 16) >= 0


def test_cli_byte_identical_rerun(tmp_path, capsys):
    a = tone_wav(tmp_path / "a.wav", 2.0, [(0.2, 1.8)])
    b = tmp_path / "b.wav"
    b.write_bytes(Path(a).read_bytes())
    c = tone_wav(tmp_path / "c.wav", 2.0, [(0.2, 1.0)], amp=0.2)
    bad = tmp_path / "bad.wav"
    bad.write_bytes(b"junk")
    files = [str(a), str(bad), str(b), str(c)]              # b duplicates a: 3 lines for 4 inputs
    out1, out2 = tmp_path / "o1.jsonl", tmp_path / "o2.jsonl"
    assert audiomeasures.main([*files, "--out", str(out1)]) == 0
    assert audiomeasures.main([*files, "--out", str(out2)]) == 0
    assert out1.read_bytes() == out2.read_bytes()
    assert audiomeasures.main([*files, "--out", str(out1)]) == 0     # overwrite, never append
    assert out1.read_bytes() == out2.read_bytes()
    lines = out1.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3
    recs = [json.loads(line) for line in lines]
    assert [r["audio_sha256"] for r in recs] == [_sha(a), _sha(bad), _sha(c)]
    assert recs[0]["paths"] == [str(a), str(b)] and recs[1]["status"] == "ERROR"
    for line, r in zip(lines, recs):                        # sorted keys, exactly as written
        assert line == json.dumps(r, ensure_ascii=False, sort_keys=True)
    assert audiomeasures.main([str(a)]) == 0 and capsys.readouterr().out.count("\n") == 1
