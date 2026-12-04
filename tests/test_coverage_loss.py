"""stit coverage-loss: what a manifest clean-up removed (case:cleaning-coverage-loss). Synthetic fixtures only
(placeholder paths with durations in the rows; audio generated here where the audio mode is tested)."""
import contextlib
import io
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from stit import coverage_loss as CL
from stit.cli import main

ROOT = Path(__file__).resolve().parents[1]
FX = ROOT / "cases" / "coverage_loss"


def _json(argv):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        code = main(argv + ["--format", "json"])
    return json.loads(buf.getvalue()), code


def _write(p: Path, rows: list) -> Path:
    p.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return p


def test_case_cleaning_coverage_loss():
    """case:cleaning-coverage-loss: a split into prompt / target keeps the well-resourced language (WARNING on its
    hours) and removes most of the low-resource one, including the only rows of rare segments: FAIL."""
    rep, code = _json(["coverage-loss", str(FX / "before_clean_split.jsonl"), str(FX / "after_clean_split.jsonl"),
                       "--manifest-only"])
    assert code == 1 and rep["verdict"] == "FAIL"
    by = {r["lang"]: r for r in rep["languages"]}
    assert by["aa"]["hours_lost"] == 0.25 and by["aa"]["verdict"] == "WARNING"
    assert by["bb"]["hours_lost"] == 0.76 and by["bb"]["verdict"] == "FAIL"
    assert by["bb"]["rows_before"] == 10 and by["bb"]["rows_after"] == 3
    assert by["bb"]["speakers_before"] == 5 and by["bb"]["speakers_after"] == 3
    assert set(rep["vocabulary_lost"]) == {"d͡ʒʲ", "pʼ", "o"}
    assert "pʼ" in by["bb"]["phones_lost"]
    lost = [c for c in rep["contrasts"] if c["status"] == "lost"]
    assert [c["pair"] for c in lost] == ["pʼ|p"]
    kept = {c["pair"] for c in rep["contrasts"] if c["lang"] == "aa"}
    assert {"tˤ|t", "kʰ|k"} <= kept                               # default pairs from the marks
    checks = {f["check"] for f in rep["findings"]}
    assert {"coverage.hours", "coverage.vocabulary_lost", "coverage.contrast_lost", "coverage.phone_lost",
            "coverage.speakers"} <= checks
    assert rep["totals"]["hours_lost"] is not None


def test_unique_hours_ignore_weighting_and_thresholds_are_configurable(tmp_path):
    rows = [{"path": f"w{i}.wav", "duration": 3600.0, "transcript": "ka ta", "lang": "aa", "speaker": "s"}
            for i in range(4)]
    b = _write(tmp_path / "b.jsonl", rows + rows)                 # a weighted manifest repeats rows
    a = _write(tmp_path / "a.jsonl", rows[:3] * 3)
    rep = CL.run(str(b), str(a))
    r = rep["languages"][0]
    assert r["rows_before"] == 8 and r["unique_rows_before"] == 4 and r["hours_before"] == 4.0
    assert r["hours_after"] == 3.0 and r["hours_lost"] == 0.25 and r["verdict"] == "WARNING"
    assert CL.run(str(b), str(a), cfg={"hours_warn": 0.3})["verdict"] == "PASS"
    assert CL.run(str(b), str(a), cfg={"hours_fail": 0.2})["verdict"] == "FAIL"


def test_explicit_pairs_floor_language_lost_and_unmeasured_hours(tmp_path):
    b = _write(tmp_path / "b.jsonl",
               [{"path": f"a{i}.wav", "duration": 2.0, "transcript": "ħa ha", "lang": "aa"} for i in range(30)]
               + [{"path": "c0.wav", "duration": 2.0, "transcript": "ka", "lang": "cc"}])
    a = _write(tmp_path / "a.jsonl",
               [{"path": f"a{i}.wav", "duration": 2.0, "transcript": "ħa ha" if i < 10 else "ħa",
                 "lang": "aa"} for i in range(30)])
    rep = CL.run(str(b), str(a), pairs=CL.parse_pairs(["ħ|h"]))
    c = next(x for x in rep["contrasts"] if x["pair"] == "ħ|h")
    assert c["unmarked_before"] == 30 and c["unmarked_after"] == 10 and c["status"] == "below_floor"
    assert any(f["check"] == "coverage.language_lost" and f["group"] == "cc" for f in rep["findings"])
    # rows without durations, no audio: hours NOT MEASURED, never a pass
    nb = _write(tmp_path / "nb.jsonl", [{"path": "x.wav", "transcript": "ka", "lang": "aa"}])
    rep = CL.run(str(nb), str(nb))
    assert rep["verdict"] == "NOT_MEASURED" and rep["languages"][0]["hours_lost"] is None


def test_audio_mode_reads_durations(tmp_path):
    sf.write(str(tmp_path / "x.wav"), np.zeros(16000 * 2, dtype=np.float32), 16000)
    m = _write(tmp_path / "m.jsonl", [{"path": "x.wav", "transcript": "ka", "lang": "aa"}])
    rep, code = _json(["coverage-loss", str(m), str(m)])
    assert code == 0 and rep["languages"][0]["hours_before"] == round(2 / 3600, 3)
    assert CL.default_pairs({"tˤ", "t", "aː", "a", "k"}) == [("aː", "a"), ("tˤ", "t")]
