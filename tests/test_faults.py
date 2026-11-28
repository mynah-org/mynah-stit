"""Deterministic audio faults: positions on the speech span, provenance records, reproducibility."""
import numpy as np

from stit import faults

SR = 1000


def _clip():
    x = np.zeros(3000, np.float32)
    x[500:2500] = np.sin(np.arange(2000) * 0.3).astype(np.float32) * 0.5      # speech from 0.5 to 2.5 s
    return x


def test_speech_span_ignores_leading_and_trailing_silence():
    s, e = faults.speech_span(_clip(), SR)
    assert abs(s - 0.5) < 0.03 and abs(e - 2.5) < 0.03


def test_cut_tail_removes_the_share_of_speech_and_records_provenance():
    x = _clip()
    y, r = faults.cut_tail(x, SR, 0.25, fade_ms=50)
    assert abs(len(y) / SR - 2.0) < 0.03                                   # 25 % of 2 s of speech removed
    assert r["fault"] == "cut_tail" and r["severity"] == 0.25 and r["source_sha256"] == faults.audio_sha256(x)
    assert abs(y[-1]) < 1e-6                                               # faded to zero
    y2, r2 = faults.cut_tail(x, SR, 0.25, fade_ms=50)
    assert np.array_equal(y, y2) and r == r2                               # deterministic


def test_other_faults_change_what_they_claim():
    x = _clip()
    assert len(faults.insert_silence(x, SR, 0.5, 0.4)[0]) == len(x) + 400
    assert len(faults.drop_segment(x, SR, 0.5, 0.4)[0]) == len(x) - 400
    assert len(faults.repeat_segment(x, SR, 0.5, 0.3)[0]) == len(x) + 300
    y, r = faults.dropout(x, SR, 0.5, 0.2)
    assert len(y) == len(x) and np.all(y[1500:1700] == 0) and r["span_output_s"][0] == 1.5
    y, r = faults.clip(x, SR, 12)
    assert np.max(np.abs(y)) <= 1.0 and r["params"]["clipped_share"] > 0.3
    y, r = faults.speed(x, SR, 1.25)
    assert abs(len(y) - len(x) / 1.25) <= 1
