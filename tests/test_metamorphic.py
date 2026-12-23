"""Metamorphic relations for STIT's pure primitives: transforming the input must transform the output
in the way the definition says, which catches semantically-valid-but-wrong results that single-input
assertions miss (the S69-04 class: spans that were well-formed but indexed the wrong space).

Two tolerance classes, by construction:
- EXACT: silence padding/truncation at whole frames, gain, blank insertion, content duplication.
  The transform commutes with the definition, so rounded outputs are equal (or shift by exactly the
  padded amount). Asserted exactly.
- FRAME: time stretch, resampling and sub-frame truncation. Frame quantisation (20 ms) can move a
  boundary by one frame, so relations hold within one frame (plus output rounding). These are
  properties of the estimator, not of the signal: asserting exact equality would be fitting the test
  to one fixture.
"""
import math
import unicodedata

import numpy as np
import soundfile as sf

from stit import acoustic, audiomeasures, phonetics
from stit import ctc_tail as ct
from stit import speech_bounds as sb

SR = 16000
FRAME_N = int(sb.config()["frame_s"] * SR)          # 320 samples per analysis frame
FRAME_S = sb.config()["frame_s"]


def _tone_clip(amp=0.5):
    """Digital silence + a stationary sine burst + digital silence, aligned to whole frames:
    15 lead frames, 25 speech frames, 20 trail frames."""
    t = np.arange(25 * FRAME_N) / SR
    burst = amp * np.sin(2 * np.pi * 440.0 * t)
    return np.concatenate([np.zeros(15 * FRAME_N), burst, np.zeros(20 * FRAME_N)])


def _bounds(x, sr=SR):
    m = sb.measure(x, sr)
    assert m["speech_found"]
    return m


# ------------------------------------------------------------------ speech_bounds: exact relations

def test_silence_prepend_shifts_bounds_exactly():
    x = _tone_clip()
    base, moved = _bounds(x), _bounds(np.concatenate([np.zeros(10 * FRAME_N), x]))
    shift = 10 * FRAME_S
    assert moved["speech_start_s_est"] == round(base["speech_start_s_est"] + shift, 3)
    assert moved["speech_end_s_est"] == round(base["speech_end_s_est"] + shift, 3)
    assert moved["lead_s_est"] == round(base["lead_s_est"] + shift, 3)
    assert moved["effective_speech_s_est"] == base["effective_speech_s_est"]
    assert moved["trail_s_est"] == base["trail_s_est"]


def test_silence_append_leaves_bounds_exactly():
    x = _tone_clip()
    base, moved = _bounds(x), _bounds(np.concatenate([x, np.zeros(13 * FRAME_N)]))
    assert moved["speech_start_s_est"] == base["speech_start_s_est"]
    assert moved["speech_end_s_est"] == base["speech_end_s_est"]
    assert moved["effective_speech_s_est"] == base["effective_speech_s_est"]
    assert moved["trail_s_est"] == round(base["trail_s_est"] + 13 * FRAME_S, 3)
    assert moved["total_s"] == round(base["total_s"] + 13 * FRAME_S, 3)


def test_gain_leaves_bounds_exactly_and_shifts_levels():
    x = _tone_clip()
    base, quiet = _bounds(x), _bounds(x * 0.01)              # -40 dB: level independence by design
    for k in ("speech_start_s_est", "speech_end_s_est", "effective_speech_s_est", "lead_s_est", "trail_s_est"):
        assert quiet[k] == base[k]
    assert abs((base["peak_dbfs_p99"] - quiet["peak_dbfs_p99"]) - 40.0) <= 0.02


def test_trailing_silence_truncation_leaves_bounds_exactly():
    x = _tone_clip()
    base = _bounds(x)
    cut = _bounds(x[: 40 * FRAME_N])                          # keep only 5 of the 20 trail frames
    assert cut["speech_start_s_est"] == base["speech_start_s_est"]
    assert cut["speech_end_s_est"] == base["speech_end_s_est"]
    assert cut["effective_speech_s_est"] == base["effective_speech_s_est"]


def test_clip_repetition_places_second_end_at_total_plus_first_end():
    x = _tone_clip()
    base, rep = _bounds(x), _bounds(np.concatenate([x, x]))
    assert rep["speech_start_s_est"] == base["speech_start_s_est"]
    assert abs(rep["speech_end_s_est"] - (base["total_s"] + base["speech_end_s_est"])) <= FRAME_S + 0.001


# ------------------------------------------------------------------ speech_bounds: frame tolerance

def test_time_stretch_scales_bounds_within_one_frame():
    x = _tone_clip()
    base, stretched = _bounds(x), _bounds(np.repeat(x, 2))
    assert stretched["total_s"] == round(2 * base["total_s"], 3)
    for k in ("speech_start_s_est", "speech_end_s_est", "effective_speech_s_est"):
        assert abs(stretched[k] - 2 * base[k]) <= FRAME_S + 0.001


def test_zero_order_hold_resample_invokes_bounds_in_seconds_within_one_frame():
    x = _tone_clip()
    base, resampled = _bounds(x), _bounds(np.repeat(x, 2), sr=2 * SR)
    assert resampled["total_s"] == base["total_s"]
    for k in ("speech_start_s_est", "speech_end_s_est", "effective_speech_s_est"):
        assert abs(resampled[k] - base[k]) <= FRAME_S + 0.001


def test_subframe_truncation_moves_bounds_by_at_most_one_frame():
    x = _tone_clip()
    base, cut = _bounds(x), _bounds(x[: 40 * FRAME_N + 100])
    assert cut["total_s"] == round((40 * FRAME_N + 100) / SR, 3)
    assert abs(cut["speech_start_s_est"] - base["speech_start_s_est"]) <= FRAME_S + 0.001
    assert abs(cut["speech_end_s_est"] - base["speech_end_s_est"]) <= FRAME_S + 0.001


# ------------------------------------------------------------------ acoustic: exact scalings

def test_silence_append_scales_rms_and_clip_fraction_exactly():
    x = _tone_clip(amp=1.5)                                   # peaks above the clip level on purpose
    base = acoustic.measure(x, SR)
    assert base["clip_frac"] > 0
    pad = 20 * FRAME_N
    moved = acoustic.measure(np.concatenate([x, np.zeros(pad)]), SR)
    n = len(x)
    assert moved["peak_dbfs"] == base["peak_dbfs"]
    assert abs(moved["rms_dbfs"] - (base["rms_dbfs"] - 10 * math.log10((n + pad) / n))) <= 0.02
    assert abs(moved["clip_frac"] - base["clip_frac"] * n / (n + pad)) <= 2e-6


def test_gain_shifts_acoustic_levels_by_the_gain_and_keeps_bounds():
    x = _tone_clip()
    base, quiet = acoustic.measure(x, SR), acoustic.measure(x * 0.01, SR)
    for k in ("peak_dbfs", "rms_dbfs", "active_level_dbfs"):
        assert abs((base[k] - quiet[k]) - 40.0) <= 0.02
    assert quiet["lead_s_est"] == base["lead_s_est"]
    assert quiet["speech_end_s_est"] == base["speech_end_s_est"]


# ------------------------------------------------------------------ phone spans: blank relations

_PATH = [-1, 0, 0, 1, -1, 1, 2, 2, -1]
_OWNER = [0, 1, 2]


def test_blank_prepend_shifts_every_frame_exactly():
    base = ct.phone_frames(_PATH, _OWNER, 3)
    moved = ct.phone_frames([-1] * 3 + _PATH, _OWNER, 3)
    assert moved == [[t + 3 for t in frames] for frames in base]
    assert ct.phone_spans([-1] * 3 + _PATH, _OWNER, 3) == [
        (span[0] + 3, span[1] + 3) if span else span for span in ct.phone_spans(_PATH, _OWNER, 3)]


def test_blank_append_changes_nothing():
    assert ct.phone_frames(_PATH + [-1] * 2, _OWNER, 3) == ct.phone_frames(_PATH, _OWNER, 3)
    assert ct.phone_spans(_PATH + [-1] * 2, _OWNER, 3) == ct.phone_spans(_PATH, _OWNER, 3)


def test_internal_blank_insertion_shifts_only_later_frames():
    base = ct.phone_frames(_PATH, _OWNER, 3)
    pos, k = 4, 2
    moved = ct.phone_frames(_PATH[:pos] + [-1] * k + _PATH[pos:], _OWNER, 3)
    expect = [[t if t < pos else t + k for t in frames] for frames in base]
    assert moved == expect


def test_blank_only_and_empty_paths_have_no_spans():
    assert ct.phone_spans([-1, -1, -1], _OWNER, 3) == [None, None, None]
    assert ct.phone_spans([], _OWNER, 3) == [None, None, None]


# ------------------------------------------------------------------ IPA unicode normalisation

def test_segmentation_is_identical_for_nfc_and_nfd_forms():
    nfc = unicodedata.normalize("NFC", "p\u02b0a\u0303\u014b")
    nfd = unicodedata.normalize("NFD", nfc)
    assert nfc != nfd                                         # the fixture really has two forms
    assert phonetics.segment(nfc) == phonetics.segment(nfd)
    assert ct.expected_phones(nfc + " " + nfc) == ct.expected_phones(nfd + " " + nfd)


# ------------------------------------------------------------------ audiomeasures: permutation

def test_batch_permutation_permutes_records_and_keeps_content_measures(tmp_path):
    def wav(name, amp):
        p = tmp_path / name
        sf.write(str(p), _tone_clip(amp=amp), SR)
        return str(p)

    a, c = wav("a.wav", 0.5), wav("c.wav", 0.2)
    forward = audiomeasures.measure_files([a, c])
    reversed_ = audiomeasures.measure_files([c, a])
    assert [r["audio_sha256"] for r in reversed_] == [r["audio_sha256"] for r in forward][::-1]
    by_sha = {r["audio_sha256"]: r for r in forward}
    for r in reversed_:
        other = by_sha[r["audio_sha256"]]
        assert r["measures"] == other["measures"]
        assert r["evaluators"] == other["evaluators"]
