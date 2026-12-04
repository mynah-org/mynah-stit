"""stit.speech_bounds: level-independent speech boundaries (synthetic tones and noise only)."""
import numpy as np

from stit import acoustic
from stit import speech_bounds as SB

SR = 16000


def _speech(sec, level_db=-20.0, seed=0):
    """A vowel-like harmonic signal with a 4 Hz amplitude envelope (never fully silent inside)."""
    t = np.arange(int(sec * SR)) / SR
    x = sum(np.sin(2 * np.pi * f * t) / (i + 1) for i, f in enumerate((150, 300, 450, 900)))
    x *= 0.6 + 0.4 * np.sin(2 * np.pi * 4 * t) ** 2
    return x / np.sqrt(np.mean(x ** 2)) * 10 ** (level_db / 20)


def _fricative(sec, level_db, seed=1):
    return np.random.default_rng(seed).standard_normal(int(sec * SR)) * 10 ** (level_db / 20)


def _noise(sec, level_db=-80.0, seed=2):
    return np.random.default_rng(seed).standard_normal(int(sec * SR)) * 10 ** (level_db / 20)


def _clip(lead, speech, trail, level_db=-20.0, tail=None):
    parts = [_noise(lead, seed=3), _speech(speech, level_db)]
    if tail is not None:
        parts.append(_fricative(tail, level_db - 25))
    parts.append(_noise(trail, seed=4))
    return np.concatenate(parts)


def test_boundaries_of_a_clean_clip():
    m = SB.measure(_clip(0.3, 2.0, 1.5), SR)
    assert m["speech_found"] and abs(m["speech_start_s_est"] - 0.3) <= 0.04 and abs(m["speech_end_s_est"] - 2.3) <= 0.04
    assert abs(m["trail_s_est"] - 1.5) <= 0.04 and abs(m["effective_speech_s_est"] - 2.0) <= 0.06


def test_case_quiet_output_counted_as_silence():
    loud, quiet = _clip(0.2, 2.0, 1.0, -20.0), _clip(0.2, 2.0, 1.0, -20.0) * 10 ** (-40 / 20)  # active ~ -60 dBFS
    assert acoustic.measure(quiet, SR)["silent"] is True        # the absolute floor misses it
    a, b = SB.measure(loud, SR), SB.measure(quiet, SR)
    assert b["speech_found"] and abs(a["speech_end_s_est"] - b["speech_end_s_est"]) <= 0.02


def test_final_voiceless_consonant_is_speech():
    m = SB.measure(_clip(0.2, 1.5, 1.0, tail=0.12), SR)
    assert m["speech_end_s_est"] >= 0.2 + 1.5 + 0.08


def test_silence_and_digital_zero_have_no_speech():
    assert SB.measure(_noise(2.0), SR)["speech_found"] is False
    assert SB.measure(np.zeros(SR), SR)["speech_found"] is False


def test_case_trailing_silence_is_not_length():
    base, trimmed = _clip(0.2, 3.0, 2.5), _clip(0.2, 3.0, 0.2)          # same speech, less trailing silence
    truncated = _clip(0.2, 2.0, 0.2)                                    # the last third of the speech is lost
    mb, mt, mc = (SB.measure(x, SR) for x in (base, trimmed, truncated))
    total = len(trimmed) / len(base) - 1
    eff = mt["effective_speech_s_est"] / mb["effective_speech_s_est"] - 1
    cut = mc["effective_speech_s_est"] / mb["effective_speech_s_est"] - 1
    assert total < -0.10 and abs(eff) <= 0.03 and cut < -0.25


def test_deterministic_and_config_hash():
    x = _clip(0.2, 1.0, 0.5)
    assert SB.measure(x, SR) == SB.measure(x, SR)
    assert SB.config_sha256() == SB.config_sha256({}) != SB.config_sha256({"rel_range_db": 40.0})


def _content(lead, speech):
    return lead, lead + speech


def test_hybrid_end_is_anchored_on_recognised_content():
    x = _clip(0.3, 2.0, 1.5)
    m = SB.measure_hybrid(x, SR, *_content(0.3, 1.9))           # recogniser's last phone frame a little early
    assert m["speech_found"] and abs(m["speech_end_s_est"] - 2.3) <= 0.04   # extended by the contiguous energy


def test_hybrid_added_noise_does_not_move_the_end():
    x = _clip(0.3, 2.0, 1.5, level_db=-45.0)
    y = x + np.random.default_rng(9).standard_normal(len(x)) * 10 ** (-70 / 20)
    a, b = SB.measure_hybrid(x, SR, 0.3, 2.25), SB.measure_hybrid(y, SR, 0.3, 2.25)
    assert abs(a["speech_end_s_est"] - b["speech_end_s_est"]) <= 0.10


def test_hybrid_energy_never_cuts_inside_content_and_no_content_is_empty():
    x = _clip(0.3, 2.0, 1.5, tail=0.3)                           # quiet tail the energy floor may drop
    m = SB.measure_hybrid(x, SR, 0.3, 2.55)
    assert m["speech_end_s_est"] >= 2.55
    assert SB.measure_hybrid(x, SR, None, None)["speech_found"] is False


def test_hybrid_does_not_extend_through_a_pause_into_noise():
    x = np.concatenate([_noise(0.3, seed=5), _speech(1.0), _noise(0.5, seed=6), _fricative(0.5, -50),
                        _noise(1.0, seed=7)])
    m = SB.measure_hybrid(x, SR, 0.3, 1.3)                       # content ends at 1.3 s; a later burst is not content
    assert m["speech_end_s_est"] <= 1.36
