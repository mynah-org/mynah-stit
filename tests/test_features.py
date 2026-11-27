"""stit.features/0: identity and key, store verification, canary invalidation, numpy extractors, token pooling."""
import json

import numpy as np
import pytest
import soundfile as sf

from stit import dsp_features as D
from stit import features as F
from stit import tokens as T

SR = 16000


def _tone(f=200.0, sec=1.0, sr=SR, amp=0.3):
    t = np.arange(int(sec * sr)) / sr
    return amp * np.sin(2 * np.pi * f * t)


def _wav(tmp_path, x, sr=SR, name="a.wav", subtype="PCM_16"):
    p = tmp_path / name
    sf.write(p, x, sr, subtype=subtype)
    return str(p)


# --------------------------------------------------------------------------------------------- identity and key
def test_identity_changes_with_config_input_and_weights_but_not_licence():
    base = F.extractor_identity("x", "1", "dsp", {"a": 1}, D.NATIVE)
    assert F.record_key("0" * 64, base) == F.record_key("0" * 64, F.extractor_identity("x", "1", "dsp", {"a": 1},
                                                                                         D.NATIVE))
    for other in (F.extractor_identity("x", "1", "dsp", {"a": 2}, D.NATIVE),
                  F.extractor_identity("x", "2", "dsp", {"a": 1}, D.NATIVE),
                  F.extractor_identity("x", "1", "dsp", {"a": 1}, dict(D.NATIVE, window="crop:200ms")),
                  F.extractor_identity("x", "1", "dsp", {"a": 1}, D.NATIVE, numeric="cuda-fp16")):
        assert F.record_key("0" * 64, base) != F.record_key("0" * 64, other)
    n1 = F.extractor_identity("n", "1", "neural", {}, D.NATIVE, weights_sha256="a" * 64, revision="r1")
    n2 = F.extractor_identity("n", "1", "neural", {}, D.NATIVE, weights_sha256="b" * 64, revision="r1")
    assert F.extractor_id(n1) != F.extractor_id(n2)
    e1, e2 = D.energy(), D.energy()
    e2.licence = {"code": "something else"}
    assert e1.id == e2.id                                                    # licence is recorded, never hashed
    with pytest.raises(ValueError):
        F.extractor_identity("n", "1", "neural", {}, D.NATIVE)               # neural without weights hash


def test_key_is_file_content_not_path(tmp_path):
    x = _tone()
    a = _wav(tmp_path, x, name="a.wav")
    b = _wav(tmp_path, x, name="b.wav")                                       # same bytes, other name
    c = _wav(tmp_path, x, name="c.wav", subtype="FLOAT")                      # other container, other bytes
    store = F.FeatureStore(tmp_path / "store")
    ra, _ = F.extract(a, D.energy(), store)
    rb, _ = F.extract(b, D.energy(), store)
    rc, _ = F.extract(c, D.energy(), store)
    assert ra["id"] == rb["id"] and ra["id"] != rc["id"]
    assert ra["audio"]["sha256"] != rc["audio"]["sha256"]
    assert len(list(store.records())) == 2


# --------------------------------------------------------------------------------------------- store
def test_store_round_trip_and_payload_verification(tmp_path):
    p = _wav(tmp_path, _tone())
    store = F.FeatureStore(tmp_path / "store")
    rec, arrays = F.extract(p, D.balance(), store)
    assert rec["status"] == "MEASURED" and F.validate(rec) == []
    assert rec["payload"]["sha256"] == F.arrays_sha256(arrays)
    rec2, arrays2, why = store.read(rec["id"])
    assert why == "" and rec2 == rec and all(np.array_equal(arrays[k], arrays2[k], equal_nan=True) for k in arrays)
    # a tampered payload is detected, not trusted
    bad = dict(arrays, tilt_db=arrays["tilt_db"] + 1)
    store.put(rec["id"], bad)
    assert store.read(rec["id"])[2] == "payload sha256 mismatch"
    # and a later extract recomputes it
    rec3, arrays3 = F.extract(p, D.balance(), store)
    assert np.array_equal(arrays3["tilt_db"], arrays["tilt_db"], equal_nan=True)
    assert store.read(rec["id"])[2] == ""


def test_store_layout_matches_the_direct_runner(tmp_path):
    store = F.FeatureStore(tmp_path)
    key = "ab" + "0" * 62
    assert store.path(key) == tmp_path / "ab" / f"{key}.npz"
    store.put(key, {"v": np.arange(3)})
    assert np.array_equal(store.get(key)["v"], np.arange(3))
    (tmp_path / "ab" / f"{key}.npz").write_bytes(b"broken")
    assert store.get(key) is None                                            # damaged = miss


def test_abstained_is_stored_error_is_not(tmp_path):
    store = F.FeatureStore(tmp_path / "store")
    rec, _ = F.extract(_wav(tmp_path, np.zeros(SR), name="silent.wav"), D.energy(), store)
    assert rec["status"] == "ABSTAINED" and rec["reason"] == "digital silence"
    assert store.read(rec["id"])[2] == ""

    def boom(x, sr, cfg):
        raise RuntimeError("extractor failed")
    ex = F.Extractor("dsp:boom", "1", "dsp", {}, D.NATIVE, boom)
    rec, _ = F.extract(_wav(tmp_path, _tone(), name="t.wav"), ex, store)
    assert rec["status"] == "ERROR" and "extractor failed" in rec["reason"]
    assert store.read(rec["id"])[2] == "missing"
    with pytest.raises(ValueError):
        store.write(rec, {})


def test_input_over_the_extractor_limit_is_abstained_not_error(tmp_path):
    ex = F.Extractor("dsp:t", "1", "dsp", {}, D.NATIVE, D.energy_tracks, max_seconds=0.5)
    ex.config = D.ENERGY_CFG
    rec, _ = F.extract(_wav(tmp_path, _tone(sec=1.0)), ex, F.FeatureStore(tmp_path / "s"))
    assert rec["status"] == "ABSTAINED" and "longer than 0.5 s" in rec["reason"]


def test_record_does_not_contain_labels(tmp_path):
    rec, _ = F.extract(_wav(tmp_path, _tone()), D.energy(), None)
    text = json.dumps(rec)
    for field in ("item", "system", "text", "transcript", "label", "cls", "word"):
        assert f'"{field}"' not in text


# --------------------------------------------------------------------------------------------- canary
def test_canary_is_deterministic_and_detects_a_changed_extractor(tmp_path):
    assert np.array_equal(F.canary_clip(), F.canary_clip())
    ex = D.energy()
    assert F.canary_check(ex, tmp_path, host="h")["status"] == "stored"
    assert F.canary_check(ex, tmp_path, host="h")["status"] == "match"
    # same identity, numbers changed (e.g. a library upgrade): the canary flags it as stale

    def drift(x, sr, cfg):
        out = D.energy_tracks(x, sr, cfg)
        a, info = out["rms_db"]
        out["rms_db"] = (a + np.float32(0.01), info)
        return out
    changed = F.Extractor("dsp:energy", "1", "dsp", ex.config, D.NATIVE, drift, code={"package": "stit"})
    assert changed.id == ex.id
    r = F.canary_check(changed, tmp_path, host="h")
    assert r["status"] == "STALE" and r["max_dev"] > 0
    assert F.canary_check(ex, tmp_path, host="other")["status"] == "stored"      # per host class


def test_canary_relative_tolerance_is_scaled_per_array(tmp_path):
    def act(x, sr, cfg):
        a = np.array([1e-9, 1.0, -2.0], dtype=np.float32)
        return {"h": (a * cfg["g"], F.track_info(a, 0.02, 0.01))}
    inp = dict(D.NATIVE, samplerate=16000)
    ref = F.Extractor("neural:t", "1", "neural", {"g": 1.0}, inp, act, weights_sha256="a" * 64, tolerance=1e-3)
    assert F.canary_check(ref, tmp_path, host="h")["status"] == "stored"

    def act2(x, sr, cfg):                              # tiny absolute drift on every element, huge on the 1e-9 one
        a, info = act(x, sr, cfg)["h"]
        return {"h": (a + np.float32(1e-4), info)}
    near = F.Extractor("neural:t", "1", "neural", {"g": 1.0}, inp, act2, weights_sha256="a" * 64, tolerance=1e-3)
    assert F.canary_check(near, tmp_path, host="h")["status"] == "match"

    def act3(x, sr, cfg):
        a, info = act(x, sr, cfg)["h"]
        return {"h": (a * np.float32(1.01), info)}
    far = F.Extractor("neural:t", "1", "neural", {"g": 1.0}, inp, act3, weights_sha256="a" * 64, tolerance=1e-3)
    assert F.canary_check(far, tmp_path, host="h")["status"] == "STALE"


def test_every_builtin_extractor_passes_its_canary(tmp_path):
    for ex in D.builtin():
        assert F.canary_check(ex, tmp_path)["status"] == "stored"
        assert F.canary_check(ex, tmp_path)["status"] == "match", ex.id


# --------------------------------------------------------------------------------------------- extractors
def test_energy_levels_bands_and_time_base():
    x = np.concatenate([np.zeros(SR // 2), _tone(f=700.0, sec=0.5)])
    out = D.energy_tracks(x, SR, D.ENERGY_CFG)
    rms, info = out["rms_db"]
    assert info["hop_s"] == 0.005 and info["offset_s"] == 0.0125
    centre = info["offset_s"] + info["hop_s"] * np.arange(len(rms))
    loud = rms[centre > 0.6]
    assert abs(float(np.median(loud)) - 20 * np.log10(0.3 / np.sqrt(2))) < 0.1      # RMS of a 0.3 sine
    assert np.all(rms[centre < 0.48] < -100)
    bands, binfo = out["band_db"]
    assert binfo["columns"][1] == "500-1000Hz"
    assert np.all(np.argmax(bands[centre > 0.6], axis=1) == 1)                       # 700 Hz in 500-1000
    assert abs(float(np.median(bands[centre > 0.6, 1])) - float(np.median(loud))) < 0.5
    env, einfo = out["envelope_db"]
    assert einfo["hop_s"] == 0.001 and len(env) > 900


def test_band_above_nyquist_is_missing_not_zero():
    out = D.energy_tracks(_tone(sec=0.3, sr=8000), 8000, D.ENERGY_CFG)
    bands = out["band_db"][0]
    assert np.all(np.isnan(bands[:, 4])) and np.all(np.isfinite(bands[:, 0]))


def test_balance_separates_low_and_high_sounds():
    rng = np.random.default_rng(0)
    low = D.balance_tracks(_tone(f=300.0, sec=0.4), SR, D.BALANCE_CFG)
    hiss = D.fft_bandpass(rng.standard_normal(int(0.4 * SR)) * 0.1, SR, 3000, 7000)
    high = D.balance_tracks(hiss, SR, D.BALANCE_CFG)
    assert np.median(high["tilt_db"][0]) > np.median(low["tilt_db"][0]) + 20
    assert 3500 < np.median(high["centroid_hz"][0]) < 6500
    assert np.median(high["slope_db_per_khz"][0]) > np.median(low["slope_db_per_khz"][0])


def test_lpc_formants_recover_resonances_of_a_synthetic_vowel():
    # pulse train through two resonators at 700 and 1200 Hz (an /a/-like vowel)
    sr, f0 = 16000, 120
    n = int(0.5 * sr)
    e = np.zeros(n)
    e[::sr // f0] = 1.0
    y = e
    for fc, bw in ((700, 80), (1200, 90), (2600, 120)):
        r = np.exp(-np.pi * bw / sr)
        a1, a2 = -2 * r * np.cos(2 * np.pi * fc / sr), r * r
        out = np.zeros(n)
        for i in range(n):
            out[i] = y[i] - a1 * (out[i - 1] if i else 0) - a2 * (out[i - 2] if i > 1 else 0)
        y = out
    tr = D.formant_tracks(y / np.abs(y).max() * 0.5, sr, D.FORMANT_CFG)
    Fm, rel = tr["formant_hz"][0], tr["reliable"][0]
    assert rel.mean() > 0.8
    med = np.nanmedian(Fm[rel], axis=0)
    assert abs(med[0] - 700) < 60 and abs(med[1] - 1200) < 80 and abs(med[2] - 2600) < 150


def test_lpc_matches_a_known_ar_process():
    rng = np.random.default_rng(1)
    a_true = np.array([1.0, -1.3, 0.6])
    e = rng.standard_normal(20000)
    x = np.zeros_like(e)
    for i in range(len(e)):
        x[i] = e[i] - a_true[1] * (x[i - 1] if i else 0) - a_true[2] * (x[i - 2] if i > 1 else 0)
    a = D.lpc(x, 2)
    assert np.allclose(a, a_true, atol=0.03)
    assert D.lpc(np.zeros(100), 4) is None


def test_energy_spans_find_speech_islands_and_merge_short_gaps():
    x = np.concatenate([np.zeros(SR // 2), _tone(sec=0.4), np.zeros(int(0.05 * SR)), _tone(sec=0.3),
                        np.zeros(SR // 2), _tone(sec=0.2), np.zeros(SR // 4)])
    spans = D.energy_spans(x, SR, D.VAD_CFG)["spans_s"][0]
    assert spans.shape == (2, 2)
    assert abs(spans[0, 0] - 0.5) <= 0.02 and abs(spans[0, 1] - 1.25) <= 0.02         # gap of 50 ms closed
    assert abs(spans[1, 0] - 1.75) <= 0.02 and abs(spans[1, 1] - 1.95) <= 0.02


def test_fft_resample_keeps_a_tone():
    y = D.fft_resample(_tone(f=440.0, sec=0.5), SR, 10000)
    assert len(y) == 5000
    spec = np.abs(np.fft.rfft(y))
    assert abs(np.argmax(spec) * 10000 / len(y) - 440) < 3
    assert abs(np.sqrt(np.mean(y ** 2)) - 0.3 / np.sqrt(2)) < 0.01


# --------------------------------------------------------------------------------------------- tokens
def test_frame_range_uses_integer_frames_and_never_returns_empty():
    info = {"hop_s": 0.02, "offset_s": 0.0}
    assert T.frame_range(info, 100, 0.28, 0.30) == (14, 15)                   # one-frame gap is one frame
    assert T.frame_range(info, 100, 0.20, 0.40) == (10, 20)
    assert T.frame_range(info, 100, 0.301, 0.305) == (15, 16)                 # shorter than a hop: nearest frame
    assert T.frame_range(info, 10, 5.0, 6.0) == (9, 10)                       # beyond the end: clamped


def test_pool_mean_thirds_centre_and_nan():
    a = np.arange(10, dtype=np.float64)[:, None] * np.array([[1.0, -1.0]])
    info = {"hop_s": 0.01, "offset_s": 0.005}
    assert np.allclose(T.pool(a, info, 0.0, 0.06), [2.5, -2.5])
    th = T.pool(a, info, 0.0, 0.06, "thirds")
    assert th.shape == (6,) and np.allclose(th[::2], [0.5, 2.5, 4.5])
    assert np.allclose(T.pool(a, info, 0.0, 0.01, "thirds")[::2], [0, 0, 0])   # one frame: repeated
    assert np.allclose(T.pool(a, info, 0.0, 0.06, "centre"), [3, -3])
    b = a.copy()
    b[1, 0] = np.nan
    assert np.isclose(T.pool(b, info, 0.0, 0.03)[0], 1.0)


def test_token_records_carry_the_label_policy_and_group_units():
    t = T.make_token("marked", "a" * 64, 0.1, 0.2, "blind-A", ["dsp:energy@1+x"], word="řeka", corpus="fleurs",
                     recording="cs|1")
    assert T.group_key(t, "speaker") == "rec:cs|1"                            # no speaker id: recording, said so
    assert T.group_key(dict(t, speaker="s7"), "speaker") == "spk:s7"
    with pytest.raises(ValueError):
        T.make_token("marked", "a" * 64, 0.2, 0.1, "own", ["x"])
    with pytest.raises(ValueError):
        T.make_token("marked", "a" * 64, 0.1, 0.2, "guessed", ["x"])
