"""stit.prompt_quality: level / activity measures, gain behaviour, feature record + observations, INFO-only screen."""
import numpy as np
import soundfile as sf

from stit import features as F
from stit import observation as O
from stit import prompt_quality as Q

SR = 16000


def _speech_like(sec=5.0, sr=SR, amp=0.3, on=(0.0, 5.0), seed=0):
    """Amplitude-modulated harmonic tone inside ``on`` seconds, digital silence elsewhere."""
    t = np.arange(int(sec * sr)) / sr
    x = amp * (0.6 * np.sin(2 * np.pi * 150 * t) + 0.3 * np.sin(2 * np.pi * 450 * t))
    x *= 0.55 + 0.45 * np.sin(2 * np.pi * 4 * t)
    x[(t < on[0]) | (t >= on[1])] = 0.0
    return x


def _p0_reference(x, sr, sec=5.0, fr=0.02):
    """The P0 prompt_stats.py definitions (lab script), at the native rate."""
    w = x[: int(sec * sr)]
    f = int(fr * sr)
    n = w.size // f
    db = 20 * np.log10(np.sqrt((w[: n * f].reshape(n, f) ** 2).mean(1)) + 1e-12)
    return {"peak": 20 * np.log10(np.abs(w).max() + 1e-12), "rms": 20 * np.log10(np.sqrt((w ** 2).mean()) + 1e-12),
            "rel": (db > db.max() - 35.0).sum() * fr, "abs": (db > -50.0).sum() * fr,
            "dyn": np.percentile(db, 95) - np.percentile(db, 10)}


def test_levels_of_a_known_sine():
    t = np.arange(SR * 2) / SR
    m = Q.measure(0.1 * np.sin(2 * np.pi * 200 * t), SR)
    assert abs(m["peak_dbfs"] - (-20.0)) < 0.01
    assert abs(m["rms_dbfs"] - (-20.0 - 3.0103)) < 0.01
    assert m["clip_frac"] == 0.0 and abs(m["window_s"] - 2.0) < 1e-9 and abs(m["source_s"] - 2.0) < 1e-9


def test_parity_with_the_p0_lab_definitions():
    x = _speech_like(sec=7.0, on=(0.3, 4.1))
    m, r = Q.measure(x, SR), _p0_reference(x, SR)
    assert abs(m["peak_dbfs"] - r["peak"]) < 1e-6 and abs(m["rms_dbfs"] - r["rms"]) < 1e-6
    assert abs(m["active_rel_s_est"] - r["rel"]) < 1e-9 and abs(m["active_abs_s_est"] - r["abs"]) < 1e-9
    assert abs(m["dyn_range_db"] - r["dyn"]) < 1e-6
    assert abs(m["window_s"] - 5.0) < 1e-9 and abs(m["source_s"] - 7.0) < 1e-9     # only the first 5 s analysed


def test_quiet_is_not_sparse():
    """A gain change moves peak / RMS / absolute activity, not the relative activity; a sparse prompt has low
    relative activity at a normal level: the two measures separate 'quiet' from 'sparse'."""
    x = _speech_like()
    a, b = Q.measure(x, SR), Q.measure(x * 10 ** (-40 / 20), SR)
    assert abs((a["peak_dbfs"] - b["peak_dbfs"]) - 40.0) < 1e-6 and abs((a["rms_dbfs"] - b["rms_dbfs"]) - 40.0) < 1e-6
    assert a["active_rel_s_est"] == b["active_rel_s_est"]
    assert b["active_abs_s_est"] < a["active_abs_s_est"]
    s = Q.measure(_speech_like(on=(0.0, 1.2)), SR)
    assert abs(s["active_rel_s_est"] - 1.2) <= 0.04 and abs(s["silence_ratio_est"] - 0.76) <= 0.01
    assert s["peak_dbfs"] > -15


def test_clipping_share():
    x = _speech_like(amp=4.0)
    x = np.clip(x, -1.0, 1.0)
    m = Q.measure(x, SR)
    assert m["clip_frac"] > 0.01 and m["peak_dbfs"] > -0.01


def test_whole_file_window_is_another_identity(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, _speech_like(sec=6.0), SR, subtype="FLOAT")
    head, whole = Q.prompt_level(), Q.prompt_level({"window_s": None})
    assert head.id != whole.id
    store = F.FeatureStore(tmp_path / "store")
    rh, ah = F.extract(str(p), head, store)
    rw, aw = F.extract(str(p), whole, store)
    assert rh["status"] == rw["status"] == "MEASURED" and rh["id"] != rw["id"]
    assert abs(Q.summary(ah)["window_s"] - 5.0) < 1e-9 and abs(Q.summary(aw)["window_s"] - 6.0) < 1e-9
    again, a2 = F.extract(str(p), head, store)                          # read back from the store, verified
    assert again["id"] == rh["id"] and Q.summary(a2) == Q.summary(ah)
    assert F.canary_check(head, tmp_path / "store")["status"] == "stored"
    assert F.canary_check(head, tmp_path / "store")["status"] == "match"


def test_observations_are_valid_and_carry_the_extractor(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, _speech_like(), SR, subtype="FLOAT")
    ex = Q.prompt_level()
    rec, arr = F.extract(str(p), ex, None)
    ob = Q.observations(rec, arr, "sw/0/clone", "fleurs-prompts", ex, lang="sw", condition="clone")
    assert [o["measure"] for o in ob] == list(Q.MEASURES)
    assert all(O.validate(o) == [] and o["status"] == "MEASURED" for o in ob)
    assert ob[0]["evaluator"]["upstream"] == [ex.id] and ob[0]["unit"] == "dBFS"
    s = tmp_path / "s.wav"
    sf.write(s, np.zeros(SR * 2), SR)
    rec, arr = F.extract(str(s), ex, None)                               # digital silence: ABSTAINED, with reason
    ob = Q.observations(rec, arr, "x", "y", ex)
    assert all(o["status"] == "ABSTAINED" and o["reason"] for o in ob)


def test_screen_is_info_only_without_reference_and_relative_with_one():
    rng = np.random.default_rng(1)
    ref = {f"r{i}": Q.measure(_speech_like(amp=float(a)), SR) for i, a in enumerate(rng.uniform(0.1, 0.6, 30))}
    quiet = Q.measure(_speech_like(amp=0.003), SR)
    items = {"quiet": quiet, "normal": Q.measure(_speech_like(amp=0.3), SR)}
    n0 = Q.screen(items)
    assert {n["triage"] for n in n0} == {"INFO"}
    n1 = Q.screen(items, ref)
    hits = {(n["item"], n["measure"]) for n in n1 if n["triage"] == "INVESTIGATE"}
    assert ("quiet", "peak_dbfs") in hits and ("quiet", "rms_dbfs") in hits
    assert not any(k == "normal" for k, _ in hits)
    assert {n["triage"] for n in n1} <= {"INFO", "INVESTIGATE"}                 # never FAIL / REJECT
    amps = rng.uniform(0.001, 0.005, 30)
    quiet_ref = {f"q{i}": Q.measure(_speech_like(amp=float(a)), SR) for i, a in enumerate(amps)}
    n2 = Q.screen(items, quiet_ref)                       # the reference decides, not a constant
    flagged = {(n["item"], n["measure"]) for n in n2 if n["triage"] == "INVESTIGATE"}
    assert ("quiet", "peak_dbfs") not in flagged
    small = dict(list(ref.items())[:5])
    assert {n["triage"] for n in Q.screen(items, small)} == {"INFO"}            # too small a reference: no triage
