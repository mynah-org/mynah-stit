import json
import random

import pytest
from conftest import tone_wav, words_for, write_manifest

from stit import validate
from stit.cli import main
from stit.profiles import get
from stit.profiles.pocket_tts_phonemic import UnalignedEntry, choose_cut, target_of


def upstream_choose_cut(words, duration, rng, max_voice_prompt_sec=5.0, MIN_CUT_SEC=1.0):
    """Reference copy of the upstream loader's _choose_cut (Kyutai pocket-tts training/dataloader/loader.py, MIT),
    reduced to its inputs, used only to check that the re-implementation consumes the RNG identically."""
    if not words:
        raise UnalignedEntry("no words")
    cuts = []
    for i in range(1, len(words)):
        prev, cur = words[i - 1], words[i]
        if prev["end"] is None or cur["start"] is None:
            continue
        cut = 0.5 * (prev["end"] + cur["start"])
        if cut >= MIN_CUT_SEC and duration - cut >= MIN_CUT_SEC:
            cuts.append((cut, i))
    if cuts:
        window = max_voice_prompt_sec if max_voice_prompt_sec > 0 else float("inf")
        eligible = [(c, i) for c, i in cuts if words[i - 1].get("end") is not None and words[i - 1]["end"] < window]
        cuts = eligible or cuts[:1]
    if not cuts:
        return None
    cut, i = rng.choice(cuts)
    return cut, " ".join(w["word"] for w in words[i:])


def random_words(r: random.Random):
    t, w = r.uniform(0, 0.8), []
    for k in range(r.randint(1, 25)):
        a = t + r.uniform(0.0, 0.6)
        b = a + r.uniform(0.05, 0.7)
        miss = r.random() < 0.05
        w.append({"word": f"w{k}", "start": None if miss else round(a, 3), "end": None if miss else round(b, 3)})
        t = b
    return w, round(t + r.uniform(0, 2.5), 2)


def test_cut_matches_the_upstream_rule_and_rng_sequence():
    gen = random.Random(7)
    rows = [random_words(gen) for _ in range(2000)]
    ra, rb = random.Random(0), random.Random(0)
    for w, d in rows:
        ours = choose_cut(w, d, ra)
        ref = upstream_choose_cut(w, d, rb)
        assert (ours is None) == (ref is None)
        if ours:
            assert ours[0] == ref[0] and " ".join(x["word"] for x in w[ours[1]:]) == ref[1]
    assert ra.random() == rb.random()          # same number of draws


def test_target_rules():
    rng = random.Random(0)
    w = [{"word": "a", "start": 0.2, "end": 1.0}, {"word": "b", "start": 1.2, "end": 2.0},
         {"word": "c", "start": 2.2, "end": 3.0}, {"word": "?", "start": None, "end": None}]
    t = target_of(w, 5.0, rng)
    assert t["has_cut"] and not t["keeps_file_end"] and t["end"] == pytest.approx(3.2)
    w2 = w[:3] + [{"word": "1943", "start": None, "end": None}]
    assert target_of(w2, 5.0, random.Random(0))["keeps_file_end"]
    short = [{"word": "a", "start": 0.1, "end": 0.5}, {"word": "b", "start": 0.6, "end": 1.1}]
    t = target_of(short, 1.4, random.Random(0))
    assert not t["has_cut"] and t["cut"] == 0.0 and t["end"] == pytest.approx(1.3)
    with pytest.raises(UnalignedEntry):
        target_of([], 2.0, random.Random(0))


def test_prompt_cap_limits_the_cut():
    w = [{"word": f"w{i}", "start": i + 0.1, "end": i + 0.9} for i in range(12)]
    for s in range(50):
        c = choose_cut(w, 12.0, random.Random(s))
        assert w[c[1] - 1]["end"] < 5.0


def test_late_alignment_and_trailing_silence_are_held(data, tmp_path):
    _, rows = data
    isl = [(0.3, 1.2), (1.5, 2.6), (2.9, 4.0)]
    d = tmp_path / "cc"
    d.mkdir()
    for i in range(6):     # aligner 1 s late: ~1.2 s of non-speech kept in the EOS target
        p = tone_wav(d / f"cc_{i}.wav", 7.0, isl)
        rows.append({"path": p, "duration": 7.0, "transcript": "w0 w1 w2", "words": words_for(isl, shift_end=1.0),
                     "lang": "cc"})
    m = write_manifest(tmp_path / "m.jsonl", rows)
    rep = validate(m, profile="pocket_tts_phonemic")
    s = rep["per_lang"]
    assert s["aa"]["trail_kept_p50"] == pytest.approx(0.2, abs=0.03)
    assert s["aa"]["aligned_end_minus_energy_end_p50"] == pytest.approx(0.0, abs=0.03)
    assert s["bb"]["trail_kept_p50"] == pytest.approx(0.7, abs=0.03)
    assert s["bb"]["aligned_end_minus_energy_end_p50"] == pytest.approx(0.5, abs=0.03)
    assert s["cc"]["trail_gt_1.0"] == 1.0
    lv = {(f["check"], f.get("group")): f["level"] for f in rep["findings"]}
    assert lv[("pocket.aligned_end_minus_energy_end_p50", "bb")] == "HOLD"
    assert lv[("pocket.trail_gt_1.0", "cc")] == "HOLD"
    assert not any(g == "aa" for (_, g) in lv if lv[(_, g)] in ("WARNING", "HOLD", "FAIL"))
    assert rep["verdict"] == "HOLD"
    assert main(["validate", m, "--quiet"]) == 2


def test_internal_pauses_are_information_not_errors(tmp_path):
    isl = [(0.3, 1.2), (1.5, 2.4), (2.7, 3.4), (4.6, 4.9)]    # a 1.2 s pause inside every possible target
    rows = [{"path": tone_wav(tmp_path / f"p{i}.wav", 4.95, isl), "duration": 4.95, "transcript": "a b c d",
             "words": words_for(isl), "lang": "pp"} for i in range(4)]
    rep = validate(write_manifest(tmp_path / "m.jsonl", rows))
    f = [x for x in rep["findings"] if x["check"] == "pocket.internal_pauses"]
    assert f and f[0]["level"] == "INFO"
    assert rep["verdict"] == "PASS"


def test_missing_audio_with_latents_and_unaligned_rows_fail(tmp_path):
    lat = tmp_path / "l.safetensors"
    lat.write_bytes(b"x")
    isl = [(0.3, 1.2), (1.5, 2.6), (2.9, 4.0)]
    good = tone_wav(tmp_path / "g.wav", 4.3, isl)
    rows = [{"path": str(tmp_path / "missing.wav"), "duration": 4.3, "transcript": "w0 w1 w2",
             "words": words_for(isl), "latents_file": lat.name, "lang": "zz"},
            {"path": good, "duration": 4.3, "transcript": "w0 w1 w2", "lang": "yy"},
            {"path": good, "duration": 4.3, "transcript": "w0 w1 w2", "words": words_for(isl), "lang": "yy"}]
    rep = validate(write_manifest(tmp_path / "m.jsonl", rows))
    fails = {f["check"] for f in rep["findings"] if f["level"] == "FAIL"}
    assert {"integrity.audio_missing_with_latents", "pocket.unaligned_rows"} <= fails
    assert rep["per_lang"]["zz"]["unreadable"] == 1 and rep["verdict"] == "FAIL"
    assert "pocket.language_untrainable" in fails


def test_no_cut_share_and_valid_latents(tmp_path):
    rows = []
    for i in range(10):       # short clips: no boundary with 1 s on both sides
        isl = [(0.1, 0.6), (0.7, 1.2)]
        rows.append({"path": tone_wav(tmp_path / f"s{i}.wav", 1.5, isl), "duration": 1.5, "transcript": "a b",
                     "words": words_for(isl), "lang": "tr"})
    m = write_manifest(tmp_path / "m.jsonl", rows)
    v = write_manifest(tmp_path / "v.jsonl", [{**rows[0], "latents_file": "x.safetensors"}])
    rep = validate(m, valid=v)
    lv = {f["check"]: f["level"] for f in rep["findings"]}
    assert rep["per_lang"]["tr"]["no_cut"] == 1.0 and lv["pocket.no_cut"] == "HOLD"
    assert lv["pocket.valid_latents"] == "FAIL" and lv["split.audio_overlap"] == "FAIL"


def test_exposure_against_intended_shares(data, tmp_path):
    _, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    rep = validate(m, expect_shares={"aa": 0.5, "bb": 0.3, "dd": 0.2})
    lv = {(f["check"], f.get("group")): f["level"] for f in rep["findings"]}
    assert lv[("pocket.exposure_missing", "dd")] == "FAIL"
    assert lv[("pocket.exposure_off", "bb")] == "WARNING"


def test_per_lang_sampling_is_marked_and_parallel_is_identical(data, tmp_path):
    _, rows = data
    m = write_manifest(tmp_path / "m.jsonl", rows)
    a = validate(m, per_lang=3)
    b = validate(m, per_lang=3, workers=2)
    assert a["per_lang"] == b["per_lang"] and a["per_lang"]["aa"]["n"] == 3
    assert any(f["check"] == "coverage.sampled" for f in a["findings"])
    assert get("pocket_tts_phonemic").requirements
