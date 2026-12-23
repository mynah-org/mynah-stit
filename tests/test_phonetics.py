"""Phonetic round-trip core (research skeleton): segmentation, alignment, two-sided feature calibration and the
checkpoint comparison. Synthetic IPA strings only (no audio, no model)."""
from stit import phonetics as _P
from stit.phonetics import (
    FEATURES,
    align,
    calibrate,
    compare,
    error_rates,
    feature_counts,
    rates,
    representable,
    segment,
)


def test_segment_canonicalises_notation():
    assert segment("nˈotte") == ["n", "o", "tː", "e"]                       # stress dropped, geminate unified
    assert segment("notːe") == segment("notte")
    assert segment("t͡ʃao") == segment(["tʃ", "a", "o"]) == ["tʃ", "a", "o"]   # tie bar vs recogniser token
    assert segment("ga") == ["ɡ", "a"]                                     # ASCII g
    assert segment("ilɛ˩ ŋi˥") == ["i", "l", "ɛ", "ŋ", "i"]
    assert segment("ilɛ˩ ŋi˥", keep_tone=True) == ["i", "l", "ɛ", "˩", "ŋ", "i", "˥"]


def test_align_and_error_rates():
    pairs = align(segment("notte"), segment("note"))
    assert pairs == [("n", "n"), ("o", "o"), ("tː", "t"), ("e", "e")]
    er = error_rates(align(["a", "b", "c"], ["a", "c", "d"]))
    assert er["n"] == 3 and er["sub"] + er["del"] + er["ins"] == 2


def test_feature_counts_are_two_sided():
    # a recogniser that always says the plain member: recall 0, false 0 -> J 0 (not a detector)
    refs = ["notte", "note", "palla", "pala"]
    hyps = ["note", "note", "pala", "pala"]
    pairs = [p for r, h in zip(refs, hyps) for p in align(segment(r), segment(h))]
    c = feature_counts(pairs, "length")
    assert c["marked"] == 2 and c["kept"] == 0
    assert rates(c)["j"] == 0.0
    # a recogniser that always says the marked member: recall 1 but false > 0 -> J below 1
    hyps2 = ["notte", "notte", "palla", "palla"]
    pairs2 = [p for r, h in zip(refs, hyps2) for p in align(segment(r), segment(h))]
    r2 = rates(feature_counts(pairs2, "length"))
    assert r2["recall"] == 1.0 and r2["false"] > 0


def test_representable_uses_the_recogniser_inventory():
    assert representable("length", ["a", "aː"])
    assert not representable("ejective", ["k", "t", "a"])
    assert FEATURES["raised_r"]("r̝̊")                                       # voiceless variant still counts


def _rows(lang, ref, hyp, n):
    return [{"lang": lang, "ref": ref, "hyp": hyp, "key": f"{lang}|{i}"} for i in range(n)]


def test_calibrate_statuses():
    rows = (_rows("xx", "pala palla", "pala palla", 30)        # length kept and not invented: USABLE
            + _rows("yy", "pala palla", "pala pala", 30)        # length never kept: UNRELIABLE
            + _rows("zz", "pala palla", "pala palla", 3))       # too few tokens: NOT_MEASURED
    cal = calibrate(rows, features=["length", "ejective"], inventory=["p", "a", "l", "lː"], min_marked=20)
    cells = cal["cells"]
    assert cells["xx|length"]["status"] == "USABLE"
    assert cells["yy|length"]["status"] == "UNRELIABLE"
    assert cells["zz|length"]["status"] == "NOT_MEASURED"
    assert cells["xx|ejective"]["status"] == "NOT_MEASURED"                  # not in the inventory
    assert cells["xx|PER"]["status"] == "FLOOR" and cells["xx|PER"]["per"] == 0.0


def test_compare_scores_only_calibrated_cells_and_flags_a_paired_loss():
    cal = calibrate(_rows("xx", "pala palla", "pala palla", 30), features=["length"], min_marked=20)
    base = _rows("xx", "pala palla", "pala palla", 30) + _rows("yy", "pala palla", "pala palla", 30)
    cand = _rows("xx", "pala palla", "pala pala", 30) + _rows("yy", "pala palla", "pala pala", 30)
    out = compare(base, cand, cal, features=["length"])["cells"]
    assert out["xx|length"]["status"] == "WARNING" and out["xx|length"]["only_base"] == 30
    assert out["yy|length"]["status"] == "NOT_MEASURED"                     # never calibrated: not judged
    assert out["xx|PER"]["real_speech_floor"] == 0.0




def test_segment_prefix_keeps_click_accompaniment_and_default_is_unchanged():
    assert _P.segment("liᵑǀi ᶢǃa") == ["l", "i", "ᵑ", "ǀ", "i", "ᶢ", "ǃ", "a"]
    assert _P.segment("liᵑǀi ᶢǃa", prefix=True) == ["l", "i", "ᵑǀ", "i", "ᶢǃ", "a"]
    rows = [{"lang": "xh", "ref": "liᵑǀi", "hyp": ["l", "i", "ᵑǀ", "i"]}] * 40
    cal = _P.calibrate(rows, features=["click"], inventory=["l", "i", "ᵑǀ"], prefix=True)
    assert cal["cells"]["xh|click"]["recall"] == 1.0
