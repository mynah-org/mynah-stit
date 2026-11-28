"""Acoustic contrast evaluator: real-speech validation controls and the gated minimal-pair comparison."""
import random

from stit import calibration, contrast


def _toks(sep=1000.0, n_words=40, per=6, seed=0, corpora=("A", "B"), contexts=("a", "i")):
    rng, out = random.Random(seed), []
    for w in range(n_words):
        word, ctx, corp = f"w{w}", contexts[w % len(contexts)], corpora[(w // 4) % len(corpora)]
        cls = "marked" if w % 4 < 2 else "plain"
        bias = rng.gauss(0, 150)                                  # tokens of a word share a bias (clustered)
        for _ in range(per):
            v = 3000 + (sep if cls == "marked" else 0) + bias + rng.gauss(0, 300)
            out.append({"cls": cls, "value": v, "word": word, "corpus": corp, "context": ctx})
    return out


EV = contrast.evaluator("centroid")


def test_auc_threshold_and_sign_test():
    assert contrast.auc([2, 3], [0, 1]) == 1.0 and contrast.auc([1], [1]) == 0.5 and contrast.auc([], [1]) is None
    assert contrast.youden([5, 6, 7], [1, 2, 3]) == 5
    assert contrast.sign_test(10, 0) < 0.01 and contrast.sign_test(3, 3) == 1.0


def test_a_separating_cue_validates_and_a_label_following_cue_is_rejected():
    reg = contrast.validate(_toks(), EV, "centroid", "cs", "raised_r", min_tokens=20)
    pooled = [c for c in reg["cells"] if c["scope"]["condition"] is None][0]
    assert pooled["status"] == calibration.VALIDATED
    assert set(pooled["tests"]) == {"real_speech", "wrong_label", "unseen_word", "unseen_corpus"}
    noise = contrast.validate(_toks(sep=0.0), EV, "centroid", "cs", "raised_r", min_tokens=20)
    assert all(c["status"] != calibration.VALIDATED for c in noise["cells"])
    few = contrast.validate(_toks(n_words=8, per=2), EV, "centroid", "cs", "raised_r", min_tokens=20)
    assert all(c["status"] == calibration.NOT_TESTED and "tokens" in c["reason"] for c in few["cells"])


def test_word_bootstrap_is_wider_than_token_level_chance_and_shuffle_collapses():
    t = _toks(sep=300.0)
    lo, hi = contrast.bootstrap_auc(t, n=200)
    assert lo < contrast.auc(*contrast._pn(t)) < hi
    assert contrast.shuffled(t, n=100)["mean"] < 0.6


def test_gated_compare_averages_seeds_counts_missing_and_respects_calibration():
    reg = contrast.validate(_toks(), EV, "centroid", "cs", "raised_r", min_tokens=20)
    rows = []
    for u in range(12):
        for s in range(4):
            rows.append({"unit": f"u{u}", "seed": s, "context": "a" if u % 2 else "i",
                         "base": 1000.0 + s, "cand": None if (u == 0) else 200.0 + s})
    rows.append({"unit": "u99", "seed": 0, "context": "o", "base": 5.0, "cand": 1.0})       # uncalibrated context
    res = contrast.gated_compare(rows, "base", "cand", reg, EV, "centroid", "cs", "raised_r")
    assert res["cells"]["o"]["verdict"] == "NOT_MEASURED"
    assert res["cells"]["*"]["missing_units"] == ["u0"] and res["cells"]["*"]["compared"] == 11
    assert res["cells"]["*"]["verdict"] == "FAIL" and res["verdict"] == "FAIL"
    other = dict(EV, version="2")
    assert contrast.gated_compare(rows, "base", "cand", reg, other, "centroid", "cs", "raised_r")["cells"]["a"][
        "verdict"] == "NOT_MEASURED"


def test_wrong_label_null_exposes_a_context_confound_in_the_pooled_cell():
    rng, t = random.Random(5), []
    for w in range(80):                       # no class effect within a context, but classes sit in high contexts
        ctx = "hi" if w % 2 else "lo"
        cls = "marked" if (w % 2 and w % 10) or (not w % 2 and w % 10 == 0) else "plain"
        for _ in range(4):
            t.append({"cls": cls, "value": (4000 if ctx == "hi" else 2000) + rng.gauss(0, 200), "word": f"w{w}",
                      "corpus": "A", "context": ctx})
    reg = contrast.validate(t, EV, "centroid", "cs", "raised_r", min_tokens=5)
    pooled = [c for c in reg["cells"] if c["scope"]["condition"] is None][0]
    assert pooled["tests"]["real_speech"]["auc"] > 0.8               # looks like a great cue when pooled
    assert pooled["tests"]["wrong_label"]["mean"] > 0.55 and not pooled["tests"]["wrong_label"]["pass"]
    assert pooled["status"] == calibration.REJECTED
