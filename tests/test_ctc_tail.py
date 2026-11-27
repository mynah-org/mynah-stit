"""CTC prefix-end posterior: exact against a brute-force enumeration of all alignments, CTC edge cases, the mapping
layer and the abstentions."""
import itertools
import math

import numpy as np
import pytest

from stit import ctc_tail as ct
from stit.observation import ABSTAINED, MEASURED, validate

BLANK = 0


def _logp(T, V, seed):
    rng = np.random.default_rng(seed)
    z = rng.normal(size=(T, V)) * 1.5
    return z - np.log(np.exp(z).sum(1, keepdims=True))


def _collapse(path):
    out, prev = [], None
    for p in path:
        if p != prev and p != BLANK:
            out.append(p)
        prev = p
    return tuple(out)


def _brute(logp, targets):
    """log P(collapse(path) == targets[:k]) for every k by enumerating all V^T frame paths."""
    T, V = logp.shape
    tot = [0.0] * (len(targets) + 1)
    for path in itertools.product(range(V), repeat=T):
        c = _collapse(path)
        for k in range(len(targets) + 1):
            if c == tuple(targets[:k]):
                tot[k] += math.exp(sum(logp[t, p] for t, p in enumerate(path)))
    return [math.log(x) if x > 0 else -math.inf for x in tot]


@pytest.mark.parametrize("T,V,targets,seed", [
    (4, 3, [1, 2], 0), (5, 3, [1, 1], 1), (5, 3, [1, 2, 1], 2), (6, 3, [2, 2, 2], 3), (3, 2, [1], 4),
    (5, 4, [3, 1, 3, 2], 5), (6, 3, [1, 2, 2, 1], 6), (1, 3, [1], 7), (2, 3, [1, 1], 8)])
def test_forward_matches_brute_force_exactly(T, V, targets, seed):
    lp = _logp(T, V, seed)
    got = ct.prefix_forward(lp, targets, BLANK)["prefix"]
    want = _brute(lp, targets)
    for g, w in zip(got, want):
        if math.isinf(w):
            assert g == -math.inf
        else:
            assert abs(g - w) < 1e-10


def test_repeated_labels_need_a_blank_between_them():
    lp = _logp(2, 3, 0)
    assert ct.min_frames([1, 1]) == 3 and ct.min_frames([1, 2]) == 2
    assert ct.prefix_forward(lp, [1, 1], BLANK)["full"] == -math.inf       # 2 frames cannot hold 1 _ 1
    assert math.isfinite(ct.prefix_forward(lp, [1, 2], BLANK)["full"])
    assert math.isfinite(ct.prefix_forward(_logp(3, 3, 0), [1, 1], BLANK)["full"])


def test_blank_only_audio_prefers_the_empty_prefix():
    lp = np.log(np.array([[0.98, 0.01, 0.01]] * 6))
    post = ct.end_posterior(ct.prefix_forward(lp, [1, 2], BLANK)["prefix"])
    assert post.argmax() == 0 and post[0] > 0.9


def test_full_is_the_ordinary_ctc_likelihood_of_the_complete_sequence():
    lp = _logp(7, 4, 3)
    f = ct.prefix_forward(lp, [1, 2, 3], BLANK)
    assert f["full"] == f["prefix"][3]
    assert abs(ct.prefix_forward(lp, [1, 2], BLANK)["full"] - f["prefix"][2]) < 1e-12   # prefixes are causal


def test_empty_target_and_empty_audio():
    lp = _logp(4, 3, 1)
    f = ct.prefix_forward(lp, [], BLANK)
    assert abs(f["full"] - lp[:, BLANK].sum()) < 1e-12
    assert ct.verify(lp, [], BLANK)["status"] == ABSTAINED
    e = ct.prefix_forward(np.zeros((0, 3)), [1], BLANK)
    assert e["full"] == -math.inf
    assert ct.end_posterior([-math.inf, -math.inf]).sum() == 0


def test_short_audio_abstains_with_the_reason():
    r = ct.verify(_logp(2, 3, 0), [1, 2, 1], BLANK)
    assert r["status"] == ABSTAINED and "minimal CTC path" in r["reason"]


def test_targets_must_not_contain_blank():
    with pytest.raises(ValueError):
        ct.prefix_forward(_logp(3, 3, 0), [1, BLANK], BLANK)


def _peaky(seq, frames_per=3, V=5, p=0.9):
    """Frame log-posteriors of audio that says ``seq`` (each label spiking for one frame between blanks)."""
    rows = []
    for s in seq:
        for f in range(frames_per):
            r = np.full(V, (1 - p) / (V - 1))
            r[s if f == 1 else BLANK] = p
            rows.append(r)
    return np.log(np.array(rows))


def test_cut_audio_moves_the_end_posterior_to_the_prefix():
    ref = [1, 2, 3, 4, 1, 2]
    full = ct.verify(_peaky(ref), ref, BLANK)
    cut = ct.verify(_peaky(ref[:3]), ref, BLANK)
    assert full["verdict"] == ct.COMPLETE and full["p_complete"] > 0.9
    assert cut["verdict"] == ct.MISSING and cut["k_hat"] == 3 and abs(cut["expected_missing"] - 3) < 0.1
    assert full["margin_raw"] > 0 > cut["margin_raw"]
    assert abs(cut["margin_per_frame"] - cut["margin_raw"] / cut["T"]) < 1e-12


def test_reference_with_appended_phones_looks_like_a_missing_end():
    said = [1, 2, 3, 4]
    r = ct.verify(_peaky(said), said + [2, 3], BLANK)
    assert r["verdict"] == ct.MISSING and r["k_hat"] == 4


def test_one_missing_phone_is_below_the_default_min_missing():
    ref = [1, 2, 3, 4, 1, 2]
    r = ct.verify(_peaky(ref[:5]), ref, BLANK)
    assert r["k_hat"] == 5 and r["verdict"] == ct.COMPLETE                  # m = 2 by default
    assert ct.verify(_peaky(ref[:5]), ref, BLANK, {"min_missing": 1})["verdict"] == ct.MISSING


def test_wrong_reference_abstains_on_the_fit_floor():
    lp = _peaky([1, 2, 3, 4, 1, 2])
    own = ct.verify(lp, [1, 2, 3, 4, 1, 2], BLANK)
    wrong = ct.verify(lp, [4, 4, 3, 3, 1, 1], BLANK)
    assert wrong["fit"] < own["fit"]
    floor = (own["fit"] + wrong["fit"]) / 2
    assert ct.verify(lp, [1, 2, 3, 4, 1, 2], BLANK, {"fit_floor": floor})["status"] == MEASURED
    w = ct.verify(lp, [4, 4, 3, 3, 1, 1], BLANK, {"fit_floor": floor})
    assert w["status"] == ABSTAINED and w["verdict"] is None and "does not explain" in w["reason"]


def test_viterbi_states_cover_every_label_in_order():
    ref = [1, 2, 2, 3]
    v = ct.viterbi_states(_peaky(ref), ref, BLANK)
    labels = [s for s in v if s >= 0]
    assert sorted(set(labels)) == [0, 1, 2, 3] and labels == sorted(labels)
    assert ct.viterbi_states(_logp(2, 4, 0), [1, 1], BLANK) is None


def test_expected_phones_keep_identical_phones_across_word_boundaries():
    assert ct.expected_phones("la a") == ["l", "a", "a"]
    assert ct.expected_phones("ˈpatta") == ["p", "a", "tː", "a"]     # within a word: one long phone


def test_mapping_rules_are_recorded_and_unmapped_phones_abstain():
    inv = {"<pad>": 0, "a": 1, "t": 2, "tː": 3, "n": 4, "aɪ": 5, "ɪ": 6}
    m = ct.map_phones(["a", "tː", "nː", "aɪ", "eɪ", "x"], inv)
    assert m["rules"] == {"exact": 3, "unlength": 1}
    assert m["unmapped"] == ["eɪ", "x"] and m["ids"] == [1, 3, 4, 5]
    s = ct.map_phones(["ɪa"], inv)
    assert s["rules"] == {"split": 1} and s["ids"] == [6, 1] and s["owner"] == [0, 0]
    e = ct.map_phones(["x"], inv, {"equiv": {"x": "t"}})
    assert e["rules"] == {"equiv": 1} and e["ids"] == [2]
    r = ct.verify_ipa(_peaky([1, 2]), "a x", inv, 0)
    assert r["status"] == ABSTAINED and "x" in r["reason"] and r["unmapped"] == ["x"]


def test_strip_marks_is_off_by_default():
    inv = {"<pad>": 0, "e": 1}
    assert ct.map_phones(["ẽ"], inv)["unmapped"] == ["ẽ"]
    assert ct.map_phones(["ẽ"], inv, {"rules": ["exact", "strip_marks"]})["ids"] == [1]


def test_observations_are_valid_and_abstentions_carry_the_reason():
    ev = ct.evaluator(upstream=["test-recogniser"])
    ok = ct.observe("x/1", "real", ct.verify(_peaky([1, 2, 3]), [1, 2, 3], BLANK), ev, lang="it")
    ab = ct.observe("x/2", "real", ct.verify(_logp(1, 3, 0), [1, 2], BLANK), ev, lang="it")
    assert all(not validate(o) for o in ok + ab)
    assert {o["status"] for o in ab} == {ABSTAINED} and all(o["reason"] for o in ab)
    assert ct.evaluator({"p_flag": 0.6})["config_sha256"] != ev["config_sha256"]


def test_mapping_is_unicode_normalisation_insensitive():
    inv = {"<pad>": 0, "a\u0303": 1}                          # base + combining tilde, as some inventories spell it
    m = ct.map_phones(["\u00e3"], inv)                         # the precomposed letter
    assert m["ids"] == [1] and m["rules"] == {"exact": 1}


def test_a_declared_drop_is_counted_not_silent():
    inv = {"<pad>": 0, "k": 1}
    m = ct.map_phones(["ᵑ", "k"], inv, {"equiv": {"ᵑ": []}})
    assert m["ids"] == [1] and m["rules"] == {"equiv_drop": 1, "exact": 1} and m["unmapped"] == []
    assert ct.map_phones(["ᵑ", "k"], inv)["unmapped"] == ["ᵑ"]


def test_a_thinly_stretched_prefix_abstains_on_the_rate_floor():
    said = [1, 2, 3, 4, 1, 2, 3, 4]
    lp = _peaky(said)
    wrong = [1, 4, 4, 2, 3, 1, 3, 2, 4, 1, 2]
    r = ct.verify(lp, wrong, BLANK)
    assert r["prefix_rate"] < ct.verify(lp, said, BLANK)["prefix_rate"]
    a = ct.verify(lp, wrong, BLANK, {"min_rate": r["prefix_rate"] + 1e-6})
    assert a["status"] == ABSTAINED and "stretching" in a["reason"]
