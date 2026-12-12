"""stit.identity: regression cases for evaluator defects found on a real project and by an independent review
(synthetic tokens only)."""

import math
import random

import pytest

from stit import identity as I


def tok(target, post, speaker="s0", op="hit", decoded=None, marked=None):
    decoded = decoded if decoded is not None else (None if op == "del" else max(post, key=post.get))
    return {
        "target": target,
        "speaker": speaker,
        "op": op,
        "decoded": decoded,
        "posterior": post,
        "floor": 0.001,
        "marked": marked,
    }


def real_speech(seed=0, n_speakers=24, per=6, control_leak=0.0):
    """q and k tokens of many speakers; q windows carry q, k windows carry k; p / t are other consonant classes."""
    r = random.Random(seed)
    out = []
    for s in range(n_speakers):
        sp = f"spk{s}"
        for _ in range(per):
            out.append(tok("q", {"q": r.uniform(0.5, 0.9), "k": r.uniform(0.01, 0.2)}, sp))
            out.append(tok("k", {"k": r.uniform(0.5, 0.9), "q": r.uniform(0.002, 0.05)}, sp))
            for c in ("p", "t"):
                post = {c: r.uniform(0.5, 0.9)}
                if r.random() < control_leak:
                    post = {"q": 0.8, c: 0.1}
                out.append(tok(c, post, sp))
    return out


def cell(**kw):
    return I.calibrate(real_speech(**kw), "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])


def test_accounting_separates_correct_substituted_deleted_and_sums_to_n():
    toks = [
        tok("q", {"q": 0.8}),
        tok("q", {"k": 0.7}),
        tok("q", {"p": 0.6}),
        tok("q", {}, op="del"),
        tok("k", {"k": 0.9}),
    ]
    a = I.account(toks)
    assert a["q"] == {"n": 4, "correct": 1, "substituted": 2, "deleted": 1, "decoded": {"q": 1, "k": 1, "p": 1}}
    assert all(c["correct"] + c["substituted"] + c["deleted"] == c["n"] for c in a.values())


def test_case_deleted_token_never_satisfies_identity():
    """Defect: a token without the positive symbol got the floor on both sides (log-ratio 0) and passed any
    threshold below zero; deleted segments were counted as present."""
    c = cell()
    assert c["status"] == I.VALIDATED
    c = {**c, "threshold": -5.0}  # even a threshold far below zero
    deleted = tok("q", {}, op="del")
    absent = tok("q", {"s": 0.9})  # another sound entirely; q below the floor
    undecoded = {"target": "q", "op": "miss", "decoded": None, "posterior": {"q": 0.9}, "floor": 0.001}
    for t in (deleted, absent, undecoded):  # what `account` counts as deleted has no evidence either
        assert I.evidence(t, ["q"]) is None and I.judge(t, c) is False
    j = I.joint([deleted, absent, tok("q", {"q": 0.9}, marked=True)], "q", "k", c)
    assert j["identity"] == 1 and j["without_evidence"] == 2


def test_evidence_refuses_malformed_inputs():
    good = tok("q", {"q": 0.8, "k": 0.1})
    with pytest.raises(TypeError):
        I.evidence(good, "zˤ")  # a bare string would be split into characters
    with pytest.raises(ValueError):
        I.evidence(good, ["q"], I.PAIR)  # the pair mode without its negative symbols
    with pytest.raises(ValueError):
        I.evidence({**good, "floor": 0.0}, ["q"])
    assert I.evidence({**good, "posterior": {"q": float("nan")}}, ["q"]) is None
    assert I.evidence({**good, "floor": None}, ["q"]) == pytest.approx(math.log(0.8) - math.log(0.1))


def test_case_pair_rule_is_blind_to_a_third_sound():
    """Defect: "q rather than k" passed a q realised as p. One against the rest sees it; the pair mode is kept only
    to show the difference, and a pair-mode cell is never VALIDATED."""
    as_p = tok("q", {"p": 0.85, "q": 0.05, "k": 0.002})
    assert I.evidence(as_p, ["q"], I.PAIR, ["k"]) > 0  # the two-class ratio says "q"
    assert I.evidence(as_p, ["q"], I.ONE_VS_REST) < 0  # against the rest: not q
    assert I.judge(as_p, cell()) is False
    pair = I.calibrate(
        real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["p", "t"], mode=I.PAIR, negative_symbols=["k"]
    )
    assert pair["status"] == I.REJECTED and any("pair mode" in r for r in pair["reasons"])


def test_case_pair_probe_marking_is_not_identity():
    """The four combinations are all present and the four counts all differ, so a joint count computed as
    min(marked, identity), or over other tokens, cannot pass."""
    c = cell()
    q_ok, q_bad = {"q": 0.8, "k": 0.05}, {"p": 0.7, "k": 0.1}
    toks = [tok("q", q_ok, marked=True) for _ in range(3)]  # identity AND marked
    toks += [tok("q", q_bad, marked=True) for _ in range(7)]  # marked, not q
    toks += [tok("q", q_ok, marked=False) for _ in range(5)]  # q, not marked
    toks += [tok("q", q_ok, marked=None) for _ in range(2)]  # q, the probe did not judge it
    toks += [tok("k", {"ɡ": 0.8}, marked=False) for _ in range(4)] + [tok("k", {"k": 0.8}, marked=True)]
    j = I.joint(toks, "q", "k", c)
    assert (j["n"], j["probed"], j["marked"], j["identity"], j["identity_on_probed"], j["marked_and_identity"]) == (
        17,
        15,
        10,
        10,
        8,
        3,
    )
    assert j["twin_false_alarm"] == 1 and j["accounting"]["k"]["substituted"] == 4  # a damaged twin is visible
    assert "not an acquired segment" in j["claim"]


def test_joint_refuses_wrong_cells_and_empty_targets():
    c = cell()
    with pytest.raises(ValueError):
        I.joint([tok("q", {"q": 0.9})], "q", "q", c)
    with pytest.raises(ValueError):
        I.joint([tok("t", {"t": 0.9})], "t", "k", c)  # the cell was calibrated for q
    assert I.joint([tok("k", {"k": 0.9})], "q", "k", c)["status"] == I.INCONCLUSIVE  # no q token at all


def test_unvalidated_cell_makes_every_reading_inconclusive():
    few = I.calibrate(real_speech(n_speakers=2, per=2), "q", ["q"], ["q"], ["k"], control_targets=["p"])
    assert few["status"] == I.NOT_TESTED
    toks = [tok("q", {"q": 0.9}, marked=True)]
    assert I.judge(toks[0], few) is None
    j = I.joint(toks, "q", "k", few)
    assert j["status"] == I.INCONCLUSIVE and "identity" not in j and j["marked"] == 1
    assert j["claim"].startswith("marking only")


def test_case_a_rule_without_negative_controls_is_not_validated():
    """Review finding: with no control classes given the cell was VALIDATED. A rule never shown to reject other
    sounds is not validated; a control class without tokens is listed, not dropped."""
    none = I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"])
    assert none["status"] == I.NOT_TESTED and "never shown to reject" in none["reasons"][0]
    absent = I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["p", "ʃ"])
    assert absent["status"] == I.VALIDATED and absent["negative_controls"]["ʃ"] == {"status": I.NOT_TESTED, "n": 0}
    with pytest.raises(ValueError):
        I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["k"])  # overlapping classes


def test_calibration_fits_on_one_speaker_half_and_reports_on_the_other():
    """The fit half's values decide the threshold and nothing else; the report half's values decide the rates and
    not the threshold. Built so that leaking either way changes the asserted numbers."""
    spk = [f"spk{i}" for i in range(60)]
    fit_s, rep_s = [s for s in spk if I.half(s) == 0], [s for s in spk if I.half(s) == 1]
    assert len(fit_s) >= 20 and len(rep_s) >= 20

    def build(fit_q, rep_q):
        out = []
        for group, qv in ((fit_s, fit_q), (rep_s, rep_q)):
            for s in group:
                for _ in range(2):
                    out += [
                        tok("q", {"q": qv, "k": 0.1}, s),
                        tok("k", {"k": 0.8, "q": 0.01}, s),
                        tok("p", {"p": 0.8}, s),
                    ]
        return out

    a = I.calibrate(build(0.8, 0.8), "q", ["q"], ["q"], ["k"], control_targets=["p"])
    b = I.calibrate(
        build(0.8, 0.105), "q", ["q"], ["q"], ["k"], control_targets=["p"]
    )  # only the REPORT half's q changed
    assert a["threshold"] == b["threshold"]  # the threshold does not see the report half
    assert a["sensitivity"] == 1.0 and b["sensitivity"] == 0.0  # the rates see only the report half
    c = I.calibrate(build(0.105, 0.8), "q", ["q"], ["q"], ["k"], control_targets=["p"])  # only the FIT half's q changed
    assert c["threshold"] != a["threshold"] and c["sensitivity"] == 1.0


def test_case_missing_evidence_counts_as_a_miss_in_the_fit_the_rates_and_the_decision():
    """Review finding: positives without evidence were dropped from the threshold fit and a sentinel made the
    rates disagree with `judge`. One decision function serves all of them."""
    toks = real_speech()
    speakers = sorted({t["speaker"] for t in toks})
    worse = toks + [
        tok("q", {}, sp, op="del") for sp in speakers for _ in range(6)
    ]  # half of the real q tokens deleted
    c = I.calibrate(worse, "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
    assert c["positive_tokens_without_evidence"] == 6 * len(speakers)
    assert 0.45 <= c["sensitivity"] <= 0.55 and c["status"] == I.REJECTED  # deletions are misses, not skipped
    report = [t for t in worse if t["target"] == "q" and I.half(t["speaker"]) == 1]
    cv = {**c, "status": I.VALIDATED}
    assert sum(bool(I.judge(t, cv)) for t in report) / len(report) == pytest.approx(c["sensitivity"], abs=1e-4)
    gone = [t if t["target"] != "q" else tok("q", {}, t["speaker"], op="del") for t in toks]  # no positive has evidence
    g = I.calibrate(gone, "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
    assert g["status"] == I.REJECTED and g["sensitivity"] == 0.0 and g["specificity"] == 1.0
    assert I._threshold([None, None], [1.0, 2.0]) is None  # no positive with evidence: no threshold at all


def test_negative_controls_from_other_classes_can_reject_a_rule():
    ok, leaky = cell(), cell(control_leak=0.3)
    assert ok["status"] == I.VALIDATED and ok["negative_controls"]["p"]["judged_positive"] <= I.MAX_CONTROL_FA
    assert leaky["status"] == I.REJECTED and any("negative control" in r for r in leaky["reasons"])


def test_tokens_without_speaker_are_not_used():
    base = I.calibrate(real_speech(), "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
    extra = [{**tok("q", {}, op="del"), "speaker": None} for _ in range(200)]  # would wreck the sensitivity if used
    c = I.calibrate(real_speech() + extra, "q", ["q"], ["q"], ["k"], control_targets=["p", "t"])
    assert c["tokens_without_speaker"] == 200
    assert (
        c["tokens"] == base["tokens"]
        and c["sensitivity"] == base["sensitivity"]
        and c["threshold"] == base["threshold"]
    )


# --- follow-up review of 2026-12-13: defects of the fixes themselves and mutations that survived ----------------------
def test_case_marked_as_a_number_counts_like_marked_as_a_truth_value():
    """`marked` counted with bool() while the joint count required `is True`: tables that store 1 / 0 gave ten marked
    tokens and a joint count of zero."""
    c = cell()
    toks = (
        [tok("q", {"q": 0.8, "k": 0.05}, marked=1) for _ in range(4)]
        + [tok("q", {"p": 0.7}, marked=1) for _ in range(3)]
        + [tok("q", {"q": 0.8}, marked=0)]
    )
    j = I.joint(toks + [tok("k", {"k": 0.8}, marked=0)], "q", "k", c)
    assert (j["marked"], j["identity"], j["marked_and_identity"]) == (7, 5, 4)
    with pytest.raises(ValueError):
        I.joint([tok("q", {"q": 0.8}, marked="yes")], "q", "k", c)


def test_case_account_and_evidence_agree_on_what_is_deleted():
    no_field = {"target": "q", "op": "sub", "posterior": {"q": 0.9}, "floor": 0.001}  # no `decoded` at all
    assert I.account([no_field])["q"]["deleted"] == 1 and I.evidence(no_field, ["q"]) is None and I.deleted(no_field)


def test_case_cells_are_json_and_old_pair_cells_are_not_identity():
    import json

    spk = [f"spk{i}" for i in range(80)]
    toks = []
    for s_ in spk:  # in the fit half almost every positive is deleted
        fit = I.half(s_) == 0
        toks += [
            tok("q", {"q": 0.6}, s_) if not fit else tok("q", {}, s_, op="del"),
            tok("k", {"k": 0.8, "q": 0.7}, s_),
            tok("p", {"p": 0.9}, s_),
        ]
    c = I.calibrate(toks, "q", ["q"], ["q"], ["k"], control_targets=["p"])
    json.dumps(c, allow_nan=False)  # no Infinity in a stored cell
    assert c["status"] == I.REJECTED
    legacy = {**cell(), "mode": I.PAIR, "negative_symbols": ["k"]}
    t = tok("q", {"q": 0.8, "k": 0.05}, marked=True)
    assert I.judge(t, legacy) is None and I.joint([t], "q", "k", legacy)["status"] == I.INCONCLUSIVE


def test_case_controls_without_tokens_do_not_validate_and_misses_move_the_threshold():
    """Two mutations that survived: 'no control class given' in place of 'no control class TESTED', and dropping the
    positives without evidence from the threshold fit."""
    only_q_k = [t for t in real_speech() if t["target"] in ("q", "k")]
    c = I.calibrate(only_q_k, "q", ["q"], ["q"], ["k"], control_targets=["p"])  # p is named but has no token
    assert c["status"] == I.NOT_TESTED and c["negative_controls"]["p"] == {"status": I.NOT_TESTED, "n": 0}
    # fit half: positives 15 % missing, 5 % at -1.0, 80 % at +2.0; negatives 94.5 % missing, 5.5 % at -0.5.
    # Counting the misses, the threshold +2.0 is best (0.80 + 1.00); dropping them makes -1.0 look best.
    pos = [None] * 15 + [-1.0] * 5 + [2.0] * 80
    neg = [None] * 189 + [-0.5] * 11
    assert I._threshold(pos, neg) == 2.0
    assert I._threshold([v for v in pos if v is not None], neg) == -1.0  # what the defective fit computed


def test_more_malformed_evidence_inputs():
    good = tok("q", {"q": 0.8, "k": 0.1})
    for floor in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            I.evidence({**good, "floor": floor}, ["q"])
    for post in (
        {"q": 0.8, "k": float("nan")},
        {"q": 0.8, "k": float("inf")},
        {"q": 0.8, "k": -0.5},
        {"q": 0.8, "k": None},
    ):
        assert I.evidence({**good, "posterior": post}, ["q"]) is None
    with pytest.raises(TypeError):
        I.evidence(good, ["q"], I.PAIR, "k")  # a bare string for the negative symbols


# --- third independent review of 2026-12-13 ---------------------------------------------------------------------------
def test_case_the_threshold_is_finite_when_refusing_everything_would_score_best():
    """The earlier test of the finite threshold deleted EVERY positive of the fit half and returned before the loop:
    restoring `finite + [inf]` passed. Here one positive has weak evidence, one is a miss and the negatives score
    high, so "refuse everything" (infinity: sensitivity 0, specificity 1) beats every finite threshold (0.5 and 0)."""
    import math

    t = I._threshold([0.1, None], [0.9, 0.9, 0.9])
    assert t is not None and math.isfinite(t) and t == 0.1
    assert I._threshold([None, None], [0.9]) is None  # no positive has evidence: nothing to fit
