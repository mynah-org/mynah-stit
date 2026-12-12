"""stit.identity: regression cases for evaluator defects found on a real project (synthetic tokens only)."""

import random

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
    assert I.evidence(deleted, ["q"]) is None and I.evidence(absent, ["q"]) is None
    assert I.judge(deleted, c) is False and I.judge(absent, c) is False
    j = I.joint([deleted, absent, tok("q", {"q": 0.9}, marked=True)], "q", "k", c)
    assert j["identity"] == 1 and j["without_evidence"] == 2


def test_case_pair_rule_is_blind_to_a_third_sound():
    """Defect: "q rather than k" passed a q realised as p. One against the rest sees it; the pair mode is kept only
    to show the difference."""
    as_p = tok("q", {"p": 0.85, "q": 0.05, "k": 0.002})
    assert I.evidence(as_p, ["q"], I.PAIR, ["k"]) > 0  # the two-class ratio says "q"
    assert I.evidence(as_p, ["q"], I.ONE_VS_REST) < 0  # against the rest: not q
    assert I.judge(as_p, cell()) is False


def test_case_pair_probe_marking_is_not_identity():
    """A probe marks 10 of 10 targets; the identity rule finds the base in 3: the joint count is 3 and the claim
    never says the segment was acquired."""
    c = cell()
    toks = [tok("q", {"q": 0.8, "k": 0.05}, marked=True) for _ in range(3)] + [
        tok("q", {"p": 0.7, "k": 0.1}, marked=True) for _ in range(7)
    ]
    toks += [tok("k", {"ɡ": 0.8}, marked=False) for _ in range(4)] + [tok("k", {"k": 0.8}, marked=True)]
    j = I.joint(toks, "q", "k", c)
    assert (j["marked"], j["identity"], j["marked_and_identity"]) == (10, 3, 3)
    assert j["twin_false_alarm"] == 1 and j["accounting"]["k"]["substituted"] == 4  # a damaged twin is visible
    assert "not an acquired segment" in j["claim"]


def test_unvalidated_cell_makes_every_reading_inconclusive():
    few = I.calibrate(real_speech(n_speakers=2, per=2), "q", ["q"], ["q"], ["k"])
    assert few["status"] == I.NOT_TESTED
    toks = [tok("q", {"q": 0.9}, marked=True)]
    assert I.judge(toks[0], few) is None
    j = I.joint(toks, "q", "k", few)
    assert j["status"] == I.INCONCLUSIVE and "identity" not in j and j["marked"] == 1
    assert j["claim"].startswith("marking only")


def test_calibration_is_speaker_disjoint_and_counts_missing_evidence_as_misses():
    toks = real_speech()
    c = I.calibrate(toks, "q", ["q"], ["q"], ["k"])
    halves = {}
    for t in toks:
        halves.setdefault(t["speaker"], set()).add(I.half(t["speaker"]))
    assert all(len(h) == 1 for h in halves.values())  # no speaker on both sides
    assert c["tokens"]["fit"]["pos"] + c["tokens"]["report"]["pos"] == sum(t["target"] == "q" for t in toks)
    worse = toks + [tok("q", {}, sp, op="del") for sp in halves for _ in range(6)]  # half of the real q tokens deleted
    c2 = I.calibrate(worse, "q", ["q"], ["q"], ["k"])
    assert c2["positive_tokens_without_evidence"] == 6 * len(halves)
    assert c2["sensitivity"] < 0.6 and c2["status"] == I.REJECTED  # deletions are misses, not skipped


def test_negative_controls_from_other_classes_can_reject_a_rule():
    ok, leaky = cell(), cell(control_leak=0.3)
    assert ok["status"] == I.VALIDATED and ok["negative_controls"]["p"]["judged_positive"] <= I.MAX_CONTROL_FA
    assert leaky["status"] == I.REJECTED and any("negative control" in r for r in leaky["reasons"])
    none = I.calibrate(
        [t for t in real_speech() if t["target"] in ("q", "k")], "q", ["q"], ["q"], ["k"], control_targets=["p"]
    )
    assert none["status"] == I.REJECTED and "no negative control class had enough tokens" in none["reasons"]


def test_tokens_without_speaker_are_not_used():
    toks = real_speech() + [{**tok("q", {"q": 0.9}), "speaker": None} for _ in range(5)]
    assert I.calibrate(toks, "q", ["q"], ["q"], ["k"])["tokens_without_speaker"] == 5
