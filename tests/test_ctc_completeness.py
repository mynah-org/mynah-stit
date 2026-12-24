"""Tests for the experimental ctc_completeness legs (synthetic CTC logp).

Generator: spiky emissions (1-2 frames/token, blanks between, noisy floor),
closer to real wav2vec2 posteriors than flat emitters. Falsifiers encode the
ES-V4 failure modes: internal omission, omission-replaced-by-pause, suffix
repeat, append; metamorphic: trailing/leading silence invariance (exact for
the penalized tail leg), stretch decision stability, label permutation.
Exactness: penalized_tail_llr vs brute-force enumeration on a tiny case;
deletion leg vs direct forward on the edited sequence (pin-tested helper
pattern); edge cases fail closed (ABSTAINED, never raise/wrap).
"""
import numpy as np
import pytest

from stit.ctc_completeness import (completeness_scores, completeness_verdict,
                                   penalized_tail_llr)
from stit.ctc_tail import forward_backward, prefix_forward

BLANK = 0
V = 9
rng = np.random.default_rng(11)


def _frame(tok, peak):
    p = np.full(V, (1 - peak) / (V - 1))
    p[tok] = peak
    # noise floor jitter (deterministic per call order via rng)
    p = p * np.exp(rng.normal(0, 0.15, size=V))
    p = p / p.sum()
    return np.log(p)


def build(seq, frames_per=2, blank_frames=3, peak=0.9):
    rows = []
    for tok in seq:
        for _ in range(blank_frames):
            rows.append(_frame(BLANK, 0.85))
        for _ in range(frames_per):
            rows.append(_frame(tok, peak))
    for _ in range(blank_frames):
        rows.append(_frame(BLANK, 0.85))
    return np.array(rows)


TARGETS = [1, 2, 3, 4, 5, 6, 7, 8, 1, 2, 3, 4]
TAUS = dict(tau_term=2.0, tau_omit=2.0, tau_tail=2.0, tau_insert=3.0)


def verdict(logp, targets=TARGETS, **kw):
    s = completeness_scores(logp, targets, BLANK, **kw)
    return s, completeness_verdict(s, **TAUS)


def test_complete_clean():
    s, v = verdict(build(TARGETS))
    assert s["status"] == "MEASURED"
    assert v["verdict"] == "COMPLETE", (s, v)
    assert s["tail_margin"] > TAUS["tau_term"]


def test_internal_omission_leg():
    seq = TARGETS[:5] + TARGETS[7:]  # drop tokens at 5,6
    s, v = verdict(build(seq))
    assert s["internal_del_llr"] > TAUS["tau_omit"]
    assert "INCOMPLETE_INTERNAL" in v["reasons"]


def test_omission_replaced_by_pause_still_caught():
    # omitted tokens replaced by blank frames (occupancy would absorb these)
    seq = TARGETS[:5] + [BLANK] * 0 + TARGETS[7:]
    rows = build(seq)
    # insert 12 blank frames at the splice point (~ token 5 boundary)
    at = 5 * (2 + 3) + 3
    pad = np.tile(_frame(BLANK, 0.97), (12, 1))
    logp = np.vstack([rows[:at], pad, rows[at:]])
    s, v = verdict(logp)
    assert "INCOMPLETE_INTERNAL" in v["reasons"], s


def test_suffix_repeat_tail_leg():
    logp = np.vstack([build(TARGETS), build(TARGETS[-2:], blank_frames=2)])
    s, v = verdict(logp)
    assert s["extra_tail_llr"] > TAUS["tau_tail"]
    assert "EXTRA_CONTENT" in v["reasons"]


def test_append_babble_tail_leg():
    logp = np.vstack([build(TARGETS), build([3, 5, 2], blank_frames=2)])
    s, v = verdict(logp)
    assert "EXTRA_CONTENT" in v["reasons"]


def test_drop_last_terminal_leg():
    s, v = verdict(build(TARGETS[:-1]))
    assert s["tail_margin"] < TAUS["tau_term"]
    assert "INCOMPLETE_TERMINAL" in v["reasons"]


def _exact_blank(n):
    """Rows with blank prob exactly 1 (isolates leg math from recognizer noise)."""
    row = np.full(V, -30.0)
    row[BLANK] = 0.0
    return np.tile(row, (n, 1))


def test_trailing_silence_invariance_exact():
    base = build(TARGETS)
    s0, _ = verdict(base)
    s1, v1 = verdict(np.vstack([base, _exact_blank(60)]))
    assert s1["extra_tail_llr"] <= 1e-9
    assert abs(s1["internal_del_llr"] - s0["internal_del_llr"]) < 1e-3
    assert abs(s1["tail_margin"] - s0["tail_margin"]) < 1e-3
    assert v1["verdict"] == "COMPLETE"


def test_leading_silence_invariance():
    base = build(TARGETS)
    pad = np.tile(_frame(BLANK, 0.97), (40, 1))
    s, v = verdict(np.vstack([pad, base]))
    assert v["verdict"] == "COMPLETE", s


def test_stretch_decision_stability():
    base = build(TARGETS)
    s, v = verdict(np.repeat(base, 2, axis=0))
    assert v["verdict"] == "COMPLETE", s


def test_label_permutation_invariance():
    perm = {i: (i * 3) % (V - 1) + 1 for i in range(1, V)}
    logp = build(TARGETS)
    lp2 = np.zeros_like(logp)
    lp2[:, BLANK] = logp[:, BLANK]
    for old, new in perm.items():
        lp2[:, new] = logp[:, old]
    tg2 = [perm[t] for t in TARGETS]
    s1, _ = verdict(logp)
    s2, _ = verdict(lp2, tg2)
    for k in ("tail_margin", "internal_del_llr", "extra_tail_llr", "extra_insert_llr"):
        assert abs(s1[k] - s2[k]) < 1e-9, k


def test_penalized_tail_decomposition_and_bruteforce():
    # 1) decomposition identity: full == lse_t(entry(t) + cont(t)) where
    #    cont(t) = Bk[t, last] - emit[t, last] (constrained continuation in
    #    the end states). Verified directly against the pin's Bk.
    r = np.random.default_rng(4)
    p = r.random((8, 4)); p /= p.sum(axis=1, keepdims=True)
    logp = np.log(p); targets = [1, 2]
    fb = forward_backward(logp, targets, BLANK)
    A = np.exp(fb["A"]); T, S = A.shape; ext = fb["ext"]
    entry = np.zeros(T); last_label = S - 2
    for t in range(1, T):
        v = A[t - 1, 2 * len(targets) - 2] * p[t, ext[last_label]]
        if ext[last_label] != ext[last_label - 2]:
            v += A[t - 1, last_label - 2] * p[t, ext[last_label]]
        entry[t] = v
    cont = np.exp(fb["Bk"][:T, last_label] - logp[:, ext[last_label]])
    tot = float((entry * cont).sum())
    assert abs(np.log(tot) - fb["full"]) < 1e-9
    # 2) brute force: enumerate first-entry frames via prob-domain forward,
    #    free tail emission per frame = max(pb, best_nb*exp(-lam))
    lam = 1.5
    got = penalized_tail_llr(logp, fb, BLANK, lam)
    A = np.exp(fb["A"]); T, S = A.shape
    ext = fb["ext"]
    # first-entry prob mass per frame (independent prob-domain computation)
    entry = np.zeros(T)
    last_label = S - 2
    if targets and targets[0] is not None and len(targets) == 1:
        entry[0] = A[0, 1]
    for t in range(1, T):
        v = A[t - 1, 2 * len(targets) - 2] * p[t, ext[last_label]]
        if len(targets) >= 2 and ext[last_label] != ext[last_label - 2]:
            v += A[t - 1, last_label - 2] * p[t, ext[last_label]]
        entry[t] = v
    pb = p[:, BLANK]
    best_nb = np.max(np.delete(p, BLANK, axis=1), axis=1)
    free = np.maximum(pb, best_nb * np.exp(-lam))
    tot = 0.0
    for t in range(T):
        tot += entry[t] * float(np.prod(free[t + 1:])) if t + 1 < T else entry[t]
    want = np.log(tot) - fb["full"]
    assert abs(got - want) < 1e-9


def test_deletion_leg_matches_direct_forward():
    logp = build(TARGETS)
    s, _ = verdict(logp)
    q, n = s["internal_del_span"] or (5, 2)
    fb = forward_backward(logp, TARGETS, BLANK)
    edited = TARGETS[:q] + TARGETS[q + n:]
    direct = prefix_forward(logp, edited, BLANK)["full"]
    from stit.ctc_tail import deletion_scores
    assert abs(deletion_scores(fb, TARGETS, n)[q] - direct) < 1e-9


def test_word_span_omission():
    seq = TARGETS[:4] + TARGETS[7:]  # drop a 3-token word span (4..6)
    s, v = verdict(build(seq), word_spans=[(4, 3)])
    assert s["internal_del_span"] is not None
    assert "INCOMPLETE_INTERNAL" in v["reasons"]


@pytest.mark.parametrize("logp,targets,why", [
    (np.zeros((0, V)), [1, 2], "empty logp"),
    (build([1]), [], "empty targets"),
    (build([1, 2]), [1, BLANK], "blank in targets"),
    (build([1])[:2], [1, 2, 3, 4], "too few frames"),
])
def test_edge_cases_abstain_not_raise(logp, targets, why):
    s = completeness_scores(logp, targets, BLANK)
    assert s["status"] == "ABSTAINED", why


def test_zero_audio_abstains_or_scores_low():
    s = completeness_scores(np.tile(_frame(BLANK, 0.99), (90, 1)), TARGETS, BLANK)
    # either abstained (fit impossible) or every leg far from complete
    v = completeness_verdict(s, **TAUS)
    assert v["verdict"] != "COMPLETE"
