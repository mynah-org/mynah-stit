"""Experimental multi-leg CTC completeness verifier (stit.ctc_completeness/0).

Motivation (measured, ES battery v4 2026-12-24): ``ctc_tail.verify``'s
p_complete (prefix-end posterior) detects truncation and wrong finals but is
structurally blind to internal omissions and appended content — a missing
middle word or an appended tail does not reduce the prefix-end posterior.
This module keeps the measures SEPARATE and conjunctive, built only on the
exact CTC primitives already in ``stit.ctc_tail`` (forward-backward,
``deletion_scores``, ``wildcard_scores``) plus one new exact primitive, the
penalized free-tail LLR. No recognizer training, no duration model, no
learned aggregation.

Legs (each falsifiable on its own):

- ``tail_margin``: ``pre[L] - max(pre[:L])`` in nats (raw log-odds margin of
  the full-emission prefix likelihood over every shorter prefix). Also
  ``tail_margin1`` = ``pre[L] - pre[L-1]`` (the DROP_LAST1 Bayes-floor leg).
- ``internal_del_llr``: maximum deletion LLR over INTERNAL spans only
  (``deletion_scores`` for n = 2, 3 at positions with content on both sides,
  plus caller-supplied word spans fully inside the reference). Positive
  means deleting those phones explains the audio better (omission).
- ``extra_tail_llr``: exact penalized free-tail LLR. Paths may finish the
  reference at frame t and then explain the rest with blank or with the best
  non-blank token at a per-frame penalty ``lambda`` (nats). Appended speech
  (babble/repeat) gains strongly; trailing silence gains exactly 0.
- ``extra_insert_llr``: maximum internal insertion LLR from
  ``wildcard_scores(mode="insert", n=1)`` over interior positions.

``p_complete`` is also reported (softmax of the prefix log-likelihoods, as in
``ctc_tail.verify``) for comparability, but the verdict does not use it:
COMPLETE iff tail_margin >= tau_term AND internal_del_llr <= tau_omit AND
extra_tail_llr <= tau_tail AND extra_insert_llr <= tau_insert AND status is
MEASURED. Abstention is restricted to instrument-inability (empty/short
target, non-finite logp, blank in targets) -- never to defect-shaped scores.

EXPERIMENTAL (VERSION "0"): not part of any lock until calibrated per the
DEV/CAL/LOCK discipline in docs/research/ctc-completeness.md. Existing
``ctc_tail.verify``/``observe`` semantics are untouched.
"""
from __future__ import annotations

import numpy as np

from .ctc_tail import (NAME as _CT_NAME, NEG, _lse, forward_backward,
                       deletion_scores, wildcard_scores)
from .observation import make

NAME = "ctc_completeness"
VERSION = "0"
MEASURED = "MEASURED"
ABSTAINED = "ABSTAINED"
COMPLETE = "COMPLETE"
INCOMPLETE_TERMINAL = "INCOMPLETE_TERMINAL"
INCOMPLETE_INTERNAL = "INCOMPLETE_INTERNAL"
EXTRA_CONTENT = "EXTRA_CONTENT"

DEFAULT_TAIL_LAMBDA = 1.5


def _min_frames(targets):
    tg = [int(x) for x in targets]
    return len(tg) + sum(1 for a, b in zip(tg, tg[1:]) if a == b)


def penalized_tail_llr(logp, fb, blank: int, lam: float = DEFAULT_TAIL_LAMBDA) -> float:
    """Exact LLR of (reference + penalized free tail) vs reference (pure).

    Paths finish the reference in the end extended states at frame t (mass
    ``E(t)`` from the forward variables), then explain frames t+1.. verbatim
    if blank, else with the best non-blank token paying ``lam`` nats/frame:
    ``lse_t(E(t) + suffix_free(t)) - full`` where ``full`` is the ordinary
    reference likelihood. Trailing silence: free choice equals blank, LLR 0.
    """
    lp = np.asarray(logp, dtype=np.float64)
    A, full, T = fb["A"], fb["full"], fb["T"]
    if T == 0 or not np.isfinite(full):
        return float(NEG)
    S = A.shape[1]
    # First-entry mass into the end states {S-2, S-1} (last label, final blank):
    # paths are decomposed by their FIRST entry frame so each path counts once.
    # (Summing total end-state mass over t would count paths repeatedly.)
    ext = fb["ext"]
    entry = np.full(T, NEG)
    last_label = S - 2  # 2L-1
    if S >= 3 and last_label == 2 * fb["L"] - 1:
        # inflows at t>=1: from blank 2L-2 (adjacent) and label 2L-3 (skip, if allowed)
        cand = [A[:-1, 2 * fb["L"] - 2] + lp[1:, ext[last_label]]]
        if fb["L"] >= 2 and ext[last_label] != ext[last_label - 2]:
            cand.append(A[:-1, last_label - 2] + lp[1:, ext[last_label]])
        acc = cand[0] if len(cand) == 1 else _lse(cand[0], cand[1])
        entry[1:] = acc
    if fb["L"] == 1 and T >= 1:
        entry[0] = A[0, 1]  # initial label state is already an end state
    end = entry
    pb = lp[:, blank]
    best_nb = lp.max(axis=1)
    # best non-blank: if argmax is blank, take the max over the rest
    am = lp.argmax(axis=1)
    mask = am != blank
    if not mask.all():
        sub = lp.copy()
        sub[:, blank] = NEG
        best_nb = np.where(mask, best_nb, sub.max(axis=1))
    free_frame = np.maximum(pb, best_nb - float(lam))
    # suffix_free[t] = sum_{tau>t} free_frame[tau]; computed right-to-left
    suffix = np.zeros(T)
    run = 0.0
    for t in range(T - 1, -1, -1):
        suffix[t] = run
        run = run + free_frame[t]
    terms = end + suffix
    fin = np.isfinite(terms)
    if not fin.any():
        return float(NEG)
    m = terms[fin].max()
    return float(m + np.log(np.exp(terms[fin] - m).sum()) - full)


def completeness_scores(logp, targets, blank: int, word_spans=None,
                        tail_lambda: float = DEFAULT_TAIL_LAMBDA) -> dict:
    """Per-leg completeness scores from a CTC logp matrix (pure).

    ``word_spans``: optional [(q, n)] token spans (e.g. IPA words mapped to
    token indices); only spans with content on both sides join the internal
    deletion leg. Returns status MEASURED with the leg values (floats), or
    ABSTAINED with a reason -- never raises on degenerate shapes."""
    lp = np.asarray(logp, dtype=np.float64)
    tg = [int(x) for x in targets]
    L = len(tg)
    if L == 0:
        return {"status": ABSTAINED, "reason": "empty targets"}
    if any(x == blank for x in tg):
        return {"status": ABSTAINED, "reason": "blank in targets"}
    if lp.ndim != 2 or lp.shape[0] == 0:
        return {"status": ABSTAINED, "reason": "empty logp"}
    if not np.isfinite(lp).all():
        # rows entirely -inf are tolerated by the DP (they abstain via fit in
        # ctc_tail.verify); here any non-finite ENTRY is treated like pin:
        # only fully-nonfinite rows are impossible; accept otherwise.
        if not np.isfinite(lp).any(axis=1).all():
            return {"status": ABSTAINED, "reason": "non-finite logp row"}
    T = lp.shape[0]
    if T < _min_frames(tg):
        return {"status": ABSTAINED, "reason": "fewer frames than min_frames(targets)"}
    fb = forward_backward(lp, tg, blank)
    full = fb["full"]
    if not np.isfinite(full):
        return {"status": ABSTAINED, "reason": "reference likelihood -inf"}
    pre = fb["prefix"]
    tail_margin = float(pre[L] - pre[:L].max()) if L >= 1 else 0.0
    tail_margin1 = float(pre[L] - pre[L - 1]) if L >= 2 else tail_margin
    # internal deletion LLR: spans with content on both sides
    best_del, best_span = NEG, None
    spans = []
    for n in (2, 3):
        if L - n + 1 > 2:  # need at least one fully internal position
            spans += [(q, n) for q in range(1, L - n)]
    for sp in (word_spans or []):
        q, n = int(sp[0]), int(sp[1])
        if 0 < q and q + n < L and n >= 1:
            spans.append((q, n))
    by_n = {}
    for q, n in spans:
        by_n.setdefault(n, deletion_scores(fb, tg, n))
    for (q, n) in spans:
        v = float(by_n[n][q] - full)
        if v > best_del:
            best_del, best_span = v, [q, n]
    internal_del = float(best_del) if best_span is not None else float(NEG)
    # extra speech: penalized tail + internal insertions (separate legs)
    extra_tail = penalized_tail_llr(lp, fb, blank, tail_lambda)
    ins = wildcard_scores(fb, lp, tg, blank, mode="insert", n=1) if L >= 2 else np.array([NEG])
    ins_llr = ins - full
    internal_ins = [float(ins_llr[q]) for q in range(1, L)] if L >= 2 else []
    extra_insert = max(internal_ins) if internal_ins else float(NEG)
    # p_complete for comparability (not used by the verdict)
    fin = np.isfinite(pre)
    mx = pre[fin].max()
    w = np.where(fin, np.exp(pre - mx), 0.0)
    p_complete = float(np.exp(pre[L] - mx) / w.sum()) if w.sum() > 0 else 0.0
    return {
        "status": MEASURED,
        "tail_margin": tail_margin,
        "tail_margin1": tail_margin1,
        "internal_del_llr": internal_del,
        "internal_del_span": best_span,
        "internal_del_llr_logL": float(internal_del - np.log(L)) if np.isfinite(internal_del) else float(NEG),
        "extra_tail_llr": float(extra_tail),
        "extra_insert_llr": float(extra_insert),
        "p_complete": p_complete,
        "full": float(full),
        "L": L, "T": int(T),
    }


def completeness_verdict(scores: dict, tau_term: float, tau_omit: float,
                         tau_tail: float, tau_insert: float) -> dict:
    """Conjunctive verdict from per-leg scores (pure). Reasons list every
    failed leg so failures stay attributable."""
    if scores.get("status") != MEASURED:
        return {"status": ABSTAINED, "verdict": None,
                "reasons": [scores.get("reason", "abstained")]}
    reasons = []
    if scores["tail_margin"] < tau_term:
        reasons.append(INCOMPLETE_TERMINAL)
    if scores["internal_del_llr"] > tau_omit:
        reasons.append(INCOMPLETE_INTERNAL)
    if scores["extra_tail_llr"] > tau_tail or scores["extra_insert_llr"] > tau_insert:
        reasons.append(EXTRA_CONTENT)
    verdict = COMPLETE if not reasons else reasons[0]
    return {"status": MEASURED, "verdict": verdict, "reasons": reasons}


def evaluator(cfg: dict | None = None, upstream: list | None = None,
              weights_sha256: str | None = None) -> dict:
    """Identity record; cfg carries the four thresholds + tail lambda."""
    from .ctc_tail import config_sha256
    c = {"tau_term": None, "tau_omit": None, "tau_tail": None,
         "tau_insert": None, "tail_lambda": DEFAULT_TAIL_LAMBDA, **(cfg or {})}
    ev = {"name": NAME, "version": VERSION, "weights_sha256": weights_sha256,
          "config_sha256": config_sha256(c)}
    if upstream:
        ev["upstream"] = upstream
    return ev


def observe(item: str, system: str, scores: dict, verdict: dict, ev: dict,
            lang=None, condition=None, cluster=None) -> list:
    """stit.observation/0 records: one categorical verdict measure plus the
    four continuous legs (ABSTAINED with reason when not MEASURED)."""
    k = dict(item=item, system=system, evaluator=ev, lang=lang,
             condition=condition, cluster=cluster)
    measures = ("completeness_verdict", "tail_margin", "internal_del_llr",
                "extra_tail_llr", "extra_insert_llr")
    if scores.get("status") != MEASURED:
        return [make(measure=m, status=ABSTAINED,
                     reason=scores.get("reason", "abstained"), **k) for m in measures]
    out = [make(measure="completeness_verdict", value=verdict["verdict"], **k)]
    for m in measures[1:]:
        out.append(make(measure=m, value=round(float(scores[m]), 6), **k))
    return out
