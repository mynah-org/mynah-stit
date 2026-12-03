"""Acoustic contrast evaluators: validate a cue on real speech, then compare systems on minimal pairs (stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md, "first complete phonetic evaluator"). The cue itself (e.g. the
spectral centroid of a fricated trill) is computed by a runner on audio; this module only decides whether that
number can be believed, where, and what it says about two systems.

Validation on REAL speech (``validate``), tokens ``{"cls": "marked"|"plain", "value", "word", "corpus", "context"}``:
- ``real_speech``: AUC of marked over plain with a 95 % interval from a bootstrap over WORDS (tokens of one word are
  not independent); passes when the lower bound >= ``min_auc_low``;
- ``wrong_label``: the labels permuted within each context (the permutation null). The observed AUC must exceed the
  null's 99th percentile, and the null's mean must stay <= ``max_null_mean``: a null centred above .5 means the
  pooled separation partly comes from a confound (classes unevenly spread over contexts that shift the cue), so the
  pooled cell is rejected and only per-context cells can be used;
- ``unseen_word``: word types split in two by a stable hash; the threshold chosen on one half (Youden), balanced
  accuracy measured on the other, both ways; passes when the worse direction >= ``min_bacc``;
- ``unseen_corpus``: the same with corpora as the split (a proxy for unseen speakers when speaker ids are absent;
  distinct corpora have distinct speakers by construction, overlaps unknown); run only when the group holds exactly
  two corpora.
Cells are made per context (e.g. the following vowel) and for all contexts together; a context with fewer than
``min_tokens`` marked or plain tokens is not tested (NOT_MEASURED downstream, with the count).

Comparison on minimal pairs (``compare``), rows ``{"unit", "seed", "<system>": d}`` where d is the cue difference
B - A (marked minus plain variant) of one pair, seed and voice for that system: seeds are averaged within a unit
(word x voice) first, then the per-unit change cand - base is tested with an exact two-sided sign test. A unit
missing a value in either system is counted, never silently dropped.
"""
from __future__ import annotations

import hashlib
import random
import statistics

from . import calibration

NAME, VERSION = "contrast_cue", "1"


def auc(pos: list, neg: list):
    """P(marked > plain) with ties at one half (pure); None without both classes."""
    if not pos or not neg:
        return None
    return sum((p > n) + 0.5 * (p == n) for p in pos for n in neg) / (len(pos) * len(neg))


def youden(pos: list, neg: list) -> float:
    """The threshold (marked above) maximising sensitivity + specificity (pure)."""
    best, thr = -1.0, None
    for t in sorted(set(pos) | set(neg)):
        j = sum(p >= t for p in pos) / len(pos) + sum(n < t for n in neg) / len(neg)
        if j > best:
            best, thr = j, t
    return thr


def bacc(pos: list, neg: list, thr: float):
    if not pos or not neg or thr is None:
        return None
    return (sum(p >= thr for p in pos) / len(pos) + sum(n < thr for n in neg) / len(neg)) / 2


def _split(toks: list, key: str, a_set) -> tuple:
    a = [t for t in toks if t[key] in a_set]
    b = [t for t in toks if t[key] not in a_set]
    return a, b


def _pn(toks):
    return [t["value"] for t in toks if t["cls"] == "marked"], [t["value"] for t in toks if t["cls"] == "plain"]


def _half(word: str) -> bool:
    return int(hashlib.sha256(word.encode()).hexdigest(), 16) % 2 == 0


def transfer(toks: list, key: str, a_set) -> dict:
    """Threshold fitted on one side of a split, balanced accuracy on the other, both directions (pure)."""
    a, b = _split(toks, key, a_set)
    out = {}
    for name, fit, test in (("a_to_b", a, b), ("b_to_a", b, a)):
        pf, nf = _pn(fit)
        pt, nt = _pn(test)
        thr = youden(pf, nf) if pf and nf else None
        ba, au = bacc(pt, nt, thr), auc(pt, nt)
        out[name] = {"bacc": None if ba is None else round(ba, 3), "auc": None if au is None else round(au, 3),
                     "n_fit": len(fit), "n_test": len(test)}
    vals = [v["bacc"] for v in out.values() if v["bacc"] is not None]
    out["worse"] = min(vals) if len(vals) == 2 else None
    return out


def bootstrap_auc(toks: list, n: int = 500, seed: int = 1) -> tuple:
    """95 % interval of the AUC, resampling WORDS with replacement (pure, seeded)."""
    words = sorted({t["word"] for t in toks})
    by = {w: [t for t in toks if t["word"] == w] for w in words}
    rng, vals = random.Random(seed), []
    for _ in range(n):
        s = [t for w in (rng.choice(words) for _ in words) for t in by[w]]
        v = auc(*_pn(s))
        if v is not None:
            vals.append(v)
    vals.sort()
    if not vals:
        return None, None
    return round(vals[int(0.025 * len(vals))], 3), round(vals[min(len(vals) - 1, int(0.975 * len(vals)))], 3)


def shuffled(toks: list, n: int = 200, seed: int = 2) -> dict:
    """The permutation null of the AUC: class labels permuted WITHIN each context (pure, seeded). Its mean shows a
    structural leak (a pooled AUC that a context confound alone produces: classes unevenly spread over contexts that
    shift the cue); its upper quantiles are the bar the observed AUC must clear."""
    rng, vals = random.Random(seed), []
    ctx = sorted({t.get("context") for t in toks}, key=str)
    for _ in range(n):
        s = []
        for c in ctx:
            g = [t for t in toks if t.get("context") == c]
            lab = [t["cls"] for t in g]
            rng.shuffle(lab)
            s += [dict(t, cls=x) for t, x in zip(g, lab)]
        v = auc(*_pn(s))
        if v is not None:
            vals.append(v)
    vals.sort()
    return {"mean": round(statistics.mean(vals), 3), "p95": round(vals[int(0.95 * (len(vals) - 1))], 3),
            "p99": round(vals[int(0.99 * (len(vals) - 1))], 3)}


def validate(toks: list, evaluator: dict, measure: str, lang: str, feature: str, min_tokens: int = 20,
             min_auc_low: float = 0.75, max_null_mean: float = 0.55, min_bacc: float = 0.7, source: str = "",
             date: str = "", selected_on: str | None = None, segmenter=None, pair: tuple | None = None) -> dict:
    """Calibration cells per context and for all contexts (pure). Returns a stit.calibration/0 registry.
    ``selected_on`` (prespecified | fit | heldout): how the cue's configuration (e.g. a probe layer) was chosen; when
    given, every tested cell carries the ``config_fixed_before_heldout`` test (heldout -> rejected).
    ``segmenter`` + ``pair`` (marked, plain): when the segmenter that locates the tokens maps both members to the same
    segments, the contrast is invisible to the pipeline and every cell is rejected (``segmenter_distinguishes``)."""
    seg_test = None
    if segmenter is not None and pair is not None:
        from .segcheck import refuses
        why = refuses(segmenter, pair[0], pair[1])
        seg_test = {"pair": list(pair), "pass": why is None, "reason": why or ""}
    cells, groups = [], {"*": toks}
    for c in sorted({t.get("context") for t in toks}, key=str):
        groups[c] = [t for t in toks if t.get("context") == c]
    for ctx, g in groups.items():
        pos, neg = _pn(g)
        if len(pos) < min_tokens or len(neg) < min_tokens:
            c = calibration.cell(evaluator, measure, {}, lang=lang, feature=feature,
                                 condition=None if ctx == "*" else ctx, source=source, date=date)
            c["reason"] = f"{len(pos)} marked / {len(neg)} plain tokens (< {min_tokens})"
            cells.append(c)
            continue
        a = auc(pos, neg)
        lo, hi = bootstrap_auc(g)
        sh = shuffled(g)
        tw = transfer(g, "word", {w for w in {t["word"] for t in g} if _half(w)})
        tests = {"real_speech": {"auc": round(a, 3), "ci95": [lo, hi], "n_marked": len(pos), "n_plain": len(neg),
                                 "words": len({t["word"] for t in g}), "min_auc_low": min_auc_low,
                                 "pass": lo is not None and lo >= min_auc_low},
                 "wrong_label": {**sh, "observed": round(a, 3), "max_null_mean": max_null_mean,
                                 "pass": a > sh["p99"] and sh["mean"] <= max_null_mean,
                                 "reading": "observed AUC above the permutation null's 99th percentile, and the null "
                                            "centred near .5 (no context confound)"},
                 "unseen_word": {**tw, "min_bacc": min_bacc,
                                 "pass": tw["worse"] is not None and tw["worse"] >= min_bacc}}
        corpora = sorted({t.get("corpus") for t in g}, key=str)        # within this group, not globally
        not_run = {}
        if len(corpora) == 2:
            sides = [_pn([t for t in g if t.get("corpus") == k]) for k in corpora]
            if all(p_ and n_ for p_, n_ in sides):
                tc = transfer(g, "corpus", {corpora[0]})
                tests["unseen_corpus"] = {**tc, "corpora": corpora, "min_bacc": min_bacc,
                                          "pass": tc["worse"] is not None and tc["worse"] >= min_bacc}
            else:                                   # class and corpus confounded: the split cannot test transfer
                not_run["unseen_corpus"] = "a corpus holds only one class"
        else:
            not_run["unseen_corpus"] = f"{len(corpora)} corpora in this group (needs 2)"
        if selected_on is not None:
            tests["config_fixed_before_heldout"] = calibration.selection_test(selected_on)
        if seg_test is not None:
            tests["segmenter_distinguishes"] = dict(seg_test)
        c = calibration.cell(evaluator, measure, tests, lang=lang, feature=feature,
                             condition=None if ctx == "*" else ctx, source=source, date=date)
        c["threshold"] = youden(pos, neg)
        c["not_run"] = not_run
        cells.append(c)
    return calibration.registry(cells)


def sign_test(k_pos: int, k_neg: int) -> float:
    """Exact two-sided sign test p-value (pure): the same binomial test as ``recurrence.mcnemar_exact``."""
    from .recurrence import mcnemar_exact
    return mcnemar_exact(k_pos, k_neg)


def compare(rows: list, base: str, cand: str) -> dict:
    """Per-unit (seeds averaged) change of the minimal-pair effect, candidate - base (pure)."""
    units: dict = {}
    for r in rows:
        units.setdefault(r["unit"], []).append(r)
    deltas, missing, eff_b, eff_c = [], [], [], []
    for u, rs in sorted(units.items()):
        b = [r[base] for r in rs if r.get(base) is not None]
        c = [r[cand] for r in rs if r.get(cand) is not None]
        if not b or not c:
            missing.append(u)
            continue
        mb, mc = statistics.mean(b), statistics.mean(c)
        eff_b.append(mb)
        eff_c.append(mc)
        deltas.append(mc - mb)
    pos, neg = sum(d > 0 for d in deltas), sum(d < 0 for d in deltas)
    from .paired import bootstrap_mean
    ci = bootstrap_mean(deltas) if deltas else (None, None)
    return {"change_interval95": list(ci),
            "note": "a change of the cue difference; larger is not better without distance to real speech",
            "units": len(units), "compared": len(deltas), "missing_units": missing,
            "mean_effect": {base: round(statistics.mean(eff_b), 2) if eff_b else None,
                            cand: round(statistics.mean(eff_c), 2) if eff_c else None},
            "direction_rate": {base: round(sum(e > 0 for e in eff_b) / len(eff_b), 3) if eff_b else None,
                               cand: round(sum(e > 0 for e in eff_c) / len(eff_c), 3) if eff_c else None},
            "mean_change": round(statistics.mean(deltas), 2) if deltas else None,
            "units_up": pos, "units_down": neg, "p_sign": float(f"{sign_test(pos, neg):.3g}")}


def evaluator(cue: str, config_sha256: str | None = None, weights_sha256: str | None = None) -> dict:
    return {"name": f"{NAME}:{cue}", "version": VERSION, "config_sha256": config_sha256,
            "weights_sha256": weights_sha256}


def gated_compare(rows: list, base: str, cand: str, reg: dict, ev: dict, measure: str, lang: str, feature: str,
                  needs=("real_speech", "wrong_label", "unseen_word"), alpha: float = 0.05) -> dict:
    """``compare`` per context, only where the cue is calibrated for that context (pure). Rows carry "context".

    Verdict per context: NOT_MEASURED without a usable calibration; FAIL when more units lose than gain with a sign
    test p < alpha; WARNING when the mean change is negative without significance; PASS otherwise. "*" pools all
    contexts that are themselves usable."""
    from .verdict import FAIL, NOT_MEASURED, PASS, WARNING, overall
    out = {}
    ctxs = sorted({r.get("context") for r in rows}, key=str)
    usable_ctx = []
    for c in ctxs:
        ok, cell, why = calibration.lookup(reg, ev, measure, list(needs), lang=lang, feature=feature, condition=c)
        if not ok or cell is None or cell["scope"].get("condition") != c:
            out[str(c)] = {"verdict": NOT_MEASURED, "reason": why if not ok else "only a pooled calibration exists"}
            continue
        usable_ctx.append(c)
        res = compare([r for r in rows if r.get("context") == c], base, cand)
        out[str(c)] = {**res, "verdict": _verdict(res, alpha, FAIL, WARNING, PASS, NOT_MEASURED)}
    if usable_ctx:
        res = compare([r for r in rows if r.get("context") in usable_ctx], base, cand)
        out["*"] = {**res, "contexts": [str(c) for c in usable_ctx],
                    "verdict": _verdict(res, alpha, FAIL, WARNING, PASS, NOT_MEASURED)}
    return {"cells": out, "verdict": overall([{"level": v["verdict"]} for v in out.values()]) if out else NOT_MEASURED}


def _verdict(res, alpha, FAIL, WARNING, PASS, NOT_MEASURED):
    if not res["compared"]:
        return NOT_MEASURED
    if res["units_down"] > res["units_up"] and res["p_sign"] < alpha:
        return FAIL
    if res["mean_change"] is not None and res["mean_change"] < 0:
        return WARNING
    return PASS
