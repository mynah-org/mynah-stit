"""Absolute phonetic identity of expected segments, with explicit accounting (stdlib only; EXPERIMENTAL).

A pair probe ("is this token more like A than like B?") measures SEPARATION of two classes. It does not say what
was produced: a deleted segment, a third sound, or a damaged twin can all separate. This module answers the other
question — is the expected segment THERE, as itself — and keeps the two apart.

Token rows (one per expected segment, written by an external recogniser runner):
    {"target": "q",                 the expected segment (reference label)
     "speaker": "...",              real speech only: needed for the speaker-disjoint calibration
     "op": "hit" | "sub" | "del",   what the recogniser's alignment did with the expected segment
     "decoded": "k" | None,         the symbol aligned to it (None for a deletion)
     "posterior": {"q": .41, "k": .30, ...},   maximum posterior per symbol in the token's window
     "floor": 0.001,                the extraction floor: symbols below it are absent from `posterior`
     "marked": true | false | None} optional: the judgment of a pair probe / modifier probe for this token

Rules of the module (each has a regression test; they are the defects found in practice):
- a token with NO EVIDENCE for the positive symbol (deleted, or the symbol below the floor) is never positive,
  whatever the threshold (`evidence` returns None, `judge` returns False and counts it);
- the evidence is ONE AGAINST THE REST: log posterior of the positive symbol minus the log of the best of EVERY
  other symbol in the window. A two-class ratio (positive against its twin only) cannot see a third sound and is
  kept only as a named, weaker mode;
- a rule is used only after `calibrate` VALIDATED it on real speech with speaker-disjoint halves (threshold fitted
  on one half, rates read on the other) and with NEGATIVE CONTROLS from other consonant classes; otherwise every
  reading that needs it is INCONCLUSIVE;
- `joint` requires base identity AND the modifier / contrast judgment on the same token; marking alone is reported
  beside it and `claim` never calls it an acquired segment.
"""

from __future__ import annotations

import hashlib
import math

NAME, VERSION, SCHEMA = "identity", "3", "stit.identity/0"  # 3: follow-up review of 2026-12-13
MIN_PER_HALF, AUC_GATE, BACC_GATE, MAX_CONTROL_FA = 20, 0.90, 0.85, 0.05
VALIDATED, REJECTED, NOT_TESTED, INCONCLUSIVE = "validated", "rejected", "not_tested", "INCONCLUSIVE"
ONE_VS_REST, PAIR = "one_vs_rest", "pair"


def account(tokens: list) -> dict:
    """Per expected segment: correct, substituted (with the confusion counts) and deleted; they sum to n (pure).
    Insertions have no expected segment: they belong to the utterance-level alignment (`stit.phonetics.error_rates`)."""
    out: dict = {}
    for t in tokens:
        c = out.setdefault(str(t["target"]), {"n": 0, "correct": 0, "substituted": 0, "deleted": 0, "decoded": {}})
        c["n"] += 1
        if deleted(t):  # the same tokens have no evidence (`deleted`)
            c["deleted"] += 1
            continue
        d = str(t["decoded"])
        c["decoded"][d] = c["decoded"].get(d, 0) + 1
        c["correct" if d == str(t["target"]) else "substituted"] += 1
    return out


def _symbols(x, what: str) -> set:
    """A collection of symbols; a bare string is refused (it would be split into its characters)."""
    if isinstance(x, str):
        raise TypeError(f"{what} must be a collection of symbols, not the string {x!r}")
    return set(x)


def deleted(token: dict) -> bool:
    """The expected segment has no realisation: an alignment deletion, or nothing decoded (a missing `decoded`
    field counts as nothing decoded). `account`, `evidence` and through it every judgment use this one test."""
    return token.get("op") == "del" or token.get("decoded") is None


def evidence(token: dict, positive, mode: str = ONE_VS_REST, negative=()):
    """Log-odds that the token's window holds one of the `positive` symbols; None = no evidence (pure).

    None when the segment was deleted (by the alignment, or with nothing decoded: the same tokens `account` counts
    as deleted), when the row has no posteriors, when a posterior is not a finite number, or when every positive
    symbol is below the extraction floor: such a token must never be judged positive (it used to tie with the floor
    and pass any threshold below zero)."""
    pos = _symbols(positive, "positive")
    post = token.get("posterior")
    if deleted(token) or not isinstance(post, dict):
        return None
    floor = token.get("floor")
    floor = 0.001 if floor is None else float(floor)
    if not (math.isfinite(floor) and floor > 0):
        raise ValueError(f"the extraction floor must be a positive finite number, got {floor!r}")
    try:
        vals = {k: float(v) for k, v in post.items()}
    except (TypeError, ValueError):
        return None
    if any(not math.isfinite(v) or v < 0 for v in vals.values()):  # one bad posterior makes the whole window unreadable
        return None
    p = max([vals.get(s, 0.0) for s in pos] + [0.0])
    if p < floor:
        return None
    if mode == ONE_VS_REST:
        rest = max([v for k, v in vals.items() if k not in pos] + [floor])
    elif mode == PAIR:
        neg = _symbols(negative, "negative")
        if not neg:
            raise ValueError("the pair mode needs the negative symbols")
        rest = max([vals.get(s, 0.0) for s in neg] + [floor])
    else:
        raise ValueError(f"unknown mode {mode!r}")
    return math.log(p) - math.log(rest)


def half(speaker: str) -> int:
    """Stable speaker half (0 = fit, 1 = report)."""
    return int(hashlib.sha256(("identity-calib:" + str(speaker)).encode()).hexdigest(), 16) % 2


def _is_pos(v, thr: float) -> bool:
    """THE decision, used by the calibration, its rates, the controls and `judge`: no evidence is never positive."""
    return v is not None and v >= thr


def auc(pos: list, neg: list):
    """P(positive > negative) with ties at one half; a value of None (no evidence) ranks below every number."""
    if not pos or not neg:
        return None
    key = lambda v: -math.inf if v is None else v  # noqa: E731
    wins = sum((key(p) > key(n)) + 0.5 * (key(p) == key(n)) for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def _threshold(pos: list, neg: list):
    """The threshold with the largest sensitivity + specificity on the fit half, misses included in the denominator
    (a positive without evidence is a miss at every threshold). None when no positive has evidence."""
    finite = sorted({v for v in pos + neg if v is not None})
    if not any(v is not None for v in pos):
        return None
    best = (-1.0, math.inf)
    for t in finite:
        s = sum(_is_pos(v, t) for v in pos) / len(pos) + sum(not _is_pos(v, t) for v in neg) / len(neg)
        if s > best[0]:
            best = (s, t)
    return best[1] if math.isfinite(best[1]) else None  # always a finite number (a cell is stored as JSON) or nothing


def calibrate(
    tokens: list,
    name: str,
    positive_symbols,
    positive_targets,
    negative_targets,
    control_targets=(),
    mode: str = ONE_VS_REST,
    negative_symbols=(),
    min_per_half: int = MIN_PER_HALF,
    auc_gate: float = AUC_GATE,
    bacc_gate: float = BACC_GATE,
    max_control_fa: float = MAX_CONTROL_FA,
) -> dict:
    """A calibration cell for "the window holds `positive_symbols`" from REAL speech tokens (pure).

    positive_targets  expected segments whose tokens are the positive class (q; or z and zˤ for base identity z)
    negative_targets  the confusable class (k; s and sˤ)
    control_targets   other consonant classes (negative controls), REQUIRED for a validated cell: the rule must
                      judge at most `max_control_fa` of each class's report-half tokens positive; a class with fewer
                      than `min_per_half` tokens is listed as not tested, and without any tested class the cell is
                      `not_tested` (a rule never shown to reject other sounds is not validated).
    The pair mode (positive against its twin only) cannot be validated as an identity rule: it is blind to a third
    sound; its cell is `rejected` with that reason and its rates are reported for comparison only.
    Speakers are split by a stable hash: the threshold is fitted on one half, every rate is read on the other. A
    token without a speaker is not used. A positive token WITHOUT evidence is a miss (in the denominator), a
    negative one a correct rejection — in the fit, in the rates and in `judge` alike."""
    psy, nsy = _symbols(positive_symbols, "positive_symbols"), _symbols(negative_symbols, "negative_symbols")
    ptg, ntg, ctg = (
        _symbols(x, w)
        for x, w in (
            (positive_targets, "positive_targets"),
            (negative_targets, "negative_targets"),
            (control_targets, "control_targets"),
        )
    )
    if (ptg & ntg) or (ptg & ctg) or (ntg & ctg):
        raise ValueError("positive, negative and control targets must be disjoint")
    data = {0: {"pos": [], "neg": []}, 1: {"pos": [], "neg": []}}
    ctrl: dict = {tg: {0: [], 1: []} for tg in ctg}
    no_speaker = no_evidence_pos = 0
    for t in tokens:
        tg = str(t["target"])
        if tg not in ptg and tg not in ntg and tg not in ctg:
            continue
        sp = t.get("speaker")
        if sp is None or str(sp) in ("", "None"):
            no_speaker += 1
            continue
        v = evidence(t, psy, mode, nsy)
        h = half(sp)
        if tg in ptg:
            no_evidence_pos += v is None
            data[h]["pos"].append(v)
        elif tg in ntg:
            data[h]["neg"].append(v)
        else:
            ctrl[tg][h].append(v)
    fit, rep = data[0], data[1]
    cell = {
        "schema": SCHEMA,
        "evaluator": {"name": NAME, "version": VERSION},
        "name": name,
        "mode": mode,
        "positive_symbols": sorted(psy),
        "negative_symbols": sorted(nsy),
        "positive_targets": sorted(ptg),
        "negative_targets": sorted(ntg),
        "control_targets": sorted(ctg),
        "tokens": {"fit": {k: len(v) for k, v in fit.items()}, "report": {k: len(v) for k, v in rep.items()}},
        "tokens_without_speaker": no_speaker,
        "positive_tokens_without_evidence": no_evidence_pos,
        "split": "speaker-disjoint halves (stable hash); threshold from the fit half, rates from the report half",
        "limits": "real recordings only; one recogniser's window posteriors; generated speech is outside the "
        "calibrated domain",
    }
    if min(len(fit["pos"]), len(fit["neg"]), len(rep["pos"]), len(rep["neg"])) < min_per_half:
        return {
            **cell,
            "status": NOT_TESTED,
            "reasons": [f"fewer than {min_per_half} tokens of a class in a speaker half"],
        }
    thr = _threshold(fit["pos"], fit["neg"])
    if thr is None:
        return {
            **cell,
            "status": REJECTED,
            "sensitivity": 0.0,
            "specificity": 1.0,
            "reasons": ["no positive token of the fit half has evidence for the positive symbols"],
        }
    sens = sum(_is_pos(v, thr) for v in rep["pos"]) / len(rep["pos"])
    spec = sum(not _is_pos(v, thr) for v in rep["neg"]) / len(rep["neg"])
    a = auc(rep["pos"], rep["neg"])
    reasons = []
    if a < auc_gate or (sens + spec) / 2 < bacc_gate:
        reasons.append(f"AUC {a:.3f}, balanced accuracy {(sens + spec) / 2:.3f}")
    controls = {}
    for tg in sorted(ctg):
        vals = ctrl[tg][1]
        if len(vals) < min_per_half:
            controls[tg] = {"status": NOT_TESTED, "n": len(vals)}
            continue
        fa = sum(_is_pos(v, thr) for v in vals) / len(vals)
        controls[tg] = {"n": len(vals), "judged_positive": round(fa, 4)}
        if fa > max_control_fa:
            reasons.append(f"negative control {tg}: {fa:.3f} judged positive")
    out = {
        **cell,
        "threshold": thr,
        "auc": round(a, 4),
        "sensitivity": round(sens, 4),
        "specificity": round(spec, 4),
        "balanced_accuracy": round((sens + spec) / 2, 4),
        "negative_controls": controls,
    }
    if mode == PAIR:
        reasons.append("pair mode: a two-class rule cannot see a third sound and is never validated as identity")
    if reasons:
        return {**out, "status": REJECTED, "reasons": reasons}
    if not any("judged_positive" in c for c in controls.values()):
        return {
            **out,
            "status": NOT_TESTED,
            "reasons": [
                "no negative control class with enough tokens: the rule was never shown to reject other sounds"
            ],
        }
    return {**out, "status": VALIDATED, "reasons": []}


def judge(token: dict, cell: dict):
    """True / False for a VALIDATED cell (False without evidence); None when the cell may not be used (pure)."""
    if (
        cell.get("status") != VALIDATED or cell.get("mode") != ONE_VS_REST
    ):  # a pair-mode cell of an older version is not identity
        return None
    return _is_pos(
        evidence(token, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()), cell["threshold"]
    )


def joint(tokens: list, target: str, twin: str, cell: dict) -> dict:
    """Base identity AND modifier / contrast marking on the same token, with the twin's side (pure).

    `cell` judges the identity the TARGET should have (for a modified segment: its base consonant; for a segment
    with its own symbol: that symbol): the target must be one of the cell's positive targets. `marked` on a token is
    the pair / modifier probe's judgment. Counts over all target tokens (`identity`) and over the tokens the probe
    judged (`identity_on_probed`, the denominator of `marked` and of the joint count) are both given. Without a
    validated cell, or without any target token, the reading is INCONCLUSIVE."""
    if target == twin:
        raise ValueError("target and twin are the same segment")
    tg = [t for t in tokens if str(t["target"]) == target]
    tw = [t for t in tokens if str(t["target"]) == twin]
    for t in (
        tg + tw
    ):  # the probe's judgment is a truth value or absent: 1 / 0 from a table are accepted, anything else refused
        if t.get("marked") is not None and t["marked"] not in (True, False, 0, 1):
            raise ValueError(f"marked must be true, false or absent, got {t['marked']!r}")
    probed = [t for t in tg if t.get("marked") is not None]
    out = {
        "schema": SCHEMA,
        "target": target,
        "twin": twin,
        "n": len(tg),
        "accounting": account(tg + tw),
        "probed": len(probed),
        "marked": sum(bool(t["marked"]) for t in probed),
        "twin_n": len(tw),
        "twin_probed": sum(t.get("marked") is not None for t in tw),
        "twin_false_alarm": sum(bool(t.get("marked")) for t in tw if t.get("marked") is not None),
    }

    def inconclusive(reason):
        return {**out, "status": INCONCLUSIVE, "reason": reason, "claim": claim({**out, "status": INCONCLUSIVE})}

    if cell.get("status") != VALIDATED or cell.get("mode") != ONE_VS_REST:
        return inconclusive(f"identity cell {cell.get('name')!r} is {cell.get('status')} in mode {cell.get('mode')}")
    if target not in cell.get("positive_targets", ()):
        raise ValueError(
            f"the cell {cell.get('name')!r} was calibrated for {cell.get('positive_targets')}, not for {target!r}"
        )
    if not tg:
        return inconclusive(f"no token of {target!r}")
    ev = [evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) for t in tg]
    ident = [_is_pos(v, cell["threshold"]) for v in ev]
    tw_ev = [evidence(t, cell["positive_symbols"], cell["mode"], cell.get("negative_symbols") or ()) for t in tw]
    out.update(
        {
            "status": "COMPLETE",
            "identity": sum(ident),
            "without_evidence": sum(v is None for v in ev),
            "identity_on_probed": sum(i for i, t in zip(ident, tg) if t.get("marked") is not None),
            "marked_and_identity": sum(
                i and bool(t.get("marked")) for i, t in zip(ident, tg)
            ),  # the same truth test as `marked`
            "twin_judged_positive": sum(_is_pos(v, cell["threshold"]) for v in tw_ev),
            "twin_without_evidence": sum(v is None for v in tw_ev),
        }
    )
    return {**out, "claim": claim(out)}


def claim(j: dict) -> str:
    """What a joint reading supports, in words that cannot be mistaken for more (pure)."""
    if j.get("status") != "COMPLETE":
        return "marking only: pairwise discrimination by a probe, identity NOT evaluated (no validated identity rule)"
    return (
        "joint count: tokens judged as the expected base AND marked; compare with the same count on real speech — "
        "marking without identity is not an acquired segment"
    )
