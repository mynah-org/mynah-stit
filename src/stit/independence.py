"""Evaluator independence: is a measurement circular? (stdlib only; EXPERIMENTAL).

A system trained against a model's outputs or hidden states (distillation, SSL feature alignment, a recogniser
loss, pseudo-labels) can score well on that same model without sounding better: it learned the instrument, not the
speech. Such a measurement is circular. It is not wrong by construction, but it cannot carry a decision.

Identities are plain dicts, the blocks runners already write (``recogniser`` / ``evaluator``), optionally extended:

    {"name": "wav2vec2-xlsr-53-espeak-cv-ft", "weights_sha256": "...",
     "derived_from": ["facebook/wav2vec2-large-xlsr-53"],   # checkpoints this one was initialised / fine-tuned from
     "trained_on": ["common_voice"]}                         # optional, reported only

``relation(evaluator, signal)`` for one training signal:

    CIRCULAR      the same weights (sha256), or the same name when either sha256 is missing
    RELATED       one is derived from the other, or both derive from a common checkpoint
    INDEPENDENT   both declare their lineage (``derived_from`` present, possibly empty) and share nothing
    UNKNOWN       no relation found and at least one side does not declare its lineage: never read as independent

``check`` folds the training signals of one system: the worst relation wins (CIRCULAR > RELATED > UNKNOWN >
INDEPENDENT). ``usable`` says what a gate may do with the evaluator for that system: a CIRCULAR evaluator is
UNSUPPORTED (report its numbers, decide with another backend); RELATED and UNKNOWN are reported with the reason and
must not be the only evidence; INDEPENDENT is necessary, not sufficient: the evaluator still needs its calibration
cells, and two evaluators agreeing is not a calibration.
"""
from __future__ import annotations

from .verdict import INFO, NOT_MEASURED, WARNING, Finding

CIRCULAR, RELATED, UNKNOWN, INDEPENDENT = "CIRCULAR", "RELATED", "UNKNOWN", "INDEPENDENT"
_RANK = {INDEPENDENT: 0, UNKNOWN: 1, RELATED: 2, CIRCULAR: 3}


def _norm(name) -> str:
    return str(name or "").strip().lower().split("/")[-1]


def _lineage(identity: dict) -> set | None:
    d = identity.get("derived_from")
    return None if d is None else {_norm(x) for x in d if x}


def relation(evaluator: dict, signal: dict) -> tuple:
    """(relation, reason) between an evaluator and one training signal (pure)."""
    sa, sb = evaluator.get("weights_sha256"), signal.get("weights_sha256")
    na, nb = _norm(evaluator.get("name")), _norm(signal.get("name"))
    if sa and sb:
        if sa == sb:
            return CIRCULAR, f"same weights ({sa[:12]})"
    elif na and na == nb:
        return CIRCULAR, f"same model name ({na}); weights sha256 missing on at least one side"
    la, lb = _lineage(evaluator), _lineage(signal)
    if nb and la and nb in la:
        return RELATED, f"the evaluator derives from the training signal ({nb})"
    if na and lb and na in lb:
        return RELATED, f"the training signal derives from the evaluator ({na})"
    if la and lb and la & lb:
        return RELATED, "common ancestor: " + ", ".join(sorted(la & lb))
    if la is None or lb is None:
        who = [x for x, lineage in ((na or "evaluator", la), (nb or "signal", lb)) if lineage is None]
        return UNKNOWN, "lineage not declared by " + ", ".join(who)
    return INDEPENDENT, "declared lineages share nothing"


def check(evaluator: dict, training_signals: list) -> dict:
    """Worst relation of an evaluator to the models a system was trained against (pure).

    No training signal at all is INDEPENDENT only when stated: pass ``[]`` for a system trained without any model
    supervision; ``None`` means "not declared" and gives UNKNOWN.
    """
    if training_signals is None:
        return {"relation": UNKNOWN, "reason": "the system does not declare its training signals", "per_signal": []}
    rows = [{"signal": _norm(s.get("name")) or "?", **dict(zip(("relation", "reason"), relation(evaluator, s)))}
            for s in training_signals]
    worst = max(rows, key=lambda r: _RANK[r["relation"]], default=None)
    if worst is None:
        return {"relation": INDEPENDENT, "reason": "no model supervision declared (empty list)", "per_signal": []}
    return {"relation": worst["relation"], "reason": f"{worst['signal']}: {worst['reason']}", "per_signal": rows}


def usable(result: dict) -> bool:
    """May a gate rest on this evaluator for this system? Only when it is INDEPENDENT (pure)."""
    return result["relation"] == INDEPENDENT


def findings(evaluator: dict, systems: dict) -> list:
    """One finding per system (``{system: training_signals | None}``) for an evaluator (pure)."""
    out = []
    name = _norm(evaluator.get("name")) or "evaluator"
    for system in sorted(systems):
        r = check(evaluator, systems[system])
        if r["relation"] == CIRCULAR:
            out.append(Finding("independence.circular", NOT_MEASURED,
                               f"{name} cannot judge {system}: {r['reason']}",
                               "report its numbers as descriptive; decide with a backend that shares no weights "
                               "with the training signal and has its own calibration cells", group=system))
        elif r["relation"] in (RELATED, UNKNOWN):
            out.append(Finding("independence.not_established", WARNING,
                               f"{name} on {system}: {r['relation']} ({r['reason']})",
                               "do not let this evaluator be the only evidence; declare lineages or add an "
                               "independent calibrated backend", kind="statistical", group=system))
        else:
            out.append(Finding("independence.ok", INFO, f"{name} on {system}: {r['reason']}",
                               "independence is necessary, not sufficient: calibration cells still decide",
                               kind="info", group=system))
    return [f.to_dict() for f in out]


def split_evaluators(evaluators: list, training_signals: list) -> dict:
    """Group evaluator identities by relation for one system, to plan which backends may decide (pure)."""
    out = {CIRCULAR: [], RELATED: [], UNKNOWN: [], INDEPENDENT: []}
    for e in evaluators:
        out[check(e, training_signals)["relation"]].append(_norm(e.get("name")))
    return out
