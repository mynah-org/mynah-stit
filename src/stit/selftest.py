"""Evaluator self-tests by fault injection: does a check catch the fault it claims to catch? (stdlib only)

RESEARCH SLICE (docs/research/evaluation-slice.md). Mutation testing for evaluators: on CLEAN inputs (real
recordings' transcripts, or any items known to be correct) the check must stay under its false-positive budget, and
on the same inputs with a PLANTED fault of known strength it must fire at the declared rate. The two numbers become
the ``clean_fp`` and ``sensitivity`` tests of a ``stit.calibration/1`` cell. A check that has never been shown to
catch a planted fault is not evidence that the fault is absent (a null without a sensitivity floor is not a result).

Text-level faults (``FAULTS``) act on a transcript; they test the evaluator's logic and its tolerance to the clean
recogniser output, NOT the recogniser's behaviour on faulty audio (a recogniser on cut audio may complete or
hallucinate the end). Audio-level faults belong to audio evaluators and are planted on audio by the caller.
"""
from __future__ import annotations

from . import calibration
from .content import evaluator as content_evaluator
from .content import norm, tail, tail_repeat


def cut_tail(hyp: str, strength: float) -> str:
    """Drop the last ``strength`` share of the words (pure)."""
    w = hyp.split()
    return " ".join(w[:max(0, round(len(w) * (1 - strength)))])


def repeat_tail(hyp: str, strength: float) -> str:
    """Say the last ``int(strength)`` words again (pure)."""
    n = int(strength)
    w = hyp.split()
    return " ".join(w + w[-n:]) if n and len(w) >= n else hyp


FAULTS = {"cut_tail": cut_tail, "repeat_tail": repeat_tail}


def _tail_missing(ref, hyp, cfg):
    t = tail(ref, hyp, cfg)
    return None if t["verdict"] == "unreadable" else t["verdict"] == "missing"


CHECKS = {"tail_missing": (_tail_missing, "cut_tail"),
          "tail_repeat": (lambda ref, hyp, cfg: tail_repeat(ref, hyp), "repeat_tail")}


def run(rows: list, measure: str, strengths: list, cfg: dict | None = None) -> dict:
    """Clean false-positive rate, abstention rate and detection rate per planted strength (pure).

    ``rows``: [{"ref", "hyp"}] known to be clean (e.g. the real recordings' own transcripts). Items the check abstains
    on are excluded from both rates and counted; a fault the planting cannot apply (too few words) is counted as not
    planted, never as detected."""
    fn, fault = CHECKS[measure]
    inject = FAULTS[fault]
    clean = [(r["ref"], r.get("hyp") or "") for r in rows]
    verdicts = [fn(ref, hyp, cfg) for ref, hyp in clean]
    judged = [(c, v) for c, v in zip(clean, verdicts) if v is not None]
    out = {"measure": measure, "fault": fault, "n": len(clean), "abstained": len(clean) - len(judged),
           "clean_fp": round(sum(v for _, v in judged) / max(1, len(judged)), 4), "sensitivity": {}}
    for s in strengths:
        hit = planted = 0
        for (ref, hyp), v in judged:
            if v:                                          # already flagged clean: not a test of the planting
                continue
            bad = inject(hyp, s)
            if norm(bad) == norm(hyp):
                continue
            planted += 1
            hit += bool(fn(ref, bad, cfg))
        out["sensitivity"][str(s)] = {"planted": planted, "rate": round(hit / planted, 4) if planted else None}
    return out


def to_cell(res: dict, strength, max_fp: float, min_rate: float, cfg: dict | None = None, lang="*",
            condition=None, data: str = "", source: str = "", date: str = "") -> dict:
    """A calibration cell from a self-test result at the declared operating point (pure)."""
    sens = res["sensitivity"].get(str(strength)) or {}
    tests = {"clean_fp": {"n": res["n"] - res["abstained"], "rate": res["clean_fp"], "max": max_fp,
                          "pass": res["clean_fp"] <= max_fp, "data": data},
             "sensitivity": {"fault": res["fault"], "strength": strength, "n": sens.get("planted"),
                             "rate": sens.get("rate"), "min": min_rate,
                             "pass": sens.get("rate") is not None and sens["rate"] >= min_rate}}
    return calibration.cell(content_evaluator(cfg), res["measure"], tests, lang=lang, condition=condition,
                            source=source, date=date)
