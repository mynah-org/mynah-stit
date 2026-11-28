"""Evaluator self-tests by fault injection: does a check catch the fault it claims to catch? (stdlib only)

RESEARCH SLICE (docs/research/evaluation-slice.md). Mutation testing for evaluators: on CLEAN inputs (real
recordings' transcripts, or any items known to be correct) the check must stay under its false-positive budget, and
on the same inputs with a PLANTED fault of known strength it must fire at the declared rate. The two numbers become
the ``clean_fp`` and ``sensitivity`` tests of a ``stit.calibration/0`` cell. A check that has never been shown to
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


def other_end(hyp: str, strength: float, donor: str = "") -> str:
    """Cut, then the end of ANOTHER sentence (a replaced end: the model or recogniser said something else) (pure)."""
    w, d = hyp.split(), donor.split()
    k = max(0, round(len(w) * (1 - strength)))
    return " ".join(w[:k] + d[-(len(w) - k):]) if d and len(w) > k else hyp


def loop_end(hyp: str, strength: float) -> str:
    """Cut, then the words before the cut said again (a loop instead of the end) (pure)."""
    w = hyp.split()
    k = max(0, round(len(w) * (1 - strength)))
    return " ".join(w[:k] + w[max(0, k - (len(w) - k)):k]) if len(w) > k else hyp


def blind_spots(rows: list, strength: float = 0.3, cfg: dict | None = None) -> dict:
    """Detection of the faults the tail check is NOT built for, on the same clean rows (pure): a replaced end and a
    loop. Recorded in the cell so that a reader sees what a "missing tail: no" cannot rule out."""
    out = {}
    clean = [(r["ref"], r.get("hyp") or "") for r in rows]
    for name, f in (("other_end", lambda h, i: other_end(h, strength, clean[(i + 1) % len(clean)][1])),
                    ("loop_end", lambda h, i: loop_end(h, strength))):
        hit = n = 0
        for i, (ref, hyp) in enumerate(clean):
            if _tail_missing(ref, hyp, cfg) is not False:
                continue
            bad = f(hyp, i)
            if norm(bad) == norm(hyp):
                continue
            n += 1
            hit += bool(_tail_missing(ref, bad, cfg))
        out[name] = {"strength": strength, "planted": n, "detected": hit}
    return out


def to_cell(res: dict, strength, max_fp: float, min_rate: float, cfg: dict | None = None, lang="*",
            condition=None, data: str = "", source: str = "", date: str = "", upstream: list | None = None,
            pooled_langs: list | None = None, blind: dict | None = None) -> dict:
    """A calibration cell at the declared operating point (pure). The tests pass on interval BOUNDS, not point
    estimates: the clean false-positive rate's exact 95 % upper bound <= max_fp, the planted detection rate's lower
    bound >= min_rate. With 12 clean items an observed 0 bounds the false-positive rate only below ~26 %, so small
    per-language sets are rejected until more clean data exist: that is the honest state.
    The sensitivity test is named ``sensitivity_text``: faults planted in the transcript test the check's logic and
    are a CEILING for the pipeline (a recogniser on faulty audio can only hide a fault), never a floor."""
    from .stats import clopper_pearson
    sens = res["sensitivity"].get(str(strength)) or {}
    n_clean = res["n"] - res["abstained"]
    k_fp = round(res["clean_fp"] * n_clean)
    fp_ci = clopper_pearson(k_fp, n_clean)
    k_hit = round((sens.get("rate") or 0) * (sens.get("planted") or 0))
    s_ci = clopper_pearson(k_hit, sens.get("planted") or 0)
    tests = {"clean_fp": {"n": n_clean, "rate": res["clean_fp"], "ci95": list(fp_ci), "max": max_fp,
                          "pass": fp_ci[1] is not None and fp_ci[1] <= max_fp, "data": data},
             "sensitivity_text": {"fault": res["fault"], "strength": strength, "n": sens.get("planted"),
                                  "rate": sens.get("rate"), "ci95": list(s_ci), "min": min_rate, "level": "text",
                                  "pass": s_ci[0] is not None and s_ci[0] >= min_rate}}
    c = calibration.cell(content_evaluator(cfg, upstream), res["measure"], tests, lang=lang, condition=condition,
                         source=source, date=date)
    c["abstained_clean"] = res["abstained"]
    if pooled_langs is not None:
        c["pooled_langs"] = sorted(pooled_langs)
    if blind:
        c["blind_spots"] = blind
    return c


def cells_by_lang(rows: list, measure: str, strength, max_fp: float, min_rate: float, strengths=None,
                  cfg: dict | None = None, upstream: list | None = None, data: str = "", source: str = "",
                  date: str = "", pooled: bool = False) -> dict:
    """One cell per language of the clean rows (the scope of a cell is the scope of its data), plus a pooled cell
    only on request, marked with the languages it covers (pure)."""
    strengths = list(strengths or [strength])
    cells = []
    langs = sorted({r.get("lang") or "?" for r in rows})
    for lg in langs:
        sub = [r for r in rows if (r.get("lang") or "?") == lg]
        res = run(sub, measure, strengths, cfg)
        cells.append(to_cell(res, strength, max_fp, min_rate, cfg, lang=lg, data=data, source=source, date=date,
                             upstream=upstream))
    if pooled:
        res = run(rows, measure, strengths, cfg)
        blind = blind_spots(rows, cfg=cfg) if measure == "tail_missing" else None
        cells.append(to_cell(res, strength, max_fp, min_rate, cfg, lang="*", data=data, source=source, date=date,
                             upstream=upstream, pooled_langs=langs, blind=blind))
    return calibration.registry(cells)
