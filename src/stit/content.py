"""Deterministic content evaluators on recogniser transcripts (pure Python, stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). Input rows come from any ASR run elsewhere:
``{"item", "system", "lang", "condition", "ref", "hyp", "failed"?}`` (``failed``: no audio was produced). Output:
``stit.observation/1`` records. Nothing here listens to audio: every measure is about what the recogniser WROTE, so
it inherits the recogniser's errors; ``stit.selftest`` measures how much of a planted fault survives that step only
at the text level (a recogniser on cut audio may complete or hallucinate the end, which is not covered).

Evaluators (name ``text_content``, version ``1``):
- ``tail_missing`` (bool): the reference after the last run of >= ``anchor`` matched characters (the head's end)
  is >= ``suffix_deleted`` deleted, and is >= ``min_frac`` (and >= ``min_chars``) of the reference, while the head is
  readable. ABSTAINED when the head itself is unreadable (head
  error rate > ``head_cer``: wrong script, babble): a missing tail cannot be told apart from a wrong sentence there.
  A failed generation is MEASURED True (nothing was said).
- ``tail_missing_frac`` (float): the share of the reference end that is missing (same alignment).
- ``prefix_truncation`` (bool): the older, stricter rule: the transcript is a strict word prefix holding at most half
  of a >= 4-word reference. Kept for comparison: it misses most cuts of 10-50 %.
- ``tail_error_rate`` (float): the character error rate of the reference's last fifth, substitutions included, so
  an end replaced by other words shows up (``tail_missing`` only sees deletions). Not thresholded here.
- ``tail_repeat`` (bool): the transcript ends with an n-word sequence (n = 2..6) said twice that the reference does
  not repeat (a generation that did not stop).
"""
from __future__ import annotations

import unicodedata

from .observation import ABSTAINED, MEASURED, config_sha256, make
from .phonetics import align

NAME, VERSION = "text_content", "1"
DEFAULTS = {"min_frac": 0.15, "min_chars": 8, "head_cer": 0.5, "suffix_deleted": 0.8, "anchor": 3}


def norm(s: str) -> str:
    """NFKC, lower case, punctuation and symbols to spaces, single spaces (pure)."""
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = "".join(" " if unicodedata.category(c)[0] in "PS" else c for c in s)
    return " ".join(s.split())


def tail(ref: str, hyp: str, cfg: dict | None = None) -> dict:
    """{"verdict": missing | ok | unreadable, "frac", "tail_chars", "head_cer"} for one transcript (pure)."""
    c = {**DEFAULTS, **(cfg or {})}
    r, h = list(norm(ref).replace(" ", "")), list(norm(hyp).replace(" ", ""))
    if not r:
        return {"verdict": "ok", "frac": 0.0, "tail_chars": 0, "head_cer": 0.0}
    if not h:
        return {"verdict": "missing", "frac": 1.0, "tail_chars": len(r), "head_cer": 0.0}
    per_ref, errs_before = [], []            # op per reference char; insertions are charged to the next ref char
    pending = 0
    for a, b in align(r, h):
        if a is None:
            pending += 1
            continue
        per_ref.append("D" if b is None else "=" if a == b else "S")
        errs_before.append(pending)
        pending = 0
    # the head ends with the last run of >= ``anchor`` matched characters: a stray single match inside a garbled
    # or missing end does not count as content; without any such run nothing of the reference was recognised
    head, run = 0, 0
    for i, op in enumerate(per_ref):
        run = run + 1 if op == "=" else 0
        if run >= c["anchor"]:
            head = i + 1
    if head == 0:
        return {"verdict": "unreadable", "frac": None, "tail_chars": None, "head_cer": 1.0}
    rest = per_ref[head:]
    best = len(rest) if rest and sum(op == "D" for op in rest) >= c["suffix_deleted"] * len(rest) else 0
    head_err = sum((per_ref[i] != "=") + errs_before[i] for i in range(head))
    hc = head_err / max(1, head)
    frac = best / len(r)
    if hc > c["head_cer"]:
        verdict = "unreadable"
    elif frac >= c["min_frac"] and best >= c["min_chars"]:
        verdict = "missing"
    else:
        verdict = "ok"
    return {"verdict": verdict, "frac": round(frac, 3), "tail_chars": best, "head_cer": round(hc, 3)}


def tail_error_rate(ref: str, hyp: str, share: float = 0.2):
    """Character error rate of the reference's last ``share`` (substitutions, deletions AND insertions charged to it)
    (pure). Unlike ``tail``, it sees an end replaced by other words, not only a deleted one. None for an empty
    reference."""
    r, h = list(norm(ref).replace(" ", "")), list(norm(hyp).replace(" ", ""))
    if not r:
        return None
    start = int(len(r) * (1 - share))
    if not h:
        return 1.0
    err, i, n_tail = 0, 0, len(r) - start
    for a, b in align(r, h):
        if a is None:                              # an insertion before reference char i
            err += i >= start
            continue
        err += i >= start and a != b
        i += 1
    return round(err / max(1, n_tail), 4)


def prefix_truncation(ref: str, hyp: str) -> bool:
    """A strict word prefix of the reference holding at most half of its (>= 4) words (pure)."""
    r, h = norm(ref).split(), norm(hyp).split()
    return len(r) >= 4 and 0 < len(h) <= len(r) / 2 and r[:len(h)] == h


def tail_repeat(ref: str, hyp: str) -> bool:
    """The transcript ends with an n-word sequence said twice that the reference does not repeat (pure)."""
    h, r = norm(hyp).split(), norm(ref).split()
    for n in range(2, 7):
        if len(h) >= 2 * n and h[-n:] == h[-2 * n:-n] and not (len(r) >= 2 * n and r[-n:] == r[-2 * n:-n]):
            return True
    return False


def evaluator(cfg: dict | None = None, upstream: list | None = None) -> dict:
    """The identity of this evaluator: its thresholds AND the recogniser / normaliser that wrote the transcripts
    (``upstream``), because every rate it produces is a property of that recogniser too."""
    c = {**DEFAULTS, **(cfg or {})}
    ev = {"name": NAME, "version": VERSION, "weights_sha256": None, "config_sha256": config_sha256(c)}
    if upstream:
        ev["upstream"] = upstream
    return ev


def observe(rows: list, cfg: dict | None = None, upstream: list | None = None) -> list:
    """stit.observation/1 records for every row and every measure (pure). Rows need item, system, ref, hyp.
    ``upstream``: the recogniser (and normaliser) identity, required: without it a calibration of one recogniser
    would silently apply to another."""
    if not upstream:
        raise ValueError("observe needs the recogniser identity (upstream): transcripts are its output")
    ev, out = evaluator(cfg, upstream), []
    for x in rows:
        k = dict(item=x["item"], system=x["system"], evaluator=ev, lang=x.get("lang"),
                 condition=x.get("condition"), cluster=x.get("unit"))
        hyp = "" if x.get("failed") else (x.get("hyp") or "")
        t = tail(x["ref"], hyp, cfg)
        if t["verdict"] == "unreadable":
            why = f"head unreadable (error rate {t['head_cer']}): a missing tail cannot be judged"
            out.append(make(measure="tail_missing", status=ABSTAINED, reason=why, **k))
            out.append(make(measure="tail_missing_frac", status=ABSTAINED, reason=why, **k))
        else:
            out.append(make(measure="tail_missing", value=t["verdict"] == "missing", **k))
            out.append(make(measure="tail_missing_frac", value=t["frac"], **k))
        te = tail_error_rate(x["ref"], hyp)
        if te is not None:
            out.append(make(measure="tail_error_rate", value=te, unit="share", **k))
        out.append(make(measure="prefix_truncation", value=bool(x.get("failed")) or prefix_truncation(x["ref"], hyp),
                        **k))
        out.append(make(measure="tail_repeat", value=False if x.get("failed") else tail_repeat(x["ref"], hyp),
                        status=MEASURED, **k))
    return out
