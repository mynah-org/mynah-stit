"""What a generation does after its content: continuation classes from a phone transcript (pure Python, stdlib).

EXPERIMENTAL (``stit.continuation/0``). A free-running decoder that reaches its frame cap, or stops late, can be
doing different things, and a cap rate does not tell them apart:

- ``COMPLETE``                 the content is there and nothing follows;
- ``COMPLETE_PLUS_SILENCE``    the content is there, then silence (a stopping problem, the content path is fine);
- ``REPEATED_VOWEL``           the content is there, then a held or repeated vowel (the decoder idles on one sound);
- ``REPEATED_SPEECH``          the content is there, then part of the same content again (the text position was lost);
- ``EXTRA_CONTENT``            the content is there, then other speech (the decoder keeps talking);
- ``INCOMPLETE_CONTENT``       the end of the requested content is missing (an upstream content failure, whatever
                               follows; a cap here is not a stopping problem);
- ``ABSTAINED``                no transcript, an empty reference, or a transcript too far from the reference to
                               locate the content end.

Inputs come from elsewhere: the expected phones, a phone recogniser's phones (optionally with ``times``, seconds),
and the clip's duration and speech-end estimate (``stit.speech_bounds``). STIT runs no model here. Everything is
read through the recogniser, so the classes inherit its errors: before any use as a gate, validate them per
recogniser and language on real recordings with constructed tails (appended silence, a repeated final vowel, the
recording twice, another recording appended, a cut recording). ``classify`` is deterministic.

Method. The content end is the hypothesis prefix that best matches the whole reference (edit distance with a free
end in the hypothesis; ties take the shortest prefix). ``content_error`` is that distance over the reference
length; ``final_missing`` is the share of the last quarter of the reference that the alignment deletes. The tail is
what the recogniser wrote after the content end.
"""
from __future__ import annotations

SCHEMA = "stit.continuation/0"
VOWELS = set("aeiouyɑɐɒæɛɜəɘɪɨɔøœɵʉʊʌɯɤɞɶ")
CFG = {
    "max_content_error": 0.6,     # above: the transcript is too far from the reference to locate its end
    "final_quarter_missing": 0.5,  # share of the last quarter of the reference deleted -> INCOMPLETE_CONTENT
    "min_tail_phones": 3,         # fewer phones after the content end are recogniser noise, not a continuation
    "silence_s": 0.5,             # trailing silence (duration - speech end) that counts as "plus silence"
    "vowel_share": 0.7,           # REPEATED_VOWEL: share of tail phones that are vowels ...
    "dominant_share": 0.5,        # ... and share of the most frequent tail phone
    "repeat_error": 0.35,         # REPEATED_SPEECH: tail matches a stretch of the reference within this error
    "min_repeat_phones": 4,
}


def _base(p: str) -> str:
    return p[:1]


def content_end(ref: list, hyp: list) -> tuple:
    """Best hypothesis prefix for the whole reference: (prefix length, distance, deleted reference positions).

    Edit distance over phones (unit costs) with a free end in the hypothesis; the shortest best prefix wins (pure)."""
    L, H = len(ref), len(hyp)
    d = [[0] * (H + 1) for _ in range(L + 1)]
    for i in range(1, L + 1):
        d[i][0] = i
    for j in range(1, H + 1):
        d[0][j] = j
    for i in range(1, L + 1):
        for j in range(1, H + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]))
    best = min(range(H + 1), key=lambda j: (d[L][j], j))
    deleted, i, j = [], L, best
    while i > 0:
        if j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            i, j = i - 1, j - 1
        elif d[i][j] == d[i - 1][j] + 1:
            deleted.append(i - 1)
            i -= 1
        else:
            j -= 1
    return best, d[L][best], sorted(deleted)


def repeat_error(tail: list, ref: list) -> float:
    """Smallest edit distance between the tail and any stretch of the reference, over the tail length (pure)."""
    T, L = len(tail), len(ref)
    if not T or not L:
        return 1.0
    prev = [0] * (L + 1)                       # free start in the reference
    for i in range(1, T + 1):
        cur = [i] + [0] * L
        for j in range(1, L + 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (tail[i - 1] != ref[j - 1]))
        prev = cur
    return min(prev) / T                       # free end in the reference


def classify(ref: list, hyp: list | None, *, duration_s: float | None = None, speech_end_s: float | None = None,
             times: list | None = None, cfg: dict | None = None) -> dict:
    """One generation -> its continuation class and the numbers behind it (pure)."""
    c = {**CFG, **(cfg or {})}
    out = {"schema": SCHEMA, "class": "ABSTAINED", "reason": "", "content_error": None, "final_missing": None,
           "tail_phones": None, "tail_start_s": None, "trailing_silence_s": None, "tail_vowel_share": None,
           "tail_dominant_share": None, "tail_repeat_error": None}
    if not ref:
        return {**out, "reason": "empty reference"}
    if hyp is None:
        return {**out, "reason": "no transcript"}
    j, dist, deleted = content_end(ref, hyp)
    err = dist / len(ref)
    q0 = len(ref) - max(1, len(ref) // 4)
    final_missing = sum(1 for k in deleted if k >= q0) / (len(ref) - q0)
    tail = hyp[j:]
    silence = None
    if duration_s is not None and speech_end_s is not None:
        silence = round(max(0.0, float(duration_s) - float(speech_end_s)), 3)
    out.update(content_error=round(err, 4), final_missing=round(final_missing, 4), tail_phones=len(tail),
               trailing_silence_s=silence,
               tail_start_s=(times[j][0] if times and j < len(times) and times[j] else None))
    if final_missing >= c["final_quarter_missing"]:
        return {**out, "class": "INCOMPLETE_CONTENT", "reason": "the end of the reference is missing"}
    if err > c["max_content_error"]:
        return {**out, "reason": "transcript too far from the reference to locate the content end"}
    if len(tail) < c["min_tail_phones"]:
        cls = "COMPLETE_PLUS_SILENCE" if silence is not None and silence >= c["silence_s"] else "COMPLETE"
        why = "" if silence is not None else "no speech-end estimate: silence not measured"
        return {**out, "class": cls, "reason": why}
    counts: dict = {}
    for p in tail:
        counts[p] = counts.get(p, 0) + 1
    vowel = sum(1 for p in tail if _base(p) in VOWELS) / len(tail)
    dominant = max(counts.values()) / len(tail)
    rep = repeat_error(tail, ref) if len(tail) >= c["min_repeat_phones"] else None
    out.update(tail_vowel_share=round(vowel, 4), tail_dominant_share=round(dominant, 4),
               tail_repeat_error=(round(rep, 4) if rep is not None else None))
    if vowel >= c["vowel_share"] and dominant >= c["dominant_share"]:
        return {**out, "class": "REPEATED_VOWEL"}
    if rep is not None and rep <= c["repeat_error"]:
        return {**out, "class": "REPEATED_SPEECH"}
    return {**out, "class": "EXTRA_CONTENT"}


def summarise(rows: list, by: tuple = ()) -> dict:
    """Class counts per group. ``rows``: dicts with ``class`` and the grouping fields (pure)."""
    out: dict = {}
    for r in rows:
        key = "|".join(str(r.get(k)) for k in by) if by else "all"
        g = out.setdefault(key, {})
        g[r["class"]] = g.get(r["class"], 0) + 1
    return out
