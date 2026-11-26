"""Word-alignment validation (pure functions over a row's ``words`` list).

Checks: every aligned word lies inside the utterance, starts before it ends, and does not start before the previous
word; words without times; the last SPOKEN word (punctuation-only tokens such as "»" or "?" are skipped, as
trainers that trim at the last word do) and whether it is aligned. Comparing the last aligned word end with the
energy-estimated speech end gives a per-row temporal bias; a systematic positive bias in one corpus or language
means the aligner ends words late there (measured on Common Voice clips: about +0.4 to +0.5 s).
"""
from __future__ import annotations

TOL_SEC = 0.05     # alignment times may exceed the declared duration by this much (rounding of both)


def is_spoken(word: str) -> bool:
    return any(c.isalnum() for c in str(word or ""))


def last_spoken_end(words: list | None) -> float | None:
    """End of the last aligned spoken word; None without alignment or when the last spoken word has no end.

    Same rule as the upstream Pocket TTS training loader (``_last_word_end``): an unaligned last word (for example a
    number the aligner skipped) gives None so a trim does not cut it out; punctuation-only tokens are skipped."""
    spoken = [w for w in words or [] if is_spoken(w.get("word"))]
    if not spoken or spoken[-1].get("end") is None:
        return None
    ends = [w["end"] for w in spoken if w.get("end") is not None]
    return max(ends) if ends else None


def check_words(words: list | None, duration: float, tol: float = TOL_SEC) -> dict:
    """Alignment facts of one row (pure)."""
    if not words:
        return {"aligned": False, "n_words": 0}
    n = len(words)
    missing = sum(1 for w in words if w.get("start") is None or w.get("end") is None)
    inverted = sum(1 for w in words if w.get("start") is not None and w.get("end") is not None
                   and w["end"] < w["start"])
    out_of_bounds = sum(1 for w in words for t in (w.get("start"), w.get("end"))
                        if t is not None and (t < -tol or t > duration + tol))
    backwards = 0
    prev = None
    for w in words:
        s = w.get("start")
        if s is None:
            continue
        if prev is not None and s < prev - 1e-6:
            backwards += 1
        prev = s
    spoken = [w for w in words if is_spoken(w.get("word"))]
    last_unaligned = bool(spoken) and spoken[-1].get("end") is None
    trailing_punct = 0
    for w in reversed(words):
        if is_spoken(w.get("word")):
            break
        trailing_punct += 1
    return {"aligned": True, "n_words": n, "missing_times": missing, "inverted": inverted,
            "out_of_bounds": out_of_bounds, "non_monotonic": backwards, "last_word_unaligned": last_unaligned,
            "trailing_punct_tokens": trailing_punct, "last_spoken_end": last_spoken_end(words),
            "first_start": next((w["start"] for w in words if w.get("start") is not None), None)}
