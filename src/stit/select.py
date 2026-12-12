"""Objective-driven selection of speech rows under an audio-hour budget (stdlib only; EXPERIMENTAL).

One source corpus, different subsets for different objectives: an acquisition set that covers a language's phones
and contexts in few hours, a compact replay set, a matched random baseline to compare them with. This module only
SELECTS from labels and metadata (it reads no audio); whether a selected subset trains a better model is an
experiment, and "coverage selection helps" may be claimed only against the matched random baseline of
``random_matched`` (same budget, same speaker cap, same duration limits, same exclusions).

Rows: ``{"id", "ipa", "duration" (seconds), "speaker", ...}``; optional per-row ``"quality"`` in [0, 1] (alignment
confidence, recording quality: any calibrated score) multiplies the row's gain.

Objective (monotone submodular, so greedy selection is within 1 - 1/e of the best subset for the cardinality case;
with durations the greedy rule is gain per second):
    F(S) = sum over units u of  w(u) * log(1 + count_S(u))
units = phones (``stit.phonetics.segment``) and, with ``context=True``, ordered phone pairs inside the utterance.
``weights``: "uniform" (every unit 1), "rare" (inverse square root of the unit's corpus frequency: rare phones and
contexts first) or a dict unit -> weight (model weaknesses, regression risks, contrasts to protect: any unit named
there gets that weight, the others 1). The concave count means the tenth example of a phone is worth less than the
first: coverage first, then balance, never one speaker's favourite sentence repeated.

Constraints: total seconds <= budget; seconds per speaker <= ``speaker_cap_s``; duration limits; ``exclude``
(ids, speakers or normalised texts that belong to calibration or evaluation: they are removed BEFORE selection, and
the report counts them).
"""

from __future__ import annotations

import heapq
import math
import random
from collections import Counter

from . import phonetics

NAME, VERSION, SCHEMA = "select", "1", "stit.selection/0"


def units_of(ipa: str, context: bool = True) -> list:
    """Coverage units of one utterance: its phones and, with ``context``, its ordered phone pairs (pure)."""
    ph = phonetics.segment(ipa)
    return ph + ([f"{a}+{b}" for a, b in zip(ph, ph[1:])] if context else [])


def _norm_text(row: dict) -> str:
    return " ".join(str(row.get("text") or row.get("ipa") or "").lower().split())


def admissible(rows: list, exclude: dict | None = None, min_s: float = 0.0, max_s: float = 1e9) -> tuple:
    """Rows that may be selected, and why the others were removed (pure).

    ``exclude`` = {"ids": [...], "speakers": [...], "texts": [...]}: held-out material never enters a training
    selection. A row without a positive duration or without labels is removed and counted."""
    ex = exclude or {}
    ids, spk, txt = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ()))), set(ex.get("texts", ()))
    keep, why = [], Counter()
    for r in rows:
        d = float(r.get("duration") or 0.0)
        if d <= 0 or not str(r.get("ipa") or "").strip():
            why["no_duration_or_labels"] += 1
        elif not min_s <= d <= max_s:
            why["duration_limits"] += 1
        elif str(r.get("id")) in ids:
            why["excluded_id"] += 1
        elif str(r.get("speaker")) in spk:
            why["excluded_speaker"] += 1
        elif _norm_text(r) in txt:
            why["excluded_text"] += 1
        else:
            keep.append(r)
    return keep, dict(why)


def _weights(rows_units: list, weights) -> dict:
    freq = Counter(u for us in rows_units for u in set(us))
    if weights == "uniform":
        return {u: 1.0 for u in freq}
    if weights == "rare":
        return {u: 1.0 / math.sqrt(c) for u, c in freq.items()}
    if isinstance(weights, dict):
        return {u: float(weights.get(u, 1.0)) for u in freq}
    raise ValueError(f"unknown weights {weights!r}")


def greedy(
    rows: list,
    budget_s: float,
    speaker_cap_s: float | None = None,
    context: bool = True,
    weights="rare",
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """Coverage selection: repeatedly take the row with the largest marginal gain per second that still fits (pure,
    deterministic: ties go to the smaller id). Lazy evaluation keeps it fast (gains only shrink)."""
    pool, removed = admissible(rows, exclude, min_s, max_s)
    us = [units_of(r["ipa"], context) for r in pool]
    w = _weights(us, weights)
    cnt: Counter = Counter()
    per_spk: Counter = Counter()

    def gain(i: int) -> float:
        g = sum(w[u] * (math.log(2 + cnt[u]) - math.log(1 + cnt[u])) for u in us[i])
        return g * float(pool[i].get("quality", 1.0)) / float(pool[i]["duration"])

    heap = [(-gain(i), str(pool[i].get("id")), i) for i in range(len(pool))]
    heapq.heapify(heap)
    chosen, total = [], 0.0
    while heap:
        g, key, i = heapq.heappop(heap)
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            continue  # does not fit: dropped for good (totals only grow)
        fresh = -gain(i)
        if heap and fresh > heap[0][0] + 1e-12:  # its gain went down since it was queued: requeue
            heapq.heappush(heap, (fresh, key, i))
            continue
        chosen.append(i)
        total += d
        per_spk[sp] += d
        cnt.update(us[i])
    sel = [pool[i] for i in chosen]
    return {
        "schema": SCHEMA,
        "method": "greedy_coverage",
        "selector": {"name": NAME, "version": VERSION},
        "settings": {
            "budget_s": budget_s,
            "speaker_cap_s": speaker_cap_s,
            "context": context,
            "weights": weights if isinstance(weights, str) else "custom",
            "min_s": min_s,
            "max_s": max_s,
        },
        "removed_before_selection": removed,
        "pool_rows": len(pool),
        "rows": sel,
        "coverage": describe(sel, pool, context),
    }


def random_matched(
    rows: list,
    budget_s: float,
    seed: int,
    speaker_cap_s: float | None = None,
    context: bool = True,
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """The baseline of every selection claim: a random order of the same admissible pool, filled under the same
    budget, speaker cap and duration limits (pure given the seed)."""
    pool, removed = admissible(rows, exclude, min_s, max_s)
    order = sorted(range(len(pool)), key=lambda i: str(pool[i].get("id")))
    random.Random(seed).shuffle(order)
    per_spk: Counter = Counter()
    sel, total = [], 0.0
    for i in order:
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            continue
        sel.append(pool[i])
        total += d
        per_spk[sp] += d
    return {
        "schema": SCHEMA,
        "method": "random_matched",
        "selector": {"name": NAME, "version": VERSION},
        "settings": {
            "budget_s": budget_s,
            "speaker_cap_s": speaker_cap_s,
            "context": context,
            "seed": seed,
            "min_s": min_s,
            "max_s": max_s,
        },
        "removed_before_selection": removed,
        "pool_rows": len(pool),
        "rows": sel,
        "coverage": describe(sel, pool, context),
    }


def _at_least(counts, ks) -> dict:
    return {str(k): sum(1 for c in counts.values() if c >= k) for k in ks}


def _token_share(sel_counts, pool_counts):
    """Share of the pool's context TOKENS whose context type is present in the subset: frequent contexts weigh by
    their frequency (a subset can cover many rare types and still miss little of what is actually spoken)."""
    total = sum(pool_counts.values())
    return round(sum(c for u, c in pool_counts.items() if u in sel_counts) / total, 4) if total else None


def describe(sel: list, pool: list, context: bool = True) -> dict:
    """What a subset covers of its pool: phones and contexts present, how thinly, speakers, durations, repeats
    (pure)."""

    def split(rows):
        ph, cx = Counter(), Counter()
        for r in rows:
            for u in units_of(r["ipa"], context):
                (cx if "+" in u else ph)[u] += 1
        return ph, cx

    ph_s, cx_s = split(sel)
    ph_p, cx_p = split(pool)
    dur = sorted(float(r["duration"]) for r in sel)
    spk = Counter(str(r.get("speaker")) for r in sel)
    spk_s = Counter()
    for r in sel:
        spk_s[str(r.get("speaker"))] += float(r["duration"])
    texts = Counter(_norm_text(r) for r in sel)
    q = (lambda p: dur[min(len(dur) - 1, int(p * len(dur)))]) if dur else (lambda p: None)
    return {
        "rows": len(sel),
        "seconds": round(sum(dur), 3),
        "speakers": len(spk),
        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur else None,
        "phones": {
            "in_pool": len(ph_p),
            "covered": len(ph_s),
            "missing": sorted(set(ph_p) - set(ph_s)),
            "with_fewer_than_5": sorted(u for u in ph_s if ph_s[u] < 5),
            "min_count": min(ph_s.values()) if ph_s else 0,
            "with_at_least": _at_least(ph_s, (5, 20, 50)),
            "tokens": sum(ph_s.values()),
        },
        # how many contexts are seen ONCE is not how many are learnable: the count of contexts with at least k
        # examples says how much of the coverage carries enough exposure
        "contexts": {
            "in_pool": len(cx_p),
            "covered": len(cx_s),
            "with_at_least": _at_least(cx_s, (2, 3, 5, 10)),
            "share_of_pool_tokens_covered": _token_share(cx_s, cx_p),
        }
        if context
        else None,
        "duration_s": {"q05": q(0.05), "q50": q(0.5), "q95": q(0.95)},
        "repeated_texts": sum(c - 1 for c in texts.values() if c > 1),
    }
