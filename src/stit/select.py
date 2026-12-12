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

Profiles (``PROFILES``; a profile is a small dict of the settings below, not a quality score): the SAME corpus
gives different subsets for different objectives.
    breadth    log utility, rarity weights: as many phone and context types as possible (the first selector)
    depth      a target number of examples per context (5), then almost nothing: exposure, not variety
    balanced   targets for phones (20) and contexts (3), with distinct speakers counted inside each target
    rare_floor every phone gets a minimum exposure (20) before anything else counts; contexts weigh little
    retention  protect a given set of units (``protect``, REQUIRED with this profile: a model's validated contrasts,
               plain twins, past regressions): each gets ``target`` examples from distinct speakers; everything else
               weighs ``other_weight`` (0.05 by default)
Utility of a unit seen c times: "log" = log(1 + c); "target" = min(c, T) / T plus a small residual beyond T
(``residual``), so the T-th example is worth as much as the first and the next ones almost nothing. ``speaker_bonus``
adds, per unit, a gain for each NEW speaker up to ``speaker_target`` (diversity inside a target, not only over the
whole subset). Both stay monotone submodular, so the lazy greedy rule is unchanged.
None of this says a subset trains a model better: ``curves`` gives the CPU comparison (coverage at several
exposure thresholds and budgets, against the matched random baseline over seeds); the training comparison is the
consumer's experiment.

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

NAME, VERSION, SCHEMA = "select", "5", "stit.selection/0"  # 5: ties at relative precision (third review, 2026-12-13); 4: exact ties, progress guard


PROFILE_KEYS = {
    "utility",
    "target",
    "context_target",
    "residual",
    "weights",
    "context_weight",
    "speaker_bonus",
    "speaker_target",
    "protect",
    "other_weight",
}
PROFILES = {
    "breadth": {"utility": "log", "weights": "rare"},
    "depth": {"utility": "target", "target": 20, "context_target": 5, "weights": "uniform"},
    "balanced": {
        "utility": "target",
        "target": 20,
        "context_target": 3,
        "weights": "uniform",
        "speaker_bonus": 0.5,
        "speaker_target": 3,
    },
    "rare_floor": {"utility": "target", "target": 20, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
    "retention": {
        "utility": "target",
        "target": 10,
        "context_target": 10,
        "weights": "uniform",
        "speaker_bonus": 1.0,
        "speaker_target": 5,
        "other_weight": 0.05,
    },
}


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
    bad = set(ex) - {"ids", "speakers", "texts"}
    if bad:  # a misspelled key would silently exclude nothing
        raise ValueError(f"unknown exclude keys {sorted(bad)} (ids, speakers, texts)")
    if any(isinstance(v, str) or v is None for v in ex.values()):  # a bare string would be split into characters
        raise TypeError("exclude values must be collections (lists) of ids, speakers or texts")
    ids, spk = set(map(str, ex.get("ids", ()))), set(map(str, ex.get("speakers", ())))
    txt = {" ".join(str(t).lower().split()) for t in ex.get("texts", ())}  # the same normalisation as the rows'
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
    profile: str | dict | None = None,
) -> dict:
    """Coverage selection: repeatedly take the row with the largest marginal gain per second that still fits (pure,
    deterministic: ties go to the smaller id). Lazy evaluation keeps it fast (gains only shrink).

    ``profile``: a name of ``PROFILES`` or a dict with any of utility, target, context_target, residual, weights,
    context_weight, speaker_bonus, speaker_target, protect, other_weight (see the module text). Without a profile
    the selector is the first one (log utility with ``weights``)."""
    prof = dict(PROFILES[profile]) if isinstance(profile, str) else dict(profile or {})
    unknown = set(prof) - PROFILE_KEYS
    if unknown:
        raise ValueError(f"unknown profile settings {sorted(unknown)}")
    weights = prof.get("weights", weights)
    pool, removed = admissible(rows, exclude, min_s, max_s)
    us = [units_of(r["ipa"], context) for r in pool]
    w = _weights(us, weights)
    if isinstance(prof.get("protect"), str):
        raise TypeError("protect must be a collection of units, not a string")
    protect = set(prof.get("protect") or ())
    if profile == "retention" and not protect:
        raise ValueError("the retention profile needs protect: pass {**PROFILES['retention'], 'protect': [...]}")
    if protect:  # a retention objective: the protected units carry the weight, the rest a little
        w = {u: (1.0 if u in protect else float(prof.get("other_weight", 0.05))) for u in w}
    cw = float(prof.get("context_weight", 1.0))
    if cw != 1.0:
        w = {u: (v * cw if "+" in u else v) for u, v in w.items()}
    utility, residual = prof.get("utility", "log"), float(prof.get("residual", 0.02))
    t_phone, t_ctx = prof.get("target", 5), prof.get("context_target", prof.get("target", 5))
    bonus, spk_target = float(prof.get("speaker_bonus", 0.0)), int(prof.get("speaker_target", 0))
    if utility not in ("log", "target"):
        raise ValueError(f"unknown utility {utility!r} (log, target)")
    targets = [x for t in (t_phone, t_ctx) for x in (t.values() if isinstance(t, dict) else [t])]
    ow = float(prof.get("other_weight", 0.05))
    if (
        any(not x >= 1 for x in targets)
        or spk_target < 0
        or any(not (math.isfinite(x) and x >= 0) for x in (residual, bonus, cw, ow))
    ):
        raise ValueError("targets must be >= 1; residual, speaker_bonus, context_weight, other_weight finite and >= 0")
    if "other_weight" in prof and not protect:
        raise ValueError("other_weight without protect: a retention profile needs the units to protect")
    quality = [1.0 if r.get("quality") is None else float(r["quality"]) for r in pool]
    if any(not (math.isfinite(q) and q >= 0) for q in quality):
        raise ValueError("a row's quality must be a finite number >= 0 (or absent)")
    us_counts = [sorted(Counter(u).items()) for u in us]  # (unit, occurrences in the row): repeats count as repeats
    cnt: Counter = Counter()
    per_spk: Counter = Counter()
    unit_spk: dict = {}

    def step(u: str, c: int) -> float:
        """Marginal utility of one more example of unit u seen c times."""
        if utility == "log":
            return math.log(2 + c) - math.log(1 + c)
        t = t_ctx if "+" in u else t_phone
        t = t.get(u, 1) if isinstance(t, dict) else t
        if c < t:
            return 1.0 / t
        return min(1.0 / t, residual * (math.log(2 + c - t) - math.log(1 + c - t)))  # never above the pre-target step

    def gain(i: int) -> float:
        sp = str(pool[i].get("speaker"))
        g = 0.0
        for u, n in us_counts[i]:  # the k-th repeat of a unit inside the row is worth the k-th step, not the first
            g += w[u] * sum(step(u, cnt[u] + k) for k in range(n))
            if bonus and len(unit_spk.get(u, ())) < spk_target and sp not in unit_spk.get(u, ()):
                g += w[u] * bonus
        return g * quality[i] / float(pool[i]["duration"])

    def bound(i: int) -> float:
        """The row's (negated) gain at twelve SIGNIFICANT digits: gains equal up to rounding noise become EQUAL, so
        the heap's own order (gain, then id) decides ties exactly, for any number of tied rows. The precision is
        relative: a fixed number of decimals (version 4: nine) turned every gain under 5e-10 into zero and let a
        zero-gain row with a smaller id win; a positive gain stays positive and ordered at any scale."""
        return -float(f"{gain(i):.12g}")

    heap = [(bound(i), str(pool[i].get("id")), i) for i in range(len(pool))]
    heapq.heapify(heap)
    chosen, total = [], 0.0
    stale = (
        0  # consecutive requeues without a row chosen or dropped: a correct lazy greedy cannot exceed the heap's size
    )
    while heap:
        g, key, i = heapq.heappop(heap)
        d, sp = float(pool[i]["duration"]), str(pool[i].get("speaker"))
        if total + d > budget_s or (speaker_cap_s is not None and per_spk[sp] + d > speaker_cap_s):
            stale = 0
            continue  # does not fit: dropped for good (totals only grow)
        fresh = bound(i)
        if heap and (fresh, key) > (
            heap[0][0],
            heap[0][1],
        ):  # another row is now ahead (lower gain, or equal gain and larger id)
            heapq.heappush(heap, (fresh, key, i))
            stale += 1
            if stale > 2 * len(heap) + 10:
                raise RuntimeError("selection does not make progress (internal error): refusing to loop")
            continue
        stale = 0
        chosen.append(i)
        total += d
        per_spk[sp] += d
        cnt.update(us[i])
        if bonus:
            for u in set(us[i]):
                unit_spk.setdefault(u, set()).add(sp)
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
            "profile": profile
            if isinstance(profile, str)
            else ({**prof, "protect": sorted(protect)} if prof else None),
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
    q = (lambda p: dur[int(p * (len(dur) - 1))]) if dur else (lambda p: None)
    return {
        "rows": len(sel),
        "seconds": round(sum(dur), 3),
        "speakers": len(spk),
        "largest_speaker_share": round(max(spk_s.values()) / sum(dur), 4) if dur and sum(dur) > 0 else None,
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


def curves(
    rows: list,
    budgets_s: list,
    profiles=("breadth", "depth", "balanced", "rare_floor"),
    seeds=(1, 2, 3, 4, 5),
    speaker_cap_s: float | None = None,
    exclude: dict | None = None,
    min_s: float = 0.0,
    max_s: float = 1e9,
) -> dict:
    """CPU comparison of selection profiles with the matched random baseline at several audio budgets (pure).

    Per budget and method: phones and contexts present, contexts and phones by number of examples, the share of the
    pool's context tokens whose type is held, speakers and the median row. The random baseline is the mean over
    ``seeds`` with its minimum and maximum for the two headline counts. These are corpus statistics: whether a
    profile trains a model better is not answered here."""
    pool, _ = admissible(rows, exclude, min_s, max_s)
    out = {"schema": SCHEMA, "pool_rows": len(pool), "budgets_s": list(budgets_s), "methods": {}}
    kw = dict(speaker_cap_s=speaker_cap_s, exclude=exclude, min_s=min_s, max_s=max_s)

    def brief(d):
        return {
            "rows": d["rows"],
            "seconds": d["seconds"],
            "speakers": d["speakers"],
            "phones": d["phones"]["covered"],
            "phones_at_least": d["phones"]["with_at_least"],
            "contexts": d["contexts"]["covered"],
            "contexts_at_least": d["contexts"]["with_at_least"],
            "token_share": d["contexts"]["share_of_pool_tokens_covered"],
            "median_row_s": d["duration_s"]["q50"],
        }

    for b in budgets_s:
        rnd = [brief(random_matched(rows, b, s, **kw)["coverage"]) for s in seeds]
        mean = {}
        for k in ("rows", "seconds", "speakers", "phones", "contexts", "token_share", "median_row_s"):
            vals = [r[k] for r in rnd if r[k] is not None]  # an empty selection has no median
            mean[k] = round(sum(vals) / len(vals), 3) if vals else None
        for k in ("phones_at_least", "contexts_at_least"):
            mean[k] = {t: round(sum(r[k][t] for r in rnd) / len(rnd), 1) for t in rnd[0][k]}
        mean["contexts_min_max"] = [min(r["contexts"] for r in rnd), max(r["contexts"] for r in rnd)]
        mean["contexts_at_least_5_min_max"] = [
            min(r["contexts_at_least"]["5"] for r in rnd),
            max(r["contexts_at_least"]["5"] for r in rnd),
        ]
        out["methods"].setdefault("random", {})[str(b)] = mean
        for name in profiles:
            prof = name if isinstance(name, str) else name[1]
            label = name if isinstance(name, str) else name[0]
            out["methods"].setdefault(label, {})[str(b)] = brief(greedy(rows, b, profile=prof, **kw)["coverage"])
    return out
