"""Effective supervision exposure: what the loss actually saw, stage by stage (pure Python, model-agnostic).

A manifest says what *could* be trained on. Between it and the loss sit several stages that each drop or reshape
data, often silently:

    nominal (manifest rows) -> sampled (what the sampler drew) -> cut / cropped (prompt cut, max-duration crop)
      -> tokenized (rows with valid text tokens) -> loss_masked (frames inside the loss mask)
      -> effective (the supervision a given objective term really received, e.g. rows with an EOS positive)

This module does not know any trainer. A caller (a trainer-side hook, a loader replay, or a model adapter such as
``stit.profiles.pocket_eos_positives``) reports what survives each stage as records; ``funnel`` turns them into a
per-stage table, per language / corpus / length bucket, and compares every group's share at the last stage with its
share at the first. Stage names are free; the order is the order given (or of first appearance).

Record (one JSON object per line in a file, or a dict in Python)::

    {"stage": "sampled", "lang": "sw", "corpus": "fleurs", "seconds": 4.3, "count": 1}
    {"stage": "cut", "lang": "tr", "drop": "no_valid_cut", "count": 12}

- ``count`` defaults to 1 (aggregated records are allowed); ``seconds`` is the duration this record contributes at
  that stage (optional; frames can be given as ``frames`` with ``--frame-rate``).
- ``bucket`` is optional; without it the bucket is derived from ``seconds`` / ``length`` and ``bucket_edges``.
- A record with ``drop`` counts what a stage removed and why; it is not a survivor.

Findings: a group present at the first stage with nothing at the last is FAIL (it was never supervised); a share
ratio last / first below ``hold_ratio`` is HOLD, below ``warn_ratio`` or above ``over_ratio`` WARNING. These are
measurements of exposure. That a lower effective exposure *causes* a capability gap is never claimed here.
"""
from __future__ import annotations

import json
from collections import defaultdict

from . import __version__
from .verdict import FAIL, HOLD, PASS, WARNING, Finding, overall

DIMS = ("lang", "corpus", "bucket")


def bucket_of(value, edges: list) -> str:
    """Label of the half-open bucket [a, b) holding ``value`` (pure); ``"?"`` without a value."""
    if value is None:
        return "?"
    lo = 0
    for e in edges:
        if value < e:
            return f"{_n(lo)}-{_n(e)}"
        lo = e
    return f">={_n(lo)}"


def bucket_key(label: str):
    """Sort key putting bucket labels in numeric order ("?" and other labels last) (pure)."""
    try:
        return (0, float(label[2:] if label.startswith(">=") else label.split("-")[0]), label)
    except ValueError:
        return (1, 0.0, label)


def _n(x) -> str:
    return str(int(x)) if float(x).is_integer() else str(x)


def load_records(path: str) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                d = json.loads(line)
                if not isinstance(d, dict) or "stage" not in d:
                    raise ValueError(f"{path}:{i}: a record needs a 'stage'")
                out.append(d)
    return out


def _cell():
    return {"count": 0, "seconds": 0.0}


def funnel(records: list, stages: list | None = None, bucket_edges: list | None = None, frame_rate: float | None = None,
           length_field: str = "seconds", warn_ratio: float = 0.8, hold_ratio: float = 0.5,
           over_ratio: float = 2.0, min_count: int = 1, reference: str | None = None, lost_level: str = FAIL) -> dict:
    """Per-stage survival table and share-shift findings (pure). See the module docstring for the record format.

    ``reference`` is the stage whose shares the last stage is compared with (default: the first stage);
    ``lost_level`` is the level of a group with records at the reference stage and none at the last (FAIL by default;
    an adapter may lower it to HOLD when the loss is a documented trainer behaviour rather than broken data)."""
    edges = sorted(bucket_edges or [])
    order = list(stages or [])
    tab = defaultdict(lambda: {"total": _cell(), **{d: defaultdict(_cell) for d in DIMS}})
    drops = defaultdict(lambda: defaultdict(int))
    for r in records:
        st = r["stage"]
        if st not in order:
            if stages:
                raise ValueError(f"record stage {st!r} is not one of --stages {stages}")
            order.append(st)
        n = int(r.get("count", 1))
        if r.get("drop"):
            drops[st][str(r["drop"])] += n
            continue
        sec = r.get("seconds")
        if sec is None and r.get("frames") is not None and frame_rate:
            sec = r["frames"] / frame_rate
        sec = float(sec or 0.0)
        length = r.get(length_field) if length_field != "seconds" else (sec / n if n and sec else None)
        key = {"lang": str(r.get("lang") or "?"), "corpus": str(r.get("corpus") or "?"),
               "bucket": str(r["bucket"]) if r.get("bucket") is not None else bucket_of(length, edges)}
        t = tab[st]
        for c in [t["total"]] + [t[d][key[d]] for d in DIMS]:
            c["count"] += n
            c["seconds"] += sec
    if not order:
        raise ValueError("no records")
    stage_rows = []
    prev = None
    for st in order:
        t = tab[st]["total"]
        row = {"stage": st, "count": t["count"], "seconds": round(t["seconds"], 2),
               "drops": dict(sorted(drops[st].items()))}
        if prev is not None:
            row["count_vs_prev"] = round(t["count"] / prev["count"], 4) if prev["count"] else None
            row["seconds_vs_prev"] = round(t["seconds"] / prev["seconds"], 4) if prev["seconds"] else None
        stage_rows.append(row)
        prev = t
    first, last = (reference or order[0]), order[-1]
    if first not in order:
        raise ValueError(f"reference stage {first!r} has no records")
    by = {}
    fs = []
    for d in DIMS:
        groups = sorted(set().union(*(tab[s][d].keys() for s in order)), key=bucket_key if d == "bucket" else None)
        by[d] = {}
        for g in groups:
            per = {s: {"count": tab[s][d][g]["count"], "seconds": round(tab[s][d][g]["seconds"], 2),
                       "share": _share(tab[s][d][g]["count"], tab[s]["total"]["count"])} for s in order}
            f0, fl = per[first]["share"], per[last]["share"]
            ratio = round(fl / f0, 4) if f0 else None
            by[d][g] = {"stages": per, "share_ratio_last_vs_first": ratio}
            if d == "bucket" and g == "?":
                continue
            n0 = per[first]["count"]
            if n0 < min_count:
                continue
            if per[last]["count"] == 0:
                fs.append(Finding(f"supervision.{d}_unsupervised", lost_level,
                                  f"{d} {g}: {n0} at stage '{first}', 0 at stage '{last}'",
                                  f"find the stage where {g} disappears (see the per-stage table) and fix the data "
                                  "path or the recipe before training",
                                  kind="integrity" if lost_level == FAIL else "statistical",
                                  group=f"{d}:{g}", value=0))
                continue
            if ratio is None:
                continue
            lv = HOLD if ratio < hold_ratio else WARNING if (ratio < warn_ratio or ratio > over_ratio) else PASS
            if lv != PASS:
                fs.append(Finding(f"supervision.{d}_share_shift", lv,
                                  f"{d} {g}: share {f0:.4f} at '{first}' -> {fl:.4f} at '{last}' (x{ratio})",
                                  "the supervision the loss saw differs from the manifest's mix: check which stage "
                                  "moves it (per-stage table) and whether it is intended", kind="statistical",
                                  group=f"{d}:{g}", value=ratio, threshold=[hold_ratio, warn_ratio, over_ratio]))
    return {"tool": "stit", "version": __version__, "kind": "supervision", "stages": stage_rows, "order": order,
            "reference": first, "by": by, "bucket_edges": edges, "findings": [f.to_dict() for f in fs],
            "verdict": overall(fs)}


def _share(n: int, tot: int):
    return round(n / tot, 4) if tot else None


def text_lines(rep: dict, table) -> list:
    L = ["Effective supervision per stage (counts and seconds as reported by the caller):"]
    L += table([{**r, "drops": ", ".join(f"{k} {v}" for k, v in r["drops"].items())} for r in rep["stages"]],
               ["stage", "count", "seconds", "count_vs_prev", "seconds_vs_prev", "drops"])
    first, last = rep.get("reference") or rep["order"][0], rep["order"][-1]
    for d in ("lang", "bucket"):
        rows = [{d: g, f"n_{first}": v["stages"][first]["count"], f"n_{last}": v["stages"][last]["count"],
                 "share_first": v["stages"][first]["share"], "share_last": v["stages"][last]["share"],
                 "ratio": v["share_ratio_last_vs_first"]} for g, v in rep["by"][d].items()]
        if len(rows) > 1 or (rows and rows[0][d] != "?"):
            L.append(f"By {d} ({first} -> {last}):")
            L += table(rows, [d, f"n_{first}", f"n_{last}", "share_first", "share_last", "ratio"])
    return L
