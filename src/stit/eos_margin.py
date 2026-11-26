"""End-of-speech (EOS) margin diagnostics from free-running generations, per language and length (pure Python).

Model-agnostic: any decoder that stops when a per-step stop logit crosses a threshold (TTS with an EOS head, S2S
turn ends). Input: one item per line, every ATTEMPTED item included::

    {"key": "sw_0012", "lang": "sw", "logits": [-7.1, ..., -0.4], "speech_end": 9.84, "capped": false}

- ``logits``: the stop logit the decoder thresholded, one per generated step, up to the stop or the cap;
- ``speech_end``: a VERIFIED speech end in seconds (for example two independent estimates that agree), or null when
  it could not be verified. Never pass a single energy estimate as verified;
- ``capped``: the generation reached the length cap without stopping;
- optional ``length`` (seconds, for the length bucket; default ``speech_end``) and ``bucket``.

Per item, at an analysis threshold ``thr`` (the decoder's own, unless studying another):
- ``first_cross_rel``: seconds from the verified end to the first step whose logit exceeds ``thr`` (negative =
  before the end; below ``-tolerance`` it is a premature stop);
- ``end_margin``: max logit in [end, end + window] minus ``thr``.

Censoring, kept explicit:
- a stopped item's sequence ends at its stop, so its observed peak is a LOWER bound, censored at the crossing;
- a capped item's maximum is its full maximum, below ``thr``.
So the two are never pooled or compared as if equal: the report keeps ``stopped_cross_value`` (censored, lower
bound) and ``capped_max`` (uncensored) apart, and judges groups by shares and medians whose sign is robust to the
censoring (``end_margin`` of a stopped item is known to be >= 0, which is all a share below 0 needs).
- at a threshold above the decoder's, a stopped item that never crossed is ``censored_by_stop`` (unobservable).
- items without logits or without a verified end stay in the counts (``no_logits``, ``unverified``).

These are model diagnostics (MEASURED on the given items). A group pattern (for example margins falling with
length) is reported as a HYPOTHESIS: these numbers do not separate label timing, missing supervision and
free-running drift.
"""
from __future__ import annotations

import json
from collections import defaultdict

from . import __version__
from .stats import q
from .supervision import bucket_key, bucket_of
from .verdict import WARNING, Finding, hypothesis, overall

FRAME_RATE = 12.5


def item_facts(it: dict, thr: float = -1.0, frame_rate: float = FRAME_RATE, window: float = 1.0,
               tolerance: float = 0.1, decoder_threshold: float | None = None) -> dict:
    """Per-item crossing, margin and censoring facts (pure)."""
    lg = it.get("logits")
    end = it.get("speech_end")
    capped = bool(it.get("capped"))
    dec = thr if decoder_threshold is None else decoder_threshold
    f = {"capped": capped, "verified": end is not None, "has_logits": bool(lg)}
    if not lg:
        f["status"] = "no_logits"
        return f
    cross = next((i for i, v in enumerate(lg) if v > thr), None)
    if cross is not None:
        f["status"] = "crossed"
        f["cross_value"] = round(float(lg[cross]), 3)           # censored lower bound of the peak
    elif capped:
        f["status"] = "never_crossed"
        f["max"] = round(float(max(lg)), 3)                     # uncensored maximum, below thr
    elif thr > dec:
        f["status"] = "censored_by_stop"                        # stopped at the decoder threshold, before thr
    else:
        f["status"] = "ended_without_crossing"                  # inconsistent input: neither capped nor crossed
    if end is None:
        return f
    e = end * frame_rate
    if cross is not None:
        f["first_cross_rel"] = round(cross / frame_rate - end, 3)
        f["premature"] = cross / frame_rate < end - tolerance
    lo, hi = int(e), int(e + window * frame_rate) + 1
    seg = lg[lo:hi]
    if seg and not f.get("premature"):
        m = max(seg) - thr
        f["end_margin"] = round(float(m), 3)
        f["end_margin_censored"] = cross is not None and cross < hi    # the sequence stopped inside the window
    elif cross is not None and not f.get("premature"):
        # stopped within the tolerance before the verified end: the sequence ends before the window starts, but the
        # item crossed, so its margin is known to be >= 0 (a censored lower bound). Dropping it would remove a good
        # stop from the denominator and inflate the share below 0.
        f["end_margin"] = round(float(lg[cross]) - thr, 3)
        f["end_margin_censored"] = True
    return f


def analyze(items: list, thr: float = -1.0, frame_rate: float = FRAME_RATE, window: float = 1.0,
            tolerance: float = 0.1, bucket_edges: list | None = None, decoder_threshold: float | None = None,
            min_n: int = 10, warn_below: float = 0.1, warn_premature: float = 0.02) -> dict:
    """Per language / length bucket EOS diagnostics with censoring kept explicit (pure)."""
    edges = list(bucket_edges or [5, 10, 15, 20])
    groups = {"lang": defaultdict(list), "bucket": defaultdict(list)}
    for it in items:
        f = item_facts(it, thr, frame_rate, window, tolerance, decoder_threshold)
        length = it.get("length", it.get("speech_end"))
        groups["lang"][str(it.get("lang") or "?")].append(f)
        groups["bucket"][str(it["bucket"]) if it.get("bucket") is not None else bucket_of(length, edges)].append(f)
    out, fs = {}, []
    for d, per in groups.items():
        out[d] = {}
        for g in sorted(per, key=bucket_key if d == "bucket" else None):
            out[d][g] = s = summarize(per[g])
            if g == "?" or s["verified"] < min_n:
                continue
            if s["end_margin_below_0_share"] is not None and s["end_margin_below_0_share"] > warn_below:
                fs.append(Finding(f"eos.end_margin_below_threshold_{d}", WARNING,
                                  f"{d} {g}: on {s['end_margin_below_0']} of {s['end_margin_n']} verified items "
                                  f"({s['end_margin_below_0_share']}) the stop logit stays below {thr} for {window} s "
                                  "after the verified end",
                                  "these items run on after speech: check the group's caps and wasted seconds in a "
                                  "free-running gate; compare checkpoints on matched items", kind="statistical",
                                  group=f"{d}:{g}", value=s["end_margin_below_0_share"], threshold=warn_below))
            if s["premature_share"] is not None and s["premature_share"] > warn_premature:
                fs.append(Finding(f"eos.premature_{d}", WARNING,
                                  f"{d} {g}: {s['premature']} of {s['verified']} verified items cross {thr} more than "
                                  f"{tolerance} s before the verified end", "listen to them: a stop at an internal "
                                  "pause truncates speech", kind="statistical", group=f"{d}:{g}",
                                  value=s["premature_share"], threshold=warn_premature))
    trend = _trend([out["bucket"][g] for g in out["bucket"] if g != "?" and out["bucket"][g]["verified"] >= min_n])
    if trend:
        fs.append(hypothesis("eos.length_dependent_margin",
                             "the share of verified items whose stop logit stays below the threshold after the end "
                             "rises with length; consistent with under-supervised long targets, with label timing "
                             "and with free-running drift, which these numbers do not separate",
                             "separate them with a matched experiment (for example restored EOS positives on long "
                             "targets, or a reader / trajectory swap)"))
    ov = summarize([item_facts(it, thr, frame_rate, window, tolerance, decoder_threshold) for it in items])
    if ov["no_logits"]:
        fs.append(Finding("eos.no_logits", WARNING,
                          f"{ov['no_logits']} of {ov['attempted']} attempted items have no stop logits (failed or "
                          "empty generation); the shares above are over items with logits. Counting them as "
                          f"premature, the premature share is at most {ov['premature_share_upper']}",
                          "find why these items produced no output and keep them in every rate (stit universe)",
                          kind="statistical", value=ov["no_logits"]))
    if ov["ended_without_crossing"]:
        fs.append(Finding("eos.inconsistent_items", WARNING,
                          f"{ov['ended_without_crossing']} items neither crossed the threshold nor are marked capped "
                          "(at the decoder's own threshold)", "check the 'capped' flags and that the logits are the "
                          "ones the decoder thresholded, up to its stop", kind="statistical",
                          value=ov["ended_without_crossing"]))
    n = len(items)
    return {"tool": "stit", "version": __version__, "kind": "eos_margin", "threshold": thr,
            "decoder_threshold": thr if decoder_threshold is None else decoder_threshold, "window": window,
            "tolerance": tolerance, "frame_rate": frame_rate, "bucket_edges": edges, "attempted": n,
            "overall": ov,
            "by": out, "findings": [f.to_dict() for f in fs], "verdict": overall(fs)}


def quantiles(xs: list) -> dict:
    """n, p10, p50, p90 (no mean: several of these quantities are censored, and a mean would mix the bounds) (pure)."""
    return {"n": len(xs), **({f"p{p}": q(xs, p) for p in (10, 50, 90)} if xs else {})}


def _trend(rows: list) -> bool:
    v = [r["end_margin_below_0_share"] for r in rows if r["end_margin_below_0_share"] is not None]
    return len(v) >= 3 and all(b >= a for a, b in zip(v, v[1:])) and v[-1] - v[0] >= 0.1


def summarize(fs: list) -> dict:
    """Counts, shares and censoring-aware quantiles of a list of item facts (pure)."""
    st = defaultdict(int)
    for f in fs:
        st[f["status"]] += 1
    ver = [f for f in fs if f["verified"] and f["has_logits"]]
    em = [f["end_margin"] for f in ver if "end_margin" in f]
    prem = sum(1 for f in ver if f.get("premature"))
    rel = [f["first_cross_rel"] for f in ver if "first_cross_rel" in f and not f.get("premature")]
    return {"attempted": len(fs), "no_logits": st["no_logits"], "capped": sum(1 for f in fs if f["capped"]),
            "crossed": st["crossed"], "never_crossed": st["never_crossed"],
            "censored_by_stop": st["censored_by_stop"], "ended_without_crossing": st["ended_without_crossing"],
            "unverified": sum(1 for f in fs if f["has_logits"] and not f["verified"]),
            "verified": len(ver), "premature": prem, "premature_share": round(prem / len(ver), 4) if ver else None,
            "premature_share_upper": round((prem + st["no_logits"]) / (len(ver) + st["no_logits"]), 4)
            if ver or st["no_logits"] else None,
            "end_margin_n": len(em),
            "end_margin_below_0": sum(1 for m in em if m < 0),
            "end_margin_below_0_share": round(sum(1 for m in em if m < 0) / len(em), 4) if em else None,
            "end_margin_censored": sum(1 for f in ver if f.get("end_margin_censored")),
            "end_margin_q": quantiles(em),              # includes censored lower bounds: see end_margin_censored
            "first_cross_rel_q": quantiles(rel),
            "stopped_cross_value_q": quantiles([f["cross_value"] for f in fs if "cross_value" in f]),
            "capped_max_q": quantiles([f["max"] for f in fs if "max" in f])}


def load(path: str) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def text_lines(rep: dict, table) -> list:
    L = [f"threshold {rep['threshold']} (decoder {rep['decoder_threshold']}), window {rep['window']} s, "
         f"{rep['attempted']} attempted items. stopped_cross_p50 is a censored lower bound; capped_max_p50 is not: "
         "never compare them as equals."]
    for d in ("lang", "bucket"):
        rows = [{d: g, "n": s["attempted"], "no_logits": s["no_logits"], "capped": s["capped"],
                 "verified": s["verified"], "premature": s["premature"],
                 "margin<0": s["end_margin_below_0_share"], "margin_p50": s["end_margin_q"].get("p50"),
                 "cross_rel_p50": s["first_cross_rel_q"].get("p50"),
                 "stopped_cross_p50": s["stopped_cross_value_q"].get("p50"),
                 "capped_max_p50": s["capped_max_q"].get("p50")} for g, s in rep["by"][d].items()]
        L.append(f"By {d}" + (" (seconds)" if d == "bucket" else "") + ":")
        L += table(rows, [d, "n", "no_logits", "capped", "verified", "premature", "margin<0", "margin_p50",
                          "cross_rel_p50", "stopped_cross_p50", "capped_max_p50"])
    return L
