"""During-training telemetry: a small JSONL schema, a reader, and the pure metric helpers a trainer-side script
needs to fill it. Nothing here hooks into any trainer; a training run (or a wrapper around it) appends events.

Schema ``stit.telemetry/1``, one JSON object per line:

    {"schema": "stit.telemetry/1", "step": 1200, "kind": "exposure",
     "data": {"by_lang": {"en": 512, "sw": 480}, "untagged": 0}}
        samples the training loop actually consumed since the previous exposure event (deltas; the reader sums).
        Count what the loop takes from the loader, not what the manifest holds: loaders can skip rows silently.

    {"schema": "stit.telemetry/1", "step": 1200, "kind": "eos_probe",
     "data": {"branch": "cfg", "group": "*", "n": 168, "auc_end_vs_pause": 0.94, "pr_auc_end": 0.41,
              "recall": {"-1.0": 0.93}, "fa_pause": {"-1.0": 0.05}}}
        teacher-forced end-of-speech probe on fixed validation rows (``roc_auc``, ``pr_auc``, ``recall_at`` below):
        how well the EOS logit separates the end frame from pause frames inside the utterance.

    {"schema": "stit.telemetry/1", "step": 1200, "kind": "metric",
     "data": {"name": "valid_loss", "value": 0.142, "group": "sw"}}

    {"schema": "stit.telemetry/1", "step": 1200, "kind": "batch",
     "data": {"frames": [120, 87, 120], "cropped": [false, false, true], "lang": ["sw", "en", "zu"], "T": 120}}
        the target lengths of one training batch as the loader built it (read by ``stit eos-positives`` and other
        model adapters to measure the supervision a batch really carried; ignored by this summary).

The reader checks exposure against the intended shares (a language never consumed: FAIL; below half its share:
HOLD; untagged samples: FAIL) and flags an EOS-probe AUC that fell more than ``auc_drop`` below its best (WARNING).
These are training-health signals; they do not certify the final model (that is the post-training gate's job).
The teacher-forced EOS probe in particular is a DIAGNOSTIC of the supervision, not a predictor: checkpoints that
never stopped in free-running generation had the same probe AUC and recall as checkpoints that stopped correctly
(docs/failure-modes.md section 7). A drop flags broken supervision; a good value proves nothing about generation.
"""
from __future__ import annotations

import bisect
import json
from collections import Counter, defaultdict

from . import __version__
from .verdict import FAIL, HOLD, WARNING, Finding, overall

SCHEMA = "stit.telemetry/1"
KINDS = ("exposure", "eos_probe", "metric", "batch")


def event(step: int, kind: str, data: dict) -> str:
    """One telemetry line (pure)."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}")
    return json.dumps({"schema": SCHEMA, "step": int(step), "kind": kind, "data": data})


def roc_auc(pos: list, neg: list):
    """P(score of a positive > score of a negative), ties count half; None without both classes (pure)."""
    if not pos or not neg:
        return None
    s = sorted(neg)
    tot = 0.0
    for p in pos:
        lo = bisect.bisect_left(s, p)
        hi = bisect.bisect_right(s, p)
        tot += lo + 0.5 * (hi - lo)
    return tot / (len(pos) * len(neg))


def pr_auc(pos: list, neg: list):
    """Average precision of the positives ranked by score (pure)."""
    if not pos:
        return None
    sc = sorted([(x, 1) for x in pos] + [(x, 0) for x in neg], key=lambda z: -z[0])
    tp = fp = 0
    ap = 0.0
    for _, y in sc:
        if y:
            tp += 1
            ap += tp / (tp + fp)
        else:
            fp += 1
    return ap / len(pos)


def recall_at(rows_near_end: list, threshold: float) -> float | None:
    """Share of rows whose logit exceeds ``threshold`` within the frames around the end (rows_near_end: a list of
    logit lists, e.g. the end frame and the next two) (pure)."""
    if not rows_near_end:
        return None
    return sum(1 for near in rows_near_end if near and max(near) > threshold) / len(rows_near_end)


def read(path: str) -> list:
    """Events of a telemetry file; lines with another schema or broken JSON are reported, not dropped silently."""
    ev, bad = [], []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                bad.append(i)
                continue
            if d.get("schema") != SCHEMA or d.get("kind") not in KINDS:
                bad.append(i)
                continue
            ev.append(d)
    return ev, bad


def summarize(events: list, expect_shares: dict | None = None, min_share_ratio: float = 0.5,
              auc_drop: float = 0.05, bad_lines: list | None = None) -> dict:
    """Aggregate telemetry events into a report with findings (pure)."""
    by = Counter()
    untagged = 0
    probes = defaultdict(list)
    metrics = defaultdict(list)
    last_step = None
    for e in sorted(events, key=lambda e: e["step"]):
        last_step = e["step"]
        d = e["data"]
        if e["kind"] == "exposure":
            by.update({k: int(v) for k, v in (d.get("by_lang") or {}).items()})
            untagged += int(d.get("untagged") or 0)
        elif e["kind"] == "batch":
            continue
        elif e["kind"] == "eos_probe":
            probes[f"{d.get('branch', 'cfg')}|{d.get('group', '*')}"].append({"step": e["step"], **d})
        else:
            metrics[f"{d.get('name')}|{d.get('group', '*')}"].append((e["step"], d.get("value")))
    tot = sum(by.values())
    fs = []
    if bad_lines:
        fs.append(Finding("telemetry.bad_lines", WARNING, f"{len(bad_lines)} lines are not {SCHEMA} events",
                          "fix the writer", kind="statistical", examples=bad_lines[:5]))
    if untagged:
        fs.append(Finding("telemetry.untagged", FAIL, f"{untagged} consumed samples carry no language",
                          "the counting hook is not tagging samples: exposure cannot be verified"))
    if expect_shares:
        for lg, want in sorted(expect_shares.items()):
            got = by.get(lg, 0) / tot if tot else 0.0
            if got == 0:
                fs.append(Finding("telemetry.never_consumed", FAIL, f"{lg}: intended share {want:.3f}, consumed 0",
                                  "stop and check the data path: the loader is skipping this language", group=lg))
            elif got < min_share_ratio * want:
                fs.append(Finding("telemetry.low_share", HOLD, f"{lg}: consumed share {got:.4f} < {min_share_ratio}"
                                  f" x intended {want:.4f}", "check for skipped rows and the mix weights",
                                  kind="statistical", group=lg, value=got, threshold=want))
        for lg in by:
            if lg not in expect_shares:
                fs.append(Finding("telemetry.unexpected_language", WARNING, f"{lg}: consumed but not intended",
                                  "check the mix", kind="statistical", group=lg))
    probe_out = {}
    for k, seq in probes.items():
        aucs = [(p["step"], p.get("auc_end_vs_pause")) for p in seq if p.get("auc_end_vs_pause") is not None]
        probe_out[k] = {"points": len(seq), "auc_end_vs_pause": aucs, "last": seq[-1]}
        if aucs:
            best = max(a for _, a in aucs)
            last = aucs[-1][1]
            if best - last > auc_drop:
                fs.append(Finding("telemetry.eos_probe_drop", WARNING,
                                  f"{k}: end-vs-pause AUC {last:.3f} at step {aucs[-1][0]}, best {best:.3f}",
                                  "end-of-speech discrimination is degrading: run the free-running EOS gate on the "
                                  "next milestone", kind="statistical", group=k, value=last, threshold=best))
    return {"tool": "stit", "version": __version__, "kind": "telemetry", "last_step": last_step,
            "exposure": {"by_lang": dict(sorted(by.items())), "total": tot, "untagged": untagged,
                         "share": {k: round(v / tot, 4) for k, v in sorted(by.items())} if tot else {}},
            "eos_probe": probe_out, "metrics": {k: v for k, v in metrics.items()},
            "findings": [f.to_dict() for f in fs], "verdict": overall(fs)}
