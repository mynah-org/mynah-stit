"""Pocket TTS training contract: which rows of a batch receive an EOS positive (pure Python, no torch).

The rule, VERIFIED in the upstream trainer (Kyutai pocket-tts ``training/``, ``dataloader/encode.py`` and
``modules/model.py``; byte-identical in the AfriSpeech africa-tts vendored copy):

- ``mask[b, t] = t < n_b`` over ``T`` = the padded length of the batch (``latents.shape[1]``, i.e. the longest
  target; ``n_b`` is clamped to ``T``);
- the EOS target is ``~mask`` with frame 0 forced to 0, and the EOS loss is taken over ``mask`` shifted right by one
  frame, i.e. over frames ``0 .. n_b``;
- so a row gets its single EOS positive (frame ``n_b``) only when ``1 <= n_b < T``. The longest row of every batch,
  and every row tied with it, gets **no EOS positive**: only negatives, its last frames included;
- a row cropped to ``max_duration_sec`` is an incomplete utterance and must get no positive. Upstream this holds
  because a cropped row is the longest of its batch; a positive on a cropped row (possible when ``T`` exceeds the
  cropped length, e.g. padded audio) would teach the model to stop mid-sentence.

Input: the target lengths of real batches as the loader produced them (a trainer-side hook, or a faithful loader
replay), one batch per line::

    {"frames": [120, 87, 120], "cropped": [false, false, true], "lang": ["sw", "en", "zu"], "T": 120}

``T`` is optional (default: the batch maximum); ``cropped`` is optional (default: none, or derived with
``max_frames``); ``lang`` / ``corpus`` are optional. A ``stit.telemetry/1`` event of kind ``batch`` with the same
``data`` is accepted too.

Row status:
- ``positive``            complete target, EOS positive present (as intended);
- ``missing_positive``    complete target, no positive (longest of its batch, or tied with it);
- ``cropped_no_positive`` cropped target, no positive (as intended);
- ``cropped_positive``    cropped target WITH a positive: a false end event (FAIL);
- ``empty``               ``n_b == 0``: no supervision at all.

What this measures is the trainer's contract on the batches given (MEASURED). That missing positives on long
targets under-train the end of long utterances is a HYPOTHESIS (independent review H2); only a matched training arm
with the positive restored can test it. Batches from a simulated sampler are an approximation of the real loader:
say so when you report them.
"""
from __future__ import annotations

import json
from collections import defaultdict

from .. import __version__
from ..supervision import bucket_key, bucket_of, funnel
from ..verdict import FAIL, HOLD, INFO, Finding, hypothesis, overall, threshold_level

FRAME_RATE = 12.5
STATUSES = ("positive", "missing_positive", "cropped_no_positive", "cropped_positive", "empty")
DEFAULT_EDGES = [50, 100, 150, 200, 250, 300]        # frames (4 s steps at 12.5 frames/s)


def row_status(frames: list, cropped: list | None = None, T: int | None = None) -> list:
    """EOS-positive status of every row of one batch under the upstream rule (pure)."""
    if not frames:
        return []
    T = max(frames) if T is None else int(T)
    if T < max(frames):
        raise ValueError(f"T={T} is shorter than the longest target {max(frames)}")
    cropped = cropped or [False] * len(frames)
    if len(cropped) != len(frames):
        raise ValueError("cropped and frames differ in length")
    out = []
    for n, c in zip(frames, cropped):
        n = min(int(n), T)
        has = 1 <= n < T
        if n == 0:
            out.append("empty")
        elif c:
            out.append("cropped_positive" if has else "cropped_no_positive")
        else:
            out.append("positive" if has else "missing_positive")
    return out


def parse_batch(d: dict, max_frames: int | None = None) -> dict:
    """Normalise one batch record (or a telemetry ``batch`` event) to {frames, cropped, lang, corpus, T} (pure)."""
    if d.get("kind") == "batch" and isinstance(d.get("data"), dict):
        d = d["data"]
    if "rows" in d:
        rows = d["rows"]
        d = {"frames": [r["frames"] for r in rows], "cropped": [bool(r.get("cropped")) for r in rows],
             "lang": [r.get("lang") for r in rows], "corpus": [r.get("corpus") for r in rows], "T": d.get("T")}
    fr = [int(x) for x in d["frames"]]
    n = len(fr)
    cr = d.get("cropped")
    if cr is None:
        cr = [max_frames is not None and x >= max_frames for x in fr]
    lang = d.get("lang") or [None] * n
    corpus = d.get("corpus") or [None] * n
    if not (len(cr) == len(lang) == len(corpus) == n):
        raise ValueError("frames, cropped, lang and corpus must have one entry per row")
    return {"frames": fr, "cropped": [bool(x) for x in cr], "lang": lang, "corpus": corpus, "T": d.get("T")}


def load_batches(path: str, max_frames: int | None = None) -> list:
    out = []
    with open(path, encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("schema", "").startswith("stit.telemetry") and d.get("kind") != "batch":
                continue
            try:
                out.append(parse_batch(d, max_frames))
            except (KeyError, TypeError, ValueError) as e:
                raise ValueError(f"{path}:{i}: {e}") from None
    return out


def analyze(batches: list, bucket_edges: list | None = None, frame_rate: float = FRAME_RATE, warn: float = 0.05,
            hold: float = 0.25, min_rows: int = 20) -> dict:
    """Per language / corpus / length bucket counts of EOS-positive statuses over parsed batches, with findings (pure).

    ``warn`` / ``hold``: share of COMPLETE rows of a group without a positive. Groups under ``min_rows`` complete
    rows are reported but not judged."""
    edges = list(bucket_edges or DEFAULT_EDGES)
    cnt = {d: defaultdict(lambda: dict.fromkeys(STATUSES, 0)) for d in ("lang", "corpus", "bucket")}
    total = dict.fromkeys(STATUSES, 0)
    records, examples = [], []
    single = tied = 0
    for bi, b in enumerate(batches):
        st = row_status(b["frames"], b["cropped"], b["T"])
        top = max(b["frames"]) if b["frames"] else 0
        single += len(b["frames"]) == 1
        tied += sum(1 for x in b["frames"] if x == top) > 1
        for ri, (s, n, lg, co) in enumerate(zip(st, b["frames"], b["lang"], b["corpus"])):
            key = {"lang": str(lg or "?"), "corpus": str(co or "?"), "bucket": bucket_of(n, edges)}
            total[s] += 1
            for d in cnt:
                cnt[d][key[d]][s] += 1
            if s == "cropped_positive" and len(examples) < 5:
                examples.append(f"batch {bi} row {ri}")
            base = {"lang": key["lang"], "corpus": key["corpus"], "bucket": key["bucket"], "seconds": n / frame_rate}
            if n > 0:
                records.append({"stage": "loss_masked", **base})
            if s in ("positive", "missing_positive"):
                records.append({"stage": "complete_target", **base})
            if s == "positive":
                records.append({"stage": "eos_positive", **base})
    fs = []
    if total["cropped_positive"]:
        fs.append(Finding("pocket.eos_positive_on_cropped", FAIL,
                          f"{total['cropped_positive']} cropped (incomplete) targets received an EOS positive",
                          "a positive on a cropped utterance trains a stop in mid-sentence: make the padded length "
                          "equal the cropped length, or mask the EOS term of cropped rows", examples=examples))
    complete = total["positive"] + total["missing_positive"]
    fs.append(Finding("pocket.eos_missing_positive_total", INFO,
                      f"{total['missing_positive']} of {complete} complete targets "
                      f"({_sh(total['missing_positive'], complete)}) "
                      f"have no EOS positive (longest of their batch or tied with it); {len(batches)} batches, "
                      f"{tied} with a tied maximum, {single} single-row", kind="info",
                      value=_sh(total["missing_positive"], complete)))
    groups = {}
    for d, per in cnt.items():
        groups[d] = {}
        for g in sorted(per, key=bucket_key if d == "bucket" else None):
            c = per[g]
            comp = c["positive"] + c["missing_positive"]
            share = _sh(c["missing_positive"], comp)
            groups[d][g] = {**c, "complete": comp, "missing_share": share}
            if d == "corpus" and g == "?" or comp < min_rows:
                continue
            lv = threshold_level(share, warn, hold)
            if lv in ("WARNING", "HOLD"):
                fs.append(Finding(f"pocket.eos_missing_positive_{d}", lv,
                                  f"{d} {g}: {c['missing_positive']} of {comp} complete targets ({share}) get no EOS "
                                  "positive", "these rows are trained only on 'continue': restore the positive (pad "
                                  "the EOS mask by one frame for complete rows only) or bucket batches so long rows "
                                  "are not always the longest; a person decides", kind="statistical",
                                  group=f"{d}:{g}", value=share, threshold=[warn, hold]))
    if any(f.check.startswith("pocket.eos_missing_positive_") and f.level in ("WARNING", HOLD) for f in fs):
        fs.append(hypothesis("pocket.eos_long_target_undersupervision",
                             "missing EOS positives concentrate in these groups; this may under-train the end of "
                             "long utterances (H2). These counts do not show that it causes free-running caps.",
                             "test with one matched training arm that restores the positive on complete rows only"))
    funnel_rep = funnel(records, stages=["loss_masked", "complete_target", "eos_positive"], bucket_edges=edges,
                        reference="complete_target", lost_level=HOLD, min_count=min_rows) if records else None
    findings = [f.to_dict() for f in fs]      # the funnel's own share findings would repeat these: table only
    return {"tool": "stit", "version": __version__, "kind": "eos_positives", "batches": len(batches),
            "rows": sum(total.values()), "totals": total, "tied_max_batches": tied, "single_row_batches": single,
            "bucket_edges_frames": edges, "frame_rate": frame_rate, "by": groups,
            "supervision": {k: funnel_rep[k] for k in ("stages", "order", "reference", "by")} if funnel_rep else None,
            "findings": findings, "verdict": overall(findings)}


def _sh(a: int, b: int):
    return round(a / b, 4) if b else None


def text_lines(rep: dict, table) -> list:
    L = [f"{rep['batches']} batches, {rep['rows']} rows: " + ", ".join(f"{k} {v}" for k, v in rep["totals"].items())]
    for d in ("lang", "bucket"):
        rows = [{d: g, **c} for g, c in rep["by"][d].items()]
        L.append(f"EOS positives by {d}" + (" (target frames)" if d == "bucket" else "") + ":")
        L += table(rows, [d, "complete", "positive", "missing_positive", "missing_share", "cropped_no_positive",
                          "cropped_positive", "empty"])
    if rep.get("supervision"):
        L.append("Effective EOS supervision (rows per stage):")
        L += table(rep["supervision"]["stages"], ["stage", "count", "seconds", "count_vs_prev"])
    return L
