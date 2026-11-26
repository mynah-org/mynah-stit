"""EOS target correction PROPOSAL for Pocket TTS training manifests (read-only: it never modifies a manifest).

The trainer ends every target at the last aligned spoken word's end + 0.2 s. Where the aligner ends that word late,
the target keeps non-speech that the single EOS positive has to wait for (docs/failure-modes.md section 6). For each
unique row (first occurrence of each ``path``) this module estimates where speech really stops, as conservatively
as an energy measure allows, and proposes a new end for the last spoken word only when it is clearly earlier:

  est      = end of the last 10 ms frame within ``floor_db`` (50 dB) of the row's loudest frame, searched from the
             last spoken word's start to min(duration, old end + 1 s);
  new_end  = est + ``safety`` (0.25 s), never before the last word's start + 0.1 s;
  modify   only if old_end - new_end >= ``min_shift`` (0.2 s), and only if the audio removed from the target,
           [new_end, old_end), stays ``word_margin_db`` (30 dB) below the last word's own loudest frame (this
           protects weak final consonants, fricatives and aspiration that are quiet for the row but not for the word).

Rows whose last spoken word has no times are skipped (``last_word_unaligned``): the trainer keeps their file end.
The levels are per 10 ms frame, in dB relative to the row's loudest frame, rounded to 0.1 dB, over the utterance
window [start, start + duration). The decision rule is the same as the source project's ``eos_target_fix.py plan``
(same copyright holder, MIT; see docs/PROVENANCE.md) and the tests reproduce its fixtures.

MEASURED limit: applying such a correction (v2 parameters, 12 % of the manifest lines) in a matched +1000-step
recovery run did NOT reduce the free-running no-EOS cap rate of the trained model; checkpoint-to-checkpoint
variance dominated (docs/failure-modes.md section 6). The proposal removes a documented dataset risk; it has not
been shown to repair a model.

Energy is an ESTIMATE, not ground truth: every input of the decision is recorded per row, and the proposed ends must
be checked (ASR and listening, for example with ``stit export-worst``) before anyone applies them with their own tool.
"""
from __future__ import annotations

import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import __version__
from .. import manifest as mf
from ..alignment import is_spoken
from ..audio import read_window
from ..verdict import FAIL, INFO, WARNING, Finding, overall

FRAME = 0.01
# Defaults, parameter set v2 (validated): floor 50 dB, safety 0.25 s. The first set (v1: 45 dB, 0.15 s) was
# superseded after an ASR truncation check of old / new end pairs found a few plausible real word-end cuts; with v2,
# a 336-pair ASR check shows end losses at noise level (7 rows lose the end with the new end vs 11 with the old one).
PARAMS = {"floor_db": 50.0, "safety": 0.25, "min_shift": 0.2, "word_margin_db": 30.0}
PARAMS_V1_SUPERSEDED = {"floor_db": 45.0, "safety": 0.15, "min_shift": 0.2, "word_margin_db": 30.0}
PARAMS_VERSION = "eos_fix/2"
FRICATIVE_END = set("szʃʒfvθðxχçhɦʂʐɕʑ")
STOP_END = set("ptkbdgqʔc")
WARN_SHARE = 0.05     # a language with at least this share of rows to correct gets a WARNING


def last_spoken(words: list | None):
    """(index, word) of the last spoken word, or (None, None) when it has no start or end (pure)."""
    sp = [(i, w) for i, w in enumerate(words or []) if is_spoken(w.get("word"))]
    if not sp or sp[-1][1].get("end") is None or sp[-1][1].get("start") is None:
        return None, None
    return sp[-1]


def end_class(word: str) -> str:
    """Final sound class of an IPA word: fricative / aspirated / stop / other (pure; for listening checks)."""
    w = word.rstrip("ːˈˌ.")
    if w.endswith("ʰ"):
        return "aspirated"
    ch = w[-1:] if w else ""
    return "fricative" if ch in FRICATIVE_END else "stop" if ch in STOP_END else "other"


def decide(db_row: list, w_start: float, old_end: float, duration: float, floor_db: float = 50.0,
           safety: float = 0.25, min_shift: float = 0.2, word_margin_db: float = 30.0) -> dict:
    """Decision for one row (pure). ``db_row``: per-10 ms-frame level in dB re. the row's loudest frame (0 = peak)."""
    n = len(db_row)
    lo = max(0, int(w_start / FRAME))
    hi = min(n, int(min(duration, old_end + 1.0) / FRAME))
    loud = [i for i in range(lo, hi) if db_row[i] > -floor_db]
    if not loud:
        return {"modify": False, "reason": "no_speech_found"}
    est = (loud[-1] + 1) * FRAME
    new_end = max(est + safety, w_start + 0.1)
    out = {"est": round(est, 3), "new_end": round(new_end, 3), "old_end": old_end}
    if old_end - new_end < min_shift:
        return {**out, "modify": False, "reason": "aligned_end_ok"}
    word_peak = max(db_row[lo:max(lo + 1, min(n, int(old_end / FRAME)))])
    removed = db_row[int(new_end / FRAME):min(n, int(old_end / FRAME))]
    if len(removed) and max(removed) > word_peak - word_margin_db:
        return {**out, "modify": False, "reason": "removed_part_not_quiet"}
    return {**out, "modify": True, "reason": "late_aligned_end", "shift": round(old_end - new_end, 3)}


def levels(args) -> tuple:
    """(per-10 ms dB list rounded to 0.1, error) of the utterance window of one row."""
    path, start, duration = args
    try:
        x, sr = read_window(path, start, start + duration)
    except Exception as e:  # noqa: BLE001 - recorded per row
        return None, str(e)[:120]
    n = max(1, int(FRAME * sr))
    k = len(x) // n
    if k < 5:
        return None, "too_short"
    e = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    return [round(float(v), 1) for v in 20 * np.log10(e / e.max())], None


def summarize(rows: dict) -> dict:
    """Per-language counts of each reason, modified share, shift p50 / p90 and end classes (pure)."""
    by = defaultdict(list)
    for r in rows.values():
        by[r["lang"]].append(r)
    out = {}
    for lg, R in sorted(by.items()):
        n = len(R)
        mod = [r for r in R if r["modify"]]
        sh = sorted(r["shift"] for r in mod)
        out[lg] = {"rows": n, **dict(sorted(Counter(r["reason"] for r in R).items())),
                   "modified_share": round(len(mod) / n, 4) if n else 0,
                   "shift_p50": sh[len(sh) // 2] if sh else None, "shift_p90": sh[int(len(sh) * .9)] if sh else None,
                   "by_end_class": dict(sorted(Counter(r["end_class"] for r in mod).items()))}
    return out


def propose(manifest: str, rule=None, limit: int | None = None, workers: int = 1, floor_db: float = 50.0,
            safety: float = 0.25, min_shift: float = 0.2, word_margin_db: float = 30.0) -> dict:
    """The correction proposal report of a manifest (reads audio, writes nothing)."""
    t0 = time.time()
    rows, schema = mf.load(manifest, rule or mf.GroupRule(), limit)
    first: dict = {}
    for r in rows:
        first.setdefault(r.path, r)
    todo, out = [], {}
    for p, r in first.items():
        i, w = last_spoken(r.words)
        if w is None:
            out[p] = {"lang": r.lang, "line": r.line, "modify": False, "reason": "last_word_unaligned"}
        else:
            todo.append((p, r, i, w))
    jobs = [(r.audio, r.start, r.duration) for _, r, _, _ in todo]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(levels, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
    else:
        res = [levels(j) for j in jobs]
    for (p, r, i, w), (db, err) in zip(todo, res):
        if db is None:
            out[p] = {"lang": r.lang, "line": r.line, "modify": False, "reason": "unreadable", "error": err}
            continue
        d = decide(db, float(w["start"]), float(w["end"]), r.duration, floor_db, safety, min_shift, word_margin_db)
        d.update(lang=r.lang, line=r.line, start=r.start, word_index=i, word=w["word"], end_class=end_class(w["word"]))
        out[p] = d
    summ = summarize(out)
    findings = list(schema)
    for lg, s in summ.items():
        if s.get("unreadable"):
            findings.append(Finding("eos_fix.unreadable", FAIL, f"{lg}: {s['unreadable']} rows unreadable or too "
                                    "short to measure", "fix or drop them (stit validate lists them)", group=lg,
                                    value=s["unreadable"]))
        share = s["modified_share"]
        if not share:
            continue
        lv = WARNING if share >= WARN_SHARE else INFO
        findings.append(Finding("eos_fix.late_aligned_end", lv,
                                f"{lg}: {share:.1%} of {s['rows']} unique rows have a last-word end the energy puts "
                                f">= {min_shift} s earlier (shift p50 {s['shift_p50']} s, p90 {s['shift_p90']} s; "
                                "estimate)",
                                "listen to the worst rows (stit export-worst) and check by ASR before applying the "
                                "proposed ends with your own tool; stit never edits a manifest. Correcting the "
                                "targets has not been shown to repair a trained model (MEASURED, failure-modes §6)",
                                kind="statistical" if lv == WARNING else "info", group=lg, value=share,
                                threshold=WARN_SHARE))
    return {"tool": "stit", "version": __version__, "kind": "eos_fix", "manifest": manifest,
            "params": {"params_version": PARAMS_VERSION if {"floor_db": floor_db, "safety": safety,
                                                            "min_shift": min_shift,
                                                            "word_margin_db": word_margin_db} == PARAMS else "custom",
                       "floor_db": floor_db, "safety": safety, "min_shift": min_shift,
                       "word_margin_db": word_margin_db, "frame_sec": FRAME},
            "unique_rows": len(first), "lines": len(rows), "summary": summ, "rows": out,
            "note": "proposal only: energy estimates, nothing was modified",
            "findings": [f.to_dict() for f in findings], "verdict": overall(findings),
            "seconds": round(time.time() - t0, 2)}


def text_lines(rep: dict, table) -> list:
    rows = [{"lang": lg, "rows": s["rows"], "modified_share": s["modified_share"], "shift_p50": s["shift_p50"],
             "shift_p90": s["shift_p90"], "not_quiet": s.get("removed_part_not_quiet", 0),
             "unaligned": s.get("last_word_unaligned", 0)} for lg, s in rep["summary"].items()]
    return [f"proposal only (nothing modified); {rep['unique_rows']} unique rows; params {rep['params']}"] + \
        table(rows, ["lang", "rows", "modified_share", "shift_p50", "shift_p90", "not_quiet", "unaligned"])
