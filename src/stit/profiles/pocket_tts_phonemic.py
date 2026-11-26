"""Training contract of Pocket TTS fine-tuning on phonemic (IPA) text, as run by the official Kyutai trainer and its
Africa TTS fork (``training/dataloader/loader.py``; identical in the revisions we read, see docs/PROVENANCE.md).
Sources: https://github.com/kyutai-labs/pocket-tts (``training/``), https://github.com/AfriSpeech/africa-tts.

Trainer requirements (VERIFIED by reading the upstream loader; violations are FAIL):
  R1  every row needs word alignments: the loader raises on a row without ``words`` (and the batch loop skips it);
  R2  the original audio is needed even with precomputed latents: the stitch window after the prompt cut is read
      from the audio, so a row with latents and no audio is skipped silently;
  R3  the validation manifest is read in audio mode: precomputed latents there are refused.
Target construction (VERIFIED, re-implemented below and used for the measurements):
  - prompt cut: the midpoint between two aligned words with at least MIN_CUT_SEC = 1.0 s of audio on both sides;
    eligible cuts are those whose preceding word ends inside the 5 s voice-prompt cap (else the earliest cut);
    one is drawn uniformly (``random.Random(seed).choice``); no valid cut = the row trains with a prompt window of
    the same clip and the full transcript;
  - the target ends at the last aligned spoken word + TRAIL_SEC = 0.2 s; punctuation-only trailing tokens are
    skipped; an unaligned last word, or a last word not after the cut, keeps the file end; at most 30 s.
Measured risks (statistical, WARNING / HOLD; thresholds are policy derived from our measured distributions, see
docs/failure-modes.md; they flag VULNERABLE data, they do not predict that a given checkpoint fails):
  - trailing non-speech kept in the EOS target (target end - energy speech end): share of rows with > 1 s;
  - aligner late-end bias (aligned last word end - energy speech end, median);
  - rows whose target keeps the file end; rows with no valid cut (same-clip prompt: prompt-copy risk);
  - per-language exposure (line share) against the intended shares, when given.
Internal pauses are reported as information only; only the trained target's trailing region is interpreted.
Risk detection is not model repair (MEASURED): in a matched +1000-step recovery run, training on corrected EOS
targets did not reduce the free-running cap rate (docs/failure-modes.md section 6). A HOLD here asks a person to
decide; a PASS says nothing about how a trained model will stop. That the data causes the failure in our models
stays a HYPOTHESIS.
Latents (when rows list ``latents_file``): the safetensors header must hold ``latents`` with shape [frames, dim] and
frames = duration x 12.5 (the Mimi frame rate) within 1.5 frames; missing, unreadable or mismatched files are FAIL.
The EOS target correction proposal (``stit eos-fix``) lives in ``stit.profiles.pocket_eos_fix``.
"""
from __future__ import annotations

import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .. import __version__
from .. import manifest as mf
from ..alignment import last_spoken_end
from ..audio import read_window
from ..cache import Cache
from ..integrity import measure_rows, row_findings, summary_counts
from ..verdict import FAIL, HOLD, INFO, PASS, WARNING, Finding, overall, threshold_level
from ._base import Profile

MIN_CUT_SEC = 1.0
TRAIL_SEC = 0.2
MAX_PROMPT_SEC = 5.0
MAX_DURATION_SEC = 30.0
LATENTS_FRAME_RATE = 12.5  # Mimi latents per second
LATENTS_KEY = "latents"
EXTRA_SEC = 1.0            # audio measured after the target end (what a generation that misses EOS goes on to make)
FRAME_SEC = 0.02
FLOOR_DB = 35.0            # relative to the loudest frame of the measured window [cut, target end + EXTRA_SEC]

THRESHOLDS = {             # metric: (warn, hold); higher is worse
    "trail_gt_1.0": (0.05, 0.20),
    "aligned_end_minus_energy_end_p50": (0.15, 0.30),
    "keeps_file_end": (0.005, 0.02),
    "no_cut": (0.02, 0.10),
    "aligned_end_early_gt_0.2": (0.10, None),
}


class UnalignedEntry(ValueError):
    pass


def choose_cut(words: list | None, duration: float, rng: random.Random, max_prompt_sec: float = MAX_PROMPT_SEC,
               min_cut_sec: float = MIN_CUT_SEC):
    """(cut seconds, index of the first target word) or None; raises UnalignedEntry without words.
    Re-implementation of the upstream loader's ``_choose_cut`` (same candidates, same order, one ``rng.choice``
    per row with candidates, so the same seed gives the same cuts)."""
    if not words:
        raise UnalignedEntry("no word alignments")
    cuts = []
    for i in range(1, len(words)):
        prev, cur = words[i - 1], words[i]
        if prev.get("end") is None or cur.get("start") is None:
            continue
        cut = 0.5 * (prev["end"] + cur["start"])
        if cut >= min_cut_sec and duration - cut >= min_cut_sec:
            cuts.append((cut, i))
    if cuts:
        window = max_prompt_sec if max_prompt_sec > 0 else float("inf")
        eligible = [(c, i) for c, i in cuts if words[i - 1].get("end") is not None and words[i - 1]["end"] < window]
        cuts = eligible or cuts[:1]
    if not cuts:
        return None
    return rng.choice(cuts)


def last_word_end(words: list | None):
    return last_spoken_end(words)


def target_of(words: list | None, duration: float, rng: random.Random) -> dict:
    """The trained target of one row: cut, end, and which fallbacks applied (raises UnalignedEntry)."""
    ch = choose_cut(words, duration, rng)
    cut = ch[0] if ch else 0.0
    last = last_word_end(words)
    keeps = not (last is not None and last > cut)
    end = duration if keeps else min(duration, last + TRAIL_SEC)
    end = min(end, cut + MAX_DURATION_SEC)
    return {"has_cut": ch is not None, "cut": cut, "end": end, "keeps_file_end": keeps,
            "last_end": (last - cut) if last is not None else None, "prompt_sec": min(cut, MAX_PROMPT_SEC)}


def measure_target(args) -> dict:
    """Energy facts of one row's trained target (reads [start + cut, start + min(duration, end + 1 s)))."""
    path, start, duration, t = args
    try:
        x, sr = read_window(path, start + t["cut"], start + min(duration, t["end"] + EXTRA_SEC))
    except Exception as e:  # noqa: BLE001 - counted, never skipped silently
        return {"unreadable": True, "error": f"{type(e).__name__}: {e}"[:200]}
    n = int(FRAME_SEC * sr)
    k = len(x) // n
    if k < 5:
        return {"too_short": True}
    e = np.sqrt(np.mean(x[:k * n].reshape(k, n) ** 2, axis=1) + 1e-12)
    loud = 20 * np.log10(e / e.max()) > -FLOOR_DB
    tgt = t["end"] - t["cut"]
    idx = np.flatnonzero(loud[: int(tgt / FRAME_SEC)])
    sp_end = float(idx[-1] + 1) * FRAME_SEC if len(idx) else 0.0
    after = loud[int(tgt / FRAME_SEC):]
    gaps = np.diff(idx) * FRAME_SEC if len(idx) > 1 else np.array([])
    return {"trail_kept": round(tgt - sp_end, 3), "target_sec": round(tgt, 2),
            "speech_after_end": bool(after[:25].any()),
            "max_internal_pause": round(float(gaps.max()), 2) if len(gaps) else 0.0,
            "last_word_to_energy_end": round(sp_end - t["last_end"], 3) if t["last_end"] is not None else None}


def aggregate(R: list, unreadable: int) -> dict:
    """Per-language summary with the reference tool's keys and rounding (pure)."""
    if not R:
        return {"n": 0, "unreadable": unreadable}
    def q(xs, p):
        return round(float(np.percentile(xs, p)), 3) if xs else None
    tk = [x["trail_kept"] for x in R]
    lw = [x["last_word_to_energy_end"] for x in R if x["last_word_to_energy_end"] is not None]
    n = len(R)
    return {"n": n, "unreadable": unreadable, "trail_kept_p50": q(tk, 50), "trail_kept_p90": q(tk, 90),
            "trail_gt_0.5": round(sum(x > 0.5 for x in tk) / n, 3),
            "trail_gt_1.0": round(sum(x > 1.0 for x in tk) / n, 3),
            "keeps_file_end": round(sum(x["keeps_file_end"] for x in R) / n, 3),
            "no_cut": round(sum(not x["has_cut"] for x in R) / n, 3),
            "speech_within_0.5s_after_end": round(sum(x["speech_after_end"] for x in R) / n, 3),
            "aligned_end_minus_energy_end_p50": q([-v for v in lw], 50),
            "aligned_end_early_gt_0.2": round(sum(v > 0.2 for v in lw) / len(lw), 3) if lw else None,
            "internal_pause_gt_1s": round(sum(x["max_internal_pause"] > 1.0 for x in R) / n, 3),
            "target_sec_p50": q([x["target_sec"] for x in R], 50),
            "prompt_sec_p50": q([x["prompt_sec"] for x in R], 50)}


def findings_for(lang: str, s: dict) -> list:
    """Statistical findings of one language summary against THRESHOLDS (pure)."""
    out = []
    msgs = {
        "trail_gt_1.0": ("{v:.1%} of targets keep more than 1 s of non-speech before EOS (estimate)",
                         "the EOS target asks for silence (a documented risk: upstream reports it teaches the model "
                         "to emit silence instead of EOS): a person decides; re-align the last word or review a "
                         "stit eos-fix proposal. Correcting it has not been shown to repair a trained model "
                         "(MEASURED, failure-modes §6); gate the model on free-running evaluations"),
        "aligned_end_minus_energy_end_p50": ("the last aligned word ends {v:+.2f} s after the energy speech end "
                                             "(median, estimate): aligner late-end bias",
                                             "re-align with a better aligner for this corpus or trim by energy"),
        "keeps_file_end": ("{v:.1%} of targets keep the file end (no aligned last word after the cut)",
                           "align the last word (numbers, foreign words are often left unaligned)"),
        "no_cut": ("{v:.1%} of rows have no valid prompt cut (>= 1 s on both sides): they train with a prompt "
                   "from the same clip and the full transcript", "prompt-copy risk; drop, merge or down-weight "
                   "short rows"),
        "aligned_end_early_gt_0.2": ("{v:.1%} of rows have energy more than 0.2 s after the aligned last word",
                                     "the trim may cut the last word; check by listening"),
    }
    for m, (warn, hold) in THRESHOLDS.items():
        v = s.get(m)
        lv = threshold_level(v, warn, hold)
        if lv == PASS or v is None:
            continue
        text, act = msgs[m]
        out.append(Finding(f"pocket.{m}", lv, f"{lang}: " + text.format(v=v), act, kind="statistical", group=lang,
                           value=v, threshold={"warn": warn, "hold": hold}))
    ip = s.get("internal_pause_gt_1s")
    if ip:
        out.append(Finding("pocket.internal_pauses", INFO, f"{lang}: {ip:.1%} of targets hold an internal pause "
                           "> 1 s (estimate)", "information only: internal pauses are legitimate", kind="info",
                           group=lang, value=ip))
    return out


def collect(rows: list, per_lang=None, langs=None, seed: int = 0) -> tuple:
    """(chosen [(row, target)], unaligned Counter): the rows the profile measures, with their trained targets.
    Sequential on purpose: the prompt-cut RNG is consumed in manifest order, as by the trainer."""
    rng = random.Random(seed)
    count: Counter = Counter()
    chosen, unaligned = [], Counter()
    for r in rows:
        if langs and r.lang not in langs:
            continue
        if per_lang is not None and count[r.lang] >= per_lang:
            continue
        try:
            t = target_of(r.words, r.duration, rng)
        except UnalignedEntry:
            unaligned[r.lang] += 1
            continue
        count[r.lang] += 1
        chosen.append((r, t))
    return chosen, unaligned


def measure_targets(chosen: list, workers: int = 1) -> list:
    """measure_target for every chosen (row, target), in a process pool when workers > 1 (order preserved)."""
    jobs = [(r.audio, r.start, r.duration, t) for r, t in chosen]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            return list(ex.map(measure_target, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
    return [measure_target(j) for j in jobs]


class PocketTTSPhonemic(Profile):
    name = "pocket_tts_phonemic"
    version = "3"
    description = "Pocket TTS fine-tuning on IPA text (official Kyutai trainer / Africa TTS fork)"
    requirements = [
        "R1 word alignments required (upstream loader raises on rows without words)",
        "R2 original audio required even with precomputed latents (stitch window re-read after the prompt cut)",
        "R3 validation manifest in audio mode (no latents_file)",
        "target = last aligned spoken word + 0.2 s (TRAIL_SEC); punctuation-only trailing tokens skipped; "
        "unaligned last word -> file end",
        "prompt cut at a word boundary with >= 1.0 s (MIN_CUT_SEC) on both sides; voice prompt capped at 5 s",
        "latents: safetensors 'latents' [frames, dim], frames = duration x 12.5 within 1.5 frames",
        "EOS positive = frame n of a row inside a mask of the batch's padded length T: the longest row of each batch "
        "(and every row tied with it) gets none; a max_duration crop must get none (`stit eos-positives`)",
    ]

    def validate(self, manifest, valid=None, rule=None, per_lang=None, langs=None, seed=0, workers=1,
                 expect_shares=None, limit=None, cache=None, **_) -> dict:
        t0 = time.time()
        rule = rule or mf.GroupRule()
        rows, schema = mf.load(manifest, rule, limit)
        findings = list(schema) + mf.duplicates(rows)
        chosen, unaligned = collect(rows, per_lang, langs, seed)
        ch = Cache(cache)
        facts = measure_rows(mf.unique([r for r, _ in chosen]), analyze=False, workers=workers, cache=ch,
                             latents_rate=LATENTS_FRAME_RATE, latents_key=LATENTS_KEY)
        ch.save()
        findings += row_findings(facts, require_alignment=True)
        for lg, k in sorted(unaligned.items()):
            findings.append(Finding("pocket.unaligned_rows", FAIL, f"{lg}: {k} rows without word alignment",
                                    "the trainer refuses them (they are skipped): align them or drop them",
                                    group=lg, value=k))
        res = measure_targets(chosen, workers)
        per = defaultdict(list)
        unread = Counter()
        short = Counter()
        for (r, t), m in zip(chosen, res):
            if m.get("unreadable"):
                unread[r.lang] += 1
                continue
            if m.get("too_short"):
                short[r.lang] += 1
                continue
            per[r.lang].append({**m, "keeps_file_end": t["keeps_file_end"], "has_cut": t["has_cut"],
                                "prompt_sec": t["prompt_sec"]})
        langs_all = sorted(set(per) | set(unread) | set(unaligned) | set(short))
        summary = {lg: {**aggregate(per.get(lg, []), unread.get(lg, 0)), "too_short_to_measure": short.get(lg, 0)}
                   for lg in langs_all}
        for lg, s in summary.items():
            findings += findings_for(lg, s)
            if s["n"] == 0:
                findings.append(Finding("pocket.language_untrainable", FAIL,
                                        f"{lg}: no checked row of this language can be loaded "
                                        f"({s['unreadable']} unreadable, {unaligned.get(lg, 0)} unaligned)",
                                        "the trainer would skip the whole language while the loss looks normal",
                                        group=lg))
        # exposure: line share per language in the whole manifest (repeats are the trainer's sampling weights)
        lines = Counter(r.lang for r in rows)
        tot = sum(lines.values()) or 1
        expo = {lg: round(k / tot, 4) for lg, k in sorted(lines.items())}
        if expect_shares:
            for lg, want in sorted(expect_shares.items()):
                got = expo.get(lg, 0.0)
                if got == 0:
                    findings.append(Finding("pocket.exposure_missing", FAIL, f"{lg}: expected share {want:.3f}, "
                                            "no line in the manifest", "rebuild the mix", group=lg, value=0.0,
                                            threshold=want))
                elif got < 0.5 * want:
                    findings.append(Finding("pocket.exposure_low", HOLD, f"{lg}: line share {got:.4f} < half the "
                                            f"intended {want:.4f}", "check the mix weights", kind="statistical",
                                            group=lg, value=got, threshold=want))
                elif abs(got - want) > 0.25 * want:
                    findings.append(Finding("pocket.exposure_off", WARNING, f"{lg}: line share {got:.4f} vs intended "
                                            f"{want:.4f}", "check the mix weights", kind="statistical", group=lg,
                                            value=got, threshold=want))
            for lg in expo:
                if lg not in expect_shares:
                    findings.append(Finding("pocket.exposure_unexpected", WARNING, f"{lg}: in the manifest "
                                            f"({expo[lg]:.4f}) but not in the intended shares", "check the mix",
                                            kind="statistical", group=lg, value=expo[lg]))
        rep = {"tool": "stit", "version": __version__, "kind": "validate", "profile": self.name,
               "profile_version": self.version,
               "requirements": self.requirements, "manifest": manifest, "lines": len(rows), "seed": seed,
               "sampling": f"first {per_lang} aligned lines per language, manifest order" if per_lang else
                           "every line", "thresholds": {k: {"warn": w, "hold": h} for k, (w, h) in THRESHOLDS.items()},
               "measurement": {"frame_sec": FRAME_SEC, "floor_db_below_window_peak": FLOOR_DB,
                               "window": "[cut, min(duration, target end + 1 s)) of the utterance",
                               "note": "energy estimates, not listening checks"},
               "integrity_counts": summary_counts(facts), "exposure_line_share": expo, "per_lang": summary}
        if valid:
            vrows, vschema = mf.load(valid, rule)
            vfacts = measure_rows(mf.unique(vrows), analyze=False, workers=workers)
            vf = list(vschema) + row_findings(vfacts)
            lat = [r for r in vrows if r.latents_file]
            if lat:
                vf.append(Finding("pocket.valid_latents", FAIL, f"{len(lat)} validation rows carry latents_file",
                                  "the trainer validates in audio mode and refuses precomputed latents",
                                  value=len(lat), examples=[r.path for r in lat[:3]]))
            for f in vf:
                f.group = "valid"
            findings += vf + mf.overlap(rows, vrows)
            rep["valid"] = {"manifest": valid, "lines": len(vrows), "counts": summary_counts(vfacts)}
        if per_lang is not None or limit is not None:
            findings.append(Finding("coverage.sampled", WARNING,
                                    f"integrity checked on {len(facts)} sampled utterances of {len(mf.unique(rows))}",
                                    "integrity of the other rows is NOT VERIFIED: run without --per-lang/--limit "
                                    "before training", kind="statistical"))
        rep["findings"] = [f.to_dict() for f in findings]
        rep["verdict"] = overall(findings)
        rep["seconds"] = round(time.time() - t0, 2)
        rep["cache"] = {"hits": ch.hits, "misses": ch.misses} if cache else None
        return rep
