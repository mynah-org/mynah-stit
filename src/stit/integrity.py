"""Per-row asset integrity and measurements (read-only), and the hard-failure findings they produce.

The worst historical failure this catches: a training loader that reads the ORIGINAL audio even when precomputed
latents exist (for example to re-encode a short window after the voice-prompt cut), and skips unreadable rows
silently. Copying only the latents to a training host then trains without those rows (a whole language group in
the case that motivated this check) while the loss curve looks normal. Here a row whose latents exist but whose
audio does not is a hard FAIL, never a warning.
"""
from __future__ import annotations

import hashlib
import json
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict

from . import alignment, audio
from . import latents as lat_mod
from .cache import Cache, file_key
from .manifest import Row, merge_findings
from .verdict import FAIL, INFO, WARNING, Finding

DUR_TOL_SEC = 0.1     # declared vs real duration
DUR_TOL_REL = 0.01


def measure_row(row: dict, analyze: bool = True, floor_db: float = audio.FLOOR_DB, latents_rate: float | None = None,
                latents_key: str = "latents", latents_axis: int = 0) -> dict:
    """Facts of one row: existence, header, duration agreement, latents, alignment, and (``analyze``) level and
    silence estimates of the utterance window. With ``latents_rate`` (frames per second) the latents file's
    safetensors header is read and its frame count compared with the duration. Never raises; problems are facts."""
    f = {"line": row["line"], "path": row["path"], "lang": row["lang"], "corpus": row["corpus"],
         "duration": row["duration"]}
    lat = row.get("latents")
    f["latents_listed"] = bool(lat)
    if lat:
        f["latents_exists"] = os.path.exists(lat)
        if latents_rate and f["latents_exists"]:
            f["latents_check"] = lat_mod.check(lat, row["duration"], latents_rate, latents_key, latents_axis)
    f["audio_exists"] = os.path.exists(row["audio"])
    f.update({"align": alignment.check_words(row.get("words"), row["duration"])})
    if not f["audio_exists"]:
        return f
    try:
        h = audio.info(row["audio"])
    except Exception as e:  # noqa: BLE001 - an unreadable header is a fact
        f["readable"] = False
        f["error"] = f"{type(e).__name__}: {e}"[:200]
        return f
    f.update({"readable": True, "samplerate": h["samplerate"], "channels": h["channels"],
              "file_sec": round(h["seconds"], 4)})
    end = row["start"] + row["duration"]
    f["window_past_end_sec"] = round(max(0.0, end - h["seconds"]), 4)
    f["unused_tail_sec"] = round(max(0.0, h["seconds"] - end), 4) if row["start"] == 0 else None
    if analyze:
        try:
            a = audio.analyze(row["audio"], row["start"], row["duration"], floor_db=floor_db)
            f["audio"] = a
            last = f["align"].get("last_spoken_end")
            if last is not None and a.get("speech_end_est") is not None:
                f["align"]["late_end_bias_est"] = round(last - a["speech_end_est"], 3)
        except Exception as e:  # noqa: BLE001 - a decode error after a good header
            f["readable"] = False
            f["error"] = f"decode: {type(e).__name__}: {e}"[:200]
    return f


def _measure(args):
    return measure_row(*args)


def measure_rows(rows: list, analyze: bool = True, workers: int = 1, cache: Cache | None = None,
                 floor_db: float = audio.FLOOR_DB, latents_rate: float | None = None, latents_key: str = "latents",
                 latents_axis: int = 0) -> list:
    """measure_row for every row, in parallel processes when workers > 1, cached by (file, mtime, size, params).
    The latents file's own (mtime, size) is part of the key, so a rewritten latents file is checked again."""
    params = f"v2|{analyze}|{floor_db}|{latents_rate}|{latents_key}|{latents_axis}"
    todo, out = [], [None] * len(rows)
    for i, r in enumerate(rows):
        key = None
        if cache is not None and cache.path is not None:
            lkey = file_key(r.latents, "") if r.latents else "-"
            key = file_key(r.audio, f"{params}|{r.start}|{r.duration}|{hash_words(r.words)}|{r.latents}|{lkey}")
            hit = cache.get(key)
            if hit is not None:
                out[i] = {**hit, "line": r.line, "lang": r.lang, "corpus": r.corpus, "path": r.path}
                continue
        todo.append((i, key, asdict(r)))
    jobs = [(d, analyze, floor_db, latents_rate, latents_key, latents_axis) for _, _, d in todo]
    if workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            res = list(ex.map(_measure, jobs, chunksize=max(1, len(jobs) // (workers * 8))))
    else:
        res = [_measure(j) for j in jobs]
    for (i, key, _), facts in zip(todo, res):
        out[i] = facts
        if cache is not None and facts.get("readable"):
            cache.put(key, facts)
    return out


def hash_words(words) -> str:
    """Stable digest of an alignment (str hash() is salted per process, so it cannot key a cache)."""
    if not words:
        return "0"
    raw = json.dumps([(str(w.get("word")), w.get("start"), w.get("end")) for w in words])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def row_findings(facts: list, require_alignment: bool = False, expect_sr: set | None = None,
                 dur_tol: float = DUR_TOL_SEC) -> list:
    """Hard integrity findings (FAIL) and per-row warnings from measured facts; merged per check (pure)."""
    fs = []
    for f in facts:
        loc = f"line {f['line']}: {f['path']}"
        if f.get("latents_listed") and not f.get("audio_exists"):
            fs.append(Finding("integrity.audio_missing_with_latents", FAIL,
                              f"{loc}: latents listed but the original audio is missing",
                              "copy the original audio too: trainers that re-read audio after the prompt cut skip "
                              "such rows silently, so the language never trains", group=f["lang"], examples=[loc]))
        elif not f.get("audio_exists"):
            fs.append(Finding("integrity.audio_missing", FAIL, f"{loc}: audio file missing",
                              "fix the path or remove the row", group=f["lang"], examples=[loc]))
        elif not f.get("readable"):
            fs.append(Finding("integrity.audio_unreadable", FAIL, f"{loc}: {f.get('error')}",
                              "re-encode or remove the file", group=f["lang"], examples=[loc]))
        if f.get("latents_listed") and not f.get("latents_exists"):
            fs.append(Finding("integrity.latents_missing", FAIL, f"{loc}: latents_file listed but missing",
                              "re-run the latent precompute or drop latents_file", group=f["lang"], examples=[loc]))
        lc = f.get("latents_check") or {}
        if lc.get("problem") == "frame_mismatch":
            fs.append(Finding("integrity.latents_frames", FAIL,
                              f"{loc}: latents have {lc['frames']} frames, the duration implies "
                              f"{lc['expected_frames']} ({lc['frame_diff']:+} frames)",
                              "the latents belong to another utterance or window, or the duration is wrong: "
                              "re-run the latent precompute for these rows", group=f["lang"], examples=[loc]))
        elif lc.get("problem") in ("unreadable", "key_missing", "size_mismatch", "truncated", "bad_shape"):
            fs.append(Finding(f"integrity.latents_{lc['problem']}", FAIL,
                              f"{loc}: latents file {lc['problem'].replace('_', ' ')}"
                              + (f" ({lc['error']})" if lc.get("error") else "")
                              + (f"; keys {lc['keys']}" if lc.get("keys") else ""),
                              "re-copy or re-compute the latents file", group=f["lang"], examples=[loc]))
        if f.get("readable"):
            past = f.get("window_past_end_sec") or 0.0
            if past > max(dur_tol, DUR_TOL_REL * f["duration"]):
                fs.append(Finding("integrity.duration_exceeds_audio", FAIL,
                                  f"{loc}: start + duration is {past:.3f} s past the end of the audio",
                                  "recompute durations from the audio", group=f["lang"], examples=[loc]))
            tail = f.get("unused_tail_sec")
            if tail is not None and tail > max(dur_tol, DUR_TOL_REL * f["duration"]):
                fs.append(Finding("integrity.duration_short_of_audio", WARNING,
                                  f"{loc}: the audio is {tail:.3f} s longer than the declared duration",
                                  "recompute durations unless the row is deliberately a prefix", kind="statistical",
                                  group=f["lang"], examples=[loc]))
            if expect_sr and f.get("samplerate") not in expect_sr:
                fs.append(Finding("integrity.samplerate", WARNING,
                                  f"{loc}: sample rate {f.get('samplerate')} not in {sorted(expect_sr)}",
                                  "the loader resamples; check it is intended", kind="statistical",
                                  group=f["lang"], examples=[loc]))
        al = f["align"]
        if not al.get("aligned"):
            if require_alignment:
                fs.append(Finding("alignment.missing", FAIL, f"{loc}: no word alignment",
                                  "run the forced aligner; this trainer refuses (skips) unaligned rows",
                                  group=f["lang"], examples=[loc]))
            continue
        for k, what in (("out_of_bounds", "word times outside the utterance"), ("inverted", "word end before start"),
                        ("non_monotonic", "word starts before the previous word")):
            if al.get(k):
                fs.append(Finding(f"alignment.{k}", FAIL, f"{loc}: {al[k]} {what}",
                                  "re-align the row (wrong offset, wrong file or a broken aligner output)",
                                  group=f["lang"], examples=[loc]))
    return merge_findings(fs)


def summary_counts(facts: list) -> dict:
    """Counts behind the integrity findings, for the report (pure)."""
    n = len(facts)
    c = lambda pred: sum(1 for f in facts if pred(f))  # noqa: E731
    return {"rows": n, "audio_missing": c(lambda f: not f.get("audio_exists")),
            "audio_missing_with_latents": c(lambda f: f.get("latents_listed") and not f.get("audio_exists")),
            "unreadable": c(lambda f: f.get("audio_exists") and not f.get("readable")),
            "latents_listed": c(lambda f: f.get("latents_listed")),
            "latents_checked": c(lambda f: "latents_check" in f),
            "latents_bad": c(lambda f: bool((f.get("latents_check") or {}).get("problem"))),
            "unaligned": c(lambda f: not f["align"].get("aligned")),
            "multichannel": c(lambda f: (f.get("channels") or 1) > 1),
            "samplerates": sorted({f["samplerate"] for f in facts if f.get("samplerate")})}


def info_findings(counts: dict) -> list:
    out = []
    if counts["multichannel"]:
        out.append(Finding("audio.multichannel", INFO, f"{counts['multichannel']} files have more than one channel",
                           "measurements use the channel mean", kind="info", value=counts["multichannel"]))
    if len(counts["samplerates"]) > 1:
        out.append(Finding("audio.mixed_samplerates", INFO, f"sample rates in use: {counts['samplerates']}",
                           "fine if the loader resamples", kind="info", value=counts["samplerates"]))
    return out


__all__ = ["measure_row", "measure_rows", "row_findings", "summary_counts", "info_findings", "Row"]
