"""Cached, resumable acoustic-quality scan of training audio (``stit.scan/0``; numpy + soundfile; EXPERIMENTAL).

For every row of a training manifest (the ``[start, start + duration)`` window of its audio file) the ``stit.acoustic``
measures are computed in parallel worker processes: level, active-speech level, noise floor and SNR estimate,
clipping, leading / trailing / internal silence, speech share. Each result is one JSON line of ``records.jsonl``:

    {"schema": "stit.scan/0", "key": sha256(audio sha256, window, evaluator identity), "audio_sha256": ...,
     "path": ..., "start": 0.0, "duration": 4.1, "size": ..., "mtime_ns": ..., "lang": "xh", "corpus": "...",
     "evaluator": "acoustic@1+c:<12>", "status": "MEASURED" | "ERROR", "reason": "", "measures": {...},
     "seconds": 0.012}

Caching and resumption: a row is skipped when a record with the same (path, size, mtime, window, evaluator identity)
is already in ``records.jsonl``, and a row repeated in the manifest (weighted manifests repeat rows on purpose) is
measured once. Every record carries the audio sha256, so identical content under two paths can be found afterwards.
Lines are appended and flushed by one writer process, so an interrupted scan (SIGINT or SIGTERM) loses at most the
rows in flight, and a torn last line is ignored on reload. ``progress.json`` records throughput (files / s, audio
hours / s) every ``progress_every`` rows; ``summary.json`` (per language and corpus distributions and flag counts) is
written at the end and can be rebuilt from ``records.jsonl`` at any time (``summarize``).

Read-only on the data: files are only read; outputs go to ``out_dir``. Every value is an ENERGY ESTIMATE
(``stit.acoustic``): a scan triages; it does not decide that a row is bad, and nothing here drops a row.
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import time
from pathlib import Path

import numpy as np

from . import acoustic
from .manifest import GroupRule

SCHEMA = "stit.scan/0"
FLAGS = {"silent": lambda m: bool(m.get("silent")),
         "near_silent": lambda m: m.get("active_level_dbfs") is None or m["active_level_dbfs"] < -45,
         "quiet": lambda m: m.get("active_level_dbfs") is not None and m["active_level_dbfs"] < -32,
         "low_snr": lambda m: m.get("snr_db_est") is not None and m["snr_db_est"] < 15,
         "clipped": lambda m: (m.get("clip_frac") or 0) > 0.001,
         "low_speech_share": lambda m: (m.get("speech_share_est") or 0) < 0.35,
         "long_lead": lambda m: (m.get("lead_s_est") or 0) > 1.0,
         "long_trail": lambda m: (m.get("trail_s_est") or 0) > 1.0,
         "long_internal_pause": lambda m: (m.get("max_internal_pause_s_est") or 0) > 1.5}
DIST = ("active_level_dbfs", "snr_db_est", "noise_floor_dbfs_est", "speech_share_est", "lead_s_est", "trail_s_est",
        "max_internal_pause_s_est", "peak_dbfs", "clip_frac")


def evaluator_id(cfg: dict | None = None) -> str:
    ev = acoustic.evaluator(cfg)
    return f"{ev['name']}@{ev['version']}+c:{ev['config_sha256'][:12]}"


def rows(manifest: str, rule: GroupRule | None = None, limit: int | None = None) -> list:
    """[(path, start, duration, lang, corpus)] streamed from a JSONL manifest (relative paths resolve against the
    manifest's directory; a line without path / duration is skipped and counted) (reads the manifest)."""
    rule = rule or GroupRule()
    base = Path(manifest).resolve().parent
    out = []
    with open(manifest, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if limit is not None and n > limit:
                break
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            for std, own in rule.field_map.items():
                if std not in d and own in d:
                    d[std] = d[own]
            p = d.get("path")
            if not p:
                continue
            p = str(p if Path(p).is_absolute() else base / p)
            out.append((p, float(d.get("start") or 0.0), float(d["duration"]) if d.get("duration") else None,
                        rule.lang(d, p), rule.corpus(d, p)))
    return out


def _measure(job: tuple) -> dict:
    """Worker: one row's record (reads the file)."""
    import soundfile as sf
    path, start, dur, lang, corpus, cfg, evid = job
    t0 = time.perf_counter()
    rec = {"schema": SCHEMA, "path": path, "start": start, "duration": dur, "lang": lang, "corpus": corpus,
           "evaluator": evid}
    try:
        st = os.stat(path)
        rec.update(size=st.st_size, mtime_ns=st.st_mtime_ns)
        data = Path(path).read_bytes()
        sha = hashlib.sha256(data).hexdigest()
        with sf.SoundFile(io.BytesIO(data)) as fh:
            sr = fh.samplerate
            a = int(start * sr)
            fh.seek(min(a, fh.frames))
            n = -1 if dur is None else max(0, int(round(dur * sr)))
            x = fh.read(n, dtype="float64", always_2d=True).mean(1)
        rec["audio_sha256"] = sha
        rec["key"] = hashlib.sha256(json.dumps([sha, start, dur, evid]).encode()).hexdigest()
        if not np.all(np.isfinite(x)):
            rec.update(status="ERROR", reason="NaN or inf samples", measures=None)
        else:
            rec.update(status="MEASURED", reason="", measures=acoustic.measure(x, sr, cfg), samplerate=sr)
    except Exception as e:                                   # noqa: BLE001 (one file, reported)
        rec.update(status="ERROR", reason=f"{type(e).__name__}: {str(e)[:160]}", measures=None)
    rec["seconds"] = round(time.perf_counter() - t0, 4)
    return rec


def load_records(out_dir: str) -> list:
    """Every complete record of ``records.jsonl`` (a torn last line is ignored) (reads the file)."""
    p = Path(out_dir) / "records.jsonl"
    out = []
    if not p.exists():
        return out
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _done_key(path, size, mtime_ns, start, dur, evid) -> tuple:
    return (path, size, mtime_ns, round(start, 4), None if dur is None else round(dur, 4), evid)


def scan(manifest: str, out_dir: str, workers: int = 1, rule: GroupRule | None = None, limit: int | None = None,
         cfg: dict | None = None, progress_every: int = 2000, chunksize: int = 8, log=print) -> dict:
    """Run (or resume) the scan; returns the summary (writes ``out_dir``)."""
    from multiprocessing import Pool
    od = Path(out_dir)
    od.mkdir(parents=True, exist_ok=True)
    evid = evaluator_id(cfg)
    todo_rows = rows(manifest, rule, limit)
    prev = [r for r in load_records(out_dir) if r.get("evaluator") == evid]
    done = {_done_key(r["path"], r.get("size"), r.get("mtime_ns"), r["start"], r["duration"], evid)
            for r in prev if r.get("status") == "MEASURED"}
    jobs, skipped, seen = [], 0, set()
    for p, s, d, lang, corpus in todo_rows:
        if (p, s, d) in seen:                 # a weighted manifest repeats rows on purpose: measure each once
            continue
        seen.add((p, s, d))
        try:
            st = os.stat(p)
            k = _done_key(p, st.st_size, st.st_mtime_ns, s, d, evid)
        except OSError:
            k = None
        if k is not None and k in done:
            skipped += 1
            continue
        jobs.append((p, s, d, lang, corpus, cfg, evid))
    log(f"scan: {len(todo_rows)} rows, {skipped} already done, {len(jobs)} to measure, {workers} workers")
    t0, n, audio_s, errors = time.time(), 0, 0.0, 0
    meta = {"schema": SCHEMA, "manifest": manifest, "evaluator": evid, "config": acoustic.config(cfg),
            "workers": workers, "rows": len(todo_rows), "unique_rows": len(seen), "skipped_done": skipped,
            "to_measure": len(jobs)}
    (od / "scan_meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True))
    with open(od / "records.jsonl", "a", encoding="utf-8") as f:
        it = map(_measure, jobs) if workers <= 1 else None
        pool = Pool(workers) if workers > 1 else None
        import signal  # SIGTERM stops cleanly (the workers keep the default)

        def _stop(signum, frame):
            raise KeyboardInterrupt(f"signal {signum}")
        old_term = signal.signal(signal.SIGTERM, _stop)
        try:
            it = it if pool is None else pool.imap_unordered(_measure, jobs, chunksize=chunksize)
            for rec in it:
                f.write(json.dumps(rec, ensure_ascii=False, sort_keys=True) + "\n")
                n += 1
                errors += rec["status"] != "MEASURED"
                audio_s += (rec.get("measures") or {}).get("duration_s") or 0.0
                if n % progress_every == 0 or n == len(jobs):
                    f.flush()
                    el = time.time() - t0
                    prog = {"measured": n, "of": len(jobs), "errors": errors, "elapsed_s": round(el, 1),
                            "files_per_s": round(n / el, 2) if el else None,
                            "audio_hours": round(audio_s / 3600, 3),
                            "audio_hours_per_wall_hour": round(audio_s / el, 1) if el else None,
                            "eta_s": round((len(jobs) - n) / (n / el), 0) if el and n else None}
                    (od / "progress.json").write_text(json.dumps(prog, indent=1, sort_keys=True))
                    log(f"scan progress {json.dumps(prog, sort_keys=True)}")
        except KeyboardInterrupt:
            f.flush()
            log(f"scan interrupted after {n} of {len(jobs)} rows; run the same command again to resume")
            raise
        finally:
            signal.signal(signal.SIGTERM, old_term)
            if pool is not None:
                pool.terminate()
    summary = summarize(load_records(out_dir), evid)
    el = time.time() - t0
    summary["runtime"] = {"manifest_rows": len(todo_rows), "unique_rows": len(seen), "measured_this_run": n,
                          "errors_this_run": errors, "elapsed_s": round(el, 1), "workers": workers,
                          "skipped_done": skipped, "files_per_s": round(n / el, 2) if el and n else None,
                          "audio_hours_this_run": round(audio_s / 3600, 3)}
    (od / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True, ensure_ascii=False))
    return summary


def _q(v: list) -> dict:
    if not v:
        return {}
    a = np.asarray(v, dtype=np.float64)
    return {f"p{q}": round(float(np.percentile(a, q)), 3) for q in (5, 25, 50, 75, 95)}


def summarize(records: list, evid: str | None = None) -> dict:
    """Per language and per corpus: rows, hours, distributions and flag counts (pure). The latest record per key
    wins; ERROR records are counted, never measured."""
    by = {}
    for r in records:
        if evid and r.get("evaluator") != evid:
            continue
        by[(r["path"], r["start"], r["duration"])] = r
    groups: dict = {}
    for r in by.values():
        for g in (("lang", r.get("lang")), ("corpus", r.get("corpus")), ("all", "all")):
            d = groups.setdefault(g, {"rows": 0, "errors": 0, "hours": 0.0, "dist": {k: [] for k in DIST},
                                      "flags": {k: 0 for k in FLAGS}})
            d["rows"] += 1
            if r["status"] != "MEASURED":
                d["errors"] += 1
                continue
            m = r["measures"]
            d["hours"] += (m.get("duration_s") or 0) / 3600
            for k in DIST:
                if m.get(k) is not None:
                    d["dist"][k].append(m[k])
            for k, f in FLAGS.items():
                d["flags"][k] += int(f(m))
    out = {"schema": SCHEMA, "evaluator": evid, "rows": len(by), "by_lang": {}, "by_corpus": {}, "all": {},
           "flag_definitions": {"silent": "no active frame / loudest frame < -60 dBFS", "near_silent":
                                "active level < -45 dBFS", "quiet": "active level < -32 dBFS", "low_snr":
                                "SNR estimate < 15 dB", "clipped": "> 0.1 % samples at full scale",
                                "low_speech_share": "< 35 % active frames", "long_lead": "> 1 s",
                                "long_trail": "> 1 s", "long_internal_pause": "> 1.5 s"},
           "note": "energy estimates (stit.acoustic): triage, not a verdict; no row is dropped"}
    for (kind, g), d in sorted(groups.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
        v = {"rows": d["rows"], "errors": d["errors"], "hours": round(d["hours"], 2),
             "dist": {k: _q(x) for k, x in d["dist"].items()},
             "flags": {k: {"n": c, "share": round(c / max(1, d["rows"] - d["errors"]), 4)} for k, c in
                       d["flags"].items()}}
        if kind == "all":
            out["all"] = v
        else:
            out[f"by_{kind}"][str(g)] = v
    return out
