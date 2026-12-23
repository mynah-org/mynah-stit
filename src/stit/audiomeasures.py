"""Batch audio measures: one stable record per distinct audio content (``stit.audiomeasures/0``; numpy + soundfile).

One decode of a file feeds the three existing whole-clip measure sets, so pack / QC builders consume one JSONL
instead of re-inventing level, boundary and prompt-window measures per project:

- ``stit.acoustic.measure`` (whole clip; absolute + relative floors),
- ``stit.speech_bounds.measure`` (whole clip; level-independent speech span),
- ``stit.prompt_quality.measure`` on the same decoded audio (its default first-5 s window; the window is part of
  its evaluator identity, see the record).

Record shape (``status`` is ``MEASURED`` or ``ERROR``)::

    {"schema": "stit.audiomeasures/0", "audio_sha256": "<sha256 of the file bytes>", "path": <first path>,
     "paths": [<every input path that referenced this content, in input order>], "status": ..., "reason": "",
     "samplerate": ..., "channels": ..., "frames": ...,
     "evaluators": {"acoustic": {...}, "speech_bounds": {...}, "prompt_quality": {...}},
     "measures": {"acoustic": {...} | null, "speech_bounds": {...} | null, "prompt_quality": {...} | null}}

Guarantees:

- Keyed by ``audio_sha256``. ``measure_files`` hashes first and measures each distinct content once; repeated
  inputs (same path, or different paths with identical bytes) are references in ``paths``, not re-measurements.
  Output order is the order of first appearance in the input, with or without workers.
- Deterministic bytes: sorted JSON keys, one object per line, no timestamps, durations or mtimes in a record, and
  memory addresses scrubbed from error reasons (soundfile's message for a failed decode names the in-memory
  buffer's address), so a rerun of the CLI on the same inputs is byte-identical.
- Failures are records, not exceptions: a missing file (``audio_sha256`` null), unreadable audio, non-finite
  samples, or audio shorter than one analysis frame (20 ms, ``stit.acoustic``'s ``frame_s``) gives a ``status:
  "ERROR"`` record with a ``reason`` and ``null`` measures; the batch continues. ``evaluators`` is present on
  error records too, so a consumer never has to guess which identities a file was (not) measured under.
- Raw measures only. No warnings, flags or thresholds are derived here: which levels or spans are acceptable is a
  caller's policy (a per-language / per-corpus decision), not a property of the audio. Every activity and boundary
  value keeps the ``_est`` caveat of the module that produced it (energy estimate, not voice activity detection).

Stereo note: the decode is the channel mean, as in ``stit.acoustic.read`` and ``stit.speech_bounds.measure_file``,
and all three measure sets see that same mono signal. ``stit.prompt_quality``'s standalone feature extractor reads
channel 0, so on stereo files its numbers here are not interchangeable with that extractor's numbers.

Standalone CLI (registration in ``stit.cli`` / the capability registry is a separate, deferred step)::

    python -m stit.audiomeasures FILE... [--out OUT.jsonl] [--workers N]
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import re
import sys
from pathlib import Path

import numpy as np

from . import acoustic, prompt_quality, speech_bounds

SCHEMA = "stit.audiomeasures/0"
MEASURE_NAMES = ("acoustic", "speech_bounds", "prompt_quality")


def _evaluators() -> dict:
    """The evaluator identity dict of each contributing module, at its default configuration (pure)."""
    return {"acoustic": acoustic.evaluator(), "speech_bounds": speech_bounds.evaluator(),
            "prompt_quality": prompt_quality.evaluator(prompt_quality.prompt_level())}


def _sha256_file(path: str) -> str:
    """SHA-256 of a file's bytes, streamed (reads the file)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _round6(v):
    """A prompt_quality value rounded for the record (its observations use the same 6-decimal rounding)."""
    if v is None or isinstance(v, bool):
        return v
    return round(float(v), 6)


def _record(path: str, sha256: str | None) -> dict:
    """A record skeleton with the constant shape every outcome (MEASURED or ERROR) carries."""
    return {"schema": SCHEMA, "audio_sha256": sha256, "path": path, "paths": [path], "status": "ERROR", "reason": "",
            "samplerate": None, "channels": None, "frames": None, "evaluators": _evaluators(),
            "measures": {n: None for n in MEASURE_NAMES}}


def _error(rec: dict, reason: str) -> dict:
    rec.update(status="ERROR", reason=reason)
    return rec


def _reason(e: Exception) -> str:
    """A per-file reason string, stable across runs: exception messages can embed memory addresses."""
    return f"{type(e).__name__}: {re.sub(r'0x[0-9a-fA-F]+', '0x0', str(e))[:160]}"


def measure_file(path) -> dict:
    """The combined measures of one audio file (reads the file; never raises for unreadable/short/non-finite audio).

    The SHA-256 is over the exact bytes that are decoded, so the key always names the measured content.
    """
    p = str(path)
    rec = _record(p, None)
    try:
        data = Path(p).read_bytes()
    except Exception as e:                                        # noqa: BLE001 (one file, reported, batch goes on)
        return _error(rec, _reason(e))
    rec["audio_sha256"] = hashlib.sha256(data).hexdigest()
    try:
        import soundfile as sf
        with sf.SoundFile(io.BytesIO(data)) as fh:
            sr, channels, frames = int(fh.samplerate), int(fh.channels), int(fh.frames)
            x = fh.read(dtype="float64", always_2d=True).mean(1)
    except Exception as e:                                        # noqa: BLE001 (one file, reported, batch goes on)
        return _error(rec, _reason(e))
    rec.update(samplerate=sr, channels=channels, frames=frames)
    if not np.all(np.isfinite(x)):
        return _error(rec, "NaN or inf samples")
    frame_s = acoustic.config()["frame_s"]
    frame_n = max(1, int(round(frame_s * sr))) if sr else 0
    if sr <= 0 or len(x) < frame_n:
        return _error(rec, f"too short: {len(x)} samples at {sr} Hz is less than one {frame_s}s frame "
                           f"({frame_n} samples)")
    try:
        measures = {"acoustic": acoustic.measure(x, sr), "speech_bounds": speech_bounds.measure(x, sr),
                    "prompt_quality": {k: _round6(v) for k, v in prompt_quality.measure(x, sr).items()}}
    except Exception as e:                                        # noqa: BLE001 (one file, reported, batch goes on)
        return _error(rec, _reason(e))
    rec.update(status="MEASURED", reason="", measures=measures)
    return rec


def measure_files(paths, workers: int = 1) -> list:
    """Records for ``paths``: one per distinct content (by audio SHA-256), in first-appearance order (reads files).

    Duplicate inputs are measured once and listed in the record's ``paths``. Files that cannot even be hashed
    (e.g. missing) cannot be deduplicated by content: the same path string repeated is one error record, distinct
    paths are separate records. With ``workers > 1`` the distinct contents are measured in parallel processes but
    returned in the same order as the sequential run.
    """
    groups: dict = {}
    for p in (str(p) for p in paths):
        try:
            key = ("sha256", _sha256_file(p))
        except Exception:                                         # noqa: BLE001 (hashed below as an ERROR record)
            key = ("unhashable", p)
        groups.setdefault(key, {"path": p, "paths": []})["paths"].append(p)
    reps = [g["path"] for g in groups.values()]
    if workers and workers > 1 and len(reps) > 1:
        from multiprocessing import Pool
        with Pool(workers) as pool:
            measured = list(pool.imap(measure_file, reps))       # ordered: completion order never reaches output
    else:
        measured = [measure_file(p) for p in reps]
    out = []
    for g, rec in zip(groups.values(), measured):
        rec = dict(rec, path=g["path"], paths=list(g["paths"]))
        out.append(rec)
    return out


def main(argv=None) -> int:
    """CLI: ``audiomeasures FILE... [--out OUT.jsonl] [--workers N]``; one JSON object per line to --out or stdout.

    Returns 0 when the batch ran; per-file failures are ERROR records in the output, not a process failure.
    The output file is overwritten, never appended, so a rerun is byte-identical.
    """
    ap = argparse.ArgumentParser(prog="audiomeasures",
                                 description="Combined acoustic measures per distinct audio file.")
    ap.add_argument("files", nargs="+", metavar="FILE")
    ap.add_argument("--out", default=None, metavar="OUT.jsonl", help="write JSONL here instead of stdout")
    ap.add_argument("--workers", type=int, default=1, help="parallel processes for distinct files (default 1)")
    args = ap.parse_args(argv)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n"
                   for r in measure_files(args.files, workers=args.workers))
    if args.out:
        out = Path(args.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
