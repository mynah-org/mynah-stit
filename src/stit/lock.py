"""Manifest locks for reproducibility gates: ``stit lock`` records checksums, ``stit verify`` refuses any change.

A lock (schema ``stit.lock/1``) holds, per manifest, its sha256, size and line count, and optionally the files its
rows reference (audio and latents), keyed by the path as written in the manifest:

- ``--assets none``    (default) manifests only;
- ``--assets stat``    the size of every referenced file (cheap; catches missing, truncated and replaced files of a
                       different size, NOT a same-size rewrite);
- ``--assets sha256``  the sha256 of every referenced file (reads every byte once; the full guarantee).

No timestamps are recorded, so locking the same inputs twice gives byte-identical files. Paths are stored as given;
``verify`` resolves a manifest path against the current directory, then against the lock file's directory, and
asset paths against their manifest's directory, as the manifest loader does. Nothing is ever written to a dataset.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

from . import __version__
from .report import sha256_file
from .verdict import FAIL, PASS, Finding, overall

SCHEMA = "stit.lock/1"
MODES = ("none", "stat", "sha256")


def _assets(manifest: str) -> list:
    """Paths (as written) of every audio and latents file referenced by a manifest, first-seen order, no repeats."""
    seen, out = set(), []
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            for k in ("path", "latents_file"):
                p = d.get(k) if isinstance(d, dict) else None
                if p and p not in seen:
                    seen.add(p)
                    out.append(str(p))
    return out


def _resolve(p: str, base: Path) -> str:
    return p if Path(p).is_absolute() else str(base / p)


def _fact(path: str, mode: str) -> dict:
    if not os.path.exists(path):
        return {"missing": True}
    d = {"bytes": os.path.getsize(path)}
    if mode == "sha256":
        d["sha256"] = sha256_file(path)
    return d


def _lines(path: str) -> int:
    with open(path, "rb") as f:
        return sum(1 for ln in f if ln.strip())


def make(manifests: list, assets: str = "none") -> dict:
    """The lock dict of one or more manifests (reads them, and their assets when ``assets`` is not none)."""
    if assets not in MODES:
        raise ValueError(f"--assets must be one of {MODES}")
    out = {"schema": SCHEMA, "tool_version": __version__, "assets_mode": assets, "manifests": []}
    for m in manifests:
        e = {"path": m, "sha256": sha256_file(m), "bytes": os.path.getsize(m), "lines": _lines(m)}
        if assets != "none":
            base = Path(m).resolve().parent
            e["assets"] = {p: _fact(_resolve(p, base), assets) for p in _assets(m)}
        out["manifests"].append(e)
    return out


def verify(lock: dict, lock_path: str | None = None) -> dict:
    """Re-check a lock: the report dict with one FAIL per changed / missing file, PASS when nothing changed."""
    if lock.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} file (schema {lock.get('schema')!r})")
    mode = lock.get("assets_mode", "none")
    fs, checked = [], {"manifests": 0, "assets": 0}
    for e in lock["manifests"]:
        p = e["path"]
        if not os.path.exists(p) and lock_path and not Path(p).is_absolute():
            alt = Path(lock_path).resolve().parent / p
            p = str(alt) if alt.exists() else p
        checked["manifests"] += 1
        if not os.path.exists(p):
            fs.append(Finding("lock.manifest_missing", FAIL, f"{e['path']}: manifest missing",
                              "restore the locked manifest or re-lock deliberately", examples=[e["path"]]))
            continue
        got = sha256_file(p)
        if got != e["sha256"]:
            fs.append(Finding("lock.manifest_changed", FAIL,
                              f"{e['path']}: sha256 {got[:12]}… != locked {e['sha256'][:12]}… "
                              f"({_lines(p)} lines now, {e['lines']} locked)",
                              "the manifest is not the one that was gated: re-run the gates on it and re-lock, or "
                              "restore the locked file", examples=[e["path"]]))
        base = Path(p).resolve().parent
        bad = []
        for a, want in (e.get("assets") or {}).items():
            checked["assets"] += 1
            now = _fact(_resolve(a, base), mode)
            if now != want:
                why = ("missing" if now.get("missing") else "was missing at lock time" if want.get("missing")
                       else "size changed" if now.get("bytes") != want.get("bytes") else "content changed")
                bad.append(f"{a} ({why})")
        if bad:
            fs.append(Finding("lock.assets_changed", FAIL, f"{e['path']}: {len(bad)} referenced files differ from "
                              "the lock", "the data is not the data that was gated: restore it or re-run the gates "
                              "and re-lock", value=len(bad), examples=bad[:5]))
    if not fs:
        fs.append(Finding("lock.match", PASS, f"{checked['manifests']} manifests and {checked['assets']} referenced "
                          f"files match the lock (assets mode {mode})"))
    return {"tool": "stit", "version": __version__, "kind": "verify", "manifest": lock_path, "assets_mode": mode,
            "checked": checked, "findings": [f.to_dict() for f in fs], "verdict": overall(fs)}
