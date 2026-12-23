"""Reproducibility receipt of a dataset construction: what went in, what decided, what came out.

A selection or a split that cannot be rebuilt is not evidence. Every tool that builds a training or evaluation
subset writes ONE receipt beside its outputs; `check` re-hashes the files it names, `same_build` says whether two
receipts describe the same construction (the deterministic-rebuild test of a builder: run it twice, compare).

A receipt (schema stit.dataset-receipt/1) holds, all required:
  tool          name, version and sha256 of the builder script that ran (its own file), optional repository commit
  toolkit       this package: version, the selector's name and version when one was used, and `implementation`,
                the digest of every .py file of the installed package (so the code is identified without git)
  sources       every input file: path, sha256, bytes (a corpus revision is its manifest's hash)
  config        the COMPLETE effective configuration (defaults included), JSON
  seeds         every random seed by name
  ordering      the deterministic ordering rules in words (how ties and iteration orders are fixed)
  splits        speaker / reader lists per split, and `exclusions` (what was held out and how it was matched)
  objective     what the selection optimised and under which constraints
  invocation    argv as run (a builder that publishes receipts passes it with paths made relative to its roots)
  outputs       every output file: path RELATIVE to the receipt's directory, sha256, bytes, rows
  licences      licence records of the sources (each at least `source` and `licence`); empty only with a reason
  status        optional; when present anything but COMPLETE makes `check` report a MISMATCH
It records; it does not judge. Two honest rebuilds on two machines compare equal only if nothing machine-specific
is inside `config`, `splits`, `exclusions` or the outputs themselves: the builder passes sources relative to a
root (`file_record(path, root=...)`) and keeps absolute paths out of its output files.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
from pathlib import Path

NAME, VERSION, SCHEMA = "receipt", "1", "stit.dataset-receipt/1"
REQUIRED = (
    "tool",
    "toolkit",
    "sources",
    "config",
    "seeds",
    "ordering",
    "splits",
    "exclusions",
    "objective",
    "invocation",
    "outputs",
    "licences",
)


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def file_record(path, root=None, rows: bool = False) -> dict:
    """path (relative to `root` when given), sha256, bytes, and the number of lines for a row file."""
    p = Path(path)
    rec = {
        "path": str(p.resolve().relative_to(Path(root).resolve())) if root is not None else str(path),
        "sha256": sha256(p),
        "bytes": p.stat().st_size,
    }
    if rows:
        with open(p, "rb") as f:
            rec["rows"] = sum(1 for _ in f)
    return rec


def implementation(selector=None) -> str:
    """Digest of the installed package's source files: identifies the code that ran, with or without git. Refuses
    a package whose files cannot be listed (a zip import) and a selector imported from another copy of the package."""
    pkg = Path(__file__).resolve().parent
    items = sorted((p.relative_to(pkg).as_posix(), sha256(p)) for p in pkg.rglob("*.py"))
    if not items:
        raise ValueError("the package's source files cannot be listed: no implementation digest")
    if selector is not None and Path(getattr(selector, "__file__", "")).resolve().parent != pkg:
        raise ValueError("the selector was imported from another copy of the package than this module")
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def toolkit(selector=None) -> dict:
    from . import __version__ as version  # the package's own version string

    out = {
        "name": "stit",
        "version": str(version),
        "implementation": implementation(selector),
        "python": platform.python_version(),
    }
    if selector is not None:
        out["selector"] = {"name": selector.NAME, "version": selector.VERSION, "schema": selector.SCHEMA}
    return out


def make(
    *,
    tool: dict,
    sources: list,
    config: dict,
    seeds: dict,
    ordering: list,
    splits: dict,
    exclusions: dict,
    objective: dict,
    outputs: list,
    licences: list,
    invocation: list | None = None,
    selector=None,
    notes: str = "",
) -> dict:
    """The receipt as a dict. Refuses an incomplete one: every part must be given, and be JSON without NaN."""
    rec = {
        "schema": SCHEMA,
        "tool": tool,
        "toolkit": toolkit(selector),
        "sources": sources,
        "config": config,
        "seeds": seeds,
        "ordering": ordering,
        "splits": splits,
        "exclusions": exclusions,
        "objective": objective,
        "invocation": {"argv": list(sys.argv if invocation is None else invocation)},
        "outputs": outputs,
        "licences": licences,
        "notes": notes,
    }
    validate(rec)
    return rec


def _relative(path: str) -> bool:
    p = Path(path)
    return bool(path) and not p.is_absolute() and ".." not in p.parts


def validate(rec: dict) -> None:
    if not isinstance(rec, dict) or rec.get("schema") != SCHEMA:
        raise ValueError(f"not a {SCHEMA} receipt")
    missing = [k for k in REQUIRED if k not in rec]
    if missing:
        raise ValueError(f"receipt incomplete: {missing}")
    for k in ("sources", "outputs"):
        if not isinstance(rec[k], list) or not rec[k]:
            raise ValueError(f"receipt needs at least one entry in {k}")
        for f in rec[k]:
            if (not isinstance(f, dict) or not isinstance(f.get("path"), str)
                    or not f["path"] or not _is_sha(f.get("sha256"))):
                raise ValueError(f"{k}: every file needs a path and a sha256")
            if "bytes" in f and (not isinstance(f["bytes"], int) or isinstance(f["bytes"], bool) or f["bytes"] < 0):
                raise ValueError(f"{k}: bytes must be a non-negative integer")
    if any(not _relative(f["path"]) for f in rec["outputs"]):
        raise ValueError("outputs: paths are relative to the receipt's directory (no absolute path, no '..')")
    if len({Path(f["path"]).as_posix() for f in rec["outputs"]}) != len(rec["outputs"]):
        raise ValueError("outputs: a path is listed twice")
    if not isinstance(rec["tool"], dict) or not rec["tool"].get("name") or not _is_sha(rec["tool"].get("sha256")):
        raise ValueError("tool: name and the sha256 of the builder's own file are required")
    if not isinstance(rec["toolkit"], dict) or not _is_sha(rec["toolkit"].get("implementation")):
        raise ValueError("toolkit: the implementation digest is required")
    if not isinstance(rec["seeds"], dict) or not isinstance(rec["config"], dict) or not rec["config"]:
        raise ValueError("config (complete, effective) and seeds (by name) are required")
    for k in ("splits", "exclusions", "objective"):
        if not isinstance(rec[k], dict) or not rec[k]:
            raise ValueError(f"{k}: a non-empty object is required")
    if (not isinstance(rec["ordering"], list) or not rec["ordering"]
            or not all(isinstance(x, str) and x for x in rec["ordering"])):
        raise ValueError("ordering: state how iteration orders and ties are fixed")
    argv = rec["invocation"].get("argv") if isinstance(rec["invocation"], dict) else None
    if not isinstance(argv, list) or not argv or not all(isinstance(x, str) for x in argv):
        raise ValueError("invocation: the argv that ran is required (a list of strings)")
    if not isinstance(rec["licences"], list):
        raise ValueError("licences must be a list (empty only with the reason in notes)")
    for lic in rec["licences"]:
        if (not isinstance(lic, dict) or not str(lic.get("source") or "").strip()
                or not str(lic.get("licence") or "").strip()):
            raise ValueError("licences: every record needs a source and a licence")
    if not rec["licences"] and not str(rec.get("notes") or "").strip():
        raise ValueError("no licence record: say why in notes")
    json.dumps(rec, allow_nan=False)  # a receipt is plain JSON


def _is_sha(v) -> bool:
    return isinstance(v, str) and len(v) == 64 and all(c in "0123456789abcdef" for c in v)


def write(path, rec: dict) -> None:
    validate(rec)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, ensure_ascii=False, indent=1, sort_keys=True, allow_nan=False)
        f.write("\n")
    os.replace(tmp, path)


def check(receipt_path, sources_root=None) -> dict:
    """Re-hash what the receipt names. Outputs are looked for under the receipt's directory; sources as recorded
    when their paths are absolute, under `sources_root` when they are relative (a relative source without a root,
    or a root given for an absolute source, is a problem: nothing is silently looked for elsewhere).
    -> {"status": "MATCH" | "MISMATCH", "problems": [...], "checked": n}. A file that is not there, a size or a
    row count that differs, and a receipt whose own status is not COMPLETE are problems, never skips."""
    rec = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    validate(rec)
    base = Path(receipt_path).resolve().parent
    problems, n = [], 0
    if rec.get("status", "COMPLETE") != "COMPLETE":
        problems.append(f"the build's own status is {rec.get('status')!r}")
    for kind in ("outputs", "sources"):
        for f in rec[kind]:
            p = Path(f["path"])
            n += 1
            if kind == "outputs":
                p = base / p
                if base not in p.resolve().parents:
                    problems.append(f"outputs: {f['path']} is outside the receipt's directory")
                    continue
            elif p.is_absolute():
                if sources_root is not None:
                    problems.append(f"sources: {f['path']} is absolute, a root cannot relocate it")
                    continue
            elif sources_root is None:
                problems.append(f"sources: {f['path']} is relative and no root was given")
                continue
            else:
                p = Path(sources_root) / p
            if not p.is_file():
                problems.append(f"{kind}: {f['path']} is missing")
                continue
            if sha256(p) != f["sha256"]:
                problems.append(f"{kind}: {f['path']} differs from the receipt")
            elif "bytes" in f and p.stat().st_size != f["bytes"]:
                problems.append(f"{kind}: {f['path']} has another size than the receipt says")
            elif "rows" in f:
                with open(p, "rb") as h:
                    if sum(1 for _ in h) != f["rows"]:
                        problems.append(f"{kind}: {f['path']} has another number of rows than the receipt says")
    return {"status": "MISMATCH" if problems else "MATCH", "problems": problems, "checked": n}


def same_build(a: dict, b: dict) -> list:
    """Differences between two receipts that should describe ONE construction (a deterministic rebuild): empty when
    tool, toolkit implementation, selector and Python version, the sources (in order, by hash), config, seeds,
    ordering, splits, exclusions, objective, status and every output (by relative path) agree. The invocation and
    the notes are not compared (two machines run it from two places)."""
    validate(a)
    validate(b)
    diff = []
    for k in ("config", "seeds", "ordering", "splits", "exclusions", "objective"):
        if a[k] != b[k]:
            diff.append(k)
    if a.get("status") != b.get("status"):
        diff.append("status")
    if (a["tool"].get("name"), a["tool"].get("sha256")) != (b["tool"].get("name"), b["tool"].get("sha256")):
        diff.append("tool")
    for k in ("implementation", "selector", "python"):
        if a["toolkit"].get(k) != b["toolkit"].get(k):
            diff.append(f"toolkit.{k}")
    if [f["sha256"] for f in a["sources"]] != [f["sha256"] for f in b["sources"]]:
        diff.append("sources")
    oa = {Path(f["path"]).as_posix(): f["sha256"] for f in a["outputs"]}
    ob = {Path(f["path"]).as_posix(): f["sha256"] for f in b["outputs"]}
    diff += [f"outputs:{name}" for name in sorted(set(oa) | set(ob)) if oa.get(name) != ob.get(name)]
    return diff
