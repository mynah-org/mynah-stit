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
  invocation    argv exactly as run, and the working directory relative to nothing (recorded as given)
  outputs       every output file: path (relative to the receipt), sha256, bytes, rows
  licences      licence records of the sources (free form, at least source and licence), may be empty with a reason
It records; it does not judge. Absolute paths inside a receipt are the builder's business: a tool that publishes
receipts should pass paths relative to a root.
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


def implementation() -> str:
    """Digest of the installed package's source files: identifies the code that ran, with or without git."""
    pkg = Path(__file__).resolve().parent
    items = sorted((str(p.relative_to(pkg)), sha256(p)) for p in pkg.rglob("*.py"))
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()


def toolkit(selector=None) -> dict:
    from . import __version__ as version  # the package's own version string

    out = {"name": "stit", "version": str(version), "implementation": implementation(), "python": platform.python_version()}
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
            if not isinstance(f, dict) or not isinstance(f.get("path"), str) or not _is_sha(f.get("sha256")):
                raise ValueError(f"{k}: every file needs a path and a sha256")
    if not isinstance(rec["tool"], dict) or not rec["tool"].get("name") or not _is_sha(rec["tool"].get("sha256")):
        raise ValueError("tool: name and the sha256 of the builder's own file are required")
    if not isinstance(rec["seeds"], dict) or not isinstance(rec["config"], dict) or not rec["config"]:
        raise ValueError("config (complete, effective) and seeds (by name) are required")
    if not isinstance(rec["ordering"], list) or not rec["ordering"]:
        raise ValueError("ordering: state how iteration orders and ties are fixed")
    if not isinstance(rec["invocation"], dict) or not rec["invocation"].get("argv"):
        raise ValueError("invocation: the argv that ran is required")
    if not isinstance(rec["licences"], list):
        raise ValueError("licences must be a list (empty only with the reason in notes)")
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
    """Re-hash what the receipt names. Outputs are looked for relative to the receipt's directory, sources as
    recorded (or under `sources_root`). -> {"status": "MATCH" | "MISMATCH", "problems": [...], "checked": n}.
    A file that is not there is a problem, never a skip."""
    rec = json.loads(Path(receipt_path).read_text(encoding="utf-8"))
    validate(rec)
    base = Path(receipt_path).resolve().parent
    problems, n = [], 0
    for kind, root in (("outputs", base), ("sources", Path(sources_root) if sources_root is not None else None)):
        for f in rec[kind]:
            p = Path(f["path"])
            p = p if p.is_absolute() or root is None else root / p
            n += 1
            if not p.is_file():
                problems.append(f"{kind}: {f['path']} is missing")
            elif sha256(p) != f["sha256"]:
                problems.append(f"{kind}: {f['path']} differs from the receipt")
    return {"status": "MISMATCH" if problems else "MATCH", "problems": problems, "checked": n}


def same_build(a: dict, b: dict) -> list:
    """Differences between two receipts that should describe ONE construction (a deterministic rebuild): empty when
    tool, toolkit implementation and selector, sources, config, seeds, splits, exclusions, objective and every
    output hash agree. Paths of outputs are compared by file name; the invocation and notes are not compared."""
    validate(a)
    validate(b)
    diff = []
    for k in ("config", "seeds", "ordering", "splits", "exclusions", "objective"):
        if a[k] != b[k]:
            diff.append(k)
    if (a["tool"].get("name"), a["tool"].get("sha256")) != (b["tool"].get("name"), b["tool"].get("sha256")):
        diff.append("tool")
    for k in ("implementation", "selector"):
        if a["toolkit"].get(k) != b["toolkit"].get(k):
            diff.append(f"toolkit.{k}")
    if sorted(f["sha256"] for f in a["sources"]) != sorted(f["sha256"] for f in b["sources"]):
        diff.append("sources")
    oa = {os.path.basename(f["path"]): f["sha256"] for f in a["outputs"]}
    ob = {os.path.basename(f["path"]): f["sha256"] for f in b["outputs"]}
    diff += [f"outputs:{name}" for name in sorted(set(oa) | set(ob)) if oa.get(name) != ob.get(name)]
    return diff
