"""Complete attempted-item universes: the denominator of a rate is what was attempted, not what produced a file.

A tool that counts the audio files of an evaluation directory silently drops every item whose generation failed or
wrote no audio, and the failure rate goes down exactly when the model gets worse. Rates must be taken over the
attempted items. Given the attempted list, every missing result is filled explicitly:

- ``missing_as="failed"`` (default): an item without a result is a failure (no output is a failed generation);
- ``missing_as="unknown"``: it is kept as unknown, and the rate is reported as bounds
  [failed / n, (failed + unknown) / n] over all n attempted items, never as failed / (n - unknown) alone.

A result for an item that was never attempted means the universe is wrong: it is an error, not a silent extra.

Attempted file: a JSON list of keys, ``{"items": [...]}``, ``{key: group}``, or JSONL rows with ``key`` (or ``id``)
and an optional ``lang`` / ``group``. Result files: ``{key: failed_bool}`` (see ``stit.recurrence.load_run``).
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import __version__
from .verdict import WARNING, Finding, overall

MISSING = ("failed", "unknown")


def load_attempted(path: str) -> dict:
    """{key: group or None} from an attempted-items file (reads the file)."""
    txt = Path(path).read_text(encoding="utf-8")
    try:
        d = json.loads(txt)
    except json.JSONDecodeError:
        d = [json.loads(x) for x in txt.splitlines() if x.strip()]
    if isinstance(d, dict) and isinstance(d.get("items"), list):
        d = d["items"]
    elif isinstance(d, dict) and ("key" in d or "id" in d):    # a one-line JSONL file
        d = [d]
    if isinstance(d, dict):
        return {str(k): (v if isinstance(v, str) else None) for k, v in d.items()}
    out = {}
    for x in d:
        if isinstance(x, dict):
            k = x.get("key", x.get("id"))
            if k is None:
                raise ValueError(f"{path}: an attempted row needs 'key' or 'id'")
            out[str(k)] = x.get("lang") or x.get("group")
        else:
            out[str(x)] = None
    if not out:
        raise ValueError(f"{path}: no attempted items")
    return out


def complete(attempted, results: dict, missing_as: str = "failed") -> dict:
    """``results`` completed to the attempted universe: {key: True | False | None} (pure).

    Raises ValueError for a result whose item was not attempted."""
    if missing_as not in MISSING:
        raise ValueError(f"missing_as must be one of {MISSING}")
    att = list(attempted)
    extra = sorted(set(results) - set(att))
    if extra:
        raise ValueError(f"{len(extra)} results for items that were not attempted, e.g. {extra[:3]}: the attempted "
                         "universe is incomplete or the keys do not match")
    fill = True if missing_as == "failed" else None
    return {k: (bool(results[k]) if k in results else fill) for k in att}


def rate(done: dict, missing: int = 0) -> dict:
    """Counts and rate bounds over a completed universe {key: True | False | None} (pure)."""
    n = len(done)
    f = sum(1 for v in done.values() if v is True)
    u = sum(1 for v in done.values() if v is None)
    return {"attempted": n, "failed": f, "ok": n - f - u, "unknown": u, "missing_results": missing,
            "rate": round(f / n, 4) if n and not u else None,
            "rate_lower": round(f / n, 4) if n else None, "rate_upper": round((f + u) / n, 4) if n else None}


def report(attempted: dict, runs: dict, missing_as: str = "failed") -> dict:
    """Per-run (and per-group) failure rates over the attempted universe, with findings (pure)."""
    out, fs = {}, []
    for name, res in runs.items():
        done = complete(attempted, res, missing_as)
        miss = sum(1 for k in attempted if k not in res)
        groups = defaultdict(dict)
        for k, v in done.items():
            groups[attempted[k] or "?"][k] = v
        missing_by = defaultdict(int)
        for k in attempted:
            if k not in res:
                missing_by[attempted[k] or "?"] += 1
        out[name] = {**rate(done, miss),
                     "by_group": {g: rate(d, missing_by.get(g, 0)) for g, d in sorted(groups.items())}}
        naive = sum(1 for v in res.values() if v) / len(res) if res else None
        out[name]["rate_over_results_only"] = round(naive, 4) if naive is not None else None
        if miss:
            fs.append(Finding("universe.missing_results", WARNING,
                              f"{name}: {miss} of {len(attempted)} attempted items have no result; counted as "
                              f"{missing_as}" + (" (rate reported as bounds)" if missing_as == "unknown" else ""),
                              "find why these items produced no output (failed generation, no audio, crashed "
                              "scorer); never drop them from the denominator", kind="statistical", group=name,
                              value=miss))
    return {"tool": "stit", "version": __version__, "kind": "universe", "missing_as": missing_as,
            "attempted": len(attempted), "runs": out, "findings": [f.to_dict() for f in fs], "verdict": overall(fs)}


def text_lines(rep: dict, table) -> list:
    rows = [{"run": k, **{c: v.get(c) for c in ("attempted", "failed", "ok", "unknown", "missing_results", "rate",
                                                "rate_lower", "rate_upper", "rate_over_results_only")}}
            for k, v in rep["runs"].items()]
    return [f"rates over {rep['attempted']} attempted items (missing results counted as {rep['missing_as']}):"] + \
        table(rows, ["run", "attempted", "failed", "ok", "unknown", "missing_results", "rate", "rate_lower",
                     "rate_upper", "rate_over_results_only"])
