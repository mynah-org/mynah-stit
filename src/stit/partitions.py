"""Independent evaluation partitions for hard-case regression suites (pure Python, stdlib only).

A correction fitted or calibrated on some items (an EOS head refit, a threshold, a suite built from failures) can
only be judged on items it never saw. The roles must be disjoint:

- ``fit``          items the correction is learned from;
- ``calibration``  items used to choose its free parameters (thresholds, shifts); once used, never final again;
- ``final``        items used once, for the decision.

Disjoint means: no shared text (after Unicode NFC, case folding, punctuation removal and whitespace collapse) and no
shared audio clip (target utterance or voice prompt), in any pair of partitions. Sharing either leaks information:
the same sentence with another seed, or the same prompt clip with another sentence, is not an independent item.

Partition file: JSONL (or a JSON list) of items such as::

    {"key": "sw_0012", "lang": "sw", "text": "...", "clip": "fleurs/test/0012.wav", "prompt": "voices/sw_f1.wav"}

``fields`` names what is compared: ``text`` is normalised, any other field is compared as an exact string (a list
value contributes each element). An item without a field is not compared on it; ``check`` reports how many items
lacked each field, because an unchecked field is not a proof of independence.
"""
from __future__ import annotations

import json
import re
import unicodedata
from collections import defaultdict
from pathlib import Path

from . import __version__
from .verdict import FAIL, WARNING, Finding, overall

DEFAULT_FIELDS = ("text", "clip", "prompt")


def norm_text(s: str) -> str:
    """NFC, case-folded, punctuation removed, whitespace collapsed (pure)."""
    s = unicodedata.normalize("NFC", s).casefold()
    s = "".join(" " if unicodedata.category(c).startswith("P") else c for c in s)
    return re.sub(r"\s+", " ", s).strip()


def load(path: str) -> list:
    txt = Path(path).read_text(encoding="utf-8")
    try:
        d = json.loads(txt)
    except json.JSONDecodeError:
        d = None
    if isinstance(d, list):
        items = d
    elif isinstance(d, dict) and isinstance(d.get("items"), list):
        items = d["items"]
    else:                                      # JSONL (a one-line JSONL file also parses as one object)
        items = [json.loads(x) for x in txt.splitlines() if x.strip()]
    if not isinstance(items, list) or not all(isinstance(x, dict) for x in items):
        raise ValueError(f"{path}: expected a list of item objects")
    return items


def _values(item: dict, field: str) -> list:
    v = item.get(field)
    if v is None or v == "":
        return []
    vs = v if isinstance(v, list) else [v]
    return [norm_text(str(x)) if field == "text" else str(x).strip() for x in vs if x not in (None, "")]


def check(partitions: dict, fields=DEFAULT_FIELDS, max_examples: int = 5) -> dict:
    """Pairwise overlap of every field between named partitions, with FAIL findings on any overlap (pure)."""
    names = list(partitions)
    if len(names) < 2:
        raise ValueError("need at least two partitions")
    index = {n: {f: defaultdict(list) for f in fields} for n in names}
    lacking = {n: {f: 0 for f in fields} for n in names}
    for n, items in partitions.items():
        for i, it in enumerate(items):
            for f in fields:
                vs = _values(it, f)
                if not vs:
                    lacking[n][f] += 1
                for v in vs:
                    index[n][f][v].append(str(it.get("key", i)))
    pairs, fs = [], []
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            row = {"a": a, "b": b}
            for f in fields:
                shared = sorted(set(index[a][f]) & set(index[b][f]))
                row[f"shared_{f}"] = len(shared)
                if shared:
                    ex = [f"{index[a][f][v][0]} / {index[b][f][v][0]}" for v in shared[:max_examples]]
                    fs.append(Finding(f"partition.shared_{f}", FAIL,
                                      f"{a} and {b} share {len(shared)} {f} value(s)",
                                      f"remove the shared items from one of the two partitions (the later role: "
                                      f"{b}) and rebuild it from unused items", group=f"{a}|{b}", value=len(shared),
                                      examples=ex))
            pairs.append(row)
    for n in names:
        for f in fields:
            if lacking[n][f]:
                fs.append(Finding("partition.field_missing", WARNING,
                                  f"{n}: {lacking[n][f]} of {len(partitions[n])} items have no '{f}'; they were not "
                                  f"checked on {f}", f"record the {f} of every item, or drop '{f}' from --fields "
                                  "knowingly", kind="statistical", group=n, value=lacking[n][f]))
    return {"tool": "stit", "version": __version__, "kind": "partitions", "fields": list(fields),
            "sizes": {n: len(partitions[n]) for n in names}, "pairs": pairs,
            "findings": [f.to_dict() for f in fs], "verdict": overall(fs)}


def assert_disjoint(partitions: dict, fields=DEFAULT_FIELDS) -> None:
    """Raise ValueError when any two partitions share a text or a clip (for pipelines that must refuse)."""
    rep = check(partitions, fields)
    bad = [f for f in rep["findings"] if f["level"] == FAIL]
    if bad:
        raise ValueError("; ".join(f["message"] for f in bad))


def text_lines(rep: dict, table) -> list:
    return ["partition sizes: " + ", ".join(f"{k} {v}" for k, v in rep["sizes"].items())] + \
        table(rep["pairs"], ["a", "b"] + [f"shared_{f}" for f in rep["fields"]])
