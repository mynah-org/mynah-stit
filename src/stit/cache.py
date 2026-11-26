"""Incremental cache of per-file measurements, keyed by (path, mtime, size, analysis parameters).

A changed, moved or rewritten file has a new key and is measured again; nothing is ever trusted by name alone.
The cache is a single JSON file written atomically next to the report (never inside the dataset). It records its
schema and the tool version; a cache written by another schema or version is ignored (rebuilt), never trusted.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

from . import __version__

SCHEMA = "stit.cache/2"


def file_key(path: str, params: str = "") -> str | None:
    """Cache key of a file, None when it cannot be stat-ed (pure but for os.stat)."""
    try:
        st = os.stat(path)
    except OSError:
        return None
    raw = f"{os.path.abspath(path)}|{st.st_mtime_ns}|{st.st_size}|{params}"
    return hashlib.sha1(raw.encode()).hexdigest()


class Cache:
    def __init__(self, path: str | None):
        self.path = Path(path) if path else None
        self.data: dict = {}
        self.hits = self.misses = 0
        if self.path and self.path.exists():
            try:
                d = json.loads(self.path.read_text())
            except (OSError, json.JSONDecodeError):
                d = {}
            if isinstance(d, dict) and d.get("schema") == SCHEMA and d.get("version") == __version__:
                self.data = d.get("entries") or {}

    def get(self, key: str | None):
        if key is None or key not in self.data:
            self.misses += 1
            return None
        self.hits += 1
        return self.data[key]

    def put(self, key: str | None, value) -> None:
        if key is not None and self.path is not None:
            self.data[key] = value

    def save(self) -> None:
        if self.path is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps({"schema": SCHEMA, "version": __version__, "entries": self.data}, sort_keys=True))
        os.replace(tmp, self.path)
