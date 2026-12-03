"""JSONL manifests: loading, schema validation, grouping by language / corpus, duplicates and split overlap.

One JSON object per line. Recognised fields (anything else is kept in ``Row.extra`` and ignored):

    path          str    audio file (absolute, or relative to the manifest's directory)          required
    duration      float  seconds of the utterance (from ``start`` when set)                       required
    transcript    str    target text (IPA or graphemes)                                           required
    words         list   [{"word": str, "start": float|null, "end": float|null}] alignment       optional
    start         float  offset of the utterance inside the audio file (long recordings)          optional, 0
    latents_file  str    precomputed latents, relative to the manifest's directory               optional
    lang / language, corpus / source                                                              optional

Manifests that use other names (``audio`` for the path, ``ipa`` for the transcript, ``text`` for the spelling) are
read with a field map (``GroupRule.field_map``, CLI ``--field-map path=audio,transcript=ipa``); the original
fields stay in ``Row.extra``.

The language and corpus of a row come from its fields when present, else from ``--lang-regex`` /
``--corpus-regex`` patterns on the path (first matching pattern wins, group 1), else "unknown".
Nothing here reads audio and nothing ever writes to the dataset.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable

from .verdict import FAIL, INFO, WARNING, Finding

REQUIRED = ("path", "duration", "transcript")


@dataclass
class Row:
    line: int                     # 1-based line number in the manifest
    path: str                     # as written in the manifest
    audio: str                    # resolved path
    duration: float
    transcript: str
    start: float = 0.0
    words: list | None = None
    latents_file: str | None = None
    latents: str | None = None    # resolved latents path
    lang: str = "unknown"
    corpus: str = "unknown"
    extra: dict = field(default_factory=dict)

    @property
    def key(self) -> tuple:
        """Identity of the utterance: weighted manifests repeat the same (path, start) on purpose."""
        return (self.audio, round(self.start, 3))


@dataclass
class GroupRule:
    """How to find a row's language and corpus (pure)."""
    lang_field: tuple = ("lang", "language")
    corpus_field: tuple = ("corpus", "source")
    lang_regex: tuple = ()
    corpus_regex: tuple = ()
    lang_map: dict = field(default_factory=dict)
    field_map: dict = field(default_factory=dict)   # {standard field: field of this manifest}, e.g. path=audio

    def _from(self, d: dict, path: str, fields: tuple, patterns: tuple) -> str:
        for f in fields:
            if d.get(f):
                return str(d[f])
        for p in patterns:
            m = re.search(p, path)
            if m:
                return m.group(1) if m.groups() else m.group(0)
        return "unknown"

    def lang(self, d: dict, path: str) -> str:
        v = self._from(d, path, self.lang_field, self.lang_regex)
        return self.lang_map.get(v, v)

    def corpus(self, d: dict, path: str) -> str:
        return self._from(d, path, self.corpus_field, self.corpus_regex)


def parse_line(text: str, line: int, base: Path, rule: GroupRule) -> tuple:
    """(Row or None, [schema Finding]) for one manifest line (pure apart from path joining)."""
    probs = []
    try:
        d = json.loads(text)
    except json.JSONDecodeError as e:
        return None, [Finding("schema.json", FAIL, f"line {line}: not valid JSON ({e.msg})",
                              "fix or remove the line", examples=[line])]
    if not isinstance(d, dict):
        return None, [Finding("schema.json", FAIL, f"line {line}: not a JSON object", "one object per line",
                              examples=[line])]
    for std, own in rule.field_map.items():          # a manifest that names the fields differently
        if std not in d and own in d:
            d[std] = d[own]
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        return None, [Finding("schema.required", FAIL, f"line {line}: missing {', '.join(missing)}",
                              "every row needs path, duration and transcript", examples=[line])]
    try:
        dur = float(d["duration"])
        start = float(d.get("start") or 0.0)
    except (TypeError, ValueError):
        return None, [Finding("schema.types", FAIL, f"line {line}: duration / start not numeric", "fix the row",
                              examples=[line])]
    if not (dur > 0) or start < 0:
        probs.append(Finding("schema.duration", FAIL, f"line {line}: duration {dur} / start {start} not valid",
                             "duration must be > 0 and start >= 0", examples=[line]))
    if not isinstance(d["transcript"], str) or not d["transcript"].strip():
        probs.append(Finding("schema.transcript", FAIL, f"line {line}: empty transcript", "fix or drop the row",
                             examples=[line]))
    words = d.get("words")
    if words is not None and (not isinstance(words, list) or any(not isinstance(w, dict) for w in words)):
        probs.append(Finding("schema.words", FAIL, f"line {line}: words is not a list of objects",
                             'use [{"word", "start", "end"}]', examples=[line]))
        words = None
    p = str(d["path"])
    audio = p if Path(p).is_absolute() else str(base / p)
    lat = d.get("latents_file")
    row = Row(line=line, path=p, audio=audio, duration=dur, transcript=str(d["transcript"]), start=start,
              words=words, latents_file=lat, latents=(None if not lat else lat if Path(lat).is_absolute()
                                                     else str(base / lat)),
              lang=rule.lang(d, p), corpus=rule.corpus(d, p),
              extra={k: v for k, v in d.items() if k not in REQUIRED + ("words", "start", "latents_file")})
    return row, probs


def load(path: str, rule: GroupRule | None = None, limit: int | None = None) -> tuple:
    """(rows, schema findings) of a manifest; ``limit`` stops after that many lines."""
    rule = rule or GroupRule()
    base = Path(path).resolve().parent
    rows, probs = [], []
    with open(path, encoding="utf-8") as f:
        for i, text in enumerate(f, 1):
            if limit is not None and i > limit:
                break
            if not text.strip():
                continue
            r, p = parse_line(text, i, base, rule)
            probs += p
            if r is not None:
                rows.append(r)
    probs += path_base_findings([(r.line, r.path) for r in rows], base)
    return rows, merge_findings(probs)


def path_base_findings(entries: list, base: Path, cwd: Path | None = None, keep: int = 5) -> list:
    """FAIL findings for relative paths whose meaning depends on the working directory (reads file metadata).

    stit resolves a relative path against the manifest's directory. A consumer that resolves it against its working
    directory instead finds other files, or none: a manifest that "works" from one directory and fails from another.
    Two cases are hard integrity failures, because the data a run sees then depends on where it was started:
    ``integrity.path_cwd_only`` (the file exists from the working directory, not from the manifest's directory) and
    ``integrity.path_ambiguous`` (both exist and are different files). ``entries``: [(line, path as written)]."""
    import os
    cwd = Path(cwd or os.getcwd()).resolve()
    if cwd == Path(base).resolve():
        return []
    only, amb = [], []
    for line, p in entries:
        if not p or Path(p).is_absolute():
            continue
        a, b = Path(base) / p, cwd / p
        ea, eb = a.exists(), b.exists()
        if eb and not ea:
            only.append(f"line {line}: {p}")
        elif ea and eb:
            try:
                if not os.path.samefile(a, b):
                    amb.append(f"line {line}: {p}")
            except OSError:
                pass
    out = []
    if only:
        out.append(Finding("integrity.path_cwd_only", FAIL,
                           f"{len(only)} relative paths exist only from the current working directory, not from the "
                           f"manifest's directory: the manifest works when started from one directory and fails "
                           f"from another", "write absolute paths, or paths relative to the manifest's directory",
                           examples=only[:keep], value=len(only)))
    if amb:
        out.append(Finding("integrity.path_ambiguous", FAIL,
                           f"{len(amb)} relative paths name different files from the manifest's directory and from "
                           f"the current working directory", "write absolute paths, or paths relative to the "
                           "manifest's directory", examples=amb[:keep], value=len(amb)))
    return out


def merge_findings(found: list, keep: int = 5) -> list:
    """One finding per (check, group, level), with a count and the first ``keep`` examples (pure)."""
    by: dict = {}
    for f in found:
        k = (f.check, f.group, f.level)
        if k not in by:
            by[k] = Finding(f.check, f.level, f.message, f.action, f.kind, f.group, 0, f.threshold, [])
        g = by[k]
        g.value += 1
        g.examples += [e for e in f.examples if len(g.examples) < keep]
    out = []
    for g in by.values():
        if g.value > 1:
            g.message = f"{g.value} rows: {g.message} (first example)"
        out.append(g)
    return out


def select(rows: Iterable[Row], per_group: int | None = None, by: Callable = lambda r: r.lang,
           langs: set | None = None) -> list:
    """The first ``per_group`` rows of each group in manifest order (repeats included) (pure)."""
    count: Counter = Counter()
    out = []
    for r in rows:
        g = by(r)
        if langs and g not in langs:
            continue
        if per_group is not None and count[g] >= per_group:
            continue
        count[g] += 1
        out.append(r)
    return out


def unique(rows: Iterable[Row]) -> list:
    """The first row of each distinct utterance (pure)."""
    seen, out = set(), []
    for r in rows:
        if r.key not in seen:
            seen.add(r.key)
            out.append(r)
    return out


def duplicates(rows: list) -> list:
    """Repeated utterances (INFO: weighted manifests repeat rows on purpose) and the same utterance with conflicting
    transcripts or durations (FAIL) (pure)."""
    by = defaultdict(list)
    for r in rows:
        by[r.key].append(r)
    rep = {k: v for k, v in by.items() if len(v) > 1}
    out = []
    if rep:
        out.append(Finding("manifest.repeated_rows", INFO,
                           f"{len(rep)} utterances appear more than once ({sum(len(v) for v in rep.values())} lines);"
                           " expected in a weighted manifest", "check the repeat factors match the intended weights",
                           kind="info", value=len(rep), examples=[v[0].path for v in list(rep.values())[:3]]))
    bad = [v for v in rep.values() if len({(x.transcript, round(x.duration, 3)) for x in v}) > 1]
    if bad:
        out.append(Finding("manifest.conflicting_duplicates", FAIL,
                           f"{len(bad)} utterances repeat with different transcript or duration",
                           "one utterance must have one label; regenerate the manifest", value=len(bad),
                           examples=[f"lines {[x.line for x in v][:4]}" for v in bad[:3]]))
    return out


def overlap(train: list, valid: list) -> list:
    """Train / validation overlap: the same utterance in both (FAIL) and the same text in both (WARNING) (pure)."""
    tk = {r.key for r in train}
    same = [r for r in valid if r.key in tk]
    out = []
    if same:
        out.append(Finding("split.audio_overlap", FAIL, f"{len(same)} validation rows are also training rows",
                           "remove them from one split; validation on training audio measures nothing",
                           group="valid", value=len(same), examples=[r.path for r in same[:5]]))
    tt = {" ".join(r.transcript.split()) for r in train}
    txt = [r for r in valid if r.key not in tk and " ".join(r.transcript.split()) in tt]
    if txt:
        out.append(Finding("split.text_overlap", WARNING,
                           f"{len(txt)} validation rows share their transcript with a training row (other audio)",
                           "acceptable for read-speech corpora with prompts read by many speakers; avoid for "
                           "intelligibility evaluation", kind="statistical", group="valid", value=len(txt),
                           examples=[r.path for r in txt[:5]]))
    tl, vl = {r.lang for r in train}, {r.lang for r in valid}
    if vl - tl:
        out.append(Finding("split.valid_only_language", WARNING,
                           f"languages only in validation: {sorted(vl - tl)}", "check the split",
                           kind="statistical", group="valid"))
    if tl - vl:
        out.append(Finding("split.untested_language", WARNING,
                           f"languages with no validation row: {sorted(tl - vl)}",
                           "validation loss says nothing about them", kind="statistical", group="valid"))
    return out
