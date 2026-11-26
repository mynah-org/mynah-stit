"""Command line: ``stit profile | validate | compare | gate | phonemes | telemetry | profiles``.

Exit codes: 0 = PASS or WARNING, 2 = HOLD (a person must decide), 1 = FAIL or NOT_MEASURED, 3 = usage error.
Every command is read-only on the dataset; outputs go only where --out / --cache point.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .manifest import GroupRule
from .report import text, write_json
from .verdict import EXIT_CODES


def _rule(a) -> GroupRule:
    m = dict(x.split("=", 1) for x in (a.lang_map or []))
    return GroupRule(lang_field=tuple(a.lang_field.split(",")) if a.lang_field else (),
                     corpus_field=tuple(a.corpus_field.split(",")) if a.corpus_field else (),
                     lang_regex=tuple(a.lang_regex or ()), corpus_regex=tuple(a.corpus_regex or ()), lang_map=m)


def _shares(s: str | None) -> dict | None:
    if not s:
        return None
    if Path(s).exists():
        return {k: float(v) for k, v in json.loads(Path(s).read_text()).items()}
    return {k: float(v) for k, v in (x.split("=", 1) for x in s.split(","))}


def _grouping(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("grouping (language / corpus of a row)")
    g.add_argument("--lang-field", default="lang,language", help="row fields holding the language (comma list)")
    g.add_argument("--corpus-field", default="corpus,source", help="row fields holding the corpus")
    g.add_argument("--lang-regex", action="append", help="regex on the path, group 1 = language (repeatable)")
    g.add_argument("--corpus-regex", action="append", help="regex on the path, group 1 = corpus (repeatable)")
    g.add_argument("--lang-map", action="append", help="rename a language: FROM=TO (repeatable)")


def _emit(rep: dict, a) -> int:
    write_json(rep, getattr(a, "out", None))
    if not getattr(a, "quiet", False):
        print(text(rep))
    return EXIT_CODES.get(rep["verdict"], 1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="stit", description="Speech Training Integrity Toolkit (read-only, CPU)")
    ap.add_argument("--version", action="version", version=f"stit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("profile", help="model-agnostic integrity + audio + alignment profile of a manifest")
    p.add_argument("manifest")
    p.add_argument("--valid", help="validation manifest (integrity + train/valid overlap)")
    p.add_argument("--per-lang", type=int, help="measure only the first N lines per language")
    p.add_argument("--limit", type=int, help="read only the first N manifest lines")
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--cache", help="cache file for per-file measurements (path+mtime+size keyed)")
    p.add_argument("--no-audio", action="store_true", help="headers only: no level / silence measurement")
    p.add_argument("--require-alignment", action="store_true", help="unaligned rows are FAIL")
    p.add_argument("--expect-sr", help="comma list of expected sample rates")
    p.add_argument("--no-rows", action="store_true", help="do not store per-row metrics (needed by compare)")
    p.add_argument("--out")
    p.add_argument("--quiet", action="store_true")
    _grouping(p)

    v = sub.add_parser("validate", help="validate against a model profile's training contract")
    v.add_argument("manifest")
    v.add_argument("--profile", default="pocket_tts_phonemic")
    v.add_argument("--valid")
    v.add_argument("--per-lang", type=int, help="first N aligned lines per language, manifest order")
    v.add_argument("--langs", help="comma list of languages to check")
    v.add_argument("--limit", type=int)
    v.add_argument("--seed", type=int, default=0, help="seed of the prompt-cut draw (trainer RNG replica)")
    v.add_argument("--expect-shares", help="intended line share per language: JSON file or en=0.5,sw=0.5")
    v.add_argument("--workers", type=int, default=1)
    v.add_argument("--cache")
    v.add_argument("--out")
    v.add_argument("--quiet", action="store_true")
    _grouping(v)

    c = sub.add_parser("compare", help="distribution shift between two profile reports")
    c.add_argument("a")
    c.add_argument("b")
    c.add_argument("--by", default="lang", choices=["lang", "corpus"])
    c.add_argument("--out")
    c.add_argument("--quiet", action="store_true")

    g = sub.add_parser("gate", help="promotion gate of a candidate's metric JSON (baseline optional)")
    g.add_argument("--spec", required=True)
    g.add_argument("--candidate", required=True)
    g.add_argument("--baseline")
    g.add_argument("--level", default="full", choices=["light", "full"])
    g.add_argument("--out")
    g.add_argument("--quiet", action="store_true")

    ph = sub.add_parser("phonemes", help="phoneme inventory / coverage / exposure of an IPA manifest")
    ph.add_argument("manifest")
    ph.add_argument("--reference", help="JSON {lang: [phones]}")
    ph.add_argument("--consumed", help="JSON {lang: samples} or a stit telemetry file")
    ph.add_argument("--pairs", help="JSON [[ipa a, ipa b], ...] contrast pairs that must stay distinct")
    ph.add_argument("--min-utts", type=int, default=20)
    ph.add_argument("--out")
    ph.add_argument("--quiet", action="store_true")
    _grouping(ph)

    t = sub.add_parser("telemetry", help="read a stit.telemetry/1 JSONL file")
    t.add_argument("file")
    t.add_argument("--expect-shares")
    t.add_argument("--auc-drop", type=float, default=0.05)
    t.add_argument("--out")
    t.add_argument("--quiet", action="store_true")

    sub.add_parser("profiles", help="list the model profiles")

    a = ap.parse_args(argv)
    try:
        return _run(a)
    except (OSError, ValueError, KeyError) as e:
        print(f"stit: error: {e}", file=sys.stderr)
        return 3


def _run(a) -> int:
    if a.cmd == "profiles":
        from .profiles import REGISTRY
        for name, p in REGISTRY.items():
            print(f"{name}: {p.description}")
            for r in p.requirements:
                print(f"  - {r}")
        return 0
    if a.cmd == "profile":
        from .profile import run
        rep = run(a.manifest, valid=a.valid, rule=_rule(a), per_group=a.per_lang, limit=a.limit, workers=a.workers,
                  cache=a.cache, analyze=not a.no_audio, require_alignment=a.require_alignment,
                  expect_sr={int(x) for x in a.expect_sr.split(",")} if a.expect_sr else None,
                  keep_rows=not a.no_rows)
        return _emit(rep, a)
    if a.cmd == "validate":
        from .profiles import get
        rep = get(a.profile).validate(a.manifest, valid=a.valid, rule=_rule(a), per_lang=a.per_lang,
                                      langs=set(a.langs.split(",")) if a.langs else None, seed=a.seed,
                                      workers=a.workers, expect_shares=_shares(a.expect_shares), limit=a.limit,
                                      cache=a.cache)
        return _emit(rep, a)
    if a.cmd == "compare":
        from .compare import compare_profiles
        rep = compare_profiles(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()), a.by)
        return _emit(rep, a)
    if a.cmd == "gate":
        from .gate import evaluate
        rep = evaluate(json.loads(Path(a.spec).read_text()), json.loads(Path(a.candidate).read_text()),
                       json.loads(Path(a.baseline).read_text()) if a.baseline else None, a.level)
        return _emit(rep, a)
    if a.cmd == "phonemes":
        from . import manifest as mf
        from .phonemes import report
        rows, schema = mf.load(a.manifest, _rule(a))
        consumed = None
        if a.consumed:
            if a.consumed.endswith(".jsonl"):
                from .telemetry import read, summarize
                ev, _ = read(a.consumed)
                consumed = summarize(ev)["exposure"]["by_lang"]
            else:
                consumed = json.loads(Path(a.consumed).read_text())
        rep = report([(r.lang, r.key, r.transcript) for r in rows],
                     reference=json.loads(Path(a.reference).read_text()) if a.reference else None,
                     consumed=consumed, min_utts=a.min_utts,
                     contrast_pairs=[tuple(x) for x in json.loads(Path(a.pairs).read_text())] if a.pairs else None)
        rep["manifest"] = a.manifest
        if schema:
            rep["findings"] = [f.to_dict() for f in schema] + rep["findings"]
            from .verdict import overall
            rep["verdict"] = overall(rep["findings"])
        return _emit(rep, a)
    if a.cmd == "telemetry":
        from .telemetry import read, summarize
        ev, bad = read(a.file)
        rep = summarize(ev, _shares(a.expect_shares), auc_drop=a.auc_drop, bad_lines=bad)
        rep["manifest"] = a.file
        return _emit(rep, a)
    return 3


if __name__ == "__main__":
    sys.exit(main())
