"""Command line of stit, the Speech Training Integrity Toolkit (read-only on datasets, CPU only).

Exit codes (every command):
  0  PASS or WARNING (WARNING: read the findings, training may proceed)
  1  FAIL or NOT_MEASURED (hard integrity violation, failed gate, changed lock, metric without data)
  2  HOLD (a statistical deviation large enough that a person must decide before training or promotion)
  3  usage or input error (bad arguments, unreadable input file)
"""
from __future__ import annotations

import argparse
import importlib
import json
import sys
from pathlib import Path

from . import __version__
from .manifest import GroupRule
from .report import KIND_TEXT, header, render, write_json
from .verdict import EXIT_CODES, PASS, WARNING

EPILOG = """exit codes: 0 PASS/WARNING, 1 FAIL/NOT_MEASURED, 2 HOLD, 3 usage error.
Silence and speech boundaries are energy estimates, not listening checks.
Every command is read-only on the data; files are written only where --out / --out-dir / --cache point."""

NOT_PARAMS = {"cmd", "out", "format", "quiet", "workers", "cache", "out_dir", "force", "suite_out"}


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
    g.add_argument("--corpus-field", default="corpus,source", help="row fields holding the corpus (comma list)")
    g.add_argument("--lang-regex", action="append", help="regex on the path, group 1 = language (repeatable)")
    g.add_argument("--corpus-regex", action="append", help="regex on the path, group 1 = corpus (repeatable)")
    g.add_argument("--lang-map", action="append", help="rename a language: FROM=TO (repeatable)")


def _output(p: argparse.ArgumentParser, out_help: str = "write the JSON report here") -> None:
    g = p.add_argument_group("output")
    g.add_argument("--out", help=out_help)
    g.add_argument("--format", choices=["text", "json", "md"], default="text",
                   help="what is printed on stdout (default text; the --out file is always JSON)")
    g.add_argument("--quiet", action="store_true", help="print nothing on stdout (exit code only)")


class _Parser(argparse.ArgumentParser):
    """argparse exits 2 on usage errors; 2 means HOLD here, so usage errors exit 3."""

    def error(self, message):
        self.print_usage(sys.stderr)
        raise _UsageError(f"{self.prog}: error: {message}")


class _UsageError(Exception):
    pass


EOSFIX_NOTE = """propose corrected EOS target ends (Pocket TTS; read-only, never edits a manifest).

The proposal removes a documented dataset risk (trailing non-speech in the trained EOS target). It is NOT a model
repair: in a matched +1000-step recovery run (MEASURED), training on corrected targets did not reduce the
free-running no-EOS cap rate; checkpoint-to-checkpoint variance dominated. Check proposals by listening and ASR, and
gate models on free-running evaluations."""


SUPERVISION_NOTE = """effective supervision exposure: what survives each stage from manifest to loss.

Stages are reported by the caller (a trainer-side hook, a loader replay or a model adapter): nominal -> sampled ->
cut / cropped -> tokenized -> loss_masked -> effective. Each stage's counts and seconds are shown per language,
corpus and length bucket; a group that disappears is FAIL, a share that moves is WARNING / HOLD. These measure
exposure; they do not show that a lower exposure causes a capability gap."""

EOSPOS_NOTE = """Pocket TTS: which batch rows received an EOS positive.

Upstream rule (VERIFIED in the trainer): the EOS positive of a row is frame n (its target length) inside a mask of
the batch's padded length T, so the longest row of every batch, and every row tied with it, gets none; a row cropped
to max_duration must get none. Input: target lengths of real batches (a trainer hook, or a faithful loader replay).
That missing positives under-train long endings is a HYPOTHESIS; test it with a matched arm."""


def _sub(sub, name: str, help: str, description: str | None = None) -> argparse.ArgumentParser:
    return sub.add_parser(name, help=help, description=description or help, epilog=EPILOG,
                          formatter_class=argparse.RawDescriptionHelpFormatter)


def build_parser() -> argparse.ArgumentParser:
    ap = _Parser(prog="stit", description="Speech Training Integrity Toolkit: profile, validate, "
                                 "lock and gate speech training data (read-only, CPU).", epilog=EPILOG,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--version", action="version", version=f"stit {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True, metavar="COMMAND")

    p = _sub(sub, "profile", "model-agnostic integrity, audio and alignment profile of a manifest")
    p.add_argument("manifest")
    p.add_argument("--valid", help="validation manifest (integrity + train/valid overlap)")
    p.add_argument("--per-lang", type=int, help="measure only the first N lines per language")
    p.add_argument("--limit", type=int, help="read only the first N manifest lines")
    p.add_argument("--workers", type=int, default=1, help="processes for file reads (does not change results)")
    p.add_argument("--cache", help="cache file for per-file measurements (keyed by path, mtime, size, parameters)")
    p.add_argument("--no-audio", action="store_true", help="headers only: no level / silence measurement")
    p.add_argument("--require-alignment", action="store_true", help="unaligned rows are FAIL")
    p.add_argument("--expect-sr", help="comma list of expected sample rates")
    p.add_argument("--latents-frame-rate", type=float,
                   help="check latents frame counts: frames per second (12.5 for Pocket TTS / Mimi)")
    p.add_argument("--latents-key", default="latents", help="tensor name in the safetensors file")
    p.add_argument("--latents-axis", type=int, default=0, help="frame axis of the latents tensor")
    p.add_argument("--no-rows", action="store_true", help="do not store per-row metrics (needed by compare)")
    _output(p)
    _grouping(p)

    v = _sub(sub, "validate", "validate against a model profile's training contract")
    v.add_argument("manifest")
    v.add_argument("--profile", default="pocket_tts_phonemic", help="see `stit profiles`")
    v.add_argument("--valid", help="validation manifest")
    v.add_argument("--per-lang", type=int, help="first N aligned lines per language, manifest order")
    v.add_argument("--langs", help="comma list of languages to check")
    v.add_argument("--limit", type=int, help="read only the first N manifest lines")
    v.add_argument("--seed", type=int, default=0, help="seed of the prompt-cut draw (trainer RNG replica)")
    v.add_argument("--expect-shares", help="intended line share per language: JSON file or en=0.5,sw=0.5")
    v.add_argument("--workers", type=int, default=1, help="processes for file reads (does not change results)")
    v.add_argument("--cache", help="cache file for per-file integrity facts")
    _output(v)
    _grouping(v)

    c = _sub(sub, "compare", "distribution shift between two profile reports")
    c.add_argument("a", help="profile report JSON (reference)")
    c.add_argument("b", help="profile report JSON (new)")
    c.add_argument("--by", default="lang", choices=["lang", "corpus"])
    _output(c)

    g = _sub(sub, "gate", "promotion gate of a candidate's metric JSON (baseline optional), or with --overlap the "
             "recurrence of per-item failures across runs")
    g.add_argument("--spec", help="gate spec JSON (see examples/gates_pocket_native.json)")
    g.add_argument("--candidate", help="metric JSON of the candidate checkpoint")
    g.add_argument("--baseline", help="metric JSON of the baseline checkpoint (relative gates)")
    g.add_argument("--level", default="full", choices=["light", "full"])
    g.add_argument("--ema-decay", type=float, help="the candidate is an EMA milestone resumed from the parent's EMA")
    g.add_argument("--ema-steps", type=int, help="steps since the resume (WARNING when decay^steps > 0.5)")
    g.add_argument("--overlap", nargs="+", metavar="RUN",
                   help="per-item result files {item: failed_bool}: pairwise Jaccard and overlap vs chance")
    g.add_argument("--suite-min-failed", type=int, help="with --overlap: items failed in >= K runs form the suite")
    g.add_argument("--suite-out", help="with --overlap: write the recurring hard-case suite JSON here")
    g.add_argument("--attempted", help="with --overlap: the attempted items (see `stit universe`); an item without a "
                   "result stays in every comparison")
    g.add_argument("--missing-as", default="failed", choices=["failed", "unknown"],
                   help="with --attempted: an item without a result is a failure (default) or unknown")

    ei = _sub(sub, "ema-inertia", "parent weight left in an EMA after n steps (decay^n)")
    ei.add_argument("--decay", type=float, required=True)
    ei.add_argument("--steps", required=True, help="comma list, e.g. 250,500,1000")
    _output(ei)
    _output(g)

    ph = _sub(sub, "phonemes", "phoneme inventory / coverage / exposure of an IPA manifest")
    ph.add_argument("manifest")
    ph.add_argument("--reference", help="JSON {lang: [phones]}")
    ph.add_argument("--consumed", help="JSON {lang: samples} or a stit telemetry .jsonl file")
    ph.add_argument("--pairs", help="JSON [[ipa a, ipa b], ...] contrast pairs that must stay distinct")
    ph.add_argument("--tokenizer", help="a Hugging Face tokenizer.json: characters without a piece of their own "
                    "(byte fallback: WARNING / HOLD; unknown token: FAIL)")
    ph.add_argument("--min-utts", type=int, default=20)
    _output(ph)
    _grouping(ph)

    iv = _sub(sub, "inventory", "EXPERIMENTAL: phonetic inventory discrepancy audit of IPA labels (INFO / "
              "INVESTIGATE only)")
    iv.add_argument("manifest")
    iv.add_argument("--reference", help="curated reference JSON {lang: {phonemes, tones, allophones, notation, "
                    "unwritten, dialectal, complete, source}}")
    iv.add_argument("--phoible", help="PHOIBLE-format CSV read in place (never copied); needs --iso")
    iv.add_argument("--iso", help="our code -> ISO 639-3: JSON file or ha=hau,zu=zul")
    iv.add_argument("--orthography", help="JSON {lang: {rules: [{g, expect, cite}]}}: documented expectations")
    iv.add_argument("--tokmap", help="JSON {phone_pieces, trained, lang_pieces} made with the real tokenizer")
    iv.add_argument("--exposure", help="JSON {path: weight | [weight per IPA word]} (e.g. expected supervised "
                    "suffix draws after text dropout)")
    iv.add_argument("--spelling-field", default="transcript_orig")
    iv.add_argument("--min-utts", type=int, default=20)
    _output(iv)
    _grouping(iv)

    t = _sub(sub, "telemetry", "read a stit.telemetry/1 JSONL file")
    t.add_argument("file")
    t.add_argument("--expect-shares", help="intended consumed share per language: JSON file or en=0.5,sw=0.5")
    t.add_argument("--auc-drop", type=float, default=0.05)
    _output(t)

    lk = _sub(sub, "lock", "write a sha256 lock of manifests (and optionally the files they reference)")
    lk.add_argument("manifests", nargs="+")
    lk.add_argument("--assets", default="none", choices=["none", "stat", "sha256"],
                    help="referenced audio / latents: not recorded, sizes, or sha256 (reads every byte)")
    lk.add_argument("--out", required=True, help="lock file to write (refuses to overwrite unless --force)")
    lk.add_argument("--force", action="store_true", help="overwrite an existing lock file")
    lk.add_argument("--quiet", action="store_true")

    vf = _sub(sub, "verify", "re-check a lock written by `stit lock` (exit 1 on any change)")
    vf.add_argument("lock")
    _output(vf)

    ex = _sub(sub, "export-worst", "worst N rows per check and language, for listening (Pocket TTS profile)")
    ex.add_argument("manifest")
    ex.add_argument("--out-dir", required=True, help="new directory for worst.json (and clips/ with --clips)")
    ex.add_argument("--n", type=int, default=10, help="rows per check and language")
    ex.add_argument("--per-lang", type=int, help="first N aligned lines per language, manifest order")
    ex.add_argument("--langs", help="comma list of languages")
    ex.add_argument("--limit", type=int, help="read only the first N manifest lines")
    ex.add_argument("--seed", type=int, default=0, help="seed of the prompt-cut draw")
    ex.add_argument("--proposal", help="a `stit eos-fix` proposal JSON: also export its largest shifts")
    ex.add_argument("--clips", action="store_true",
                    help="also write short WAV clips (on the data host only; never commit them)")
    ex.add_argument("--workers", type=int, default=1, help="processes for file reads (does not change results)")
    _output(ex, "also write the report here (OUT_DIR/worst.json is always written)")
    _grouping(ex)

    ef = _sub(sub, "eos-fix", "propose corrected EOS target ends (Pocket TTS; read-only, never edits a manifest)",
              EOSFIX_NOTE)
    ef.add_argument("manifest")
    ef.add_argument("--limit", type=int, help="read only the first N manifest lines")
    ef.add_argument("--floor-db", type=float, default=50.0,
                    help="speech floor below the row's loudest frame (default 50; v1's 45 is superseded)")
    ef.add_argument("--safety", type=float, default=0.25,
                    help="seconds kept after the estimated speech end (default 0.25; v1's 0.15 is superseded)")
    ef.add_argument("--min-shift", type=float, default=0.2, help="smallest correction proposed (seconds)")
    ef.add_argument("--word-margin-db", type=float, default=30.0,
                    help="the removed span must stay this far below the last word's peak")
    ef.add_argument("--workers", type=int, default=1, help="processes for file reads (does not change results)")
    _output(ef, "write the proposal JSON here")
    _grouping(ef)

    su = _sub(sub, "supervision", "effective supervision exposure: what survives each stage from manifest to loss",
              SUPERVISION_NOTE)
    su.add_argument("records", help="JSONL stage records {stage, lang, corpus, seconds | frames, count, drop}")
    su.add_argument("--stages", help="comma list in pipeline order (default: order of first appearance)")
    su.add_argument("--reference", help="stage the last stage's shares are compared with (default: the first)")
    su.add_argument("--bucket-edges", default="2,5,10,20", help="length bucket edges in seconds (comma list)")
    su.add_argument("--frame-rate", type=float, help="frames per second, for records that give frames")
    su.add_argument("--warn-ratio", type=float, default=0.8, help="share ratio last/reference below this: WARNING")
    su.add_argument("--hold-ratio", type=float, default=0.5, help="share ratio below this: HOLD")
    su.add_argument("--over-ratio", type=float, default=2.0, help="share ratio above this: WARNING")
    su.add_argument("--min-count", type=int, default=1, help="groups with fewer reference records are not judged")
    _output(su)

    ep = _sub(sub, "eos-positives", "Pocket TTS: which batch rows received an EOS positive (longest-row and crop "
              "rules of the upstream trainer)", EOSPOS_NOTE)
    ep.add_argument("batches", help="JSONL batches {frames, cropped, lang, corpus, T} or telemetry 'batch' events")
    ep.add_argument("--frame-rate", type=float, default=12.5)
    ep.add_argument("--bucket-edges", default="50,100,150,200,250,300", help="target-length bucket edges, frames")
    ep.add_argument("--max-frames", type=int, help="rows at this length count as cropped when 'cropped' is absent")
    ep.add_argument("--warn", type=float, default=0.05, help="share of complete rows without a positive: WARNING")
    ep.add_argument("--hold", type=float, default=0.25, help="share of complete rows without a positive: HOLD")
    ep.add_argument("--min-rows", type=int, default=20, help="groups with fewer complete rows are not judged")
    _output(ep)

    em = _sub(sub, "eos-margin", "EOS margin at a verified speech end and first-crossing time, per language and "
              "length, censoring kept explicit")
    em.add_argument("items", help="JSONL items {key, lang, logits, speech_end (verified, or null), capped}")
    em.add_argument("--threshold", type=float, default=-1.0, help="analysis threshold on the stop logit")
    em.add_argument("--decoder-threshold", type=float, help="the threshold the generation used (default: same)")
    em.add_argument("--window", type=float, default=1.0, help="seconds after the verified end for the margin")
    em.add_argument("--tolerance", type=float, default=0.1, help="a crossing this long before the end is premature")
    em.add_argument("--frame-rate", type=float, default=12.5)
    em.add_argument("--bucket-edges", default="5,10,15,20", help="length bucket edges in seconds")
    em.add_argument("--min-n", type=int, default=10, help="groups with fewer verified items are not judged")
    _output(em)

    pa = _sub(sub, "partitions", "refuse overlapping evaluation partitions (fit / calibration / final): shared "
              "text or audio clip is FAIL")
    pa.add_argument("partition_files", nargs="+", metavar="PARTITION", help="JSONL or JSON item lists, in role order")
    pa.add_argument("--names", help="comma list of role names (default: the file names)")
    pa.add_argument("--fields", default="text,clip,prompt", help="item fields that must not be shared")
    _output(pa)

    un = _sub(sub, "universe", "failure rates over the attempted items: a missing result stays in the denominator")
    un.add_argument("runs", nargs="+", metavar="RUN", help="per-item result files {item: failed_bool}")
    un.add_argument("--attempted", required=True, help="attempted items: JSON list, {key: group} or JSONL {key, lang}")
    un.add_argument("--missing-as", default="failed", choices=["failed", "unknown"])
    _output(un)

    ob = _sub(sub, "observe-text", "EXPERIMENTAL: content observations (missing tail, prefix truncation, tail repeat) "
              "from ASR rows {item, system, lang, condition, ref, hyp, failed?}")
    ob.add_argument("rows", help="JSONL or JSON list of ASR rows")
    ob.add_argument("--obs-out", required=True, help="observations JSONL (stit.observation/0) to write")
    ob.add_argument("--asr", required=True, help="the recogniser that wrote the transcripts: NAME@VERSION[#WEIGHTS_SHA]"
                    "[+NORMALISER@VERSION] (part of the evaluator identity)")
    _output(ob)

    st = _sub(sub, "selftest-text", "EXPERIMENTAL: fault-inject a text check on clean transcripts and write its "
              "calibration cell (clean false positives + sensitivity at the operating strength)")
    st.add_argument("rows", help="clean ASR rows (e.g. the real recordings' transcripts): {ref, hyp, lang?}")
    st.add_argument("--measure", default="tail_missing", choices=["tail_missing", "tail_repeat"])
    st.add_argument("--strengths", default="0.1,0.2,0.3,0.4,0.5", help="planted fault strengths")
    st.add_argument("--operating", type=float, default=0.2, help="the strength the calibration cell declares")
    st.add_argument("--max-fp", type=float, default=0.02)
    st.add_argument("--min-rate", type=float, default=0.8)
    st.add_argument("--data", default="", help="what the clean rows are (recorded in the cell)")
    st.add_argument("--asr", required=True, help="the recogniser of the clean transcripts (format of observe-text)")
    st.add_argument("--pooled", action="store_true", help="also write a pooled cell (marked with its languages)")
    st.add_argument("--registry-out", required=True, help="calibration registry (stit.calibration/0) to write")
    _output(st)

    su = _sub(sub, "suite", "EXPERIMENTAL: run a declarative capability suite (stit.suite/0) on observations")
    su.add_argument("suite_file", metavar="SUITE")
    su.add_argument("--candidate", required=True, help="candidate observations JSONL")
    su.add_argument("--baseline", help="baseline observations JSONL (paired comparison)")
    su.add_argument("--attempted", help="attempted items JSONL {item, lang, condition}: the denominators")
    su.add_argument("--registry", help="calibration registry JSON")
    su.add_argument("--cand-system")
    su.add_argument("--base-system")
    _output(su)

    sub.add_parser("profiles", help="list the model profiles and the rules they encode")
    return ap


def _inputs(a) -> list:
    keys = ("manifest", "valid", "a", "b", "spec", "candidate", "baseline", "reference", "pairs", "consumed",
            "phoible", "orthography", "tokmap", "exposure",
            "tokenizer", "file", "lock", "proposal", "records", "batches", "items", "attempted", "rows",
            "suite_file", "registry")
    out = [getattr(a, k) for k in keys if getattr(a, k, None)]
    for k in ("overlap", "partition_files", "runs"):
        out += list(getattr(a, k, None) or [])
    s = getattr(a, "expect_shares", None)
    if s and Path(s).exists():
        out.append(s)
    return out


def _overlap(a) -> int:
    from .recurrence import hard_case_suite, load_run, overlap
    from .report import sha256_file
    from .verdict import INFO, WARNING, Finding, overall
    runs = {p: load_run(p) for p in a.overlap}
    if len(runs) < 2:
        raise ValueError("--overlap needs at least two run files")
    fs = []
    universe = None
    if a.attempted:
        from .universe import complete, load_attempted
        att = load_attempted(a.attempted)
        universe = {"attempted": len(att), "missing_as": a.missing_as,
                    "missing_results": {p: sum(1 for k in att if k not in r) for p, r in runs.items()}}
        runs = {p: complete(att, r, a.missing_as) for p, r in runs.items()}
    elif len({frozenset(r) for r in runs.values()}) > 1:
        fs.append(Finding("overlap.universe_incomplete", WARNING,
                          "the runs evaluated different item sets; pairs use shared items only, so an item missing "
                          "from a run (failed generation, no audio) drops out silently",
                          "pass --attempted with the attempted item list so missing results stay in the comparison",
                          kind="statistical"))
    else:
        fs.append(Finding("overlap.universe_unchecked", WARNING,
                          "no attempted list: the runs cover the same items, but an item that produced no result in "
                          "every run (for example the same failed generation) is invisible to this comparison",
                          "pass --attempted with the attempted item list so missing results stay in the comparison",
                          kind="statistical"))
    rep = {"tool": "stit", "version": __version__, "kind": "overlap", **overlap(runs)}
    if universe:
        rep["universe"] = universe
    ratios = [p["observed_over_chance"] for p in rep["pairs"] if p["observed_over_chance"] is not None]
    if ratios:
        hi = sorted(ratios)[len(ratios) // 2]
        lv = WARNING if hi >= 2 else INFO
        fs.append(Finding("overlap.recurring_failures", lv,
                          f"failed items overlap {min(ratios)}-{max(ratios)}x chance across {len(ratios)} run pairs "
                          f"(median {hi}x)", "failures recur on the same items: compare checkpoints on matched "
                          "items (same text, prompt, seed) and track a recurring hard-case suite; a rate change on a "
                          "different item set is not a checkpoint change", kind="statistical" if lv == WARNING
                          else "info", value=hi, threshold=2))
    if a.suite_min_failed:
        suite = hard_case_suite(runs, a.suite_min_failed)
        suite["schema"] = "stit.hard_cases/1"
        suite["runs"] = [{"path": p, "sha256": sha256_file(p)} for p in runs]
        rep["suite"] = {k: suite[k] for k in ("rule", "k", "n_runs", "items_evaluated", "suite_size")}
        if a.suite_out:
            Path(a.suite_out).parent.mkdir(parents=True, exist_ok=True)
            Path(a.suite_out).write_text(json.dumps(suite, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                         encoding="utf-8")
    rep["findings"] = [f.to_dict() for f in fs]
    rep["verdict"] = overall(fs)
    a.manifest = None
    return _emit(rep, a)


def _tok(path: str) -> dict:
    from .tokenizer import load
    return load(path)


def _emit(rep: dict, a, profile=None) -> int:
    params = {k: v for k, v in vars(a).items() if k not in NOT_PARAMS}
    rep["header"] = header(a.cmd, params, _inputs(a), profile)
    write_json(rep, getattr(a, "out", None))
    if not getattr(a, "quiet", False):
        print(render(rep, getattr(a, "format", "text")))
    return EXIT_CODES.get(rep["verdict"], 1)


def main(argv=None) -> int:
    try:
        a = build_parser().parse_args(argv)
    except _UsageError as e:
        print(e, file=sys.stderr)
        return 3
    try:
        return _run(a)
    except (OSError, ValueError, KeyError) as e:
        print(f"stit: error: {e}", file=sys.stderr)
        return 3


def _run(a) -> int:
    from .export import text_lines as export_text
    from .profiles.pocket_eos_fix import text_lines as eosfix_text
    KIND_TEXT.setdefault("eos_fix", eosfix_text)
    KIND_TEXT.setdefault("export_worst", export_text)
    for kind, mod in (("supervision", "supervision"), ("eos_positives", "profiles.pocket_eos_positives"),
                      ("eos_margin", "eos_margin"), ("partitions", "partitions"), ("universe", "universe")):
        if kind not in KIND_TEXT:
            KIND_TEXT[kind] = importlib.import_module(f"stit.{mod}").text_lines
    if a.cmd == "profiles":
        from .profiles import REGISTRY
        for name, p in REGISTRY.items():
            print(f"{name} (version {p.version}): {p.description}")
            for r in p.requirements:
                print(f"  - {r}")
        return 0
    if a.cmd == "profile":
        from .profile import run
        rep = run(a.manifest, valid=a.valid, rule=_rule(a), per_group=a.per_lang, limit=a.limit, workers=a.workers,
                  cache=a.cache, analyze=not a.no_audio, require_alignment=a.require_alignment,
                  expect_sr={int(x) for x in a.expect_sr.split(",")} if a.expect_sr else None,
                  keep_rows=not a.no_rows, latents_rate=a.latents_frame_rate, latents_key=a.latents_key,
                  latents_axis=a.latents_axis)
        return _emit(rep, a)
    if a.cmd == "validate":
        from .profiles import get
        prof = get(a.profile)
        rep = prof.validate(a.manifest, valid=a.valid, rule=_rule(a), per_lang=a.per_lang,
                            langs=set(a.langs.split(",")) if a.langs else None, seed=a.seed,
                            workers=a.workers, expect_shares=_shares(a.expect_shares), limit=a.limit, cache=a.cache)
        return _emit(rep, a, prof)
    if a.cmd == "compare":
        from .compare import compare_profiles
        rep = compare_profiles(json.loads(Path(a.a).read_text()), json.loads(Path(a.b).read_text()), a.by)
        return _emit(rep, a)
    if a.cmd == "gate" and a.overlap:
        return _overlap(a)
    if a.cmd == "gate":
        if not (a.spec and a.candidate):
            raise ValueError("gate needs --spec and --candidate (or --overlap RUN...)")
        from .gate import evaluate
        ema = {"decay": a.ema_decay, "steps": a.ema_steps} if a.ema_decay is not None and a.ema_steps is not None \
            else None
        rep = evaluate(json.loads(Path(a.spec).read_text()), json.loads(Path(a.candidate).read_text()),
                       json.loads(Path(a.baseline).read_text()) if a.baseline else None, a.level, ema=ema)
        return _emit(rep, a)
    if a.cmd == "ema-inertia":
        from .recurrence import EMA_PARENT_WARN, ema_table
        tab = ema_table(a.decay, [int(x) for x in a.steps.split(",")])
        rep = {"tool": "stit", "version": __version__, "kind": "ema_inertia", "decay": a.decay, "table": tab,
               "note": f"parent weight > {EMA_PARENT_WARN}: the EMA milestone mostly reflects the parent",
               "findings": [], "verdict": "PASS"}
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
                     contrast_pairs=[tuple(x) for x in json.loads(Path(a.pairs).read_text())] if a.pairs else None,
                     tokenizer=_tok(a.tokenizer) if a.tokenizer else None)
        rep["manifest"] = a.manifest
        if schema:
            rep["findings"] = [f.to_dict() for f in schema] + rep["findings"]
            from .verdict import overall
            rep["verdict"] = overall(rep["findings"])
        return _emit(rep, a)
    if a.cmd == "inventory":
        from . import manifest as mf
        from .inventory import audit, load_phoible, merge_references, text_lines
        KIND_TEXT.setdefault("inventory", text_lines)
        rows, schema = mf.load(a.manifest, _rule(a))
        expo = json.loads(Path(a.exposure).read_text()) if a.exposure else {}
        seen, items = set(), []
        for r in rows:
            if r.key in seen:
                continue
            seen.add(r.key)
            items.append({"lang": r.lang, "key": r.path, "ipa": r.transcript,
                          "spelling": (r.extra or {}).get(a.spelling_field), "weight": expo.get(r.path, 1.0)})
        refs = []
        if a.phoible:
            if not a.iso:
                raise ValueError("--phoible needs --iso")
            iso = json.loads(Path(a.iso).read_text()) if Path(a.iso).exists() else \
                dict(x.split("=", 1) for x in a.iso.split(","))
            refs.append(load_phoible(a.phoible, iso))
        def _data(path):                            # "_meta" and other "_" keys are notes, not languages
            return {k: v for k, v in json.loads(Path(path).read_text()).items() if not k.startswith("_")}
        if a.reference:
            refs.append(_data(a.reference))
        rep = audit(items, merge_references(*refs) if refs else None,
                    _data(a.orthography) if a.orthography else None,
                    json.loads(Path(a.tokmap).read_text()) if a.tokmap else None, min_utts=a.min_utts)
        rep["manifest"] = a.manifest
        if schema:
            rep["findings"] = [f.to_dict() for f in schema] + rep["findings"]
        _emit(rep, a)
        return 0
    if a.cmd == "telemetry":
        from .telemetry import read, summarize
        ev, bad = read(a.file)
        rep = summarize(ev, _shares(a.expect_shares), auc_drop=a.auc_drop, bad_lines=bad)
        rep["manifest"] = a.file
        return _emit(rep, a)
    if a.cmd == "lock":
        from .lock import make
        if Path(a.out).exists() and not a.force:
            raise ValueError(f"{a.out} exists; pass --force to replace it")
        lk = make(a.manifests, a.assets)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(lk, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
        if not a.quiet:
            n = sum(len(m.get("assets") or {}) for m in lk["manifests"])
            print(f"stit lock: {len(lk['manifests'])} manifests, {n} referenced files ({a.assets}) -> {a.out}")
        return 0
    if a.cmd == "verify":
        from .lock import verify
        return _emit(verify(json.loads(Path(a.lock).read_text(encoding="utf-8")), a.lock), a)
    if a.cmd == "export-worst":
        from .export import export_worst
        rep = export_worst(a.manifest, a.out_dir, n=a.n, rule=_rule(a), per_lang=a.per_lang,
                           langs=set(a.langs.split(",")) if a.langs else None, seed=a.seed, limit=a.limit,
                           workers=a.workers, proposal=a.proposal, clips=a.clips)
        code = _emit(rep, a)
        write_json(rep, str(Path(a.out_dir) / "worst.json"))
        return code
    if a.cmd == "eos-fix":
        from .profiles import get
        from .profiles.pocket_eos_fix import propose
        if a.out and Path(a.out).resolve() == Path(a.manifest).resolve():
            raise ValueError("--out must not be the manifest: stit never modifies a manifest")
        rep = propose(a.manifest, rule=_rule(a), limit=a.limit, workers=a.workers, floor_db=a.floor_db,
                      safety=a.safety, min_shift=a.min_shift, word_margin_db=a.word_margin_db)
        return _emit(rep, a, get("pocket_tts_phonemic"))
    if a.cmd == "supervision":
        from .supervision import funnel, load_records
        rep = funnel(load_records(a.records), stages=a.stages.split(",") if a.stages else None,
                     bucket_edges=_floats(a.bucket_edges), frame_rate=a.frame_rate, warn_ratio=a.warn_ratio,
                     hold_ratio=a.hold_ratio, over_ratio=a.over_ratio, min_count=a.min_count, reference=a.reference)
        rep["manifest"] = a.records
        return _emit(rep, a)
    if a.cmd == "eos-positives":
        from .profiles import get
        from .profiles.pocket_eos_positives import analyze, load_batches
        rep = analyze(load_batches(a.batches, a.max_frames), bucket_edges=[int(x) for x in _floats(a.bucket_edges)],
                      frame_rate=a.frame_rate, warn=a.warn, hold=a.hold, min_rows=a.min_rows)
        rep["manifest"] = a.batches
        return _emit(rep, a, get("pocket_tts_phonemic"))
    if a.cmd == "eos-margin":
        from .eos_margin import analyze, load
        rep = analyze(load(a.items), thr=a.threshold, frame_rate=a.frame_rate, window=a.window, tolerance=a.tolerance,
                      bucket_edges=_floats(a.bucket_edges), decoder_threshold=a.decoder_threshold, min_n=a.min_n)
        rep["manifest"] = a.items
        return _emit(rep, a)
    if a.cmd == "partitions":
        from .partitions import check, load
        names = a.names.split(",") if a.names else [Path(p).name for p in a.partition_files]
        if len(names) != len(a.partition_files) or len(set(names)) != len(names):
            raise ValueError("--names needs one distinct name per partition file")
        rep = check({n: load(p) for n, p in zip(names, a.partition_files)}, fields=tuple(a.fields.split(",")))
        return _emit(rep, a)
    if a.cmd in ("observe-text", "selftest-text", "suite"):
        return _research(a)
    if a.cmd == "universe":
        from .recurrence import load_run
        from .universe import load_attempted, report
        rep = report(load_attempted(a.attempted), {p: load_run(p) for p in a.runs}, a.missing_as)
        rep["manifest"] = a.attempted
        return _emit(rep, a)
    return 3


def _rows(path: str) -> list:
    txt = Path(path).read_text(encoding="utf-8").strip()
    return json.loads(txt) if txt.startswith("[") else [json.loads(x) for x in txt.splitlines() if x.strip()]


def _research(a) -> int:
    """The research-slice commands (docs/research/evaluation-slice.md)."""
    import collections

    from . import observation, selftest
    from . import suite as S
    from .calibration import load as load_reg
    KIND_TEXT.setdefault("suite", S.text_lines)
    KIND_TEXT.setdefault("observe", lambda rep, T: [f"{k}: {v}" for k, v in sorted(rep["counts"].items())])
    KIND_TEXT.setdefault("selftest", lambda rep, T: [json.dumps(rep["result"], sort_keys=True),
                                                     f"cell status: {rep['cell']['status']}"])
    if a.cmd == "observe-text":
        from .content import observe
        obs = observe(_rows(a.rows), upstream=_upstream(a.asr))
        observation.dump(obs, a.obs_out)
        c = collections.Counter(f"{o['system']}|{o['measure']}|{o['status']}" for o in obs)
        rep = {"tool": "stit", "kind": "observe", "counts": dict(c), "observations": len(obs),
               "evaluators": observation.identities(obs), "verdict": PASS, "obs_out": a.obs_out}
        return _emit(rep, a)
    if a.cmd == "selftest-text":
        rows = _rows(a.rows)
        reg = selftest.cells_by_lang(rows, a.measure, a.operating, a.max_fp, a.min_rate, _floats(a.strengths),
                                     upstream=_upstream(a.asr), data=a.data, pooled=a.pooled,
                                     source=f"stit selftest-text {Path(a.rows).name}")
        Path(a.registry_out).write_text(json.dumps(reg, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
        st = {c["scope"]["lang"]: c["status"] for c in reg["cells"]}
        nv = sum(v == "validated" for v in st.values())
        rep = {"tool": "stit", "kind": "selftest", "result": st, "cell": {"status": f"{nv} of {len(st)} validated"},
               "verdict": PASS if all(v == "validated" for v in st.values()) else WARNING}
        return _emit(rep, a)
    reg = load_reg(a.registry) if a.registry else None
    rep = S.evaluate(S.load(a.suite_file), observation.load(a.candidate),
                     observation.load(a.baseline) if a.baseline else None,
                     S.load_attempted(a.attempted) if a.attempted else None, reg, a.cand_system, a.base_system)
    return _emit(rep, a)


def _upstream(spec: str) -> list:
    """NAME@VERSION[#SHA][+NAME@VERSION...] -> [{name, version, weights_sha256}] (pure)."""
    out = []
    for part in spec.split("+"):
        name, _, rest = part.partition("@")
        ver, _, sha = rest.partition("#")
        if not name or not ver:
            raise ValueError(f"--asr {spec!r}: each part needs NAME@VERSION")
        out.append({"name": name, "version": ver, "weights_sha256": sha or None})
    return out


def _floats(s: str) -> list:
    return [float(x) for x in s.split(",") if x.strip()]


if __name__ == "__main__":
    sys.exit(main())
