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
    fm = dict(x.split("=", 1) for x in (getattr(a, "field_map", None) or "").split(",") if "=" in x)
    return GroupRule(lang_field=tuple(a.lang_field.split(",")) if a.lang_field else (),
                     corpus_field=tuple(a.corpus_field.split(",")) if a.corpus_field else (),
                     lang_regex=tuple(a.lang_regex or ()), corpus_regex=tuple(a.corpus_regex or ()), lang_map=m,
                     field_map=fm)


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
    g.add_argument("--field-map", help="read standard fields from other names: path=audio,transcript=ipa "
                   "(only where the standard field is absent)")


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


TRAINING_CONTRACT_NOTE = """prompt-target training contract of a voice-prompted TTS manifest (read-only).

Every row's prompt-target relation is classified: overlapping (the prompt is the target audio, or inside its
interval), continuation (prompt = start of a recording, target = the rest), independent_same_speaker,
different_speaker, reversed_segments, no_prompt, unknown (never a pass). Also checked: continuation boundaries (gap,
prompt duration; a cut inside speech is an energy ESTIMATE), target transcript consistency (HEURISTICS, WARNING at
most), speaker identity, and the relation classes of every role per language (a role whose languages are built
differently is flagged). Policy backbone: overlapping and different_speaker FAIL; unknown NOT_MEASURED."""


COVERAGE_LOSS_NOTE = """coverage lost by a manifest clean-up (read-only; label counts and declared durations).

Per language, BEFORE vs AFTER: rows, distinct rows, UNIQUE hours (distinct (path, start) rows, never weighted),
speakers, phone inventory and tokens per phone (segmentation contract stit.ipa-seg/1), contrast pairs (default:
marked phones whose plain base is in the inventory; plus --pair), and segments that leave the vocabulary.
Defaults (stit.coverage_loss.CFG, engineering values, --config to change): FAIL when a language loses > 50 % of its
unique hours, a language / phone / contrast member / vocabulary segment disappears; WARNING > 20 % hours or speakers
lost, a contrast member under 20 tokens, a phone losing > 50 % of its tokens. Hours without a duration in the rows
and no audio access are NOT MEASURED. Run it before any training on a cleaned manifest."""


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

    oa = _sub(sub, "observe-audio", "EXPERIMENTAL: audio-only observations of generated audio (level, silence, "
              "timing, cap, voice prompt) from a generation manifest (stit.generation/0)")
    oa.add_argument("manifest", help="generation manifest JSONL {item, system, seed, audio, ipa, lang, ...}")
    oa.add_argument("--obs-out", required=True, help="observations JSONL (stit.observation/0) to write")
    oa.add_argument("--root", help="resolve relative paths against this directory (default: the manifest's)")
    oa.add_argument("--config", help="JSON of threshold overrides (stit.genaudio.CFG)")
    oa.add_argument("--filter", help="score only these item ids (file: one per line or a JSON list; or a "
                      "comma list); recorded in the report header")
    _output(oa)

    orc = _sub(sub, "observe-recognition", "EXPERIMENTAL: content observations (window match, first phone, extra "
               "material, PER, prompt leak, chance controls) from recognition records (stit.recognition/0)")
    orc.add_argument("manifest", help="generation manifest JSONL")
    orc.add_argument("--recognition", required=True, action="append", help="stit.recognition/0 JSONL (repeatable)")
    orc.add_argument("--obs-out", required=True)
    orc.add_argument("--root")
    orc.add_argument("--filter", help="score only these item ids (file: one per line or a JSON list; or a "
                      "comma list); recorded in the report header")
    _output(orc)

    cr = _sub(sub, "calibrate-recognition", "EXPERIMENTAL: calibration cells of the content measures from REAL "
              "recordings: clean false-positive rate and chance-level gap per language")
    cr.add_argument("manifest", help="manifest of real recordings in the generation format (system 'real')")
    cr.add_argument("--recognition", required=True, action="append")
    cr.add_argument("--registry-out", required=True)
    cr.add_argument("--max-fp", type=float, default=0.1)
    cr.add_argument("--min-chance-gap", type=float, default=0.3)
    cr.add_argument("--min-n", type=int, default=20)
    cr.add_argument("--root")
    cr.add_argument("--data", default="", help="what the real recordings are (recorded in the cells)")
    cr.add_argument("--leak-positive", help="the same recordings with their voice prompt planted before them "
                    "(stit.faults.prepend_echo), in the generation format: also writes prompt_leak_flag cells")
    _output(cr)

    rg = _sub(sub, "regress", "EXPERIMENTAL: baseline-vs-candidate regression gates for generated audio "
              "(PASS / WARN / FAIL / INCONCLUSIVE / UNSUPPORTED per gate, matched items and seeds)")
    rg.add_argument("manifest", help="generation manifest JSONL holding both systems")
    rg.add_argument("--candidate-system", required=True)
    rg.add_argument("--baseline-system", help="paired comparison against this system on matched keys")
    rg.add_argument("--spec", help="gate spec (stit.suite/0); default: stit.regress.default_spec()")
    rg.add_argument("--existing-langs", help="comma list: add the existing-language preservation gate")
    rg.add_argument("--recognition", action="append", help="stit.recognition/0 JSONL (repeatable)")
    rg.add_argument("--asr", action="append", help="stit.asr/0 JSONL of an orthographic ASR (repeatable)")
    rg.add_argument("--text-field", default="text", help="the requested text for ASR measures")
    rg.add_argument("--observations", action="append", help="extra observations JSONL from external runners")
    rg.add_argument("--registry", action="append", help="calibration registry JSON (repeatable, merged)")
    rg.add_argument("--config", help="JSON of stit.genaudio threshold overrides")
    rg.add_argument("--root")
    rg.add_argument("--obs-out", help="also write every observation used here")
    rg.add_argument("--exploratory", action="store_true", help="report every outcome, promote nothing (exit 0)")
    rg.add_argument("--cross-backbone", action="store_true", help="declare that candidate and baseline come from "
                    "different base models (required when their settings.base_model_sha256 differ)")
    rg.add_argument("--filter", help="score only these item ids (file: one per line or a JSON list; or a "
                      "comma list); recorded in the report header")
    rg.add_argument("--adaptation", choices=["backbone", "table", "none"], help="what the candidate changed. "
                    "backbone (also read from the candidate's settings.adaptation): content preservation (paired, "
                    "per language, vs the baseline), contrast preservation, completeness, prompt leakage, speaker "
                    "similarity and EOS calibration (short-utterance stratum) must all be measured, else "
                    "INCONCLUSIVE; uncalibrated languages are exploratory")
    rg.add_argument("--eos-short-phones", type=int, help="backbone adaptation: items of at most this many requested "
                    "phones form the mandatory short stratum of the EOS check (default 16, or the spec's "
                    "short_phones)")
    rg.add_argument("--eos-content-langs", help="comma list: restrict the default last-phone gate of the EOS check to "
                    "these languages (the recogniser's calibrated ones)")
    rg.add_argument("--acquired", help="acquired contrasts LANG:MARKED|UNMARKED,... (e.g. kab:ħ|h): contrast "
                    "preservation then requires a paired twin-confusion gate per contrast (\"twin\" in the spec)")
    _output(rg)

    oas = _sub(sub, "observe-asr", "EXPERIMENTAL: orthographic ASR observations (WER, CER, gross, empty, inserted "
               "head, prompt leak, missing / repeated endings) from stit.asr/0 records; never phone observations")
    oas.add_argument("manifest", help="generation-format manifest with the requested text")
    oas.add_argument("--asr", required=True, action="append", help="stit.asr/0 JSONL (repeatable)")
    oas.add_argument("--obs-out", required=True)
    oas.add_argument("--text-field", default="text")
    oas.add_argument("--root")
    oas.add_argument("--filter", help="score only these item ids (file: one per line or a JSON list; or a "
                      "comma list); recorded in the report header")
    _output(oas)

    cas = _sub(sub, "calibrate-asr", "EXPERIMENTAL: per-language cells of the ASR content flags from REAL recordings "
               "(clean false positives) and planted faults (sensitivity: cut tail, repeated tail, prepended echo)")
    cas.add_argument("manifest", help="real recordings (system real) and their faulted copies (field fault)")
    cas.add_argument("--asr", required=True, action="append")
    cas.add_argument("--registry-out", required=True)
    cas.add_argument("--max-fp", type=float, default=0.1)
    cas.add_argument("--min-rate", type=float, default=0.7)
    cas.add_argument("--min-n", type=int, default=10)
    cas.add_argument("--text-field", default="text")
    cas.add_argument("--root")
    _output(cas)

    acs = _sub(sub, "asr-consistency", "EXPERIMENTAL: manifest audio / transcript consistency from ASR (CER per row; "
               "rows above --max-cer are mismatch candidates to investigate)")
    acs.add_argument("manifest")
    acs.add_argument("--asr", required=True, action="append")
    acs.add_argument("--max-cer", type=float, default=0.5)
    acs.add_argument("--text-field", default="text")
    acs.add_argument("--root")
    _output(acs)

    acc = _sub(sub, "asr-cascade", "EXPERIMENTAL: two-model ASR cascade: select the first pass's uncertain items "
               "(--select-out) or measure how often the second model changes a flag (--second)")
    acc.add_argument("manifest")
    acc.add_argument("--asr", required=True, action="append", help="first-pass (small model) stit.asr/0")
    acc.add_argument("--select-out", help="write the uncertain rows (plus --control-share of the others) here")
    acc.add_argument("--control-share", type=float, default=0.0, help="share of certain rows added as a control")
    acc.add_argument("--second", action="append", help="second-pass (large model) stit.asr/0: compare")
    acc.add_argument("--text-field", default="text")
    acc.add_argument("--root")
    _output(acc)

    ap_ = _sub(sub, "align-phones", "EXPERIMENTAL: expected (G2P) vs observed (recognised) phones per generation: "
               "substitutions, omissions, insertions with times and confidences")
    ap_.add_argument("manifest")
    ap_.add_argument("--recognition", required=True, action="append")
    ap_.add_argument("--root")
    ap_.add_argument("--filter", help="score only these item ids (file: one per line or a JSON list; or a "
                      "comma list); recorded in the report header")
    _output(ap_)

    cv = _sub(sub, "contrast-validate", "EXPERIMENTAL: validate an acoustic cue / probe score on REAL speech "
              "(word bootstrap AUC, permutation null, unseen word, unseen speaker group) -> calibration cells")
    cv.add_argument("tokens", help="JSONL tokens {cls: marked|plain, value, word, corpus|speaker_group, context}")
    cv.add_argument("--evaluator", required=True, help="cue name (the evaluator is contrast_cue:<name>)")
    cv.add_argument("--measure", required=True)
    cv.add_argument("--lang", required=True)
    cv.add_argument("--feature", required=True, help="the contrast, e.g. retroflex:ɭ|l")
    cv.add_argument("--config-sha256")
    cv.add_argument("--weights-sha256")
    cv.add_argument("--min-auc-low", type=float, default=0.75)
    cv.add_argument("--min-bacc", type=float, default=0.7)
    cv.add_argument("--min-tokens", type=int, default=20)
    cv.add_argument("--config-selected-on", choices=["prespecified", "fit", "heldout"],
                    help="how the cue's configuration (e.g. probe layer) was chosen; heldout -> every cell rejected")
    cv.add_argument("--segmenter", help="package.module:function that located the tokens: a pair it cannot tell "
                    "apart is rejected (needs --pair)")
    cv.add_argument("--segmenter-path", help="directory put on sys.path for --segmenter")
    cv.add_argument("--pair", help="the contrast as MARKED|PLAIN, e.g. tˤ|t")
    cv.add_argument("--source", default="")
    cv.add_argument("--registry-out", required=True)
    _output(cv)

    sc = _sub(sub, "scan", "EXPERIMENTAL: cached, resumable acoustic-quality scan of training audio (level, active "
              "level, SNR estimate, clipping, silences, speech share) with parallel CPU workers")
    sc.add_argument("manifest")
    sc.add_argument("--out-dir", required=True, help="records.jsonl / progress.json / summary.json go here "
                    "(resumes when it exists)")
    sc.add_argument("--workers", type=int, default=1)
    sc.add_argument("--limit", type=int, help="read only the first N manifest lines")
    sc.add_argument("--progress-every", type=int, default=2000)
    sc.add_argument("--summary-only", action="store_true", help="rebuild summary.json from records.jsonl")
    _output(sc)
    _grouping(sc)

    at = _sub(sub, "atlas", "EXPERIMENTAL: phonetic exposure atlas (per phone and per class: tokens, languages, "
              "word-initial share; single-language and thin-support phones)")
    at.add_argument("manifest")
    at.add_argument("--weights", help="JSON {path: weight} (e.g. expected supervised draws per row)")
    at.add_argument("--lang-min", type=int, default=100, help="tokens for a language to count as support")
    at.add_argument("--thin", type=int, default=200)
    at.add_argument("--reference", help="another atlas / exposure JSON with a phones table: report the agreement")
    at.add_argument("--evidence", help="JSONL evidence rows for the acoustic (b) and generative (c) levels")
    at.add_argument("--registry", action="append", help="calibration registry the evidence cites (repeatable)")
    at.add_argument("--inventory-reference", help="curated reference inventory JSON (stit inventory format): flags "
                    "label symbols concentrated in a language whose reference does not list them")
    at.add_argument("--unique", action="store_true", help="count each (path, start) once (default: every row, "
                    "since a weighted manifest repeats rows on purpose and repetition is exposure)")
    _output(at)
    _grouping(at)

    pf = _sub(sub, "preflight", "EXPERIMENTAL: training-job preflight: hard integrity (paths, audio, duplicates, "
              "train/eval overlap, speaker separation, plan status) fails the job; labels, exposure and evaluator "
              "calibration are reported")
    pf.add_argument("manifest", help="training manifest")
    pf.add_argument("--valid", help="evaluation manifest")
    pf.add_argument("--plan", help="a plan JSON with a 'status' field (anything but PASS fails)")
    pf.add_argument("--speaker-field", default="speaker")
    pf.add_argument("--speaker-disjoint", default="*", help="comma list of languages whose eval speakers must not "
                    "train (default *: all; 'none' to skip)")
    pf.add_argument("--orthography", help="orthography / count rules for the label audit")
    pf.add_argument("--spelling-field", default="text")
    pf.add_argument("--readouts", help="JSON list of evaluator readouts the job will use (see stit.preflight)")
    pf.add_argument("--registry", action="append", help="calibration registry JSON (repeatable)")
    pf.add_argument("--exposure-langs", help="comma list: exposure for these languages only")
    pf.add_argument("--workers", type=int, default=1)
    _output(pf)
    _grouping(pf)

    cl = _sub(sub, "coverage-loss", "EXPERIMENTAL: what a manifest clean-up removed, per language: rows, unique "
              "hours, speakers, phone inventory, tokens per phone, contrast pairs, segments leaving the vocabulary",
              COVERAGE_LOSS_NOTE)
    cl.add_argument("before", help="manifest before the clean-up (JSONL)")
    cl.add_argument("after", help="manifest after the clean-up (JSONL)")
    cl.add_argument("--speaker-field", default="speaker")
    cl.add_argument("--pair", action="append", help="contrast pair MARKED|UNMARKED to audit in every language that "
                    "has both members before (repeatable, or a comma list), e.g. 'ħ|h'")
    cl.add_argument("--no-default-pairs", action="store_true", help="do not derive marked / unmarked pairs from the "
                    "inventory (tˤ|t, kʰ|k, aː|a, ...)")
    cl.add_argument("--manifest-only", action="store_true", help="read no audio: rows without a duration leave their "
                    "language's hours NOT MEASURED")
    cl.add_argument("--config", help="JSON overrides of stit.coverage_loss.CFG (thresholds, floors, levels)")
    _output(cl)
    _grouping(cl)

    tc = _sub(sub, "training-contract", "EXPERIMENTAL: prompt-target training contract of a voice-prompted TTS "
              "manifest", TRAINING_CONTRACT_NOTE)
    tc.add_argument("manifest", help="JSONL training or evaluation manifest")
    tc.add_argument("--policy", default="backbone", choices=["backbone", "evaluation"],
                    help="what each relation class means (default backbone: overlapping and different_speaker FAIL)")
    tc.add_argument("--allow", action="append", help="treat this relation class as allowed (INFO), recorded in the "
                    "report (repeatable; 'unknown' is refused)")
    tc.add_argument("--fields", help="field names: KEY=NAME[|NAME2],... with KEY in target, prompt, speaker, "
                    "prompt_speaker, language, transcript, prompt_transcript, prompt_start, prompt_end, "
                    "prompt_duration, target_start, target_end, duration, self_prompt, role, id")
    tc.add_argument("--manifest-only", action="store_true", help="read no audio: content identity, file durations "
                    "and the cut-in-speech estimate are reported NOT MEASURED")
    tc.add_argument("--rows-out", help="write every row's relation class and boundary facts here (JSONL)")
    tc.add_argument("--force", action="store_true", help="overwrite an existing --rows-out")
    tc.add_argument("--config", help="JSON overrides of stit.training_contract.CFG (gap, prompt range, ...)")
    _output(tc)

    sg = _sub(sub, "segmenter-check","EXPERIMENTAL: does a phone segmenter keep apart the phones the labels "
              "distinguish? FAIL when two labelled phones become the same segment (collapsed contrasts, lost marks, "
              "token counts)")
    sg.add_argument("--segmenter", help="package.module:function (str -> list of phones)")
    sg.add_argument("--segmenter-path", help="directory put on sys.path for --segmenter")
    sg.add_argument("--segmenter-cmd", help="a command: phones on stdin, space-separated segments on stdout")
    sg.add_argument("--atlas", action="append", help="an atlas / exposure JSON with a phones table (repeatable)")
    sg.add_argument("--manifest", action="append", help="an IPA manifest (repeatable; use --field-map)")
    sg.add_argument("--vs-contract", action="store_true", help="also report where the segmenter disagrees with the "
                    "STIT segmentation contract (stit.ipa-seg/1) on every labelled phone")
    _output(sg)
    _grouping(sg)

    rs = _sub(sub, "rescore-recognition", "EXPERIMENTAL: recompute phone error rates of an existing evaluation "
              "(results.json + per.json) from raw recogniser tokens under stit.ipa-seg/1; recogniser-blind marks are "
              "UNSUPPORTED; writes a new report")
    rs.add_argument("results", help="the evaluation's results.json (records, references)")
    rs.add_argument("--per", help="the original scorer's per.json (old numbers)")
    rs.add_argument("--recognition", required=True, action="append", help="stit.recognition/0 with raw tokens")
    rs.add_argument("--vocab", required=True, help="the recogniser's output inventory, one token per line")
    rs.add_argument("--reference-condition", help="report model-minus-this differences (e.g. teacher)")
    _output(rs)

    ca = _sub(sub, "capabilities", "list every diagnostic, runner, schema, suite and case with its status, inputs, "
              "outputs, optional dependencies and required calibration (use this before writing a new check)")
    ca.add_argument("--kind", help="command | module | runner | schema | suite | case")
    ca.add_argument("--status", help="stable | development-calibrated | experimental | research")
    ca.add_argument("--search", help="case-insensitive text to find in any field")
    _output(ca)

    sub.add_parser("profiles", help="list the model profiles and the rules they encode")
    return ap


def _inputs(a) -> list:
    keys = ("manifest", "valid", "a", "b", "spec", "candidate", "baseline", "reference", "pairs", "consumed",
            "phoible", "orthography", "tokmap", "exposure",
            "tokenizer", "file", "lock", "proposal", "records", "batches", "items", "attempted", "rows",
            "suite_file", "tokens", "plan", "readouts", "evidence", "inventory_reference", "results", "per",
            "vocab", "before", "after")
    flt = getattr(a, "filter", None)
    keys = keys + (("filter",) if flt and Path(flt).exists() else ())
    out = []
    for k in keys + ("atlas",):
        v = getattr(a, k, None)
        out += v if isinstance(v, list) else [v] if v else []
    reg = getattr(a, "registry", None)
    out += reg if isinstance(reg, list) else [reg] if reg else []
    for k in ("overlap", "partition_files", "runs", "recognition", "observations", "asr"):
        v = getattr(a, k, None)
        out += list(v) if isinstance(v, list) else []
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
    if rep["verdict"] == "INFO":                  # an information-only report (scan, atlas, exploratory runs)
        return 0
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
    except KeyboardInterrupt as e:
        print(f"stit: interrupted ({e})", file=sys.stderr)
        return 130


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
    if a.cmd in ("observe-asr", "calibrate-asr", "asr-consistency", "asr-cascade"):
        return _asr(a)
    if a.cmd in ("observe-audio", "observe-recognition", "calibrate-recognition", "regress", "align-phones",
                 "contrast-validate"):
        return _genaudio(a)
    if a.cmd == "scan":
        from . import scan as SC
        if a.summary_only:
            rep = SC.summarize(SC.load_records(a.out_dir))
        else:
            rep = SC.scan(a.manifest, a.out_dir, a.workers, _rule(a), a.limit, progress_every=a.progress_every,
                          log=lambda m: print(m, file=sys.stderr, flush=True))
        rep.update(tool="stit", kind="scan", verdict="INFO", manifest=a.manifest)
        KIND_TEXT.setdefault("scan", lambda rep, T: T([{"lang": k, "rows": v["rows"], "errors": v["errors"],
                                                        "hours": v["hours"],
                                                        "active_p50": v["dist"]["active_level_dbfs"].get("p50"),
                                                        "snr_p50": v["dist"]["snr_db_est"].get("p50"),
                                                        "near_silent": v["flags"]["near_silent"]["n"],
                                                        "clipped": v["flags"]["clipped"]["n"],
                                                        "low_snr": v["flags"]["low_snr"]["n"]}
                                                       for k, v in rep["by_lang"].items()],
                                                      ["lang", "rows", "errors", "hours", "active_p50", "snr_p50",
                                                       "near_silent", "clipped", "low_snr"]))
        return _emit(rep, a)
    if a.cmd == "atlas":
        from . import atlas as AT
        from . import calibration
        ev = [json.loads(x) for x in Path(a.evidence).read_text(encoding="utf-8").splitlines() if x.strip()] \
            if a.evidence else None
        reg = calibration.merge(*[calibration.load(p) for p in a.registry]) if a.registry else None
        ref = {k: v for k, v in AT.read_json(a.inventory_reference).items() if not k.startswith("_")} \
            if a.inventory_reference else None
        rep = AT.build(AT.stream(a.manifest, _rule(a), unique=a.unique), AT.read_json(a.weights) if a.weights
                       else None, a.lang_min, a.thin, evidence=ev, registry=reg, reference=ref)
        rep["params"]["rows"] = "unique (path, start)" if a.unique else "every manifest row (repeats are exposure)"
        if a.reference:
            rep["comparison"] = AT.compare(rep, AT.read_json(a.reference))
        rep["manifest"] = a.manifest
        KIND_TEXT.setdefault("atlas", AT.text_lines)
        return _emit(rep, a)
    if a.cmd == "preflight":
        from . import calibration
        from . import preflight as PF
        sd = "*" if a.speaker_disjoint == "*" else set() if a.speaker_disjoint == "none" else \
            set(a.speaker_disjoint.split(","))
        reg = calibration.merge(*[calibration.load(p) for p in a.registry]) if a.registry else None
        rep = PF.run(a.manifest, a.valid, _rule(a), a.speaker_field, sd, a.plan, a.orthography, a.spelling_field,
                     json.loads(Path(a.readouts).read_text(encoding="utf-8")) if a.readouts else None, reg,
                     a.exposure_langs.split(",") if a.exposure_langs else None, a.workers)
        KIND_TEXT.setdefault("preflight", PF.text_lines)
        code = _emit(rep, a)
        return 1 if rep["hard_fail"] else code
    if a.cmd == "coverage-loss":
        from . import coverage_loss as CL
        cfg = json.loads(Path(a.config).read_text()) if a.config else None
        rep = CL.run(a.before, a.after, _rule(a), a.speaker_field, audio=not a.manifest_only,
                     pairs=CL.parse_pairs(a.pair), use_default_pairs=not a.no_default_pairs, cfg=cfg)
        KIND_TEXT.setdefault("coverage_loss", CL.text_lines)
        return _emit(rep, a)
    if a.cmd == "training-contract":
        from . import training_contract as tcm
        fm = dict(x.split("=", 1) for x in (a.fields or "").split(",") if "=" in x)
        cfg = json.loads(Path(a.config).read_text()) if a.config else None
        if a.rows_out and Path(a.rows_out).exists() and not a.force:
            raise ValueError(f"{a.rows_out} exists: refusing to overwrite (pass --force)")
        rep, cls = tcm.run(a.manifest, fm, a.policy, a.allow, audio=not a.manifest_only, cfg=cfg)
        if a.rows_out:
            tcm.write_rows(cls, a.rows_out, force=a.force)
            rep["rows_out"] = a.rows_out
        KIND_TEXT.setdefault("training_contract", tcm.text_lines)
        return _emit(rep, a)
    if a.cmd == "segmenter-check":
        import collections
        import shlex

        from . import atlas as AT
        from . import segcheck as SG
        if not (a.segmenter or a.segmenter_cmd):
            raise ValueError("segmenter-check needs --segmenter or --segmenter-cmd")
        inv = collections.Counter()
        for p in a.atlas or []:
            for ph, v in AT.read_json(p)["phones"].items():
                inv[ph] += int(v.get("tokens", 0))
        for p in a.manifest or []:
            inv.update(SG.inventory_from_manifest({"ipa": r["ipa"]} for r in AT.stream(p, _rule(a))))
        if not inv:
            raise ValueError("segmenter-check needs --atlas or --manifest")
        seg = SG.command_segmenter(shlex.split(a.segmenter_cmd)) if a.segmenter_cmd else _segmenter(a)
        rep = SG.check(seg, dict(inv), a.segmenter or a.segmenter_cmd)
        if a.vs_contract:
            from .segmentation import CONTRACT
            rep["vs_contract"] = {"contract": CONTRACT, **SG.contract_diff(seg, sorted(inv))}
        KIND_TEXT.setdefault("segmenter_check", SG.text_lines)
        return _emit(rep, a)
    if a.cmd == "rescore-recognition":
        from . import recognition as RC
        from . import rescore as RS
        recs = [x for p in a.recognition for x in RC.load(p)]
        vocab = [x.strip() for x in Path(a.vocab).read_text(encoding="utf-8").splitlines() if x.strip()]
        rep = RS.rescore(json.loads(Path(a.results).read_text(encoding="utf-8")),
                         json.loads(Path(a.per).read_text(encoding="utf-8")) if a.per else None, recs, vocab,
                         a.reference_condition)
        rep["manifest"] = a.results
        KIND_TEXT.setdefault("rescore", RS.text_lines)
        return _emit(rep, a)
    if a.cmd == "capabilities":
        from . import capabilities
        KIND_TEXT.setdefault("capabilities", capabilities.text_lines)
        rep = capabilities.report(kind=a.kind, status=a.status, query=a.search)
        return _emit(rep, a)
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


def _genaudio(a) -> int:
    """Generated-audio observations, recognition comparison and regression gates (experimental)."""
    import collections

    from . import calibration, genaudio, observation, recognition, regress
    if a.cmd == "contrast-validate":
        from . import contrast
        toks = _rows(a.tokens)
        for t in toks:
            if "corpus" not in t and "speaker_group" in t:
                t["corpus"] = t["speaker_group"]
        ev = contrast.evaluator(a.evaluator, a.config_sha256, a.weights_sha256)
        reg = contrast.validate(toks, ev, a.measure, a.lang, a.feature, min_tokens=a.min_tokens,
                                min_auc_low=a.min_auc_low, min_bacc=a.min_bacc, source=a.source,
                                selected_on=a.config_selected_on,
                                segmenter=_segmenter(a) if a.segmenter else None,
                                pair=tuple(a.pair.split("|")) if a.pair else None)
        Path(a.registry_out).write_text(json.dumps(reg, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
        KIND_TEXT.setdefault("contrast_validate", lambda rep, T: T(rep["cells"], ["context", "status", "auc",
                                                                                  "ci95", "null_p99", "unseen_word",
                                                                                  "unseen_group"]))
        cells = [{"context": c["scope"]["condition"] or "*", "status": c["status"],
                  "auc": (c["tests"].get("real_speech") or {}).get("auc"),
                  "ci95": (c["tests"].get("real_speech") or {}).get("ci95"),
                  "null_p99": (c["tests"].get("wrong_label") or {}).get("p99"),
                  "unseen_word": (c["tests"].get("unseen_word") or {}).get("worse"),
                  "unseen_group": (c["tests"].get("unseen_corpus") or {}).get("worse")} for c in reg["cells"]]
        rep = {"tool": "stit", "kind": "contrast_validate", "cells": cells, "registry_out": a.registry_out,
               "verdict": PASS if any(c["status"] == "validated" for c in cells) else WARNING}
        return _emit(rep, a)
    cfg = json.loads(Path(a.config).read_text()) if getattr(a, "config", None) else None
    only = genaudio.item_filter(getattr(a, "filter", None))
    rows, fs = genaudio.load(a.manifest, a.root, only)
    if only is not None and not rows:
        raise ValueError(f"--filter selected no item of {a.manifest}")
    recs = [x for p in (getattr(a, "recognition", None) or []) for x in recognition.load(p)]
    if a.cmd == "align-phones":
        by = {(r["system"], r["item"]): r for r in recs}
        items = []
        for r in rows:
            x = by.get((r["system"], r["key"]))
            if x is None or x.get("status", "MEASURED") != "MEASURED":
                continue
            c = recognition.compare(r.get("target_ipa") or r.get("ipa") or "", x)
            items.append({"key": r["key"], "system": r["system"], "lang": r.get("lang"), **c})
        KIND_TEXT.setdefault("align_phones", lambda rep, T: T(
            [{"key": i["key"], "system": i["system"], **i["counts"]} for i in rep["items"][:60]],
            ["key", "system", "n", "sub", "del", "ins", "per"]))
        rep = {"tool": "stit", "kind": "align_phones", "items": items, "findings": [f.to_dict() for f in fs],
               "verdict": PASS, "note": "expected_g2p is what the system was told; observed_recognition is what "
                                        "the recogniser emitted; neither is ground truth"}
        return _emit(rep, a)
    if a.cmd == "observe-recognition":
        o = recognition.observe(rows, recs)
        observation.dump(o, a.obs_out)
        c = collections.Counter(f"{x['system']}|{x['measure']}|{x['status']}" for x in o)
        rep = {"tool": "stit", "kind": "observe", "counts": dict(c), "observations": len(o),
               "evaluators": observation.identities(o), "verdict": PASS, "obs_out": a.obs_out,
               "findings": [f.to_dict() for f in fs]}
        KIND_TEXT.setdefault("observe", lambda rep, T: [f"{k}: {v}" for k, v in sorted(rep["counts"].items())])
        return _emit(rep, a)
    if a.cmd == "calibrate-recognition":
        reg = recognition.calibrate(rows, recs, max_fp=a.max_fp, min_chance_gap=a.min_chance_gap, min_n=a.min_n,
                                    source=f"stit calibrate-recognition {Path(a.manifest).name} {a.data}".strip())
        if a.leak_positive:
            pos, pfs = genaudio.load(a.leak_positive, a.root)
            fs += pfs
            reg = calibration.merge(reg, recognition.calibrate_leak(
                [r for r in rows if r.get("voice_prompt")], pos, recs,
                source=f"stit calibrate-recognition --leak-positive {Path(a.leak_positive).name}"))
        Path(a.registry_out).write_text(json.dumps(reg, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
        cells = [{"lang": c["scope"]["lang"], "measure": c["measure"], "status": c["status"],
                  "clean_fp": (c["tests"].get("clean_fp") or {}).get("rate"),
                  "chance_gap": (c["tests"].get("chance") or {}).get("gap"), "n": (c["tests"].get("clean_fp") or
                                                                                  {}).get("n"),
                  "sensitivity": (c["tests"].get("sensitivity") or {}).get("rate")}
                 for c in reg["cells"]]
        KIND_TEXT.setdefault("calibrate_recognition", lambda rep, T: T(rep["cells"], ["lang", "measure", "status",
                                                                                      "n", "clean_fp",
                                                                                      "chance_gap",
                                                                                      "sensitivity"]))
        rep = {"tool": "stit", "kind": "calibrate_recognition", "cells": cells, "registry_out": a.registry_out,
               "verdict": PASS}
        return _emit(rep, a)
    o, per_row = genaudio.observe(rows, cfg)
    fs += genaudio.integrity_findings(rows, per_row)
    if a.cmd == "observe-audio":
        observation.dump(o, a.obs_out)
        c = collections.Counter(f"{x['system']}|{x['measure']}|{x['status']}" for x in o
                                if isinstance(x["value"], bool) or x["status"] != "MEASURED")
        from .verdict import overall
        rep = {"tool": "stit", "kind": "observe", "counts": dict(c), "observations": len(o),
               "evaluators": observation.identities(o), "obs_out": a.obs_out, "findings": [f.to_dict() for f in fs]}
        rep["verdict"] = overall(rep["findings"])
        KIND_TEXT.setdefault("observe", lambda rep, T: [f"{k}: {v}" for k, v in sorted(rep["counts"].items())])
        return _emit(rep, a)
    o += recognition.observe(rows, recs)
    if getattr(a, "asr", None):
        from . import asrtext
        o += asrtext.observe(rows, [x for p in a.asr for x in asrtext.load(p)], ref_field=a.text_field)
    for p in getattr(a, "observations", None) or []:
        o += observation.load(p)
    if a.obs_out:
        observation.dump(o, a.obs_out)
    spec = S_load(a.spec) if a.spec else regress.default_spec(a.existing_langs.split(",") if a.existing_langs
                                                                else None)
    reg = calibration.merge(*[calibration.load(p) for p in a.registry]) if a.registry else None
    systems = [a.candidate_system] + ([a.baseline_system] if a.baseline_system else [])
    unknown = sorted({s for s in systems} - {r["system"] for r in rows})
    if unknown:
        raise ValueError(f"no generation of system(s) {unknown} in {a.manifest}")
    rows_s = [r for r in rows if r["system"] in systems]
    bases = {sy: sorted({str((r.get("settings") or {}).get("base_model_sha256")) for r in rows_s
                         if r["system"] == sy and (r.get("settings") or {}).get("base_model_sha256")})
             for sy in systems}
    cross = len(systems) == 2 and bases[systems[0]] and bases[systems[1]] and bases[systems[0]] != bases[systems[1]]
    if cross and not a.cross_backbone:
        raise ValueError(f"candidate and baseline come from different base models ({bases}): a cross-backbone "
                         "comparison must be declared with --cross-backbone, never obtained by dropping the check")
    uni = genaudio.attempted(rows_s)
    declared = sorted({str((r.get("settings") or {}).get("adaptation")) for r in rows_s
                       if r["system"] == a.candidate_system and (r.get("settings") or {}).get("adaptation")})
    adaptation = a.adaptation or (declared[0] if len(declared) == 1 else None)
    if "backbone" in declared and adaptation != "backbone":
        raise ValueError(f"the candidate's settings declare a backbone adaptation ({declared}): its readout must "
                         "meet the backbone-adaptation requirements; --adaptation cannot switch them off")
    if adaptation not in (None,) + regress.ADAPTATION_KINDS:
        raise ValueError(f"settings.adaptation {adaptation!r}: expected one of {regress.ADAPTATION_KINDS}")
    rep = regress.run(spec, [x for x in o if x["system"] in systems], uni, reg, a.candidate_system,
                      a.baseline_system, a.exploratory, genaudio.matching(rows_s, systems), adaptation,
                      a.eos_short_phones, a.acquired,
                      a.eos_content_langs.split(",") if a.eos_content_langs else None)
    rep["comparison"] = {"type": "cross-backbone (declared)" if a.cross_backbone else "same backbone"
                         if any(bases.values()) else "base model not recorded", "base_models": bases,
                         "filter": sorted(only)[:50] if only is not None else None,
                         "filter_items": len(only) if only is not None else None}
    rep["findings"] = [f.to_dict() for f in fs]
    if not a.exploratory and any(f.level == "FAIL" for f in fs):
        rep["verdict"] = "FAIL"
    KIND_TEXT.setdefault("regress", regress.text_lines)
    rep["manifest"] = a.manifest
    return _emit(rep, a)


def _asr(a) -> int:
    """Orthographic ASR measures, calibration and manifest consistency (experimental)."""
    import collections

    from . import asrtext, genaudio, observation
    rows, fs = genaudio.load(a.manifest, a.root, genaudio.item_filter(getattr(a, "filter", None)))
    recs = [x for p in a.asr for x in asrtext.load(p)]
    if a.cmd == "observe-asr":
        o = asrtext.observe(rows, recs, ref_field=a.text_field)
        observation.dump(o, a.obs_out)
        c = collections.Counter(f"{x['system']}|{x['measure']}|{x['status']}" for x in o)
        rep = {"tool": "stit", "kind": "observe", "counts": dict(c), "observations": len(o),
               "evaluators": observation.identities(o), "obs_out": a.obs_out, "verdict": PASS,
               "findings": [f.to_dict() for f in fs]}
        KIND_TEXT.setdefault("observe", lambda rep, T: [f"{k}: {v}" for k, v in sorted(rep["counts"].items())])
        return _emit(rep, a)
    if a.cmd == "calibrate-asr":
        clean = [r for r in rows if not r.get("fault")]
        faulty = [r for r in rows if r.get("fault")]
        reg = asrtext.calibrate(clean, faulty, recs, a.max_fp, a.min_rate, a.min_n,
                                source=f"stit calibrate-asr {Path(a.manifest).name}")
        Path(a.registry_out).write_text(json.dumps(reg, indent=1, sort_keys=True, ensure_ascii=False) + "\n",
                                        encoding="utf-8")
        cells = [{"lang": c["scope"]["lang"], "measure": c["measure"], "status": c["status"],
                  "n": (c["tests"].get("clean_fp") or {}).get("n"),
                  "clean_fp": (c["tests"].get("clean_fp") or {}).get("rate"),
                  "sensitivity": (c["tests"].get("sensitivity") or {}).get("rate"),
                  "fault": (c["tests"].get("sensitivity") or {}).get("fault")} for c in reg["cells"]]
        KIND_TEXT.setdefault("calibrate_asr", lambda rep, T: T(rep["cells"], ["lang", "measure", "status", "n",
                                                                             "clean_fp", "sensitivity", "fault"]))
        rep = {"tool": "stit", "kind": "calibrate_asr", "cells": cells, "registry_out": a.registry_out,
               "verdict": PASS, "findings": [f.to_dict() for f in fs]}
        return _emit(rep, a)
    if a.cmd == "asr-cascade":
        import hashlib
        first = {(x["system"], x["item"]): x for x in recs}
        rep = {"tool": "stit", "kind": "asr_cascade", "findings": [f.to_dict() for f in fs], "verdict": "INFO"}
        if a.select_out:
            sel, ctl, why = [], [], collections.Counter()
            for r in rows:
                w = asrtext.uncertain(r, first.get((r["system"], r["key"])), ref_field=a.text_field)
                for x in w:
                    why[x.split(" ")[0] if not x.startswith("CER") else "near_threshold"] += 1
                h = int(hashlib.sha256(r["key"].encode()).hexdigest(), 16) % 10000 / 10000
                if w:
                    sel.append(r)
                elif h < a.control_share:
                    ctl.append(r)
            keep = {"line", "key", "audio_resolved", "prompt_resolved"}
            Path(a.select_out).write_text("".join(json.dumps({k: v for k, v in r.items() if k not in keep},
                                                             ensure_ascii=False) + "\n" for r in sel + ctl),
                                          encoding="utf-8")
            rep.update(rows=len(rows), uncertain=len(sel), control=len(ctl), reasons=dict(why),
                       share_uncertain=round(len(sel) / max(1, len(rows)), 4), select_out=a.select_out)
        if a.second:
            second = [x for p in a.second for x in asrtext.load(p)]
            rep["comparison"] = asrtext.cascade_compare(rows, recs, second, a.text_field)
        KIND_TEXT.setdefault("asr_cascade", lambda rep, T: [json.dumps({k: v for k, v in rep.items() if k in (
            "rows", "uncertain", "control", "share_uncertain", "reasons", "comparison")}, ensure_ascii=False)])
        return _emit(rep, a)
    res = asrtext.consistency(rows, recs, a.max_cer, a.text_field)
    from .verdict import Finding
    for c in res["candidates"][:20]:
        fs.append(Finding("asr.transcript_mismatch_candidate", "INFO", f"{c['key']} ({c['lang']}): CER {c['cer']}",
                          "listen: a wrong transcript, a wrong file, or a recogniser failure (check the language's "
                          "calibration)", kind="info", group=c["lang"]))
    rep = {"tool": "stit", "kind": "asr_consistency", **res, "findings": [f.to_dict() for f in fs],
           "verdict": "INFO"}
    KIND_TEXT.setdefault("asr_consistency", lambda rep, T: T([{"lang": k, **v} for k, v in
                                                              rep["languages"].items()],
                                                             ["lang", "n", "median_cer", "candidates"]))
    return _emit(rep, a)


def _segmenter(a):
    from .segcheck import load
    return load(a.segmenter, getattr(a, "segmenter_path", None))


def S_load(path: str) -> dict:
    from .suite import load
    return load(path)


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
