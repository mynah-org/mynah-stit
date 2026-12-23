"""Capability discovery: every command, module, runner, schema, suite and regression case of stit, as data (pure).

Run ``stit capabilities`` (``--format json`` for agents) BEFORE writing a new diagnostic: if a capability already
measures it, use or extend it; if a new defect, failure or evaluator weakness is found, turn it into a regression or
calibration case (``kind: case``) rather than a disposable script. The test suite checks that every CLI command, every
``stit.*`` schema identifier in the source and every runner script has an entry here, so the list cannot drift.

Fields of an entry:
    name          command name, module path, runner path, schema id, suite or case id
    kind          command | module | runner | schema | suite | case
    status        stable | development-calibrated | experimental | research (docs/capabilities.md)
    measures      what it measures or checks, in one sentence
    inputs        what it reads
    outputs       what it writes / returns
    optional_deps packages beyond numpy + soundfile ([] = core only)
    calibration   the calibration it needs before its output may support a decision
    invoke        how to run it
"""
from __future__ import annotations

from . import __version__

STABLE, DEVCAL, EXPERIMENTAL, RESEARCH = "stable", "development-calibrated", "experimental", "research"
KINDS = ("command", "module", "runner", "schema", "suite", "case")
NONE = "none (deterministic check or accounting)"


def _c(name, kind, status, measures, inputs, outputs, calibration=NONE, invoke="", deps=(), module=None, docs=None):
    return {"name": name, "kind": kind, "status": status, "measures": measures, "inputs": inputs, "outputs": outputs,
            "optional_deps": list(deps), "calibration": calibration, "invoke": invoke or (f"stit {name} --help"
                                                                                       if kind == "command" else ""),
            "module": module, "docs": docs}


CAPABILITIES = [
    # ------------------------------------------------------------------ stable commands
    _c("profile", "command", STABLE, "row integrity (audio, latents, alignments), duplicates, train / valid overlap, "
       "per-language level and energy-estimated silence statistics", "JSONL training manifest", "stit.report/1 JSON",
       module="stit.profile", docs="docs/architecture.md"),
    _c("validate", "command", STABLE, "a model profile's training contract (Pocket TTS rules) plus EOS-target data "
       "risk statistics", "training manifest", "stit.report/1 JSON", "statistical checks are development-calibrated "
       "on one project's corpora", module="stit.profiles"),
    _c("compare", "command", STABLE, "distribution shift between two profile reports (KS, PSI)", "two profile "
       "reports", "report JSON", module="stit.compare"),
    _c("gate", "command", STABLE, "promotion gate on metric JSON against thresholds / a baseline; with --overlap the "
       "recurrence of per-item failures (hypergeometric, exact McNemar)", "gate spec + metric JSON, or per-item run "
       "files", "report JSON", "the thresholds are the caller's", module="stit.gate"),
    _c("ema-inertia", "command", STABLE, "parent weight left in an EMA milestone (decay^steps)", "decay, steps",
       "report JSON", module="stit.recurrence"),
    _c("phonemes", "command", STABLE, "phone inventory, coverage, exposure, non-IPA characters, collapsed contrasts, "
       "tokenizer byte fallback of IPA labels", "IPA manifest, optional reference / consumed counts / tokenizer.json",
       "report JSON", module="stit.phonemes"),
    _c("telemetry", "command", STABLE, "consumed exposure per language and probe trends", "stit.telemetry/1 JSONL",
       "report JSON", module="stit.telemetry"),
    _c("lock", "command", STABLE, "sha256 lock of manifests and optionally referenced files", "manifests",
       "stit.lock/1 JSON", module="stit.lock"),
    _c("verify", "command", STABLE, "any byte change since a lock", "lock file", "report JSON", module="stit.lock"),
    _c("export-worst", "command", STABLE, "worst rows per check and language, for listening", "manifest",
       "worst.json (+ clips on the data host)", module="stit.export"),
    _c("eos-fix", "command", DEVCAL, "proposed EOS target ends where the energy says speech stopped earlier "
       "(read-only proposal)", "manifest", "proposal JSON", "energy estimate; v2 parameters set on one project",
       module="stit.profiles.pocket_eos_fix"),
    _c("supervision", "command", STABLE, "what survives each stage from manifest to loss, per language / corpus / "
       "length", "JSONL stage records", "report JSON", module="stit.supervision"),
    _c("eos-positives", "command", STABLE, "batch rows that received no EOS positive (Pocket TTS longest-row and crop "
       "rules)", "JSONL batches / telemetry", "report JSON", module="stit.profiles.pocket_eos_positives"),
    _c("eos-margin", "command", RESEARCH, "EOS margin at a verified speech end and first crossings, censoring explicit",
       "JSONL per-step stop logits", "report JSON", "speech ends must be verified; margins NOT VERIFIED as predictors",
       module="stit.eos_margin"),
    _c("partitions", "command", STABLE, "shared text / clip between fit, calibration and final partitions",
       "partition files", "report JSON", module="stit.partitions"),
    _c("universe", "command", STABLE, "failure rates over the attempted items (missing results stay in the "
       "denominator)", "attempted list + per-item runs", "report JSON", module="stit.universe"),
    _c("profiles", "command", STABLE, "the registered model profiles and their rules", "-", "text"),
    _c("preflight", "command", EXPERIMENTAL, "training-job preflight: hard integrity (schema, audio present and "
       "readable, cwd-dependent paths, duplicates, train / eval overlap, speaker separation, plan status) FAILS the "
       "job; label audit, exposure and evaluator-calibration status of the declared readouts are reported "
       "(uncalibrated readouts INCONCLUSIVE in advance)", "train / eval manifests, plan, rules, readouts, registry",
       "report JSON; exit 1 on a hard failure", "the readouts' cells decide what may be claimed",
       module="stit.preflight", docs="docs/regression.md"),
    _c("segmenter-check", "command", EXPERIMENTAL, "whether a phone segmenter (any callable or command) keeps apart "
       "the phones the labels distinguish: FAIL on collapsed contrasts (with lost marks and token counts) and on "
       "phones it deletes; --vs-contract lists where it disagrees with stit.ipa-seg/1", "segmenter + atlas / "
       "manifests", "report JSON", module="stit.segcheck",
       invoke="stit segmenter-check --segmenter pkg.mod:fn --atlas atlas.json", docs="docs/cases.md"),
    _c("rescore-recognition", "command", EXPERIMENTAL, "recompute phone error rates of an existing evaluation from "
       "raw recogniser tokens under stit.ipa-seg/1: old vs new per condition and language, model-minus-reference "
       "differences, exact rate per marked phone; recogniser-blind marks UNSUPPORTED", "results.json + per.json + "
       "stit.recognition/0 + recogniser vocabulary", "new report JSON (the original is never touched)",
       module="stit.rescore", docs="docs/regression.md"),
    _c("capabilities", "command", EXPERIMENTAL, "this list: every capability with status, inputs, outputs, "
       "dependencies and calibration", "-", "report JSON", invoke="stit capabilities --format json",
       module="stit.capabilities", docs="docs/consolidation.md"),
    # ------------------------------------------------------------------ experimental commands
    _c("inventory", "command", EXPERIMENTAL, "reference-inventory and ORTHOGRAPHY-RULE audit of IPA labels "
       "(dropped / substituted documented distinctions, unexpected phones, collapses, tokenizer facts) with exposure "
       "weights", "IPA manifest (+ spelling field), curated reference / PHOIBLE CSV, orthography rules, exposure "
       "weights", "stit.inventory/0 report (INFO findings with triage)", "categories are HYPOTHESIS unless cited",
       invoke="stit inventory MANIFEST --orthography RULES.json --spelling-field text --field-map "
       "path=audio,transcript=ipa,duration=duration", module="stit.inventory", docs="docs/cases.md"),
    _c("observe-text", "command", EXPERIMENTAL, "content observations (missing tail, prefix truncation, tail repeat) "
       "from ASR transcripts", "ASR rows {item, system, ref, hyp}", "stit.observation/0 JSONL",
       "a calibration cell per language (selftest-text)", module="stit.content"),
    _c("selftest-text", "command", EXPERIMENTAL, "fault-injected sensitivity and clean false positives of a text "
       "check", "clean ASR rows", "stit.calibration/0 registry", module="stit.selftest"),
    _c("suite", "command", EXPERIMENTAL, "a declarative capability suite over observations with denominators, "
       "calibration lookup and paired comparison", "stit.suite/0 + observations + attempted + registry",
       "report JSON", "every test's evaluator needs a validated cell (needs)", module="stit.suite"),
    _c("observe-audio", "command", EXPERIMENTAL, "audio-only observations of generated audio: integrity, empty / "
       "near-silent / quiet, clipping, lead / trail / internal silence, premature end, overlong, cap hits, voice "
       "prompt level / SNR, output-minus-prompt level", "stit.generation/0 manifest", "stit.observation/0 JSONL",
       "energy estimates; thresholds are engineering defaults", module="stit.genaudio", docs="docs/regression.md"),
    _c("observe-recognition", "command", EXPERIMENTAL, "content observations from a phone recogniser: best-window "
       "target match, first phone by position, extra material, PER, prompt leak, chance-level controls",
       "generation manifest + stit.recognition/0", "stit.observation/0 JSONL", "per-language cells from "
       "calibrate-recognition", module="stit.recognition", docs="docs/regression.md"),
    _c("calibrate-recognition", "command", EXPERIMENTAL, "whether the recogniser's content measures may be used per "
       "language: clean false-positive rate on real recordings and gap to the chance level",
       "real recordings in the generation format + their recognition", "stit.calibration/0 registry",
       module="stit.recognition"),
    _c("regress", "command", EXPERIMENTAL, "baseline-vs-candidate regression gates for generated audio with matched "
       "items / seeds, Clopper-Pearson and paired intervals; outcomes PASS / WARN / FAIL / INCONCLUSIVE / "
       "UNSUPPORTED; hard integrity separate; --exploratory", "generation manifest, recognition records, extra "
       "observations, gate spec, registry", "report JSON", "content / speaker gates need registry cells; the paired "
       "interval method is NOT CALIBRATED; --adaptation backbone (or settings.adaptation) requires content "
       "preservation (paired, per language), contrast preservation (with a paired twin-confusion gate per contrast "
       "declared with --acquired), completeness, prompt leakage, speaker similarity and EOS calibration (empty, last "
       "phone not reached, cap, long trail, paired, with a mandatory short-utterance stratum, --eos-short-phones), "
       "else INCONCLUSIVE, and makes uncalibrated languages exploratory; an undecided gate or dimension says "
       "low_power (with the independent items needed) or possible_effect", module="stit.regress",
       docs="docs/regression.md"),
    _c("coverage-loss", "command", EXPERIMENTAL, "what a manifest clean-up removed, per language: rows, unique "
       "(unweighted) hours, speakers, phone inventory, tokens per phone, marked / unmarked contrast pairs (default "
       "from the segmentation contract, plus --pair), segments that leave the vocabulary; FAIL / WARNING thresholds "
       "configurable (default FAIL > 50 % unique hours lost or any language / phone / contrast member / vocabulary "
       "segment lost, WARNING > 20 %)", "two JSONL manifests (before / after), durations in the rows or audio",
       "report JSON + table; exit 1 on FAIL / NOT_MEASURED", "label counts and declared durations, not acoustics; "
       "thresholds are engineering defaults; that a loss harmed a retrained model is a hypothesis",
       invoke="stit coverage-loss BEFORE.jsonl AFTER.jsonl [--pair 'ħ|h'] [--manifest-only] [--config CFG.json]",
       module="stit.coverage_loss", docs="docs/recipes-acquisition.md"),
    _c("training-contract", "command", EXPERIMENTAL, "prompt-target relation of every row of a voice-prompted TTS "
       "manifest (overlapping / continuation / independent_same_speaker / different_speaker / reversed_segments / "
       "no_prompt / unknown), continuation boundaries (gap, prompt duration, cut inside speech: energy estimate), "
       "target transcript consistency (heuristics, WARNING at most), speaker identity, relation classes per role and "
       "language (a role mixing classes across languages is flagged); manifest-only mode lists what was not "
       "measured", "JSONL training / evaluation manifest (configurable field names), audio optional",
       "report JSON, per-row JSONL (--rows-out); exit 1 on FAIL / unknown relations",
       "deterministic classification; transcript checks are heuristics; the cut-in-speech check is an energy "
       "estimate", invoke="stit training-contract MANIFEST [--policy backbone|evaluation] [--fields target=NAME,...] "
       "[--manifest-only] [--rows-out ROWS.jsonl]", module="stit.training_contract",
       docs="docs/case-study-replay-prompt-contract.md"),
    _c("observe-asr", "command", EXPERIMENTAL, "ORTHOGRAPHIC ASR observations: WER, CER, gross error, empty "
       "transcript, inserted head, prompt leak (text), missing / repeated endings (text_content); never phones",
       "generation-format manifest with requested text + stit.asr/0", "stit.observation/0 JSONL",
       "per-language cells from calibrate-asr", module="stit.asrtext", docs="docs/regression.md"),
    _c("calibrate-asr", "command", EXPERIMENTAL, "per-language clean false-positive rate and fault sensitivity "
       "(cut tail, repeated tail, prepended echo) of the ASR content flags on real speech",
       "real recordings with text + faulted copies + stit.asr/0", "stit.calibration/0 registry",
       module="stit.asrtext"),
    _c("asr-cascade", "command", EXPERIMENTAL, "two-model ASR cascade: the small model screens, items it is "
       "uncertain about (low CTC confidence, empty / short transcript, CER near a gate threshold) go to the large "
       "model; measures how often the large model changes a flag", "manifest + first-pass (+ second-pass) stit.asr/0",
       "selected manifest / comparison report", module="stit.asrtext"),
    _c("asr-consistency", "command", EXPERIMENTAL, "manifest audio / transcript consistency: CER of the ASR against "
       "each row's text; mismatch candidates", "manifest with text + stit.asr/0", "report JSON",
       "read the language's ASR calibration first (the recogniser may be the one failing)", module="stit.asrtext"),
    _c("align-phones", "command", EXPERIMENTAL, "expected (G2P) vs observed (recognised) phones: substitutions, "
       "omissions, insertions with times and confidences", "generation manifest + stit.recognition/0",
       "report JSON", "the recogniser's calibration decides what the alignment may be used for",
       module="stit.recognition"),
    _c("contrast-validate", "command", EXPERIMENTAL, "whether an acoustic cue / hidden-state probe separates a "
       "contrast on REAL speech: word-bootstrap AUC, permutation null, unseen words, unseen speaker groups",
       "JSONL tokens {cls, value, word, corpus|speaker_group, context}", "stit.calibration/0 registry",
       module="stit.contrast", docs="docs/cases.md"),
    _c("scan", "command", EXPERIMENTAL, "cached, resumable acoustic-quality scan of training audio (level, active "
       "level, SNR estimate, clipping, lead / trail / internal silence, speech share) with parallel CPU workers",
       "training manifest", "JSONL shards + summary JSON", "energy estimates", module="stit.scan",
       docs="docs/regression.md"),
    _c("atlas", "command", EXPERIMENTAL, "phonetic exposure atlas: tokens, languages and word-initial share per phone "
       "and class; THREE coverage levels kept apart (label / acoustic in the training audio / generative), symbols "
       "suspect against a reference inventory", "IPA training manifest",
       "atlas JSON", module="stit.atlas", docs="docs/cases.md"),
    # ------------------------------------------------------------------ modules without a command of their own
    _c("stit.paired", "module", EXPERIMENTAL, "one paired-comparison core (sign test, t interval, rule of three, "
       "margin, minimum evidence)", "[(unit, cand, base)]", "verdict + interval", "NOT CALIBRATED on real "
       "checkpoint pairs"),
    _c("stit.calibration", "module", EXPERIMENTAL, "calibration registry: cells, derived status, lookup", "cells",
       "registry"),
    _c("stit.observation", "module", EXPERIMENTAL, "the observation schema", "-", "-"),
    _c("stit.contrast", "module", RESEARCH, "cue validation on real speech and paired minimal-pair comparison",
       "tokens", "registry / comparison", "validated cells per context"),
    _c("stit.independence", "module", EXPERIMENTAL, "evaluator independence: CIRCULAR / RELATED / UNKNOWN / "
       "INDEPENDENT relation between an evaluator and the models a system was trained against (weights sha256, "
       "declared lineage)", "evaluator and training-signal identities", "relation + findings",
       docs="docs/research/phonetic-backends.md"),
    _c("stit.phonetics", "module", RESEARCH, "phonetic round-trip core: segmentation, alignment, per-feature "
       "recogniser calibration on real speech (USABLE / UNRELIABLE / NOT_MEASURED: inventory cannot emit)",
       "expected IPA + recognised phones", "cells / comparison", "real-speech recall and J per language x feature"),
    _c("stit.ctc_tail", "module", DEVCAL, "CTC prefix-end posterior and edit scores (acoustic tail verifier)",
       "recogniser log-posteriors", "observations", "frozen confirmation on read speech"),
    _c("stit.speech_bounds", "module", EXPERIMENTAL, "level-independent speech-boundary estimates per clip: speech "
       "start / end, effective speech duration, leading / trailing silence (noise- and peak-relative threshold, no "
       "absolute level floor); measure_hybrid anchors them on a recogniser's content span", "mono audio (+ content "
       "span from a recogniser runner)", "stit.speech_bounds/0 measures",
       "validate per use domain against recogniser end times (early-cut rate, final consonants, quiet speech) "
       "before a gate uses it", invoke="python -c 'from stit import speech_bounds'", docs="docs/cases.md"),
    _c("stit.speech_bounds/0", "schema", EXPERIMENTAL, "speech-boundary measures (total_s, speech_start_s_est, "
       "speech_end_s_est, effective_speech_s_est, lead_s_est, trail_s_est, speech_found)", "-", "-"),
    _c("stit.continuation", "module", EXPERIMENTAL, "what a generation does after its content: complete, complete "
       "plus silence, repeated vowel, repeated speech, extra content, incomplete content (from a phone transcript, "
       "the expected phones and a speech-end estimate)", "expected phones, recogniser phones (+ times), duration, "
       "speech end", "stit.continuation/0 class and measures",
       "validate per recogniser and language on real recordings with constructed tails before a gate uses it",
       invoke="python -c 'from stit import continuation'", docs="docs/research/phonetic-backends.md"),
    _c("stit.continuation/0", "schema", EXPERIMENTAL, "continuation class and measures (content_error, "
       "final_missing, tail_phones, tail_start_s, trailing_silence_s, tail shares, tail_repeat_error)", "-", "-"),
    _c("stit.content", "module", DEVCAL, "text tail error rate, prefix truncation, tail repeat", "ASR rows",
       "observations", "selftest-text cells"),
    _c("stit.gross", "module", DEVCAL, "gross content failure (CER >= .5) rows and per-language decision", "CER rows",
       "rows", "per-language rows NOT CALIBRATED"),
    _c("stit.tolerance", "module", EXPERIMENTAL, "engineering tolerance screen of CER / gross rates", "rows",
       "warnings"),
    _c("stit.robust", "module", RESEARCH, "skew-aware intervals (studied, worse than the t interval)", "values",
       "intervals"),
    _c("stit.selftest", "module", EXPERIMENTAL, "fault-injected self-tests of text checks", "clean rows", "cells"),
    _c("stit.faults", "module", EXPERIMENTAL, "deterministic audio faults with provenance (cut, dropout, repeat, "
       "silence, clipping, speed)", "audio array", "faulty audio + stit.fault/0 record"),
    _c("stit.features", "module", EXPERIMENTAL, "content-keyed feature store with extractor identity and canary",
       "audio", "stit.features/0 records"),
    _c("stit.dsp_features", "module", EXPERIMENTAL, "numpy extractors (energy, band balance, LPC formants, energy "
       "spans)", "audio", "feature arrays"),
    _c("stit.tokens", "module", EXPERIMENTAL, "label-dependent token spans and pooling over feature tracks",
       "feature records + spans", "stit.tokens/0"),
    _c("stit.nuclei", "module", EXPERIMENTAL, "vowels, stress and tone units of an IPA word", "IPA", "stit.nuclei/0"),
    _c("stit.prompt_quality", "module", EXPERIMENTAL, "voice-prompt peak / RMS / clipping / active speech / silence "
       "ratio (no threshold)", "audio", "observations", "INFO / INVESTIGATE against a reference set"),
    _c("stit.acoustic", "module", EXPERIMENTAL, "one audio-only measure set (level, active level, noise floor, SNR "
       "estimate, clipping, lead / trail / internal silence, speech share)", "audio array", "measures dict",
       "energy estimates, NOT VERIFIED against a VAD or listening"),
    _c("stit.genaudio", "module", EXPERIMENTAL, "generation manifest loading, matched keys, audio flags",
       "stit.generation/0", "observations"),
    _c("stit.segmentation", "module", EXPERIMENTAL, "the IPA segmentation contract stit.ipa-seg/1: every modifier "
       "and diacritic stays with its base (prefix accompaniments too), tie bars join, ç stays ç, stress and tone are "
       "own items, NFC in and out; equivalences (ascii_g, ignore_length, ignore_tone, ignore_stress, untie, "
       "strip_marks:...) only when named and recorded", "IPA text", "segments + contract header"),
    _c("stit.ipa-seg/1", "schema", EXPERIMENTAL, "segmentation contract id recorded in every phone-comparing report",
       "-", "-", module="stit.segmentation"),
    _c("stit.rescore", "module", EXPERIMENTAL, "rescoring under the segmentation contract", "evaluation outputs",
       "report"),
    _c("stit.segcheck", "module", EXPERIMENTAL, "segmenter contract check; refuses calibrating a contrast the "
       "segmenter cannot see (contrast-validate --segmenter --pair)", "segmenter + inventory", "report"),
    _c("stit.asrtext", "module", EXPERIMENTAL, "orthographic ASR records, text measures, calibration and "
       "consistency; the text normaliser is stit.content.norm (text_content v1)", "stit.asr/0", "observations / cells"),
    _c("stit.recognition", "module", EXPERIMENTAL, "recogniser runner interface, expected-vs-observed alignment, "
       "content measures, real-speech calibration", "stit.recognition/0", "observations / cells"),
    _c("stit.identity", "module", EXPERIMENTAL, "absolute identity of expected segments from a recogniser's window "
       "posteriors: correct / substituted / deleted accounting, a one-against-the-rest rule calibrated on real speech "
       "(speaker-disjoint halves, negative controls from other consonant classes), and the joint reading 'base "
       "identity "
       "AND modifier marking' with the twin's false alarms", "token rows from an external recogniser runner (target, "
       "speaker, op, decoded, posterior, floor, marked)", "stit.identity/0 cells and joint readings",
       "a cell must be VALIDATED on real speech before any reading uses it; generated speech is outside the calibrated "
       "domain", invoke="from stit import identity", module="stit.identity", docs="docs/cases.md"),
    _c("stit.identity/0", "schema", EXPERIMENTAL, "identity calibration cell / joint reading", "-", "-"),
    _c("case:deleted-token-passes-identity", "case", EXPERIMENTAL, "a deleted segment (or one whose symbol is below "
       "the extraction floor) tied with the floor and passed an identity threshold below zero; it must never be "
       "positive and is counted as 'without evidence'", "token rows", "stit.identity judge / joint",
       invoke="pytest tests/test_identity.py -k deleted", docs="docs/cases.md"),
    _c("case:pair-rule-blind-to-third-sound", "case", EXPERIMENTAL, "a two-class posterior ratio (q against k) "
       "accepts a q realised as p; identity is judged one against the rest", "token rows", "stit.identity evidence",
       invoke="pytest tests/test_identity.py -k third_sound", docs="docs/cases.md"),
    _c("case:pair-probe-is-not-identity", "case", EXPERIMENTAL, "a pair probe marking most targets is separation, "
       "not identity: a damaged twin or a third sound also separates; the joint count requires the base identity on "
       "the same token and an unvalidated identity rule makes the reading INCONCLUSIVE", "token rows + probe "
       "judgments", "stit.identity joint", invoke="pytest tests/test_identity.py -k 'marking or inconclusive'",
       docs="docs/cases.md"),
    _c("stit.select", "module", EXPERIMENTAL, "objective-driven selection of speech rows under an audio-hour budget: "
       "greedy phone / context coverage with rarity or custom weights, speaker cap, duration limits and exclusion of "
       "held-out ids, speakers and texts; the matched random baseline; a coverage description of any subset",
       "rows with id, ipa, duration, speaker (optional quality score)", "stit.selection/0 (selected rows + coverage)",
       "none for the selection itself; 'selection helps' may be claimed only from a training comparison against "
       "random_matched under the same budget", invoke="from stit import select", module="stit.select",
       docs="docs/research/coverage-engine.md"),
    _c("stit.selection/0", "schema", EXPERIMENTAL, "a selection under a budget with its settings and coverage", "-",
       "-"),
    _c("stit.receipt", "module", EXPERIMENTAL, "reproducibility receipt of a dataset construction: builder and "
       "toolkit code by hash, source files, complete configuration, seeds, ordering rules, splits and exclusions, "
       "objective, exact invocation, output hashes, licence records; re-hash check and a comparison of two builds",
       "the builder's inputs, settings and output files", "stit.dataset-receipt/1",
       "none: it records and re-hashes; a deterministic rebuild is two builds whose receipts compare equal",
       invoke="from stit import receipt", module="stit.receipt", docs="docs/research/coverage-engine.md"),
    _c("stit.dataset-receipt/1", "schema", EXPERIMENTAL, "what went into a dataset construction and what came out, "
       "by hash", "-", "-"),
    _c("stit.regress", "module", EXPERIMENTAL, "outcome mapping of suite rows to PASS / WARN / FAIL / INCONCLUSIVE / "
       "UNSUPPORTED", "suite rows", "report"),
    _c("stit.coverage_loss", "module", EXPERIMENTAL, "per-language coverage before / after a manifest clean-up "
       "(reuses stit.atlas and the segmentation contract)", "two JSONL manifests", "report",
       docs="docs/recipes-acquisition.md"),
    _c("stit.training_contract", "module", EXPERIMENTAL, "prompt-target relation classes, boundaries, transcript "
       "heuristics, speaker identity and role composition of a voice-prompted TTS manifest", "JSONL manifest",
       "report + per-row classes", docs="docs/case-study-replay-prompt-contract.md"),
    _c("stit.manifest", "module", STABLE, "manifest schema, grouping, field map, duplicates, split overlap, "
       "working-directory-dependent paths (integrity.path_cwd_only / path_ambiguous)", "JSONL", "rows + findings"),
    # ------------------------------------------------------------------ runners (outside the package)
    _c("examples/runners/versa_runner.py", "runner", RESEARCH, "VERSA metrics on audio pairs with a licence "
       "whitelist, cache and memory guard", "audio pairs", "stit.observation/0", "MOS predictors are proxies, never "
       "gates", deps=("versa", "torch"), invoke="python examples/runners/versa_runner.py --help"),
    _c("examples/runners/direct_runner.py", "runner", RESEARCH, "MCD / F0 with exact DTW and speaker similarity",
       "audio pairs", "stit.observation/0", "speaker cells validated only for narrow English scopes",
       deps=("librosa", "scipy", "torch"), invoke="python examples/runners/direct_runner.py --help"),
    _c("examples/runners/phone_recognizer_runner.py", "runner", EXPERIMENTAL, "phone transcripts with CTC frame times "
       "and confidences from a wav2vec2 CTC phone model", "generation manifest", "stit.recognition/0",
       "calibrate-recognition per language; phones outside its vocabulary are UNSUPPORTED",
       deps=("torch", "transformers", "scipy"), invoke="python examples/runners/phone_recognizer_runner.py --help"),
    _c("examples/runners/zipa_onnx_runner.py", "runner", RESEARCH, "phone transcripts from a ZIPA Zipformer CTC "
       "ONNX model on filterbanks (no self-supervised encoder): a second, independent phone recogniser; CPU",
       "manifest with audio", "stit.recognition/0", "its own calibration cells per language, never merged with "
       "another recogniser's; no tie-bar affricates; non-commercial checkpoints refused unless asked for",
       deps=("onnxruntime", "torch", "lhotse", "scipy"), invoke="python examples/runners/zipa_onnx_runner.py --help"),
    _c("examples/runners/allophant_runner.py", "runner", RESEARCH, "phone transcripts composed from articulatory "
       "attribute classifiers for a given inventory (clicks, ejectives, implosives where the inventory has them) plus "
       "the attribute tiers; CPU", "manifest with audio, language or expected IPA", "stit.recognition/0",
       "calibrate per language; RELATED to XLS-R systems (stit.independence); an inventory taken from the reference "
       "is weaker evidence; attribute tiers are unaligned and uncalibrated",
       deps=("allophant", "torch", "scipy"), invoke="python examples/runners/allophant_runner.py --help"),
    _c("stit.audiomeasures/0", "schema", EXPERIMENTAL, "batch audio measures: one stable record per distinct "
       "audio content, reusing stit.acoustic, stit.speech_bounds and stit.prompt_quality on a single decode",
       "audio files", "STIT audiomeasures JSONL (stit.audiomeasures/0)", module="stit.audiomeasures"),
    _c("examples/runners/hidden_state_probe_runner.py", "runner", EXPERIMENTAL, "a linear probe on a CTC model's "
       "hidden states at forced-aligned phone positions (e.g. Tamil retroflex vs alveolar)", "manifest of real or "
       "generated speech + probe weights", "contrast tokens JSONL (for contrast-validate) or scores",
       "contrast-validate on real, speaker-disjoint speech", deps=("torch", "transformers", "scipy"),
       invoke="python examples/runners/hidden_state_probe_runner.py --help"),
    _c("examples/runners/omni_asr_runner.py", "runner", EXPERIMENTAL, "orthographic CTC ASR (Omnilingual ASR CTC v2 "
       "style, 300M / 1B / 3B) with word times and confidences; batching, content-keyed cache, resumable; CPU default",
       "manifest with audio", "stit.asr/0", "calibrate-asr per language; advertised languages are not validated "
       "languages", deps=("torch", "safetensors", "the model's own inference code"),
       invoke="python examples/runners/omni_asr_runner.py --help"),
    _c("examples/runners/vad_runner.py", "runner", EXPERIMENTAL, "Silero VAD (ONNX) speech segments per file: speech "
       "seconds and share, lead / trail, segments; the cross-check of the energy estimates", "manifest with audio",
       "stit.observation/0", "a cross-check, not a calibrated reference (a VAD can drop quiet endings too)",
       deps=("onnxruntime",), invoke="python examples/runners/vad_runner.py --help"),
    # ------------------------------------------------------------------ schemas
    _c("stit.report/1", "schema", STABLE, "every command's report (header with versions, parameters, input sha256)",
       "-", "-"),
    _c("stit.lock/1", "schema", STABLE, "manifest / asset lock", "-", "-"),
    _c("stit.telemetry/1", "schema", STABLE, "training telemetry events", "-", "-"),
    _c("stit.hard_cases/1", "schema", STABLE, "recurring hard-case suite from gate --overlap", "-", "-"),
    _c("stit.cache/2", "schema", STABLE, "per-file measurement cache (path, mtime, size, parameters)", "-", "-"),
    _c("stit.observation/0", "schema", EXPERIMENTAL, "one evaluator measurement of one item (MEASURED / ABSTAINED / "
       "ERROR, evaluator identity, scope)", "-", "-"),
    _c("stit.calibration/0", "schema", EXPERIMENTAL, "calibration cells per evaluator identity x measure x scope with "
       "tests; status derived from the tests", "-", "-"),
    _c("stit.suite/0", "schema", EXPERIMENTAL, "declarative suite of tests over observations (also the gate spec of "
       "`regress`)", "-", "-"),
    _c("stit.inventory/0", "schema", EXPERIMENTAL, "inventory audit report", "-", "-"),
    _c("stit.fault/0", "schema", EXPERIMENTAL, "a planted audio fault's provenance", "-", "-"),
    _c("stit.features/0", "schema", EXPERIMENTAL, "content-keyed feature record", "-", "-"),
    _c("stit.tokens/0", "schema", EXPERIMENTAL, "token span over feature tracks", "-", "-"),
    _c("stit.nuclei/0", "schema", EXPERIMENTAL, "syllable nuclei of an IPA word", "-", "-"),
    _c("stit.generation/0", "schema", EXPERIMENTAL, "generation manifest row (item, system, seed, settings, audio, "
       "requested text / IPA, language, voice prompt, cap, precomputed observations)", "-", "-",
       docs="docs/regression.md"),
    _c("stit.recognition/0", "schema", EXPERIMENTAL, "recogniser output per file (phones, times, confidences, "
       "recogniser identity)", "-", "-", docs="docs/regression.md"),
    _c("stit.scan/0", "schema", EXPERIMENTAL, "one scanned file's acoustic measures keyed by audio sha256 + "
       "evaluator identity", "-", "-"),
    _c("stit.asr/0", "schema", EXPERIMENTAL, "orthographic ASR output per file (text, words with times and "
       "confidences, ASR identity with weights / token-table sha256); never phones", "-", "-",
       docs="docs/regression.md"),
    _c("stit.atlas/0", "schema", EXPERIMENTAL, "phonetic exposure atlas", "-", "-"),
    _c("stit.feature_cache/1", "schema", RESEARCH, "direct runner feature cache", "-", "-"),
    _c("stit.versa_cache/1", "schema", RESEARCH, "VERSA runner result cache", "-", "-"),
    _c("stit.versa_whitelist/1", "schema", RESEARCH, "VERSA metric licence whitelist", "-", "-"),
    # ------------------------------------------------------------------ suites and cases
    _c("regress default gates", "suite", EXPERIMENTAL, "integrity, prompt preconditions, generation (empty, silence, "
       "timing, cap, clipping), content (missing, first phone by position, extra material, prompt leak), speaker, "
       "normal-sentence and existing-language preservation", "-", "-", "content / speaker need cells",
       invoke="python -c 'import json, stit.regress as r; print(json.dumps(r.default_spec(), indent=1))'"),
    _c("examples/experimental/suite_tail.json", "suite", EXPERIMENTAL, "tail checks on ASR observations", "-", "-"),
    _c("case:tamil-geminate-label", "case", EXPERIMENTAL, "ORTHOGRAPHY RULE: the alveolar geminate letter pair "
       "written as retroflex ʈ + r by the G2P; retroflex letters ள ழ ண ட", "Tamil IPA manifest with spelling",
       "inventory findings", invoke="see docs/cases.md", docs="docs/cases.md"),
    _c("case:tamil-retroflex-probe", "case", EXPERIMENTAL, "hidden-state probe cells ʈ/t, ɖ/d, ɻ/r, ɭ/l, ɳ/n on real "
       "speaker-disjoint speech", "probe tokens", "calibration cells", invoke="see docs/cases.md",
       docs="docs/cases.md"),
    _c("case:unemittable-phones", "case", EXPERIMENTAL, "clicks ǃ ǀ and ɬ cannot be judged with the espeak-vocabulary "
       "wav2vec2 phone recogniser (UNSUPPORTED)", "recogniser vocabulary / real-speech recognition",
       "calibration cells", invoke="see docs/cases.md", docs="docs/cases.md"),
    _c("case:quiet-voice-prompt", "case", EXPERIMENTAL, "a near-silent voice prompt is an input defect caught by the "
       "prompt gates (output level tracks prompt level)", "generation manifest", "regress rows",
       invoke="pytest tests/test_regress.py -k prompt", docs="docs/cases.md"),
    _c("case:heldout-config-selection", "case", EXPERIMENTAL, "a probe layer (or any evaluator configuration) "
       "chosen on the held-out set inflates its calibration: such a cell is rejected", "contrast tokens + "
       "--config-selected-on", "calibration cells", invoke="pytest tests/test_regress.py -k heldout",
       docs="docs/cases.md"),
    _c("case:no-effect-from-uncalibrated", "case", EXPERIMENTAL, "an acquisition readout judged 'not shown' with a "
       "below-bar probe was reversed by validated probes: an effect gate refuses a 'no effect' conclusion without "
       "a usable cell", "observations + registry", "regress rows (conclusion refused)",
       invoke="pytest tests/test_regress.py -k no_effect", docs="docs/cases.md"),
    _c("case:asr-text-is-not-phones", "case", EXPERIMENTAL, "orthographic ASR output (or its G2P) is never an "
       "acoustic phone observation: such records are refused", "stit.asr/0", "validation error",
       invoke="pytest tests/test_regress.py -k family_separation", docs="docs/cases.md"),
    _c("case:advertised-is-not-validated", "case", EXPERIMENTAL, "a language the ASR advertises but no calibration "
       "cell validates gives UNSUPPORTED gates", "stit.asr/0 + registry", "regress rows",
       invoke="pytest tests/test_regress.py -k planted_faults", docs="docs/cases.md"),
    _c("case:segmenter-drops-modifier", "case", EXPERIMENTAL, "a segmenter that maps two labelled phones to one "
       "segment (tˤ -> t) FAILS segmenter-check; calibration refuses such a pair", "segmenter + labels",
       "report / rejected cells", invoke="pytest tests/test_regress.py -k segmenter", docs="docs/cases.md"),
    _c("case:label-is-not-a-sound", "case", EXPERIMENTAL, "label exposure (a) never implies acoustic (b) or "
       "generative (c) coverage; a symbol concentrated in a language whose reference lacks it is flagged",
       "manifest + reference inventory + evidence", "atlas coverage fields",
       invoke="pytest tests/test_regress.py -k coverage_levels", docs="docs/cases.md"),
    _c("case:declared-cross-backbone", "case", EXPERIMENTAL, "a comparison across base models is refused unless "
       "declared (--cross-backbone) and is then reported as such", "generation manifest settings", "regress",
       invoke="pytest tests/test_regress.py -k cross_backbone", docs="docs/cases.md"),
    _c("case:filter-not-derived-plan", "case", EXPERIMENTAL, "subsets are selected at scoring time (--filter, "
       "recorded in the header), never by deriving a new plan", "item ids", "regress / observe-*",
       invoke="pytest tests/test_regress.py -k filter", docs="docs/cases.md"),
    _c("case:lossy-scorer-vs-blind-recogniser", "case", EXPERIMENTAL, "a mark-stripping scorer forgives marked "
       "phones; a recogniser that cannot emit a mark cannot measure it: rescoring separates the two",
       "evaluation outputs + raw recogniser tokens", "rescore report", invoke="pytest tests/test_regress.py -k rescore",
       docs="docs/cases.md"),
    _c("case:replay-self-prompt", "case", EXPERIMENTAL, "replay rows whose voice prompt is the target recording "
       "itself (same path / content / prompt interval inside the target): relation overlapping, FAIL under the "
       "backbone policy; rebuilt as prompt = start, target = rest they are continuation", "training manifest",
       "training-contract FAIL", invoke="pytest tests/test_training_contract.py -k self_prompt",
       docs="docs/case-study-replay-prompt-contract.md"),
    _c("case:mixed-relation-in-role", "case", EXPERIMENTAL, "one role (e.g. replay) built differently per language "
       "(some languages overlapping, others continuation): composition.mixed_relation_in_role", "training manifest",
       "training-contract FAIL / WARNING", invoke="pytest tests/test_training_contract.py -k mixed",
       docs="docs/case-study-replay-prompt-contract.md"),
    _c("case:adapter-readout-without-preservation", "case", EXPERIMENTAL, "a backbone-adaptation readout with only "
       "voice similarity and cap rate (no paired per-language content preservation) is INCONCLUSIVE, never PASS; "
       "uncalibrated languages are exploratory", "generation manifest + observations + registry",
       "regress rows (section adaptation)", invoke="pytest tests/test_training_contract.py -k adapter_readout",
       docs="docs/case-study-replay-prompt-contract.md"),
    _c("case:post-adaptation-eos-short-utterances", "case", EXPERIMENTAL, "an adapter on a backbone whose EOS head "
       "stays frozen moves the states the head reads: 1-2-frame (empty) outputs on SHORT items only, diluted in "
       "per-language rates; the eos_calibration dimension reads empty / last phone / cap / long trail paired on a "
       "mandatory short stratum; a missing stratum or measure is INCONCLUSIVE", "generation manifest (frames, ipa) + "
       "observations", "regress rows (sections eos, adaptation)", invoke="pytest tests/test_adaptation_gate.py -k eos",
       docs="docs/recipes-acquisition.md"),
    _c("case:twin-confusion-after-acquisition", "case", EXPERIMENTAL, "acquiring a marked phone (e.g. a pharyngeal "
       "fricative) raised the rate at which its unmarked twin (plain h) is judged marked; with --acquired, contrast "
       "preservation needs a paired twin-confusion gate per contrast; a wide interval with the estimate in the pass "
       "region is INCONCLUSIVE low_power with the items needed, apart from a possible effect",
       "twin-cell observations from a calibrated probe", "regress rows (contrast_preservation)",
       invoke="pytest tests/test_adaptation_gate.py -k 'twin or low_power'", docs="docs/recipes-acquisition.md"),
    _c("case:cleaning-coverage-loss", "case", EXPERIMENTAL, "a conditioning clean-up that split recordings into prompt "
       "and target removed a third of the hours overall, three quarters in one low-resource language, and rare "
       "segments: coverage-loss FAILs it before training", "two manifests (fixture cases/coverage_loss/)",
       "coverage-loss FAIL", invoke="pytest tests/test_coverage_loss.py", docs="docs/recipes-acquisition.md"),
    _c("case:quiet-output-counted-as-silence", "case", EXPERIMENTAL, "an absolute level floor (-55 dBFS) counted "
       "complete but quiet generated outputs (output level follows the voice prompt) as all silence, so their "
       "trailing silence equalled their duration; stit.speech_bounds finds the speech at any gain",
       "mono audio", "speech_bounds measures", invoke="pytest tests/test_speech_bounds.py -k quiet",
       docs="docs/cases.md"),
    _c("case:trailing-silence-is-not-length", "case", EXPERIMENTAL, "a length-preservation gate on total frames "
       "penalised an adapted model for removing the reference's trailing silence; length is compared on effective "
       "speech duration, total frames kept as an efficiency measure; truncation still shortens effective speech",
       "paired outputs", "effective-speech ratio", invoke="pytest tests/test_speech_bounds.py -k length",
       docs="docs/cases.md"),
    _c("case:trainable-loss-weight", "case", EXPERIMENTAL, "a learned weight of the objective (log-variance, zero at "
       "release) was left in the optimiser: it drifted linearly, lowered every logged loss and dominated the clipped "
       "gradient norm; stit.loss_audit.trainable_objective_weights FAILs any trainable parameter of the objective "
       "that is not declared", "trainable parameter names", "findings",
       invoke="pytest tests/test_loss_audit.py -k trainable", module="stit.loss_audit", docs="docs/cases.md"),
    _c("case:common-loss-drift", "case", EXPERIMENTAL, "conditional, unconditional and unseen-data losses falling "
       "along lines of the same slope: a shared additive term moves, the series are not a quality measure; "
       "stit.loss_audit.common_linear_drift gives a statistical WARNING", "(step, value) series", "findings",
       invoke="pytest tests/test_loss_audit.py -k drift", module="stit.loss_audit", docs="docs/cases.md"),
    _c("case:report-missing-key", "case", EXPERIMENTAL, "a readout averaged a field the scorer never writes and "
       "printed zero in every cell; stit.loss_audit.missing_report_keys FAILs a key present in no record and counts "
       "records that lack a key as not measured", "records + required keys", "findings",
       invoke="pytest tests/test_loss_audit.py -k report", module="stit.loss_audit", docs="docs/cases.md"),
    _c("case:cwd-relative-manifest", "case", STABLE, "relative audio paths that only resolve from one working "
       "directory", "manifest", "integrity FAIL", invoke="pytest tests/test_regress.py -k cwd", docs="docs/cases.md"),
]


def select(kind: str | None = None, status: str | None = None, query: str | None = None) -> list:
    """Entries filtered by kind, status and a case-insensitive text query over every field (pure)."""
    q = (query or "").lower()
    out = []
    for c in CAPABILITIES:
        if kind and c["kind"] != kind:
            continue
        if status and c["status"] != status:
            continue
        if q and q not in " ".join(str(v) for v in c.values()).lower():
            continue
        out.append(c)
    return out


def report(kind: str | None = None, status: str | None = None, query: str | None = None) -> dict:
    items = select(kind, status, query)
    return {"tool": "stit", "version": __version__, "kind": "capabilities", "filter": {"kind": kind, "status": status,
            "search": query}, "capabilities": items, "count": len(items),
            "rule": "use or extend an existing capability before writing a new diagnostic; turn every new data "
                    "defect, generation failure or evaluator weakness into a regression or calibration case",
            "findings": [], "verdict": "PASS"}


def text_lines(rep: dict, T) -> list:
    rows = [{"kind": c["kind"], "name": c["name"], "status": c["status"],
             "measures": c["measures"][:70] + ("..." if len(c["measures"]) > 70 else "")}
            for c in rep["capabilities"]]
    return [rep["rule"], f"{rep['count']} entries (use --format json for every field)"] + \
        T(rows, ["kind", "name", "status", "measures"])
