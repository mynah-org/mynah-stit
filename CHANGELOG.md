# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added (experimental)
- `stit.ctc_tail.phone_frames` / `phone_spans`: canonical exact labelled
  frames per phone from a `viterbi_states` path, owner-aware (split/drop
  aware) and fail-closed (None path, out-of-range states, bad owner raise
  ValueError). Added on the UPB pin lineage after the S69-04 consumer
  extended-state mismatch; `viterbi_states` now rejects blank/OOV targets
  and `map_phones` refuses NFC inventory collisions instead of silently
  overwriting.

### Added
- `stit.receipt` (schema `stit.dataset-receipt/1`): the reproducibility receipt of a dataset construction — builder
  and toolkit code by hash, source files, complete configuration, seeds, ordering rules, splits and exclusions,
  objective, exact invocation, output hashes, licence records. `check` re-hashes the files a receipt names;
  `same_build` compares two builds (the deterministic-rebuild test of a builder).
### Fixed (paired population bounds, 2026-12-13)
- `stit.paired` reports `paired_version: 3` and bounds an unchanged binary comparison by independent units rather
  than repeated items. It also reports a worst-case upper interval over every attempted unit; binary values use
  `[0, 1]`, while numeric values require an explicit `value_range`. Existing verdicts keep the historical default
  `missing="excess"`; callers opt into the stricter attempted-population verdict with `missing="attempted"`.
- Previous reports remain tied to their recorded STIT revision and are not silently recalculated.
### Fixed (third review, 2026-12-13: selector version 5)
- `stit.select`: version 4 compared gains after rounding to nine DECIMALS, so a gain under 5e-10 became zero and a
  zero-gain row with a smaller id could be selected before a row with a small positive gain; rows whose small
  gains differed by a third became equal. Gains are now compared at twelve significant digits (relative precision).
  Selections made with versions up to 4 keep their recorded version.
- `stit.identity`: no change of behaviour; the test of the finite threshold did not exercise the loop it was
  written for (restoring the infinite candidate passed). A known-answer case now fails on that mutation.
### Fixed (follow-up review of the fixes, 2026-12-13: selector version 4, identity version 3)
- `stit.select`: the termination guard of version 3 counted every pop and refused valid selections on pools whose
  rows share their phones; near-ties among three rows could still go to a larger id; a copy of the retention
  profile without units to protect ran as an ordinary profile. Gains are now compared after rounding to nine
  decimals, so ties are exact and the heap's own (gain, id) order decides; the guard counts requeues without
  progress; bare strings and non-finite or negative settings are refused.
- `stit.identity`: the joint count required the object `True` while the marked count used truth values (tables
  that store 1 / 0 gave a joint count of zero); `account` and `evidence` disagreed on a row without a `decoded`
  field; a threshold could be infinite in a stored cell; `judge` / `joint` accepted an older pair-mode cell.
- Tests added for mutations that the first fix's tests let live (controls named but not tested, misses dropped
  from the threshold fit, repeats merely deduplicated). One invariant is stated as NOT proven by a test: the cap
  on the post-target step is not observable through the lazy loop.
### Fixed (selector version 3)
- `stit.select` version 2 could loop for ever: a row requeued for the smaller-id tie-break kept its own gain, and
  when that was smaller than the next row's by rounding noise it returned to the top of the heap each time. A
  regression of the version-2 tie-break fix, found by a consumer's end-to-end test (not by this repository's unit
  tests). The tie is now requeued at the other row's gain; a selection that pops far more often than it has rows
  raises instead of looping. Selections that version 2 completed are unaffected.
### Fixed (independent code review of 2026-12-13; evaluator and selector versions raised to 2)
- `stit.select`: repeated units inside a row were each scored as a first example (a row repeating one phone beat a
  more varied one); exclusion texts were compared without the rows' normalisation and unknown exclusion keys were
  ignored (held-out text could enter a selection); ties did not go to the smaller id after a requeue; an unknown
  utility fell back silently; a large target with a residual made the gain non-monotone; `curves` crashed on an
  empty selection; quantiles were biased upward. Subsets selected with version 1 keep their MEASURED coverage
  (`describe` was not affected) but were not the optimum of the documented objective.
- `stit.identity`: a cell could be VALIDATED without negative controls or in the pair mode; positives without
  evidence were dropped from the threshold fit and a sentinel made the reported rates disagree with `judge`
  (inverted when no positive had evidence); a token with nothing decoded could still be positive; `joint` reported
  COMPLETE without any target token or with a cell calibrated for another segment. One decision function now
  serves the fit, the rates, the controls and `judge`.
### Added (experimental)
- `stit.select`: selection profiles (`breadth`, `depth`, `balanced`, `rare_floor`, `retention`) with a target
  utility, per-unit targets, speaker diversity inside each target and protected units; `curves` for CPU comparisons
  against the matched random baseline at several budgets and exposure thresholds; the description of a subset
  counts phones and contexts by number of examples.
- `stit.select` (schema `stit.selection/0`): selection of speech rows under an audio-hour budget by phone and
  context coverage (concave counts, rarity or custom weights, speaker cap, duration limits, held-out exclusion), its
  matched random baseline and a coverage description of any subset. First piece of the coverage engine
  (docs/research/coverage-engine.md).
- `stit.identity` (schema `stit.identity/0`): absolute identity of expected segments with correct / substituted /
  deleted accounting, a one-against-the-rest rule calibrated on real speech (speaker-disjoint halves, negative
  controls from other consonant classes) and the joint reading "base identity AND modifier marking" with twin false
  alarms. A token without evidence is never positive; an unvalidated rule makes the reading INCONCLUSIVE. Cases
  `case:deleted-token-passes-identity`, `case:pair-rule-blind-to-third-sound`, `case:pair-probe-is-not-identity`.
- `stit.independence`: relation between an evaluator and the models a system was trained against (CIRCULAR on equal
  weights, RELATED on shared lineage, UNKNOWN when lineage is not declared, INDEPENDENT otherwise); a circular
  evaluator is NOT_MEASURED for that system. `stit.phonetics`: feature predicates `vowel_length`, `geminate`,
  `labialized`, `palatalized`, `pharyngealized`, `velarized`, `breathy`, `creaky`, `rhotic` (same two-sided
  real-speech rule; `length` unchanged). docs/research/phonetic-backends.md: candidate backends with code / weights /
  data licences, rules, coverage matrix v0.
- `stit.loss_audit`: checks on what a trainer optimises and logs (trainable parameters of the objective, common
  linear drift of logged loss series, report keys the scorer never writes). Cases `case:trainable-loss-weight`,
  `case:common-loss-drift`, `case:report-missing-key`.
- `stit.speech_bounds` (schema `stit.speech_bounds/0`): level-independent speech-boundary estimates (speech start / end,
  effective speech duration, leading / trailing silence) with a peak- and noise-relative threshold and no absolute
  level floor. Cases `case:quiet-output-counted-as-silence`, `case:trailing-silence-is-not-length`.
  `measure_hybrid`: content-aware boundaries anchored on a recogniser's first / last non-blank frame, extended only by
  contiguous above-noise-floor energy.
- `stit training-contract` (`stit.training_contract`): prompt-target relation class of every row of a voice-prompted
  TTS manifest, continuation boundaries, transcript heuristics, speaker identity, relation classes per role and
  language; manifest-only mode. `stit regress --adaptation backbone` (or `settings.adaptation`): a backbone-adaptation
  readout must measure content preservation (paired, per language), contrast preservation, completeness, prompt
  leakage and speaker similarity, else INCONCLUSIVE; uncalibrated languages are exploratory. Cases
  `case:replay-self-prompt`, `case:mixed-relation-in-role`, `case:adapter-readout-without-preservation`;
  docs/case-study-replay-prompt-contract.md.
- `stit regress --adaptation backbone`: a sixth required dimension, `eos_calibration` (empty outputs, last phone not
  reached, frame cap, long trailing silence, paired against the baseline with a mandatory short-utterance stratum,
  `--eos-short-phones`, `--eos-content-langs`; default gates added when the spec has none); twin confusion of every
  acquired contrast (`--acquired LANG:MARKED|UNMARKED`, gates with `"twin"`) required inside contrast preservation;
  undecided gates and dimensions report `low_power` (with the independent items needed) or `possible_effect`; a
  dimension row carries the worst outcome of its gates. `genaudio`: `frames` <= 2 marks an output empty; the attempted
  universe records `n_phones`. `recognition`: new measure `last_phone_missing` (truncation reading).
- `stit coverage-loss` (`stit.coverage_loss`): what a manifest clean-up removed per language (rows, unique hours,
  speakers, phones, tokens per phone, contrast pairs, segments leaving the vocabulary), configurable FAIL / WARNING
  thresholds, manifest-only mode. Cases `case:post-adaptation-eos-short-utterances`,
  `case:twin-confusion-after-acquisition`, `case:cleaning-coverage-loss`; docs/recipes-acquisition.md; case study 3
  root cause now SUPPORTED by the matched correction.
- `stit capabilities`: discovery of every command, module, runner, schema, suite and regression case (status,
  inputs, outputs, optional dependencies, required calibration); a test keeps it complete.
- Generated-audio regression: `stit observe-audio`, `stit observe-recognition`, `stit calibrate-recognition`,
  `stit align-phones`, `stit regress` (PASS / WARN / FAIL / INCONCLUSIVE / UNSUPPORTED per gate; matched items and
  seeds; Clopper-Pearson and paired intervals; integrity kept apart; `--exploratory`); schemas `stit.generation/0`
  and `stit.recognition/0`; modules `stit.acoustic`, `stit.genaudio`, `stit.recognition`, `stit.regress`.
- `stit contrast-validate` (cue / probe validation on real speech as calibration cells).
- `stit scan` (cached, resumable training-audio scan with CPU workers, `stit.scan/0`) and `stit atlas` (phonetic
  exposure atlas, `stit.atlas/0`).
- Runners: `examples/runners/phone_recognizer_runner.py`, `examples/runners/hidden_state_probe_runner.py`.
- Permanent cases (docs/cases.md) and the Tamil orthography rule file (`cases/inventory/ta_orthography.json`).
- Inventory: word-level count rules (`{g, count}`), alignment-free.
- Manifests: `--field-map`; `integrity.path_cwd_only` / `integrity.path_ambiguous` (relative paths that depend on the
  working directory are hard failures).
- Suites: `fail_if` turns a numeric observation into a failure flag.
- `stit preflight`: a training-job preflight that fails on hard integrity violations and reports labels, exposure
  and the calibration state of the job's evaluator readouts.
- Calibration: `config_fixed_before_heldout` test (`contrast-validate --config-selected-on`), prompt-leak cells from
  a planted echo (`calibrate-recognition --leak-positive`, `stit.faults.prepend_echo`), similarity cells from real
  pairs (`calibration.pair_cell`).
- `regress`: effect gates (`expect: improvement`) refuse a "no effect" conclusion without a usable cell.
- The IPA segmentation contract `stit.ipa-seg/1` (`stit.segmentation`) with a named equivalence layer; recognition,
  window match, prompt leak, the atlas and the probe runner use it (`phone_content` evaluator v2).
- `segmenter-check` (and `--vs-contract`): collapsed contrasts, deleted phones, disagreements with the contract.
- Atlas: three coverage levels (label / acoustic / generative) and `label_value_suspect`.
- `--filter` at scoring time; `regress --cross-backbone`.
- Optional orthographic ASR backend: `stit.asr/0`, `stit.asrtext`, `observe-asr`, `calibrate-asr`, `asr-cascade`,
  `asr-consistency`, `regress --asr` (section `content_asr`), runner `examples/runners/omni_asr_runner.py`.
- Runner: `examples/runners/vad_runner.py` (Silero VAD, ONNX); demo `examples/make_generated.py`.

### Fixed
- `stit.inventory` split Indic spelling words at combining marks outside the Latin blocks (Tamil words never paired
  with their IPA words).

## [0.1.0] - 2026-11-28 (first public version)

Capabilities are classified in docs/capabilities.md (stable, development-calibrated, experimental, not calibrated /
not verified, research only), with what each detects, cannot detect and the decision it may support.

### Experimental (opt-in; schemas ending in `/0` may change in any release)
- Evaluation slice: `stit observe-text`, `stit selftest-text`, `stit suite` with `stit.observation/0`,
  `stit.calibration/0` and `stit.suite/0`; a paired comparison core (`stit.paired`, NOT CALIBRATED on real
  checkpoint pairs), content evaluators (`stit.content`: `tail_error_rate`; the boolean `tail` rule is deprecated
  as decision logic), the frozen gross-content-failure row (`stit.gross` v1), engineering tolerances
  (`stit.tolerance` v1 default, v2 candidate), deterministic audio faults (`stit.fault/0`) and self-tests. Three
  row classes: deterministic contract rows may block; tolerance rows only warn; uncalibrated statistical rows are
  NOT_CALIBRATED (a new non-blocking level, exit 0).
- `stit inventory` (`stit.inventory/0`): phonetic inventory discrepancy audit of IPA labels; INFO / INVESTIGATE
  only. PHOIBLE-format data is read in place from a path you give; nothing of it is bundled.
- Modules without a command: `stit.ctc_tail` (CTC prefix-end posterior and edit scores over recogniser posteriors
  computed outside stit), `stit.features` (`stit.features/0`), `stit.dsp_features`, `stit.tokens`
  (`stit.tokens/0`), `stit.nuclei` (`stit.nuclei/0`), `stit.prompt_quality`; research only: `stit.contrast`,
  `stit.phonetics`, `stit.robust`.
- `examples/runners/`: VERSA and direct MCD / F0 / speaker runners (research examples, not installed with the
  package; they need their own environment). The calibration lookup refuses approximate-DTW and parity-check
  scores.
- `examples/experimental/`: synthetic inputs for the experimental quickstart.

### Release preparation
- ruff: `src/stit/ctc_tail.py` keeps three long docstring lines (per-file E501 ignore), so the file stays
  byte-identical to the copy recorded in frozen evaluation configs.
- Tests of the direct runner that need its optional extras (scipy, librosa) are skipped when they are absent, so a
  clean `.[test]` install passes.
- The sdist includes the runners' README.
- `stit.tolerance` candidate profile v2: the `source` field no longer names an internal file, so its pinned sha256
  changed from `bc696767…dddb6` (pre-release research builds) to `d58c0e42…19be0d`. The rule and every other field
  are unchanged; v1, the default, keeps `f1b34f49…7fd42e`. v2 had no release use before this change.


### Added
- docs/methodology.md: the four integrity layers (dataset, effective supervision, capability regression, checkpoint
  recovery), the real case behind each, verified limits, the order of use and commands that run on the demo data.
- docs/validation.md "Resource measurements": time and peak memory of profile, lock / verify and phonemes on a
  328,546-line manifest, with hardware, software versions, worker counts and cache conditions.
- Case study 2: the teacher-forced EOS logits of the matched A/B (length-graded effect of the fix).
- docs/validation.md: `eos-margin` on real per-step stop logits (a regressed checkpoint and its refitted head), with
  the project's cap counts reproduced (an accounting check; the speech ends there are single estimates).

- `stit gate --overlap`: every pair also reports the discordant counts `only_a` / `only_b` and an exact McNemar p
  (`p_mcnemar`), the test for "does one run fail less than the other on the same items"; `p_upper` stays the test
  for recurrence.
- docs/case-study-eos-supervision.md: case study 2 (supervision correctness, the missing EOS positive and its matched
  A/B), kept separate from case study 1 (capability recovery, docs/case-study-eos-recovery.md).
- docs/validation.md: the accounting and supervision checks run on real artifacts, with positive and negative
  controls.

### Fixed
- docs/validation.md named the wrong manifest size for the latents run (135,960 lines; it was the 328,546-line
  weighted manifest); earlier timings without conditions are superseded.
- README quickstart: upgrade pip first (editable installs from pyproject need pip >= 21.3).
- `stit eos-margin`: an item that stopped within the tolerance before the verified end no longer drops out of the
  margin denominator (its margin is a censored lower bound >= 0); items without logits raise a WARNING with an upper
  bound on the premature share; items that neither crossed nor capped are flagged as inconsistent input.
- `stit gate --overlap` without `--attempted` now always warns (`overlap.universe_unchecked`): an item missing from
  every run is invisible in the result files.
- `stit supervision`: effective supervision exposure, a stage funnel (nominal, sampled, cut / cropped, tokenized,
  loss-masked, effective) reported by the caller, per language / corpus / length bucket; a group that disappears is
  FAIL, a share that moves is WARNING / HOLD.
- `stit eos-positives` (`profiles/pocket_eos_positives`): the Pocket TTS EOS-positive rule on real batches. The
  longest row of a batch and rows tied with it get no positive (reported per language and length bucket); a
  positive on a max-duration crop is FAIL. Telemetry gains a `batch` event kind for its input.
- `stit universe` and `stit gate --overlap --attempted FILE [--missing-as failed|unknown]`: rates and overlap over
  the attempted items; `--overlap` warns when runs cover different items without an attempted list.
- `stit partitions`: fit / calibration / final sets must share no normalised text and no clip (FAIL);
  `stit.partitions.assert_disjoint` refuses in pipelines.
- `stit eos-margin`: EOS margin at a verified speech end and first-crossing time per language and length, with
  stopped (censored) and capped peaks kept apart and every attempted item counted.
- Findings carry `evidence` (MEASURED / STATISTICAL / HYPOTHESIS); hypotheses are INFO only and printed in their own
  section.
- docs/case-study-eos-recovery.md; failure-modes §11 (effective supervision, missing EOS positives) and §12
  (evaluation accounting).
- `stit gate --overlap RUN...`: pairwise Jaccard and observed-vs-chance overlap of per-item failures across
  runs, and `--suite-min-failed K --suite-out FILE` for a recurring hard-case suite with its run list.
- `stit ema-inertia` and a `gate.ema_inertia` WARNING (`--ema-decay`, `--ema-steps`) when a candidate EMA milestone
  still holds more than half of the parent's weights.
- `stit phonemes --tokenizer tokenizer.json`: per-language characters without a piece of their own in a Hugging
  Face tokenizer (stdlib JSON reader; byte fallback WARNING / HOLD, unknown token FAIL, byte-level BPE
  NOT_MEASURED).

### Added (initial scope)
- `stit profile`: model-agnostic integrity (missing / unreadable audio, latents listed without audio, duration
  agreement, alignment sanity), level and clipping statistics, lead / trail / internal silence estimates, per-corpus
  aligner late-end bias, outliers; per-file cache; process pool.
- `stit validate --profile pocket_tts_phonemic` (profile version 3): the Pocket TTS phonemic fine-tuning contract.
  Trainer rules as FAIL; the trained EOS target rebuilt with the upstream loader's cut and trim rules (RNG sequence
  replicated) and its trailing non-speech, late-end bias, keeps-file-end, no-cut and exposure checks as WARNING / HOLD.
- Latents integrity without torch: the safetensors header is read with the standard library; missing, unreadable,
  truncated or mis-sized latents and frame counts that do not match duration x frame rate are FAIL
  (`--latents-frame-rate` in `profile`, always on in the Pocket profile at 12.5 frames/s).
- `stit eos-fix`: a read-only EOS target correction proposal for Pocket TTS manifests (conservative energy rule;
  never modifies a manifest). Defaults are parameter set `eos_fix/2`: 50 dB floor, 0.25 s safety, 0.2 s minimum
  shift, 30 dB word margin. The first set (45 dB, 0.15 s) is superseded: an ASR truncation check found a few
  plausible real word-end cuts with it.
- `stit export-worst`: the worst N rows per check and language with listening windows, optionally short WAV clips.
- `stit lock` / `stit verify`: sha256 locks of manifests, optionally with sizes or sha256 of every referenced file.
- `stit compare` (KS, PSI), `stit telemetry` (schema `stit.telemetry/1`), `stit gate` (absolute and
  baseline-relative gates, NOT_MEASURED blocks), `stit phonemes` (inventory, coverage, exposure, contrast collapse),
  `stit profiles`.
- Reports: a `header` with tool and profile versions, parameters (seeds included) and input sha256; canonical JSON
  (byte-identical across runs); `--format text|json|md`; a "Next step" line per verdict.
- Exit codes: 0 PASS / WARNING, 1 FAIL / NOT_MEASURED, 2 HOLD, 3 usage or input error.
- Documentation: upstream source links (pocket-tts and its `training/`, its EOS-related PRs / issues, africa-tts
  and its released base model); the distinction between dataset risk detection and demonstrated model recovery
  (MEASURED: correcting EOS targets did not reduce the cap rate in a matched recovery run).
- Documentation: failure modes (with MEASURED / VERIFIED / HYPOTHESIS labels), architecture, inventory, validation,
  provenance; CONTRIBUTING and AGENTS.md.
- CI workflow (tests on Python 3.9 to 3.12, ruff).

### Known issues
- On exactly Python 3.10.0, pytest >= 8.4 crashes with an INTERNALERROR (`'NodeId' object has no attribute
  '_str_cache'`); the `test` extra pins `pytest<8.4` for that interpreter only.
