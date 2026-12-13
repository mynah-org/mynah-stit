# Capability matrix (0.1.0 + unreleased experimental additions)

The machine-readable list is `stit capabilities --format json`; this page is the narrative matrix.

What each part of stit can detect, what it cannot, and which decision its output may support. The evidence behind
each row is in [validation.md](validation.md), [failure-modes.md](failure-modes.md) and, for the experimental
modules, [research/](research/).

## Classes

| class | meaning | interface promise in 0.1.x |
|---|---|---|
| **Stable** | deterministic check or accounting; tested on synthetic fixtures; run on real artifacts with positive and negative controls, or exact parity with the source tool | CLI flags, exit codes and `stit.report/1` fields kept; changes are listed in the CHANGELOG |
| **Development-calibrated** | the rule works and its thresholds were set or checked on the data they were developed on (one project, one corpus or recogniser); not shown to transfer | as stable for the interface; thresholds may change with a profile version bump |
| **Experimental** | opt-in module or command, unit-tested, schema `/0`; contracts and outputs may change in any release | none: schemas ending in `/0` may change without notice |
| **Not calibrated / not verified** | runs and is tested, but its operating characteristics on real data are unknown or were found off nominal | none; the output says NOT_CALIBRATED, NOT_MEASURED or "estimate" |
| **Research only** | shipped for reproducibility of a documented study, or as an example outside the installed package; not for decisions | none |

## Decision use

| decision | stit output | who acts |
|---|---|---|
| **BLOCK** | FAIL or NOT_MEASURED (exit 1): a broken contract, a missing input, a missing required metric | fix and re-run; never downgraded |
| **HOLD** | HOLD (exit 2): a statistical data risk large enough that a person decides before training or promotion | a person records the decision |
| **INVESTIGATE** | WARNING, PRIORITY_WARNING, or an INFO finding with `triage: INVESTIGATE`: look, listen, run the cheapest discriminating check | no automatic consequence |
| **INFO** | INFO / NOT_CALIBRATED: reported, never changes the verdict | none |

Only deterministic integrity and accounting checks may BLOCK. No data statistic and no evaluator in stit predicts
which checkpoint fails (failure-modes §6–7): checkpoint decisions rest on free-running evaluations on independent
items, and stit's role there is the bookkeeping (attempted items, matched pairs, disjoint partitions, missing
metrics).

## Stable

| capability | command / module | detects | cannot detect | decision use |
|---|---|---|---|---|
| Row integrity | `profile`, `validate` (`integrity`, `latents`) | missing or unreadable audio, latents present while audio is missing, truncated / mis-shaped / wrong-length latents, duplicates, train / valid overlap, missing alignments | wrong audio content, wrong transcripts, label errors | BLOCK |
| Pocket TTS trainer rules | `validate --profile pocket_tts_phonemic` | rows the upstream loader skips or mis-reads (alignment required, audio required with latents, validation in audio mode, latents frames) | rules of other trainers; anything the loader does not check | BLOCK |
| Reproducibility lock | `lock` / `verify` | any byte change of a manifest (and optionally of every referenced file) | whether the locked data were good | BLOCK on change |
| Effective supervision | `supervision` | a language / corpus / length group that never reaches the loss (FAIL); a share that moves between stages (WARNING / HOLD) | whether the stage records you give it are true | BLOCK (lost group), HOLD (share) |
| EOS-positive contract | `eos-positives` | batch rows with no EOS positive (longest row and ties, upstream rule); a positive on a cropped row | the effect on the trained model (modest in a matched A/B, case study 2) | BLOCK (positive on a crop), HOLD (missing positives) |
| Evaluation accounting | `universe`, `gate --overlap --attempted` | items without output that would leave a denominator; runs compared on different items | whether the per-item verdicts are right | input error, exit 3 (a result for an unattempted item); INVESTIGATE (missing results) |
| Disjoint partitions | `partitions` | shared normalised text or clip between fit / calibration / final sets | near-duplicates beyond normalisation, speaker overlap | BLOCK |
| Promotion gate | `gate --spec` | a metric over / under the spec's threshold; a required metric absent (NOT_MEASURED blocks) | whether your thresholds or metrics are meaningful (they are yours) | BLOCK (as the spec declares) |
| Recurrence and matched pairs | `gate --overlap` (hypergeometric, exact McNemar) | failures recurring beyond chance; one run failing less on the same items | causes; sampling noise shared by runs | INVESTIGATE |
| EMA inertia | `ema-inertia`, `gate --ema-*` | a milestone that still mostly holds the parent's weights | — (arithmetic) | INVESTIGATE |
| Phoneme labels and tokenizer | `phonemes` | inventory, coverage, non-IPA characters, NFC, unconsumed languages, collapsed contrasts, characters read only through byte fallback / unknown token | whether a label is the right phone (see `inventory`) | BLOCK (unconsumed language, collapsed contrast), HOLD / INVESTIGATE (foreign script) |
| Distribution shift | `compare` (KS, PSI) | a large shift between two profile reports | whether the shift matters for a model | INVESTIGATE |
| Telemetry reader | `telemetry` | consumed exposure and probe trends from `stit.telemetry/1` events | anything the training wrapper does not log | INVESTIGATE |
| Listening export | `export-worst` | the worst rows per check and language, with windows | — (an aid for people) | INFO |
| Deterministic reports | all report commands | byte-identical JSON over the same inputs; header with versions, parameters, seeds, input sha256 | — | — |

## Development-calibrated

| capability | command / module | detects | cannot detect | decision use |
|---|---|---|---|---|
| EOS-target data risk (Pocket TTS) | `validate` statistical checks: trailing non-speech kept before EOS, aligner late-end bias, rows keeping the file end, rows without a valid cut, line shares | groups whose rebuilt targets teach silence before EOS; late aligners (reproduced: Common Voice +0.4–0.5 s) | which checkpoint will fail (measured: not predictive); thresholds come from one project's corpora | HOLD / WARNING |
| EOS correction proposal | `eos-fix` (v2 parameters) | last-word ends where the energy says speech stopped earlier; row-identical to the source tool's plans | whether the speech really ended there (energy estimate); training on corrected targets did not reduce caps in a matched recovery run | INFO (a proposal a person reviews; never applied by stit) |
| Text tail error rate | `stit.content.tail_error_rate` (experimental module) | missing, replaced or repeated endings in a recogniser transcript (one matched confirmation: cut 20 % detected 83 %, clean false positives 3–6 %) | anything the recogniser hallucinated back; internal omissions; other recognisers and corpora | INVESTIGATE (listening priority); never BLOCK alone |
| CTC tail / edit scores | `stit.ctc_tail` (experimental module; recogniser posteriors computed outside stit) | the reference phones not fitting the audio up to their end; dropped interior or leading words (frozen confirmation on read speech: cut 20 % 79 %, clean false alarms 3–6 %) | single-phone deletions (at the noise floor), phone contrasts, Korean; garbled TTS beyond the real-speech fit floor | INVESTIGATE (word-level triage); not a transcript-rejection gate |
| Gross content failure row | `stit.gross` v1 (CER ≥ .5, frozen definition, experimental module) | items whose transcript is mostly wrong, as their own rate next to CER / WER (exact sign test: ≤ .0002 false FAIL per language on A/A) | a confirmed acoustic failure (it is ASR-based); per-language power is low (.03–.34 at 10 % gross items) | INVESTIGATE |

## Experimental (opt-in, schemas `/0`)

| capability | command / module | detects | cannot detect | decision use |
|---|---|---|---|---|
| Observations, calibration registry, suites | `observe-text`, `selftest-text`, `suite`; `stit.observation/0`, `stit.calibration/0`, `stit.suite/0` | missing outputs and abstentions kept in denominators; an evaluator used outside its calibrated identity or scope (NOT_MEASURED); rows over a declared tolerance | anything the evaluators feeding it miss; a suite is only as calibrated as its registry | BLOCK only for deterministic contract rows (missing measurement, identity mismatch); tolerance rows INVESTIGATE; statistical rows INFO (NOT_CALIBRATED) |
| Evaluator self-tests and faults | `selftest-text`, `stit.selftest`, `stit.faults` (`stit.fault/0`) | whether a check catches the fault it claims to catch, with clean false positives | real defects unlike the planted ones | INFO (writes calibration cells) |
| Engineering tolerances | `stit.tolerance` profile v1 (default), v2 candidate | CER and gross-rate changes beyond owner-set tolerances (+.01 macro / +.03 per language) | statistical significance (tolerances are not calibrated thresholds) | INVESTIGATE (PRIORITY_WARNING); never blocks |
| Inventory audit | `inventory` (`stit.inventory/0`) | spelling-documented distinctions the labels drop or replace, unexpected phones, collapses, tokenizer facts, exposure of every phone; PHOIBLE-format CSV read in place (nothing bundled) | that a label is wrong (categories are hypotheses unless cited); phonetics beyond what the references document | INVESTIGATE / INFO; never changes a verdict |
| Syllable nuclei | `stit.nuclei` (`stit.nuclei/0`) | vowels, stress and tone-bearing units of an IPA word, one shared rule | acoustics | INFO |
| Prompt level and activity | `stit.prompt_quality` (`dsp:prompt-level` v1) | peak / RMS level, clipping, active speech (energy estimate), silence ratio of a voice prompt or clip | noise type, speaker suitability, intelligibility; no rejection threshold | INFO / INVESTIGATE against your own reference set |
| Prompt-target training contract | `training-contract` (`stit.training_contract`) | rows whose voice prompt is the target audio (same path, same sha256, prompt interval inside the target), continuation vs independent vs different-speaker prompts, undecidable rows (NOT_MEASURED), continuation gaps and prompt durations, a role built differently per language | whether a given relation harms a given model (the harm of overlapping replay rows is SUPPORTED by one matched correction, case study 3); transcript errors beyond its heuristics; a cut inside speech beyond an energy estimate | BLOCK (overlapping / different speaker under the backbone policy, unknown), INVESTIGATE (heuristics, boundaries) |
| Backbone-adaptation readout contract | `regress --adaptation backbone` | a readout missing paired per-language content preservation, contrast preservation (with twin confusion of every `--acquired` contrast), completeness, prompt leakage, speaker similarity or EOS calibration on a short-utterance stratum (INCONCLUSIVE); uncalibrated languages kept exploratory; undecided dimensions split into `low_power` (items needed) and `possible_effect` | whether the measured dimensions are sufficient for every model; the items-needed figure is an approximation | BLOCK (NOT MEASURED), INVESTIGATE (low power: extend the evaluation set) |
| Coverage loss of a manifest clean-up | `coverage-loss` (`stit.coverage_loss`) | per language: rows, unique hours, speakers, phones, tokens per phone, contrast pairs and vocabulary segments lost between two manifests | acoustic coverage (label counts and declared durations only); whether a loss harms a retrained model | BLOCK (language / phone / contrast / segment lost, > 50 % hours), INVESTIGATE (> 20 %) |
| Capability discovery | `capabilities` | every command, module, runner, schema, suite and case with status, inputs, outputs, dependencies, calibration | — | INFO (use before writing a new check) |
| Generated-audio regression | `observe-audio`, `observe-recognition`, `regress` (`stit.generation/0`, `stit.recognition/0`) | missing / unreadable outputs (hard), empty / near-silent / quiet / clipped output, lead / trail / internal silence, premature end, overlong output, cap hits, voice-prompt level; with a calibrated recogniser: missing content, first phone by position, extra material, prompt leak | anything the energy estimates or the recogniser miss; a recogniser-based gate without a validated cell is UNSUPPORTED / INCONCLUSIVE | BLOCK for integrity; PASS / WARN / FAIL / INCONCLUSIVE / UNSUPPORTED per gate (the paired interval is NOT CALIBRATED) |
| Recogniser calibration and alignment | `calibrate-recognition`, `align-phones`, `stit.recognition` | per-language clean false positives and chance gap of content measures; phones a recogniser cannot emit; expected-vs-observed phone alignment with times | whether the expected IPA is right (a G2P output) | INFO (writes cells) |
| Cue / probe validation | `contrast-validate` | whether a cue or hidden-state probe separates a contrast on real speech (word bootstrap, permutation null, unseen words, unseen speaker groups) | generated-speech validity beyond the real-speech domain | INFO (writes cells) |
| Training-audio scan | `scan` (`stit.scan/0`) | level, active level, SNR estimate, clipping, silences, speech share per row, cached and resumable | content, label correctness; energy estimates only | INVESTIGATE (triage; never drops a row) |
| Exposure atlas | `atlas` (`stit.atlas/0`) | tokens, languages and word-initial share per phone and class; single-language and thin-support phones | acoustics (label counts) | INFO |
| Feature layer | `stit.features` (`stit.features/0`), `stit.dsp_features`, `stit.tokens` (`stit.tokens/0`) | content-keyed acoustic arrays with extractor identity; abstains beyond an extractor's declared limit | nothing by itself (infrastructure for evaluators) | — |

## Not calibrated / not verified

| capability | status | decision use |
|---|---|---|
| Energy speech / silence boundaries (`_est` fields everywhere) | NOT VERIFIED against listening or a VAD | as the check that uses them; never ground truth |
| `eos-margin` margins and first crossings | accounting verified on real logits; speech ends there were single estimates | INVESTIGATE |
| Paired regression core `stit.paired` | NOT CALIBRATED on real checkpoint pairs (6–8 % false FAIL at the margin vs 2.5 % nominal, driven by a few catastrophic sentences); version 3 bounds unchanged comparisons by independent units and can report a worst-case attempted-population interval (`missing="attempted"`, numeric values require `value_range`) | INFO (NOT_CALIBRATED with `would_be`); never a confirmatory PASS / FAIL |
| Per-language statistical rows of `stit.gross` / suites | NOT CALIBRATED; hi / rw / am and rows under 20 sentences are "not established" | INFO / INVESTIGATE |
| Thresholds' predictive value for model behaviour | measured not predictive (failure-modes §6–7) | — |

## Research only

| capability | where | status |
|---|---|---|
| Boolean text tail rule `stit.content.tail` | experimental module | deprecated as decision logic (subsumed by `tail_error_rate`); kept for the reproducibility of frozen studies |
| Skew-aware intervals `stit.robust` | experimental module | studied; Hall / BCa / bootstrap-t were worse than the plain t interval |
| Acoustic contrast cues `stit.contrast` | experimental module | cues DEVELOPMENT (e.g. Czech ř) or REJECTED per token (Yoruba tone); atlas use only |
| Phonetic round-trip core `stit.phonetics` | experimental module | skeleton without a model; design in research/phonetic-roundtrip.md |
| VERSA and direct MCD / F0 / speaker runners | `examples/runners/` (not installed with the package) | MCD / F0 descriptive only; speaker-similarity cells validated only for narrow English real-speech scopes, others rejected or not tested; MOS predictors are proxies, never gates |
| Self-supervised (XLS-R) features, phone recognisers, Whisper / other ASR | not in stit | stit consumes their outputs; it never runs a model |

## Reading this table in practice

- Before training: run the Stable checks; fix every BLOCK; a person dispositions every HOLD.
- During training: `supervision`, `eos-positives`, `telemetry`; a lost group is a BLOCK.
- After training: decide on free-running evaluations of your own harness; use `gate`, `universe`, `partitions`
  and `gate --overlap` so that the numbers are complete and matched. Experimental evaluators rank items for
  listening and point at what to investigate; they do not decide.
