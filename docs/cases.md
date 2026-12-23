# Permanent regression and calibration cases

Each case is a defect, failure or evaluator weakness found once and kept: a synthetic regression test (runs in CI,
no data), a rule or fixture under `cases/` where one is needed, a calibration cell format, and a `case:` entry in
`stit capabilities`. The commands reproduce the case on the real data on the data host; paths are placeholders
(`$DATA`, `$MODEL`, `$OUT`). Outcomes on real data are recorded by the project that owns the data, not here.

| case | kind | synthetic test | contract |
|---|---|---|---|
| `case:tamil-geminate-label` | ORTHOGRAPHY RULE (label defect) | `tests/test_regress.py::test_case_tamil_geminate_orthography_rule` | uncorrected labels: INVESTIGATE `substitution` on ற்ற and `count_excess` on ட; corrected labels: no INVESTIGATE finding |
| `case:tamil-retroflex-probe` | calibration (evaluator validity) | `tests/test_contrast.py` (validation logic) | per pair and context: validated only when the word-bootstrap AUC lower bound, the permutation null, unseen words and unseen speaker groups all pass |
| `case:unemittable-phones` | calibration (UNSUPPORTED) | `tests/test_regress.py::test_case_unemittable_phones_are_unsupported` | a phone outside the recogniser's inventory, or never emitted where real speech has it, gives a rejected cell and an UNSUPPORTED gate |
| `case:quiet-voice-prompt` | regression fixture (input defect) | `tests/test_regress.py::test_case_quiet_voice_prompt_is_an_input_defect` | a near-silent voice prompt FAILs `prompt.near_silent` (preconditions), separately from the model's gates |
| `case:heldout-config-selection` | calibration (evaluator validity) | `tests/test_regress.py::test_case_heldout_config_selection_is_rejected` | a configuration (e.g. a probe layer) chosen on the held-out set gives a failed `config_fixed_before_heldout` test: every such cell is rejected |
| `case:no-effect-from-uncalibrated` | regression gate | `tests/test_regress.py::test_case_no_effect_from_uncalibrated_evaluator_is_refused` | an effect gate (`expect: improvement`) without a usable cell is UNSUPPORTED with `conclusion: refused`; only a calibrated evaluator can give `no_effect` |
| `case:asr-text-is-not-phones` | evaluator separation | `tests/test_regress.py::test_asr_text_measures_and_family_separation` | an orthographic ASR record carrying phones / IPA is refused; ASR observations never produce phone-family measures |
| `case:advertised-is-not-validated` | calibration | `tests/test_regress.py::test_asr_calibration_with_planted_faults_and_gates` | an ASR gate in a language without a cell is UNSUPPORTED, whatever languages the model advertises |
| `case:segmenter-drops-modifier` | evaluator contract | `tests/test_regress.py::test_case_segmenter_drops_contrastive_modifier` | a segmenter that maps two labelled phones to one segment (e.g. tˤ → t) FAILS `segmenter-check` with the lost marks and token counts; `contrast-validate --segmenter --pair` and the probe runner refuse such a pair |
| `case:label-is-not-a-sound` | label audit / coverage | `tests/test_regress.py::test_atlas_three_coverage_levels_and_label_value_suspect` | label exposure never implies acoustic or generative coverage; a symbol concentrated in a language whose reference inventory lacks it is `label_value_suspect`, its acoustic level `not_verified` |
| `case:declared-cross-backbone` | comparison contract | `tests/test_regress.py::test_filter_at_scoring_time_and_declared_cross_backbone` | candidate and baseline with different recorded base models (`settings.base_model_sha256`) are refused (exit 3) unless `--cross-backbone` declares the comparison, which the report then names |
| `case:filter-not-derived-plan` | evaluation accounting | same test | a subset is selected at scoring time (`--filter` item ids, recorded in the report header), never by deriving a new plan whose hash breaks the adapter contract |
| `case:lossy-scorer-vs-blind-recogniser` | evaluation contract | `tests/test_regress.py::test_rescore_stops_forgiving_marked_phones` | a scorer that strips marks forgives marked phones; rescoring under `stit.ipa-seg/1` stops forgiving them, and marks / bases the recogniser cannot emit become UNSUPPORTED, never recovered |
| `case:replay-self-prompt` | TRAINING CONTRACT (data defect) | `tests/test_training_contract.py::test_case_replay_self_prompt_and_rebuilt_rows` | replay rows whose prompt is the target recording are `overlapping`: FAIL under `--policy backbone`; the same rows rebuilt as prompt = start, target = rest are `continuation` |
| `case:mixed-relation-in-role` | TRAINING CONTRACT (composition) | `tests/test_training_contract.py::test_case_mixed_relation_classes_inside_one_role` | a role whose languages are built with different relation classes is `composition.mixed_relation_in_role`, naming the languages of each class (FAIL when a class fails, else WARNING) |
| `case:adapter-readout-without-preservation` | regression gate (readout contract) | `tests/test_training_contract.py::test_case_adapter_readout_without_preservation_is_inconclusive` | a backbone-adaptation readout with voice similarity and cap rate only is INCONCLUSIVE (NOT MEASURED dimensions), never PASS; uncalibrated languages are exploratory |
| `case:post-adaptation-eos-short-utterances` | regression gate (EOS calibration) | `tests/test_adaptation_gate.py::test_case_post_adaptation_eos_short_utterances` | backbone mode: empty outputs, last phone not reached, cap and long trail, paired on a mandatory short stratum (≤ N phones); 1-2-frame stops on short items FAIL there while per-language rates stay inside their gates; a missing stratum or measure is INCONCLUSIVE |
| `case:twin-confusion-after-acquisition` | regression gate (contrast preservation) | `tests/test_adaptation_gate.py::test_case_twin_confusion_after_acquisition` | with `--acquired`, a paired twin-confusion gate per acquired contrast is required; a rise of the unmarked twin judged marked FAILs; a wide interval with the estimate in the pass region is INCONCLUSIVE `low_power` with the items needed |
| `case:cleaning-coverage-loss` | coverage audit (data defect) | `tests/test_coverage_loss.py::test_case_cleaning_coverage_loss` | a clean-up that removes most of a low-resource language's unique hours, a phone, a contrast member or a vocabulary segment FAILs `stit coverage-loss` |
| `case:cwd-relative-manifest` | integrity | `tests/test_regress.py::test_case_cwd_relative_manifest` | relative paths that exist only from the working directory: `integrity.path_cwd_only` FAIL; from the manifest's directory: nothing |
| `case:quiet-output-counted-as-silence` | evaluator limitation (boundary estimate) | `tests/test_speech_bounds.py::test_case_quiet_output_counted_as_silence` | an absolute level floor calls a quiet but complete clip silent; `stit.speech_bounds` finds the same speech end at any gain |
| `case:trailing-silence-is-not-length` | regression gate (length preservation) | `tests/test_speech_bounds.py::test_case_trailing_silence_is_not_length` | a candidate with the same speech and less trailing silence keeps its effective-speech ratio near 0 while total length drops; a truncated candidate loses effective speech |
| `case:trainable-loss-weight` | training objective | `tests/test_loss_audit.py::test_case_trainable_loss_weight` | a trainable parameter that belongs to the objective (outside the model prefixes, or named like a loss weight) FAILs `objective.trainable_loss_weight` unless declared |
| `case:common-loss-drift` | telemetry (statistical) | `tests/test_loss_audit.py::test_case_common_linear_drift_of_logged_losses` | three or more logged loss series moving linearly with the same slope give a WARNING `loss.common_linear_drift`; bending or diverging curves pass |
| `case:report-missing-key` | reporting | `tests/test_loss_audit.py::test_case_report_reads_a_key_the_scorer_never_writes` | aggregating a key present in no record FAILs `report.missing_key`; a key missing in some records is counted as not measured |

Two further cases are covered by the generated-audio tests: missing generated audio is a hard integrity FAIL that
stays in every denominator (`test_missing_generated_audio_is_a_hard_integrity_failure`), and a recogniser-based gate
without a calibration cell is UNSUPPORTED, with a never-tested cell INCONCLUSIVE
(`test_case_content_gate_needs_real_speech_calibration`).

## case:tamil-geminate-label

A G2P wrote the Tamil alveolar geminate (the doubled alveolar-r letter, ற்ற) as retroflex ʈ + r. The rule file
`cases/inventory/ta_orthography.json` holds one positional rule (ற்ற expects an alveolar t) and four word-level
count rules (ட → ʈ / ɖ, ள → ɭ, ழ → ɻ, ண → ɳ: no more of those phones in a word's labels than the spelling writes the
letter). Count rules need no character alignment, which is only approximate between a non-Latin spelling and IPA.

```bash
stit inventory $DATA/ta_train.jsonl --orthography cases/inventory/ta_orthography.json \
    --spelling-field text --field-map path=audio,transcript=ipa --out $OUT/ta_inventory.json
```

The categories stay HYPOTHESIS (no rule carries a cited category). Residual INFO findings on a corrected manifest
are listed with examples; they are a reviewer's input, not a pass.

## case:tamil-retroflex-probe

A linear probe on a CTC phone model's hidden states separates Tamil retroflex / alveolar pairs (ʈ/t, ɖ/d, ɻ/r, ɭ/l,
ɳ/n) that the model's own transcripts do not. Whether a pair may be used is decided on real, speaker-disjoint speech:

```bash
python examples/runners/hidden_state_probe_runner.py --manifest $DATA/ta_eval.jsonl --model-dir $MODEL \
    --probe-dir $PROBES --layer 12 --out $OUT/tokens.jsonl
# one file per pair (field "pair"), then
stit contrast-validate $OUT/tokens_<pair>.jsonl --evaluator hidden_state_probe:<pair>:L12 --measure retroflex_score \
    --lang ta --feature retroflex:<pair> --weights-sha256 <probe sha256> --min-auc-low 0.90 --registry-out $OUT/reg.json
```

Notes: the probe's layer must be fixed before looking at the held-out set (choosing the best held-out layer biases
the AUC upward); the pooled cell is rejected when the permutation null is centred above .55 (a position confound),
in which case only per-context cells may be used; a context with fewer than 20 tokens per class is not tested.

## case:unemittable-phones

The espeak-vocabulary wav2vec2 phone recogniser has no click tokens (ǃ ǀ ǁ ǂ ʘ) and no implosive tokens: any gate
about those phones is UNSUPPORTED for it by construction. A phone that IS in the vocabulary (for example ɬ) can still
be unusable when the recogniser does not emit it where real speech has it: that is measured, not assumed.

```bash
python examples/runners/phone_recognizer_runner.py --vocab-out $OUT/vocab.txt --model-dir $MODEL --manifest x --out x
python examples/runners/phone_recognizer_runner.py --manifest $OUT/real_rows.jsonl --audio-field path \
    --item-field path --system real --model-dir $MODEL --out $OUT/rec.jsonl
# then stit.recognition.unsupported_cells (vocabulary) and stit.recognition.emission_cells (real speech)
```

## case:quiet-voice-prompt

Output level tracks voice-prompt level, so a near-silent prompt produces near-silent output that is not a model
regression. `stit regress` measures the prompt of every generation (`prompt_*` gates, section `preconditions`) and
reports `output_minus_prompt_db` per generation.

## case:cwd-relative-manifest

A manifest whose relative audio paths were written relative to the author's working directory, not to the manifest,
passes from that directory and fails from any other. Every manifest loader in stit (`stit.manifest.load`,
`stit.genaudio.load`) reports it as `integrity.path_cwd_only` (or `integrity.path_ambiguous` when both resolutions
exist and differ).

## case:heldout-config-selection

A hidden-state probe's layer was chosen as the one with the best held-out AUC, and that same AUC was reported as its
calibration. Choosing any configuration on the held-out data biases the held-out score upward. A calibration must
fix its configuration before the held-out data is read (`prespecified`) or choose it on the fitting data (`fit`):
`stit contrast-validate --config-selected-on heldout` rejects every cell.

## case:no-effect-from-uncalibrated

An acquisition readout ("is the new sound realised on novel words?") was judged "not shown" with a band-energy probe
whose real-speech AUC was below the bar; re-read with validated probes, the effect was shown. A "no effect"
conclusion is a claim like any other: it needs an evaluator that can see the effect. In `stit regress`, a gate with
`"expect": "improvement"` must declare `needs`; without a usable cell its outcome is UNSUPPORTED with
`conclusion: refused`, and `no_effect` is produced only from a calibrated evaluator.

## case:segmenter-drops-modifier

A scoring segmenter that keeps only base letters returns `t` for `tˤ`: every tool built on it scores a pharyngealised
consonant as its plain twin, and the same happens to aspiration, palatalisation, labialisation, nasalisation,
ejectives, breathy voice and syllabicity, while some symbols vanish entirely. `stit segmenter-check --segmenter
pkg.mod:fn --atlas atlas.json --manifest labels.jsonl` (or `--segmenter-cmd`) runs any segmenter over the label
inventory and fails on every collapse and deletion. Contrast calibration refuses a pair the configured segmenter
cannot tell apart, so a merge can never be calibrated as if it were a contrast.

## case:label-is-not-a-sound

A front end can use an IPA symbol for something other than the sound the symbol names (for example a language whose
labels use `q`, a uvular stop, for a velar). Counting the symbol says only that the LABEL occurs (coverage level a).
Before any global correction: find which spellings produce it, check what the training audio contains with a
calibrated evaluator (level b), and record the result as evidence for the atlas. `stit atlas --inventory-reference
REF.json` flags such symbols (`label_value_suspect`); nothing in stit rewrites a label.

## case:declared-cross-backbone and case:filter-not-derived-plan

An evaluation driver refused to compare an encoder with a model directory whose base-model hash differed from the one
the encoder recorded. The guard was right. An intended cross-backbone test must be declared and reported as one
(`stit regress --cross-backbone`), never obtained by weakening the guard. Likewise, deriving an evaluation plan from a
training plan to score a subset changed the plan's hash and invalidated the adapter contract: select the subset at
scoring time instead (`--filter` on `regress`, `observe-audio`, `observe-recognition`, `observe-asr`,
`align-phones`); the filter file is hashed into the report header.

## case:lossy-scorer-vs-blind-recogniser

Two different failures look alike in a phone error rate. A LOSSY SCORER reduces reference and transcript to base
letters, so an aspirated, palatalised or ejective target that came out plain is counted correct. A BLIND RECOGNISER
cannot emit a mark (or a base, such as a click) at all, so no scorer can measure it with that recogniser. `stit
rescore-recognition` separates them: it rescores raw recogniser tokens under the segmentation contract (the scorer
is no longer lossy) and declares the recogniser-blind marks and bases, whose positions are counted UNSUPPORTED.
Item selection has the same trap: an evaluation that picks its target by a base-letter index can point at a marked
variant (a palatalised or ejective k counted as k, the release of an affricate counted as a fricative); the
contract segment at the target index must be checked before a target or control group is trusted.

## case:replay-self-prompt and case:mixed-relation-in-role

An adapter on a frozen multilingual backbone was trained with replay rows of the existing languages; in 16 of 23
languages those rows used the same recording as voice prompt and as target (`self_prompt`), while the backbone's
contract is prompt = start of a recording, target = the rest (or an independent recording of the speaker). Only those
16 languages degraded. Root cause SUPPORTED by a matched correction: with the rows rebuilt as prompt = start, target =
rest, the other languages' paired phone error was −.02 (adapter) and +.007 (replay-only) instead of +.07 / +.22
(recogniser evidence, no listening; [case-study-replay-prompt-contract.md](case-study-replay-prompt-contract.md)).

```bash
stit training-contract $DATA/adapt_train.jsonl --policy backbone --rows-out $OUT/contract_rows.jsonl \
    --fields target=filename,prompt=prompt_audio,language=language,transcript=ipa,role=role --out $OUT/contract.json
```

Fixtures: `cases/training_contract/replay_mixed_self_prompt.jsonl` (the defect: three languages self-prompted, two
built as continuations) and `cases/training_contract/replay_rebuilt_continuation.jsonl` (the same rows rebuilt).
Placeholder paths only: run them with `--manifest-only`.

## case:adapter-readout-without-preservation

The same adaptation was first read out with voice similarity and the frame-cap rate only, which looked healthy; the
paired per-language phone error against the immutable baseline showed the damage. `stit regress --adaptation
backbone` (or `settings.adaptation: "backbone"` in the candidate's generation rows) requires content preservation
(paired, per language), contrast preservation, completeness, prompt leakage and speaker similarity; a missing one is
an INCONCLUSIVE `adaptation.*` row. The defective readout's gate set is `cases/adaptation/voice_only_readout.suite.json`.

```bash
stit regress $OUT/gen.jsonl --candidate-system adapted --baseline-system base --adaptation backbone \
    --existing-langs $LANGS --recognition $OUT/rec.jsonl --observations $OUT/speaker.jsonl --registry $OUT/reg.json
```

## case:post-adaptation-eos-short-utterances

An adapter trained on a backbone whose end-of-speech head the trainer keeps frozen (and leaves out of the delta) moved
the states that head reads. On a few SHORT items the adapted model stopped at frame 1-2 (an empty output) where the
base model spoke normally: in the recorded case 6 of 46 items of at most 16 requested phones, none of 366 longer ones.
Per-language rates diluted it below their gates and a bounded phone error barely saw it. `stit regress --adaptation
backbone` now requires the `eos_calibration` dimension: `eos.empty` (≤ 2 frames from the generator's `frames`, or
near-zero active speech: an energy estimate), `eos.last_phone_missing` (recogniser, calibrated languages), `eos.cap_hit`
and `eos.long_trail`, each paired against the baseline on the short and long strata. The default gates
(`cases/adaptation/eos_calibration.suite.json`) are added when the spec has none.

```bash
stit regress $OUT/gen.jsonl --candidate-system adapted --baseline-system base --adaptation backbone \
    --eos-short-phones 16 --eos-content-langs $CALIBRATED --recognition $OUT/rec.jsonl --registry $OUT/reg.json
```

Whether such stops come from the head (they disappear when the first frames' stop decision is suppressed) or from a
short-text prompt regime of the base model is decided outside stit; see
[recipes-acquisition.md](recipes-acquisition.md) section 4.

## case:twin-confusion-after-acquisition

An adapter that acquired a pharyngeal fricative pulled the plain glottal fricative towards it: plain h was judged as
the pharyngeal by a validated probe more often than in the base model, and more with every training step, while every
other twin cell improved. A content-only gate passed it. With `--acquired LANG:MARKED|UNMARKED` (or `"acquired"` in the
spec), contrast preservation requires a paired gate declaring `"twin": {"marked", "unmarked"}` per contrast
(`cases/adaptation/twin_confusion.suite.json`); its measure is "the unmarked twin judged marked" (true = the confusion).
A balanced exposure of the twin removed the drift in the recorded case, but the 22-sentence cell left the gate
INCONCLUSIVE: such a row is reported `low_power` with the independent items needed, apart from a real effect.

## case:cleaning-coverage-loss

A conditioning clean-up that split recordings into a voice prompt (start) and a target (rest) dropped every row it
could not split. It removed a third of the affected hours, three quarters in one low-resource language, and six rare
segments from the corpus; the model retrained on it was worse in that language (exploratory recogniser). `stit
coverage-loss BEFORE AFTER` compares the two manifests per language (rows, unique hours, speakers, phone inventory,
tokens per phone, contrast pairs, segments leaving the vocabulary) and FAILs such a clean-up before any training.
Fixture: `cases/coverage_loss/{before,after}_clean_split.jsonl` (placeholder paths, durations in the rows; run with
`--manifest-only`).

## case:quiet-output-counted-as-silence

Generated speech follows the level of its voice prompt. With an absolute activity floor (`stit.acoustic`, -55 dBFS),
complete outputs whose speech sits around -55 to -60 dBFS were measured as all silence: no speech, and a "trailing
silence" equal to the whole clip. Any length or trailing-silence measure built on that floor is wrong for those
outputs. `stit.speech_bounds` sets its threshold from the clip's own robust peak and noise floor (99th / 10th
percentile frame levels), so a gain change does not move the boundaries. Its estimates still need a validation on
the audio they are applied to (recogniser end times as the reference; early-cut rate overall and on final voiceless
consonants; quiet copies with added noise; known truncated outputs) before a gate may use them.

```bash
python -c "from stit import speech_bounds as SB; print(SB.measure_file('$OUT/clip.wav'))"
```

## case:trailing-silence-is-not-length

A length-preservation check compared total generated frames of an adapted model against its reference. The
reference appended seconds of trailing silence to many outputs; the adapted model did not, and the check read the
removed silence as lost content. Trailing silence carries no content: compare length on effective speech duration
(`effective_speech_s_est`, speech end minus speech start), report total frames as an efficiency measure, and keep the
content checks (last phone reached, empty output) unchanged. A truncated output still loses effective speech, and an
output with no speech found counts as a complete loss.

### Content-aware boundary (`measure_hybrid`)

An energy boundary alone cut final quiet consonants and moved with added noise. `stit.speech_bounds.measure_hybrid`
anchors the boundary on recognised content: given the first / last frame in which an external phone recogniser
emitted a non-blank token, speech ends at the later of that content end and the energy end, but the energy end may
extend the content end only through contiguous frames above the clip's own noise floor (10th-percentile frame level
+ 6 dB); the start is symmetric. A clip without recognised content has no speech. The recogniser runs outside stit;
validate the combination against an independent reference (for example a neural VAD) before a gate uses it.


## case:deleted-token-passes-identity, case:pair-rule-blind-to-third-sound, case:pair-probe-is-not-identity

Three evaluator defects from one acquisition study (a uvular stop q against k, pharyngealised sibilants against
their plain twins), fixed in `stit.identity`:
1. **A deleted segment passed the identity rule.** The rule was a log-ratio of two window posteriors with a floor
   for absent symbols. A token whose expected symbol was absent got the floor on both sides, a ratio of zero, and
   passed every threshold below zero: the share "judged q" was reported as 0.70 and was 0.35 after the fix. A token
   without evidence is never positive; it stays in the denominator and is counted.
2. **A two-class rule cannot see a third sound.** "q rather than k" accepted tokens realised as p. Identity is
   judged against the best of every other symbol in the window.
3. **A pair probe is not an identity measure.** The probe marked 338 of 433 expected q tokens while the calibrated
   rule judged about a third of them q, and the plain twin k had moved toward ɡ: separation can come from damage to
   either side. The joint reading counts a token only when the base identity AND the modifier / contrast judgment
   hold on that token, reports the twin's false alarms and its substitutions beside it, and is INCONCLUSIVE when
   the identity rule has no validated cell (too few tokens of a class per speaker half, failed negative controls).
Calibration contract: real speech only, speaker-disjoint halves (threshold from one, rates from the other),
negative controls from other consonant classes, at least 20 tokens per class and half. A contrast without enough
plain tokens (for example h against ħ with a dozen plain tokens) is `not_tested`: collect real speech first.
Reproduce: `pytest tests/test_identity.py`.
## case:trainable-loss-weight, case:common-loss-drift
A flow-matching objective carried a small learned network giving the log-variance of each loss term. It was zero in
the released model and was trained with the backbone at a low learning rate: only its last bias moved, linearly with
the step count. Three consequences, none visible in a loss curve: every logged loss fell by the same amount per step
whatever the model did (conditional, unconditional and unseen-language series alike); losses of runs with different
step counts, or with and without that parameter in the trainable set, were not comparable; and the weight's
gradient was the largest component of the clipped gradient norm.
```python
from stit import loss_audit
loss_audit.trainable_objective_weights(names_given_to_the_optimiser, model_prefixes=("model.backbone.",))
loss_audit.common_linear_drift({"dev": [(step, value), ...], "dev_uncond": [...], "unseen": [...]}, after_step=2000)
```
The first check is a hard finding: freeze the weight at a documented reference value, keep it out of the optimiser,
of the clipped groups and of any weight average, and log the unweighted terms. The second is statistical: it says
where to look. Free-running measures (recognition, probes, listening) are not affected by this defect.
## case:report-missing-key
A summary table averaged `deletion_rate` over a scorer's items; the scorer wrote the deletion count and the reference
length instead. With a fall-back of zero for an absent value the table printed `0.000` in every cell and hid the
column for a day. Call `loss_audit.missing_report_keys(records, required)` before aggregating; report records that
lack a value as not measured and keep them out of the mean.
