# Generated-audio regression, recogniser interface, training-audio scan and exposure atlas (experimental)

All of this is opt-in and experimental (schemas `/0`). The core stays numpy + soundfile + stdlib: models run in
external runners and reach stit as observations or recognition records.

## 1. Generation manifest (`stit.generation/0`)

JSONL, one row per generated file. Required: `item`, `system`, `audio`. Recommended: `seed`, `lang`, `ipa` (what the
system was told), `text`, `target_ipa` (the span whose realisation is checked, e.g. a word inside a carrier),
`condition` (position or setting group, e.g. `isolated`, `carrier_initial`), `kind` (`word`, `sentence`),
`settings` (recorded, never interpreted), `voice_prompt`, `hit_cap` (the generator stopped at its frame cap),
`observations` (precomputed measures, each with its evaluator name and version).

- The matched key is `item#s<seed>`; the statistical unit of a paired comparison is the `item` (seeds of one item
  are averaged before testing).
- Relative paths resolve against the manifest's directory (or `--root`). A path that resolves only from the current
  working directory is a hard integrity failure (`integrity.path_cwd_only`), as in every stit manifest.
- Every key attempted by any system is in the attempted universe: an item one system lost stays in that system's
  denominator as a failure (`missing_as`), never silently dropped.

## 2. What is measured

| source | measures (boolean = the failure; numeric for reports) | evidence |
|---|---|---|
| `stit.acoustic` + `stit.genaudio` (numpy) | integrity (missing, unreadable, NaN / inf), `empty`, `near_silent`, `very_quiet`, `clipped`, `long_lead`, `long_trail`, `internal_pause`, `premature_end`, `overlong` (per requested phone), `cap_hit`; prompt: `prompt_missing`, `prompt_near_silent`, `prompt_level_out_of_range`, `prompt_snr_low`, `prompt_clipped`, `output_minus_prompt_db` | energy estimates (`_est`), thresholds from earlier project scripts; not calibrated harm thresholds |
| `stit.recognition` over `stit.recognition/0` records | `content_dist` / `content_missing` (best-window match of the target), `first_phone_bad` (by `condition` = position), `extra_material`, `per` / `gross_content`, `prompt_leak` / `prompt_leak_flag`, and the chance-level controls `*@chance` | a recogniser's output: usable only with a validated calibration cell per language |
| external runners (any) | e.g. `speaker_sim`, probe scores, VERSA metrics, as `stit.observation/0` | as calibrated by the registry |

## 3. Recogniser runner interface (`stit.recognition/0`)

One record per recognised file: `item` (the generation key, or a recording id), `system` (`real` for recordings,
`prompt` for voice prompts, item = the prompt path as written in the manifest), `recogniser` (name, version, weights
sha256, decoder), `status`, `phones` (the recogniser's own tokens, in order), `times` (seconds per phone) and
`confidence` (per phone) when the decoder gives them.

`examples/runners/phone_recognizer_runner.py` implements it for a wav2vec2 CTC phone model (greedy decoding, CTC
frame spans, mean frame posterior; resumable; `--prompts` also transcribes voice prompts; `--vocab-out` writes the
output inventory). `stit align-phones` prints the expected-vs-observed alignment (substitutions, omissions,
insertions with times and confidences). `expected_g2p` and `observed_recognition` are separate fields everywhere:
ASR text passed through a G2P is not an acoustic measurement and must never be fed in as `phones`.

## 4. Calibration before use

- `stit calibrate-recognition REAL.jsonl --recognition REC.jsonl --registry-out REG.json`: per language and content
  measure, the clean false-positive rate on real recordings of the requested text (`clean_fp`, default max 0.10) and
  the gap between the flag rate against another word of the language and the real rate (`chance`, default ≥ 0.30).
  Fewer than 20 real recordings: `not_tested`.
- `stit.recognition.unsupported_cells` / `emission_cells`: a phone outside the recogniser's output inventory gets a
  rejected `representable` cell; a phone inside it that the recogniser does not emit where real speech has it gets a
  rejected `real_speech` cell. Both make every gate about that phone UNSUPPORTED.
- `stit contrast-validate TOKENS.jsonl`: an acoustic cue or a hidden-state probe score on real speech (word
  bootstrap AUC, permutation null within contexts, unseen words, unseen speaker groups), per context and pooled.

## 5. Gates (`stit regress`)

```bash
stit regress GEN.jsonl --candidate-system cand --baseline-system base \
    --recognition REC.jsonl --observations SPEAKER_OBS.jsonl --registry REG.json \
    [--spec gates.json] [--existing-langs en,it] [--exploratory] --out report.json
```

The gate spec is a `stit.suite/0` document (`python -c 'import stit.regress as r; print(r.default_spec())'` prints
the defaults). Each gate keeps its denominators (attempted, measured, abstained, error, missing) and gets one
outcome with a reason:

| outcome | meaning |
|---|---|
| PASS | the rate is under `max_rate` with its Clopper-Pearson 95 % interval, and the paired interval against the baseline is under the margin |
| WARN | over `warn_rate`, or over `max_rate` with an interval that still includes it |
| FAIL | the interval is beyond `max_rate`, or a paired worsening beyond the margin is demonstrated; integrity gates fail deterministically |
| INCONCLUSIVE | too few items, abstentions or runner errors over the limit, an interval that straddles the threshold or margin, a calibration cell never tested |
| UNSUPPORTED | no calibration cell for the language / condition, a rejected cell, or nothing measured the gate's input |

Sections are reported separately: `integrity` (hard), `preconditions` (voice prompts), `generation`, `content`,
`speaker`, `preservation` (normal sentences, existing languages). The paired part uses `stit.paired` and is marked
`paired_interval_calibration: NOT_CALIBRATED` unless the gate cites a calibration study (`compare.calibrated_by`).
`--exploratory` reports everything and promotes nothing (verdict INFO, exit 0).

The paired core also reports a worst-case interval over every attempted unit (`paired_version: 3`). A gate may opt into
that bound with `compare.missing: "attempted"`; binary values use `[0, 1]`, while numeric values must declare a
finite `compare.value_range: [low, high]` containing all observed values. The default remains `"excess"` for
compatibility with earlier reports.

## 6. Training-audio scan (`stit scan`)

`stit scan MANIFEST --out-dir DIR --workers N` measures every unique row once (a weighted manifest's repeats are
measured once), in worker processes, and appends one `stit.scan/0` line per row to `records.jsonl` keyed by audio
sha256 + window + evaluator identity. It resumes after an interruption (SIGINT / SIGTERM stop cleanly; the next run
skips what is done) and writes `progress.json` (throughput) and `summary.json` (per language and corpus
distributions and flag counts; `--summary-only` rebuilds it). A scan triages; it never drops a row.

## 7. Exposure atlas (`stit atlas`)

Per phone and per phonetic class (manner and the contrast features of `stit.phonetics`): tokens, utterances,
word-initial share, tokens per language, languages with at least `--lang-min` tokens; single-language phones and
thin-support phones. Every manifest row counts (repetition is exposure) unless `--unique`. `--reference` compares the
phone table with another atlas. It counts labels, not acoustics: audit the labels (`stit inventory`) first.

### Three levels of phonetic coverage

The atlas never merges these into one number; every phone and class carries all three (`coverage`):

| level | meaning | evidence | default |
|---|---|---|---|
| (a) `label` | the symbol occurs in the training labels | counted from the manifest | `present` |
| (b) `acoustic` | the TRAINING recordings behind those labels contain the sound | a calibrated probe / recogniser cell applied to the training audio, with n (`--evidence`, `--registry`) | `not_verified` |
| (c) `generative` | the model produces the sound when asked | a calibrated evaluator on generated audio, per language / context | `not_measured` |

A positive (b) / (c) status is kept only when its cited cell is validated in the registry. The text report says
"ONLY LEVEL (a) IS KNOWN" when no evidence was given. With `--inventory-reference`, a symbol concentrated in one
language whose reference inventory does not list it is flagged `label_value_suspect`.

## 8. Training-job preflight (`stit preflight`)

```bash
stit preflight train.jsonl --valid eval.jsonl --plan plan.json --field-map path=audio,transcript=ipa \
    --orthography cases/inventory/ta_orthography.json --readouts readouts.json --registry registry.json
```

Exit 1 (the job must not start) on a hard integrity violation: schema, missing or unreadable audio, latents without
audio, working-directory-dependent paths, conflicting duplicates, train / eval text or clip overlap reported by
`profile`, speakers shared between train and eval (`--speaker-disjoint`, default every language), a plan whose
`status` is not PASS. Identical repeated rows are INFO (a weighted manifest repeats rows on purpose). Reported without
blocking: the label audit where rules exist, the exposure of the training labels, and every declared evaluator
readout with its calibration state; a readout without a usable cell is `INCONCLUSIVE_IN_ADVANCE`.

## 9. Calibration helpers for the remaining gates

- Prompt leak: `stit calibrate-recognition REAL.jsonl --leak-positive ECHO.jsonl --recognition REC.jsonl ...` where
  ECHO holds the same real recordings with an unrelated voice prompt planted before them
  (`stit.faults.prepend_echo`); cells `prompt_leak_flag` with `clean_fp` and `sensitivity` per language.
- Speaker similarity: `stit.calibration.pair_cell` from scores of same-speaker and different-speaker pairs of real
  recordings (AUC bar, equal error rate, the threshold for the gate's `fail_if`).
- Energy estimates: `examples/runners/vad_runner.py` (Silero VAD, ONNX) gives VAD boundaries on the same files for a
  cross-check; it is a second instrument, not ground truth.

## 10. Orthographic ASR backend (optional)

Two evaluator families, never mixed: ORTHOGRAPHIC ASR (`stit.asr/0`, `stit.asrtext`, measures `asr_*` and the
`text_content` tail measures with the ASR as upstream) and ACOUSTIC PHONE RECOGNITION (`stit.recognition/0`,
`stit.recognition`). An ASR transcript converted to IPA is not an acoustic observation: `stit.asr/0` records that
carry phones or IPA are refused.

```bash
python examples/runners/omni_asr_runner.py --manifest gen.jsonl --weights $W --tokens $T --code-dir $CODE \
    --name omni-ctc-v2-1b --out asr_1b.jsonl --cache asr_cache.jsonl            # CPU; --device cuda optional
stit observe-asr gen.jsonl --asr asr_1b.jsonl --obs-out obs_asr.jsonl
stit calibrate-asr real_and_faults.jsonl --asr asr_1b.jsonl --registry-out asr_registry.json
stit asr-cascade gen.jsonl --asr asr_1b.jsonl --select-out uncertain.jsonl     # then run the 3B on uncertain.jsonl
stit asr-cascade gen.jsonl --asr asr_1b.jsonl --second asr_3b.jsonl            # how often the 3B changes a flag
stit asr-consistency train.jsonl --asr asr_1b.jsonl --text-field text          # manifest audio / text mismatches
stit regress gen.jsonl --candidate-system cand --baseline-system base --asr asr_1b.jsonl --registry asr_registry.json
```

Calibration (`calibrate-asr`): per language, real recordings of the requested text give the clean false-positive
rate of every flag; the same recordings with planted faults (`stit.faults`: `cut_tail`, a repeated tail through
`repeat_segment`, `prepend_echo`) give the sensitivity of the flag that fault targets. A language without such cells is
`not_tested` and its `content_asr` gates are UNSUPPORTED, whatever languages the model advertises. Word times are CTC
spikes: they are not exposed as an alignment measure until a timing calibration exists.

Cascade: the small model screens everything; an item is uncertain when its mean CTC confidence is under 0.85, its
transcript has fewer than 5 characters, or its CER is within 0.1 of the gross threshold. `asr-cascade --second`
reports, separately for uncertain and certain items, how often the large model changes a flag.

## 11. The IPA segmentation contract (`stit.ipa-seg/1`)

Every STIT path that compares phones (recogniser alignment and content measures, the window match, prompt leak,
probe token location, the atlas) segments IPA through `stit.segmentation`, which is `stit.phonemes.phones` with its
contract options on NFC text. A segment keeps every modifier and diacritic with its base: aspiration, breathy voice,
ejective, palatalisation, labialisation, velarisation, pharyngealisation, nasalisation, length (kept; dropping it is
the declared equivalence `ignore_length`), syllabicity, voicelessness, dental / raised / lowered marks, creaky voice;
a tie bar joins affricates and double articulations; prenasalisation and click accompaniments written before the base
(ⁿd, ᵑǃ, ᶢǃ) belong to it; ç stays the palatal fricative; stress and tone letters are their own items. Joining the
segments of a word reproduces its NFC form.

Equivalences are a separate layer, applied only when named, and recorded with the contract id in every report:
`ascii_g`, `ignore_length`, `ignore_tone`, `ignore_stress`, `untie`, `strip_marks:<chars>`. A phone recogniser
comparison declares `ascii_g`, `untie`, `ignore_stress`, `ignore_tone` by default; the marks a recogniser cannot emit
(`segmentation.recogniser_blind_marks`) are declared with `strip_marks:` and their cells are UNSUPPORTED, never
"recovered". `stit segmenter-check --vs-contract` reports where another segmenter disagrees with the contract.

## 12. Backbone adaptation readouts (`stit regress --adaptation backbone`)

A candidate that changed backbone weights (an adapter or LoRA on the backbone, a fine-tune) must measure five
dimensions before it can pass: `content_preservation` (per language, with a computed paired interval against the
immutable baseline; default gates `preservation.existing_languages`, `preservation.sentences`),
`contrast_preservation` (a gate declaring `"dimension": "contrast_preservation"`), `completeness` (`content.missing`,
`asr.missing_tail`), `prompt_leakage` (`content.prompt_leak`, `asr.prompt_leak`) and `speaker_similarity`
(`speaker.preservation`). Each becomes a row `adaptation.<dimension>` in section `adaptation`: PASS when a
confirmatory row of that dimension was measured (its own outcome decides in its own section), else INCONCLUSIVE with
"NOT MEASURED". Language rows an evaluator has no usable cell for become `role: exploratory`: reported, never
deciding, never enough to measure a dimension. The mode is set by `--adaptation backbone|table|none` or by
`settings.adaptation` in the candidate's rows; a declared backbone adaptation cannot be switched off (exit 3).
Voice similarity and cap rate alone never pass ([case-study-replay-prompt-contract.md](case-study-replay-prompt-contract.md)).

Three later additions, each from a failure the first version of the gate could not see:

- `eos_calibration` (sixth dimension; section `eos`). Default gates `eos.empty`, `eos.last_phone_missing`,
  `eos.cap_hit`, `eos.long_trail` (`regress.eos_gates`, `cases/adaptation/eos_calibration.suite.json`), added in
  backbone mode when the spec has no gate of this dimension. Each is grouped by length stratum (`by: "length"`:
  `short` = at most `--eos-short-phones` requested phones, default 16, from the attempted universe's `n_phones`;
  `long` = more) and is PAIRED only (margins .02 / .02 / .02 / .05, engineering defaults; with no changed unit the
  bound is the rule of three, so 150 short items are needed to PASS at .02). The dimension needs a baseline, a short
  stratum and a paired short row of every measure; otherwise INCONCLUSIVE (NOT MEASURED). `empty` is true for a
  generator `frames` count <= 2 (`genaudio.CFG.empty_max_frames`) or near-zero active speech (energy estimate);
  `last_phone_missing` is recogniser-based (some optimal alignment deletes the last requested phone; a substitution
  counts as reached) and needs a clean false-positive cell for every language in the pooled row
  (`--eos-content-langs` restricts it to the calibrated ones).
- Twin confusion. `--acquired LANG:MARKED|UNMARKED,...` (or `"acquired"` in the spec) declares the contrasts the
  adaptation acquired; contrast preservation then also needs, per contrast, a paired gate declaring
  `"twin": {"marked": ..., "unmarked": ...}` whose measure is true when the unmarked twin is judged as the marked member
  (`cases/adaptation/twin_confusion.suite.json`). A rise beyond the margin FAILs, even when the marked phone itself was
  acquired.
- Low power. An INCONCLUSIVE gate row gets `power`: `low_power` when its estimate is inside the pass region and the
  interval (or the minimum evidence) is what keeps it open, with `units_needed` (independent items at the same estimate
  and spread: approximate, half-width scaled as 1/√n; rule of three at a zero rate), or `possible_effect` when the
  estimate is at or beyond the threshold. A measured dimension's row carries the worst outcome of its confirmatory
  gates, with `reason_code` `low_power` (every undecided gate low-powered; `units_needed`), `possible_effect`,
  `effect` (FAIL) or `inconclusive`; `adaptation.low_power` lists the low-powered dimensions. Low power calls for more
  independent evaluation items with the rule unchanged, not more training.

## 13. Prompt-target training contract (`stit training-contract`)

```bash
stit training-contract train.jsonl [--policy backbone|evaluation] [--allow CLASS] \
    [--fields target=filename,prompt=prompt_audio,speaker=speaker,language=language,transcript=ipa,role=role] \
    [--manifest-only] [--rows-out rows.jsonl] [--config cfg.json] --out contract.json
```

Classes per row: `overlapping`, `continuation`, `independent_same_speaker`, `different_speaker`,
`reversed_segments`, `no_prompt`, `unknown`. Default field names: target `filename|audio|audio_path|path`, prompt
`prompt_audio|prompt_path|prompt`, `speaker`, `prompt_speaker`, `language|lang`, transcript `ipa|text|transcript`,
`prompt_ipa|prompt_text`, `prompt_start`, `prompt_end`, `prompt_duration`, `target_start|start`, `target_end`,
`duration`, `self_prompt`, `role`, `id`. Same recording = same resolved path, same file, or (with audio) same sha256.
Interval rules: without any interval, a same-recording row is `overlapping`; a missing target start with a duration
means start 0 (stit convention); a missing prompt or target interval otherwise gives `unknown`. A different
recording's speaker comes from `prompt_speaker` or from the row whose target is that recording. Policy `backbone`:
overlapping and different_speaker FAIL, reversed WARNING, no_prompt INFO, unknown NOT_MEASURED; `evaluation`: a
different speaker is INFO. Thresholds (`CFG`: gap 1.0 s, prompt 2-10 s, target ≥ 0.5 s, rate factor 1.6 over at
least 8 rows per language) are engineering defaults, not calibrated. Manifest-only mode lists every check it did not
measure (a WARNING, never a silent pass).

## 14. Coverage lost by a manifest clean-up (`stit coverage-loss`)

```bash
stit coverage-loss before.jsonl after.jsonl [--pair 'ħ|h'] [--no-default-pairs] [--speaker-field speaker] \
    [--manifest-only] [--config cfg.json] [--field-map path=audio,transcript=ipa] --out coverage.json
```

Per language, before vs after: rows, distinct (path, start) rows, UNIQUE hours (durations of the distinct rows, from
the `duration` field or, with audio access, the file; never weighted; prompts not counted), speakers, phone inventory
and tokens per phone (segmentation contract, counted by `stit.atlas` on the distinct rows), contrast pairs (default:
every phone with marks whose plain base is in the language's inventory before, plus `--pair`), and the segments that
leave the whole vocabulary. `CFG` defaults: FAIL above 50 % unique hours or speakers lost, and when a language, a phone
(>= 1 token before), a contrast member or a vocabulary segment disappears; WARNING above 20 %, for a contrast member
falling under 20 tokens, and for a phone losing more than half of its tokens (with >= 20 before). Rows without a
duration in manifest-only mode leave that language's hours NOT MEASURED. Label counts, not acoustics: a loss is a
reason to fix the builder before training, and its harm to a retrained model is a hypothesis per case
([recipes-acquisition.md](recipes-acquisition.md) section 5).
