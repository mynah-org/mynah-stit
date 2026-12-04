# Case study 3: replay rows that broke the prompt-target contract

Playbook for one failure of a backbone adaptation and the two permanent gates it produced:
`stit training-contract` (before training) and the backbone-adaptation requirements of `stit regress` (after
training). Commands use placeholders (`$DATA`, `$OUT`); outcomes on the real data are recorded by the project that
owns it.

## The failure (MEASURED)

A LoRA adapter on a frozen multilingual TTS backbone was trained to acquire a new language (Tamil), with replay rows
of the other languages mixed in to preserve them. The adaptation silently damaged those other languages:

| arm | paired phone error change on the other languages (95 % interval) |
|---|---|
| adapter with replay (backbone adapted) | +.068 [.048, .087] |
| replay-only control (no new-language rows) | +.225 |
| table-only (backbone frozen, only the new language's embedding table trained) | −.017 |

Only the 16 languages whose replay rows were `self_prompt` (the same recording used as voice prompt and as target)
degraded; the 7 languages whose replay rows were built otherwise did not. The replay-only control, which has no
new-language data at all, degraded more than the full adaptation: the damage came from the replay rows themselves.

## How it was detected, and why it was missed first

The first readouts reported voice similarity and the frame-cap rate only. Both looked healthy, so the adapter looked
promotable. The damage appeared only when the readout added a PAIRED per-language phone error against the immutable
baseline (same items, same seeds, base model vs adapted model) for every language, not just the new one.

## Root cause: SUPPORTED by a matched correction

The backbone's training contract is: prompt = the START of a recording (its first few seconds), target = the REST of
that recording (a continuation), or an independent recording of the same speaker. A `self_prompt` replay row gives the
whole recording as prompt and the same whole recording as target, so the model is trained to reproduce its prompt.

The first reading was PROBABLE (the split by language matched the split by row construction, and the replay-only
control isolated the replay rows). The correction run then rebuilt the defective replay rows as prompt = start of the
recording, target = the rest, kept the new-language data, the base model and the recipe, and read the result against
the same immutable base model with paired per-language phone error on the other languages:

| arm | defective replay rows | corrected replay rows |
|---|---|---|
| adapter with replay | +.068 [.048, .087] | −.021 [−.037, −.006] |
| replay-only control | +.225 | +.007 [−.009, +.024] |

With the rows corrected, the damage is gone in both arms and the new sounds are still acquired. The root cause is
therefore SUPPORTED, with these limits stated:

- evidence is a phone recogniser (calibrated for content in a few languages; the others are exploratory) and
  hidden-state probes; **nobody listened** to the audio;
- the comparison is not a single-variable change in every respect: the corrected evaluation also used rebuilt,
  contract-compliant prompts (the defective evaluation rows had a window of the target as prompt), and the corrected
  arms were first read at 1,500 training steps against 4,000 for the defective ones (earlier 1,500-step replications
  of the defective recipe showed the same damage; a 4,000-step corrected adapter also preserved content);
- one training seed per arm.

Later readouts of the same adaptations with the full gate (below) found two further, unrelated issues that the
content-only reading could not see: early stops on short items (`case:post-adaptation-eos-short-utterances`) and a
twin confusion in a second acquired language (`case:twin-confusion-after-acquisition`); see
[recipes-acquisition.md](recipes-acquisition.md).

## The two gates

### Before training: `stit training-contract`

```bash
stit training-contract $DATA/train.jsonl --policy backbone \
    --fields target=filename,prompt=prompt_audio,speaker=speaker,language=language,transcript=ipa,role=role \
    --rows-out $OUT/contract_rows.jsonl --out $OUT/contract.json
stit training-contract $DATA/train.jsonl --manifest-only       # no audio access: says what was not measured
```

Every row gets one relation class: `overlapping` (FAIL under the backbone policy: same path, same content hash, or
a prompt interval inside the target interval), `continuation`, `independent_same_speaker`, `different_speaker`
(FAIL unless `--policy evaluation` or `--allow different_speaker`), `reversed_segments` (WARNING), `no_prompt` (INFO),
`unknown` (NOT_MEASURED: an undecided row is never a pass; `--allow unknown` is refused). The composition table counts
the classes per role and language; a role whose languages are built differently is
`composition.mixed_relation_in_role` (FAIL when one of the classes fails). On a manifest shaped like the defective one
(synthetic fixture: `cases/training_contract/replay_mixed_self_prompt.jsonl`) it names the overlapping languages and
the others in one line; it has not yet been run on the real manifest (NOT VERIFIED there).

Also checked, with their evidence class stated: continuation boundaries (gap between prompt end and target start,
prompt duration range, short targets; with audio, a cut inside speech is an ENERGY ESTIMATE), target transcript
consistency (HEURISTICS, WARNING at most: a transcript identical to the prompt row's, a transcript that starts with the
prompt's, a segment rate far from the language median, a duration that runs past the recording's end), and speaker
identity (prompt speaker == target speaker when both are known; rows without both are INCONCLUSIVE).

### After training: `stit regress --adaptation backbone`

A candidate that changed backbone weights (declared with `--adaptation backbone`, or with `settings.adaptation:
"backbone"` in its generation rows, which `--adaptation` cannot switch off) must measure six dimensions:

| dimension | measured by (default gate ids; or any gate with `"dimension"`) |
|---|---|
| content_preservation | `preservation.existing_languages` / `preservation.sentences`, per language, with a computed PAIRED interval against the baseline |
| contrast_preservation | a gate with `"dimension": "contrast_preservation"` (a calibrated probe or recogniser cell); with `--acquired LANG:MARKED\|UNMARKED`, also a paired twin-confusion gate (`"twin"`) per acquired contrast |
| completeness | `content.missing`, `asr.missing_tail` |
| prompt_leakage | `content.prompt_leak`, `asr.prompt_leak` |
| speaker_similarity | `speaker.preservation` |
| eos_calibration | `eos.empty`, `eos.last_phone_missing`, `eos.cap_hit`, `eos.long_trail` (added by default), paired, with a mandatory short-utterance stratum (`--eos-short-phones`, default 16) |

A dimension without a measured confirmatory row is an `adaptation.<dimension>` row with outcome INCONCLUSIVE
(NOT MEASURED): the readout cannot pass, whatever voice similarity and cap rate say. Language rows whose evaluator has
no usable calibration cell are `exploratory`: reported, never deciding, and never enough to measure a dimension.
A measured dimension's row carries the worst outcome of its gates; an undecided one says whether it is `low_power`
(estimate inside the pass region, interval too wide; with the independent items needed) or a `possible_effect`.

## Recovery procedure

1. Run `stit training-contract` on the adaptation manifest; keep the per-row listing.
2. Rebuild every replay row of the defective languages as prompt = the first seconds of the recording, target = the
   rest (non-overlapping intervals, the transcript and duration of the target segment only), or with an independent
   recording of the same speaker as prompt.
3. Re-run `stit training-contract`: no `overlapping` row, no mixed role, and the transcript heuristics read.
4. Re-run the replay-only control against the IMMUTABLE baseline (the base model, never a previous adapter), with
   paired per-language content preservation on every existing language.
5. Gate before promoting: `stit regress --adaptation backbone` with all six dimensions measured on the calibrated
   languages. Do not promote on voice similarity and cap rate.
6. Record the confirming run's outcome in the project that owns the data (here: SUPPORTED, see above).

## Permanent cases

`case:replay-self-prompt`, `case:mixed-relation-in-role`, `case:adapter-readout-without-preservation`, and the later
`case:post-adaptation-eos-short-utterances`, `case:twin-confusion-after-acquisition`, `case:cleaning-coverage-loss`
([cases.md](cases.md)); synthetic fixtures in `cases/training_contract/` and `cases/adaptation/`.
