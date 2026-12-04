# Recipes: adding a sound or a language to a trained TTS backbone

Reusable, model-agnostic procedures from one project's acquisition work on a frozen multilingual voice-prompted TTS
backbone (adapters on the backbone plus new text-table rows, with replay rows of the existing languages). Each recipe
states what it is for, the procedure, the stit commands that check it, and its VALIDATION STATUS:

- **SUPPORTED**: a matched comparison (same data, seed, steps, items and seeds of the evaluation; only the recipe
  changed) moved the measured outcome in the expected direction, on recogniser / probe evidence;
- **PARTIAL**: it fixed what it targeted, but the gate is still open for another reason or for lack of power;
- **EXPERIMENTAL**: built and unit-checked, result PENDING;
- **PROCEDURE**: a rule of method; it is not an intervention with an effect size.

Every outcome below was read with phone recognisers and hidden-state probes calibrated on real speech, only in the
languages and contrasts where a cell was validated. **Nobody listened to the audio.** Numbers are from one training
seed unless stated. Paths are placeholders (`$DATA`, `$OUT`); the outcomes on real data are recorded by the project
that owns the data.

## 1. Corrected replay: prompt = start of the recording, target = the rest

**What for.** Replay rows of the existing languages keep them alive while the backbone adapts. They must follow the
backbone's prompt-target contract: the voice prompt is the START of a recording and the target the REST (a
continuation), or an independent recording of the same speaker. A row whose prompt is the target recording itself
(`self_prompt`) teaches the model to reproduce its prompt.

**Procedure.**
1. `stit training-contract $DATA/adapt_train.jsonl --policy backbone --rows-out $OUT/rows.jsonl`: no `overlapping`
   row, no role built differently per language (`composition.mixed_relation_in_role`).
2. Rebuild each defective row: cut the recording at a pause between words a few seconds in; prompt = before the cut,
   target = after it, transcript = the words after the cut. Rows that cannot be cut (too few words, no pause) are
   dropped, or get an independent same-speaker prompt; run recipe 5 on what that drops.
3. Re-run the contract check; then read the adaptation against the IMMUTABLE base model (recipe 6).

**Status: SUPPORTED** (case study 3, [case-study-replay-prompt-contract.md](case-study-replay-prompt-contract.md)).
Paired phone error on the other languages, adapted minus base: with defective replay rows +.07 (adapter) and +.22
(replay-only control); with corrected rows −.02 (adapter, 95 % interval [−.037, −.006]) and +.007 (replay-only,
[−.009, +.024]). The acquired sounds were kept.

## 2. Balanced acquisition: exposure of the unmarked twin

**What for.** Acquiring a marked phone (a pharyngeal fricative, an emphatic, a retroflex) can pull its unmarked twin
towards it: after training, the plain member is judged as the marked one more often than before
(`case:twin-confusion-after-acquisition`). In the recorded case the new language's rows carried the plain twin about
3.6 times less often than the marked phone, and the drift grew with training steps; replay rows of other languages
that contain the plain phone did not prevent it (the drift was specific to the new language's context).

**Procedure.**
1. Count target-pool tokens of the marked phone and its twin in the rows the trainer will actually draw
   (`stit atlas --weights` with the expected draws per row; unique audio with `--unique`).
2. Weight the rows that carry the twin (repeat them in the target pool) until twin exposure is at least about 0.8 of
   the marked phone's; cap the repeat factor (repeating a few rows many times risks memorising them). Rows not used
   before can be added only if they are not evaluation rows or speakers and contain no reserved novel word.
3. Keep everything else matched to the unbalanced run (data, replay, seed, steps, evaluation items and seeds).
4. Gate with the twin-confusion dimension (recipe 4 of the gate, `--acquired LANG:MARKED|UNMARKED`).

**Status: PARTIAL.** In the matched run (twin rows weighted ×3; twin : marked exposure 0.28 → 0.90) the twin drift
disappeared: plain h judged ħ .40 (base) → .375 (balanced) instead of .63 (unbalanced); content was preserved and the
other twin cells of the language still improved. The gate stayed INCONCLUSIVE, not PASS: the twin cell had 22 sentences (interval
−.02 [−.21, +.17]) and another twin cell (an emphatic) moved +.055 [−.02, +.13]. That is low power, not a failure
(recipe 7).

## 3. Contrastive twin margin (training objective)

**What for.** When balancing alone does not separate the twins: a teacher-forced margin term on the new language's
rows that contain either member. The text with the two members swapped must explain the real audio worse than the
true text, in both directions (twin rows push the twin away from the marked phone; marked rows keep the marked
phone). Implemented as a hinge on the difference of the flow-matching error between swapped and true text, same
audio, prompt, noise and time steps, with its own random stream; weight and margin fixed from a CPU calibration
before any GPU run; weight 0 reproduces the original trainer bit for bit.

**Limits.** It constrains teacher-forced training, not free-running generation (guidance, sampling, exposure bias);
it localises frames only implicitly; it never sees the twin in other languages. Only the probe readout under the
frozen gate decides whether generated twins move apart. In the recorded case the drift was not in the text-table rows
(their projection on the twin direction did not move), so a table-only anchor would not act on it.

**Status: EXPERIMENTAL, result PENDING** (one weight, one seed; trained, evaluation not read when this page was
written).

## 4. Post-adaptation EOS check, and an EOS head refit

**What for.** A trainer that keeps the end-of-speech head frozen (and leaves it out of the adapter delta) still moves
the backbone states the head reads. In the recorded case the adapted models stopped at frame 1–2 (an empty output) on
a few SHORT items that the base model rendered normally: a one- or two-step spike of the EOS logit at frames 1–2, then
back to normal. Items of at most 16 requested phones had 6 empty outputs in 46; longer items had none in 366. Pooled
per-language rates dilute this, and a bounded phone error barely sees an empty output
(`case:post-adaptation-eos-short-utterances`).

**Procedure (check, after every backbone adaptation).**
1. Generate a short-utterance stratum (items of at most N requested phones) as well as normal sentences, matched
   items and seeds against the base model. Record the generator's frame count per output (`frames` in the generation
   manifest) and whether it hit the frame cap (`hit_cap`).
2. `stit regress $OUT/gen.jsonl --candidate-system adapted --baseline-system base --adaptation backbone
   --eos-short-phones 16 --eos-content-langs $CALIBRATED --recognition $OUT/rec.jsonl --registry $OUT/reg.json`.
   The `eos_calibration` dimension reads, paired on the short and long strata: empty outputs (≤ 2 frames or near-zero
   active speech, an energy estimate), stop before the last reference phone (recogniser, calibrated languages only),
   frame cap, long trailing silence. A missing stratum or measure is INCONCLUSIVE, never PASS.
3. Separate two causes before repairing: suppress the EOS decision for the first few frames on the failing items
   (a diagnostic run, not a fix). If the outputs become normal speech, the head fires early on the adapted states
   (calibration). If the base model itself does not say the requested word there (for example it continues or echoes
   the voice prompt on a one-word request), it is a prompt / short-text regime, not a head threshold, and a refit will
   not fix it. Short evaluation items whose prompt content the base model already echoes should be reported apart.

**Repair (head refit).** Refit only the EOS head on the adapted model's OWN free-running states (dump trajectories with
the head silenced past the expected end, label frames from the audio conservatively, fit a regularised linear head
towards the existing one, replay offline, confirm free-running on held-out items, then re-gate). A refitted head
belongs to one backbone state: it is never a training parent; refit again after any further backbone training.

**Status.** Check: PROCEDURE (implemented in `stit regress`). Cause split on the recorded case: INCONCLUSIVE under its
pre-registered rule (5 of 8 failing outputs recovered by suppression; 70 % needed): two-word items recovered (head
calibration), one-word items did not (prompt echo of the base). Head refit after adaptation: PENDING. (A head refit
fixed late and early stops of the un-adapted backbone before: [case-study-eos-recovery.md](case-study-eos-recovery.md).)

## 5. Coverage-loss audit before training on a cleaned manifest

**What for.** A clean-up can cost a low-resource language far more than the corpus as a whole. In the recorded case
a conditioning clean-up that split recordings into prompt and target removed 33 % of the affected languages' hours
overall, 74 % in one low-resource language, and six rare segments from the corpus; the model retrained on it was worse
exactly there (that language's phone error rose by about .10, exploratory recogniser), while the effect the clean-up
was meant to remove was not measurable on the calibrated languages.

**Procedure.**
```bash
stit coverage-loss $DATA/train_before.jsonl $DATA/train_after.jsonl --pair 'ħ|h' --out $OUT/coverage.json
stit coverage-loss ... --manifest-only          # durations from the rows; rows without one: hours NOT MEASURED
```
Per language: rows, distinct rows, UNIQUE hours (never weighted), speakers, phone inventory, tokens per phone,
marked / unmarked contrast pairs (by default every marked phone whose plain base is in the inventory, plus `--pair`),
segments that leave the vocabulary. Defaults (`--config` to change; engineering values, not calibrated harm
thresholds): FAIL when a language loses more than 50 % of its unique hours, or a language, phone, contrast member or
vocabulary segment disappears; WARNING above 20 % of hours or speakers lost, a contrast member under 20 tokens, a phone
losing more than half its tokens. Fix the builder (keep the hours: cut where possible, independent prompts where not)
before spending GPU time; a FAIL kept on purpose is a recorded decision.

**Status: PROCEDURE.** The audit reports label counts and declared durations; that a given loss harms a retrained
model is a hypothesis per case.

## 6. Gates with frozen rules and pre-registration

**What for.** An adaptation readout that reports only voice similarity and the frame-cap rate looked healthy while the
other languages were damaged (`case:adapter-readout-without-preservation`); a content-only gate passed an adapter
that the full gate failed on twin confusion.

**Procedure.**
1. Write the decision rule before the first readout on any data, record its hash, and do not change it after seeing
   results. A rule change is a new rule version, decided before the next readout, never applied to a readout already
   seen.
2. Read every candidate against the IMMUTABLE base model on matched items and seeds; a cumulative stage is read
   against the base AND against the earlier acquisition checkpoint (forgetting).
3. Required dimensions (`stit regress --adaptation backbone`): content preservation (paired, per language),
   contrast preservation (including twin confusion of every acquired contrast, `--acquired`), completeness, prompt
   leakage, speaker similarity, EOS calibration (short stratum). A missing one is INCONCLUSIVE.
4. A PASS carries its limitations, written next to it: leakage detectors without a sensitivity cell give lower
   bounds only ("not detected", never "absent"); contrasts of languages without a validated probe are NOT MEASURED;
   recognisers are calibrated for a few languages; probes are validated on their own language only.
5. A content-only gate lets the next experiment start; it is not validation.

**Status: PROCEDURE.** On the recorded case the frozen gate failed both known-bad references (defective adapter on
content; defective replay-only on content, empty outputs, prompt echo and every twin), passed the frozen-backbone
table-only arm with its limitation flags, and failed an adapter that the content-only gate had passed (twin
confusion).

## 7. Low power: more independent items before more training

**What for.** A wide interval whose estimate is inside the pass region is not a failure and not a pass. Reading it as
either, or training more to "fix" it, wastes GPU time.

**Procedure.** `stit regress` marks such a gate `power.status: low_power` with `units_needed` (independent items, at
the same estimate and spread; approximate, the half-width scaled as 1/√n; at a zero rate, the rule of three, 3 /
margin), and a dimension whose undecided gates are all low-powered `reason_code: low_power`. An estimate at or beyond
the threshold is `possible_effect` instead. For low power: extend the evaluation set with NEW independent items (new
sentences and speakers for the cell, chosen before the readout), keep thresholds and rule unchanged, and re-read the
same checkpoint. Train again only when the extended readout shows an effect.

**Status: PROCEDURE.**

## Permanent cases

`case:replay-self-prompt`, `case:mixed-relation-in-role`, `case:adapter-readout-without-preservation`,
`case:post-adaptation-eos-short-utterances`, `case:twin-confusion-after-acquisition`, `case:cleaning-coverage-loss`
([cases.md](cases.md)).
