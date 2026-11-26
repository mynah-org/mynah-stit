# Case study: recovering end-of-speech (EOS) behaviour in a fine-tuned Pocket TTS checkpoint

This is the record of one recovery phase in the source project, and of what it changed in stit. It describes
facts only. Labels:
- **VERIFIED**: read in code, or reproduced exactly.
- **MEASURED**: our own numbers; the method is stated.
- **HYPOTHESIS**: proposed, not yet separated from the alternatives.
- **NOT VERIFIED**: not checked.

Context (docs/failure-modes.md §6, §7, §9, §10): the incumbent checkpoint of a unified 21-language phonemic mix,
fine-tuned with the upstream trainer unchanged, often ran to the 30 s generation cap in free-running generation. It
capped on 15–20 % of the African evaluation items with the production decoder (CFG 2, EOS threshold −1). WER-based
selection did not see this. Teacher forced on real audio, the same checkpoint separated the true end from internal
pauses almost perfectly.

Three interventions were tried. Two did not beat matched controls. One worked, as a checkpoint-level correction.

## 1. Negative result: data-only correction of the EOS targets (experiment X)

- **What changed.** The last spoken word's end was clipped to an energy speech-end estimate + 0.25 s, only where the
  aligned end was clearly later and the removed span was quiet relative to the word itself. That changed 12 % of the
  manifest lines. An ASR truncation check on 336 old-end / new-end pairs showed end losses at noise level (7 against
  11 in the opposite direction). The same rule is `stit eos-fix`.
- **Design.** The incumbent was resumed with its optimizer and EMA for +1000 steps at a low learning rate. There
  were two arms, control and corrected targets. Rows, sampling, seeds and validation were identical.
- **Result (MEASURED).** African cap rate at −1:

  | arm | raw +500 | raw +1000 | EMA +500 | EMA +1000 |
  |---|---|---|---|---|
  | control | .193 | .090 | .164 | .161 |
  | corrected targets | .242 | .116 | .173 | .167 |

  No corrected language improved, and WER was equal. The acceptance criterion was not met.
- **Reading.** At this dose (12 % of rows, +1000 steps on a model trained 13k steps on the uncorrected targets),
  the data correction is not a repair. It is not refuted as a cause: the correction is conservative, it hardly
  touches some languages, and a short low-LR run may not undo learned behaviour. The control alone moved from .193
  to .090 in 500 steps, so a difference below about .05 is not detectable from one milestone of this size.

## 2. Negative result: EOS loss weight 0.3 (R1)

- **What changed.** `eos_loss_weight` 0.1 → 0.3, the only change in the config. The upstream README calls 0.1–0.3
  neutral for intelligibility and quality.
- **Design.** Same parent, optimizer and EMA, learning rate, data, sampling and seeds as experiment X. A second,
  replicate control was run alongside it.
- **Result (MEASURED).** African cap rate at −1:

  | milestone | control (exp. X) | replicate control | EOS weight 0.3 |
  |---|---|---|---|
  | +250 raw | — | .152 | .161 |
  | +500 raw | .193 | .113 | .147 |
  | +1000 raw | .090 | .119 | .152 |
  | +500 EMA | .164 | .173 | .215 |
  | +1000 EMA | .161 | .182 | .164 |

  The 0.3 arm was never below both controls. At +1000 it was worse than both on the African items, and worse on the
  European and short-text suites.
- **Run-to-run variance.** The two controls, same recipe and parent, differ by .08 at +500. That spread is as large
  as any plausible effect of these interventions. A single control would have made either result look like an
  effect.
- **EMA inertia.** A resumed EMA with decay 0.999 keeps .61 of the parent's weights at +500 and .37 at +1000
  (`stit ema-inertia`). The EMA columns above mostly show the parent.

## 3. Positive result: the EOS head refitted on free-running states (D1)

**Method.**
- The free-running generations of the incumbent were dumped with every step's conditional and unconditional
  backbone states.
- A logistic head was fitted offline, on CPU, on the CFG combination the decoder thresholds (2·cond − uncond):
  - L2 towards the original head;
  - item-balanced, so the long tails of capped items do not dominate;
  - acoustic weights and decoder unchanged.
- Frames were labelled conservatively:
  - an item was used only when an energy end and the end of the last ASR (CTC) emission agree within 0.5 s, the CER
    is below 0.5 and no speech follows a pause longer than 1 s;
  - items rejected only because their two ends disagree add negative frames, up to the earlier end − 0.1 s.
- The original head ranked frames almost perfectly (frame AUC .9994 on labelled frames). So the free-running failure
  was calibration, not ranking.

**Three disjoint item sets.**

| role | items | use |
|---|---|---|
| fit | evaluation items outside the half sets, seed 2 | learn the head |
| calibration | the half sets, seed 1 | choose the bias shift only (they had already been seen once) |
| final | new FLEURS / Common Voice test utterances whose sentence and clip appear in no earlier set; 24 per African language, 12 per European language | the decision, used once, seeds 5 and 6 |

The selection rule was fixed before the final evaluation: the least negative shift with no premature stop and caps
within the native gates. If none reaches zero premature stops, take the fewest within the cap gates.
- No shift reached zero. The selected shift was −2.8: 3 premature stops, 3 / 336 African caps on calibration.
- **Correction found when archiving (VERIFIED).** The rule was applied on a 0.25 grid, where it selects −2.75. A
  printout rounded that to −2.8, and −2.8 is what was built and evaluated. On a 0.1 grid the same rule selects −2.6.
  The final evaluation is unaffected, because it never informed the choice. But the evaluated head is 0.2 more
  conservative than the rule's fine-grid choice.

**Final results (MEASURED; the same file with only the EOS head replaced; production decoder; n = 168 per set and
seed; counts on attempted items).**

| set | caps before | caps after | mean duration (s) | WER before → after |
|---|---|---|---|---|
| African, seed 5 | 33 (.196) | 0 | 13.40 → 8.95 | .358 → .351 |
| African, seed 6 | 25 (.149) | 0 | 12.60 → 9.05 | .347 → .343 |
| European clone, seed 5 | 7 (.042) | 0 | 9.26 → 7.85 | .194 → .191 |
| European clone, seed 6 | 3 (.018) | 0 | 9.14 → 7.80 | .181 → .182 |
| European native, seed 5 | 0 | 0 | 7.41 → 7.20 | .153 → .148 |
| European native, seed 6 | 0 | 0 | 7.39 → 7.16 | .156 → .146 |

- **Truncation.** The refitted head stopped earlier on 290 of 1008 items, almost all of them trimmed trailing
  silence (the words were complete in the ASR). 4 candidates were reviewed one by one: 2 were truncated (2 / 1008).
- **Native gates.** Every measured gate passed on both seeds, none NOT MEASURED. These covered caps, wasted seconds,
  speech after a pause, repeats, prompt leakage, failed generations, the short-text suite and the speaker margin.
  The original checkpoint failed on caps, wasted seconds and speech after a pause.
- **Phonemic control.** Contrast benches and the fix suite were unchanged or within seed noise. This is expected:
  the acoustic frames before the stop are identical.
- **Regression recorded.** On long texts (4 joined sentences) the refitted head capped 3 / 84 on each seed, against
  1 / 84 and 0 / 84 before. These were texts on which the model already degraded. The fit only covered generations
  of up to 30 s.

**Reading.**
- The free-running backbone carries enough linear information to stop correctly. Refitting only the EOS head
  removed the end-of-speech failures on held-out sentences and new seeds.
- This is a checkpoint-level correction, not a training recipe. Any later fine-tune retrains the head.
- Nothing was promoted on this evidence alone.

## 4. Accounting errors caught on the way, and the stit checks they became

| what happened | consequence | stit check |
|---|---|---|
| Two one-word texts stopped at step 7, too few frames for the codec, so no audio was written. An analysis tool counted audio files (n = 335 / 334 instead of 336). | The failed items silently left the denominator. | `stit universe --attempted` and `gate --overlap --attempted`: rates over attempted items; a missing result is a failure or an explicit unknown with bounds; a result for an unattempted item is an error. |
| Every premature stop of the refitted head fell on an item the conservative labelling had rejected (ends disagree, late speech island, ASR mismatch). Such items are about 20 % of all items. | The offline replay, which counted only labelled items, could not see these truncations. | The calibration metric counts every item. `stit eos-margin` keeps no-output and unverified items in its counts. |
| The bias was chosen on sets that had already informed an earlier choice. | A choice tuned on its own test set. | `stit partitions`: fit / calibration / final must share no normalised text and no clip (target or prompt); overlap is FAIL. |
| Stopped items' end logits are cut at their first crossing; capped items show their full maximum. | Comparing the two as peaks mixes a lower bound with a maximum. | `stit eos-margin` reports `stopped_cross_value` (censored) and `capped_max` separately, and judges groups by shares, not pooled means. |
| Capped items recurred across raw / EMA weights, milestones, arms and the parent (3–6× chance). | A rate change on a different item set is not a checkpoint change. | `stit gate --overlap` and the hard-case suite (failure-modes §10). Caveat from an independent review: every run used the same noise seed per batch, so part of that overlap may be shared noise rather than item difficulty (NOT VERIFIED). |

## 5. Missing EOS positives on the longest rows (VERIFIED in code; effect HYPOTHESIS)

- **The rule (VERIFIED in the upstream trainer).** `encode_batch` builds the mask over T = the batch's padded
  length. The EOS target is `~mask` with frame 0 forced to 0, and the loss covers the valid frames plus the first
  invalid one. So a row's only positive is frame n, which exists only when n < T. The longest row of each batch,
  and every row tied with it, is trained only on "continue".
- **A max-duration crop** is an incomplete utterance. Upstream it gets no positive, because it is the longest row of
  its batch. A positive there would train a stop in mid-sentence. "Padding every row by one frame" must therefore
  exclude cropped rows.
- **Size (MEASURED by an independent review, using a loader simulation with approximate token counts, batch 32).**
  The longest-row rule removed the positive from 3.3 % of rows overall, but from 30 % of targets of 200–249 frames
  and 86 % of targets of 250–299 frames.
- **Effect (HYPOTHESIS).** This may under-train the end of long utterances, which is consistent with the cap rate
  rising with length. It is not separated from label timing (late alignments, §6 of failure-modes) or from
  free-running drift. Restoring the positive on complete rows in one matched training arm would test it. That arm
  was not run (NOT VERIFIED).
- **stit check.** `stit eos-positives` takes the target lengths of real batches (a trainer-side `batch` telemetry
  event, or a faithful loader replay) and reports which rows got a positive, per language and length bucket. A
  positive on a cropped row is FAIL. Missing positives concentrated in a group are WARNING / HOLD, with the causal
  reading printed separately as a HYPOTHESIS.

## 6. What this does not show

- Dataset diagnostics did not predict which checkpoint fails, and the data-side correction did not repair the
  model. No set of dataset checks can predict or prevent every capability regression. stit's data checks flag
  documented risks; free-running gates on independent items decide.
- The refit's success is shown for one checkpoint, the sentence lengths of its fit, and these languages. Transfer
  to other checkpoints, and to long degraded generations, is NOT VERIFIED or negative.
- The negative results bound the doses that were tried (12 % of rows corrected; EOS weight 0.3; +1000 steps). They
  do not refute a stronger data repair, a longer run, or training from scratch on corrected targets (NOT VERIFIED).
