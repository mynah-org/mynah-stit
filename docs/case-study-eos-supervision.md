# Case study 2: supervision correctness, the missing EOS positive (E4)

This is the second of two separate case studies from the same end-of-speech (EOS) work in the source project. They
answer different questions, and they must not be read as one:

| | case study 1: D1, [capability recovery](case-study-eos-recovery.md) | case study 2: E4, supervision correctness (this file) |
|---|---|---|
| question | can this checkpoint's free-running stop behaviour be repaired? | does the trainer supervise what it claims to supervise? |
| intervention | refit only the EOS head of one checkpoint on its own free-running states | restore one EOS target per batch in the trainer; nothing else changes |
| level | one checkpoint (a different head in one file) | the training recipe (every future run) |
| evidence that decides | free-running gates on independent final sets | effective-supervision counts on real batches, then a matched A/B against two controls |
| result | caps removed on held-out sentences (with a recorded long-text regression) | the defect is fixed and verified; the cap reduction is consistent but modest, not a recovery |
| stit checks | `partitions`, `universe`, `eos-margin` | `eos-positives` (Pocket TTS adapter), `supervision`, `universe`, `gate --overlap` (McNemar) |

A supervision fix is judged on whether the supervision is now correct, and separately on what it does to the model.
A correct fix with a small effect is still a correct fix; a large model effect would not have made a wrong target
right.

Labels: **VERIFIED** (read in code, or reproduced exactly), **MEASURED** (our own numbers, method stated),
**HYPOTHESIS** (proposed, not separated from alternatives), **NOT VERIFIED** / **NOT MEASURED** (not checked).

## 1. The defect (VERIFIED in the upstream trainer)

- `encode_batch` builds the mask over T = the batch's padded length (its longest target). The EOS target is
  `~mask` with frame 0 forced to 0, and the EOS loss covers the valid frames plus the first invalid one.
- So a row's only EOS positive is frame n (its target length), which exists only when n < T. The longest row of every
  batch, and every row tied with it, is trained only on "continue", its last frames included.
- The same code is in the pinned trainer revision and in the official upstream head. Upstream applies a
  "longest row + 1" padding only in its distillation cache collate, where the EOS head is frozen.
- A row cropped to `max_duration` is an incomplete utterance. Upstream it gets no positive because it is the longest
  row of its batch, and that is correct: a positive there would train a stop in mid-sentence.

## 2. Measured exposure (MEASURED; reproduced by stit)

- A replay of the trainer's own loader (same arguments, seeds and two loader processes) over 1000 steps of the
  control configuration: 32,000 rows, batch size 32.
- No row was cropped. 1,045 complete rows (3.27 %) had no EOS positive: exactly the batch maxima, ties included.
- `stit eos-positives` on the replayed batches reproduces the replay's own accounting exactly: 30,955 positive /
  1,045 missing, identical per language (21 languages) and per length bucket (VERIFIED, docs/validation.md).

| target frames | 0–49 | 50–99 | 100–149 | 150–199 | 200–249 | 250–299 |
|---|---|---|---|---|---|---|
| complete rows without a positive | .3 % | 6.1 % | .1 % | 1.3 % | 33 % | 89 % |

- By language the share ranged from about 13 % (zu) and 6–8 % (ha, yo, lg) down to under 5 % for the European
  languages. The most affected languages were also those with the most free-running caps; that link is a
  HYPOTHESIS (an earlier checkpoint trained under the same code had no caps).
- An earlier description of the same replay gave 1,041 rows (3.25 %); the archived replay output and stit both give
  1,045. The difference is four rows of a replay revision and changes no conclusion.

## 3. The fix and its verification (VERIFIED)

- Smallest change, outside the pinned trainer, active only behind an environment flag: `encode_batch` returns one
  extra all-padding frame for training batches whose rows are all complete targets.
- A batch with any incomplete row (a `max_duration` crop, or latents that end early by more than one frame) is left
  exactly as before, so a crop never gets a positive. Validation batches are never padded. Fallbacks are counted.
- Checks before training:
  - unit tests: single-row batch, tied maxima, mixed lengths, complete and cropped targets, rounding tolerance, the
    hook inactive without the flag;
  - on the real model and real batches (CPU): flow loss bit-identical, backbone outputs at the original positions
    equal within 5e-5, and exactly the batch-maximum positives added (31 → 32 per batch of 32);
  - flow-gradient parity (relative difference 1.5e-8); the EOS terms on the original positions unchanged; the loss
    normaliser grows by exactly the added positives.
- `stit eos-positives` gives the same picture from the outside: with every batch padded by one frame, 32,000 / 32,000
  rows get their positive (PASS); padding a batch whose longest row is a crop is FAIL
  (`pocket.eos_positive_on_cropped`), which is the case the fix must never produce (docs/validation.md).

## 4. Matched A/B design (pre-registered)

- Two fix replicas, each an exact replicate of an existing control run with the flag as the only difference: same
  parent checkpoint (with its optimizer and EMA), learning rate, manifests, sampling, seeds, loader processes and
  milestone segmentation (so each replica sees its control's batch sequence). VERIFIED by sha and config diff.
- Two controls: the two existing replicates of the same recipe. Two replicas against two controls make the
  run-to-run spread part of the comparison instead of hiding it.
- Budget: +1000 steps, milestones +500 and +1000. Raw weights primary; the EMA at +1000 is a "not worse" check,
  since the parent still holds .37 of a 0.999 EMA there (`stit ema-inertia`).
- Acceptance, fixed before the results: both replicas better than both controls at matched raw milestones on caps
  and on the long-target margin, with WER / CER within ±.01 and no native gate worse. A complete recovery would
  additionally pass the native gates without a refitted head. Effects smaller than the control spread are reported
  as not detectable.
- Not used to declare anything: a pooled AUC, or a binary cap rate on unmatched items.

## 5. Results (MEASURED)

**Effective supervision in the real training batches.** Every training batch was padded (1000 / 1000 per replica,
0 fallbacks); 1,023 and 1,038 rows gained their positive (3.2 % of 32,000), in line with the replay. Per length:
30 % of 200–249-frame and 85–87 % of 250–299-frame targets gained it. The supervision defect is fixed (VERIFIED).

**Free-running caps, African clone set, +1000 (n = 336 attempted items, production decoder).**

| | fix replica a | fix replica b | control 1 | control 2 |
|---|---|---|---|---|
| raw | .060 | .074 | .119 | .089 |
| EMA | .131 | .116 | .182 | .161 |

**Paired tests on matched items (exact McNemar on the discordant items), African caps at +1000.**

| comparison | raw: only first / only second, p | EMA: only first / only second, p |
|---|---|---|
| replica a vs control 1 | 9 / 29, .002 | 12 / 29, .012 |
| replica a vs control 2 | 10 / 20, .10 | 13 / 23, .13 |
| replica b vs control 2 | 12 / 17, .46 | 8 / 23, .011 |
| replica b vs control 1 | 4 / 19, .003 | 9 / 31, .001 |
| replica a vs replica b | 12 / 17, .46 | 18 / 13, .47 |
| control 2 vs control 1 | 11 / 21, .11 | 13 / 20, .30 |

`stit gate --overlap` on the same per-item files reproduces all twelve counts and p-values (VERIFIED,
docs/validation.md). Failed items also recur far beyond chance in every pair (4–7× chance), which is why only
matched-item tests are used.

- At +500 a single checkpoint varies more than any effect: control vs control 65 vs 38 caps and replica vs replica 21
  vs 60 (both p < .001). The +500 differences are checkpoint variance, not an effect.
- Long texts (the longest third within each language, +1000, raw): 11 and 18 caps of 115 for the replicas against
  21 and 26 for the controls. Short and middle thirds are similar across arms.
- Free running: the median peak EOS logit after the speech end did not move consistently.
- **Teacher-forced EOS logits** (MEASURED after the A/B, inference only):
  - Setup:
    - rows cut by the trainer's own loader functions: 191 held-out validation rows and a length-stratified subset of
      794 training rows;
    - the CFG branch the decoder thresholds;
    - all four arms and the parent, raw and EMA;
    - paired per row, bootstrap 95 % CI;
    - the two machines' files held the same rows, the shared parent's logits agreeing to 0.0000.
  - EMA +1000, fix − control in all four pairings:
    - the end logit rises by +.08 pooled (CI above 0 in 4 / 4);
    - the rise grows with target length: about 0 below 100 frames, +.05 … +.08 at 100–199, +.15 … +.22 at 200–249
      and **+.28 … +.43 at 250–375**, exactly where positives had been missing;
    - the margin over the highest pause frame rises on the long rows (+.26 … +.31);
    - the margin over speech frames barely moves (pooled −.01 … +.03, CI includes 0).
  - Raw weights are noisier (the two controls differ by .26), but the long rows are positive in every pairing.
  - The fix therefore moves what its supervision changed. It shifts the end logit of long targets more than it
    separates the end from speech, and the size (+.1 … +.4 logit) is an order of magnitude below the −2.8
    recalibration of case study 1's head.
  - Teacher-forced separation was already high (AUC end vs pause ≈ .99); the failure lives in free running.
- Other gates at +1000: premature stops ≤ 1 and no truncations in every arm; short suite unchanged; CER within
  about ±.01, except one replica +.011 on the European set against one control; prompt leak 2 / 560 for one replica
  against 1 and 0 for the controls (noise level, but formally worse). Every arm, controls included, fails the native
  gates on African caps and wasted time.

**Verdict against the pre-registered acceptance.**
- Direction consistent in all 8 matched comparisons at +1000 (raw and EMA), 5 of 8 significant in paired tests.
- Not met:
  - +500 is not separable from checkpoint variance;
  - the long-target margin is not seen to move in free running (teacher-forced, the end logit of long targets rises,
    but its margin over speech frames does not);
  - one gate is formally worse.
  - The pre-registered "credible improvement" is **NOT MET in full**.
- The result is a consistent, modest reduction of African caps at +1000 (raw about .10 → .07, EMA about .17 → .12),
  concentrated on long texts. **It is not a recovery**: the fix replicas still cap on 6–13 % of African items, against
  0 for the refitted head of case study 1.
- The fix is a correctness fix of the trainer's supervision with no measured cost on flow loss, CER, phonemic
  contrasts or short texts. Whether to include it in future runs, and a longer run, are separate decisions.

## 6. Accounting details that mattered

- **Denominators.** One African item produced no audio in every arm (a one-word text that stopped before the codec
  had enough frames). A tool that counted items with audio reported n = 335. All rates above are over the 336
  attempted items. Counting the no-audio item is a choice that must be stated:
  - the table above counts it as "not capped" (it is reported by the separate failed-generation gate);
  - `stit universe --missing-as failed` counts it as a failure of the measured kind (+1 in every arm);
  - `--missing-as unknown` reports bounds (for example replica a raw: [.057, .060]).
  The comparison between arms does not change, because the same item is missing everywhere. What must never happen
  is the third option, silently dividing by 335.
- **The same item missing from every run is invisible** to a comparison of result files: the item sets agree. stit
  now warns on every `gate --overlap` without an attempted list (`overlap.universe_unchecked`).
- **Two analysis tools disagreed on one item's cap flag** in two of the eight runs (the same item both times; the
  cause was not investigated, NOT VERIFIED). Per-item files from one tool must be used for every arm; mixing tools
  across arms would create a difference that is not in the models.

## 7. What this does not show

- That missing positives caused the caps. The fix removes a supervision defect and caps go down modestly; label
  timing (late alignments) and free-running drift are not separated (HYPOTHESIS).
- That a longer run, or training from scratch with the fix, would recover the stop behaviour (NOT VERIFIED).
- Anything about other trainers: the defect is a property of this EOS mask construction. stit's generic `supervision`
  funnel and the adapter pattern (`profiles/pocket_eos_positives.py`) are how another trainer's rule would be checked.
