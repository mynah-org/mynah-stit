# Methodology: four layers of training integrity

A speech model can train to a lower loss, transcribe better and still be broken. In the source project each of the
failures below was invisible to the loss curve and to WER, and each was found only by a separate check. This
document orders those checks into four layers. Each layer answers a different question, has its own evidence and
its own stit commands, and the layers do not substitute for one another.

| layer | question | evidence | stit | real case |
|---|---|---|---|---|
| 1. dataset integrity | is every row the trainer will read present, readable and consistent? | file and manifest facts | `profile`, `validate`, `lock` / `verify`, `phonemes`, `compare` | a language group trained without its audio |
| 2. effective supervision | what did the loss actually see? | counts inside the training loop or a replay of it | `supervision`, `eos-positives`, `telemetry`, `phonemes --consumed` | the EOS positive the loss never gave to the longest row of a batch |
| 3. capability regression | does the model still do what it did, beyond WER? | free-running generations on independent items, scored per item | `gate`, `gate --overlap`, `universe`, `partitions`, `eos-margin` | a model that reads well and does not stop speaking |
| 4. checkpoint recovery | can a regressed checkpoint be repaired without retraining, and is the repair real? | fit / calibration / final sets that share nothing; pre-registered rule | `partitions`, `universe`, `gate`, `eos-margin` | the EOS head refitted on the checkpoint's own states |

Evidence classes are kept apart everywhere: **VERIFIED** (checked against artifacts), **MEASURED** (a result with
its sample size), **HYPOTHESIS** (a causal reading). A missing measurement is NOT MEASURED, and it blocks like a
FAIL.

## 1. Dataset integrity

**Question.** Will the trainer read exactly the data the plan says, row by row?

**Real case (failure-modes §1).**
- In latent mode the loader still opened each row's original audio for a short window.
- The audio of one language group was missing while its precomputed latents existed.
- The trainer's loader skipped every unreadable row, logged it once per thousand, and filled the batch with other
  rows.
- The run trained for days without that group, with a normal loss curve.

**Checks.**
- `stit profile MANIFEST --latents-frame-rate R` checks every listed file:
  - audio present, readable, mono, sample rate;
  - latents header present and of the right frame count;
  - "latents listed with the audio missing" is FAIL.
- `stit validate --profile pocket_tts_phonemic` checks the training contract of one trainer: prompt cuts, the
  rebuilt EOS target, frames.
- `stit lock` / `verify` pins the manifests (and optionally every referenced file) before a run; any change is exit 1.
- `stit phonemes --tokenizer` lists characters read only through byte fallback.
- `stit compare` measures the distribution shift between data versions.

**Limits (VERIFIED).**
- A file check cannot see a loader that skips rows for another reason: only the trainer's own loader can say what it
  reads. The source project therefore also runs every row through that loader before training.
- Layer 2 is where the consumption is counted.

## 2. Effective-supervision integrity

**Question.** Of what was sampled, what reached the loss with the target the recipe intends?

**Real case (case study 2, `case-study-eos-supervision.md`).**
- The upstream trainer marks the EOS positive on the first padded position of each row.
- The row as long as the batch maximum has no padded position, so it never gets a positive, whatever its content.
- 3.2 % of completed rows were affected, and 85–87 % of the longest targets (250–299 frames).
- The fix (one padding frame) restored every positive.
- Its effect was measured teacher-forced: the end logit of long targets rose by +.28 … +.43, about 0 on short
  targets. In free running it gave a modest cap reduction, not a recovery.

**Checks.**
- `stit supervision` follows the stages sampled → cut → tokenized → loss-masked → effective, per language, corpus
  and length bucket. A group that disappears is FAIL.
- `stit eos-positives` reads replayed or logged batches:
  - a missing positive on a complete row is a HOLD to explain;
  - a positive on a max-duration crop (a false end of speech) is FAIL.
- `stit telemetry` reads exposure counted inside the training loop (`stit.telemetry/1`). The plan's shares are not
  evidence.

**Limits.**
- The adapter that knows a trainer's mask rule is model-specific (`profiles/pocket_eos_positives.py`). Another
  trainer needs its own adapter.
- A supervision fix is a correctness fix. Whether it changes a capability is a layer-3 question with its own A/B.

## 3. Capability regression detection

**Question.** Does a candidate keep every capability its predecessor had, measured the way it is used?

**Real case (failure-modes §7, §9).**
- Every fine-tuned checkpoint of a lineage failed to stop on 15–35 % of one language group's items, running to the
  30 s cap.
- WER did not see it: trailing babble after the last word costs little in WER.
- Teacher-forced EOS metrics looked healthy too (AUC end vs pause ≈ .99), because the failure appears in free
  running only.

**Checks.**
- Native-capability gates over free-running generations: `stit gate` with the source project's limits,
  `examples/gates_pocket_native.json`:
  - caps, premature stops, speech after a pause, prompt copy, wasted seconds, speaker retention;
  - a missing metric is NOT MEASURED and blocks.
- `stit gate --overlap` compares runs on matched items. Failures recur 3–7× chance across checkpoints, so
  unmatched rates mislead. The exact McNemar test runs on the discordant items.
- `stit universe` keeps every attempted item in the denominator: no audio, a failed generation or a missing file
  stays failed, or unknown with bounds.
- `stit eos-margin` reports the stop-logit margin at a verified speech end, censored and capped peaks apart. It is a
  diagnostic, not a predictor.

**Limits.**
- Thresholds are the source project's, calibrated on its languages.
- Energy-based speech ends are estimates.
- A gate passes or fails what it measures and nothing else: a serving path, a precision or a frontend that differs
  from the evaluated one needs its own run.

## 4. Checkpoint recovery

**Question.** Can a regressed checkpoint be repaired without retraining, and does the repair hold on items no
choice saw?

**Real case (case study 1, `case-study-eos-recovery.md`).**
- Two training-side repairs failed or gave no credible improvement: data-only EOS target correction, and a lower
  EOS loss weight.
- Refitting only the EOS head (a linear layer) on the checkpoint's own free-running states worked:
  - the fit used one item set;
  - the bias was chosen on a second set by a pre-registered rule;
  - the result was measured on a third set of new sentences and clips, two seeds;
  - caps went from 15–20 % to 0, with WER equal or better and 2 truncations in 1,008 generations.
- The same head transferred to a sibling checkpoint after a bias shift chosen on its own calibration set. That
  sibling failed one gate narrowly on one seed, and the failure was recorded rather than tuned away on the final
  sets.

**Checks.**
- `stit partitions`: fit, calibration and final sets share no text and no clip; any overlap is FAIL.
- `stit universe` and `stit gate` on the final set, with the rule fixed before the run.
- Only the repaired tensors may differ. Every other tensor must be bit-identical to the source checkpoint (a
  property of the source project's tooling, recorded in the derived file's manifest).

**Limits.**
- A recovered checkpoint is an evaluation artifact. Fine-tuning it retrains the repaired layer and loses the repair,
  so continuation starts from its parent.
- A repair calibrated on one set is not re-tuned on the final set.
- A recovery is not a recipe fix: the next training run still has the defect unless layer 2 removes it.

## Order of use

1. Before training: layer 1 (and the trainer's own loader on every row), then a dry run of layer 2 (replay).
2. During training: layer 2 counted in the loop (telemetry); a group that disappears stops the run.
3. Before a candidate replaces an incumbent: layer 3 on independent items, matched per item, with full denominators.
4. Only when layer 3 fails and retraining is not wanted: layer 4, with three disjoint sets and a pre-registered rule.
5. Before a release: layer 3 again on the exact files and the exact serving path that will be published.

## Reproducible commands

`python examples/make_synthetic.py demo` writes a synthetic dataset (sine-tone "speech", no real audio) and, in
`demo/accounting/`, one input per layer-2 to layer-4 command, each with one planted problem. Every command below
runs on those files (the same ones as the README quickstart; exit codes as listed in the README, checked on
0.1.0 with Python 3.10):

    # layer 1: dataset integrity
    stit validate demo/train.jsonl --valid demo/valid.jsonl        # FAIL: latents listed with the audio missing
    stit lock demo/train.jsonl demo/valid.jsonl --assets sha256 --out out/data.lock.json
    stit verify out/data.lock.json                                 # exit 1 after any change
    # layer 2: effective supervision
    stit supervision demo/accounting/stages.jsonl                  # FAIL: group cc never reaches the loss
    stit eos-positives demo/accounting/batches.jsonl               # FAIL: an EOS positive on a cropped row
    # layer 3: capability regression (with full denominators)
    stit universe demo/accounting/run_a.json demo/accounting/run_b.json --attempted demo/accounting/attempted.json   # WARNING: run_b lost two failed items
    stit gate --overlap demo/accounting/run_a.json demo/accounting/run_b.json --attempted demo/accounting/attempted.json
    stit gate --spec examples/gates_pocket_native.json --candidate examples/candidate_metrics.json \
        --baseline examples/baseline_metrics.json                    # FAIL: caps and wasted time; NOT_MEASURED blocks too
    stit eos-margin demo/accounting/margin.jsonl                  # WARNING: one empty generation kept in the counts
    # layer 4: recovery sets must be disjoint
    stit partitions demo/accounting/fit.jsonl demo/accounting/final.jsonl --names fit,final   # FAIL: a shared sentence

`stit COMMAND --help` lists every flag. The real-data runs and their resource use are in `validation.md`.
