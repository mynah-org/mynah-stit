# Architecture

stit keeps two things apart:
- **objective measurements**: what the files, alignments and labels contain;
- **contracts**: what one model's trainer needs, and which measured properties are risky for it.

Measurements never produce HOLD on their own. Contracts never re-measure anything.

```
manifest.jsonl ──► manifest      schema, grouping (lang / corpus), duplicates, split overlap
                    │
                    ▼
                 integrity       per row: exists, decodes, header, duration agreement, latents vs audio,
                    │            alignment facts            (process pool + path/mtime/size cache)
                    │  latents   safetensors header (stdlib): tensor present, fits the file, frames = dur x rate
                    ▼
                 audio           energy framing: level, clipping, lead / trail / internal silence (estimates)
                 alignment       words inside the utterance, monotonic, last spoken word, late-end bias
                    │
        ┌───────────┼──────────────────────────┐
        ▼           ▼                          ▼
     profile     profiles/<model>           phonemes
  (model-agnostic  (training contract:      (inventory, coverage, exposure,
   group stats,     trainer rules = FAIL,    normalisation / tokenizer collapse)
   WARNING max)     measured risks = WARNING / HOLD)
        │           │
        ▼           ▼
     compare     telemetry (during training)      gate (post-training)
  (KS, PSI per    exposure consumed, EOS probe     candidate vs thresholds and baseline;
   group)         trend; schema stit.telemetry/1   NOT_MEASURED blocks like FAIL
        └───────────┴──────────────┬───────────────┘
                                   ▼
                     report: header (versions, params, input sha256) + canonical JSON (source of truth)
                             + text / md summary, verdict, exit code

  side tools:  lock / verify     sha256 lock of manifests (+ sizes or sha256 of referenced files)
               eos-fix           Pocket TTS EOS target correction PROPOSAL (profiles/pocket_eos_fix; edits nothing)
               export-worst      worst rows per check and language, listening windows (+ clips on the data host)
```

Effective supervision and evaluation accounting (model-agnostic core, model adapters on top):

```
 stage records (caller) ──► supervision   funnel: nominal -> sampled -> cut / cropped -> tokenized -> loss_masked
                                          -> effective; counts, seconds per lang / corpus / length bucket
 batch target lengths ────► profiles/pocket_eos_positives   Pocket TTS contract: EOS positive only when n < T;
   (telemetry "batch")                    longest / tied rows get none, crops must get none; feeds the funnel
 attempted items + runs ──► universe      rates over attempted items (missing = failed, or unknown with bounds)
                            recurrence    gate --overlap --attempted: matched-item overlap and McNemar on the
                                          full universe
 fit / calib / final ─────► partitions    shared normalised text or clip = FAIL (assert_disjoint refuses)
 per-item stop logits ────► eos_margin    margin at a verified end, first crossing, censoring kept explicit
```

The core (`supervision`, `universe`, `partitions`, `eos_margin`) knows no model: stage names, item keys and the
stop-logit sequence are generic (TTS, ASR, S2S turn ends). A model's training contract lives in an adapter under
`profiles/` that turns its trainer's rules into stage records and findings (`pocket_eos_positives` for the Pocket
TTS EOS mask). A new trainer gets a new adapter; the funnel does not change.

## Evidence classes

Each finding carries an `evidence` field derived from its `kind`:
- `MEASURED`: integrity and info findings, facts counted from the inputs;
- `STATISTICAL`: a deviation against a threshold (WARNING / HOLD), a reason to look and not a cause;
- `HYPOTHESIS`: a causal reading the inputs do not demonstrate; always INFO, so it never changes a verdict.

Text and Markdown reports print each class in its own section.

## Levels and exit codes

| level | meaning | exit code |
|---|---|---|
| INFO | worth knowing, never blocks (for example internal pauses) | 0 |
| PASS | the check met its threshold | 0 |
| WARNING | statistical deviation, read it | 0 |
| HOLD | statistical deviation, a person decides before training or promotion | 2 |
| NOT_MEASURED | required metric without data (gates) | 1 |
| FAIL | hard integrity violation or a failed gate | 1 |

Usage and input errors exit with 3 (argparse's own exit 2 is remapped, because 2 means HOLD). Every text summary
ends with a "Next step" line for its verdict. Each finding carries a `kind`:
- `integrity`: hard checks;
- `statistical`: thresholds on distributions;
- `info`.

Reports print the three kinds in separate sections.

## Reproducibility

- `report.dumps` writes canonical JSON: sorted keys, UTF-8, and without the volatile fields (`seconds`, `cache`), so
  two runs over the same inputs with the same parameters are byte-identical (`tests/test_release.py`, and on real
  data in docs/validation.md). Process-pool results keep the input order.
- Every CLI report has a `header` (schema `stit.report/1`): tool version, command, profile name and `version`, every
  parameter that can change the result (seeds included; `--workers`, `--cache` and output flags are excluded
  because they cannot), and the sha256 and size of every input file.
- A profile's `version` is bumped whenever one of its rules, thresholds or measurements changes.
- The cache file records its schema and the tool version; any other cache is ignored and rebuilt.
- `stit lock` writes no timestamps: locking the same inputs twice gives the same file.

## Read-only guarantee

No module opens a dataset file for writing. `eos-fix` refuses an `--out` equal to its manifest; `export-worst`
refuses an output directory that already holds an export; `lock` refuses to replace a lock without `--force`. Outputs go only to `--out` and `--cache`, and tests check that a profile
run leaves the dataset directory unchanged. Audio is decoded with soundfile; nothing is resampled or rewritten.

## Performance

- Header checks and window reads run in a process pool (`--workers`).
- Per-file measurements are cached by (absolute path, mtime, size, analysis parameters, row window, alignment
  digest, latents file mtime and size), so a re-run only measures changed files.
- Manifests are loaded into memory: a 328,546-line manifest with word alignments peaked at 2.9 GB (measured, with
  the conditions, in validation.md "Resource measurements"). Use `--limit` / `--per-lang` for quick checks on small
  machines.
- The Pocket profile draws its prompt cuts sequentially, because the RNG order is the manifest order; only the audio
  reads are parallel.

## Profile extension point

`stit.profiles.Profile`:

- `name`, `description`, `requirements`: the verified trainer rules the profile encodes.
- `validate(manifest, valid=None, rule=None, **options)` returns a report dict with `findings` and a `verdict`.
- Register the profile in `stit.profiles.REGISTRY`.

A new profile should reuse `integrity.measure_rows`, `alignment` and `audio`, and add only its contract.

Planned profiles, documented here and not implemented:

- **ASR**:
  - transcript normalisation consistency;
  - audio-seconds per character outliers;
  - alignment coverage;
  - duplicated utterances across speakers and splits.
- **Streaming TTS**:
  - chunk-boundary validity of the targets;
  - look-ahead window coverage;
  - first-chunk latency budget per row.
- **Full duplex**:
  - turn layout;
  - idle / silence target frames per turn (measured in a separate study: about 10 % of loss frames were post-EOS
    idle in single-turn cuts);
  - pre-turn padding;
  - interruption validity;
  - speech share of the loss per packing scheme.

## During and after training

- `telemetry`: an append-only JSONL schema (`stit.telemetry/1`) with three event kinds:
  - `exposure`: consumed samples per language;
  - `eos_probe`: teacher-forced end-vs-pause metrics (a diagnostic of the supervision, NOT a predictor of
    free-running failures: see failure-modes §7);
  - `metric`.

  The reader aggregates the events and applies exposure and probe-trend checks. It contains no trainer integration;
  the pure helpers (`roc_auc`, `pr_auc`, `recall_at`) let a trainer-side script fill the probe events.
- `gate --overlap RUN...` (`recurrence.py`): per-item failure files from several runs (`{item: failed}`). It
  reports pairwise Jaccard, the observed overlap against chance (|A| x |B| / n on shared items), a hypergeometric
  p for recurrence and an exact McNemar p on the discordant items (`only_a` / `only_b`) for a difference between the
  two runs on the same items. Without `--attempted` it always warns (`overlap.universe_incomplete` when the item
  sets differ, `overlap.universe_unchecked` otherwise). With `--suite-min-failed K --suite-out FILE` it writes a recurring hard-case suite (`stit.hard_cases/1`: the
  rule, k, the run files with their sha256, and per-item counts). MEASURED in the source project: failures overlap
  3–6× chance (Jaccard .32–.62), so checkpoints must be compared on matched items.
- EMA inertia (`recurrence.ema_parent_weight`, `stit ema-inertia`): the parent keeps d^n of a resumed EMA
  (0.999: .78 / .61 / .37 at +250 / +500 / +1000). `gate --ema-decay --ema-steps` warns when it exceeds 0.5. A
  short run's EMA milestone is not the primary measure of an intervention.
- `gate`: absolute (`max` / `min`) and baseline-relative (`max_increase` / `max_decrease`, optionally relative)
  gates over dotted metric paths, with `light` / `full` levels. A missing metric is NOT_MEASURED and blocks.
  `examples/gates_pocket_native.json` is the native-capability gate of the source project, with the same metrics
  and limits.

## Dependencies

- Required: numpy and soundfile.
- No torch and no model runtime.
- Multiprocessing uses the standard library.
