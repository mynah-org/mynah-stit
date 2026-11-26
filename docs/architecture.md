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
                     report: JSON (source of truth) + text summary, verdict, exit code
```

## Levels and exit codes

| level | meaning | exit code |
|---|---|---|
| INFO | worth knowing, never blocks (for example internal pauses) | 0 |
| PASS | the check met its threshold | 0 |
| WARNING | statistical deviation, read it | 0 |
| HOLD | statistical deviation, a person decides before training or promotion | 2 |
| NOT_MEASURED | required metric without data (gates) | 1 |
| FAIL | hard integrity violation or a failed gate | 1 |

Usage errors exit with 3. Each finding carries a `kind`:
- `integrity`: hard checks;
- `statistical`: thresholds on distributions;
- `info`.

Reports print the three kinds in separate sections.

## Read-only guarantee

No module opens a dataset file for writing. Outputs go only to `--out` and `--cache`, and tests check that a profile
run leaves the dataset directory unchanged. Audio is decoded with soundfile; nothing is resampled or rewritten.

## Performance

- Header checks and window reads run in a process pool (`--workers`).
- Per-file measurements are cached by (absolute path, mtime, size, analysis parameters, row window, alignment
  digest), so a re-run only measures changed files.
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
  - `eos_probe`: teacher-forced end-vs-pause metrics;
  - `metric`.

  The reader aggregates the events and applies exposure and probe-trend checks. It contains no trainer integration;
  the pure helpers (`roc_auc`, `pr_auc`, `recall_at`) let a trainer-side script fill the probe events.
- `gate`: absolute (`max` / `min`) and baseline-relative (`max_increase` / `max_decrease`, optionally relative)
  gates over dotted metric paths, with `light` / `full` levels. A missing metric is NOT_MEASURED and blocks.
  `examples/gates_pocket_native.json` is the native-capability gate of the source project, with the same metrics
  and limits.

## Dependencies

- Required: numpy and soundfile.
- No torch and no model runtime.
- Multiprocessing uses the standard library.
