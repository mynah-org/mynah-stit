# mynah-stit: Speech Training Integrity Toolkit

Check a speech dataset before you train on it, lock what you checked, watch what the training loop really consumes,
and gate checkpoints on more than WER. stit runs on CPU, is read-only on your data, and needs only numpy and
soundfile.

It exists because of real failures in multilingual TTS fine-tuning:
- a whole language group never trained because only its precomputed latents had been copied;
- end-of-speech targets full of silence from a late aligner;
- a best-WER checkpoint that never stopped talking.

See [docs/failure-modes.md](docs/failure-modes.md).

## Install

stit is **not on PyPI**. Install it from GitHub (Python 3.9 or later):

```bash
pip install "git+https://github.com/mynah-org/mynah-stit@main"     # runtime: numpy + soundfile only
```

The version number stays 0.1.0 until the next tagged release; `main` carries the unreleased additions listed in
[CHANGELOG.md](CHANGELOG.md). Model-based runners (`examples/runners/`) are not installed with the package and need
their own environment (torch, transformers, VERSA ...).

## Quickstart

From a clone:

```bash
git clone https://github.com/mynah-org/mynah-stit && cd mynah-stit
python3 -m venv .venv && . .venv/bin/activate
pip install -U pip                              # editable installs need pip >= 21.3
pip install -e ".[dev]"                         # or: pip install .  (runtime only: numpy, soundfile)
python examples/make_synthetic.py demo          # sine-tone "speech", no real audio
```

**1. Profile** any speech manifest (model-agnostic integrity, levels, silence, alignment):

```bash
stit profile demo/train.jsonl --out out/profile_train.json   # exit 1: latents whose audio is missing (planted)
stit profile demo/valid.jsonl --out out/profile_valid.json   # exit 0
```

**2. Validate** against a model's training contract:

```bash
stit validate demo/train.jsonl --valid demo/valid.jsonl
echo "exit code $?"                             # 1: the demo contains hard failures on purpose
```

The demo prints a FAIL for rows whose latents exist while their audio is missing, a FAIL for the train/valid
overlap, a HOLD for the group with a late aligner, and a "Next step" line that says what to do.

**3. Compare** two profile reports (a new data version, another split):

```bash
stit compare out/profile_train.json out/profile_valid.json   # KS / PSI per measure: WARNING on a large shift
```

**4. Gate** a checkpoint's metric JSON from your evaluation harness:

```bash
stit gate --spec examples/gates_pocket_native.json \
          --candidate examples/candidate_metrics.json --baseline examples/baseline_metrics.json
# FAIL: a threshold is missed, and metrics the spec requires but the files lack are NOT_MEASURED (they block too)
```

**5. Experimental: a content suite** over recogniser transcripts (opt-in, schemas `/0`, may change):

```bash
stit observe-text examples/experimental/asr_rows.jsonl --asr demo-asr@1 --obs-out out/obs.jsonl
stit selftest-text examples/experimental/clean_rows.jsonl --asr demo-asr@1 --operating 0.3 \
                   --registry-out out/registry.json          # calibration cell from planted faults
stit suite examples/experimental/suite_tail.json --candidate out/obs.jsonl \
           --attempted examples/experimental/attempted.jsonl --registry out/registry.json
# WARNING: 3 / 30 endings missing is over the suite's tolerance; tolerance rows warn, they never block
```

Then try the other commands on the same files:

```bash
stit eos-fix demo/train.jsonl --out out/eosfix.json    # proposal only, edits nothing (exit 1: rows without audio)
stit export-worst demo/train.jsonl --out-dir out/listen --n 3 --proposal out/eosfix.json
stit lock demo/train.jsonl demo/valid.jsonl --assets sha256 --out out/data.lock.json
stit verify out/data.lock.json                                         # exit 0; 1 after any change
stit validate demo/train.jsonl --format md > out/validate.md           # Markdown summary for a PR / issue
pytest -q                                                              # the test suite (synthetic fixtures)
```

Supervision and evaluation-accounting inputs, each with one planted problem, are in `demo/accounting/`:

```bash
stit eos-positives demo/accounting/batches.jsonl        # FAIL: an EOS positive on a cropped row
stit supervision demo/accounting/stages.jsonl           # FAIL: group cc never reaches the loss
stit universe demo/accounting/run_a.json demo/accounting/run_b.json --attempted demo/accounting/attempted.json
stit gate --overlap demo/accounting/run_a.json demo/accounting/run_b.json --attempted demo/accounting/attempted.json
stit partitions demo/accounting/fit.jsonl demo/accounting/final.jsonl --names fit,final   # FAIL: a shared sentence
stit eos-margin demo/accounting/margin.jsonl             # WARNING: margins, one empty generation kept in the counts
```

**6. Experimental: generated-audio regression** (a baseline and a candidate on matched items and seeds):

```bash
python examples/make_generated.py demo_gen      # 2 systems x 40 items; the candidate loses 10 outputs, quiet prompt
stit regress demo_gen/gen.jsonl --candidate-system cand --baseline-system base --recognition demo_gen/rec.jsonl
# FAIL: gen.empty (10 of 40, interval above max_rate; paired worsening) and prompt.near_silent (an input defect);
# UNSUPPORTED: every recogniser-based content gate, because no calibration cell exists for the demo recogniser
stit capabilities --search prompt               # what already exists before you write a new check
```

## Discover before you write a check

`stit capabilities` (`--format json`, `--search WORD`, `--kind command|module|runner|schema|suite|case`) lists every
command, module, external runner, schema, suite and regression case with its status, inputs, outputs, optional
dependencies and the calibration it needs. Use or extend what exists; turn every new data defect, generation failure
or evaluator weakness into a regression or calibration case ([docs/cases.md](docs/cases.md)).

## What is implemented, calibrated, experimental or unsupported

| state | capabilities | basis |
|---|---|---|
| **Implemented and tested (deterministic)** | row integrity, Pocket TTS trainer rules, lock / verify, supervision accounting, EOS positives, attempted universes, disjoint partitions, promotion gate, working-directory-dependent paths, generated-audio integrity (missing / unreadable / NaN outputs), capability discovery | synthetic tests; real-artifact runs with controls for the stable commands (docs/validation.md) |
| **Calibrated (only where a cell exists)** | text tail error rate and CTC tail verifier: one read-speech confirmation (docs/research/); acoustic-contrast / hidden-state-probe cells, recogniser content measures and speaker gates: only for the language, contrast and evaluator identity a registry cell validates. **The repository ships no registry**: every calibration is computed by the user on real speech (`contrast-validate`, `calibrate-recognition`, `selftest-text`) | the registry decides at run time; no cell = UNSUPPORTED |
| **Experimental / research (`/0` schemas)** | `regress`, `observe-audio`, `observe-recognition`, `align-phones`, `scan`, `atlas`, `inventory` (orthography and count rules), suites, tolerances, prompt level, feature layer, runners in `examples/runners/` | unit tests; thresholds are engineering defaults, not calibrated harm thresholds |
| **Orthographic ASR backend (optional)** | `observe-asr`, `calibrate-asr`, `asr-cascade`, `asr-consistency`, `regress --asr`, runner `examples/runners/omni_asr_runner.py` (Omnilingual-style CTC, your own model and inference code) | calibrated only for the languages a `calibrate-asr` registry validates (no registry is shipped); all other languages UNSUPPORTED; word times not exposed as alignment |
| **Not calibrated / unsupported** | energy-based speech / silence boundaries and SNR (`_est`: estimates; a VAD cross-check runner exists, they are not verified against listening); prompt-leak metric (no calibration exists); speaker-preservation gate (no cell: UNSUPPORTED); recogniser content measures without a per-language cell (UNSUPPORTED / INCONCLUSIVE); the paired interval method (NOT CALIBRATED on real checkpoint pairs); phones a recogniser cannot emit (e.g. clicks for an espeak-vocabulary phone recogniser: UNSUPPORTED) | reported as such, never as a pass or a model failure |

## What it can and cannot tell you

[docs/capabilities.md](docs/capabilities.md) classifies every capability (stable, development-calibrated,
experimental, not calibrated / not verified, research only) with what it detects, what it cannot detect and the
decision it may support. In short:

| class | examples | may support |
|---|---|---|
| Stable | row integrity, trainer rules, lock / verify, supervision, EOS positives, accounting, partitions, gate | BLOCK (FAIL / NOT_MEASURED) |
| Development-calibrated | EOS-target data risk, `eos-fix` proposal, text tail error rate, CTC tail | HOLD (a person decides) or INVESTIGATE |
| Experimental (`/0` schemas) | observations / calibration / suites, tolerances, inventory audit, prompt level, feature layer | INVESTIGATE / INFO; only deterministic contract rows block |
| Not calibrated / not verified | energy boundaries, paired regression core, per-language statistical rows | INFO |
| Research only | contrast cues, round-trip skeleton, robust intervals, VERSA / direct runners (`examples/runners/`) | none |

No data statistic or evaluator in stit predicts which checkpoint fails; checkpoint decisions rest on free-running
evaluations on independent items.

## Manifest format

One JSON object per line:

```json
{"path": "audio/0001.wav", "duration": 4.3, "transcript": "pa tɛ kʊ", "lang": "xx",
 "words": [{"word": "pa", "start": 0.3, "end": 1.2}, {"word": "tɛ", "start": 1.5, "end": 2.6},
           {"word": "kʊ", "start": 2.9, "end": 4.0}],
 "latents_file": "latents/0001.safetensors"}
```

- `path`, `duration` and `transcript` are required.
- `words`, `start` (offset in a long recording), `latents_file`, `lang` / `language` and `corpus` / `source` are
  optional.
- Relative paths resolve against the manifest's directory.
- Without a language field, derive it from the path, for example `--lang-regex '/data/([a-z]+)/'` (group 1).

## Commands

| command | what it does | typical use |
|---|---|---|
| `profile` | model-agnostic integrity, levels, clipping, lead / trail / internal silence, alignment checks, per-corpus late-end bias; `--latents-frame-rate` also checks latents frame counts | any speech dataset |
| `validate` | a model profile's training contract (`--profile pocket_tts_phonemic`): trainer rules (FAIL), the rebuilt EOS target (WARNING / HOLD), latents frames, exposure | before training |
| `eos-fix` | Pocket TTS: proposes corrected last-word ends where the energy says speech stopped earlier; writes a proposal JSON, never a manifest | data repair, reviewed by a person |
| `export-worst` | the worst N rows per check and language, with listening windows (and optional WAV clips on the data host) | listening checks |
| `lock` / `verify` | sha256 lock of manifests (optionally sizes or sha256 of every referenced file); `verify` fails on any change | reproducibility gate before a run |
| `compare` | distribution shift (KS, PSI) between two profile reports | a new data version |
| `telemetry` | reads `stit.telemetry/1` events appended by your training wrapper: consumed exposure, probe trends | during training |
| `gate` | promotion gate over metric JSON from your evaluation harness; a metric without data blocks; warns when an EMA milestone still mostly holds the parent (`--ema-decay`, `--ema-steps`); `--overlap` measures how failed items recur across runs (hypergeometric), compares two runs on matched items (exact McNemar) and builds a recurring hard-case suite | after training |
| `ema-inertia` | the parent's share d^n of a resumed EMA after n steps | planning milestones |
| `phonemes` | IPA inventory, coverage, exposure from consumed counts, contrast collapse; `--tokenizer tokenizer.json` finds characters read only through byte fallback or the unknown token | frontends / G2P / tokenizers |
| `supervision` | effective supervision exposure: what survives each stage (sampled, cut, tokenized, loss-masked, effective), per language / corpus / length bucket; a group that disappears is FAIL | what the loss actually saw |
| `eos-positives` | Pocket TTS: which batch rows got an EOS positive (none for the longest row of a batch or rows tied with it; a positive on a max-duration crop is FAIL), per language / length bucket | trainer contract on real batches |
| `universe` | failure rates over the attempted items: a missing result (no audio, failed generation) stays in the denominator, as failed or as unknown with bounds | evaluation accounting |
| `partitions` | fit / calibration / final item sets must share no text and no clip; overlap is FAIL | independent evaluation |
| `eos-margin` | stop-logit margin at a verified speech end and first-crossing time, per language and length; stopped (censored) and capped peaks kept apart | EOS diagnostics |
| `profiles` | lists the model profiles and the rules they encode | |
| `inventory` | EXPERIMENTAL: phonetic inventory discrepancy audit of IPA labels against curated references or a PHOIBLE-format CSV you provide (nothing bundled); INFO / INVESTIGATE only | G2P / label audits |
| `regress`, `observe-audio`, `observe-recognition`, `calibrate-recognition`, `align-phones` | EXPERIMENTAL: generated-audio regression gates (PASS / WARN / FAIL / INCONCLUSIVE / UNSUPPORTED) over a generation manifest (`stit.generation/0`) and recogniser output (`stit.recognition/0`); docs/regression.md | release checks of a TTS candidate |
| `observe-asr`, `calibrate-asr`, `asr-cascade`, `asr-consistency` | EXPERIMENTAL: orthographic ASR measures (WER / CER, endings, inserted material, prompt leak), their per-language calibration with planted faults, a two-model cascade, manifest transcript consistency (`stit.asr/0`) | text-level checks of generated or training audio |
| `contrast-validate` | EXPERIMENTAL: validates an acoustic cue or probe score on real speech as calibration cells | evaluator validity |
| `scan`, `atlas` | EXPERIMENTAL: cached, resumable acoustic-quality scan of training audio; phonetic exposure atlas with three coverage levels kept apart (label / acoustic in the training audio / generative) | training-data audits |
| `coverage-loss` | EXPERIMENTAL: what a manifest clean-up removed, per language (rows, unique hours, speakers, phones, tokens per phone, contrast pairs, segments leaving the vocabulary); docs/recipes-acquisition.md | before training on a cleaned or re-split manifest |
| `training-contract` | EXPERIMENTAL: prompt-target relation of every row of a voice-prompted TTS manifest (overlapping / continuation / same or different speaker / unknown), continuation boundaries, transcript heuristics, speaker identity, relation classes per role and language; docs/case-study-replay-prompt-contract.md | before training or adapting a voice-prompted backbone |
| `preflight` | EXPERIMENTAL: a training-job preflight: hard integrity fails the job; labels, exposure and the calibration state of the job's readouts are reported | queued training jobs |
| `capabilities` | lists every capability with status, inputs, outputs and required calibration | before writing a new check |
| `observe-text`, `selftest-text`, `suite` | EXPERIMENTAL: content observations from ASR transcripts, evaluator self-tests by fault injection, declarative suites with calibration lookups (`stit.observation/0`, `stit.calibration/0`, `stit.suite/0`) | evaluation research |

Every report command takes `--out FILE` (JSON, the source of truth), `--format text|json|md` (what is printed on
stdout) and `--quiet`. `stit COMMAND --help` lists every flag.

### Exit codes

| exit code | verdict | what to do |
|---|---|---|
| 0 | PASS / WARNING | WARNING: read the findings and their `->` actions; training may proceed |
| 1 | FAIL / NOT_MEASURED | fix every FAIL line, or produce the missing metric; never downgraded |
| 2 | HOLD | a person reviews each HOLD line, applies the action or records the decision, then re-runs |
| 3 | usage or input error | bad arguments or an unreadable input file |

### Reproducibility

- JSON reports are written with sorted keys and without wall-clock times or cache counters, so two runs over the
  same inputs are byte-identical (tested, also on real data). Every report has a `header`: tool version, profile
  and profile version, the parameters that affect the result (seeds included) and the sha256 of every input file.
- `--workers` and `--cache` never change a result. The cache is keyed by path, mtime, size, analysis parameters and
  alignment digest (and the latents file's mtime and size); a cache written by another tool version is ignored.

## Python API

```python
import stit

rep = stit.validate("data/train.jsonl", profile="pocket_tts_phonemic", per_lang=300, workers=4)
print(rep["verdict"], rep["per_lang"]["sw"]["trail_gt_1.0"])

prof = stit.profile_dataset("data/train.jsonl", workers=4, cache="out/cache.json")
gate = stit.gate(spec, candidate_metrics, baseline_metrics, level="full")

from stit.profiles.pocket_eos_fix import decide, propose  # the correction proposal (decide() is pure)
from stit.lock import make, verify                        # reproducibility locks
from stit.telemetry import event, roc_auc                 # for a trainer-side script
line = event(step, "exposure", {"by_lang": counts})
```

Generated-audio regression from Python (experimental):

```python
from stit import capabilities, genaudio, recognition, regress

rows, findings = genaudio.load("demo_gen/gen.jsonl")          # integrity findings (paths, duplicates)
obs, _ = genaudio.observe(rows)                                # audio-only observations
obs += recognition.observe(rows, recognition.load("demo_gen/rec.jsonl"))
rep = regress.run(regress.default_spec(), obs, genaudio.attempted(rows), None, "cand", "base")
print(rep["sections"])        # {'integrity': 'PASS', 'preconditions': 'FAIL', 'generation': 'FAIL', 'content': 'UNSUPPORTED', ...}
print(len(capabilities.select(kind="runner")), "runners")
```

## What the Pocket TTS profile checks

- **Trainer rules (FAIL when violated).** These were read in the upstream loader
  ([Kyutai pocket-tts `training/`](https://github.com/kyutai-labs/pocket-tts/tree/main/training), also vendored by
  [AfriSpeech africa-tts](https://github.com/AfriSpeech/africa-tts)):
  - word alignments are required;
  - the original audio is needed even when latents are precomputed;
  - the validation set is read in audio mode;
  - latents files must be readable and hold `latents` [frames, dim] with frames = duration x 12.5, within 1.5
    frames.
- **The trained target, rebuilt with the loader's rules.** A prompt cut at a word boundary with at least 1 s on both
  sides and a voice prompt of at most 5 s; the target ends at the last aligned spoken word + 0.2 s. Per language,
  stit measures:
  - the trailing non-speech kept before the EOS frame;
  - the aligner's late-end bias;
  - rows that keep the file end;
  - rows with no valid cut (prompt-copy risk);
  - the line share against the intended shares.
- **Thresholds.** WARNING and HOLD flag vulnerable data, not a failed model. Internal pauses are information only.

The numbers match the source project's reference tools exactly on real manifests (docs/validation.md).

## What stit does not do

- It does not run your trainer's loader, a model or ASR. The optional runners in `examples/runners/` call
  external evaluators (VERSA, a CTC phone recogniser, a hidden-state probe) in their own environment; they are
  research examples, not part of the package.
- It does not edit data: `eos-fix` writes a proposal; applying it is your decision, with your own tool.
- Its silence and speech boundaries are energy estimates, not listening checks.
- Dataset statistics do not predict which checkpoint fails, and neither does a teacher-forced EOS probe: gate on
  real free-running evaluations.
- **Detecting a dataset risk is not repairing a model.** The EOS-target checks flag a documented dataset risk, and
  their HOLD stays a HOLD. In a matched +1000-step recovery run (MEASURED), training on the corrected targets from
  `stit eos-fix` did not reduce the free-running no-EOS cap rate:
  - African items at −1: .242 / .116 corrected vs .193 / .090 control (raw), .173 / .167 vs .164 / .161 (EMA);
  - no corrected language improved, and WER was equal;
  - checkpoint-to-checkpoint variance dominated.

  A passing data check is not a prediction of model behaviour. See docs/failure-modes.md §6.
- Dataset and supervision diagnostics cannot predict or prevent every capability regression. They find documented
  risks and bookkeeping errors; free-running gates on independent items decide. The recovery that worked (an EOS
  head refitted on free-running states, judged on independent final sets) and the two that did not are in
  [docs/case-study-eos-recovery.md](docs/case-study-eos-recovery.md).
- **Correct supervision is not a recovered model either.** Restoring the EOS positive that the upstream trainer
  never gives the longest row of a batch fixed the supervision (VERIFIED on real batches) and reduced caps only
  modestly in a matched A/B (MEASURED): [docs/case-study-eos-supervision.md](docs/case-study-eos-supervision.md).
- Reports separate MEASURED facts, STATISTICAL findings (WARNING / HOLD) and causal HYPOTHESES (INFO only).

## Documentation

- [docs/related-projects.md](docs/related-projects.md): how STIT relates to UPB (phonetic model research) and
  mynah-s2s (speech-to-speech runtime): who owns what, and the versioned interfaces between them.
- [docs/guide.md](docs/guide.md): architecture map, Python API + CLI reference per area, verified synthetic-audio
  quickstart, install/tests/troubleshooting, pin-vs-HEAD compatibility, and the minimal adoption + listening-pack
  contract for other projects.
- [docs/capabilities.md](docs/capabilities.md): the capability matrix and the decisions each output may support.
- [docs/methodology.md](docs/methodology.md): the four layers (dataset integrity, effective supervision, capability
  regression, checkpoint recovery), the real case behind each, the order of use and runnable commands.
- [docs/architecture.md](docs/architecture.md): modules, levels, reproducibility, extension points (ASR, streaming
  and duplex profiles are planned, not implemented).
- [docs/failure-modes.md](docs/failure-modes.md): what went wrong, how it is detected, the limits.
- [docs/case-study-eos-supervision.md](docs/case-study-eos-supervision.md): case study 2, supervision correctness
  (the missing EOS positive, its fix and a matched A/B with two replicas and two controls).
- [docs/case-study-eos-recovery.md](docs/case-study-eos-recovery.md): case study 1, capability recovery (two negative results,
  one checkpoint-level correction) and the accounting checks it produced.
- [docs/case-study-replay-prompt-contract.md](docs/case-study-replay-prompt-contract.md): case study 3, replay rows
  that broke the prompt-target contract of a backbone adaptation, and the two gates it produced (root cause SUPPORTED
  by a matched correction).
- [docs/recipes-acquisition.md](docs/recipes-acquisition.md): reusable acquisition recipes with their validation
  status (corrected replay, balanced twin exposure, contrastive twin margin, post-adaptation EOS check, coverage-loss
  audit, frozen gates, low power).
- [docs/inventory.md](docs/inventory.md): which source tools were extracted, adapted or left out.
- [docs/validation.md](docs/validation.md): tests, parity checks and real-data runs.
- [docs/regression.md](docs/regression.md), [docs/cases.md](docs/cases.md),
  [docs/oss-components.md](docs/oss-components.md), [docs/consolidation.md](docs/consolidation.md): generated-audio
  regression, permanent cases, the open-source component survey, how the development lines were consolidated.
- [docs/research/](docs/research/): the experimental evaluation slice, the CTC tail verifier and the phonetic
  round-trip design, with their measurements and negative results.
- [docs/PROVENANCE.md](docs/PROVENANCE.md), [NOTICE.md](NOTICE.md): licences and attribution.
- [CHANGELOG.md](CHANGELOG.md), [CONTRIBUTING.md](CONTRIBUTING.md), [AGENTS.md](AGENTS.md) (for coding agents).

MIT License.
