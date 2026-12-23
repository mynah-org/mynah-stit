# AGENTS.md: notes for coding agents

## What this tool is for

stit (Speech Training Integrity Toolkit) checks speech training data and training runs, on CPU:
- before training: integrity of every row (audio, latents, alignments), a model profile's training contract,
  data statistics that make a model vulnerable (for example silence kept in end-of-speech targets);
- for reproducibility: `stit lock` / `stit verify` on the manifests that passed the gates;
- during training: consumed exposure per language from telemetry events;
- after training: promotion gates over metric JSON from an evaluation harness.

It does not train, run a model, run ASR or edit data. Model-based measurements (phone recognisers, speaker models,
hidden-state probes, VERSA) run in external runners (`examples/runners/`) and reach stit as observations.

## Scope: a general speech analysis toolkit, not one model's evaluator

STIT is model-agnostic. It analyses REAL speech datasets and GENERATED audio alike, and the long-term workflow is:
dataset provenance, integrity, quality and redundancy; phonetic and articulatory coverage; speaker, context,
acoustic and prosodic diversity; silence, segmentation, alignment and completion; **objective-driven selection of
data under an audio-hour budget** (the same corpus gives different subsets for different objectives: an acquisition
set, a compact replay set, a matched random baseline); calibrated measurements, evaluation and regression testing.
External ASR, phone recognisers, aligners and DSP tools stay behind versioned runner interfaces with their
calibration limits recorded. Grow it incrementally, from concrete experimental needs: audit and extend what exists
(`stit capabilities`) before adding a module; no new framework. Every evaluation limitation found by a consumer
project is a candidate improvement here; every validated improvement is available to all consumers at a pinned
commit. The plan and the audit of existing pieces: `docs/research/coverage-engine.md`.

## Independent verification (binding)
A new or materially changed measurement, calibration, selector or gate is independently reviewed before a consumer
may treat its output as authoritative — whoever wrote it. Required where applicable: known-answer fixtures with an
independent reference calculation, adversarial edge cases and negative controls, regression tests shown to FAIL on
the defective implementation, tested denominators / missing observations / failure handling, an end-to-end check
with a consumer, and a statement of retrospective impact when a defect is found (version raised, changelog entry,
which outputs of the old version remain valid). Passing tests is not correctness. The full policy is kept in the
UPB repository (`docs/REVIEW_POLICY.md`, https://github.com/mynah-org/upb); the status of each capability is its
row in `docs/capabilities.md` and the changelog.

## Dataset reproducibility (binding)
A tool that builds a training or evaluation subset writes a reproducibility receipt with `stit.receipt` (builder
and toolkit code by hash, sources by hash, complete configuration, seeds, ordering rules, splits and exclusions,
objective, exact command line, output hashes, licence record) and is accepted with a deterministic-rebuild test:
two builds of one construction compare equal (`stit.receipt.same_build`). A selector change raises its version;
selections made with an older version keep theirs and are never silently rebuilt.

## Related projects (boundaries)

STIT owns reusable analysis, calibration, integrity and regression tooling. UPB (https://github.com/mynah-org/upb)
owns phonetic model research, training, checkpoints and releases; mynah-s2s
(https://github.com/mynah-org/mynah-s2s) owns the runtime. Interfaces and what belongs where:
`docs/related-projects.md`. Do not copy a measurement from UPB into STIT without fixtures, a calibration record and a
case; do not import from a sibling checkout.

## Repository, install and versioning

- Canonical repository: https://github.com/mynah-org/mynah-stit (branch `main`). Not on PyPI.
- Install: `pip install "git+https://github.com/mynah-org/mynah-stit@main"`; for development, a clone with
  `pip install -e ".[dev]"`.
- The package version changes only with a tagged release (CHANGELOG.md); unreleased work stays under `[Unreleased]`.

## Discover and reuse first (mandatory)

Before writing any diagnostic, evaluator, data check or analysis script for speech data or generated audio:

1. Run `stit capabilities` (or `stit capabilities --format json`, `--search WORD`, `--kind runner`) and read the
   entries that match. The list covers every command, module, external runner, schema, suite and regression case,
   with its status, inputs, outputs, optional dependencies and the calibration it requires.
2. If a capability measures what you need, use it. If it almost does, extend it (a new option, a new rule in an
   existing rule file, a new observation measure, a new gate in a `stit.suite/0` spec) instead of writing a parallel
   script. New model-dependent measurements are external runners that write `stit.observation/0` or
   `stit.recognition/0`; the core stays numpy + soundfile + stdlib.
3. Every newly found data defect, generation failure or evaluator limitation becomes a permanent case: a synthetic
   regression test in `tests/`, a rule or fixture under `cases/`, a calibration cell (`stit.calibration/0`) with its
   tests, and an entry `case:<name>` in `src/stit/capabilities.py` (docs/cases.md lists them with the command that
   reproduces each on real data). A gate whose evaluator has no validated cell for the language / contrast reports
   UNSUPPORTED or INCONCLUSIVE, never a model result.
4. A new command, schema or runner must get a capability entry: `tests/test_regress.py` fails otherwise.

## How to run the tests

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q
ruff check .
```

Tests use synthetic sine-tone fixtures only; they need no data, network or GPU.

## Rules

1. **Read-only by default.** Never write into a dataset directory and never modify a manifest. `stit eos-fix`
   produces a proposal; applying it is a human decision made with another tool. Write outputs only to paths the user
   gave (`--out`, `--out-dir`, `--cache`), and never overwrite an existing export or lock without being asked.
2. **Energy estimates are estimates.** Speech / silence boundaries come from frame energy against a floor below the
   loudest frame. They are not voice activity detection and not listening checks. Keep the `_est` suffix and the word
   "estimate" in messages; never present them as ground truth. Confirm by listening (`stit export-worst`) or ASR.
3. **Statistics flag vulnerability, not failure.** Do not write code, messages or docs that claim a data statistic
   or a teacher-forced probe predicts which checkpoint fails; that was measured to be false
   (docs/failure-modes.md sections 6 and 7). Likewise, removing a flagged data risk (`stit eos-fix`) has not been
   shown to repair a trained model (MEASURED): keep "risk detection" and "model recovery" apart in wording.
4. **A missing measurement is never a pass.** Unmeasured required metrics are NOT_MEASURED and block like FAIL;
   hard integrity failures are FAIL and are never downgraded to warnings.
5. **Keep it light.** Runtime dependencies are numpy and soundfile only. Use the standard library for file formats
   (see `latents.py` for safetensors headers).
6. **Determinism.** Reports must be byte-identical across runs; record seeds and parameters in the report header;
   bump a profile's `version` when its rules change.
7. **No private data in the repository.** No audio, checkpoints, real manifests, credentials, host names or personal
   paths in code, tests, docs or commit messages.

## Layout

- `src/stit/`: core measurements (`manifest`, `integrity`, `audio`, `alignment`, `latents`, `stats`), reports
  (`report`, `verdict`), side tools (`lock`, `export`, `compare`, `gate`, `telemetry`, `phonemes`), model-agnostic
  supervision and evaluation accounting (`supervision`, `universe`, `partitions`, `eos_margin`, `recurrence`), the
  CLI (`cli`).
- `src/stit/` experimental modules (opt-in, schemas `/0`, see docs/capabilities.md): the evaluation slice
  (`observation`, `calibration`, `suite`, `selftest`, `faults`, `paired`, `content`, `gross`, `tolerance`, `robust`),
  `ctc_tail`, `features` / `dsp_features` / `tokens`, `inventory`, `nuclei`, `prompt_quality`, `contrast`,
  `phonetics`. Stable commands must never import them. `ctc_tail.py`, `content.py`, `stats.py` and `phonetics.py`
  are recorded by sha256 in frozen evaluation configs: do not reformat them; a behaviour change is a new version.
- `src/stit/` generated-audio regression (experimental): `acoustic` (audio-only measures), `genaudio` (generation
  manifests `stit.generation/0`, audio flags), `recognition` (runner interface `stit.recognition/0`, expected-vs-observed
  phone alignment, content measures, real-speech calibration), `regress` (PASS / WARN / FAIL / INCONCLUSIVE /
  UNSUPPORTED gates over the suite engine), `scan` (cached, resumable training-audio scan), `atlas` (phonetic exposure
  atlas), `capabilities` (discovery). docs/regression.md, docs/cases.md.
- `cases/`: rule files and fixtures of the permanent regression and calibration cases.
- `examples/runners/`: runners for external evaluators (VERSA, direct MCD / F0 / speaker, phone recogniser,
  hidden-state probe); not part of the package.
- `src/stit/profiles/`: model training contracts (`pocket_tts_phonemic`, `pocket_eos_fix`, `pocket_eos_positives`).
  Model-specific rules go into an adapter here, never into the generic core.
- `tests/`: pytest, synthetic fixtures in `conftest.py`.
- `docs/`: architecture, failure modes, inventory, validation, provenance.

Rates are taken over the attempted items (`stit universe`): never let an item without output leave a denominator.
Label causal readings as hypotheses (`verdict.hypothesis`, INFO only), never as a WARNING or a fact.

When comparing checkpoints, use matched items (`stit gate --overlap`) and do not treat a short run's EMA
milestone as the measure of an intervention (`stit ema-inertia`).

Exit codes: 0 PASS / WARNING, 1 FAIL / NOT_MEASURED, 2 HOLD, 3 usage or input error.

## Coordination with UPB (13 December 2026)
- UPB (`mynah-org/upb`) consumes STIT at a PINNED revision installed on its two workers. The canonical record of
  that pin, of what is installed and of what is only local is UPB's `docs/PINS.md`; UPB's live state and its
  cumulative checklist are in its `STATE.md` (sections "LIVE STATE" and "CUMULATIVE CHECKLIST").
- This branch (`feature/dataset-receipt`) contains the reviewed paired comparison's unit-based zero-change bound and
  attempted-population bound (`src/stit/paired.py`, `tests/test_paired.py`), with `paired_version: 3`. The historical
  default remains `missing="excess"`; suite gates can opt into `missing="attempted"`. The workers remain on the
  previously installed revision `fac6630` until the controlled installation is approved and verified. A metric change
  is a new version (`paired_version`).
- Measurement work owed to UPB and meant to live here (UPB `STATE.md`, checklist D and G): expected-position
  rosters with missingness bounds (`universe`), a calibrated completion check per language, receipts built from
  the parsed buffer, identity fixtures for third sounds and deletions.
- Independent reviews are run from UPB with its documented procedure (`docs/agent-workflow.md` there): a
  scientific reviewer with an inline prompt, and a read-only implementation reviewer on an exported copy of the
  files (`tools/review/opencode_review.sh`), each stored with its prompt and a reconciliation.
## Continuous research contract (2026-12-05)

For every evaluator or gate used in research:
- inspect `stit capabilities` and existing calibration first; reuse or extend
  STIT instead of creating a parallel scorer;
- record the language, contrast, acoustic condition, calibration revision,
  real-speech references, held-out split, positive intervention, negative
  control, thresholds and evaluator hash;
- report missing coverage as `UNSUPPORTED` or `INCONCLUSIVE`; an uncalibrated
  metric may be exploratory evidence but cannot independently justify PASS;
- retain failed, missing and malformed observations in the attempted universe,
  and preserve the original verdict when a later correction is appended.
Research provenance must also retain the hypothesis and alternatives, source
and dependency identities, parent checkpoint, tokenizer and feature-schema
hashes, manifest/G2P/licensing provenance, training configuration and seed,
raw observations, generated artifacts, uncertainty and the next action. STIT
changes are versioned and tested; frozen historical reports are never changed
silently. These rules do not make STIT a runtime dependency of speech engines.
