# AGENTS.md: notes for coding agents

## What this tool is for

stit (Speech Training Integrity Toolkit) checks speech training data and training runs, on CPU:
- before training: integrity of every row (audio, latents, alignments), a model profile's training contract,
  data statistics that make a model vulnerable (for example silence kept in end-of-speech targets);
- for reproducibility: `stit lock` / `stit verify` on the manifests that passed the gates;
- during training: consumed exposure per language from telemetry events;
- after training: promotion gates over metric JSON from an evaluation harness.

It does not train, run a model, run ASR or edit data.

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
- `examples/runners/`: research runners for external evaluators (VERSA); not part of the package.
- `src/stit/profiles/`: model training contracts (`pocket_tts_phonemic`, `pocket_eos_fix`, `pocket_eos_positives`).
  Model-specific rules go into an adapter here, never into the generic core.
- `tests/`: pytest, synthetic fixtures in `conftest.py`.
- `docs/`: architecture, failure modes, inventory, validation, provenance.

Rates are taken over the attempted items (`stit universe`): never let an item without output leave a denominator.
Label causal readings as hypotheses (`verdict.hypothesis`, INFO only), never as a WARNING or a fact.

When comparing checkpoints, use matched items (`stit gate --overlap`) and do not treat a short run's EMA
milestone as the measure of an intervention (`stit ema-inertia`).

Exit codes: 0 PASS / WARNING, 1 FAIL / NOT_MEASURED, 2 HOLD, 3 usage or input error.
