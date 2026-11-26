# Contributing

Thanks for helping. stit is small on purpose; please keep it that way.

## Setup

```bash
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
pytest -q            # all tests use synthetic fixtures written to a temp dir
ruff check .         # lint (configuration in pyproject.toml)
```

## Rules for changes

- **Read-only on datasets.** No code path may write into a dataset or edit a manifest. Outputs go only where the
  user points (`--out`, `--out-dir`, `--cache`).
- **numpy and soundfile only** at runtime. Anything heavier (torch, a model, an ASR) belongs in the training project,
  not here.
- **Measurements and contracts stay apart.** Core modules measure; a model profile (`src/stit/profiles/`) turns
  measurements into FAIL / WARNING / HOLD for one trainer. Bump the profile's `version` when you change one of its
  rules, thresholds or measurements.
- **Say what a number is.** Energy-based boundaries are estimates (`*_est` fields, "estimate" in messages). A
  threshold flags vulnerable data; it does not predict that a model fails. Label claims in docs as VERIFIED,
  MEASURED, HYPOTHESIS or NOT VERIFIED.
- **Deterministic output.** Reports must stay byte-identical across runs (sorted keys, no timestamps, seeds in the
  header); `tests/test_release.py` checks it.
- **Tests with synthetic data only.** Never commit audio, checkpoints, real manifests or credentials. Clips written
  by `stit export-worst --clips` stay on the data host.
- Every new finding needs an actionable `action` text, and every new check a test.

## Pull requests

Describe what changed and why, and how you tested it. Keep commits focused, with an imperative subject line.
