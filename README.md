# mynah-stit: Speech Training Integrity Toolkit

Check a speech dataset before you train on it, watch what the training loop really consumes, and gate checkpoints
on more than WER. stit runs on CPU, is read-only on your data, and needs only numpy and soundfile.

It exists because of real failures in multilingual TTS fine-tuning:
- a whole language group never trained because only its precomputed latents had been copied;
- end-of-speech targets full of silence from a late aligner;
- a best-WER checkpoint that never stopped talking.

See [docs/failure-modes.md](docs/failure-modes.md).

```
pip install mynah-stit          # or: pip install -e .  from a clone
stit --help
```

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

```bash
# 1. Model-agnostic profile: integrity, levels, clipping, lead / trail / internal silence (energy estimates),
#    alignment checks and the per-corpus late-end bias. Cache per-file measurements for fast re-runs.
stit profile data/train.jsonl --valid data/valid.jsonl --workers 8 --cache out/cache.json --out out/profile.json

# 2. Validate against a model's training contract (Pocket TTS phonemic fine-tuning)
stit validate data/train.jsonl --profile pocket_tts_phonemic --valid data/valid.jsonl \
    --expect-shares en=0.5,sw=0.5 --workers 8 --out out/validate.json

# 3. Distribution shift between two datasets (two profile reports)
stit compare out/profile_old.json out/profile_new.json --by corpus

# 4. During training: read the telemetry your training wrapper appends (schema stit.telemetry/1)
stit telemetry run/telemetry.jsonl --expect-shares en=0.5,sw=0.5

# 5. After training: promotion gate on metric JSON from your evaluation harness
stit gate --spec examples/gates_pocket_native.json --candidate eval/cand.json --baseline eval/base.json --level full

# Phoneme inventory, coverage against a reference, exposure from consumed counts, contrast collapse
stit phonemes data/train.jsonl --reference ref_inventory.json --consumed run/telemetry.jsonl --pairs pairs.json
```

Every command writes a JSON report (`--out`) and prints a short summary. Hard integrity failures and statistical
findings are printed in separate sections. Exit codes:

| exit code | verdict |
|---|---|
| 0 | PASS / WARNING |
| 2 | HOLD (a person decides) |
| 1 | FAIL / NOT_MEASURED |
| 3 | usage error |

Try it without real data:

```bash
python examples/make_synthetic.py /tmp/stit-demo
stit validate /tmp/stit-demo/train.jsonl --valid /tmp/stit-demo/valid.jsonl
```

This prints a FAIL for the rows whose latents exist but whose audio is missing, a FAIL for the train/valid overlap,
and a HOLD for the group with a late aligner.

## Python API

```python
import stit

rep = stit.validate("data/train.jsonl", profile="pocket_tts_phonemic", per_lang=300, workers=4)
print(rep["verdict"], rep["per_lang"]["sw"]["trail_gt_1.0"])

prof = stit.profile_dataset("data/train.jsonl", workers=4, cache="out/cache.json")
gate = stit.gate(spec, candidate_metrics, baseline_metrics, level="full")

from stit.telemetry import event, roc_auc        # for a trainer-side script
line = event(step, "exposure", {"by_lang": counts})
```

## What the Pocket TTS profile checks

- **Trainer rules (FAIL when violated).** These were read in the upstream loader:
  - word alignments are required;
  - the original audio is needed even when latents are precomputed;
  - the validation set is read in audio mode.
- **The trained target, rebuilt with the loader's rules.** A prompt cut at a word boundary with at least 1 s on both
  sides and a voice prompt of at most 5 s; the target ends at the last aligned spoken word + 0.2 s. Per language,
  stit measures:
  - the trailing non-speech kept before the EOS frame;
  - the aligner's late-end bias;
  - rows that keep the file end;
  - rows with no valid cut (prompt-copy risk);
  - the line share against the intended shares.
- **Thresholds.** WARNING and HOLD flag vulnerable data, not a failed model. Internal pauses are information only.

The numbers match the source project's reference tool exactly on real manifests (docs/validation.md).

## What stit does not do

- It does not run your trainer's loader, a model or ASR.
- It does not edit data.
- Its silence and speech boundaries are energy estimates, not listening checks.
- Dataset statistics do not predict every regression: use the gate on real evaluations.

## Documentation

- [docs/architecture.md](docs/architecture.md): modules, levels, extension points (ASR, streaming and duplex
  profiles are planned, not implemented).
- [docs/failure-modes.md](docs/failure-modes.md): what went wrong, how it is detected, the limits.
- [docs/inventory.md](docs/inventory.md): which source tools were extracted, adapted or left out.
- [docs/validation.md](docs/validation.md): tests, the parity check and real-data runs.
- [docs/PROVENANCE.md](docs/PROVENANCE.md), [NOTICE.md](NOTICE.md): licences and attribution.

MIT License.
