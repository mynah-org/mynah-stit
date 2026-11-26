# Provenance

## Licence decision

- mynah-stit is released under the **MIT License**, copyright the repository owner.
- Source project: the owner's own speech-model engine and its phonemic TTS research tools. They are MIT, with the
  same copyright holder, and every commit is the owner's.
  - The tool files carry no per-file licence header; the repository LICENSE applies.
  - Nothing in them is third-party code, client data or a restricted asset.
- Upstream trainer code is MIT as well (see below), so MIT keeps every dependency of the rules compatible.

## Adapted from the owner's tools (MIT, same copyright holder)

| stit | source (research tools) | change |
|---|---|---|
| `phonemes.phones`, `MODS`, `SUPRA` | `coverage_audit.phones` | unchanged logic |
| `phonemes.classify`, `FOREIGN` | `inventory_audit.classify` | the ASCII-suspect class was dropped (frontend-specific) |
| `phonemes.exposure`, `phonemes.scan` (part) | `phone_exposure.exposure`, `phone_exposure.scan` | generic (lang, key, text) input; no language notes |
| `telemetry.roc_auc`, `telemetry.pr_auc` | `eos_probe.roc_auc`, `eos_probe.pr_auc` | unchanged logic |
| `telemetry.summarize` exposure rule | `data_gate.consumed_problems` | the same 0.5 × share rule; levels FAIL / HOLD |
| `gate.evaluate` | `native_gate.evaluate` | generalised: dotted metric paths, baseline-relative gates |
| `profiles.pocket_tts_phonemic.measure_target`, `aggregate` | `eos_probe.data_main` | the same framing, floor, keys and rounding (exact parity, docs/validation.md) |
| `audio.frame_db`, `silence_profile` | `eos_analysis.speech_profile`, `gen_failures.silence_stats` | one shared energy method |
| `profiles.pocket_eos_fix.decide`, `end_class`, `last_spoken`, `levels`, `summarize` | `eos_target_fix.decide`, `end_class`, `last_spoken`, `_levels`, `plan_main` summary | the same rule, defaults and rounding (row-level parity, docs/validation.md); generic grouping instead of `lang_of` |
| `examples/gates_pocket_native.json` | `profiles/native_gates_v1.json` | the same metrics and limits; derivations generalised |

## Re-implemented from upstream (MIT)

- Kyutai pocket-tts `training/dataloader/loader.py` (`_choose_cut`, `_last_word_end`, `MIN_CUT_SEC`, `TRAIL_SEC`,
  the prompt-cap eligibility).
  - The file is byte-identical in the Africa TTS fork revision we read (b4508ae) and in the official revisions
    compared in the source project.
  - The rules were re-implemented in `profiles/pocket_tts_phonemic.py` and `alignment.last_spoken_end`.
  - `tests/test_pocket.py` keeps a reduced reference copy of `_choose_cut` (MIT, attributed) to check the RNG
    sequence over 2000 random alignments.
- The quoted loader comment ("training on it teaches the model to emit silence instead of EOS") is quoted from the
  same file for attribution of the finding.

## Not transferred

- Anything that needs the trainer, torch or a model: the loader pass, forward checks, EOS probe logits and gradient
  probes, the trainer-side verification of a corrected manifest.
- Anything that writes data: applying an EOS correction plan (stit only proposes).
- Private directory layouts (`lang_of`).
- Frontend / G2P language tables.
- Evaluation harness outputs.
- All data, audio, checkpoints and measurements of specific internal checkpoints (aggregate findings are
  summarised, without identifiers, in docs/failure-modes.md).
