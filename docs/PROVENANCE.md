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

## Upstream sources

Factual technical attribution of the upstream projects whose code and findings stit refers to:

- Kyutai pocket-tts: <https://github.com/kyutai-labs/pocket-tts>; its trainer, `training/`: <https://github.com/kyutai-labs/pocket-tts/tree/main/training>; the loader whose rules stit
  re-implements: <https://github.com/kyutai-labs/pocket-tts/blob/main/training/dataloader/loader.py>.
- AfriSpeech africa-tts (a fork of that trainer, `training/` vendored from an earlier official revision):
  <https://github.com/AfriSpeech/africa-tts>; its released 24-layer model:
  <https://huggingface.co/AfriSpeech/africa-tts-base>.
- pocket-tts changes and discussions relevant to end of speech, cited in docs/failure-modes.md (GitHub redirects an
  issue link to the pull request when the number is a PR):
  - [#296](https://github.com/kyutai-labs/pocket-tts/issues/296): always end the text prompt with terminal punctuation;
  - [#311](https://github.com/kyutai-labs/pocket-tts/issues/311): robustness fine-tune (prompts cut mid-word, unpunctuated text);
  - [#319](https://github.com/kyutai-labs/pocket-tts/issues/319): ignore EOS on the first 6 generated frames;
  - [#334](https://github.com/kyutai-labs/pocket-tts/issues/334): end voice prompts on a short pause;
  - [#347](https://github.com/kyutai-labs/pocket-tts/issues/347), [#353](https://github.com/kyutai-labs/pocket-tts/issues/353): repeated sentence endings traced to the student's training
    data, fixed by re-aligned data;
  - [#394](https://github.com/kyutai-labs/pocket-tts/issues/394), [#397](https://github.com/kyutai-labs/pocket-tts/issues/397): trim fixes (an unaligned final word was cut; trailing
    punctuation-only tokens disabled the trim).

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
