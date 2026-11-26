# Inventory of the source tools and what moved into stit

Source: the phonemic TTS research tools of the training project (owner's own code, MIT; see PROVENANCE.md).

Each piece of functionality is classified as one of:
- **(a)** reusable and model-agnostic: extracted into the core;
- **(b)** needs a model-specific adapter: put in a profile;
- **(c)** stays in the training project (needs the trainer, a model, a frontend or its private layout).

| source tool | functionality | class | where in stit / why not |
|---|---|---|---|
| `data_gate` | sha256 of a manifest, verified before train | a | `stit lock` / `stit verify` (generalised: several manifests, optional size or sha256 of every referenced file) |
| `data_gate` | manifest resolution for precomputed latents (`*_latents.jsonl` + meta) | c | trainer convention; stit checks the `latents_file` of each row instead |
| `data_gate` | first row per (path, start) of a weighted manifest | a | `manifest.unique`, `manifest.duplicates` |
| `data_gate` | latent frame count vs duration | b | `latents` (safetensors header read with the stdlib, no torch) + `--latents-frame-rate`; 12.5 frames/s in the Pocket profile |
| `data_gate` | every row through the trainer's `_sample`, a forward pass per language, exposure replay of the trainer's loader processes | c | needs the trainer and torch; stit replaces the file-level part (exists / decodes / latents vs audio) and leaves the loader pass to the project |
| `data_gate` | skipped-sample / non-finite log watchers, fail-fast run wrapper | c | trainer-log specific; the consumed-exposure check is generalised in `telemetry` |
| `data_gate` | consumed-vs-certified exposure check (never consumed, < 0.5 × share, untagged) | a | `telemetry.summarize` (same rule, FAIL / HOLD levels) |
| `data_gate` | configured local paths exist | c | config format of one trainer |
| `eos_probe data` | trainer-faithful target rebuild (cut, last word, TRAIL_SEC, 5 s prompt cap), energy speech end, trail kept, keeps-file-end, no-cut, internal pauses | b | `profiles/pocket_tts_phonemic` (re-implemented without importing the trainer; parity verified exactly) |
| `eos_probe probe` | teacher-forced EOS logits per frame class (needs the model) | c | model run; the pure metric helpers moved |
| `eos_probe` | `roc_auc`, `pr_auc`, recall / false-alarm at a threshold | a | `telemetry.roc_auc`, `pr_auc`, `recall_at` |
| `eos_probe` | frame classes (speech / pause / trail / end / post), row metrics, gradient probes | c | defined on model frames; documented in the telemetry schema |
| `native_gate` | gate list with max / min thresholds, light / full levels, NOT MEASURED blocks | a | `gate.evaluate` (generalised: dotted metric paths, baseline-relative gates) |
| `native_gate` | collectors of the project's evaluation outputs (`eos_analysis`, `gen_failures`, speaker sim) | c | output formats of the project's harness; stit reads generic metric JSON |
| `profiles/native_gates_v1.json` | capability thresholds from known-good checkpoints | b | `examples/gates_pocket_native.json` (same metrics and limits, derivations generalised) |
| `phone_exposure` | per-language phone counts over unique utterances, exposure = occurrences × consumed / unique | a | `phonemes.scan`, `phonemes.exposure` |
| `phone_exposure` | per-language "not written in the spelling" notes, suspect label patterns | c | language knowledge of one G2P frontend |
| `coverage_audit` | IPA phone segmentation (base + modifiers, tie bars, suprasegmentals) | a | `phonemes.phones` (copied with provenance) |
| `coverage_audit` | contrast feature regexes, per-language watch patterns | c/b | language- and frontend-specific; a project can pass its own contrast pairs |
| `inventory_audit` | character classes (foreign script, uppercase, digit, punctuation) | a | `phonemes.classify` (copied; the ASCII-suspect class was dropped as frontend-specific) |
| `inventory_audit` | `lang_of` path layout | c | private directory layout; replaced by row fields or `--lang-regex` |
| `phone_sampling_sim` | `no_valid_cut` (MIN_CUT_SEC rule) | b | subsumed by the profile's `choose_cut` (`no_cut` share) |
| `phone_sampling_sim` | phoneme-aware sampling plan simulation | c | a research recipe, not an integrity check |
| `eos_target_fix plan` | conservative EOS target end proposal (`decide`, `end_class`, `last_spoken`, 10 ms levels) | b | `profiles/pocket_eos_fix` (same rule; row-level parity verified exactly) |
| `eos_target_fix apply / verify` | writing corrected manifests, checking them with the trainer's `_last_word_end` | c | stit never edits data; `verify` needs the trainer |
| `eos_target_fix sample` | old / new end WAV pairs for listening and ASR | b | `stit export-worst --proposal` (windows in JSON; clips only with `--clips` on the data host) |
| `text_init` / tokenizer comparison (byte-fallback characters of a tokenizer) | character coverage of a `tokenizer.json` | a | `tokenizer` (`stit phonemes --tokenizer`; stdlib) |
| `serving_parity` | product frontend vs training IPA per row | c | needs the frontend; `word_diff` is trivial and was not moved |
| `asr_error_pairs` | paired CER / substitution analysis of two checkpoints | c | evaluation analysis; its outputs can feed `stit gate` |
| `gen_failures` | tail repeat, prompt copy, truncation (ASR text), silence stats of a generation | c | post-generation evaluation; `silence_stats` is the same energy method as `audio.silence_profile` |
| `eos_analysis` | speech end / late islands of generated audio, stop-at-threshold replay | c | evaluation of generated audio; energy method shared with `audio` |
| tests (`test_phoneme_training_tools`, `test_phoneme_data_gate`) | missing audio with latents, consumed counts, verify rules | a | re-expressed as synthetic-fixture tests in `tests/` |

What was copied rather than re-implemented:
- `phones`, `classify`, `roc_auc` and `pr_auc` (small, tested pure functions);
- the energy framing of the EOS data step (kept byte-for-byte equivalent so the numbers match).

Everything else was re-written for a generic manifest schema.
