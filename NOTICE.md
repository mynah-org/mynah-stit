# Notice

mynah-stit is released under the MIT License (LICENSE).

It re-implements, without copying its code, the target-construction rules of the Pocket TTS training data loader:
the prompt cut, the trim at the last aligned word, TRAIL_SEC, MIN_CUT_SEC and the 5 s prompt cap.
- Kyutai pocket-tts, `training/dataloader/loader.py`, MIT License, Copyright (c) Kyutai.
  <https://github.com/kyutai-labs/pocket-tts/blob/main/training/dataloader/loader.py>
- The same file as vendored by AfriSpeech africa-tts, MIT License, Copyright (c) 2026 AfriSpeech / Ghana NLP.
  <https://github.com/AfriSpeech/africa-tts>

The test suite contains a reduced reference copy of that loader's `_choose_cut` function
(`tests/test_pocket.py::upstream_choose_cut`), used only to check that the re-implementation consumes the random
number generator identically. It is reproduced under the MIT License of the projects above.

Small pure functions were adapted from the author's own MIT-licensed phonemic TTS research tools (same copyright
holder as this repository); see docs/PROVENANCE.md for the list.

## Optional external tools (not bundled)

stit's runtime dependencies are numpy and soundfile. Nothing else is installed with it, and no model weights,
recordings, lexicons or inventories are distributed in this repository.
- The research runners in `examples/runners/` call VERSA (<https://github.com/wavlab-speech/versa>, LICENSE file
  Apache-2.0) and, optionally, pysptk, pyworld, librosa, scipy and torch, in an environment you install. The models
  they can load have their own licences, listed per metric in `examples/runners/versa_whitelist.json` and
  `examples/runners/README.md` (for example CC-BY-4.0 weights require attribution when results or derived artifacts
  are distributed). Running a tool out of process does not lift a restriction on its weights or training data.
- `stit inventory --phoible FILE` reads a PHOIBLE-format CSV in place from a path you provide (PHOIBLE data:
  CC BY-SA). It is neither bundled nor copied into reports beyond the file's path and sha256.
- docs/research/ mentions phone recognisers, ASR models (for example Whisper, wav2vec2 / XLS-R) and phonetic tools
  with their licences, as references only; stit never imports or runs them. GPL tools (for example Praat /
  Parselmouth, Allosaurus) are deliberately not imported.
