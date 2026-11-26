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
