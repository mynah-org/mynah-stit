# PLAN: mynah-stit MVP

## Done (2026-11-26)

- [x] Knowledge extraction → docs/failure-modes.md (MEASURED / VERIFIED / HYPOTHESIS kept apart)
- [x] Tool inventory and classification → docs/inventory.md
- [x] Core:
  - [x] manifest schema, grouping, duplicates, split overlap
  - [x] integrity (latents without audio = FAIL)
  - [x] audio energy estimates
  - [x] alignment checks
  - [x] group stats and outliers
  - [x] KS / PSI compare
  - [x] process pool, path+mtime+size cache
- [x] Profile `pocket_tts_phonemic`:
  - [x] trainer rules
  - [x] target rebuild with the replicated cut RNG
  - [x] trailing-silence, late-bias, keeps-file-end, no-cut and exposure checks
  - [x] internal pauses as INFO
- [x] Telemetry schema `stit.telemetry/1` and reader; pure EOS-probe metric helpers
- [x] Gate (absolute + baseline-relative, light / full, NOT_MEASURED blocks); example native-capability spec
- [x] Phonemes:
  - [x] inventory, coverage vs reference
  - [x] exposure from consumed counts
  - [x] non-IPA characters, NFC
  - [x] contrast collapse
- [x] CLI `stit` and Python API; README, architecture, provenance, NOTICE, MIT LICENSE
- [x] Tests on synthetic fixtures (pytest)
- [x] Real-data runs: parity with the source tool, exact on both manifests; full-row integrity over a
      107,733-utterance latents manifest

## TODO (not started)

- [ ] Latent frame count vs duration (needs a safetensors reader, optional extra)
- [ ] Tokenizer adapter for HF `tokenizers` JSON (optional extra): byte-fallback share, pieces per phone
- [ ] Manifest sha256 in every report + a `stit verify` that refuses a changed manifest
- [ ] Per-row CSV export of the worst offenders (top-k trail kept / late bias) for listening
- [ ] Energy method cross-check against a VAD on a labelled sample (the estimates are NOT VERIFIED against listening)
- [ ] Threshold calibration notes per corpus type once more lines are measured
- [ ] Future profiles (interface only today): ASR, streaming TTS, full duplex
- [ ] CI workflow (GitHub Actions: pytest on 3.9–3.13)
- [ ] Publish to PyPI (owner decision)
