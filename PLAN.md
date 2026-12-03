# PLAN: mynah-stit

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

## Done (2026-11-26, pre-push round for 0.1.0)

- [x] Packaging: PEP 639 license expression, classifiers, URLs, `test` / `dev` extras (pytest < 8.4 on exactly
      3.10.0), MANIFEST.in; sdist + wheel built; wheel tested in fresh venvs on 3.9, 3.10.0, 3.11, 3.12 (48 passed)
- [x] Docs: README quickstart, architecture (reproducibility, side tools), failure modes (stage W findings: external
      baselines, trailing-silence shares, Spearman, probe not predictive, prompt-end refuted), CHANGELOG,
      CONTRIBUTING, AGENTS.md
- [x] CLI: `--format text|json|md` everywhere, `--help` per command with exit codes, usage errors exit 3 (not the
      HOLD code), a "Next step" line per verdict
- [x] Reproducibility: report header (tool / profile version, params, seeds, input sha256), canonical JSON,
      byte-identical test, versioned cache (latents file in the key)
- [x] Latents integrity (stdlib safetensors header): missing / unreadable / truncated / size / frames
- [x] `stit lock` / `stit verify` (none / stat / sha256 asset modes)
- [x] `stit export-worst` (JSON windows, optional clips on the data host)
- [x] `stit eos-fix` (read-only proposal; the source tool's rule; parity 40,175 / 40,175 values on 4,903 real rows)
- [x] `stit eos-fix` defaults moved to the validated v2 set (50 dB, 0.25 s; v1 45 dB / 0.15 s superseded after the
      ASR truncation check); parity with the v2 plan 4,873 / 4,873 (600 lines) and 39,817 / 39,817 (5,000 lines)
- [x] CI workflow file (tests 3.9–3.12 + macOS 3.12, ruff, package build): written, runs only once pushed
- [x] Real-data release checks in the sandbox (docs/validation.md)
- [x] Upstream source links (pocket-tts, its `training/`, PRs / issues #296 #311 #319 #334 #347 #353 #394 #397,
      africa-tts, africa-tts-base)
- [x] Risk detection vs model recovery documented (MEASURED: corrected EOS targets did not reduce the cap rate in a
      matched +1000-step recovery run); HOLD semantics unchanged

## Done (2026-11-28, 0.1.0 release candidate)

- [x] Scope: stable MVP + the research slice as experimental, opt-in modules (`/0` schemas) + the VERSA / direct
      runners as research examples; capability matrix (docs/capabilities.md); quickstart with profile / validate /
      compare / gate and one experimental suite; CHANGELOG 0.1.0; NOTICE third-party section
- [x] Release blockers fixed: ruff on the frozen `ctc_tail.py` (per-file ignore, file unchanged), direct-runner
      tests skip without their optional extras, runners' README in the sdist
- [x] Full suite, ruff, sdist + wheel, clean-venv install from the wheel with the sdist's tests

## Done (2026-12-03, integration branch)

- [x] S0: the four lines consolidated (release/v0.1.0 already contained mvp and both research lines; docs/consolidation.md)
- [x] Capability discovery (`stit capabilities`) and the discover-and-reuse rule in AGENTS.md
- [x] Generated-audio regression gates (`regress`), recogniser interface and alignment (`stit.recognition/0`,
      `align-phones`), real-speech calibration of content measures (`calibrate-recognition`)
- [x] Permanent cases: Tamil orthography (count rules), Tamil retroflex probe validation, unemittable phones, quiet
      voice prompt, working-directory-dependent manifest paths (docs/cases.md)
- [x] Cached, resumable training-audio scan (`scan`) and exposure atlas (`atlas`); OSS survey (docs/oss-components.md)

## TODO

- [ ] Owner review and first push (CI runs then; NOT VERIFIED until then)
- [ ] Consumers: the training projects call `stit validate` / `stit verify` / `stit eos-fix` instead of their
      duplicate implementations (the source tool's plan and stit's proposal are already row-identical)
- [x] Tokenizer character coverage for HF `tokenizer.json` (stdlib, no extra): byte fallback / unknown-token
      characters per language; reproduces the known six byte-fallback characters on real data
- [x] Recurring-failure overlap (`gate --overlap`, hard-case suite) and EMA inertia (`ema-inertia`, gate WARNING)
- [x] Effective supervision exposure (`supervision`), the Pocket EOS-positive adapter (`eos-positives`), attempted
      universes (`universe`, `gate --overlap --attempted`), disjoint partitions (`partitions`), EOS margins with
      censoring (`eos-margin`), evidence classes in findings; case study of the EOS recovery (2026-11-26, P5)
- [x] `eos-positives`, `supervision`, `universe`, `gate --overlap` (with McNemar) and `partitions` run on real
      artifacts with positive and negative controls (docs/validation.md); replayed batches from the trainer's own
      loader match the replay's accounting exactly
- [ ] `eos-margin` on real per-step stop logits (the archived evaluations keep only peaks; NOT VERIFIED)
- [ ] A trainer-side hook (outside stit) that logs `batch` events on live training, for training projects that
      cannot replay their loader
- [ ] Pieces per multi-character phone (needs the real tokenizer's segmentation; optional `tokenizers` extra)
- [ ] Energy method cross-check against a VAD on a labelled sample (the estimates are NOT VERIFIED against listening)
- [ ] Listening / ASR check of the proposed EOS corrections (export-worst clips on the data host)
- [ ] Threshold calibration notes per corpus type once more lines are measured
- [ ] Streaming manifest loader for very large manifests (today about 3 GB of RAM for 136k aligned lines)
- [ ] Future profiles (interface only today): ASR, streaming TTS, full duplex
- [ ] Publish to PyPI (owner decision)
- [ ] Real-speech calibration sets large enough for `calibrate-recognition` (>= 20 references per language)
- [ ] A speaker-similarity calibration cell per language before `speaker.preservation` can be used
- [ ] Silero VAD cross-check of the energy estimates of `stit.acoustic` on a labelled sample
- [ ] Prompt-leak calibration (real speech read after a prompt: false leak rate)
