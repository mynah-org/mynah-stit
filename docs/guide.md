# STIT guide: architecture, API/CLI reference, and adoption

STIT (Speech Training Integrity Toolkit) profiles a speech dataset before training, locks what it checked,
watches what a training loop actually consumes, and gates checkpoints on more than WER. It runs on CPU, is
read-only on your data, and its runtime needs only `numpy` + `soundfile` (`pyproject.toml`).

This guide is a map, not a replacement for the source: `docs/capabilities.md` is the capability matrix,
`docs/architecture.md` the design, `docs/failure-modes.md` the case history, `docs/methodology.md` the
four-layer order of use, and `docs/validation.md` the measured evidence. `stit COMMAND --help` and
`stit capabilities` are authoritative for flags and status at runtime.

## Pin vs HEAD — read this first

Two lineages exist today. **HEAD** here is `dbc3e51` plus `audiomeasures` (`b9ec772`), the research lineage.
**UPB pins `8b9631f`** ("Harden paired population bounds") on the other lineage. Every feature below is tagged:

- **[both]** — exists at the pin `8b9631f` and at HEAD (verified with `git show 8b9631f:src/stit/<file>`).
- **[HEAD only]** — exists at HEAD, not at the pin.
- **[pin only]** — exists at the pin, deleted at HEAD. A naive pin bump *removes* these.

The CLI command set is identical at the pin and at HEAD (same 39 subcommands; verified by diffing
`_sub(sub, ...)` names). What differs is Python modules and one statistics contract — see §5 before bumping.

Stability classes follow `docs/capabilities.md`: **Stable** (deterministic, may BLOCK), **Development-
calibrated** (works, thresholds from one project's data; HOLD/INVESTIGATE), **Experimental** (schema `/0`,
opt-in, may change), **Not calibrated** (runs, operating characteristics unknown; INFO), **Research** (shipped
for reproducibility of a study; no decision use). No data statistic in STIT predicts which checkpoint fails;
checkpoint decisions rest on free-running evaluations on independent items (docs/failure-modes.md §6–7).

## 1. Architecture map

### 1.1 Two separations STIT is built on

1. **Measurements vs contracts.** Objective measurements (what files/alignments/labels contain) never produce
   HOLD on their own; contracts (what one model's trainer needs) never re-measure. A model profile reuses the
   layer's measurement functions and adds only its rules.
2. **Runners are external.** STIT never runs a model, ASR, or a trainer's loader. Model-based evaluators are
   *runners* in `examples/runners/` (not installed with the package, own environment: torch/transformers/VERSA/
   onnxruntime/…). They write observation files (`stit.observation/0`, `stit.recognition/0`, `stit.asr/0`) that
   the packaged, pure modules then score, calibrate, and gate. If a runner is not installed, the packaged gates
   still run — recogniser-based rows become UNSUPPORTED/INCONCLUSIVE, never a silent pass.

### 1.2 Data flow

```
audio files ──► stit.audio (decode, 20 ms frames) ──► stit.acoustic / speech_bounds / prompt_quality
                      │                                      │  (pure numpy measures per clip)
manifest.jsonl ─► stit.manifest ─► stit.integrity ─────────┤
                      │        (exists, header, duration,   ▼
                      │         latents, alignment)   stit.scan (cached per-row records)
                      ▼                                      │
                 stit.profile / profiles/<model>             ▼
                      │                              observations (stit.observation/0, JSONL)
                      ▼                                      │
                 report (stit.report/1 JSON,                 ├─► stit.suite ─► stit.regress ─► gate verdict
                  header + sorted keys, verdict,             └─► stit.report (canonical JSON + text/md)
                  exit code)                                        ▲
external runner output (stit.recognition/0, stit.asr/0) ───────────┘
        recogniser/ASR transcripts ─► stit.recognition / stit.asrtext / stit.content ─► observations
        calibration cells (stit.calibration/0) ──► suite/regress lookups ──► USABLE or UNSUPPORTED
```

Core deps: `numpy>=1.21`, `soundfile>=0.10`, Python ≥3.9 (`pyproject.toml`). Everything else is stdlib.
Multiprocessing is stdlib (`--workers`); workers never change results (process-pool output keeps input order).

### 1.3 Module organisation (`src/stit/`)

| layer | modules | role |
|---|---|---|
| IO / schema | `manifest`, `cache`, `report`, `verdict`, `lock`, `telemetry` | JSONL loading, grouping, canonical JSON, exit codes |
| measurement | `audio`, `acoustic`, `speech_bounds`, `prompt_quality`, `integrity`, `latents`, `alignment`, `scan`, `genaudio` | per-file facts and energy estimates |
| labels | `phonemes`, `segmentation`, `phonetics`, `inventory`, `nuclei`, `tokenizer`, `atlas`, `coverage_loss`, `training_contract` | IPA inventories, segmentation contract, exposure |
| evaluation | `observation`, `calibration`, `suite`, `regress`, `paired`, `gross`, `content`, `ctc_tail`, `continuation` [HEAD only], `independence` [HEAD only], `contrast`, `recognition`, `asrtext`, `eos_margin`, `gate`, `recurrence`, `universe`, `partitions`, `supervision` | observations → calibration → suites → verdicts |
| profiles | `profiles/pocket_tts_phonemic`, `profiles/pocket_eos_fix`, `profiles/pocket_eos_positives` | one trainer's contract (Pocket TTS) as adapters |
| batch measure | `audiomeasures` [HEAD only] | one JSONL record per distinct audio content, combining the three measure sets above |
| pin-only | `identity`, `select`, `receipt` [pin only] | segment identity, row selection, dataset receipt (§5) |

Reports: every CLI report has a `header` (tool version, command, profile + version, result-affecting params,
sha256 of every input) and is written as canonical JSON (sorted keys, no wall-clock/cache fields), so two runs
over the same inputs are byte-identical. Exit codes: `0` PASS/WARNING, `1` FAIL/NOT_MEASURED, `2` HOLD,
`3` usage/input error (argparse's 2 is remapped). `--out` is always JSON; `--format text|json|md` only changes
stdout; `--quiet` prints nothing.

## 2. API + CLI reference

Verify any flag with `stit <command> --help` (`python -m stit.cli <command> --help` from a source checkout).
Top-level Python API [both]: `stit.profile_dataset`, `stit.validate`, `stit.compare`, `stit.gate`
(`src/stit/__init__.py`, `__all__`); everything else is imported from its module
(e.g. `from stit.audiomeasures import measure_file` [HEAD only]).

### 2.1 Dataset integrity / provenance [all both, except receipt pin only]

| CLI | Python | inputs → outputs | class / limits |
|---|---|---|---|
| `stit profile MANIFEST` | `stit.profile.run`, `stit.integrity.measure_rows/measure_row` | manifest JSONL (`path,duration,transcript` required; `words,start,latents_file,lang/corpus` optional) → `stit.report/1` JSON | Stable. Per row: exists, decodes, header/sr, declared-vs-real duration (tol 0.1 s / 1%), latents header, alignment facts, level/silence estimates. Cannot see wrong content or a loader that skips for another reason. |
| `stit validate --profile pocket_tts_phonemic` | `stit.profiles.get(...).validate`, `stit.validate(manifest, profile=...)` | manifest + optional `--valid` → report | Stable rules (alignment required; audio required even with latents; valid in audio mode; latents frames = duration×12.5 ±1.5) may BLOCK; EOS-target statistics are Development-calibrated (HOLD/WARNING). The only registered profile (`stit profiles`). |
| `stit lock MANIFEST... --assets none\|stat\|sha256 --out LOCK` / `stit verify LOCK` | `stit.lock.make/verify` | manifests (+ referenced files) → `stit.lock/1` JSON, no timestamps | Stable. `stat` catches missing/truncated/different-size, **not** a same-size rewrite; `sha256` reads every byte. Refuses overwrite without `--force`. |
| `stit compare A.json B.json` | `stit.compare.compare_profiles` | two profile reports → KS/PSI per measure/group | Stable, INVESTIGATE only. A shift is not a harm judgement. |
| `stit preflight MANIFEST [--valid] [--plan] [--readouts]` | `stit.preflight.run/speaker_overlap/readouts` | training manifest (+eval, plan JSON with `status`, readout spec) → report | Experimental. Hard integrity + speaker overlap + non-PASS plan FAIL the job; label/exposure/readout calibration state is reported (uncalibrated readout = INCONCLUSIVE_IN_ADVANCE, WARNING). |
| `stit receipt` — **no CLI** | `stit.receipt.make/write/check/same_build`, `file_record`, `implementation` **[pin only]** | builder inputs/config/seeds/outputs → `stit.dataset-receipt/1` | Experimental at the pin; **absent at HEAD**. Records and re-hashes; judges nothing. Two honest rebuilds compare equal only if no machine-specific paths leak into config/outputs. |
| `stit coverage-loss BEFORE AFTER` | `stit.coverage_loss.compare/run` | two manifests, labels + declared durations (audio only if durations missing and not `--manifest-only`) | Experimental. BLOCK: language/phone/contrast/segment lost, >50% unique hours lost. Unique hours = distinct `(path,start)` rows, never weighted. |

Manifest grouping flags (shared): `--lang-field/--corpus-field`, `--lang-regex/--corpus-regex` (group 1),
`--lang-map FROM=TO`, `--field-map path=audio,transcript=ipa`. Relative paths resolve against the manifest's
directory, never the cwd.

### 2.2 Audio QC [all both, except audiomeasures HEAD only]

One decode, three measure sets — they answer different questions, so do not interchange them:

| module / entry | measures (units) | definition in one line | class |
|---|---|---|---|
| `stit.audio.analyze/info/read_window/frame_db/speech_mask/silence_profile/level_stats` [both] | `peak_dbfs, rms_dbfs` (dBFS), `clip_rate` (share ≥0.999), `lead_sil_est, trail_sil_est, internal_pause_sec_est, speech_share_est` (s/share) | 20 ms frames; "speech" = within 35 dB of the window's loudest frame. The parity substrate of `profile`/`validate`. | Stable as a *measurement*; boundaries are energy estimates (Not calibrated as ground truth). |
| `stit.acoustic.measure(x,sr,cfg=None)` [both] | `duration_s, peak/rms_dbfs, clip_frac, active_s_est, speech_share_est, lead/trail_s_est, speech_end_s_est, max_internal_pause_s_est, internal_silence_s_est, active_level_dbfs, noise_floor_dbfs_est, snr_db_est` (dB), `silent` | Active = within 35 dB of loudest **and** above −55 dBFS absolute. Used by `scan` and `genaudio`. `stit.acoustic.read(path)` decodes to mono channel-mean. | Experimental (`acoustic` v1). SNR is an estimate: noise above the floor counts as speech. |
| `stit.speech_bounds.measure/measure_file` [both] | `total_s, speech_start/end_s_est, effective_speech_s_est, lead/trail_s_est, speech_found, peak_dbfs_p99, noise_floor_dbfs_p10` | Level-independent: thresholds from the clip's own percentiles (99th/10th), so a quiet complete clip is not "all silence". `measure_hybrid` additionally takes a recogniser content span. | Experimental (`stit.speech_bounds/0`). Validate against recogniser/alignment ends before deciding. |
| `stit.prompt_quality.measure`, `prompt_level()`, `screen()` [both] | `peak/rms_dbfs, clip_frac, active_rel_s_est` (gain-invariant, 35 dB rel.), `active_abs_s_est` (>−50 dBFS, gain-dependent), `silence_ratio_est, dyn_range_db` (p95−p10, crude SNR proxy), `window_s, source_s` | Default window = first 5 s (Pocket clone prompt). Standalone extractor reads **channel 0**; `audiomeasures` feeds the channel mean — numbers differ on stereo. | Experimental. No rejection threshold on purpose: `screen` only flags values unusual *for a caller-supplied reference set*. |
| `stit scan MANIFEST --out-dir DIR` [both] | per-row `stit.acoustic` measures + flags (`silent, near_silent, quiet, low_snr, clipped, low_speech_share, long_lead/trail, long_internal_pause`) | Cached/resumable: `records.jsonl` (one `stit.scan/0` record/row, keyed by path/size/mtime/window/evaluator), `progress.json`, `summary.json` (`--summary-only` rebuilds it). Repeated manifest rows measured once. | Experimental, INFO triage; never drops a row. |
| `python -m stit.audiomeasures FILE... [--out OUT.jsonl] [--workers N]` **[HEAD only]** | one record/distinct content: `{schema:"stit.audiomeasures/0", audio_sha256, path, paths[], status, reason, samplerate, channels, frames, evaluators{acoustic,speech_bounds,prompt_quality}, measures{...\|null}}` | Hashes first, measures each distinct byte-content once (duplicates become `paths` refs), one decode feeding all three sets above. Per-file failures are `status:"ERROR"` records (missing file → `audio_sha256:null`), batch continues, exit 0. Deterministic bytes, no timestamps. | Experimental (`/0`). Raw measures only — no flags/thresholds; policy is the caller's. **Not in `stit.cli` and not in the capability registry at HEAD** (registration deferred in the module docstring): `stit audiomeasures` is an invalid choice (exit 3); use the module entry point. |

### 2.3 Silences, duration, speaking rate, pauses, prosody-adjacent

There is **no speaking-rate or prosody module** (absent at both the pin and HEAD). What exists, honestly:

- **Duration/silence/pause estimates**: `stit.audio.silence_profile` (pause = gap ≥0.3 s between energy islands;
  `internal_pauses_est, max_internal_pause_est, internal_pause_sec_est`), `stit.acoustic`
  (`max_internal_pause_s_est, internal_silence_s_est, speech_share_est`), `stit.speech_bounds` (lead/trail only,
  internal pauses included in `effective_speech_s_est`), `profile` (`internal_pause_gt_1s_share`, INFO only —
  pauses inside speech are legitimate). All `_est`: noise above the floor under-estimates silence; quiet word
  endings can count as silence.
- **Rate-adjacent**: `stit.genaudio` numeric `sec_per_phone = active_s_est / nphones(ipa)` (seconds/phone, from
  the requested IPA base-character count) and flags `premature_end` (<0.045 s/phone), `overlong` (>0.22 s/phone).
  This is a generation-timing triage flag, not a speaking-rate measurement of real speech.
- **Prosody**: nothing packaged. F0 appears only as descriptive runner output (`mcd_f0` in
  `examples/runners/direct_runner.py` [both], VERSA runner [both]; `stit.calibration.ALIGNED_MEASURES =
  ("mcd","f0_corr","f0_rmse")` [both] exist so a pair cell *can* be formed). Treat any F0 number as Research.

Digital-silence trap (observed in §3): on exact zeros, `acoustic` reports `noise_floor_dbfs_est=-200.0` and a
meaningless `snr_db_est≈186`; `prompt_quality` relative activity reports the whole silent window active
(`active_rel_s_est = window`, `silence_ratio_est=0`) because every frame ties the loudest. Always read the
absolute/`silent`/`speech_found` fields alongside relative ones.

### 2.4 EOS / stopping [both, except continuation HEAD only]

| entry | inputs → outputs | class / limits |
|---|---|---|
| `stit eos-fix MANIFEST` / `stit.profiles.pocket_eos_fix.decide/propose` | manifest → proposal JSON (`rows{path:{modify,reason,est,new_end,old_end,shift,word,...}}`); never edits a manifest, refuses `--out` = manifest | Development-calibrated (v2: 50 dB, +0.25 s safety, ≥0.2 s shift, removed span ≥30 dB below last word's peak). Proposes where energy says speech stopped earlier. **Not a model repair**: a matched +1000-step run on corrected targets did not reduce the free-running cap rate (failure-modes §6). Listen + ASR-check before applying with your own tool. |
| `stit eos-positives BATCHES.jsonl` / `profiles.pocket_eos_positives.row_status/parse_batch` | `{frames,cropped,lang,T}` batches (or telemetry `batch` events) → per-row `positive/missing_positive/cropped_no_positive/cropped_positive/empty` | Stable (upstream rule read in code). `cropped_positive` FAILs; missing positives on longest/tied rows are HOLD. Says nothing about effect size on a model. |
| `stit eos-margin ITEMS.jsonl` / `stit.eos_margin.analyze/item_facts` | `{key,lang,logits,speech_end,capped}` per attempted item → `end_margin`, `first_cross_rel`, censoring (`stopped` peaks are lower bounds; `capped` maxima are full) | Not calibrated as a predictor (registry: research). `speech_end` must be *verified* (two agreeing estimates) — never pass a single energy estimate as verified; unverified/no-logit items stay in counts. |
| `stit.ctc_tail.verify/verify_ipa/observe/edit_scan` | caller-supplied CTC frame log-posteriors `logp[T×V]` + blank id + expected phones/IPA → `P(complete)`, missing-phone mass, margins, `fit` (GOP-like per-frame score) | Development-calibrated module (one read-speech confirmation). ABSTAINED on empty/unemittable/too-short/poor-`fit`. No LM, so a recogniser cannot hallucinate a cut ending back — but single-phone deletions sit at the noise floor. Python-only; no CLI. |
| `stit.gross` (`state/report/compare/decide`, `DEFINITION` v1) | per-item `{cer,wer,audio,evaluator,...}` rows → gross rate (CER ≥0.5, frozen+hashed definition) beside unconditional CER/WER | Development-calibrated pooled; per-language rows Not calibrated (hi/rw/am and n<20 "not established"). ASR-based: a gross row is INVESTIGATE, not a confirmed acoustic failure. Python-only. |
| `stit.continuation.classify/content_end/repeat_error/summarise` **[HEAD only]** | expected phones + recogniser phones (±times) + duration/speech-end → `stit.continuation/0` class (`COMPLETE, COMPLETE_PLUS_SILENCE, REPEATED_VOWEL, REPEATED_SPEECH, EXTRA_CONTENT, INCOMPLETE_CONTENT, ABSTAINED`) | Experimental. Distinguishes "stopped late on silence" from "kept talking" — a cap rate cannot. Validate per recogniser/language on real recordings with constructed tails before gating. No CLI; registered in capabilities at HEAD. |
| `stit profiles` | lists the one registered profile, `pocket_tts_phonemic` v3, with R1–R3 + target/cut/latents/EOS-positive rules | Stable. |

### 2.5 Alignment / ASR / IPA / phonetics [both, except identity pin only, independence HEAD only]

| area | CLI / Python | inputs → outputs | class / limits |
|---|---|---|---|
| Word alignment | `stit.alignment.check_words/is_spoken/last_spoken_end` | `words[{word,start,end}]` + duration → inside/monotonic/order facts, last spoken end, late-end bias (in profile) | Stable facts; bias vs energy end is an estimate. |
| Segmentation contract | `stit.segmentation.segment_word/segment_text/segments/apply/marks/recogniser_blind_marks` (`stit.ipa-seg/1`) | IPA string → phone segments under declared equivalences (`ascii_g, ignore_length/tone/stress, untie`) | Experimental contract, but it is *the* counting contract: phoneme/coverage/token numbers are only comparable under a stated segmentation. |
| Segmenter check | `stit segmenter-check --segmenter pkg.mod:fn\|--segmenter-cmd CMD --atlas/--manifest` / `stit.segcheck.check/refuses/contract_diff` | segmenter + inventory/atlas → FAIL when two labelled phones collapse to one segment, marks/tokens lost | Experimental. |
| Phone recognition | `stit observe-recognition` / `stit.recognition.observe/compare/make/load`, `unemittable/emission_cells`, `stit align-phones`, `stit calibrate-recognition`, `stit rescore-recognition` (`stit.rescore.rescore`) | generation manifest + `stit.recognition/0` records → window match, first-phone, extra material, PER, prompt leak, expected-vs-observed alignment with times; calibration cells per language | Experimental. Phones the recogniser cannot emit → UNSUPPORTED cells, never silently dropped. `calibrate*` writes cells from **real** recordings; no registry ships in the repo. |
| Orthographic ASR | `stit observe-asr/calibrate-asr/asr-cascade/asr-consistency` / `stit.asrtext.observe/wer_cer/calibrate/consistency/cascade_compare` (`stit.asr/0`) | generation manifest + `stit.asr/0` → WER/CER, `asr_gross`, empty, inserted head, prompt leak, tail missing/repeat | Experimental, calibrated only where a `calibrate-asr` cell exists for that language (else UNSUPPORTED). Text measures are never phone observations. Normaliser is `stit.content.norm` (text_content v1). |
| Text content | `stit observe-text/selftest-text` / `stit.content.observe/tail/tail_error_rate/prefix_truncation/tail_repeat`, `stit.selftest.run/to_cell` | ASR rows `{item,system,lang,condition,ref,hyp,failed?}` → `stit.observation/0`; selftest fault-injects clean rows → calibration cells | `tail_error_rate` Development-calibrated (one matched confirmation); boolean `tail` is Research/deprecated as decision logic. A recogniser may hallucinate a cut ending back — text self-tests do not cover that. |
| Phonetic round-trip | `stit.phonetics.segment/align/error_rates/feature_counts/calibrate/compare/representable` | expected IPA + recognised phones → per-feature recall/J cells (`USABLE/UNRELIABLE/NOT_MEASURED`) | Research skeleton, no model. Feature predicates moved here at HEAD (`_is_consonant`); public names unchanged [both]. |
| Contrast cues | `stit contrast-validate` / `stit.contrast.validate/compare/gated_compare` (`auc,youden,bacc,bootstrap_auc,shuffled,sign_test`) | token rows `{cls,value,word,corpus\|speaker_group,context}` → word-bootstrap AUC, permutation null, unseen-word/speaker transfer → cells | Research/Experimental. A cue validated on real speech is not thereby valid on generated speech. Segmenter-blind pairs and held-out-selected configs are rejected by construction. |
| Segment identity | `stit.identity.account/evidence/calibrate/judge/joint/claim` **[pin only]** | external-runner token rows `{target,speaker,op,decoded,posterior,floor,marked}` → correct/substituted/deleted accounting; one-vs-rest log-odds evidence; joint "base identity AND modifier" reading | Experimental at the pin; **absent at HEAD**. No-evidence tokens (deleted/below floor) are never positive; pair-probe separation alone is not identity; unvalidated rule → INCONCLUSIVE. |
| Nuclei / inventory | `stit.nuclei.word_nuclei/...`, `stit inventory`, `stit.phonemes.report`, `stit.atlas` | IPA manifest (+ curated reference/PHOIBLE CSV you supply, nothing bundled; tokenizer.json for byte-fallback check) | Experimental (inventory/atlas) / Stable (phoneme counts). Label counts are exposure the model was *told*, not acoustic evidence. |
| Independence | `stit.independence.relation/check/usable/findings` **[HEAD only]** | evaluator identity + system's training-signal identities (`name, weights_sha256, derived_from`) → `CIRCULAR/RELATED/UNKNOWN/INDEPENDENT` | Experimental at HEAD; absent at the pin. CIRCULAR → UNSUPPORTED for decisions; UNKNOWN is never read as independent. INDEPENDENT is necessary, not sufficient (still needs calibration cells). |

### 2.6 Speaker similarity — honest status

There is **no packaged speaker evaluator** [both]. What exists:

- Research **runners** (not installed, own env): `examples/runners/direct_runner.py` (RawNet3 embeddings) and
  `examples/runners/versa_runner.py` (VERSA `speaker`), both emitting measure **`spk_similarity`** (cosine,
  −1..1) as `stit.observation/0` records. `docs/capabilities.md` states speaker-similarity cells were validated
  only for narrow English real-speech scopes; others rejected or not tested. Class: **Research**.
- Packaged calibration helper [both]: `stit.calibration.pair_cell(evaluator, measure, same, different, ...)`
  builds a real-speech same/different-speaker cell (AUC + equal-error threshold) for *any* similarity measure name.
- **Name mismatch (verified):** the default regression gate `speaker.preservation` in `stit.regress.default_spec()`
  expects measure **`speaker_sim`**, dimension `speaker_similarity`, `fail_if < 0.5`, `needs=["real_speech"]`.
  No code renames `spk_similarity` → `speaker_sim`. Feeding runner observations straight into `regress` therefore
  yields NOT_MEASURED for that gate until your adapter renames the measure (and your threshold is your pair cell's
  EER, not the hardcoded 0.5). Tests use `speaker_sim` with synthetic observations; runner tests use
  `spk_similarity` with `pair_cell` — the two halves were never wired together in the package.

### 2.7 Paired statistics, suite / regress / report / export

| entry | inputs → outputs | class / limits |
|---|---|---|
| `stit.paired.compare(pairs, kind, margin, alpha, min_units, min_items, interval="t"\|"boot"\|robust, ...)` [both, **contract differs** — §5] | `[(unit, cand, base)]` (None = abstained) → sign test, t/bootstrap interval on per-unit means, rule-of-three bound, verdict vs margin | Experimental core, **Not calibrated** on real checkpoint pairs (6–8% false FAIL at margin vs 2.5% nominal). Suite rows surface it as NOT_CALIBRATED with `would_be`; only `confirmatory:true` + `calibrated_by` restores a deciding verdict. |
| `stit suite SUITE.json --candidate OBS [--baseline OBS] [--attempted]` / `stit.suite.evaluate/run_test/run_content` | declarative `stit.suite/0` + observations JSONL → per-row PASS/WARN/FAIL/INCONCLUSIVE/UNSUPPORTED, identity-mismatch and missing-measurement rows BLOCK, tolerance rows never block | Experimental (`/0`). A suite is only as calibrated as its registry; no registry ships. |
| `stit regress GEN.jsonl --candidate-system C [--baseline-system B] [--recognition/--asr/--registry/--observations/--adaptation backbone\|table\|none ...]` / `stit.regress.run/default_spec` | generation manifest (`stit.generation/0`, built by `stit.genaudio.load/observe`) + optional runner outputs → sections `integrity/preconditions/generation/content/content_asr/speaker/preservation/...` | Experimental. Integrity rows BLOCK; recogniser rows without a validated cell are UNSUPPORTED/INCONCLUSIVE. `--adaptation backbone` requires *every* dimension measured (per-language content preservation, contrast preservation incl. `--acquired` twin confusion, completeness, prompt leakage, speaker similarity, EOS calibration on the ≤16-phone short stratum) else INCONCLUSIVE; undecided dimensions split into `low_power` (items needed) vs `possible_effect`. |
| `stit gate --spec SPEC --candidate M.json [--baseline B.json] [--level light\|full] [--ema-decay/--ema-steps]` / `stit.gate.evaluate` | metric JSONs over dotted paths → absolute + baseline-relative verdicts; missing required metric = NOT_MEASURED (blocks) | Stable. Thresholds are the caller's; the spec examples are one project's. EMA warning when parent share `decay^steps > 0.5` (`stit ema-inertia`, `stit.recurrence.ema_parent_weight`). |
| `stit gate --overlap RUN... [--attempted] [--suite-min-failed K --suite-out]` / `stit.recurrence.overlap/hard_case_suite/mcnemar_exact`, `stit.universe`, `stit.partitions` | per-item `{item: failed}` files, attempted list, partition files → Jaccard + hypergeometric recurrence p, exact McNemar on discordant pairs, recurring hard-case suite (`stit.hard_cases/1`); universe = rates over attempted items (missing = failed, or unknown with bounds); partitions = shared normalised text/clip is FAIL | Stable accounting. Without `--attempted` an overlap comparison always warns — items missing from every run are invisible. |
| `stit supervision STAGES.jsonl`, `stit telemetry FILE.jsonl` (`stit.telemetry.event/roc_auc/pr_auc/recall_at/read/summarize`, `stit.supervision.funnel`) | caller-reported stage records / `stit.telemetry/1` events → funnel nominal→sampled→cut→tokenized→loss_masked→effective per lang/corpus/length | Stable. A group that disappears is FAIL; share moves are WARNING/HOLD. Stage records are trusted as given — STIT cannot verify your hook told the truth. |
| `stit export-worst MANIFEST --out-dir DIR [--n] [--proposal] [--clips]` / `stit.export.export_worst` | Pocket-profile rebuild → `worst.json`: worst N rows per check (`trail_kept, late_end_bias, eos_fix_shift`) and language with listening `window [t0,t1]`, path, line, reason; optional mono WAV clips under `clips/` | Stable, INFO (aid for people). Refuses an out-dir that already holds an export. Clips are copies of dataset audio: data host only, never commit. |
| `stit.report.dumps/write_json/render/header` | report dict → canonical JSON (source of truth), text/md stdout, `stit.report/1` header | Stable. Volatile fields (`seconds`, `cache`) excluded from `--out` JSON. |

Discovery first: `stit capabilities [--format json] [--kind command|module|runner|schema|suite|case]
[--status ...] [--search WORD]` lists every entry above with status/inputs/outputs/deps/calibration — including,
at HEAD, `stit.continuation` and the ZIPA/Allophant runners, and at the pin, `stit.identity/select/receipt`.
Use it before writing a new check; turn every new defect into a regression/calibration case (docs/cases.md).

## 3. Verified quickstart (synthetic audio, this machine)

Verified 2026-12-15 on the dev machine: Python 3.10.0, numpy 2.2.6, soundfile 0.13.1, HEAD (`b9ec772` tree),
`PYTHONPATH=src`. Only commands/outputs below were actually run; values are quoted as observed (rounded here
for display where noted).

Generate four 3 s mono WAVs at 16 kHz — sine burst (0.5 s lead, tone 0.5–2.0 s, 1.0 s trail), clipped,
digital silence, quiet (amp 0.003) — plus a 3-row manifest:

```python
import numpy as np, soundfile as sf, json
from pathlib import Path
root = Path("/tmp/stit-guide-demo"); root.mkdir(parents=True, exist_ok=True); sr = 16000
t = np.arange(int(3.0 * sr)) / sr
m = (t >= 0.5) & (t < 2.0)
burst = np.zeros_like(t); burst[m] = 0.3 * np.sin(2 * np.pi * 220 * t[m])
sf.write(str(root / "burst.wav"), burst.astype(np.float32), sr)
clipped = np.clip(1.5 * np.sin(2 * np.pi * 220 * t), -1, 1); clipped[(t < 0.2) | (t > 2.5)] = 0
sf.write(str(root / "clipped.wav"), clipped.astype(np.float32), sr)
sf.write(str(root / "silence.wav"), np.zeros_like(t).astype(np.float32), sr)
quiet = np.zeros_like(t); quiet[m] = 0.003 * np.sin(2 * np.pi * 220 * t[m])
sf.write(str(root / "quiet.wav"), quiet.astype(np.float32), sr)
rows = [
  {"path": "burst.wav", "duration": 3.0, "transcript": "pa", "lang": "xx",
   "words": [{"word": "pa", "start": 0.5, "end": 2.0}]},
  {"path": "clipped.wav", "duration": 3.0, "transcript": "pa", "lang": "xx",
   "words": [{"word": "pa", "start": 0.2, "end": 2.5}]},
  {"path": "silence.wav", "duration": 3.0, "transcript": "pa", "lang": "xx",
   "words": [{"word": "pa", "start": 0.5, "end": 2.0}]},
]
(root / "train.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n")
```

Batch measures [HEAD only] — note the real entry point is the module, not a `stit` subcommand:

```bash
$ PYTHONPATH=src python3 -m stit.cli audiomeasures burst.wav   # verified: exit 3, "invalid choice: 'audiomeasures'"
$ PYTHONPATH=src python3 -m stit.audiomeasures /tmp/stit-guide-demo/burst.wav \
    /tmp/stit-guide-demo/clipped.wav /tmp/stit-guide-demo/silence.wav \
    /tmp/stit-guide-demo/quiet.wav --out /tmp/stit-guide-demo/measures.jsonl ; echo exit:$?
exit:0
```

Observed records (one per distinct content; `measures.acoustic / speech_bounds / prompt_quality`):

| file | acoustic (selected) | speech_bounds | prompt_quality (selected) |
|---|---|---|---|
| burst | `lead_s_est=0.5, trail_s_est=1.0, active_s_est=1.5, peak_dbfs=-10.46, clip_frac=0.0, silent=False` | `speech_found=True, start=0.5, end=2.0, effective=1.5` | `active_rel=active_abs=1.5, silence_ratio_est=0.5` |
| clipped | `lead=0.2, trail=0.5, clip_frac=0.412083, peak_dbfs=0.0` | `start=0.2, end=2.5` | `clip_frac=0.412083` |
| silence | `silent=True, active_level_dbfs=null, snr_db_est=null, peak_dbfs=-200.0` | `speech_found=False, start/end=null, lead=trail=3.0` | `active_rel_s_est=3.0, silence_ratio_est=0.0` ← relative-only trap, see §2.3 |
| quiet | `active_level_dbfs=-53.46` (just above the −55 absolute floor) | `speech_found=True, start=0.5, end=2.0` (level-independent, as designed) | `active_abs_s_est=0.0` (below −50 dBFS), `active_rel_s_est=1.5` |

Deduplication and per-file failure behaved as documented: `burst.wav` + a byte-copy produced **one** record with
`paths=[burst.wav, burst-copy.wav]`; a missing file produced a second record `status="ERROR"`,
`audio_sha256=null`, `reason="FileNotFoundError: ..."`, measures all null — and the CLI still exited 0.
On digital silence segments `acoustic.noise_floor_dbfs_est=-200.0` and `snr_db_est≈186.5` (burst) are
EPS-floor artefacts, not measurements — another reason to read `silent` first.

Python API (also run, `MEASURED 0.5 True` for burst lead + `speech_found`):

```python
from stit.audiomeasures import measure_file
from stit import acoustic, speech_bounds
rec = measure_file("/tmp/stit-guide-demo/burst.wav")   # status, evaluators{...}, measures{...}
```

Scan a manifest (no model needed) and profile it:

```bash
$ PYTHONPATH=src python3 -m stit.cli scan /tmp/stit-guide-demo/train.jsonl --out-dir /tmp/stit-guide-demo/scanout
scan: 3 rows, 0 already done, 3 to measure, 1 workers
stit scan : /tmp/stit-guide-demo/train.jsonl
  lang  rows  errors  hours  active_p50  snr_p50  near_silent  clipped  low_snr
  xx    3     0       0.0    -7.505      192.495  1            1        0
VERDICT: INFO                      # exit 0; silent row counted near_silent, clipped row counted clipped

$ PYTHONPATH=src python3 -m stit.cli profile /tmp/stit-guide-demo/train.jsonl --out /tmp/stit-guide-demo/profile.json
  xx    3     0.003  3.0      0.2           0.5            0.0           -16.48   0.333
  [WARNING] group xx: 33.3% of rows clip (> 0.1% of samples at full scale)
VERDICT: WARNING                   # exit 0

$ PYTHONPATH=src python3 -m stit.cli capabilities --search audiomeasures
0 entries (use --format json for every field)
VERDICT: PASS                      # HEAD truth: audiomeasures is in neither cli nor the registry yet
```

`scanout/` holds `records.jsonl` (3 `stit.scan/0` records), `progress.json`, `summary.json`, `scan_meta.json`;
re-running `scan` into the same `--out-dir` resumes (already-done rows are skipped). The repo's own synthetic
demo (`python examples/make_synthetic.py demo`, sine-tone "speech" with planted failures) exercises
`profile/validate/lock/eos-fix/export-worst` end to end — see README Quickstart.

## 4. Install, dependencies, tests, troubleshooting

**Install** [both]: not on PyPI. Python ≥3.9.

```bash
pip install "git+https://github.com/mynah-org/mynah-stit@main"   # runtime: numpy + soundfile only
pip install -e ".[dev]"        # from a clone: test extra (pytest) + ruff + build
```

Pin a commit for reproducible work (§5): `pip install "git+https://github.com/mynah-org/mynah-stit@<full-sha>"`.
Version stays `0.1.0` until the next tagged release; `main`/HEAD carries unreleased additions (CHANGELOG.md).
Entry point: `stit = stit.cli:main` (`pyproject.toml`); `python -m stit.cli` is equivalent. `audiomeasures`
[HEAD only] has **no** console script — module invocation only (§2.2).

**Tests** [both]: `pyproject.toml` sets `testpaths=["tests"]`, so `python -m pytest -q` collects the whole
suite (29 test files; on this machine `pytest --collect-only -q` collected **526 tests** — collected, not run,
for this guide). Synthetic fixtures only (sine islands in silence in a temp dir; `tests/conftest.py`).
Known pin: on Python exactly 3.10.0, pytest is capped `<8.4` (8.4+ crashes there). Runner tests
(`tests/test_*_runner.py`) exercise the `examples/runners/` code paths with fake/stub backends — they do not
download models.

**Troubleshooting**

- `ModuleNotFoundError: soundfile` (or numpy): you installed without deps or into the wrong venv.
  `pip install -e .` pulls both; runners additionally need *their own* env (torch etc.) — never add those to
  the package env.
- `stit: command not found` from a clone: either `pip install -e .` (creates the `stit` script) or run
  `PYTHONPATH=src python3 -m stit.cli ...`. `python3 -m stit.audiomeasures` likewise needs the package
  installed or `PYTHONPATH=src`.
- `invalid choice: 'audiomeasures'`: expected at HEAD (§2.2) and at the pin (module absent). Use
  `python -m stit.audiomeasures`.
- Exit 3 on a valid-looking command: usage/input error (argparse errors are remapped 2→3 so 2 stays HOLD).
  Read stderr; `stit <command> --help` lists every flag. `capabilities --search <word>` returning 0 for a
  module you imported directly means it is not registered (audiomeasures at HEAD).
- Stereo files give different `prompt_quality` numbers via the feature extractor (channel 0) vs
  `audiomeasures`/`acoustic.read` (channel mean). State which path produced your numbers.

## 5. Pin compatibility (`8b9631f` ↔ HEAD)

Verified by `git show 8b9631f:src/stit/<file>` existence + top-level symbol diff for every module in §2,
plus `git diff 8b9631f..HEAD`.

| feature | at pin `8b9631f` | at HEAD | note |
|---|---|---|---|
| All 39 `stit` CLI commands (§2 tables) | yes | yes | Identical subcommand names (verified by diffing `_sub(sub, ...)` in `cli.py`). |
| `stit.audiomeasures` (`measure_file(s)`, `python -m stit.audiomeasures`) | **no** | yes | HEAD only; also unregistered in CLI/capabilities at HEAD. |
| `stit.continuation` (+`stit.continuation/0`) | no | yes | HEAD only, registered in capabilities at HEAD. |
| `stit.independence` | no | yes | HEAD only. |
| `examples/runners/zipa_onnx_runner.py`, `allophant_runner.py` | no | yes | HEAD only (Research runners; own deps). |
| `stit.identity` (+`stit.identity/0`, 3 cases) | yes | **no** | Pin only — deleted at HEAD with its tests. |
| `stit.select` (+`stit.selection/0`) | yes | **no** | Pin only: `greedy/random_matched/describe/curves`, profiles `breadth/depth/balanced/rare_floor/retention`. |
| `stit.receipt` (+`stit.dataset-receipt/1`) | yes | **no** | Pin only: `make/write/check/same_build`. |
| `stit.paired.compare` | **v3** | **pre-v3** | Both have the module; the contract differs (below). |
| `stit.phonetics` public API | yes | yes | HEAD adds private `_is_consonant` only. |
| Everything else in §1–2 (`audio, acoustic, speech_bounds, prompt_quality, scan, eos_*, ctc_tail, gross, content, recognition, asrtext, segmentation, segcheck, contrast, calibration, suite, regress, report, export, lock, integrity, preflight, profiles/*`) | yes | yes | Same public symbols (top-level diff clean). |

**Paired v3 (pin) vs HEAD — the one behavioural break.** At the pin, `paired.compare(..., missing="excess"|
"attempted", value_range=None)` returns `paired_version=3`, `attempted_population_upper`, `attempted_units`,
and (for unchanged binary units) counts `items_changed_inside_unchanged_units`; its rule-of-three bound is
`3 / n_units` (independent units, corrected 2026-12-13). At HEAD those kwargs/fields are gone and the bound is
`3 / items`. Suite specs at the pin may set `compare.missing:"attempted"` (+`value_range` for numeric);
at HEAD `suite._compare` no longer forwards it and the attempted-population bound is not computed. `regress.power`
likewise words the bound as items at HEAD, units at the pin.

**Migration path (no silent bumps).** Consumers pin a full commit (UPB: `8b9631f`). To move: (1) decide which
lineage's extras you actually import — `identity/select/receipt` consumers *cannot* cross to HEAD without
vendoring or upstreaming those modules; (2) diff your pinned imports against the target tree
(`git show <rev>:src/stit/<mod>.py`); (3) re-derive any paired/suite verdicts (bounds change meaning);
(4) record the new pin + reason in your own ledger/receipt, and re-run your calibration cells/evaluator
identities — a cell is only valid for the evaluator identity + codebase that produced it. A shared git commit
alone proves nothing about a worker: record deployed-file SHA-256 + environment fingerprint per machine.

**What breaks if you bump naively pin→HEAD:** `import stit.identity/select/receipt` → `ModuleNotFoundError`;
suite specs using `compare.missing/value_range` silently lose their attempted-population bound; unchanged-unit
paired bounds shrink k-fold when units repeat items (3/items vs 3/units) — i.e. PASSes can appear from the
bump alone. The reverse bump (HEAD→pin) loses `audiomeasures/continuation/independence` and the two new
runners, and gains paired v3 semantics your HEAD-era reports did not have. Reports remain readable either way:
`stit.report/1` headers record tool version + params + input hashes, so a verdict change is attributable.

## 6. Integrating STIT into another TTS/ASR/speech project

**Minimal adoption path** (each step is model-agnostic; stop when your question is answered):

1. **Install pinned** (§4) into your project env; keep model runtimes in runner envs, never in the STIT env.
2. **Measure a folder/manifest.** No manifest yet? `python -m stit.audiomeasures <files...>` [HEAD only]
   gives per-content JSONL QC with evaluator identities attached. Have a manifest? `stit profile` (integrity +
   levels + silence/alignment) → fix every FAIL → `stit lock --assets sha256` the result.
3. **Consume the JSON, not stdout.** `--out` files are canonical/versioned (`stit.report/1`, `stit.scan/0`,
   `stit.audiomeasures/0`, `stit.observation/0`); stdout text/md is for humans. Key your records by
   `audio_sha256` (audiomeasures/scan already provide it) so pack builders, dedup, and contracts join on content.
4. **Calibration before gates.** Any recogniser/ASR/probe-based row needs a registry cell from *your* real
   recordings first (`calibrate-recognition`, `calibrate-asr`, `selftest-text`, `contrast-validate`,
   `calibration.pair_cell`). No cell → UNSUPPORTED/INCONCLUSIVE by design; that is the system working, not a
   bug. Keep fit/calibration/final partitions disjoint (`stit partitions`) and the attempted-item universe
   explicit (`stit universe`) so denominators cannot quietly shrink.
5. **Gate last, on free-running outputs**, with matched items/seeds (`stit gate`, `stit regress`,
   `gate --overlap`). STIT supplies bookkeeping + triage; thresholds and the decision are yours.

**Listening-pack contract boundary.** STIT measures and ranks; it does not assemble HTML/ZIP packs. Packaged:
`stit export-worst` writes `worst.json` (+ optional WAV clips *on the data host*) with, per item: check name,
`path`, manifest `line`, `lang`, `value`, human-readable `reason`, and listening `window [t0,t1]` seconds.
A pack builder (consumer-side) should embed, per clip, at minimum:

```json
{"item": "<manifest line or key>", "audio_sha256": "<sha256 of file bytes>",
 "clip": {"path": "<pack-relative clip>", "window_s": [t0, t1], "source_path": "<dataset path>", "utt_offset_s": 0.0},
 "text": "<requested text>", "ipa": "<effective IPA or null>", "lang": "xx",
 "measures": {"acoustic": {"peak_dbfs": -10.46, "clip_frac": 0.0, "lead_s_est": 0.5, "trail_s_est": 1.0},
              "speech_bounds": {"speech_start_s_est": 0.5, "speech_end_s_est": 2.0, "speech_found": true},
              "prompt_quality": {"active_rel_s_est": 1.5, "active_abs_s_est": 1.5}},
 "evaluators": {"acoustic": {"name": "acoustic", "version": "1", "config_sha256": "…"}},
 "check": {"name": "trail_kept", "value": 0.0, "reason": "…"}, "stit_pin": "<full commit>"}
```

Rules for the builder: no level normalisation that hides defects (ship the original clip or say plainly where
gain was applied); near-inaudible references and broken clips go in a separate diagnostic panel, never the
demonstrative pack; verify file integrity (hashes/sizes) before delivery; corpus audio is never redistributed
as public voice prompts. The measures/evaluators block above is exactly the `audiomeasures` record shape
[HEAD only] — on the pin lineage, build it from `stit.acoustic.measure` + `stit.speech_bounds.measure` +
`stit.prompt_quality.measure` per file instead.
