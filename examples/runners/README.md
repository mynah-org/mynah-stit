# VERSA and direct runners (research prototypes, optional)

`versa_runner.py` scores a STIT items file with [VERSA](https://github.com/wavlab-speech/versa) and writes
`stit.observation/0` lines (see `docs/research/evaluation-slice.md`, "External evaluators: runners"). It is an
example, not a STIT dependency: STIT itself never imports VERSA, torch or a model. The runner uses only the Python
standard library and calls VERSA's scorer as a subprocess in VERSA's own environment.

## What it does

    items.jsonl --> plan (one VERSA invocation per input role) --> pred.scp / gt.scp / text
                --> python -m versa.bin.scorer --> per-utterance JSONL (key, values, _versa_completion)
                --> stit.observation/0, one line per item and measure

- **Whitelist.** Only the metrics in `ROLES` run, and each config entry must carry licence notes for code and for
  weights, kept separate. Anything else is a usage error.
- **Input checks first.** Every audio file an evaluator would read (the item's audio and the metric's reference)
  is decoded and checked before VERSA runs (`audio_problems`, numpy only; VERSA itself scores a 0.05 s tone):

  | Check | Default limit | Verdict |
  |---|---|---|
  | file cannot be decoded | - | ERROR |
  | sample rate outside 4-192 kHz | - | ERROR |
  | NaN / inf samples | any | ERROR |
  | empty | 0 samples | ABSTAINED |
  | too short | < 0.3 s | ABSTAINED |
  | silent | peak < -50 dBFS | ABSTAINED |
  | DC offset | mean beyond +-0.05 | ABSTAINED |
  | clipping | > 1 % of samples at or above 0.999 | ABSTAINED |
  | too little active signal | energy span (frames within 35 dB of the loudest 20 ms frame, as `stit.faults.speech_span`) < 0.3 s | ABSTAINED |
  | sample rate below the models' band | < 16 kHz | ABSTAINED |

  | low level | peak < -50 dBFS but >= -80 dBFS | ABSTAINED at original amplitude; see below |
  | digital silence | peak < -80 dBFS | ABSTAINED |

  Only the first channel is judged, as VERSA uses only the first channel. The limits can be overridden with an
  `"input_checks"` object in the config; unknown keys are a usage error. An invalid item is never sent to VERSA:
  every measure of every metric that would read the file gets the verdict, with the reason (`invalid input: ...`).
  `summary.json` lists every invalid file with its facts (duration, peak, DC, clipped share, active span).
- **Low-level speech is not silence.** The -50 dBFS silence threshold is unchanged. A clip below it but above
  -80 dBFS (digital silence) gets a second, gain-normalised analysis: the gain to a -3 dBFS peak, the active span
  and the level modulation (p90 - p10 of the 20 ms frame levels, gain invariant). It is called speech-like when
  the modulation is at least 10 dB and the active span at least 0.3 s: a heuristic set between synthetic
  stationary signals (white / pink / high-passed brown noise, mains hum, at most about 8 dB) and held-out read
  speech (about 12 dB and more); it is not voice activity detection. The verdict at original amplitude stays
  ABSTAINED and its reason says which case it is. With `"input_checks": {"low_level": "normalise"}`, a speech-like
  low-level file is also scored on a gain-normalised float copy (in the work directory), under an evaluator of
  its own, `versa:<metric>:gain_normalised` (its `input` and config sha256 record the normalisation), with the gain
  in `detail.input_gain_db`. Both observations are kept; the default `"abstain"` keeps only the first.
- **Nothing is dropped.** Every item gets one observation per measure of every configured metric:
  - an item without the input a metric needs (no `prompt_audio`, `ref_audio` or `ref_text`): ABSTAINED;
  - an audio path that does not exist, or contains whitespace (VERSA's scp format cannot carry it): ERROR before
    VERSA runs, because one unreadable file stops a whole VERSA invocation;
  - VERSA `failed` status, no row for the item, or a field missing from a successful row: ERROR with the reason;
  - VERSA `abstained`, a non-finite value (NaN F0 correlation on unvoiced audio), no speech for an onset, a
    language outside the LID model's inventory, an empty cleaned reference text: ABSTAINED with the reason.
- **Crash isolation.** VERSA scores in order and flushes each row, so after a crash the first unscored item is the
  one it died on: that item becomes ERROR with the log tail and the rest are scored in a new invocation. Two
  row-less invocations in a row mean the metric itself fails (load error, missing dependency): every pending item
  gets that reason.
- **Identity.** Each observation's `evaluator` records `versa:<metric>` (`versa:mcd_f0:fastdtw` for MCD / F0, with
  an approximate `alignment` and the `parity_check` role: the direct runner is the default MCD / F0 backend), the VERSA version and git sha, the
  weights sha256 (over every file of the pinned model, from the provenance file), the config sha256, the model
  revision (`upstream`) and the licence notes. MOS predictors carry `"role": "proxy"`.
- Extra per-item facts (LID n-best, WER edit counts) go in an optional `detail` field; STIT ignores it.
- **Result cache (`--cache FILE`).** An append-only JSONL of VERSA results, one entry per metric and item, keyed by
  the sha256 of the metric identity (VERSA version and sha, metric config with `${WEIGHTS}` unexpanded, weights
  sha256, model revision) and of the inputs (sha256 of the bytes of every audio file the metric reads, and of the
  reference text as VERSA receives it). An item whose every metric of a pass is cached is not sent to VERSA; the
  observations are the same as a fresh run (tested). Only VERSA `success` and `abstained` results are cached, never
  failures. Paths do not count: a renamed file still hits, a rewritten file misses. One writer at a time.
- **CPU workers.** `--workers N` passes `--num_workers N` to VERSA (a process pool; each worker loads its own copy
  of the model). `--threads-per-worker T` sets OMP / MKL / OpenBLAS / NumExpr threads of the scorer (default: an
  even share of the CPUs with several workers). `--max-workers` (default 8) bounds `--workers`. The memory guard
  refuses to start (exit 4, nothing run) when MemAvailable is below `--min-available-gb` (default 2) plus
  `--ram-per-worker-gb` per worker, or cannot be read while a requirement is set. A pooled invocation that fails
  blames no item: its unscored items are retried with one worker, where crash isolation applies as usual.
- **Several items files.** `--items a.jsonl b.jsonl ...` scores them together, one VERSA invocation per input role,
  so each model loads once for all of them (for example several checkpoints, as different `system` values).

## Direct runner (`direct_runner.py`)

`mcd_f0` and `speaker` without VERSA's scorer, for cost and alignment. **It is the default MCD / F0 backend**;
VERSA stays the backend for its other metrics and for sampled parity checks. Same inputs, input checks, resource
options and observation contract.

| Evaluator | Backend | Alignment | Role | Calibration lookup |
|---|---|---|---|---|
| `mcd_f0:exactdtw` | direct, Harvest F0 | exact DTW | reference (default) | by its own cells |
| `mcd_f0:exactdtw:dio` | direct, DIO + StoneMask F0 (`--f0-backend dio`) | exact DTW | screening | by its own cells only |
| `versa:mcd_f0:fastdtw` | VERSA scorer | fastdtw radius 1 (approximate) | `parity_check` | always refused |
| `versa:mcd_f0`, `stit-direct:mcd_f0` (observations written before alignments were recorded) | - | not declared | - | always refused |
| `stit-direct:speaker` | direct, RawNet3 | - | - | by its own cells |

- **Never mixed.** Every MCD / F0 evaluator declares `alignment` (`method`, `exact`), and it is part of the
  identity (`evaluator_id` gets `+a:<method>`, the calibration cell must carry the same alignment).
  `stit.calibration.lookup` refuses an aligned measure (`mcd`, `f0_corr`, `f0_rmse`) whose alignment is approximate
  or not declared, and any `parity_check` evaluator, so fastdtw scores (old or new) can never use a calibration
  and a suite never compares them with exact-DTW scores (several identities: NOT_MEASURED).
- **Sampled parity with VERSA (`--versa-parity K`).** K items, picked by the hash of their key (the same items for
  the same keys), are recomputed with VERSA's own loading, rate alignment and `world_extract`; the features (F0,
  mel-cepstrum, normalised power) and the three measures (VERSA features + the same exact DTW) are compared with
  this runner's. Result in `summary.json` `versa_parity`; exit 5 when a difference exceeds the tolerance
  (`PARITY_TOL`, 1e-6 dB for MCD) or an item could not be compared. Harvest backend only.
- **DIO + StoneMask (`--f0-backend dio`).** A fast screening backend (DIO is about 30 times faster than Harvest):
  its own evaluator identity, config hash, feature identity (so stored features never mix) and calibration
  cells. The F0 also drives CheapTrick, so the mel-cepstrum and MCD differ too. Harvest stays the reference; DIO
  F0 measures disagree with Harvest's much more than its MCD does (see the research notes), so use it for a first
  MCD screen at most.

- **Same as VERSA 1.1.0:** soundfile loading (first channel, float64), the pair sample-rate alignment (the higher
  rate resampled to the lower, scipy resample_poly), int16 scaling, the 255-tap 70 Hz low-cut FIR, Harvest F0,
  CheapTrick, the SPTK mel-cepstrum, the normalised power with the -20 dB frame
  selection, the MCD (all 40 coefficients, c0 included, as VERSA) and F0 formulas; RawNet3 loaded with VERSA's
  `speaker_model_setup`, 16 kHz resampling, cosine. Parameters come from the same whitelist entries (`dtw: true`
  is required).
- **Different on purpose:** exact DTW (scipy `cdist` euclidean + `librosa.sequence.dtw`, steps (1,1), (0,1),
  (1,0)) instead of fastdtw radius 1; no aperiodicity (D4C is computed by VERSA and never used by these measures);
  the normalised power summed in one vectorised step and SPTK's frequency warping applied as one matrix product
  over all frames (both the same as VERSA's per-frame code to rounding). A pair longer than `--max-dtw-cells`
  frames x frames (default 5e7, about 24 bytes per cell) is ABSTAINED rather than risking memory.
- **Feature store (`--features DIR`).** WORLD features (mcep, npow, F0) and speaker embeddings are stored per
  (audio sha256, source and analysis sample rate, feature identity) as `.npz`, written atomically, so workers
  share it and a reference (real recording, prompt) used by several checkpoints is analysed once. The identity
  covers the analysis parameters and the F0 backend, a code version and the numpy / scipy / pyworld / pysptk (torch / espnet for the
  embedding) versions, plus the weights sha256 for the embedding. The pair-level parameters (power threshold) are
  not part of it. Without `--features`, the store lives in the work directory (reuse within the run only).
- Two phases: every distinct feature set is computed once (process pool), then the pairs are aligned and scored.

## Items

    {"item": "it/12/real", "system": "real", "lang": "it", "condition": "real", "audio": "/path/a.wav",
     "ref_text": "...",          # fwhisper_wer
     "prompt_audio": "/path/p.wav",  # speaker: the speaker reference (non-matching content)
     "ref_audio": "/path/r.wav",     # mcd_f0: a recording of the same content (time-matched with DTW)
     "unit": "it/12"}           # optional cluster id for paired tests

## Whitelist (`versa_whitelist.json`)

| VERSA metric | Measures | Model (pinned) | Code licence | Weights licence |
|---|---|---|---|---|
| `vad` | `vad_speech_s`, `vad_segments`, `vad_onset_s`, `vad_offset_s` | Silero VAD v6.2.1 | MIT | MIT |
| `speaker` | `spk_similarity` (cosine, -1..1) | `espnet/voxcelebs12_rawnet3` | Apache-2.0 | CC-BY-4.0 (attribution) |
| `mcd_f0` | `mcd` (dB), `f0_corr`, `f0_rmse` (Hz) | none (WORLD + SPTK, DTW on) | MIT / modified BSD | n/a |
| `lid` | `lid_top1_match`, `lid_top1_prob` | `espnet/owsm_v4_base_102M` | Apache-2.0 | CC-BY-4.0 (attribution) |
| `fwhisper_wer` | `asr_wer`, `asr_cer` vs `ref_text` | `Systran/faster-whisper-small` (int8) | MIT | MIT |
| `pseudo_mos` | `utmos_proxy` (1..5, a proxy, never a gate) | UTMOS22 strong via SpeechMOS | MIT | MIT |

Licence sources: the LICENSE file of each code repository and the `license` field of each model card (URLs in the
config). CC-BY-4.0 weights need attribution when results or derived artifacts are distributed. Training-data terms
are not covered by those licences and are noted where they were not verified.

Excluded on purpose: `pesq` (the bundled ITU-T P.862 code carries an IPR notice), `nisqa`, `emo_vad`, `noresqa`
(non-commercial weights), `scoreq`, `wvmos`, `vqscore`, `dpam` (no licence), `discrete_speech` and the
`microsoft/wavlm-*` speaker backend (no licence on the model card), MMS and mHuBERT-147 (non-commercial), anything
loaded from an unpinned branch at run time.

## Pinning

- VERSA at a fixed git commit (`versa.commit` in the config), installed from source in its own virtual
  environment; record `pip freeze` with the results.
- ESPnet models: `model_tag` is `repo@<commit sha>`; `espnet_model_zoo` passes the revision to the Hub.
- faster-whisper: a local copy downloaded at a fixed revision (`${WEIGHTS}/faster-whisper-small`).
- torch.hub metrics (Silero VAD, UTMOS): VERSA asks for a branch name, which is not a pin. The hub cache
  (`${WEIGHTS}/torch_hub`) is pre-populated with a checkout of a fixed tag / commit under the directory name torch
  expects, so the cached code is used; the UTMOS checkpoint is pre-downloaded into `torch_hub/checkpoints`. Never
  pass `force_reload: true`.
- Run with `HF_HUB_OFFLINE=1` after fetching, so nothing newer can be pulled.

The provenance file is written when the weights are fetched:

    {"versa": {"version": "1.1.0", "git_sha": "..."},
     "weights": {"<metric>": {"revision": "...", "files": {"<path>": {"sha256": "...", "bytes": 0}}}}}

## Run

    CUDA_VISIBLE_DEVICES="" HF_HUB_OFFLINE=1 python versa_runner.py --items items.jsonl --out obs.jsonl \
        --config versa_whitelist.json --provenance provenance.json --work-dir work/ --weights-dir weights/ \
        [--only vad,speaker] [--timeout 3600] [--cache scores_cache.jsonl]

`--work-dir` and `--out` must be new paths. The work directory keeps VERSA's inputs, logs, raw scores and a
`summary.json` with per-pass wall time and coverage per measure and language.

## Known limits

- `fwhisper_wer` lets Whisper detect the language (VERSA does not force it), uses Whisper's basic normaliser and
  word splitting: for languages without spaces or outside Whisper's strong set the WER is not meaningful. It is a
  second recogniser for disagreement checks, not a content verdict.
- `mcd_f0` needs a real recording of the same text (`ref_audio`); against a different text it is meaningless.
- `spk_similarity` is an embedding cosine from a VoxCeleb-trained model: compare it against a same-speaker /
  different-speaker baseline from real data before reading a threshold into it.
- `vad` timestamps come from Silero at 0.1 s resolution.
- `lid` covers the OWSM v4 inventory; the inventory list in the config limits which item languages are judged.
  Luganda has two OWSM tokens: `<lug>` and `<lga>`. ISO 639-3 `lga` is Lungga (Solomon Islands), not Luganda, but
  ESPnet's OWSM v3 data preparation maps the Common Voice locale `lg` to `lga`
  (`egs2/owsm_v3/s2t1/local/cv-iso-693-3.txt`), and ESPnet's ML-SUPERB 2.0 recipes map `lga` back to `lug`. Both
  count as Luganda here; no other language accepts `lga`.
- UTMOS is trained on English synthetic-speech ratings; it is a proxy and never a gate.
- Corpus-level VERSA metrics (FAD, KID) do not fit the per-item contract and are not supported here.
- VERSA scores one utterance at a time: its `batch_size` only groups utterances between writes, so it does not
  change the cost per clip. The fixed cost is the model load of each invocation; several items files in one run
  share it.
- `mcd_f0` cost is dominated by WORLD analysis (Harvest F0) of BOTH signals, not by the DTW. VERSA's fastdtw
  (radius 1) is an approximation: an exact DTW over the same features gives a slightly lower MCD and can change
  the F0 correlation noticeably on some pairs. With VERSA, reference-side features are recomputed for every pair
  and the result cache only helps when both audio files are unchanged; the direct runner's feature store covers
  the reference side.
- The input checks are energy and sample statistics, not voice activity: a clip of noise passes them.
