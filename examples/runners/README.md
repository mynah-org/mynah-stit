# VERSA runner (research prototype, optional)

`versa_runner.py` scores a STIT items file with [VERSA](https://github.com/wavlab-speech/versa) and writes
`stit.observation/1` lines (see `docs/research/evaluation-slice.md`, "External evaluators: runners"). It is an
example, not a STIT dependency: STIT itself never imports VERSA, torch or a model. The runner uses only the Python
standard library and calls VERSA's scorer as a subprocess in VERSA's own environment.

## What it does

    items.jsonl --> plan (one VERSA invocation per input role) --> pred.scp / gt.scp / text
                --> python -m versa.bin.scorer --> per-utterance JSONL (key, values, _versa_completion)
                --> stit.observation/1, one line per item and measure

- **Whitelist.** Only the metrics in `ROLES` run, and each config entry must carry licence notes for code and for
  weights, kept separate. Anything else is a usage error.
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
- **Identity.** Each observation's `evaluator` records `versa:<metric>`, the VERSA version and git sha, the
  weights sha256 (over every file of the pinned model, from the provenance file), the config sha256, the model
  revision (`upstream`) and the licence notes. MOS predictors carry `"role": "proxy"`.
- Extra per-item facts (LID n-best, WER edit counts) go in an optional `detail` field; STIT ignores it.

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
        [--only vad,speaker] [--timeout 3600]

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
- UTMOS is trained on English synthetic-speech ratings; it is a proxy and never a gate.
- Corpus-level VERSA metrics (FAD, KID) do not fit the per-item contract and are not supported here.
