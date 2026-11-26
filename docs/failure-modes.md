# Failure modes of speech-model training data

Extracted from multilingual phonemic (IPA) fine-tuning of Pocket TTS: two published lines (14 European and 7
African languages) and a unified 21-language mix trained with the upstream trainer
([Kyutai pocket-tts `training/`](https://github.com/kyutai-labs/pocket-tts/tree/main/training), as vendored by
[AfriSpeech africa-tts](https://github.com/AfriSpeech/africa-tts)), unchanged. Each entry says
what happened, the cause where it was established, how to detect it, how to prevent it, and what the detection
cannot tell you.

**Detecting a dataset risk is not the same as repairing a model.** stit's checks find data properties that are
documented risks for a trainer. A HOLD on them stays a HOLD. But a passing data check does not predict that a model
will behave, and (MEASURED, §6) correcting the EOS-target risk did not repair a trained model in the one matched
experiment run so far.

Labels:
- **VERIFIED**: read in code, or reproduced exactly.
- **MEASURED**: our own numbers; the method is stated.
- **HYPOTHESIS**: proposed, not yet separated from the alternatives.
- **NOT VERIFIED**: not checked.

Corpus names (MLS, Common Voice, FLEURS) refer to the public corpora the rows came from.

## 1. Original audio missing while precomputed latents exist (a language group never trained)

- **What happened (VERIFIED).** A 21-language run was trained on a host that had the precomputed latents of the
  African rows but not their audio. Every one of those rows was skipped, so the run was a European-only model. The
  loss curve looked normal. A later branch on the other host had the reverse problem and skipped every European
  row. Every conclusion drawn from the run about mixed-language learning had to be retracted.
- **Cause (VERIFIED in the upstream loader).** In latent mode the loader still reads the original audio for a short
  "stitch" window after the voice-prompt cut. A row it cannot read is skipped and the batch is filled with other
  rows. The skip is logged once per 1000 failures. The pre-flight check had covered the latents and the validation
  audio, but not the training audio.
- **Detection.** A row that lists a latents file while its audio is missing or unreadable is a hard FAIL
  (`integrity.audio_missing_with_latents`). During training, count what the training loop actually consumes per
  language (telemetry `exposure` events) and fail on a language that is never consumed.
  Latents files are checked too, without torch: the safetensors header must parse, the `latents` tensor must fit in
  the file, and its frame count must match duration x frame rate (`integrity.latents_*`).
- **Prevention.** Run the integrity check over every row (not a sample) on the training host itself, before every
  run (`stit profile --no-audio --require-alignment --latents-frame-rate 12.5`). Stop the run at the first skipped
  sample.
- **Limitation.** stit checks that files exist and decode. It does not run your trainer's loader. A loader that fails
  for another reason (tokenizer, shape) still needs a trainer-side check (a real loader pass and a forward pass per
  language).

## 2. Silent sample skipping and unintended per-language exposure

- **What happened (VERIFIED).** The same mechanism as §1 can lower a language's share without removing it
  completely. Separately, when the language weights of a mix were chosen per language, the per-phone exposure became
  very uneven (MEASURED: trained share / unique share of 0.44–0.58× for some European phones and 2.2–3.0× for
  African-only phones, at a 60–70 % African share).
- **Detection.**
  - Before training: the line share per language against the intended shares (`pocket.exposure_*`).
  - During training: the consumed share against the intended share. Below half is HOLD, zero is FAIL
    (`telemetry.*`).
  - Per-phone exposure from the consumed counts (`stit phonemes --consumed`).
- **Limitation.** Exposure is nominal. A phone symbol in the labels is what the model was *told*, not acoustic
  evidence that the audio contains it.

## 3. Train / validation manifest inconsistencies

- **What happened (VERIFIED).** A continuation started with the wrong validation file: a raw combined file of
  ~2.9k rows instead of the balanced ~200-row file. One of its audio files existed only on the other host. A run
  guard stopped the run at the first validation, before any checkpoint was written.
- **Detection.**
  - The validation manifest gets the same integrity checks as training.
  - The same utterance in both splits is FAIL. The same text with different audio is WARNING.
  - A language with no validation row is WARNING.
  - Precomputed latents in a validation manifest are FAIL (the upstream trainer validates in audio mode).
- **Prevention.** Lock the train and validation manifests when the gates pass (`stit lock --assets stat` or
  `--assets sha256`), and run `stit verify` in the training wrapper right before the run: it exits 1 on any changed
  manifest or referenced file. Every stit report also records the sha256 of its inputs in its `header`.

## 4. Phoneme and tokenizer inconsistencies

- **What happened (MEASURED / VERIFIED).** Frontend conventions differed between training and serving:
  - punctuation was kept in one frontend version and stripped in another;
  - an apostrophe-based letter lost its apostrophe before the word split;
  - stray language-switch flags appeared in the IPA output;
  - spelling passed through the G2P in a non-Latin script.

  A tokenizer read six IPA characters only through byte fallback, which cost 22–36 % of the tokens. A normalisation
  key used to match inventories merged contrasts: dental and alveolar consonants, and in an early version Czech ř
  with r through the raised mark.
- **Detection.**
  - Per-language character classes in the labels: foreign script is HOLD above 1 % of utterances; uppercase and
    digits are WARNING; punctuation is INFO.
  - Utterances that are not NFC.
  - The inventory against a reference inventory: missing and unexpected phones.
  - Contrast pairs that become identical after normalisation or tokenization: FAIL.
  - Characters with no piece of their own in a Hugging Face `tokenizer.json` (`stit phonemes --tokenizer`): byte
    fallback is WARNING, or HOLD above 1 % of a language's utterances; no byte fallback (unknown token) is FAIL. On
    the unified mix with the published 4,000-piece phonemic tokenizer this finds exactly the six characters of the
    case above (ˈ ˌ ø ɵ ̝ ɳ) plus one stray character (MEASURED, docs/validation.md).
- **Limitation.** Training/serving parity (the serving frontend on the original text against the training IPA)
  needs the frontend and stays in the training project. stit only checks the strings it is given.

## 5. Corpus-dependent alignment errors

- **What happened (MEASURED, energy-based).** The forced aligner ends the last word late on Common Voice clips:
  - the median of aligned end minus energy end is +0.37 to +0.54 s for cs, et, ru, tr and lg;
  - it is −0.06 to −0.13 s on MLS book segments;
  - it is about 0 to +0.3 s on FLEURS, with a heavy tail.

  Upstream ([pocket-tts](https://github.com/kyutai-labs/pocket-tts)) saw the same class of problem ([#394](https://github.com/kyutai-labs/pocket-tts/issues/394),
  [#397](https://github.com/kyutai-labs/pocket-tts/issues/397)). An unaligned sentence-final number made the trim cut the word, and the
  models learned to stop before final numbers. Trailing punctuation-only tokens disabled the trim for 1.5–8 % of the
  rows of two corpora.
- **Detection.** Per corpus and per language, the median of (last aligned spoken word end − energy speech end):
  `alignment.late_end_bias` in `stit profile`, and `pocket.aligned_end_minus_energy_end_p50` in the Pocket profile.
  The basic checks are hard FAILs: words outside the utterance, an end before the start, a start before the
  previous word.
- **Limitation.** The energy end is an estimate. It is within 35 dB of the window's peak, so noise above the floor
  counts as speech, and quiet word endings can count as silence. Listen to a few rows before re-aligning a corpus.

## 6. Excessive trailing silence in the end-of-speech (EOS) target

- **Mechanism (VERIFIED in the upstream loader,
  [`training/dataloader/loader.py`](https://github.com/kyutai-labs/pocket-tts/blob/main/training/dataloader/loader.py)).** The trainer trims each target at the last aligned spoken word +
  0.2 s (`TRAIL_SEC`), and the single EOS positive is the first frame after the target. A late last-word alignment
  leaves real silence inside the target, so the model is trained to keep producing silence before it stops. The
  upstream loader says so itself: training on trailing silence "teaches the model to emit silence instead of EOS".
- **Measured (energy-based; 300 rows per language, the first 300 in manifest order; the trainer's cut and trim with
  seed 0; 20 ms frames, −35 dB below the window's peak).**

  | rows | trail kept p50 / p90 (s) | rows with > 1 s kept |
  |---|---|---|
  | MLS book segments | 0.05–0.13 / 0.17–0.23 | 0–2 % |
  | Common Voice clips (cs, et, ru, tr, lg) | 0.39–0.56 / 0.9–1.27 | 8–17 % |
  | long FLEURS rows (zu, yo, ko) | 0.11–0.31 / 2.0–2.8 | **26–41 %** |
  | FLEURS ha, sw, am, rw, hi | 0.01–0.09 / 0.49–0.69 | 0–7 % |

  stit reproduces these numbers exactly (docs/validation.md). On the unified 21-language mix (MEASURED, same
  method): more than 1 s is kept in 26–43 % of the zu, yo and ko rows, 8–19 % of the Common Voice languages (the
  aligner ends the last word +0.4 to +0.5 s late) and at most 2 % of the MLS languages.
- **Effect on models (MEASURED, but not causal).**
  - The languages with the worst targets are the ones where fine-tuned checkpoints most often run to the generation
    cap. Across the 7 African languages, the Spearman rank correlation between the share of targets keeping > 1 s
    and one checkpoint's per-language cap rate is .89; across the 14 European languages, where caps are few, it is
    .27.
  - A published checkpoint trained on the same kind of rows (zu: 41 % of rows > 1 s) capped on 0 of 335 items: a
    counterexample in strength.
  - The data property marks **vulnerable** languages. It does not predict which checkpoint fails.
  - HYPOTHESIS (the upstream loader's own stated mechanism, not demonstrated here): a model trained on targets that
    keep up to 2 s of silence before the single EOS positive learns that "silence, then stop" is legitimate,
    generates silence of variable length, and can miss the one-frame EOS event; nothing brings the logit back up
    afterwards, because frames after the end are never trained.
- **Detection.** `pocket.trail_gt_1.0` (WARNING > 5 %, HOLD > 20 % of rows), plus the late-end bias (§5).
  Internal pauses are reported as INFO only, because pauses inside speech are legitimate. Only the region between
  the last speech and the target end is interpreted.
- **Prevention.**
  - Re-align the corpora that show a bias.
  - Or correct the last-word ends where the energy says speech stopped clearly earlier: `stit eos-fix` writes a
    conservative **proposal** (end of the last 10 ms frame within 50 dB of the row peak + 0.25 s; only shifts of at
    least 0.2 s; never when the removed span is within 30 dB of the last word's own peak; unaligned last words are
    left alone). An earlier parameter set (45 dB, + 0.15 s) was superseded after an ASR truncation check found a
    few plausible real word-end cuts; with the current set, a 336-pair ASR check shows end losses at noise level
    (7 vs 11 in the opposite direction; MEASURED by the source project). stit never applies it. Listen to the
    largest shifts (`stit export-worst --proposal`) and check by ASR that no final consonant is cut before you
    apply it with your own tool.
  - Down-weight the rows with the longest kept silence.

- **Correcting the targets did not repair a trained model (MEASURED, one matched experiment).** A matched recovery
  run resumed the incumbent checkpoint of the unified 21-language mix (with its optimizer and EMA state) for +1000
  steps, control versus corrected EOS targets. The corrected run used the proposal described above: 12 % of the
  manifest lines changed, validated by the ASR truncation check. Everything else was identical: rows, weights, seed
  and learning rate. Measure: the free-running cap rate on the African evaluation items at EOS threshold −1.

  | AFR cap rate at −1 | raw +500 | raw +1000 | EMA +500 | EMA +1000 |
  |---|---|---|---|---|
  | control | .193 | .090 | .164 | .161 |
  | corrected targets | .242 | .116 | .173 | .167 |

  - The correction did not reduce the cap rate at any milestone, raw or EMA.
  - No corrected language improved, and WER was equal.
  - Checkpoint-to-checkpoint variance dominated: the control alone went from .193 to .090 in 500 steps.
  - **Reading.** stit's EOS-target checks (`pocket.trail_gt_1.0`, the late-end bias) detect a documented dataset
    risk. Correcting that risk has not been shown to repair a trained model. Keep the HOLD: a person decides.
    Do not read a passing check as a prediction that a model will stop correctly. The upstream data-cause reading
    (the loader comment, [#347](https://github.com/kyutai-labs/pocket-tts/issues/347) / [#353](https://github.com/kyutai-labs/pocket-tts/issues/353), [#394](https://github.com/kyutai-labs/pocket-tts/issues/394) /
    [#397](https://github.com/kyutai-labs/pocket-tts/issues/397)) stays a HYPOTHESIS for our models. A fresh training from corrected data, rather than a
    +1000-step recovery, was not tested (NOT VERIFIED).

## 7. WER improvements hiding native-capability regressions

- **What happened (MEASURED).** The checkpoint with the best WER of the mixed run hit the 30 s generation cap on
  35 % of the African evaluation items, because the end of speech was never taken. ASR ignores trailing silence, so
  WER-based selection never saw it. The cap rate swung between 4 % and 35 % across checkpoints of one run.

  Other regressions that WER did not flag:
  - voice-prompt content leaking into short texts;
  - repeated sentence endings;
  - premature ends.

  Inference-only tests refuted these as the cause: terminal punctuation, EOS head drift, missing EOS supervision,
  the CFG combination, and a voice prompt that ends mid-speech (ending every prompt on a pause left the cap counts
  unchanged; MEASURED). With real audio as context (teacher forcing), every checkpoint, good or bad, separates the
  true end from internal pauses (ROC-AUC .98–.997, MEASURED): the failure is in free-running generation, not in a
  weak end-versus-pause discrimination of the supervision.
- **Detection.** A promotion gate over the capability metrics, not just WER (`stit gate`):
  - the EOS cap rate;
  - wasted seconds after speech;
  - the speech-after-pause, repeat, prompt-leak, premature-end and failed-generation rates;
  - the short-text suite;
  - the speaker margin.

  Thresholds come from the measured distributions of known-good checkpoints. A metric without data is NOT_MEASURED
  and blocks like FAIL.
- **A teacher-forced EOS probe does not predict free-running failures (MEASURED).** Checkpoints with 0 % and with
  13–35 % caps had the same end-versus-pause AUC, end logit and recall at the decoder threshold on held-out real
  rows; an EMA checkpoint looked better than its raw parent teacher-forced and capped more in generation. The probe
  (telemetry `eos_probe`) stays useful as a diagnostic: a drop in AUC or recall flags broken supervision. It is not
  a promotion signal, and no stit profile or gate claims that it predicts generation.
- **Limitation.** stit computes neither of these. It gates on metric JSON produced by your evaluation harness.
  Dataset statistics do not predict every regression.

## 8. Prompt-copy risk from rows without a valid prompt cut

- **Mechanism (VERIFIED in the loader; effect HYPOTHESIS).**
  - A cut needs a word boundary with at least 1 s of audio on both sides.
  - A row without one trains with a voice prompt taken from the same clip and the full transcript, so the prompt
    contains the target words.
  - Short Common Voice sentences in Turkish had no valid cut in 21.9 % of the unique rows (MEASURED).
  - The mixed models later spoke the prompt's words on short evaluation texts (MEASURED).
  - The link between the two is a HYPOTHESIS.
- **Detection.** `pocket.no_cut` (WARNING > 2 %, HOLD > 10 %).

## 9. The no-EOS failure follows the data / recipe class, not the architecture or one implementation

- **Not a general Pocket TTS limitation (MEASURED, inference only).** The released 24-layer [Kyutai Pocket TTS](https://github.com/kyutai-labs/pocket-tts) models
  for Italian, Spanish, French, German, Dutch and Portuguese stop correctly on our European sentence items at every
  EOS threshold from −1 to −4: 0 caps on 96 items at −1, and at most 1 truncation in 16 items per language at −2 and
  −4, with terminal punctuation (at most 4 in 16 without it).
- **Not specific to our implementation (MEASURED, inference only).** [AfriSpeech africa-tts](https://github.com/AfriSpeech/africa-tts)'s released models
  ([24-layer base](https://huggingface.co/AfriSpeech/africa-tts-base) and the 6-layer distilled model), trained with the
  same trainer (the loader is byte-identical, VERIFIED) and the same IPA tokenizer on comparable African data, show
  the same no-EOS failure on our African items: the 24-layer base at its recommended guidance (cfg 2) caps on 18.5 %
  at −1, and at its own default threshold −4 it stops but truncates 27 %; the 6-layer distilled model caps on 40 %
  at −1. No threshold both stops and does not cut. (These comparisons use our items and our IPA frontend; their own
  frontend and voices might do better: NOT VERIFIED.)
- **Reading.** The failure follows the training data / recipe class, not the architecture or our code. That the
  trailing silence in the trained targets (§6) is the *cause* stays a HYPOTHESIS for our models. The one matched
  recovery experiment with corrected targets did not lower the cap rate (§6, MEASURED).
- **Upstream context.** Every EOS-related change in pocket-tts is a data or decoder fix, not a loss change:
  - terminal punctuation in the prompt ([#296](https://github.com/kyutai-labs/pocket-tts/issues/296));
  - the robustness fine-tune ([#311](https://github.com/kyutai-labs/pocket-tts/issues/311));
  - no EOS on the first 6 frames ([#319](https://github.com/kyutai-labs/pocket-tts/issues/319));
  - voice prompts ending on a pause ([#334](https://github.com/kyutai-labs/pocket-tts/issues/334)), which we refuted as a cause on our models (§7);
  - re-aligned data against repeated endings ([#347](https://github.com/kyutai-labs/pocket-tts/issues/347), [#353](https://github.com/kyutai-labs/pocket-tts/issues/353));
  - trim fixes ([#394](https://github.com/kyutai-labs/pocket-tts/issues/394), [#397](https://github.com/kyutai-labs/pocket-tts/issues/397)).
- **Detection.** The data side is `pocket.trail_gt_1.0` and the late-end bias (§5, §6); the model side is a
  free-running gate (§7). A threshold change (−1.5 instead of −1) trades caps for truncations: a mitigation, never
  a pass.

## 10. Comparing checkpoints: recurring hard items and EMA inertia

These two effects make a single cap-rate comparison between checkpoints misleading. They concern how *models*
are measured; they say nothing about the data, and the risk-detection vs model-recovery distinction above still
holds.

- **Failed items recur (MEASURED).** Free-running no-EOS failures fall on the same items (same text, voice prompt
  and seed) far more often than chance:
  - capped items overlap 3–6× chance between raw and EMA weights, between milestones, between arms and with the
    parent (Jaccard .32–.62);
  - a recurring hard-case suite was pre-registered from items capped in ≥ 3 of 10 prior runs: 74 of 336 African
    items and 10 of 224 European items.

  Part of a cap rate is item difficulty, not checkpoint quality. Compare checkpoints on matched items, and track
  the hard-case suite separately.
- **Detection.** `stit gate --overlap RUN...` over per-item result files (`{item: failed}`) reports, for each pair
  of runs, the Jaccard index, the observed overlap against the independence expectation, a hypergeometric
  upper-tail p (do failures recur?) and an exact McNemar p on the discordant items (does one run fail less than the
  other on the same items?). `--suite-min-failed K --suite-out FILE` writes the items failed in ≥ K runs, with the
  run files and their sha256, so the suite is fixed before the next experiment. Without `--attempted` every
  comparison carries a WARNING: an item missing from every run cannot be seen in the result files.
- **EMA inertia (MEASURED arithmetic, VERIFIED formula).** A run resumed with the parent's EMA (decay d) keeps the
  parent's share d^n of the EMA weights after n steps. For 0.999 that is .78 at +250, .61 at +500 and .37 at
  +1000. An EMA milestone of a short run mostly reflects the parent, so it must not be the primary measure of an
  intervention: use the raw weights, or a milestone where the parent's share is ≤ 0.5.
- **Detection.** `stit ema-inertia --decay 0.999 --steps 250,500,1000` prints the table. `stit gate --ema-decay D
  --ema-steps N` (or an `"ema": {"decay", "steps_since_parent"}` entry in the candidate JSON) adds a WARNING
  (`gate.ema_inertia`) when d^n > 0.5.
- **Limitation.** Overlap says that failures are item-dependent. It does not say why. A recurring suite is only as
  good as the runs it was built from.

## 11. Supervision the loss never saw: effective exposure and missing EOS positives

- **What happened.** Twice, what the manifest held was not what the loss received:
  - a language group whose audio was missing was skipped whole (§1);
  - the upstream EOS rule gives no positive to the longest row of every batch (VERIFIED in code). In one loader
    simulation that removed the positive from 3.3 % of rows overall, but from 30 % of 200–249-frame targets and 86 %
    of 250–299-frame targets (MEASURED by an independent review, approximate token counts).
- **Detection.**
  - `stit supervision`: a stage funnel (nominal → sampled → cut / cropped → tokenized → loss-masked → effective) with
    counts and seconds per language, corpus and length bucket. The stages are reported by the caller. A group that
    disappears is FAIL; a share that moves is WARNING / HOLD.
  - `stit eos-positives`: the Pocket TTS adapter. From the target lengths of real batches it reports which rows got
    an EOS positive. A positive on a max-duration crop is FAIL. Missing positives concentrated in a group are
    WARNING / HOLD.
- **Follow-up (MEASURED).** The positive was restored on complete rows only, and tested in a matched A/B with two
  replicas against two controls. The supervision defect is fixed (every batch padded, crops untouched), and caps fell
  consistently but modestly at +1000 (African raw about .10 → .07), mostly on long texts. The pre-registered
  acceptance was not met in full, and it is not a recovery. See docs/case-study-eos-supervision.md.
- **Limitation.** These are exposure measurements. That long targets stop worse *because* of the missing positives
  remains a HYPOTHESIS, not separated from label timing (§6) or free-running drift. Batches from a simulated sampler
  approximate the real loader; say so when reporting them.

## 12. Evaluation accounting: denominators, partitions and censoring

- **What happened (MEASURED).**
  - Two failed generations wrote no audio, and a tool that counted audio files dropped them from the denominator.
  - A refitted EOS head's truncations fell only on items that the conservative labelling had excluded, so an
    offline replay that counted only labelled items could not see them.
  - A bias was first chosen on sets that had already informed an earlier choice.
- **Detection.**
  - `stit universe` and `stit gate --overlap --attempted`: rates over the attempted items; a missing result is a
    failure, or an explicit unknown with rate bounds.
  - `stit partitions`: fit / calibration / final sets must share no normalised text and no clip; overlap is FAIL.
  - `stit eos-margin`: the margin at a verified speech end and the first-crossing time, per language and length.
    Stopped items' peaks (censored at the crossing) and capped items' maxima are kept apart.
- **Limitation.** These checks keep the bookkeeping honest. They do not make a small evaluation set powerful: with
  336 items, a cap-rate difference below about .05 between two milestones was not detectable (§6,
  docs/case-study-eos-recovery.md).

## Not covered (yet)

- Speaker identity per row: FLEURS and Common Voice manifests carry no speaker ids.
- Label correctness against the audio, such as a G2P writing the wrong phone: this needs a recogniser trusted for
  that contrast.
- Duplex / streaming layouts: idle and silence target frames, turn packing, interruption validity. These were
  analysed in a separate full-duplex study and are a future profile (docs/architecture.md).
