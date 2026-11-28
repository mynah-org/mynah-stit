# Research: an acoustic tail verifier (CTC prefix-end posterior)

Status: **experimental module in 0.1.0 (development-calibrated, docs/capabilities.md); not a calibrated gate.** Code: `src/stit/ctc_tail.py`,
tests: `tests/test_ctc_tail.py`. Nothing is wired into the CLI or a suite.

Labels as elsewhere in stit: **VERIFIED** (read in code or reproduced), **MEASURED** (our numbers, method stated),
**HYPOTHESIS** (proposed, not demonstrated), **NOT MEASURED** (no valid measure).

## 1. Question

Does the audio contain the whole expected phone string, or does it stop early? The text tail detector
(`stit.content.tail`, `tail_error_rate`) answers this on a recogniser transcript, and inherits that recogniser's
language model: a word-level ASR completes a cut word from context or writes another plausible end. The verifier
here is acoustic and phone-level: it asks a phone CTC recogniser how likely the frames are under every prefix of the
expected phones, with no word language model in the loop.

## 2. Method (VERIFIED in code and by the tests)

Inputs: frame log-posteriors `T x V` of a phone CTC model (computed outside stit), its token inventory and blank id,
and the expected IPA (the frontend's output, not ground truth).

1. **Expected phones.** `expected_phones` segments each word separately (`stit.phonetics.segment`) and concatenates
   them. Segmenting the whole sentence would turn two identical phones across a word boundary into one long phone;
   word by word they stay two phones, and the CTC rule then requires a blank frame between them.
2. **Mapping layer.** `map_phones` maps every phone to recogniser tokens with explicit rules, recorded per item:
   `exact`, `equiv` (a declared table), `unlength` (a long phone emitted once: the recogniser has no `nː`, and two
   `n` tokens would need a blank between them), `split` (longest-match decomposition, e.g. a diphthong the inventory
   lacks). `strip_marks` (drop combining diacritics) exists but is off by default because it merges contrasts. A
   phone no rule maps makes the item ABSTAIN with the phone named; nothing is dropped silently.
3. **Prefix forward.** `prefix_forward` runs one CTC forward pass in log space over `blank l1 blank ... lL blank`.
   Forward variables of states up to `2k` depend only on labels `1..k`, so at the last frame
   `log P(audio holds exactly l1..lk) = logsumexp(alpha[T-1, 2k-1], alpha[T-1, 2k])` for every `k` in one pass;
   `k = L` is the ordinary CTC likelihood. Repeated labels cannot be entered by the skip transition (a blank must
   separate them). Infeasible prefixes (fewer frames than labels plus repeats) are `-inf`. Cost: O(T x L).
4. **End posterior.** With a uniform prior over `k`, `P(k | audio)` is the normalised prefix likelihood. Reported:
   `p_complete = P(L)`, `p_missing_ge_m = P(k <= L - m)`, `expected_missing`, `k_hat`, and the margin
   `log P(complete) - max_{k<L} log P(prefix k)` raw, per frame and per phone.
5. **Fit and abstention.** `fit = (max_k log P(prefix k) - sum_t max_v log p_t(v)) / T`: how far the best constrained
   explanation falls below the recogniser's unconstrained best path, per frame (a segmentation-free, GOP-like
   score). Below `fit_floor` the verifier ABSTAINS: a reference that explains the audio badly (a wrong sentence,
   unreadable audio) must not be reported as a truncation. `tail_fit` (the same gap over the last 50 frames of the
   Viterbi path of `k_hat`) is a diagnostic for ends the reference does not explain (replaced or repeated speech).
6. **Verdict.** `missing` when `p_missing_ge_m >= p_flag`, else `complete`. `min_missing`, `p_flag` and `fit_floor`
   are configuration; their values are part of the evaluator identity (`config_sha256`).

Tests: the forward pass equals a brute-force sum over all `V^T` frame paths for tiny cases (repeats, triples,
`T = 1`, `T` exactly at the minimal path); repeated labels need a blank; blank-only audio prefers the empty prefix;
empty references, empty audio and too-short audio abstain; cut audio and appended references move the posterior
to the right prefix; the mapping rules are recorded and unmapped phones abstain.

## 3. Measured on real speech

Recogniser: `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0), run outside stit on CPU. Expected IPA: the
multilingual TTS frontend (espeak-ng for 16 languages, rule tables for zu yo ha lg), words segmented separately.
Material: real FLEURS test recordings, 20 languages, 8 per language. All numbers **MEASURED**; intervals are exact
(Clopper-Pearson) 95 %; abstentions stay in the denominator (they count as "not flagged").

**Development (160 recordings, the set the text detector's threshold was already chosen on).** Thresholds were chosen
here: `min_missing = 3`, `p_flag = 0.8`, `fit_floor` = the 2nd percentile of the clean own-reference fit,
`min_rate` = the 2nd percentile of the best-prefix rate on clean and cut audio, Korean abstains (5 of 8 clean
recordings flagged at the chosen setting: the recogniser's floor there is too poor), and an equivalence table maps
ejectives, implosives and clicks to their plain counterparts (positions matter here, not quality) and declares
click modifier letters as drops.

Two problems found on development data and fixed before the freeze:
- **Notation, not phonetics.** A fifth of the items abstained because the recogniser inventory spells nasal vowels as
  base + combining tilde and the canonical phones use precomposed letters. Matching in NFC fixed it.
- **Wrong references.** With only the per-frame fit floor, 25 of 160 wrong references were flagged "missing": a short
  prefix of the other sentence, stretched over the clip, fitted better than whole correct references in languages
  where the recogniser is weak. The best-prefix rate floor brings this to 9 / 160.

Normalisation (development, after the NFC fix; AUC clean vs fault on the same items, cut 10 % / cut 20 % / last
2 phones cut): raw margin .87 / .97 / .98; per frame .87 / .97 / .97; per phone .87 / .96 / .97; P(complete)
.88 / .97 / .98; expected missing count .85 / .95 / .88. Rank correlation with length on clean audio (phones /
frames): raw margin .07 / -.05; per frame -.14 / -.31; per phone -.17 / -.24. The raw log-likelihood ratio is not
length-biased here (both terms cover the same frames); dividing by frames or phones introduces a length dependence
and gains nothing. The verdict uses the posterior mass, a ratio of likelihoods over the same audio.

**Confirmation (160 NEW recordings, 8 x 20 languages, disjoint by sentence from the development set and from every
earlier evaluation set; instrument frozen before scoring them, scored once).**

| class | flagged missing | 95 % interval | abstained |
|---|---|---|---|
| clean, own reference (false alarm) | 5 / 160 | 1.0-7.1 % | 16 (ko 8, fit 6, unmapped 2) |
| cut 10 % of the speech span | 96 / 160 | 52-68 % | 19 |
| cut 20 % | 126 / 160 | 72-85 % | 18 |
| cut 30 % | 141 / 160 | 82-93 % | 18 |
| cut 50 % | 138 / 160 | 80-91 % | 21 |
| cut 20 % + 50 ms fade | 126 / 160 | 72-85 % | 18 |
| last 1 / 2 / 3 phones cut (positions from the alignment) | 5 / 27 / 106 of 125 | 1-9 / 15-30 / 77-91 % | 13 |
| reference + 1 / 2 / 3 extra phones | 15 / 35 / 141 of 160 | 5-15 / 16-29 / 82-93 % | 16-17 |
| reference + extra words (>= 10 % / 20 % of the characters) | 143 / 143 of 160 | 84-94 % | 17 |
| cut 20 % + another recording's end spliced on | 108 / 160 | 60-75 % | 22 |
| last 20 % repeated (should stay complete) | 1 / 160 | 0.0-3.4 % | 20 |
| another sentence as reference (should abstain) | 14 / 160 flagged | 4.9-14 % | 146 abstained |

Reading:
- The verifier sees removed endings that the text detector cannot: on the development items, with the same audio,
  the frozen text rule flagged 92 / 160 cut-20 % clips (the acoustic verifier flagged 135 there and 126 on new
  clips). The numeric `tail_error_rate` at .30 flagged 143 / 160 on development (3 / 160 clean false alarms) and
  overlaps strongly (130 both, 5 acoustic only, 13 text only): the two are complementary, not substitutes.
- It does not see one or two missing phones at this setting (by design: `min_missing = 3` keeps clean false alarms
  near 3 %; at `min_missing = 2` two missing phones were found 90 % of the time on development at 10 % clean false
  alarms). Final-phone deletions by the recogniser on real speech are the floor.
- Wrong references mostly abstain, but 9 % still read as "missing" on new data: the abstention is not safe enough to
  run without a separate identity check (e.g. the head error rate the text detector already has).
- Replaced endings are only partly caught (68 %): the donor speech can be absorbed by the last expected phones.
  `tail_fit` did not separate replaced or repeated ends from clean ones (AUC .55 / .52 on development).
- A failed or near-empty clip abstains ("shorter than the minimal path"); a caller must count it as missing.
- Coverage: 19 of 20 languages; Korean abstains; zu items with a click the table did not cover and hi items with a
  phone the inventory lacks abstain with the phone named.

This is NOT a calibrated gate: one confirmation of 8 recordings per language, real read speech only (synthetic
speech has other end errors), one recogniser, thresholds global rather than per language.

## 4. Can the same primitives do more? (design written before section 5; kept as written)

The primitives are a forward pass over the expected phones and (missing so far) the matching backward pass.
Together they give, for every expected position j and frame t, the posterior that position j is being emitted at t,
and for every junction (end of j-1 at t, start of j+1 at t+1) the likelihood of the sequence with j removed.

- **Missing internal phones or syllables.** `P(sequence without j) = sum_t alpha_t(end of j-1) * beta_{t+1}(start of
  j+1)` (with the blank and repeat rules at the junction) for all j in O(T x L): a per-position deletion posterior,
  and with a gap of n positions a missing-syllable score in O(T x L x n). Same circularity control as here: delete
  real phones from the reference (inserted text) and cut real phones from the audio. HYPOTHESIS; the floor will be
  the recogniser's own deletions of weak phones (schwa, unreleased stops), so expect per-language thresholds.
- **Substitutions.** Replace position j by a wildcard state whose emission is the best (or summed) non-blank token:
  the ratio wildcard / expected is the segmentation-free GOP. One forward-backward per position, O(T x L^2) in total,
  cheap at sentence length. The plain-member prior documented in `phonetic-roundtrip.md` applies unchanged: a
  substitution of a marked contrast (geminate, aspiration, ejective) is not detectable where the recogniser itself
  hears the plain member, so substitution cells need the same two-sided calibration on real speech.
- **Dataset transcript integrity.** The fit and rate floors already separate a wrong transcript from a right one in
  most cases (146 / 160 abstained here); the appended-reference results are exactly "transcript longer than audio";
  the backward pass gives the symmetric "audio longer than transcript" and "transcript misses leading words". For a
  corpus the output is a list of rows to listen to with the position of the mismatch, not a filter, and hard
  violations (no audio, audio shorter than the minimal path) stay FAIL as in `stit validate`.
- **Run-on and repetitions** are not seen by the prefix posterior (the repeated end is "complete"); they need a
  free-continuation model after position L, or the text detector's `tail_repeat`.

## 5. Forward-backward edit scores (prototype, second increment)

Code: `forward_backward`, `deletion_scores`, `wildcard_scores`, `edit_scan`, `verify_head` in `ctc_tail.py`.

**Method (VERIFIED by the tests).** With the full forward variables `A[t, s]` and backward variables `Bk[t, s]`
over `blank l1 blank ... lL blank`, `A[t, s]` for `s <= 2q` depends only on the labels before `q` and `Bk[t, s]` for
`s >= 2q` only on the labels from `q` on. One junction sum over frames per position therefore gives the exact CTC
likelihood of an edited reference:
- **deletion** of labels `q..q+n-1`: leave the left part (the blank after `l_{q-1}`, or `l_{q-1}` itself when it differs
  from `l_{q+n}`) at frame `t`, enter `l_{q+n}` at `t + 1`; O(T) per position and gap length;
- **substitution** of `l_q` by a wildcard phone whose emission is the summed posterior of every non-blank token except
  the expected one (a segmentation-free goodness-of-pronunciation ratio);
- **insertion** of `n` wildcard phones (summed non-blank posterior) before `l_q`, including the start and the end.
The tests compare every score with a direct CTC forward pass on the edited label sequence (the wildcard as an extra
token column) and, for tiny cases, with a brute-force sum over all frame paths; the forward and backward passes
agree at every frame. `verify_head` is the tail verifier on the time-reversed audio and reference (CTC is
time-symmetric): the posterior of the START position. Substitutions are scanned for one phone only: a run of
wildcards whose emission includes the expected tokens always explains the audio at least as well as the reference.

All outputs are log-likelihood RATIOS between two label sequences over the same frames. They rank hypotheses; they
are not probabilities that the speech has a defect, and their scale depends on the recogniser and the language.

**Measured on real read speech (MEASURED; development = the 160 recordings of section 3; confirmation = 160 NEW
FLEURS test recordings, 8 x 20 languages, disjoint by sentence and clip from every earlier set, with code, mapping and
thresholds frozen before any of their log-posteriors were computed).** Thresholds: the 98th percentile of the
development clean scores, per score. Planted deletions use `stit.faults.drop_segment`, cut at the midpoints to the
neighbouring phones of the recogniser's own alignment of the clean clip (circular: the same recogniser places the
cut). Korean abstains; abstentions stay in the denominators. Exact 95 % intervals.

| class | development | confirmation |
|---|---|---|
| clean, interior deletion score above threshold (false alarm) | 4 / 160 (0.7-6.3 %) | 10 / 160 (3.0-11.2 %) |
| one phone removed | 3 / 160 | 9 / 159 (2.6-10.5 %) |
| three phones removed | 38 / 160 | 38 / 159 (18-31 %) |
| one interior word removed | 102 / 160 | 108 / 159 (60-75 %), located within 2 tokens in 98 |
| first word removed: head verifier | 109 / 160 | 107 / 158 (60-75 %); head false alarm on clean 10 / 160 both sets |

- The signal is at the right place but the scan maximum is dominated by the clean floor: with the position known, the
  deletion ratio separates the planted span from the same span of the clean clip with AUC .83 (one phone), .98-.99
  (three phones), .97-.99 (a word). On clean audio the best single-phone deletion already gains a median ~9 nats: the
  recogniser does not hear every phone the frontend expects. One or two missing phones are below that floor.
- **Substitution:** position-known, a reference with one phone replaced separates from the correct one at AUC .96 /
  .97, but a scan over all positions flags only 4 / 160 and 6 / 160 at 2-3 % clean false alarms: every clean clip has
  positions where another phone fits better. A substitution score is usable only where the position is given (a
  targeted contrast probe), not as a free search. Contrasts the mapping collapses (ejectives, implosives, clicks to
  plain; long to short) cannot be tested at all.
- **Wrong references:** the per-frame fit separates own vs another sentence at AUC .97 on both sets; one replaced word
  only at AUC .64 (fit) and .74-.80 (maximum edit score).
- The insertion threshold did not transfer: interior insertions fired on 4 / 160 clean development clips and 30 / 160
  clean confirmation clips (not explained; read speech may contain words the transcript lacks; NOT VERIFIED).

## 6. Transcript integrity for datasets (design, with a small check)

The same primitives answer "does this transcript fit this audio", per row, without training anything:

| finding | primitive | meaning |
|---|---|---|
| transcript is another sentence | fit / rate floor (abstention) | identity failure |
| transcript longer at the end / start | tail / head verifier | words the audio lacks |
| transcript has an extra interior word | deletion scan (word spans) | words the audio lacks |
| audio has words the transcript lacks | insertion scan (start, interior, end) | missing transcript words |
| one word or phone differs | substitution / edit maximum | weak; HOLD only |

Output is a HOLD list with the rule and the position, never a silent filter; missing audio or audio shorter than the
minimal path stays FAIL as in `stit validate`. Each rule needs its own clean-floor calibration per corpus and language.

Measured (reference faults on clean real recordings; rules frozen with the thresholds above; any rule = flagged):

| transcript | development | confirmation |
|---|---|---|
| correct (false alarm, union of six rules) | 27 / 160 | 48 / 160 (23-38 %) |
| first / interior / last word missing | 106 / 112 / 136 of 160 | 117 / 118 / 138 of 160 |
| extra first / interior / last word | 128 / 125 / 126 of 160 | 131 / 121 / 125 of 160 |
| one word replaced | 87 / 160 | 100 / 160 |
| another sentence | 152 / 160 | 151 / 160 |

The union is too noisy to gate on (a quarter of correct rows held on new data); single rules are 3-6 % each except
insertion. Usable today as a ranking for listening, not as a filter.

## 7. On synthetic speech (summary)

Applied unchanged to two TTS systems' outputs and the real recordings of the same texts. On the real recordings the
frozen verifier flags 12 / 300 (2.1-6.9 %; Korean and an unvalidated language excluded). Clips that are fluent but
mispronounced throughout have a poor per-frame fit that can still sit inside the floor calibrated on real speech; the
prefix posterior then collapses to an early position, so "missing" on such a clip means "the reference stops fitting",
not "the audio stops". An identity check calibrated on synthetic speech (for example the fit against the real
recording of the same text) is needed before an acoustic "missing" on TTS output can be read as a truncation.

## 8. Toward a general sequence-verification primitive (design only, HYPOTHESIS)

One forward-backward over a reference, edited hypotheses scored by junction sums, gives missing (deletion, head,
tail), substituted (wildcard), inserted and, with a free-continuation or repeat state after a position, repeated
content, for TTS output, ASR training rows and speech-to-speech turns alike. Requirements before any gate: per-language
clean floors, an identity check calibrated on the system under test, the collapsed-contrast list reported with every
verdict, and a second recogniser for agreement. Scores stay likelihood ratios; calibration to a defect probability
needs labelled listening data.

## 9. Matched confirmation with an ASR recogniser, and the decision logic kept (2026-11-27)

One matched confirmation ran the frozen text and acoustic detectors on identical items (2,450 clips: the first
confirmation set and the second, both fault-injected and clean). The configuration, the combination rules and every
script hash were frozen before any transcript existed. Numbers are joint counts on the same audio; the detectors share
the reference text, the text detectors share one recogniser hypothesis and the CTC detectors share one posteriorgram,
so they are not independent.

| detector | clean false positives (set 1 / set 2) | cut 20 % | cut 10 % |
|---|---|---|---|
| boolean text tail (`content.tail`) | 0 / 0 | 59 % | 8 % |
| `tail_error_rate` ≥ .30 (share .2) | 3.1 % / 5.6 % | 83 % | 58 % |
| CTC tail | 3.1 % / 5.6 % | 79 % | 60 % |
| OR(`tail_error_rate`, CTC tail) | 5.6 % / 9.4 % | 86 % | 66 % |
| AND(`tail_error_rate`, CTC tail) | 0.6 % / 1.9 % | 76 % | — |
| OR of all five detectors | 13 % / 18 % | — | — |

- Interior word removed: CTC deletion 68 %; first word removed: head verifier 68 % (it mostly abstains on cut tails).
  Single-phone removal 3–6 % on every detector and combination: the clean floor.
- Unsupported: Korean (CTC), Kinyarwanda, unmapped Zulu phones (ǀʰ bʱ ɦ ǂʱ); ejective, click, implosive and length
  contrasts are located, never verified.
- Cost per evaluated audio minute: 1.31 GPU-s (recogniser, with model load), ~8.9 wall-s of CPU logits, 1.6 CPU-s of
  CTC scoring.

**Decision logic (status, not a gate):**
- AND(`tail_error_rate`, CTC tail) is the candidate for low-false-positive content triage. NOT VERIFIED as a blocking
  gate: one confirmation, read speech only, languages with high CTC floors (yo, ha, lg, hi, am) cluster the false
  positives.
- The boolean text tail is **deprecated as decision logic**: on the matched confirmation it never flagged an item
  that `tail_error_rate` missed. Its code and every earlier result stay unchanged (its sha256 is recorded in the frozen
  configurations), so old reports remain reproducible; new suites should use `tail_error_rate`.
- Scope: word-level content verification and dataset triage. Not single-phone verification, not automatic transcript
  rejection.
