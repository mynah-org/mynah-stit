# Research: multilingual phonetic round-trip validation

Status: **research and design; research only in 0.1.0 (docs/capabilities.md).** A small pure-Python skeleton (`src/stit/phonetics.py`,
`tests/test_phonetics.py`) implements the parts that need no model: segmentation, alignment, two-sided feature
calibration and the paired checkpoint comparison. Nothing in it is wired into the CLI yet.

Labels as elsewhere in stit: **VERIFIED** (read in code or reproduced), **MEASURED** (our numbers, method stated),
**HYPOTHESIS** (proposed, not demonstrated), **NOT VERIFIED** / **NOT MEASURED** (not checked / no valid measure).

## 1. Question

Given speech (generated or real), the IPA it was meant to realise, its language and optionally reference audio:
which phonetic and prosodic distinctions are actually realised?

Two questions must be kept apart, because each has a different ground truth:

| question | compares | ground truth | can audio answer it? |
|---|---|---|---|
| **frontend correctness**: is the expected IPA right for this word in this language? | G2P / lexicon output vs independent pronunciation references | human lexicons, dictionaries, native judgement | only indirectly (real speakers' recordings) |
| **acoustic realisation**: did the audio realise the IPA it was given? | the audio vs the IPA the system was TOLD | the input IPA, whatever its correctness | yes, with a validated measure |

The expected IPA is a frontend output, never ground truth. A TTS that faithfully realises a wrong label passes the
second question and fails the first; a TTS that "corrects" a wrong label fails the second.

## 2. Why a naive round trip fails (lessons from the source project)

Measured in the multilingual TTS work stit comes from (21 languages, real read speech from FLEURS, Common Voice and
MLS; details in §6):

1. **The recogniser has a plain-member prior.** Free phone recognition on real speech emits the unmarked member of a
   contrast: geminates heard single, open-mid vowels heard close-mid, aspirated stops heard plain, ejectives,
   implosives and clicks heard as plain consonants. Used as a detector it would flag nearly every *correct* marked
   token. A forced choice between the two candidates showed the same preference.
2. **Forced alignment with the label under test is circular.** A CTC aligner given a doubled consonant must place a
   blank between the two emissions, so the label alone lengthens the measured interval on identical audio. A
   gemination measure validated with its own labels reached AUC .90 on real speech; with labels blind to the class it
   fell to .57 (no valid measure). Cue values for vowel frontness also moved with the label on identical audio.
3. **Notation is not phonetics.** `ɡ`/`g`, `ɾ`/`r`, unstressed `ɪ ʊ`, glide spellings, tie bars, length vs doubling,
   language-specific transliterations (e.g. `q` for a tense velar, `ä` for `a`) produce "errors" that are conventions.
   They must be normalised per language before any rate is read, and the normalisation is part of the report.
4. **The frontend may collapse a distinction before the model sees it** (tone or vowel length not written in the
   spelling, gemination not written in a script). No acoustic test of the model can recover it; it is a frontend
   finding (stit `phonemes` already reports collapsed contrasts).
5. **Real-speech validation on mined training words does not show that a measure generalises** to new words, vowel
   contexts or speakers. Each of those is a separate control.

## 3. Architecture (proposed)

Four evidence lanes and one calibration registry. Each lane produces its own findings; no lane's result is used as
another lane's ground truth.

```
                    expected IPA (frontend output)          audio (real or generated)
                            │                                     │
  L  lexicon lane  ─────────┤                                     │
     G2P vs independent      │                                     │
     references (no audio)   ▼                                     ▼
                     ┌──────────────────────────────────────────────────────────┐
  R  recogniser lane │ any audio-to-IPA model, run OUTSIDE stit → JSONL          │
                     │ PER, feature distance, per-feature kept / added rates     │
  A  acoustic lane   │ segment spans from class-blind alignment or label-free    │
                     │ boundaries → cue values (duration, F0, F1/F2, centroid,   │
                     │ closure, VOT, ...) computed by an adapter → JSONL         │
                     └───────────────┬──────────────────────────────────────────┘
                                     ▼
            calibration registry: one cell per (language, feature, instrument)
            USABLE / UNRELIABLE / NOT_MEASURED, decided on REAL speech only,
            with n, recall / false rate or AUC, controls passed, data checksum
                                     ▼
  C  comparison lane: checkpoint A vs B on the SAME items, only USABLE cells;
     paired tests (McNemar on marked tokens, paired cue deltas), full denominators;
     every other requested cell is NOT_MEASURED with its reason (blocks like FAIL in gates)
```

- **L, lexicon lane (no audio).** Expected IPA vs one or more independent references (a human-curated lexicon,
  Wiktionary-derived WikiPron entries, a second G2P), word by word, with disagreements classed CONFIRMED / VARIANT /
  NOTATION / UNCERTAIN. Two independent sources agreeing against the frontend is a candidate defect, never an
  automatic fix.
- **R, recogniser lane.** stit never runs the model. A producer script (outside stit, in the user's environment)
  writes `{key, lang, ref, hyp}` per item; stit computes PER, an optional PanPhon feature-weighted distance, and per
  feature the two-sided counts: *kept* (marked reference token recognised as marked) and *added* (plain token
  recognised as marked). Youden J = recall − false rate is the usable signal; recall alone rewards a recogniser that
  marks everything.
- **A, acoustic lane.** Per contrast, a cue known from phonetics (stress: duration, intensity, F0 of the vowel against
  its neighbours; tone: F0 of the vowel relative to its neighbours; vowel quality: F1/F2; length / gemination:
  closure or vowel duration from label-free boundaries; frication of `ř`: spectral centroid; aspiration: VOT /
  aspiration noise; ejectives: burst and following-vowel creak; implosives: negative intensity slope / voicing in the
  closure; clicks: burst amplitude and duration). Spans come from an aligner given labels **blind to the class**
  (both members spelled the same) or from label-free boundaries (energy dips, voicing onsets). A cue is a USABLE
  instrument only if it separates the two classes on real speech under the controls in §4.
- **Calibration registry.** One JSON cell per (language, feature, instrument) with the evidence that admitted or
  refused it. Reports on generated audio cite the cell. A new recogniser, a new cue implementation or a new frontend
  needs a new cell.
- **C, comparison lane.** Paired per item and per token: the same texts, voices and seeds in both checkpoints; exact
  McNemar on marked tokens kept by one system only; paired cue differences with a bootstrap interval; full
  denominators (stit `universe` semantics: a missing item is failed or unknown, never dropped).

## 4. Validation protocol (every instrument, every language)

A (language, feature, instrument) cell is USABLE only when all of the following hold. Thresholds are proposals; the
point is that each control has to be run and reported.

| control | what it rules out | pass rule (proposal) |
|---|---|---|
| real speech, natural tokens | a cue that only separates synthetic audio | AUC ≥ .75 (or recall ≥ .7 and J ≥ .5 for a recogniser), ≥ 30 tokens per class |
| matched minimal pairs (real, when available) | context confounds (neighbouring segments, word length) | same sign and ≥ .70 on matched pairs |
| class-blind labels | circularity: the label placing the boundaries | AUC with class-blind spans within .05 of own-label spans |
| deliberately wrong labels | a measure that follows the label, not the audio | swapped / shuffled labels give AUC ≈ .5 (inside the permutation 95 % band) |
| unseen words | a measure tuned on mined training words | the rule holds on words absent from the calibration set |
| unseen speakers | a speaker-specific cue (one voice, one dialect) | the rule holds on held-out speakers; when the corpus has no speaker ids: NOT VERIFIED, stated |
| label-free vs aligned spans | an aligner artefact | both agree in sign; disagreement = UNRELIABLE |

Outcomes per cell: **USABLE** (all controls passed, with numbers), **UNRELIABLE** (ran, failed a control: the reason
is recorded), **NOT_MEASURED** (no instrument can express the feature, the frontend does not write it, or too few
real tokens). In stit levels: a generated-audio check on an UNRELIABLE or NOT_MEASURED cell is NOT_MEASURED (blocks
in a gate when required); a paired loss on a USABLE cell is a STATISTICAL WARNING / HOLD with a listening action; a
causal reading ("the model ignores the feature") is a HYPOTHESIS and never a verdict.

## 5. Data contracts (proposed, JSONL)

```
items        {"key", "lang", "text", "ipa", "audio", "system", "voice", "seed"}
recognitions {"key", "lang", "ref", "hyp": [phone tokens], "instrument": {"name", "version", "sha256"}}
spans        {"key", "index", "phone", "start", "end", "method": "class_blind|label_free|own_label"}
cues         {"key", "index", "feature", "cue", "value", "unit"}
calibration  {"lang", "feature", "instrument", "status", "n_marked", "n_plain", "recall", "false", "j"|"auc",
              "controls": {...}, "data_sha256", "reason"}
```

stit reads these; producers (recogniser runners, cue extractors) live outside stit core and may use any licence the
user accepts (see §7).

## 6. What was measured so far (CPU only, real speech)

Recogniser: `facebook/wav2vec2-lv-60-espeak-cv-ft` (Apache-2.0), greedy CTC, 16 utterances per language (2–12 s,
read speech from FLEURS / Common Voice / MLS), expected IPA from an espeak-ng based frontend. Speaker identities are
not available for most of these rows, so the unseen-speaker control is **NOT VERIFIED** throughout.

**Recogniser floor (MEASURED).** Phone error rate against the frontend IPA, raw: .18 (es) to .68 (ko); after folding
length and common notation (`ɪ ʊ ä ɾ ɐ ə ɛ ɔ ɑ ʋ ɫ ʲ`): .15 to .54. Scoring each hypothesis against *another*
utterance's reference (wrong-label control) gives .86 to 1.25 in every language, so the recogniser identifies the
sentence; a PER rise on generated audio detects gross failures. Notation dominates many substitutions (`aː→a` in
Hindi, `q→ɡ` and `ɐ→a` in Korean, `ä→a` in Yoruba, diphthongs split by the segmenter but emitted as one token).

**Two-sided feature calibration on real speech (MEASURED; recall = marked kept, false = plain marked).**

| outcome | cells |
|---|---|
| USABLE | Czech length (.73 / .01, 920 tokens), Czech ř (.71 / .00, 233; mostly heard as voiceless `r̝̊`), affricates in cs de en it (.80–.89 / ≤ .01), German front rounded (.75 / .00), French nasal vowels (.90 / .01) |
| UNRELIABLE (plain-member prior) | length / gemination: it .10, lg .09, yo .10–.18, hi .16, ha .32, et .33, nl .38, de .64, en .66; aspiration: hi 0 of 45, zu 0 of 46 (the inventory has `bʰ kʰ tʰ`); open-mid vowels: it .15, yo .06–.10, tr .10, ko .07, nl .44, fr .68 (false .12); retroflex hi .18; front rounded nl .09; nasal vowels yo .03–.08, pt .33 |
| NOT_MEASURED: not in the inventory | ejectives (am, ha), implosives (ha), clicks (zu), Korean tense stops, every tone |
| NOT_MEASURED: too few tokens in this screen | many cells with < 20 marked tokens (see §8) |

**Acoustic cues on real speech (MEASURED).**

- **Czech ř vs r**, spectral centroid above 1 kHz over a ≥ 40 ms window centred on the aligned r slot, labels blind
  to the class: AUC .96 (233 vs 306 tokens); by following vowel /a/ .94, /e/ .98, /i/ .98, /u/ .90, consonant or
  pause .93; /o/ NOT MEASURED (4 ř tokens). Own-label alignment gives the same values (label-independent); shuffled
  labels .51 (95th percentile .55). Speakers unknown; no natural minimal pairs.
- **Yoruba tone**, F0 near the end of the vowel (the late tonal target) relative to the neighbouring vowels, vowel
  spans from a tone-blind aligner (the recogniser has no tone symbols, so the label cannot place the boundaries):
  H vs L AUC .78 on 60 utterances and **.76 on 60 held-out utterances** with the variant fixed before the run; split
  halves .75–.78; H vs M .70–.73; **M vs L .59, not usable**; shuffled labels .50. A vowel-midpoint window gave
  .63–.66: the window choice matters, and was made on the first set only.

**From the source project's earlier measurements (MEASURED there, summarised):** a gemination interval validated with
its own labels gave AUC .90, class-blind .57, label-free .61–.69 (no valid gemination measure); implosive and
ejective cues .56–.69 (not usable); Turkish front-rounded F2 .74, with the label alone moving F2 by a median +48 Hz on
identical audio.

## 7. Resources and licences (checked 2026-11; code, weights and data separately)

| resource | what | code | weights / data | languages | CPU | known failure modes |
|---|---|---|---|---|---|---|
| PanPhon | segment → articulatory features, feature edit distances | MIT | data in repo, MIT | universal IPA | yes, pure Python + `editdistance` | no stress; tone via `hitone`/`hireg` only for tone letters; segment coverage depends on its diacritic rules |
| wav2vec2-lv-60-espeak-cv-ft | phone recogniser (CTC, espeak-style tokens, 392 tokens) | Apache-2.0 (transformers) | Apache-2.0 | trained on Common Voice languages; zero-shot elsewhere | yes (~2 s per 10 s clip, 6 threads) | no tone, no ejective, implosive or click symbols; strong plain-member prior (§6) |
| wav2vec2-xlsr-53-espeak-cv-ft | same family, XLSR base | Apache-2.0 | Apache-2.0 | as above | yes | as above |
| ZIPA (CR-CTC / transducer, small 64M / large 300M) | phone recogniser, 127 IPA units | MIT | CC BY 4.0 for the base models; **CC BY-NC-SA 4.0 for the "ns" models** | 88 languages in training (IPAPack++) | yes (ONNX) | broad transcription (most diacritics removed in training); no stress; closes open-mid vowels; affricate length unreliable |
| POWSM | phone recognition, ASR, audio-guided G2P / P2G | ESPnet, Apache-2.0 | CC BY 4.0 | multilingual (language token; `<unk>` for unseen) | slow (~2 s per clip on CPU reported) | wrong language token degrades badly; loses geminates; 20 s window |
| Allosaurus | universal allophone recogniser, timestamps | **GPL-3.0** | not stated in the repo | 2000+ via inventories | yes | approximate timestamps; poor narrow PER in third-party benchmarks |
| Allophant | phoneme recogniser with articulatory attribute heads | MIT | Apache-2.0 | Common Voice languages, zero-shot inventories | yes | inventories needed per language |
| MultIPA / (Lo)WhIPA | wav2vec2 / Whisper fine-tuned to IPA | MIT | model licence not stated on the hub card (NOT VERIFIED) | 7–8 training languages | WhIPA-large slow | weak on unseen languages |
| Praat / Parselmouth | formants, F0, intensity, spectra | **GPL-2+/3+ / GPL-3.0** | n/a | any | yes | defaults (formant ceiling, pitch range) must be set per speaker |
| librosa | pYIN F0, spectra, LPC | ISC | n/a | any | yes | pYIN octave errors on creaky voice |
| Montreal Forced Aligner | Kaldi-based forced alignment | MIT | pretrained models CC BY 4.0 (CC0 for the Common Voice ones) | listed models for 14–15 of our 21 languages; none for et hi am zu yo lg rw | yes | needs a pronunciation dictionary; aligning with the label under test is circular |
| CLAP-IPA / IPA-ALIGNER | open-vocabulary phone alignment | MIT | model cards without a licence field (NOT VERIFIED) | multilingual | yes | not evaluated here |
| CharsiuG2P | multilingual G2P (ByT5) | MIT | hub card without a licence field (NOT VERIFIED) | ~100 | yes | a G2P: a second opinion for the lexicon lane, never ground truth |
| WikiPron | Wiktionary pronunciation mining | Apache-2.0 | data from Wiktionary (CC BY-SA, NOT VERIFIED per file) | 165+ | n/a | phonemic vs phonetic mix; dialect tags; community edits |
| WikIPA (LREC 2026) | WikiPron IPA × Lingua Libre word recordings, 78 languages, 289,694 entries, 962 speakers, 1.15 s mean | paper CC BY 4.0 | dataset licence not stated on the paper page (NOT VERIFIED); Lingua Libre licence page could not be fetched | 78 | isolated words | IPA is not aligned to the speaker's realisation (dictionary form, possibly another dialect); some recordings mislabelled |
| VoxAngeles | audited narrow IPA, 95 languages, ~1.5 h | — | **CC BY-NC 4.0** | 95 | small | single words; non-commercial |
| phonetic-eval | CPU benchmark of 9 STIPA models, PER + PanPhon PFER | no licence file found | n/a | VoxAngeles + FLEURS silver refs | yes | FLEURS refs are Epitran silver labels |
| TAPA | formants, VOT, fricative moments pipeline | MIT | uses Whisper, MFA, Praat, Dr.VOT | English-centric defaults | slow on CPU | VOT per token r = −0.04 vs experts; validated on two speakers |

Licence consequences for stit (MIT, numpy + soundfile only):
- **Core stays dependency-free.** The skeleton uses the standard library only.
- **Optional extra `stit[phonetics]`: PanPhon (MIT) + `editdistance` (MIT)** for feature distances. Safe.
- **No GPL import from stit.** Parselmouth / Praat and Allosaurus are GPL: an adapter that imports them would make
  the combined work subject to the GPL when distributed. Keep any such adapter in a separate, separately licensed
  package, or run it as a separate process that writes the JSONL contract above. The core cues (duration, intensity,
  spectral centroid and moments, autocorrelation F0) can be implemented in numpy under MIT; pYIN comes from librosa
  (ISC) as an optional extra.
- **Recognisers are producers, not dependencies.** stit reads their output. Users choose the model and carry its
  licence. Non-commercial weights (ZIPA "ns", VoxAngeles data) must not be the default in any published preset.

## 8. Feasibility matrix

Codes: **R✓** recogniser cell usable on real speech; **R✗** recogniser ran and fails (plain-member prior or label
mismatch); **R∅** the recogniser cannot emit the feature; **Rn** too few real tokens so far; **A✓** acoustic cue
validated on real speech here; **A~** partial or borderline; **A?** a cue exists in phonetics, not validated
(HYPOTHESIS); **A✗** tried, not valid; **F** the frontend does not write the distinction (only the lexicon lane
applies); **L** lexical, the label itself needs the lexicon lane; **N** notation mismatch to normalise first; **—** not
contrastive. Unseen-speaker control: NOT VERIFIED everywhere (no speaker ids in most rows).

| lang | stress | tone | vowel quality | vowel length | consonant length | diphthongs | affricates | language-specific |
|---|---|---|---|---|---|---|---|---|
| it | L, A? | — | e/ɛ o/ɔ: L, R✗, A? (F1) | — | R✗, A✗ (CTC), A? closure | L, A? | R✓ presence; length A? | raddoppiamento: variant |
| es | L, A? | — | — | — | — | A? | Rn | tap/trill: N, A? |
| fr | — | — | open-mid R✗; front rounded R✗ (near) | — | — | — | — | nasal vowels R✓; liaison L |
| de | L, A? | — | open-mid R✗; front rounded R✓ | R✗ | — | N | R✓ | — |
| en | L, A? | — | R✗ | R✗ | — | N | R✓ | variety |
| nl | L, A? | — | open-mid R✗; front rounded R✗ | R✗ | — | A? | — | devoicing: variant |
| pt | L, A? | — | R✗ | — | — | A? | — | nasal vowels R✗; variety |
| pl | — | — | N | — | Rn | — | R✗ | sibilant place: A? |
| cs | — | — | — | R✓ | — | — | R✓ | **ř: R✓, A✓ (a e i u C#), /o/ Rn** |
| ru | L, A? | — | reduction A? | — | Rn | — | Rn | palatalisation A? |
| tr | L, A? | — | front rounded Rn, A~ (F2) | Rn | — | — | Rn | open-mid N |
| et | — | — | Rn | R✗; Q3 F | Q3 F | A? | Rn | quantity A? + L |
| hi | — | — | R✗ | R✗ | Rn | — | — | aspiration R✗, A?; retroflex R✗, A?; schwa deletion L |
| ko | — | — | R✗, N | Rn | Rn | — | Rn | tense R∅; aspiration N; A? (VOT, F0 onset) |
| sw | — | — | — | Rn | — | — | Rn | prenasalised: N |
| am | — | — | epenthetic vowels L | — | F | — | R✗ | ejectives R∅, A? |
| zu | — | F | — | F | — | — | Rn | clicks R∅, A?; aspiration R✗, A?; implosive F |
| yo | — | **A~ (H/L); M not separable** | R✗ | R✗ | — | — | R✓ (false .13–.18) | nasal vowels R✗; notation N |
| ha | — | F | — | F | — | — | R✗ | implosives / ejectives R∅, A✗ |
| lg | — | F | — | R✗, A? | A✗ | — | — | prenasalised: N |
| rw | — | F | — | F | — | — | N | high recogniser floor |

Reading: today, generated audio can be judged phonetically in a handful of cells (Czech ř and length, affricate
presence in four languages, French nasal vowels, German front rounded vowels, Yoruba H vs L tone). Everything else is
NOT_MEASURED until a cue passes §4. That list is the honest output of the module, not a gap to hide.

## 9. Pretrained encoders with small probes (design only, nothing trained)

A unified evaluator could replace per-feature cue code with one frozen multilingual speech encoder (wav2vec2 / XLS-R,
HuBERT, WavLM, a ZIPA encoder) and small per-feature probes (linear or one hidden layer) on frame or segment
embeddings.

- **Input.** Segment embeddings pooled over class-blind or label-free spans (never over spans placed by the label
  under test).
- **Heads.** One binary head per (feature, language family): long vs short, aspirated vs plain, tone H/M/L, open vs
  close-mid, ejective vs plain, click vs non-click; a shared articulatory-attribute head (Allophant-style) as the
  cross-lingual baseline.
- **Training data.** Real speech only, with labels from human-verified lexicons; speaker-disjoint and word-disjoint
  splits; no synthetic audio from the systems being evaluated (it would teach the probe the generator's artefacts).
- **Validation.** Exactly §4. In addition: a probe must beat the hand-crafted cue of §3 on the same held-out tokens,
  and its decision must not change when the class label used for the span is swapped.
- **Risks.** Encoders pre-trained or fine-tuned on G2P-labelled corpora inherit the same plain-member prior; probes
  pick up speaker, channel and corpus; low-resource languages have few verified tokens. This is a later phase, after
  the hand-crafted cues have USABLE cells to compare against.

## 10. MVP (proposal)

Estimated effort: phase 1 (items 1, 2, 5) 3–4 days; phase 2 (item 3, numpy cue extractors, first acoustic cells)
about a week; phase 3 (item 4) 3–5 days. Probes (§9) are a later research phase.

1. `stit phonetics calibrate RECOG.jsonl [--inventory INV.json] [--equiv LANG=FILE]`: per (language, feature) cells
   from real speech; PER floor; wrong-label control (each hypothesis scored against another item's reference).
2. `stit phonetics compare BASE.jsonl CAND.jsonl --calibration CAL.json`: paired checkpoint comparison on USABLE
   cells only; NOT_MEASURED elsewhere.
3. `stit phonetics cues CUES.jsonl --labels ...`: AUC per (language, feature, cue) with the class-blind,
   shuffled-label and split-half controls; writes calibration cells for acoustic instruments.
4. `stit phonetics lexicon EXPECTED.jsonl REFERENCE.tsv`: frontend lane, word-level agreement with independent
   references, NOTATION table per language.
5. Per-language notation tables (`profiles/phonetics/<lang>.json`) shipped as data, each entry with its source.

Not in the MVP: running any model, GPL code, probes.

## 11. Limits

- A USABLE cell says the instrument separates the classes on the real speech it was calibrated on. It does not say
  the expected IPA is right, and it does not transfer to another recogniser, cue implementation or corpus.
- Read speech from public corpora is not the speaking style of every application.
- Small cells (16 utterances per language here) give wide intervals; the measured numbers in §6 are a feasibility
  screen, not a benchmark.
