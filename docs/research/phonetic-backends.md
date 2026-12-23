# Phonetic, articulatory, acoustic and prosodic backends: projects, rules, coverage (research track)

Status: RESEARCH. This page is the working list of external projects that could widen what STIT can measure, the
rules they enter under, and the coverage matrix they are judged by. It is a plan with evidence attached, not a
survey: every entry says what was checked, what was measured and what is still open. Nothing here changes an
existing calibration threshold.

Evidence labels: VERIFIED (read on the upstream page on the date given), MEASURED (run here, numbers below),
NOT STATED (the upstream page does not say), NOT VERIFIED (not checked yet), HYPOTHESIS (design reasoning).

## 1. Rules

1. **STIT's core stays numpy + soundfile + stdlib and permissively licensed.** A model or a toolkit is an optional
   backend behind a runner that writes `stit.recognition/0` or `stit.observation/0` from its own environment. STIT
   never imports it. A copyleft or non-commercial tool can only ever be a separate process a user installs.
2. **Three licences per backend, recorded separately:** code, released weights, training data. "NOT STATED" for
   weights means research use only until the authors answer; it is never read as permissive.
3. **A backend is believed only through calibration cells on real speech** (`stit calibrate-recognition`,
   `stit.phonetics.calibrate`, `stit contrast-validate`): two-sided (the marked member is kept AND the plain member
   is not marked), per language, with the token count. Thresholds are the existing ones.
4. **Agreement between recognisers is not correctness.** Models trained on overlapping data with G2P labels share
   their label errors. Agreement is reported as agreement; a cell becomes usable only on real speech with labels the
   recogniser did not produce.
5. **Independence before decision** (`stit.independence`, section 5). An evaluator that shares weights with a
   training signal of the system under test is UNSUPPORTED for that system.
6. **Abstention is a result.** Each cell of the matrix is USABLE, UNRELIABLE (measured below the bar),
   NOT_MEASURED (too few tokens, or the inventory cannot emit the phone) or UNSUPPORTED (circular, licence, not
   run), always with the reason.
7. **Validation ladder for a new cell:** real speech, speaker-disjoint split; controlled acoustic faults
   (`stit.faults`: truncation, level, clipping, inserted silence) must not create the feature; false-positive
   controls on languages without the contrast; then synthetic-domain validation (codec-reconstructed real speech,
   then generated speech with a text-rewrite ceiling) before the cell is used on generated audio.

## 2. What STIT already has (audit, so nothing is built twice)

| Need | Existing piece | State |
|---|---|---|
| Recogniser output contract, raw tokens kept, times and confidences | `stit.recognition/0`, `examples/runners/phone_recognizer_runner.py` | in STIT; any new phone recogniser is a new runner, not a new schema |
| Per-language content calibration, chance controls, unemittable phones | `stit.recognition.calibrate`, `emission_cells`, `unsupported_cells`, `case:unemittable-phones` | in STIT |
| Feature-level two-sided calibration and paired comparison | `stit.phonetics.calibrate / compare` | in STIT (research); features extended in this track (section 6) |
| Expected vs observed phone alignment with times | `stit align-phones` | in STIT (experimental) |
| Acoustic cue validation on real speech, minimal pairs | `stit contrast-validate`, `stit.contrast`, `stit.dsp_features` | in STIT (research) |
| Hidden-state probes at aligned phones | `examples/runners/hidden_state_probe_runner.py`, `case:heldout-config-selection` | in STIT (experimental) |
| Orthographic ASR backend (content, omissions, repetitions, prompt leak) | `examples/runners/omni_asr_runner.py`, `stit.asrtext`, `stit.content`, `stit.gross` | in STIT |
| Speaker similarity, MOS proxies, MCD / F0 | `examples/runners/versa_runner.py` with a licence whitelist | in STIT (runner) |
| Speech boundaries, EOS margin, truncation | `stit.speech_bounds`, `stit.eos_margin`, `stit.ctc_tail` | in STIT |
| Voice activity | `examples/runners/vad_runner.py` | in STIT (runner) |
| Controlled acoustic faults | `stit.faults` | in STIT |
| Segmentation contract | `stit.segmentation` (`stit.ipa-seg/1`), `stit segmenter-check` | in STIT |

Lesson recorded from this track's first use (MEASURED): feeding `stit.phonetics` phone lists that another tool had
already re-segmented (affricates split in two, the length mark as its own token) made every affricate cell read
"0 marked tokens" and distorted length. With the recogniser's own vocabulary tokens the same data gives usable
affricate cells. A backend's tokens go into STIT unmodified; segmentation is STIT's job.

## 3. Candidate projects

Licences read on the upstream pages on 2026-12-09. "Fit" is the role in STIT, not a quality judgement: quality is
what the calibration cells will say.

### Phone and feature recognisers

| Project | Output | Code | Weights | Training data | Runtime | Fit / next step |
|---|---|---|---|---|---|---|
| **Allophant** (kgnlp/allophant) | phones plus one CTC decode per articulatory attribute (PHOIBLE-based feature set via Allophoible); baseline checkpoints are phone-only | MIT (VERIFIED) | Apache-2.0 on the model card (VERIFIED for `kgnlp/allophant`; the repository page itself does not state it) | 34 languages of read speech; licence NOT STATED | `pip install allophant`, Python >= 3.10, CPU example documented | **First candidate for feature-level recognition**: the only one that emits features directly, so an unseen phone can still be judged by its attributes. Next: runner writing phones and feature tiers; calibrate per feature. Built on XLS-R 300M: declare that lineage (section 5) |
| **ZIPA** (lingjzhu/zipa) | IPA phones (CTC or transducer, 64M / 300M) | MIT (VERIFIED) | CC BY 4.0 for the non-"ns" models; **CC BY-NC-SA 4.0 for the "ns" models** (VERIFIED) | IPAPack++ (licence NOT STATED); "ns" adds non-commercial pseudo-labelled data | ONNX export (onnxruntime), no pip package; torch path needs icefall + k2 | **First candidate for an independent phone recogniser**: small, CPU, weights unrelated to the wav2vec2 family. Use only non-"ns" checkpoints. Next: ONNX runner, calibration against the existing set |
| **POWSM / POWSM-CTC** (espnet) | phones, plus ASR, audio-guided G2P and P2G | ESPnet recipe (NOT VERIFIED on the model page) | CC BY 4.0 (VERIFIED) | IPAPack++ | espnet + espnet_model_zoo; example on GPU, CPU NOT STATED | Second independent recogniser; audio-guided G2P is a way to check expected IPA. Heavy environment: isolated runner only |
| **WhIPA** (jshrdt/whipa) | IPA text from fine-tuned Whisper (base, large-v2; LoRA variants) | MIT (VERIFIED) | NOT STATED | about 1k utterances each of 7 Common Voice languages + 2 more | transformers + peft; CPU NOT STATED | Narrow diacritics; autoregressive, so it can hallucinate fluent IPA: needs the chance controls of `stit.recognition.calibrate` before any use |
| **MultIPA** (ctaguchi/multipa) | IPA text (wav2vec2 XLSR CTC) | MIT (VERIFIED) | NOT STATED | 7 Common Voice languages, about 9 h | transformers | Same backbone family as the current recogniser: adds little independence (section 5) |
| wav2vec2 XLSR-53 espeak (current) | phones, espeak inventory (392 tokens) | — | check model card (NOT VERIFIED here) | Common Voice + espeak labels | transformers, CPU feasible | Reference instrument; blind to clicks and aspiration in the languages measured so far |
| Allosaurus | phones over a universal inventory | NOT VERIFIED | NOT VERIFIED | — | CPU, small | Tried earlier for vowel quantity through segment durations: at chance (fixed-width segments). Phone identity not yet calibrated here |
| **phonetic-eval** (allan-valin) | benchmark of ten speech-to-IPA configurations, PER and feature error rate, narrow and broad | NOT STATED (no licence file) | fetched from upstreams | VoxAngeles (audited narrow IPA, 95 languages), FLEURS + G2P | per-model virtual environments, CPU-only | **Reference design, not a code source** (no licence: do not copy). Reuse the ideas: per-model isolated environments, narrow-vs-broad folding as an explicit operation, and VoxAngeles as a real-speech set whose labels no recogniser produced (its licence must be checked first) |

### Aligners

| Project | Output | Code | Weights | Fit / next step |
|---|---|---|---|---|
| **Montreal Forced Aligner** | word and phone intervals from text | MIT (VERIFIED) | per-model, in a separate repository (NOT VERIFIED) | Timing for `stit.tokens` spans and timed acoustic cues where a pretrained model exists. Forced: it places the expected phones, so it cannot detect a substitution |
| **Bournemouth Forced Aligner** | phone start / end, confidence, TextGrid / JSON; fast on CPU | **GPLv3** (VERIFIED) | NOT STATED | Subprocess runner only. Attractive for speed and its per-phone confidence; same forced-alignment caveat |
| CTC segmentation with the existing recogniser | frame spans of the expected phones | — | — | Already available through the recogniser runner's times; the baseline to beat |

### Acoustic, articulatory and prosodic measures

| Project | Output | Code | Weights | Fit / next step |
|---|---|---|---|---|
| **Praat / Parselmouth** | formants, F0, intensity, voice quality (HNR, jitter, shimmer, spectral tilt) | **GPLv3+** (VERIFIED) | none | Subprocess runner feeding `stit contrast-validate`: vowel quality (F1 / F2), phonation (H1-H2, HNR), F0 for tone and intonation. STIT's own `dsp_features` stays the default; Praat is the cross-check |
| **openSMILE** | eGeMAPS and other functionals | open-source version **not for commercial products** (VERIFIED) | none | Research-only runner; excluded from any default path |
| **SPARC** (Speech Articulatory Coding) | 12 EMA-like articulatory channels at 50 Hz, pitch, loudness, speaker embedding | NOT STATED | NOT STATED | Interesting for articulatory trajectories of clicks, gemination and secondary articulation; **blocked on licence**; note it is itself built on an SSL encoder (section 5) |
| **VERSA** | many metrics behind one scorer | Apache-2.0 LICENSE file, README says MIT (recorded discrepancy) | per metric | Already integrated as a runner with a whitelist; extend the whitelist only metric by metric with both licences recorded |
| Orthographic ASR (existing backend, 300M / 1B / 3B) | text, for content, omissions, repetitions | see `docs/oss-components.md` | see there | In STIT; the independent content backend when the phone recogniser is circular |

## 4. Can feature-level recognition map onto a compositional feature schema?

Question from the downstream project: can attribute decodes (PHOIBLE-style ternary features) be mapped onto a
place / manner / modifier schema with two articulatory events per segment, tone lanes and explicit
known / applicable state, without a lossy or ambiguous mapping?

HYPOTHESIS, from reading both definitions (not yet tested by code):

- **Through phone identity: lossless where the recogniser's inventory contains the phone.** Recognised phone ->
  the schema's own parser. Nothing is mapped feature to feature. Limit: the inventory (no clicks, no aspiration in
  some recognisers).
- **Feature to feature: lossless only for a subset.** Nasal, lateral, click, long, ejective, implosive, trill /
  tap have one-to-one counterparts. Ambiguous or lossy:
  - place: class features (coronal, anterior, distributed, dorsal, high, back) define a place only through an
    inventory lookup; several places share a bundle and some bundles name no place of the schema;
  - affricates and doubly articulated stops: one "delayed release" bit against two ordered events;
  - spread glottis covers aspiration and breathy voice; constricted glottis covers creaky voice and glottalisation;
  - secondary articulation is recoverable for labialisation (labial + round on a consonant), ambiguous for
    pharyngealisation against uvular / emphatic bundles;
  - tone: one binary feature against five levels in three positions;
  - the state channel (known / applicable) has no counterpart: the feature set's zero means inapplicable only.
- **Consequence:** the mapping to implement is a declared, partial table with three outcomes per target feature
  (EXACT, AMBIGUOUS with the candidates, NO_COUNTERPART), and an exhaustive round-trip test over both inventories
  (every pair of segments the schema keeps apart must stay apart after the mapping, or the pair is listed as a
  collision). Until that test exists the mapping is NOT VERIFIED and no gate uses it.

## 5. Independence: the circular-measurement case

MEASURED case that motivated `stit.independence`: a training run added an alignment loss between a TTS backbone's
hidden states and layer 12 of an SSL phone recogniser, and the same run was to be scored by phone error rate from
that very recogniser (same weights file). A gain of that arm on that metric cannot separate "more intelligible"
from "closer to the recogniser's own features". The arm trained on time-shuffled targets is circular too.

Rule implemented (`stit.independence`, tests in `tests/test_independence.py`): identities carry `weights_sha256`
and `derived_from`; the relation of an evaluator to each training signal of a system is CIRCULAR (same weights),
RELATED (one derives from the other, or common ancestor), UNKNOWN (lineage not declared, never read as
independent) or INDEPENDENT. A CIRCULAR evaluator yields NOT_MEASURED for that system; RELATED / UNKNOWN is a
warning that it must not be the only evidence.

Practical order of independent backends for an SSL-supervised run: (1) orthographic ASR with unrelated weights for
content; (2) a phone recogniser from another architecture and training set (ZIPA, POWSM); (3) acoustic cues that
use no learned model (`stit.dsp_features`, Praat); (4) listening. Fine-tunes of the same SSL checkpoint
(MultIPA and the current recogniser both start from XLSR-53) are RELATED, not independent.

## 6. Added in this track (code)

- `examples/runners/zipa_onnx_runner.py`: ZIPA CTC through ONNX on CPU -> `stit.recognition/0`; refuses the
  non-commercial "ns" checkpoints by default; joins modifier pieces to their phone and keeps the raw pieces.
  Pure parts tested in `tests/test_zipa_runner.py`; calibration cells: section 7 once measured.
- `stit.independence` (section 5).
- `stit.phonetics` feature predicates: `vowel_length` and `geminate` (the existing `length` is their union and
  keeps its meaning), `labialized`, `palatalized`, `pharyngealized`, `velarized`, `breathy`, `creaky`, `rhotic`.
  They follow the same two-sided real-speech rule; a predicate existing does not make a cell usable.

## 7. Coverage matrix, version 0

Rows are what a TTS evaluation needs to measure; cells say what can be measured today and with what. "current
recogniser" = wav2vec2 XLSR-53 espeak, greedy CTC. Recall / J are real-speech values from the calibration runs
recorded so far (MEASURED on 666 read-speech recordings in 23 languages unless a different source is named);
cost is per 10 s of audio on CPU, order of magnitude.

| Dimension | Language / contrast | Evaluator | Status | Evidence, uncertainty, reason for abstention | Cost |
|---|---|---|---|---|---|
| Phone content (PER, omissions, extra material) | languages whose real-speech PER passes the floor | current recogniser | USABLE per language | real-speech floor per language; 3 of 8 panel languages failed the floor and are exploratory | ~1 s |
| Content, omissions, repetitions | any language of the ASR backend | orthographic ASR runner | USABLE where `selftest-text` cells exist | independent weights; orthography hides phone-level errors | ~1-3 s |
| Affricates | Czech, Italian | current recogniser | USABLE | recall .87 (37 tokens) / .90 (131); J .86 / .90; small token counts: only large changes detectable | — |
| Affricates | English | current recogniser | UNRELIABLE | recall .66 | — |
| Affricates | Swahili, Xhosa | current recogniser | NOT_MEASURED | 10-11 real tokens | — |
| Vowel / consonant length | Czech, English, Italian, Xhosa | current recogniser | UNRELIABLE | recall .52 / .60 / .20 / .36; an earlier larger Czech set gave .73: the cell is set-dependent, speaker-disjoint check NOT DONE | — |
| Gemination | Italian, Luganda | gap-duration cue | UNRELIABLE / development only | class-blind validation weak; forced-alignment spans one frame | — |
| Open-mid vowels | English, Italian | current recogniser | UNRELIABLE | recall .53 / .12 | — |
| Vowel quality | — | formant cue (DSP, Praat cross-check) | NOT_MEASURED | no validated cell; formants on generated speech uncalibrated | ~0.1 s |
| Clicks | Xhosa, Zulu | current recogniser | UNSUPPORTED | inventory never emits a click (recall .00 on 61 tokens) | — |
| Clicks, presence | Xhosa, Zulu | acoustic burst cue | development only | separates presence, not type; false-positive language control failed | ~0.1 s |
| Aspiration | Hindi, Zulu, Xhosa | current recogniser | UNRELIABLE | 0 kept on real speech | — |
| Aspiration | — | VOT extractor | missing (design only) | — | — |
| Ejectives, implosives | Amharic, Hausa, Zulu ... | any | NOT_MEASURED | not calibrated; candidates: Allophant attributes, burst / glottal cues | — |
| Secondary articulation (labialised, palatalised, pharyngealised) | Shona, Kabyle, Arabic ... | probes on real speech (project-specific) | partly validated, lab-only | false-alarm cells validated for a subset; predicates now in `stit.phonetics` | — |
| Phonation (breathy, creaky) | — | any | NOT_MEASURED | candidates: H1-H2 / HNR via Praat | — |
| Rhotics | Czech raised r | recogniser + spectral centroid cue | partly validated | recall .71 on a larger set, 18 tokens in the current one | — |
| Stop voicing | Spanish, Italian, Portuguese; one field corpus | positional recogniser rate; acoustic window evaluator | partly validated | two-speaker limit for the acoustic evaluator | — |
| Lexical stress | — | any | NOT_MEASURED | recognisers do not emit stress; needs duration / F0 / intensity prominence with real-speech validation | — |
| Tone | Yoruba and other tone languages | any | NOT_MEASURED | earlier F0-contour cue development only | — |
| Intonation, rhythm, speaking style | — | F0 / duration statistics, VERSA metrics | descriptive only | no decision threshold calibrated | — |
| Speaker preservation | any | speaker-verification embedding via the VERSA runner | USABLE as a reported measure | thresholds per corpus; embedding models are themselves SSL-based: check independence | ~1 s |
| Perceptual quality | any | MOS proxies via the VERSA runner | reported, never a gate | not calibrated on these languages | ~1 s |
| Truncation, early stop, trailing material | any | `stit.speech_bounds`, `ctc_tail`, `eos_margin` | development-calibrated | read-speech confirmation only | ~1 s |

### 7.1 ZIPA small (CTC, non-"ns", ONNX, CPU) on the same 666 real recordings (MEASURED 2026-12-09)

Run with `examples/runners/zipa_onnx_runner.py`, cells from `stit.phonetics.calibrate` with the unchanged
thresholds (recall >= .70, J >= .50, >= 30 marked tokens). All 666 files measured; observed inventory 128 phones.

- **Real-speech PER against the G2P references** (espeak-style labels; ZIPA writes broad IPA, so part of this is
  convention, not error): es .17, rw .22, sw .23, it .25, zu .26, en .28, sn .30, xh .30, lg .36, nl .37, ha .40,
  de .42, et .42, fr .46, pl .48, cs .52, tr .52, pt .54, ru .56, hi .59, am .60, yo .61, ko .66. With a .40
  floor, eleven languages can carry a PER comparison; Czech passes with the current recogniser (.21) and fails here.
- **USABLE cells:** rhotic in am, cs, de, en, es, hi, it, ko, nl, pl, pt, ru, rw, sn (recall .71 - 1.00);
  length and vowel length in de (.84 / .85) and nl (.89 / .94); open-mid vowels in en (.86), fr (.87), nl (.88);
  front rounded vowels in de (.81) and fr (.75); nasal vowels in fr (.76); palatalised consonants in pl (.83).
- **UNRELIABLE:** length in cs (.14), en (.06), it (.33), hi (.67), et (.40); geminates in it (.30), hi (.14),
  et (.30); open-mid in it (.18), de (.26), pt (.38), pl; nasal vowels in pt (.00); aspiration in hi (.10);
  retroflex in hi (.51); palatalised in ru (.37); rhotic in ha (.63).
- **NOT_MEASURED by construction:** affricates everywhere (no tie bar in the output: an affricate is two
  phones), ejectives (am), implosives (sn), velarised (ko): the inventory does not emit them.
- **Reading.** The two recognisers are complementary rather than redundant: the current one gives Czech and
  Italian affricates and nothing on vowels; ZIPA gives rhotics, German / Dutch quantity and several vowel-quality
  cells and no affricates. Neither measures clicks, aspiration, ejectives, implosives or Italian quantity. The
  cells of one are never used to validate the other. NOT DONE: speaker-disjoint split, fault controls,
  synthetic-domain validation; until then these cells are development-calibrated.

### 7.2 Allophant (kgnlp/allophant, CPU) on the same 666 real recordings (MEASURED 2026-12-09)

Run with `examples/runners/allophant_runner.py`; same cells, same thresholds. Lineage: fine-tuned from XLS-R 300M.
Correction (2026-12-09, independent review): an earlier version of this line said `stit.independence` reports
RELATED against XLS-R-trained systems. It does not: the tool compares declared ancestors by name, XLS-R 300M and
XLSR-53 are different checkpoints, and the verdict is INDEPENDENT. They are the same model family with overlapping
pre-training data, so treat Allophant as a second wav2vec2-family instrument, not as an independent architecture
(ZIPA is the independent one). A family-level relation in `stit.independence` is an open item.
Environment caveat: runs with newer pandas / setuptools than the release pins; a three-file smoke passed, the
authors' pinned environment was not reproduced.

**Inventory from the model's own database (language code only).** 413 of 666 files measured; 253 ABSTAINED with
"empty inventory" (am, ha, ko, lg, rw, sn, xh, yo, zu: the database has no inventory under these codes; whether
another code form resolves them is NOT CHECKED).
- Real-speech PER: sw .22, es .27, it .31, cs .32, et .38, fr .41, de .43, en .45, ru .48, nl .49, pt .52,
  tr .53, pl .57, hi .63.
- **USABLE:** it geminate (.75, J .71, 260 tokens) and it length (.70, J .68): the first instrument here that
  measures Italian consonant quantity (the current recogniser .20, ZIPA .30 / .33); hi retroflex (.71);
  cs vowel length (.71, J .60); de length (.70); de open-mid (.84), it open-mid (.79); fr front rounded (.89);
  ru palatalised (.88); rhotic in cs, es, it, pl, pt, ru (.87 - .98).
- **UNRELIABLE:** hi aspiration (.25); hi geminate (.22); en length (.19); et length (.23) and geminate (.50);
  it vowel length (.45); nl length (.55); fr nasal vowels (.47), pt nasal vowels (.62, just under); cs affricate
  (.54); de vowel length (.695, just under the unchanged .70).

**Inventory taken from the expected phones (weaker evidence: the recogniser is told what to expect).**
First run INVALID for clicks, ejectives and tie-bar affricates: ADAPTER DEFECT, not a model limit. The runner
tested membership against the training-language subset and in our spelling; the database spells clicks with
their accompaniment (`kǁ`, `ŋǁ`), affricates without tie bars, and holds ejectives only in the full table. Those
phones were dropped from the inventory and could never be emitted ("NOT_MEASURED" in that run means exactly this).
Fixed in the runner (full table, two one-to-one spelling rules undone on output, tests); after the fix a Xhosa
smoke emits `ǁ` where the reference has it. The corrected calibration is recorded below.
From the first run only the cells the defect cannot touch are kept: sn implosive USABLE (.97, J .85, 31 tokens:
the minimum count), de length / vowel length (.84), en open-mid (.82), fr open-mid (.70), ru palatalised (.83).

**Attribute tiers (utterance level, exploratory: no calibrated cell yet).** `spreadGlottis` fires in 71 % of
Hindi utterances that contain an aspirate or h (78 "+" for 199 expected tokens), 5 % in Xhosa and 0 % in Zulu;
`loweredLarynxImplosive` in 67 % of Shona utterances with an implosive, 17 % of those without (6 utterances);
`long` fires in 100 % of Italian utterances with length and in 3 of the 4 without. `click` and
`raisedLarynxEjective` never produced "+" on Xhosa (38 utterances with clicks) or Amharic (20 with ejectives),
also after the inventory fix on the smoke: the composed phone tier can emit a click, the click attribute tier
does not. A tier is a separate CTC decode, not aligned with the phones: per-token calibration of tiers needs an
alignment that does not exist yet (open item).

**Corrected reference-inventory run (third run, MEASURED 2026-12-09; the first two are superseded).** Full phone
table, database spelling bridge, prefix segmentation on the reference side (`prefix=True`). 666 of 666 measured.
Still dropped from inventories because the database has no such phone: stress marks, `ä`, `ᵻ`, nasal `ĩ ã ũ`,
`r̝̊`, `ɫʲ`, `t͡ʃʼ`.
- Real-speech PER: sw .14, es .15, it .15, fr .19, cs .19, pl .22, sn .23, en .27, ru .29, lg .30, et .31,
  tr .32, zu .33, xh .34, rw .37, pt .37, de .38, nl .39, ha .39, hi .42, am .49, ko .52, yo .53.
  These floors are flattered by the reference inventory and are NOT comparable with the other recognisers' floors.
- **USABLE (reference-conditioned):** am ejective (.73, false .11, J .62, 44 tokens); sn implosive (.97, false
  .00, 31 tokens); affricates in cs (.84), it (.96), pl (.93), sn (.97); it geminate (.76) and length (.71);
  de length / vowel length (.84); fr nasal vowels (.77), front rounded (.92), open-mid (.83); en open-mid (.82);
  ru palatalised (.87); rhotics in cs, es, it, pl, pt, ru, sn.
- **UNRELIABLE:** xh click (recall .20 on 61 tokens, false .001): the model emits a click for one expected click
  in five even when told the click is in the inventory; aspiration in hi (.40), xh (.27), zu (.23); hi retroflex
  (.62, against .71 with the model's own inventory); affricates in am (.69, just under), en (.63), yo (.66),
  de (.31); geminates in hi (.22), et (.50), yo (.07).
- **Tiers after the fix:** unchanged. `click` and `raisedLarynxEjective` never say "+"; the ejective is carried
  by the composed phone tier only.
- **Use (corrected 2026-12-09, independent review; verified in the runner).** The reference inventory is built
  PER UTTERANCE from that utterance's expected phones. When the utterance does not also contain the plain twin
  (an ejective without its plain stop, an implosive without its plain stop), the recogniser cannot emit the twin
  at all, so a hit is not evidence that the audio carried the marked phone "rather than its plain twin". The
  earlier wording of this bullet claimed exactly that and is withdrawn. Every reference-conditioned cell above is
  therefore INVALID as contrast evidence and may only be read as "the marked phone is emitted when it is almost
  the only option". The replacement is a language-level inventory that always holds both members of each
  contrast, followed by plain-twin substitution faults under that same inventory. Before any cell gates a model: speaker-disjoint split, plain-twin substitution faults (specificity under
  the same inventory), and a synthetic-domain check. Clicks stay UNSUPPORTED on every instrument tried so far
  (current recogniser .00, ZIPA none, Allophant .20).

**Segmentation note (corrected):** the split of `ᵑǀ` into `ᵑ` + `ǀ` was not a defect of `stit.phonemes`: its
`prefix` option and the segmentation contract already keep the accompaniment with the click. The phonetics cells
did not use it; `segment`, `calibrate` and `compare` now take `prefix` (off by default, existing cells unchanged).

## 8. Order of work and open items

1. Independent phone recogniser: ZIPA (non-"ns", ONNX, CPU) runner -> `stit.recognition/0`; calibrate on the same
   real-speech set; report cells next to the current recogniser's; never merge the two into one score.
2. Feature-level recogniser: Allophant runner with feature tiers; per-feature two-sided calibration; the round-trip
   mapping test of section 4.
3. A real-speech set with labels no recogniser produced (VoxAngeles or equivalent), licence checked first; without
   it every recogniser cell rests on G2P labels.
4. Speaker-disjoint re-validation of the cells that changed between calibration sets (Czech length).
5. Acoustic cues for what no recogniser emits: clicks (type), aspiration (VOT), phonation, stress, tone; each
   through `stit contrast-validate` with false-positive languages and `stit.faults` controls.
6. Not planned: copying code from unlicensed repositories; bundling GPL or non-commercial tools; using a
   backend's agreement with another backend as its calibration.
