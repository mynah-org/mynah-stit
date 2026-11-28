# Research slice: observations, calibration, self-tests and suites

Status: EXPERIMENTAL in 0.1.0 (opt-in commands `observe-text`, `selftest-text`, `suite`; schemas `/0` may
change). The stable commands (profile, validate, compare, gate, universe, ...) do not depend on anything here.
Classification of each part: docs/capabilities.md.

## Why

STIT's release checks verify data and training integrity. Evaluating what a speech model actually does (does it say
the whole sentence, does it realise a contrast, did a checkpoint regress) needs evaluators, and every evaluator is a
measuring instrument with its own blind spots. This slice adds the smallest machinery that makes those blind spots
explicit and machine-checked:

    artifacts (wav, transcripts, IPA)  ->  observations  ->  calibration  ->  suites  ->  report / exit code
                                          stit.observation/0  stit.calibration/0  stit.suite/0  (stit.report/1)

The method it serves is measurement-driven: observe, measure, diagnose, form hypotheses, intervene, verify. Finding
a defect in a model that looked good is a successful outcome of an evaluation, not a failure of it. No aggregate
quality score is produced; every number stays attached to its item, language, feature, evaluator and calibration.

## Contracts

**Observation** (`stit.observation`): one JSON line per item and measure: item key, system, evaluator identity (name,
version, weights sha256, config sha256), measure, value, unit, status `MEASURED | ABSTAINED | ERROR`, reason, scope
(lang, feature, condition). An evaluator may abstain; an abstention is counted, never dropped, and never a pass.

**Calibration** (`stit.calibration`): one cell per evaluator identity, measure and scope, holding the tests the
evaluator passed or failed. The status is derived from the tests: no tests means `not_tested`, any failed test means
`rejected`, otherwise `validated`. A calibration of another version or configuration of an evaluator does not carry
over. Test names in use:
- `clean_fp`: false-positive rate on items known to be clean (real recordings);
- `sensitivity`: detection rate of a planted fault of declared strength (`stit.selftest`);
- `real_speech`: for recognisers, keeps the marked member and does not invent it on the plain one (from
  `stit.phonetics.calibrate`);
- planned: `wrong_label` (the score must collapse or flip when the expected labels are permuted),
  `unseen_speaker` and `unseen_word` (performance on speakers / words disjoint from the calibration set).

**Suite** (`stit.suite`): declarative tests: measure, evaluator, grouping, thresholds, paired comparison, minimum n,
maximum abstention, missing-item policy, and the calibration tests the evaluator must have passed (`needs`). Every
row keeps the full denominators: attempted, measured, abstained, error, missing. A row is `NOT_MEASURED` when the
evaluator is not calibrated for that scope, when too few items were measured, or when too many abstained. The
paired comparison uses the exact McNemar test on discordant items and fails only with significance; an
unsignificant increase is a WARNING (not enough discordant items to tell). The suite also sums the calibrated
clean false-positive rates of its checks against a declared budget: four independent checks at 2 % each flag about
8 % of clean items together.

## First evaluator family: content from transcripts (`stit.content`)

Deterministic, stdlib only, on any recogniser's transcripts:
- `tail_missing`: the reference after the last run of at least three matched characters is at least 80 % deleted
  and is at least 15 % of the reference; the head must be readable (error rate <= .5), otherwise ABSTAINED.
- `prefix_truncation`: the older rule (a strict word prefix holding at most half of the reference), kept to show
  what it misses: a 30 % cut is invisible to it.
- `tail_repeat`: the transcript ends with an n-word sequence said twice that the reference does not repeat.

Measured on one project's evaluation set (real recordings of 21 languages, a public read-speech corpus, one
recogniser): 0 false positives on 336 real transcripts; planted cuts of 10 / 20 / 30 % detected 16 / 84 / 92 % of the
time. These numbers are properties of that recogniser and corpus, which is exactly why they live in a calibration
cell and not in the code.

Negative findings kept on purpose:
- A first version measured the missing tail as "the longest reference suffix that is >= 80 % deleted". A short
  transcript that matches nothing then turned the whole reference into a deleted suffix and read as a 100 % cut.
  The unit tests caught it; the head is now anchored on recognised content.
- A duration prior (median seconds per character of the real recordings) is too loose to detect partial cuts and
  flags correct clips of slow-speaking languages.
- An audio end-energy cue sees a cut only about 45 % of the time: auxiliary evidence, not a detector.
- A text-level self-test measures the evaluator's logic, not the recogniser's behaviour on faulty audio, which may
  complete or hallucinate a missing end.

## External evaluators: runners

The core never imports a model. An external evaluator is a runner: any executable, in its own environment, that
reads an items file and writes observations:

    runner --items items.jsonl --out observations.jsonl [--config runner.json]
    items.jsonl:        {"item", "system", "lang", "condition", "audio", "ref_text", "ref_ipa", "prompt_audio", ...}
    observations.jsonl: stit.observation/0, one line per item and measure (ABSTAINED / ERROR with a reason)

The runner records its identity (name, version, weights sha256, config sha256) in every observation. Licences
travel with the runner: a non-commercial model stays non-commercial when it runs out of process. A runner that
cannot judge an item must abstain rather than guess. Planned reference runners (examples, not dependencies): an ASR
runner that writes transcripts and the content observations; a phone-recogniser runner for `stit.phonetics`; a
speaker-embedding runner; a language-identification runner.

A first prototype wraps VERSA (`examples/runners/versa_runner.py`, README next to it): a whitelist of metrics
whose code and weights licences permit commercial use (Silero VAD, RawNet3 speaker similarity, MCD / F0, OWSM v4
spoken LID, faster-whisper as a second recogniser, UTMOS as a proxy), a pinned VERSA commit and model revisions,
the weights sha256 in the identity, and every item VERSA skips or fails on reported as ERROR with a reason.
Input audio is checked before any evaluator sees it (unreadable, implausible sample rate, NaN / inf: ERROR; empty,
too short, silent, DC offset, clipped, too little active signal: ABSTAINED), because VERSA itself scores a 0.05 s
tone. An optional result cache reuses a VERSA result only for the same metric identity and the same input bytes
(sha256), so a rerun on unchanged inputs (the real-speech baseline, an already scored checkpoint) costs only the
hashing. Calibration cells from this
runner are development material: none supports a gate yet.

MCD and F0 distances depend on how two recordings are time-aligned. The default backend is a direct runner
(`examples/runners/direct_runner.py`, VERSA's WORLD / SPTK recipe with an exact DTW, `mcd_f0:exactdtw`); VERSA's
own scores use fastdtw, whose error depends on the pair type, and are kept for sampled parity checks only
(`versa:mcd_f0:fastdtw`, role `parity_check`). The alignment is part of the evaluator identity, and the
calibration lookup refuses approximate or undeclared alignments, so approximate and exact scores are never mixed.
A faster DIO F0 backend has its own identity and calibration (screening only).

## Towards a phonetic capability atlas

A reusable, per-language record of what can be measured and what has been measured, generated from the registry
and the suite reports rather than written by hand:
- phenomena per language (shared ones such as vowel length or stress, language-specific ones such as Czech ř or
  Yoruba tone), with the expected linguistic representation and the expected acoustic realisation;
- independent references: real-speech datasets and annotations, with licences;
- evaluators and their calibration cells (validated, rejected, not tested), with sensitivity and false-positive
  rates;
- training exposure of each phenomenon (from the data checks STIT already runs);
- model measurements: capability, generalisation (unseen words / speakers), regression between checkpoints;
- explicit gaps: every phenomenon without a validated evaluator is listed as NOT MEASURED.

The aim is to evaluate many languages systematically without relying on a person who knows each of them: human
listening becomes targeted calibration (labelling the gold tokens an evaluator is validated on) and ambiguity
resolution (the items an evaluator abstains on or disagrees about), not the regression test itself.

Links between a model regression and an upstream property (exposure, label noise, preprocessing) are hypotheses
until an intervention verifies them; reports keep them in the hypothesis section.

## Independent review and what changed (first increment)

An independent review of the first implementation found five blockers, all demonstrated on the slice's own first
application, and all fixed with a regression test each:
- abstained and missing items counted as non-failures, and the paired comparison dropped them: an evaluator that
  could not read 19 % of the outputs let the system PASS. Now `abstain_as` / `missing_as` default to "failed" (an
  untranscribable or missing output is a failure of the system; "unknown" gives rate bounds), and the comparison
  reports the full state table of every attempted item;
- one pooled calibration cell validated every language, although several languages fail on their own: cells are
  now per language, pass on exact interval bounds (0 false positives in 12 clean items bound the rate only below
  ~26 %, so small sets stay rejected until more clean data exist), and a pooled cell covers only the languages it
  was computed on; a pooled suite row needs a usable cell for every language in it;
- the text-level sensitivity is the inverse of the detector, so it is a ceiling for the pipeline, not a floor: the
  test is named `sensitivity_text`, and a suite that needs an audio-level test cannot be satisfied by it. Each
  pooled cell also records the faults the check is blind to (a replaced end, a loop: detected 0 times);
- the evaluator identity omitted the recogniser: `upstream` (recogniser, normaliser) is now part of the identity
  and of the calibration key, observing requires it, and mixed or mismatched identities give NOT_MEASURED;
- seeds of one text and voice were treated as independent: the comparison runs an exact sign test over units
  (clusters), and per-language rows can be declared `descriptive` (reported, not deciding).
Also: NaN / inf values are rejected, rate tests refuse non-boolean values, a registry's status is re-derived from
its tests on load, and equally specific cells are an ambiguity, not a file-order accident.

Open from the review: an audio-level self-test (cut real recordings, run the same recogniser), a numeric
companion measure for replaced ends (error rate of the reference's last fifth), a prefix-based alignment that does
not depend on tie-breaking, digit / number normalisation, held-out calibration items disjoint from the evaluated
ones (checked with `stit partitions`), and reusing `stit.universe` for the attempted-item format.

## Second review (closure) and what changed

- Schemas are back at `/0` (`stit.observation/0`, `stit.calibration/0`, `stit.suite/0`, `stit.fault/0`): they are
  experimental and have already changed; nothing is frozen until a second evaluator family has gone through them.
- A paired comparison can no longer PASS without evidence: 0 discordant units in both directions is INCONCLUSIVE,
  and with a declared `compare.margin` the verdict comes from a 95 % interval of the per-item increase,
  bootstrapped over units: PASS only when the whole interval is under the margin, FAIL when it is entirely above,
  otherwise INCONCLUSIVE. INCONCLUSIVE blocks like NOT_MEASURED (it is reported as such, never as a defect).
- The attempted-item loader keeps the statistical `unit`; a pooled `*` calibration cell covers only the languages
  it lists (a cell that lists none covers none).
- Open (disclosed in the review): ERROR items and the "unknown" policy leave the comparison; per-language cells
  need about 183 clean items each for a two-sided 2 % bound; development / calibration / evaluation partitions are
  not yet checked in code; four regression semantics exist across gate / suite / phonetics / contrast; contrast
  cells carry no data or code hashes; fault records lack the output hash.
- Disclosure: the acceptance rule of `stit.contrast`'s wrong-label test was changed after seeing the first
  real-speech result it was applied to, and a numeric tail threshold was chosen on the audio-level held-out set;
  both results are development results until confirmed on data that played no part in choosing them.

## Gross content failures and the per-language decision (`stit.gross`, `stit.robust`)

- **Frozen definition** `gross_content_failure` v1 (`stit.gross.DEFINITION`, sha256 pinned by a test): a scored item
  (audio present, recogniser measured) with CER >= 0.5. Chosen on historical development sets only (10,920 items, 21
  languages): the per-bin count falls through [.5, 1) and rises again at >= 1, 1.9 % of items are >= .5 and 97 % of
  those also have WER >= .8. Gross failures are mostly per-generation events (130 sentences gross in some
  observations only, 3 in all). A change is a new version.
- **Denominators.** Unconditional CER / WER over every attempted item: missing audio and generation failures are
  scored as an empty hypothesis (CER = WER = 1) and also counted in their own rates; evaluator abstentions and errors
  are not model results, are excluded from every mean and counted separately (the paired core's unequal-abstention
  bound then applies). Gross, tail and partial-content rates are separate rows. Conditional CER / WER over the
  non-gross items is DESCRIPTIVE. Rows per language, per subgroup and pooled; the pooled row never replaces them.
- **Decision.** Per language a paired mean-CER row (CER capped at 1, sentence units, margin) and a paired binary
  gross row (exact sign test over sentences whose gross count changed; FAIL only on a significant increase). FAIL is
  confirmed only with >= 20 sentences and a calibrated evaluator; the same evidence below 20 sentences or uncalibrated
  is INVESTIGATE; PASS needs >= 20 sentences, calibration, an optional MDE80 bound and no FAIL evidence. A confirmed
  per-language FAIL makes the overall verdict FAIL whatever the pooled row says. Since the owner decision of
  2026-11-27 these rules apply only with `confirmatory=True` (no method is calibrated); suites use the tolerance
  screening below.
- **Simulated on real per-sentence CER** (one lineage, one recogniser; no interval method is calibrated per language):
  at a true change equal to the margin, rows with >= 20 sentences FAIL 1.9-5.9 % with the t interval and false PASS
  2.0-7.8 % (nominal 2.5 % each), up to 22-24 % FAIL in the worst language; Hall / BCa / bootstrap-t are worse; the t
  interval with the unit sd floored at the A/A seed-noise sd (`t_floor`) gives 0.01-2.9 % / 0.03-4.7 % (worst
  language 10-13 % FAIL). 12-sentence rows FAIL 8 % at the margin (worst 36 %). The gross row FAILs <= 0.02 % per
  language on A/A and full-set nulls and 55-89 % at a 20 % per-item gross rate. Point-estimate warnings are opt-in:
  at 1 x margin they send most null 21-language evaluations to INVESTIGATE.

## Engineering tolerances, priority warnings and E1 (`stit.tolerance`)

Owner decision, 2026-11-27: gross content failure stays a separate metric next to unconditional CER / WER (gross
failures are never removed from the CER / WER denominator); CER >= .5 (`gross_content_failure` v1, hash unchanged) is
the frozen operational ASR-based definition and is never equated with a confirmed acoustic failure.

- **Profile** `content_engineering_tolerance` v1 (`stit.tolerance.PROFILE`, sha256 pinned by a test), labelled
  `status: engineering_tolerance, not calibrated`: CER +.01 macro / +.03 per language; gross rate +.01 macro / +.03
  per language (absolute); macro = unweighted mean of the per-language changes. These are owner-proposed tolerances
  for investigation, not calibrated statistical thresholds.
- **Priority warnings** at 2 x the tolerance (point change), per language and macro, for CER and gross rate: suite
  level WARNING, non-blocking.
- **No statistical verdict from uncalibrated intervals.** Rows keep the interval and what it would say (`would_be`:
  PASS-evidence / FAIL-evidence / INCONCLUSIVE) with status `NOT_CALIBRATED` (new level: neither a pass nor a block,
  exit code 0) or `INVESTIGATE` (FAIL evidence, non-blocking WARNING). `"kind": "content"` suites never emit PASS,
  FAIL or HOLD; the earlier margin / warning keys are refused. `gross.language_status` / `decide` keep the confirmatory
  rules behind `confirmatory=True` for a future calibrated method; by default FAIL -> INVESTIGATE, PASS ->
  NOT_CALIBRATED. Measurement defects still block: no sentence measured in both systems, or a baseline evaluator that
  differs, is NOT_MEASURED.
- **Not established.** Rows below 20 sentences and the languages a power study showed blind at the warning level
  (`POWER_NOT_ESTABLISHED`: hi, rw, am on the current sets) are marked NOT ESTABLISHED; they are still reported and can
  still warn, and are never described as passed.

**E1, stated explicitly:** the .03 per-language tolerance is an engineering tolerance pending further validation, not
an empirically established universal threshold. Its original derivation is NOT RECOVERABLE. Four questions are kept
apart and none is derived from another:

| question | what it is | evidence that exists | what is missing |
|---|---|---|---|
| margin selection | the largest worsening the owner accepts (a product decision) | owner-proposed values (2026-11-27); no recorded derivation of the earlier .03 | a product / listening argument for each value; per-language validation |
| measurement uncertainty | how far a measured change can sit from the true change for fixed systems (sentence sampling, recogniser) | SIMULATED on real per-sentence CER: t / t_floor rows over- or under-cover per language (coverage .86-.96 / .93-1.0; worst language up to 26 % FAIL at the margin) | a calibrated per-language interval; a second recogniser; more sentences |
| training variability | how much two trainings / seeds of the same recipe differ | A/A seed replays on the final sets (per-language unit sd, used as the `t_floor` floor); +.03 per-language CER rule false-alarms in 6-9 % of A/A cells | independent training reruns (not only decoding seeds); a floor for new languages |
| statistical power | the smallest change a row detects at its size | SIMULATED: FAIL .45 at +.05 / .76 at +.08 per language; hi (12 sentences), rw / am cannot see +.10 | larger per-language sets (>= 30-40 sentences); a power study per new set |

### Candidate profile v2 for gross-rate warnings (not the default)

`stit.tolerance.PROFILE_V2` (`content_engineering_tolerance` v2, sha256 pinned by a test) is a candidate pending owner
review; v1 stays the default and is unchanged. In 0.1.0 its sha256 is `d58c0e42…19be0d`: the pre-release research
builds recorded `bc696767…dddb6`, and the only difference is the wording of the `source` field (an internal reference
was removed before any release use). A record made with the old hash refers to the same rule. It keeps every v1 tolerance, the 2 x warning multiple, the CER rows and
the frozen gross definition, and adds one rule for gross-rate priority warnings (per language and macro): the point
change must exceed 2 x the tolerance AND the **net clustered gross count** must be at least 3.

- Net clustered gross count (`tolerance.gross_net`): over item pairs with a model result in both systems, per text
  cluster the candidate's gross items minus the baseline's; the count is the clusters with a positive sum minus the
  clusters with a negative sum. A cluster is the row's `text_cluster` when every row carries one (for example the
  source sentence of a translation set, so translations of one sentence count once in the macro row), else its unit
  (a sentence within a language; its seeds and voices are items of one cluster). With cluster = unit it equals the
  gross sign test's units worse minus units better. The raw item difference (`net_items`) is reported next to it.
- A suppressed warning never removes information: the row keeps `change`, `interval95`, `would_be`, `point_warning`
  (the 2 x point rule alone), `net_gross` and `warning_suppressed` (the reason); the screen lists
  `suppressed_warnings`. Gross failures stay in the CER / WER denominators under both profiles.
- Select it with `profile=tolerance.PROFILE_V2`, or `"tolerance": "content_engineering_tolerance/2"` in a content
  suite test.
- SIMULATED, pre-registered, v1 and v2 on the same draws (9 worlds x 20 scenarios x 400 whole 21-language
  evaluations, real per-sentence CER of one lineage plus one synthetic world): v2 lowers the null rate of evaluations
  with at least one gross-rate warning from .512 to .289 (mean of 8 null worlds; -68 to -82 % in the A/A and full-set
  worlds, 0 to -39 % in the close-pair worlds, where the null warnings already come from >= 3 sentences), and the
  false gross warning per row from .036 to .020. It costs power where an item is a sentence (one seed, one voice):
  a 2 x regression is warned .66 -> .38 (12 sentences x 2 voices) and .66 -> .43 (24 x 1), a 3 x one .74 -> .51; rows
  with 2-4 items per sentence lose <= .03. One language regressed by 3 x is missed .245 -> .369 (pooled over worlds
  and targets); wrong-language gross flags fall .53 -> .35. Macro gross warnings and every CER row are identical.
  Consequence: in single-item rows v2 behaves like a point threshold of 3 / n sentences (.125 at 24 sentences),
  not 2 x the tolerance.

## Three classes of rows

Every row the slice emits belongs to exactly one class, and the class is written into the row:

| class | what it is | outcomes | blocks? |
|---|---|---|---|
| deterministic contract (`deterministic_contract`) | a fact about the inputs that holds or not without sampling: missing audio / output for an attempted item, manifest integrity, evaluator identity (a baseline evaluator that differs, several identities), a usable calibration record, runner errors, minimum measured items, abstention share | PASS / FAIL for a test declared `"class": "contract"`; NOT_MEASURED for a violated measurement contract | yes (FAIL, NOT_MEASURED) |
| engineering tolerance (`engineering_tolerance`) | an owner tolerance on an observed value: a suite test's `max_rate` / `warn_rate` (default class of a rate), the `stit.tolerance` content profiles | PRIORITY_WARNING / INVESTIGATE (level WARNING), WITHIN_TOLERANCE or NOT_CALIBRATED (level NOT_CALIBRATED); `would_be` keeps the threshold verdict | no |
| statistical inference (`statistical_inference`) | a paired comparison (`stit.paired`: sign test, interval, margin) or an interval-based content row | uncalibrated (default): core FAIL -> INVESTIGATE, core PASS / INCONCLUSIVE -> NOT_CALIBRATED, `would_be` = the core verdict, interval kept; confirmatory only with `compare.confirmatory: true` and a `compare.calibrated_by` reference | no, unless declared confirmatory with a calibration reference |

A contract must be a deterministic measure: a detector with false positives (a tail detector, a recogniser threshold)
is never a contract, even at `max_rate: 0`. As of 2026-11-27 no statistical row of the slice is calibrated, so no
suite row infers a confirmatory PASS / FAIL / HOLD from an interval or a sign test.

## Not yet done

- `wrong_label`, `unseen_speaker` and `unseen_word` tests; acoustic evaluators (a first one, for Czech ř, is the next
  step); numeric measures in suites (only boolean so far); runner reference implementations; the atlas generator.
