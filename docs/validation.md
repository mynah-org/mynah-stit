# Validation (2026-11-26)

## Unit tests (VERIFIED)

72 tests. They use synthetic fixtures only: sine-tone "speech" islands in silence, written to a temp dir. They cover:
- known silence;
- clipping;
- long-recording windows;
- the alignment rules;
- missing audio with latents;
- an unreadable file;
- duration mismatches;
- schema errors;
- train/valid overlap;
- a late aligner (+0.5 s, +1.0 s);
- internal pauses (INFO only);
- no-cut rows;
- latents in the validation manifest;
- exposure shares;
- the cache (hits, and invalidation on a new mtime);
- parallel runs equal to serial ones;
- the read-only guarantee;
- KS, PSI and robust outliers;
- gates (PASS, FAIL, NOT_MEASURED, light level);
- telemetry;
- phoneme segmentation, coverage and collapse;
- CLI exit codes (usage errors exit 3, never the HOLD code 2);
- latents headers: good, frame mismatch, truncated, missing key, unreadable, missing;
- the EOS correction proposal: the source tool's fixtures, end to end on audio, never writing the manifest;
- lock / verify in the three asset modes, a same-size rewrite, an appended line;
- export-worst JSON, clips and the no-overwrite rule;
- byte-identical JSON across runs, workers and cache; a cache of another schema ignored;
- text / json / md output and the "Next step" line;
- evidence classes (a hypothesis can never carry a blocking level);
- the supervision funnel: stage order, drops, share shifts, a lost group, the reference stage;
- the Pocket EOS-positive rule: single-row batch, tied maxima, mixed lengths, padded T, completed and cropped
  targets (a positive on a crop is FAIL), empty rows, telemetry `batch` events;
- attempted universes: missing results as failed or unknown (bounds), results for unattempted items refused,
  overlap on the completed universe;
- partitions: shared normalised text and shared clip are FAIL, unchecked fields WARNING;
- EOS margins: crossing time, censoring of stopped peaks, censoring above the decoder threshold, no-output and
  unverified items kept in the counts (with a WARNING and an upper bound), a stop just before the verified end kept
  in the margin denominator, the length-trend hypothesis;
- matched-item McNemar (exact binomial) and the overlap WARNING whenever no attempted list is given.

## Accounting and supervision checks on real artifacts (MEASURED, 2026-11-26)

Inputs: the archived outputs of the source project's EOS work (case studies 1 and 2): a loader replay of 1000
training batches, per-item evaluation results of four runs (two fix replicas, two controls, raw and EMA), and the
fit / calibration / final item sets of the head refit. Read-only, CPU only, from a source copy of this repository;
every negative control was built by perturbing a copy. Only JSON summaries left the host.

| check | positive control (real data) | negative control (perturbed copy) |
|---|---|---|
| `eos-positives` | 1000 batches, 32,000 rows: 1,045 missing positives, identical to the replay's own accounting in total, per language (21) and per length bucket (6); HOLD on the long buckets | all-complete batches padded by one frame (the fix): 0 missing, PASS. The longest row of 10 batches marked cropped and padded: 10 `cropped_positive`, FAIL (exit 1). The same crops unpadded (upstream): 10 `cropped_no_positive`, no FAIL |
| `supervision` | sampled → eos_positive from the same batches: HOLD on the ≥ 20 s bucket (share ×0.10 of its sampled share) | every zu row removed from the last stage: `supervision.lang_unsupervised` FAIL for zu |
| `universe` | 8 runs over 336 attempted items, one item without audio in every run: e.g. 20 / 336 = .0595 against .0567 over results only; the source tool reported n = 335 | 5 capped items deleted from a result file: rate stays .0595 (results only: .042), WARNING `universe.missing_results` = 6. A result for an unattempted item: exit 3 with the offending key. `--missing-as unknown`: bounds [.0565, .0595] |
| `gate --overlap` (McNemar) | the same per-item cap files as the source project's paired analysis: all 12 pairs (raw and EMA, +1000) give identical discordant counts and identical exact p to 3 decimals (e.g. 9 / 29, p = .002) | 5 capped items dropped from one run, no attempted list: the pair shrinks to 330 items and p falls from .00075 to .00004 (a false gain), with `overlap.universe_incomplete`; with `--attempted` the original counts come back. Runs that lose the same item: `overlap.universe_unchecked` |
| `partitions` | fit / calibration / final of the head refit (African 364 / 336 / 168, European 196 / 224 / 168) on text and clip: PASS, 0 shared | one fit item copied into final: FAIL on text and clip. A calibration sentence re-cased, re-punctuated and given a new clip path: FAIL on text. Default fields (the sets record no voice prompt): WARNING `partition.field_missing` |
| determinism | `eos-positives` and `partitions` reports byte-identical across two runs | |

`eos-margin` was run on real per-step logits afterwards: see "`eos-margin` on real free-running logs" below (an
accounting check; the speech ends there are single estimates). The source tools' own outputs disagreed on one item's cap flag in two of the eight runs;
the comparison above used one tool's files for every run.

`tests/test_pocket.py::test_cut_matches_the_upstream_rule_and_rng_sequence` compares the prompt-cut
re-implementation with a reference copy of the upstream function on 2000 random alignments. It checks that both
make the same cuts and the same number of RNG draws.

## Parity with the source tool on real manifests (MEASURED)

Setup:
- `stit validate --profile pocket_tts_phonemic --per-lang 300 --seed 0`, run on the training manifests of the two
  published lines: 14 European languages (90,650 lines) and 7 African languages (56,210 lines).
- Reference: the source project's `eos_probe.py data` outputs for the same manifests. That tool calls the trainer's
  own loader functions with the same settings: the first 300 aligned lines per language in manifest order, seed 0,
  20 ms frames, −35 dB below the window's peak.
- Read-only, CPU only, under `nice`, in a separate virtual environment on the host that holds the data.

| manifest | languages | values compared | identical | max abs difference |
|---|---|---|---|---|
| European line | 14 | 182 (13 keys × 14) | **182** | 0 |
| African line | 7 | 91 (13 keys × 7) | **91** | 0 |

Every per-language value is bit-identical after rounding:
- trail kept p50 / p90;
- the shares above 0.5 s and 1 s;
- keeps-file-end and no-cut;
- speech within 0.5 s after the end;
- the late-end median and the early share;
- internal pauses > 1 s;
- the target p50.

This includes the prompt-cut draws: the RNG sequence is replicated, not approximated. The reference shares the
energy method (`np.float32` frames, the same floor), so this parity checks the re-implementation of the target
rules. It does not independently validate the energy method; that would need listening or a trusted VAD
(NOT VERIFIED).

Runtime (wall clock, 4 worker processes, rows on local disk):
- `validate`, 4,143 rows: 5.5 s;
- `validate`, 2,100 rows: 2.2 s (2 workers);
- `profile` with full audio statistics, 30 rows per language: 2.8 s.

## Integrity over every row of a real manifest (MEASURED)

Setup:
- `stit profile --no-audio --require-alignment` on the precomputed-latents manifest of the run that historically
  never trained its African rows: 135,960 lines, 107,733 unique utterances, all with `latents_file`.
- Header checks of every row, plus a check that every latents file exists.

Result:
- 12.9 s with 4 workers, verdict PASS (0 missing audio, 0 unreadable, 0 unaligned).
- The audio was copied to that host after the incident, so the historical failure no longer reproduces there.
- Reproduced instead, without touching any data: 20 rows of the same manifest, written into the sandbox with
  their real latents files and their audio paths pointed at a directory that does not exist.
- Result: `integrity.audio_missing_with_latents` FAIL for all 7 languages, verdict FAIL.

## Known historical patterns reproduced (MEASURED, energy-based)

- **Common Voice late-end bias.** Aligned end − energy end median +0.45 / +0.48 / +0.48 / +0.37 / +0.54 s for cs /
  et / ru / tr / lg. These are HOLD at the 0.30 s threshold. MLS languages are −0.06 to −0.13 s (PASS).
- **Long FLEURS rows keeping more than 1 s in the target.** ko 30.3 %, yo 25.7 %, zu 41.3 % (HOLD). ha 6.7 % and
  sw 4.0 % (WARNING / PASS).
- **Turkish rows without a valid prompt cut.** 26.3 % of the first 300 lines (HOLD). The source project measured
  21.9 % over the unique rows of a later mix; this is a different sample, so the two do not contradict each other.
- **Internal pauses > 1 s.** de 20 %, fr 24 %, pt 18 % (MLS book reading). Reported as INFO, never as errors.

## Release checks for 0.1.0 (MEASURED)

All runs read-only on the data, CPU only, under `nice`, from the built wheel installed in a separate virtual
environment on the host that holds the data; outputs only in a scratch directory.

**EOS correction proposal: parity with the source tool's plans.** `stit eos-fix` on the first 600 and the first
5,000 lines of the unified 21-language precomputed-latents training manifest, compared row by row with the source
project's `eos_target_fix.py plan` output for the same manifest. Values compared per row: decision, reason, est, new
end, old end, shift, word, word index, end class.

| parameters | lines | unique rows compared | values compared | identical | rows to modify, stit / source |
|---|---|---|---|---|---|
| **v2, current defaults** (50 dB, 0.25 s, 0.2 s, 30 dB) | 600 | 599 | 4,873 | **4,873** | 84 / 84 |
| **v2, current defaults** | 5,000 | 4,903 | 39,817 | **39,817** | 623 / 623 |
| v1, superseded (45 dB, 0.15 s, 0.2 s, 30 dB) | 600 | 599 | 4,920 | **4,920** | 131 / 131 |
| v1, superseded | 5,000 | 4,903 | 40,175 | **40,175** | 1,008 / 1,008 |

Why v1 was superseded (MEASURED by the source project, not re-run here): an ASR truncation check of old / new end
pairs found a few plausible real word-end cuts with 45 dB / 0.15 s. With 50 dB / 0.25 s, 39,071 of the 328,546
lines of the full manifest change, and a 336-pair ASR check shows end losses at noise level (7 with the new end vs
11 in the opposite direction).

The unit tests reproduce the source tool's own `decide()` fixtures (with the explicit v1 parameters they use) and
check the v2 defaults, including a weak tail 37 dB below the peak that v1 misses and v2 keeps (late end corrected, good end kept, weak
fricative tail kept, a last word that is itself quiet never cut, unaligned final number skipped). The parity checks
the re-implementation of the rule, not whether the proposed ends are right: that needs listening and ASR (NOT
VERIFIED).

**Latents integrity.** `stit profile --no-audio --require-alignment --latents-frame-rate 12.5` over every row of the
weighted training manifest of the same mix: 328,546 lines, 107,733 unique utterances, 107,733 latents headers read
and checked; verdict PASS, 0 missing, unreadable, truncated or mismatched. (Correction 2026-11-27: an earlier
revision gave 135,960 lines, which is the unweighted union manifest; the run used the weighted one. Run time and
memory are in "Resource measurements" below, with their conditions.) On
the first 3,000 lines, frames − duration x 12.5 lies in [−1.0, 0] (the encoder floors), inside the 1.5-frame
tolerance; a latents file of another utterance differs by tens of frames.

**Lock / verify.** `stit lock --assets stat` of the training and validation manifests (215,658 referenced files)
and `stit verify`: PASS. `--assets sha256` on a 200-row subset (400 files): PASS; the same lock
against a copy with one appended line: exit 1 (`lock.manifest_changed`).

**Export for listening.** `stit export-worst --n 5 --proposal` on the first 600 lines: worst rows for
`trail_kept` and `late_end_bias` in 21 languages and the largest proposed shifts in 11 languages, with listening
windows (JSON only; no clips were written).

**Byte-identical reports.** `stit validate` and `stit eos-fix` run twice on the first 600 lines (4 workers, then 1
worker): `cmp` identical. The same property is a unit test for `profile`, `validate` and `eos-fix` (with and
without the cache and the process pool).

**Packaging (VERIFIED, local).** `python -m build` gives an sdist (with tests, docs and examples) and a pure-Python
wheel. The wheel, installed with its `test` extra into a fresh virtual environment, passed the 48 tests of that
release (72 at the pre-publication review, same four interpreters) against the
installed package on Python 3.9.25, 3.10.0 (pytest resolved to 8.3.5 by the pin), 3.11.14 and 3.12.13; the `stit`
entry point runs on each.

## Tokenizer coverage (MEASURED, after 0.1.0 review)

`stit phonemes --tokenizer` on the full IPA training manifest of the unified 21-language mix (no audio read; time and
memory in "Resource measurements"):
- With the published 4,000-piece phonemic Unigram tokenizer (byte fallback on), the characters without a piece of
  their own are ˈ ˌ ø ɵ ̝ ɳ, plus ¨ in one utterance. These are exactly the six characters the source project had
  found read through byte fallback and later added as new pieces (HOLD in 14 languages, WARNING in 1).
- With that extended 4,006-piece tokenizer: only the stray ¨ remains (WARNING, 1 utterance).
- With the orthographic English base tokenizer, 71 IPA characters have no piece of their own (HOLD in all 21
  languages). That is the expected result for a tokenizer that was never meant for IPA.

## `eos-margin` on real free-running logs (MEASURED 2026-11-27, accounting check)

**Inputs.**
- The source project's per-step stop logits (the CFG-combined logit the decoder thresholds), as written by its
  evaluation tool.
- 168 attempted African clone items of an independent final set (seed 5), for two checkpoints of one lineage:
  - the regressed parent;
  - the same weights with the refitted EOS head (case study 1).
- The speech ends are the project's **single energy estimates**, passed as `speech_end`. That breaks the input
  contract (a verified end needs two agreeing estimates), so this run checks stit's accounting against the project's
  own counts, not the ends.

| checkpoint | project: capped / stops before the end | stit: attempted / capped / premature | stit: end margin < 0 | verdict |
|---|---|---|---|---|
| regressed parent | 33 / 0 | 168 / 33 / 0 | 68 items | WARNING (`eos.end_margin_below_threshold_lang`, per language) |
| refitted head | 0 / 0 | 168 / 0 / 0 | 0 | PASS |

- Capped and attempted counts are identical to the project's.
- The regressed checkpoint is the positive control: low margins at the estimated end, concentrated in the long
  buckets (10–15 s: 27 of 53 items below 0).
- The refitted head is the negative control: every item crossed within the window, 0 below 0.

## Resource measurements (MEASURED 2026-11-27)

Reproducible measurements of one setup, not performance guarantees: time depends on storage, page cache, CPU and
manifest shape, memory mostly on manifest size and word alignments.

**Setup.**
- Hardware: aarch64, 20 cores (10 Cortex-X925 + 10 Cortex-A725), 121 GiB RAM, data on a local NVMe SSD; Linux 6.17.
- Software: stit 0.1.0 (commit 99c165d) installed from source into a fresh virtual environment; Python 3.12.3,
  numpy 2.5.5, soundfile 0.14.0, cffi 2.1.1.
- Run under `nice -n 19`, CPU only, read-only on the data, outputs in a scratch directory.
- Timing and peak memory by GNU `time` (wall, user, sys, max RSS).
- Data: the weighted training manifest of the 21-language mix (328,546 lines, 393 MB, 107,733 unique utterances
  with word alignments, one latents file each), its IPA twin (328,546 lines) and a 192-line validation manifest.
- **Cache conditions:** without root the page cache cannot be dropped. "Run 1" is the first read of these files on
  that day, after other jobs had used the host. "Run 2" follows immediately (warm cache). Nothing was cached by
  stit itself (`--cache` not used).

| command | workers | run 1 wall | run 2 wall | max RSS |
|---|---|---|---|---|
| `profile --no-audio --require-alignment --latents-frame-rate 12.5 --no-rows` (107,733 latents headers) | 4 | 40.9 s | 15.5 s | 2.9 GB |
| same | 1 | 18.3 s | 18.3 s | 2.9 GB |
| `lock --assets stat` (2 manifests, 215,658 referenced files) | — | 4.8 s | 4.6 s | 0.26 GB |
| `verify` of that lock | — | 1.6 s | 1.6 s | 0.15 GB |
| `phonemes --tokenizer` (4,006 pieces, 328,546 IPA lines) | — | 22.1 s | 22.1 s | 2.3 GB |

- The four-worker run 1 was the first one to touch the latents headers; the single-worker runs came after it, so
  they read from a warm cache. With a warm cache, four workers are 1.2× faster than one, because the run is
  dominated by loading the manifest.
- The report of the four-worker run is byte-identical to the single-worker one (`cmp`).
- Memory is dominated by the loaded manifest: about 2.9 GB for 328,546 lines with word alignments. Use `--limit` /
  `--per-lang` on small machines.
- Earlier figures in this document and in `architecture.md` ("18 s with 4 workers", "about 3 GB for a 136k-line
  manifest", "5.0 s", "1.6 s", "23 s, about 2.3 GB") were recorded without their conditions. They are superseded by
  this table.

## Not verified

- `eos-margin` with verified speech ends on real data (the run above used single energy estimates).

- The energy estimates against listening or a VAD.
- The thresholds' predictive value. The data marks vulnerable languages; one published checkpoint trained on 41 %
  of zu rows keeping > 1 s did not fail.
- Python 3.10 and 3.11 in CI (the workflow is written, it runs only once the repository is pushed); locally the
  suite was run on 3.9, 3.10.0 (with the pytest pin), 3.11 and 3.12.
- The proposed EOS corrections against listening by stit itself (the source project's ASR truncation check is
  reported in failure-modes §6). Their effect on a trained model was MEASURED by the source project in one matched
  +1000-step recovery run: no reduction of the cap rate (failure-modes §6). A fresh training from corrected data is
  NOT VERIFIED.
- Non-WAV/FLAC formats beyond what libsndfile reads.
