# Validation (2026-11-26)

## Unit tests (VERIFIED)

68 tests. They use synthetic fixtures only: sine-tone "speech" islands in silence, written to a temp dir. They cover:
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
  unverified items kept in the counts, the length-trend hypothesis.

The new checks (supervision, eos-positives, universe, partitions, eos-margin) have been run on synthetic inputs
only; none has been run on real batches or real evaluation directories yet (NOT VERIFIED).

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
same manifest: 135,960 lines, 107,733 unique utterances, 107,733 latents headers read and checked; verdict PASS, 0
missing, unreadable, truncated or mismatched (18 s with 4 workers, about 3 GB of RAM for the loaded manifest). On
the first 3,000 lines, frames − duration x 12.5 lies in [−1.0, 0] (the encoder floors), inside the 1.5-frame
tolerance; a latents file of another utterance differs by tens of frames.

**Lock / verify.** `stit lock --assets stat` of the training and validation manifests (215,658 referenced files,
5.0 s) and `stit verify` (1.6 s): PASS. `--assets sha256` on a 200-row subset (400 files): PASS; the same lock
against a copy with one appended line: exit 1 (`lock.manifest_changed`).

**Export for listening.** `stit export-worst --n 5 --proposal` on the first 600 lines: worst rows for
`trail_kept` and `late_end_bias` in 21 languages and the largest proposed shifts in 11 languages, with listening
windows (JSON only; no clips were written).

**Byte-identical reports.** `stit validate` and `stit eos-fix` run twice on the first 600 lines (4 workers, then 1
worker): `cmp` identical. The same property is a unit test for `profile`, `validate` and `eos-fix` (with and
without the cache and the process pool).

**Packaging (VERIFIED, local).** `python -m build` gives an sdist (with tests, docs and examples) and a pure-Python
wheel. The wheel, installed with its `test` extra into a fresh virtual environment, passes the 48 tests against the
installed package on Python 3.9.25, 3.10.0 (pytest resolved to 8.3.5 by the pin), 3.11.14 and 3.12.13; the `stit`
entry point runs on each.

## Tokenizer coverage (MEASURED, after 0.1.0 review)

`stit phonemes --tokenizer` on the full IPA training manifest of the unified 21-language mix (no audio read;
23 s, about 2.3 GB of RAM):
- With the published 4,000-piece phonemic Unigram tokenizer (byte fallback on), the characters without a piece of
  their own are ˈ ˌ ø ɵ ̝ ɳ, plus ¨ in one utterance. These are exactly the six characters the source project had
  found read through byte fallback and later added as new pieces (HOLD in 14 languages, WARNING in 1).
- With that extended 4,006-piece tokenizer: only the stray ¨ remains (WARNING, 1 utterance).
- With the orthographic English base tokenizer, 71 IPA characters have no piece of their own (HOLD in all 21
  languages). That is the expected result for a tokenizer that was never meant for IPA.

## Not verified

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
