# Validation of the MVP (2026-11-26)

## Unit tests (VERIFIED)

The tests use synthetic fixtures only: sine-tone "speech" islands in silence, written to a temp dir. They cover:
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
- CLI exit codes.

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

## Not verified

- The energy estimates against listening or a VAD.
- The thresholds' predictive value. The data marks vulnerable languages; one published checkpoint trained on 41 %
  of zu rows keeping > 1 s did not fail.
- Python versions other than 3.12.
- Non-WAV/FLAC formats beyond what libsndfile reads.
