# Consolidated layout (integration branch, 2026-12)

This note records how the four development lines of stit were brought together and where each piece now lives. It
is the starting point for anyone who expects to find "the research branch" of a module.

## The four lines and what the integration found

| line | head | relation to the others |
|---|---|---|
| `mvp` | stable MVP (integrity, EOS targets and margins, supervision accounting, gates, `phonemes`, lock / verify, telemetry) | ancestor of every other line |
| `research/phonetic-roundtrip` | evaluation slice (`observation`, `calibration`, `suite`, `selftest`, `faults`, `paired`, `content`, `contrast`, `phonetics`), `inventory`, `prompt_quality`, `ctc_tail`, `gross`, `tolerance`, `nuclei`, `dsp_features`, `features`, `robust`, `tokens` | branched from `mvp`; carries the slice modules too |
| `research/versa-adapter` | evaluation slice up to the exact-DTW change, plus `examples/runners/` (VERSA runner with a licence whitelist, direct MCD / F0 / speaker runner) | branched from `mvp`; shares its first commits with the round-trip line |
| `release/v0.1.0` | both research lines merged as experimental, opt-in modules (merge commits "Merge the phonetic round-trip research slice as experimental modules" and "Merge the VERSA and direct runner prototypes as research examples"), then the release fixes and documentation | contains `mvp` and both research lines |

All three other lines are ancestors of `release/v0.1.0`: merging them into the integration branch is a no-op
("Already up to date"), and no conflict had to be resolved at this step. The integration branch therefore starts
from `release/v0.1.0`. Nothing was dropped: every module, test, runner and document of the four lines is present.

## Overlaps and how they are resolved

| overlap | resolution |
|---|---|
| `stit.content` (text tail rule) and `stit.ctc_tail` (acoustic tail verifier) | both kept: different evidence (transcript vs recogniser posteriors); `content.tail` is deprecated as decision logic, `tail_error_rate` replaces it |
| `stit.paired`, `stit.gross.compare`, `stit.contrast.compare` | one paired core (`stit.paired`); `gross` and `contrast` call it or the same sign test (`recurrence.mcnemar_exact`) |
| energy speech / silence estimates in `audio`, `prompt_quality`, `dsp_features.vad_energy`, `faults.speech_span` | one definition (`stit.audio.speech_mask`, 20 ms frames, floor below the loudest frame); the others call it or reproduce it with the same constants |
| `stit.phonemes` (inventory / coverage / exposure) and `stit.inventory` (reference + orthography audit) | `phonemes` stays the stable label check; `inventory` is the experimental audit with references, orthography rules and exposure weights |
| feature stores of `stit.features` and `examples/runners/direct_runner.py` | one design (content-keyed `.npz` + atomic writes); the runner keeps its own copy because it is not part of the package |

## Fixes made during the integration

- `stit.inventory.spelling_words` split Indic words at their vowel signs and virama (combining marks outside the
  Latin blocks), so a Tamil spelling never paired with its IPA words and no orthography rule could be checked. Every
  combining mark now stays inside its word (test: `tests/test_inventory.py`).

## Not merged, and why

Nothing was left out. Two things were deliberately not changed:
- the frozen files recorded by sha256 in evaluation configs (`ctc_tail.py`, `content.py`, `stats.py`,
  `phonetics.py`) keep their bytes; new behaviour goes into new functions or modules;
- schemas ending in `/0` stay `/0`; additions are new optional fields.

## Where to look next

`stit capabilities` lists every command, module, runner, schema and suite with its status, inputs, outputs,
optional dependencies and the calibration it requires (docs/capabilities.md is the narrative matrix).
