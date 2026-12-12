# Coverage engine: characterising and selecting speech data (research plan, incremental)

Goal: for any corpus, say what it covers and select subsets for a stated objective under an audio-hour budget —
an acquisition set for a new language, a compact replay set that protects what a model already has, a matched
random baseline to test whether selection helped. Built from what exists, one concrete need at a time.

## What exists (audit, 2026-12-12)
| need | existing capability | state |
|---|---|---|
| phone inventory, label coverage, non-IPA characters, collapsed contrasts | `stit phonemes`, `stit.inventory` (reference inventories, orthography realisations) | stable / experimental |
| what a manifest clean-up loses (hours, speakers, phones, contrast pairs) | `stit coverage-loss` | experimental |
| languages × phones atlas, thin support | `stit.atlas` | experimental |
| disjoint partitions (speaker, text, audio) | `stit.partitions` | experimental |
| silence, speech bounds, alignment end bias, EOS-target risk | `stit profile`, `stit validate`, `stit.speech_bounds`, `stit.ctc_tail` | stable / experimental |
| recording level, clipping, duplicates | `stit profile` | stable |
| speaker similarity, phone recognition, VERSA metrics | external runners (`examples/runners/`) writing `stit.observation/0` | research |
| absolute segment identity with deletion accounting | `stit.identity` | experimental |
| **selection under a budget** | `stit.select` (this change): phone + context coverage, rarity / custom weights, speaker cap, exclusions, matched random baseline, coverage description | experimental |

## What is missing, in the order a concrete experiment needs it
1. A command (`stit select`) around `stit.select` reading a manifest and writing the selected manifest with its
   report (the module is used from Python today).
2. Articulatory-feature units beside phones (a feature bundle covered by several phones), so a selection can target
   "pharyngealised anything" or "front rounded vowels".
3. Per-row quality scores from existing measurements (alignment end bias, level, clipping, speech bounds) as the
   `quality` multiplier, each with its calibration limit recorded.
4. Prosodic spread: duration, speaking-rate and pitch-range bins as coverage units (pitch from a DSP runner).
5. Redundancy: near-duplicate texts and repeated sentences across speakers as a penalty, not only an exclusion.
6. A replay-set objective: units weighted by a model's historical regressions (items and phones that regressed in
   a previous generation) and by validated contrasts and their plain twins.
7. A dataset card generator: provenance, licence fields carried from the source manifest, coverage and selection
   settings, hashes.

## Selection profiles (2026-12-12)
`stit.select.PROFILES`: `breadth` (types), `depth` (a target number of examples per context), `balanced` (targets
for phones and contexts with distinct speakers inside each), `rare_floor` (every phone to a minimum first),
`retention` (protect named units — contrasts, plain twins, past regressions — with speaker diversity). A profile is
a few settings (utility, targets, weights, speaker bonus), not a quality score. `stit.select.curves` compares
profiles with the matched random baseline at several audio budgets and exposure thresholds, on CPU. A consumer
records which properties predicted a training outcome in its own repository; nothing here assumes they do.

## Rules
- Selection reads labels and metadata; it never reads calibration or evaluation rows (they are excluded before
  selection and counted in the report).
- "Selection helps" is a training result, claimed only against `random_matched` under the same budget, speaker
  cap, duration limits and exclusions, with seeds.
- A score used as `quality` must name the measurement and its calibrated domain; an uncalibrated score is
  reported, not used to drop rows.
