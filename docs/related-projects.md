# Related projects: STIT, UPB and mynah-s2s

Three independent repositories with separate responsibilities. One implementation per function. The same table is
kept in UPB (`docs/ECOSYSTEM.md`, the canonical copy) and in mynah-s2s (`docs/related-projects.md`).

| repository | owns | start reading at |
|---|---|---|
| **STIT** (this repository) — https://github.com/mynah-org/mynah-stit | reusable phonetic and acoustic analysis; evaluator calibration; identity and modifier measurements; dataset and supervision integrity; completion and EOS diagnostics; regression and evaluation tooling | `AGENTS.md`, `docs/capabilities.md`, `stit capabilities` |
| **UPB** — https://github.com/mynah-org/upb | phonetic representation learning; training and acquisition; the phonetic encoder; research checkpoints; model consolidation and releases | its `AGENTS.md`, `STATE.md`, `FINDINGS.md`, `docs/ECOSYSTEM.md` |
| **mynah-s2s** — https://github.com/mynah-org/mynah-s2s | runtime integration; streaming inference; serving and performance; duplex speech-to-speech | its `README.md`, `docs/related-projects.md` |

## What the consumers use STIT for (2026-12-12)
UPB runs two tracks: supervised model evolution (new languages by real speech and replay, promoted generation by
generation) and compositionality research. Both consume STIT: data selection under a budget and replay-set
construction (`stit.select`), integrity and coverage of training manifests, calibrated identity and contrast
measurements (`stit.identity`, `stit.contrast`), regression gates between generations (`stit regress`). The runtime
uses the pre-training data checks. STIT stays general: nothing in it names a model of the other projects.

## Interfaces
- **STIT is consumed as a package at a recorded commit.** UPB and the runtime's training pipelines install it
  (`pip install "git+https://github.com/mynah-org/mynah-stit@<commit>"`) and write the commit into every job's
  provenance. Nothing imports STIT from a sibling checkout, and STIT imports nothing from the other two.
- **A measurement that is not specific to one experiment belongs here.** When UPB research exposes an evaluator
  limitation, the reusable part comes to STIT as a capability with fixtures, a calibration record on real speech
  (negative controls, held-out speakers) and a regression or calibration case (`docs/cases.md`). Candidates recorded
  by UPB on 2026-12-12: a speaker-disjoint calibrated pair-identity rule on recogniser posteriors; the joint report
  "marked AND identity" with twin false alarms; a calibration case for acoustic sibilance / place rules that FAILED
  on Kabyle; a regression case for a uvular / velar pair probe that marks more tokens than the calibrated rule
  judges; a completion control set. They are candidates, not capabilities, until they pass `docs/validation.md`.
- **A validated STIT capability reaches the other projects through a tagged or pinned revision**, never by copying
  code. Historical pins of earlier experiments are kept as they are; a metric change is a new version and old
  verdicts stand.
- STIT does not train, hold checkpoints or serve models.

## Cross-repository development workflow
A change that touches more than one project is made as separate, independently reviewed commits, in this order:
1. **Measurement first.** A reusable evaluator, calibration or integrity check is added to STIT with fixtures, a
   calibration record and a case; STIT's own tests pass without the other two repositories.
2. **Research second.** UPB raises its recorded STIT commit, re-runs the affected readouts and appends the new
   verdicts beside the old ones (a metric change is a new version; old verdicts stand).
3. **Release third.** UPB publishes a versioned release (inference export, model card, inference example, input
   contract). Research checkpoints never cross the boundary.
4. **Runtime last.** mynah-s2s adds or updates a loader against the published release tag only.
Rules: no import from a sibling checkout; no copied implementation (a second copy is a defect: move it and pin
it); every cross-project reference is a commit or a tag, never "latest"; each repository's tests and documents
must make sense to an agent that has only that repository.
