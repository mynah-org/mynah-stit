# Related projects: STIT, UPB and mynah-s2s

Three independent repositories with separate responsibilities. One implementation per function. The same table is
kept in UPB (`docs/ECOSYSTEM.md`, the canonical copy) and in mynah-s2s (`docs/related-projects.md`).

| repository | owns | start reading at |
|---|---|---|
| **STIT** (this repository) — https://github.com/mynah-org/mynah-stit | reusable phonetic and acoustic analysis; evaluator calibration; identity and modifier measurements; dataset and supervision integrity; completion and EOS diagnostics; regression and evaluation tooling | `AGENTS.md`, `docs/capabilities.md`, `stit capabilities` |
| **UPB** — https://github.com/mynah-org/upb | phonetic representation learning; training and acquisition; the phonetic encoder; research checkpoints; model consolidation and releases | its `AGENTS.md`, `STATE.md`, `FINDINGS.md`, `docs/ECOSYSTEM.md` |
| **mynah-s2s** — https://github.com/mynah-org/mynah-s2s | runtime integration; streaming inference; serving and performance; duplex speech-to-speech | its `README.md`, `docs/related-projects.md` |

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
