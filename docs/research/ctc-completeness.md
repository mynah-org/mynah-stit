# Research: multi-leg CTC completeness (coverage, internal omission, extra speech)

Status: **experimental module (VERSION "0"); not a calibrated gate.** Code:
`src/stit/ctc_completeness.py`, tests: `tests/test_ctc_completeness.py`.
Nothing is wired into the CLI or a suite. Based on pin `8b9631f` primitives;
existing `ctc_tail.verify` semantics untouched.

Labels: **MEASURED** (our numbers), **VERIFIED** (code/tests), **HYPOTHESIS**.

## 1. Question

`verify`'s p_complete answers "was the full prefix emitted somewhere?".
MEASURED failure (ES battery v4, 2026-12-24, UPB): false-complete 0.90-0.98 on
internal word omissions and 0.91-0.96 on appended/repeated content — the
prefix-end posterior is structurally blind to both, and weak (0.24-0.50) even
on >=160 ms final drops. Can exact CTC edit likelihoods from the SAME logp
matrix close these modes without a new recognizer or duration model?

## 2. Method (VERIFIED by tests/test_ctc_completeness.py)

Three separate legs, conjunctive verdict, no learned aggregation:

1. **tail_margin** = `pre[L] - max(pre[:L])` (nats) (+ `tail_margin1` for the
   last phone alone). Terminal completeness in raw log-odds, avoiding
   p_complete's softmax/bin dilution.
2. **internal_del_llr** = max deletion LLR (`ctc_tail.deletion_scores`) over
   spans with content on both sides (n=2,3 sliding + caller word spans).
   Positive = deleting those phones explains the audio better (omission).
   Also reported minus log L for length-drift checks.
3. **extra_tail_llr** = exact penalized free-tail LLR: paths finish the
   reference (first-entry mass into the end states) then explain the rest
   with blank or best non-blank at `lambda` nats/frame penalty. Appended
   speech gains strongly; trailing silence gains exactly 0.
   **extra_insert_llr** = max interior insertion LLR
   (`wildcard_scores(mode="insert", n=1)`), reported separately.

Abstention is instrument-inability only (empty/short target, non-finite,
blank in targets). `p_complete` is reported for comparability, unused by
the verdict.

## 3. Measured so far

- Synthetic planted-defect screens (spiky 1-2 frame emissions): all legs
  fire on their target defects; trailing/leading silence invariance exact
  for the tail leg; label permutation invariance exact; free-tail DP
  verified against brute-force enumeration and the Bk decomposition
  identity (first-entry mass; a total-end-state-mass version double-counts
  paths and was caught by these tests).
- NOT MEASURED: any real-audio separation. No logp cache exists yet
  (batteries saved scalar scores only).

## 4. Identifiability limits (VERIFIED by construction)

Invisible to ANY function of (logp, targets) alone: mid-phone truncation
and single-phone prolongation (CTC collapse invariance), defects below the
recognizer's own miss floor (PER-bounded Bayes error), contrasts collapsed
by map_phones, duration-only pathologies, non-phonetic corruption mapped
to blank. Single-phone internal omissions are bounded by recognizer PER.

## 5. Next steps (HYPOTHESIS roadmap)

1. One-time lv60 logp cache on speaker-disjoint DEV/CAL/LOCK ES panels
   (incl. TRAILING_SILENCE, RATE_FAST, OMIT_WORD, OMIT_WITH_PAUSE,
   REPEAT_SUFFIX legs missing from ES V4), CPU-only iteration after.
2. Per-leg DEV screen (AUROC/FPR per leg, length-bin drift); go/no-go
   before calibration.
3. Freeze thresholds+lambda on CAL (SHA receipt), single LOCK run,
   splice-to-TTS transfer audit against human-rated clips.
4. Second-language replication before leaving experimental status.
