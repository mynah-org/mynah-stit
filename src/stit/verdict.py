"""Findings and verdicts shared by every check.

Levels, from least to most blocking:

- ``INFO``         a measurement worth knowing (for example internal pauses); never affects the verdict.
- ``PASS``         a check ran and met its threshold.
- ``NOT_CALIBRATED`` a statistical row whose interval method is not calibrated: the interval and the verdict it
                   would give are reported as information; neither a pass nor a block (exit code 0).
- ``WARNING``      a statistical deviation; training may proceed, someone should read it.
- ``HOLD``         a statistical deviation large enough that a person must decide before training or promotion.
- ``NOT_MEASURED`` a required metric has no data; blocks like ``FAIL`` in gates (it is never a pass).
- ``FAIL``         a hard integrity violation (missing audio, unreadable file, broken alignment, ...).

Hard integrity violations (``FAIL``) and statistical findings (``WARNING`` / ``HOLD``) are produced by different
checks and kept in separate sections of a report (``Finding.kind``: ``integrity`` or ``statistical``), so a noisy
statistic can never hide a broken file and a broken file is never downgraded to a warning.

Every finding also states its evidence class (``Finding.evidence``, derived from ``kind``), so a reader never takes a
statistic or an interpretation for a measured fact:

- ``MEASURED``     a fact counted or read from the inputs (``integrity`` and ``info`` findings);
- ``STATISTICAL``  a deviation against a threshold (``statistical``): a reason to look, not a cause;
- ``HYPOTHESIS``   a causal reading that the inputs do not demonstrate (``hypothesis``; always level ``INFO``, so it
                   never changes a verdict).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any

INFO, PASS, WARNING, HOLD, NOT_MEASURED, FAIL = "INFO", "PASS", "WARNING", "HOLD", "NOT_MEASURED", "FAIL"
NOT_CALIBRATED = "NOT_CALIBRATED"
MEASURED, STATISTICAL, HYPOTHESIS = "MEASURED", "STATISTICAL", "HYPOTHESIS"
EVIDENCE = {"integrity": MEASURED, "info": MEASURED, "statistical": STATISTICAL, "hypothesis": HYPOTHESIS}
ORDER = {INFO: 0, PASS: 1, NOT_CALIBRATED: 2, WARNING: 3, HOLD: 4, NOT_MEASURED: 5, FAIL: 6}
EXIT_CODES = {PASS: 0, NOT_CALIBRATED: 0, WARNING: 0, HOLD: 2, NOT_MEASURED: 1, FAIL: 1}


@dataclass
class Finding:
    check: str                      # stable id, e.g. "integrity.audio_missing_with_latents"
    level: str                      # one of the levels above
    message: str                    # what was found, with numbers
    action: str = ""                # what to do about it
    kind: str = "integrity"         # "integrity" | "statistical" | "info" | "hypothesis"
    group: str | None = None        # language / corpus / split the finding is about, None = whole dataset
    value: Any = None               # the measured value, when there is one
    threshold: Any = None           # the threshold it was compared with
    examples: list = field(default_factory=list)   # a few offending rows (paths / line numbers)

    def __post_init__(self):
        if self.kind == "hypothesis" and self.level != INFO:
            raise ValueError("a hypothesis is never a verdict: its level must be INFO")

    @property
    def evidence(self) -> str:
        return EVIDENCE.get(self.kind, MEASURED)

    def to_dict(self) -> dict:
        d = {k: v for k, v in asdict(self).items() if v not in (None, [], "")}
        d["evidence"] = self.evidence
        return d


def hypothesis(check: str, message: str, action: str = "", group=None) -> Finding:
    """A causal reading that the measured inputs do not demonstrate (INFO, never a verdict)."""
    return Finding(check, INFO, message, action, kind="hypothesis", group=group)


def overall(findings: list) -> str:
    """The most blocking level among the findings (INFO does not count); PASS when there is nothing else."""
    worst = PASS
    for f in findings:
        lv = f.level if isinstance(f, Finding) else f["level"]
        if lv != INFO and ORDER[lv] > ORDER[worst]:
            worst = lv
    return worst


def threshold_level(value: float | None, warn: float | None, hold: float | None, higher_is_worse: bool = True) -> str:
    """WARNING / HOLD / PASS for a statistic against two thresholds; NOT_MEASURED without a value (pure)."""
    if value is None:
        return NOT_MEASURED
    def over(t):
        return t is not None and (value > t if higher_is_worse else value < t)
    if over(hold):
        return HOLD
    if over(warn):
        return WARNING
    return PASS
