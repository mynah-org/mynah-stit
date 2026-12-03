"""Calibration registry: where an evaluator may be believed (schema ``stit.calibration/0``; stdlib only).

RESEARCH SLICE (docs/research/evaluation-slice.md). One cell per (evaluator identity, measure, scope):

    {"evaluator": {"name": "text_content", "version": "1", "config_sha256": "...", "weights_sha256": null},
     "measure": "tail_missing",
     "scope": {"lang": "*", "feature": null, "condition": null},      # "*" / null = any
     "status": "validated",                                           # validated | rejected | not_tested
     "tests": {                                                       # each test: its numbers and "pass"
        "clean_fp":    {"n": 336, "rate": 0.0, "max": 0.02, "pass": true, "data": "real recordings"},
        "sensitivity": {"fault": "cut_tail", "strength": 0.2, "n": 336, "rate": 0.91, "min": 0.8, "pass": true},
        "wrong_label": {...}, "real_speech": {...}, "unseen_speaker": {...}, "unseen_word": {...}},
     "source": "how / where it was produced", "date": "YYYY-MM-DD"}

A suite names what it needs (``needs.tests``); a cell is usable only if its status is ``validated``, every needed
test is present and passed, and the identity matches the observations' evaluator (name, version and config hash:
a calibration of another version or configuration does not carry over). Otherwise the result is NOT_MEASURED with
the reason, never a pass. Status is derived, not asserted: ``validated`` requires every recorded test to pass.

Alignment-dependent measures (MCD, F0 correlation / RMSE between a generated and a reference recording) are
comparable only within one alignment: an approximate DTW (fastdtw) gives errors that depend on the pair type, so
its scores cannot be mixed with exact-DTW scores. The evaluator of such a measure must declare its ``alignment``
(``{"method": ..., "exact": true|false}``); the lookup refuses an undeclared alignment (scores written before the
field existed, which were approximate), an approximate one, a cell whose alignment differs, and any evaluator
whose ``role`` is ``parity_check`` (a cross-check backend, never calibrated).
"""
from __future__ import annotations

import json
from pathlib import Path

SCHEMA = "stit.calibration/0"
VALIDATED, REJECTED, NOT_TESTED = "validated", "rejected", "not_tested"
ALIGNED_MEASURES = ("mcd", "f0_corr", "f0_rmse")      # measured on a time alignment of two recordings
PARITY_ROLE = "parity_check"
IDENTITY_KEYS = ("name", "version", "config_sha256", "weights_sha256", "upstream", "alignment", "role")


def refusal(evaluator: dict, measure: str) -> str | None:
    """Why observations of this evaluator and measure can never be calibrated, None when they can (pure)."""
    if evaluator.get("role") == PARITY_ROLE:
        return f"{evaluator.get('name')} is a parity-check backend: its scores are compared, never calibrated"
    if measure in ALIGNED_MEASURES:
        al = evaluator.get("alignment")
        if not isinstance(al, dict) or "exact" not in al:
            return (f"{evaluator.get('name')} {measure}: no declared alignment (scores written before alignments "
                    "were recorded used an approximate DTW): not comparable with exact-DTW scores")
        if al.get("exact") is not True:
            return (f"{evaluator.get('name')} {measure}: approximate alignment ({al.get('method')}): its error "
                    "depends on the pair type, not comparable with exact-DTW scores")
    return None


SELECTED_ON = ("prespecified", "fit", "heldout")


def selection_test(selected_on: str, what: str = "configuration") -> dict:
    """The ``config_fixed_before_heldout`` test (pure). A configuration (probe layer, threshold, window, feature set)
    chosen by looking at the held-out data inflates the held-out score: such a calibration is rejected. Choose it
    before the held-out data is read (``prespecified``) or on the fitting data only (``fit``)."""
    if selected_on not in SELECTED_ON:
        raise ValueError(f"selected_on must be one of {SELECTED_ON}")
    return {"selected_on": selected_on, "what": what, "pass": selected_on != "heldout",
            "reason": "" if selected_on != "heldout" else
            f"the {what} was chosen on the held-out data: its held-out score is biased upward"}


def cell(evaluator: dict, measure: str, tests: dict, lang="*", feature=None, condition=None, source: str = "",
         date: str = "") -> dict:
    """A calibration cell whose status follows from its tests (pure): no tests -> not_tested, any failed test ->
    rejected, else validated."""
    status = NOT_TESTED if not tests else REJECTED if not all(t.get("pass") for t in tests.values()) else VALIDATED
    return {"evaluator": {k: evaluator.get(k) for k in IDENTITY_KEYS},
            "measure": measure, "scope": {"lang": lang, "feature": feature, "condition": condition},
            "status": status, "tests": tests, "source": source, "date": date}


def registry(cells: list) -> dict:
    return {"schema": SCHEMA, "cells": cells}


def derive(c: dict) -> str:
    """The status a cell's tests support (pure); never the one written in the file."""
    t = c.get("tests") or {}
    return NOT_TESTED if not t else REJECTED if not all(x.get("pass") for x in t.values()) else VALIDATED


def load(path: str) -> dict:
    """A registry with every cell's status re-derived from its tests (a hand-written "validated" is not trusted)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    if d.get("schema") != SCHEMA:
        raise ValueError(f"{path}: schema must be {SCHEMA}")
    for c in d.get("cells", []):
        c["status"] = derive(c)
    return d


def merge(*regs: dict) -> dict:
    """One registry from several (later cells of the same identity / measure / scope replace earlier) (pure)."""
    out = {}
    for r in regs:
        for c in r.get("cells", []):
            out[_key(c)] = c
    return registry(list(out.values()))


def _key(c: dict) -> tuple:
    e, s = c["evaluator"], c["scope"]
    return (e.get("name"), e.get("version"), e.get("config_sha256"), c["measure"], s.get("lang"), s.get("feature"),
            s.get("condition"))


def _matches(v, want) -> bool:
    return v in (None, "*") or v == want


def lookup(reg: dict | None, evaluator: dict, measure: str, needs: list, lang=None, feature=None,
           condition=None) -> tuple:
    """(usable: bool, cell | None, reason) for one evaluator identity and scope (pure).

    The most specific matching cell wins (exact language over "*", and so on). A rejected or untested cell, a
    missing needed test, a failed needed test or another evaluator version / configuration -> not usable."""
    if not needs:
        return True, None, "no calibration required by the suite"
    why = refusal(evaluator, measure)
    if why:
        return False, None, why
    cands, other_version = [], False
    for c in (reg or {}).get("cells", []):
        if c["measure"] != measure or c["evaluator"].get("name") != evaluator.get("name"):
            continue
        s = c["scope"]
        if not (_matches(s.get("lang"), lang) and _matches(s.get("feature"), feature)
                and _matches(s.get("condition"), condition)):
            continue
        same = all(c["evaluator"].get(k) == evaluator.get(k) for k in IDENTITY_KEYS[1:])
        if not same:
            other_version = True
            continue
        if s.get("lang") in (None, "*") and lang not in (None, "*") and lang not in (c.get("pooled_langs") or []):
            continue                               # a pooled cell covers only the languages it lists
        spec = sum(s.get(k) not in (None, "*") for k in ("lang", "feature", "condition"))
        cands.append((spec, c))
    if not cands:
        why = ("calibrated only for another version / configuration of the evaluator" if other_version
               else f"no calibration of {evaluator.get('name')} {measure} for {lang or '*'} {condition or ''}".strip())
        return False, None, why
    top = max(x[0] for x in cands)
    best = [c for sp, c in cands if sp == top]
    if len(best) > 1:
        return False, None, f"{len(best)} equally specific calibration cells: ambiguous registry"
    c = best[0]
    if derive(c) != VALIDATED:
        return False, c, f"calibration status {derive(c)}"
    for t in needs:
        if t not in c["tests"]:
            return False, c, f"calibration lacks the {t} test"
        if not c["tests"][t].get("pass"):
            return False, c, f"calibration test {t} failed"
    return True, c, "validated: " + ", ".join(needs)


def from_phonetics(cal: dict, evaluator: dict, source: str = "", date: str = "") -> dict:
    """Registry cells from ``stit.phonetics.calibrate`` output (pure): USABLE -> a passed real_speech test,
    UNRELIABLE -> a failed one, NOT_MEASURED -> no test (not_tested)."""
    cells = []
    for v in cal["cells"].values():
        if v["feature"] == "PER":
            continue
        if v["status"] in ("USABLE", "UNRELIABLE"):
            t = {"real_speech": {"marked": v["marked"], "recall": v["recall"], "false": v["false"], "j": v["j"],
                                 "pass": v["status"] == "USABLE", "reason": v["reason"]}}
        else:
            t = {}
        c = cell(evaluator, "feature_kept", t, lang=v["lang"], feature=v["feature"], source=source, date=date)
        if not t:
            c["reason"] = v["reason"]
        cells.append(c)
    return registry(cells)
