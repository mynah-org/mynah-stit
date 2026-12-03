"""Training-job preflight: one call that a queued job runs before it starts (EXPERIMENTAL; numpy + soundfile).

Hard failures (exit 1, the job must not start):
- manifest schema, missing / unreadable audio, latents without audio, paths that depend on the working directory,
  duplicate rows, text / clip shared between train and eval (``stit.profile`` with ``analyze=False``: headers only);
- speakers present in both train and eval for a language that must be speaker-disjoint (``--speaker-disjoint``;
  ``*`` = every language);
- a plan file whose ``status`` is present and not ``PASS``.

Reported, never blocking:
- the orthography / count-rule audit of the labels (``stit.inventory``) where a rule file exists;
- the exposure of the training labels (``stit.atlas``: tokens, languages and word-initial share of the phones);
- the evaluators the job will read: each declared readout ``{"name", "evaluator" {identity}, "measure", "lang",
  "feature"?, "condition"?, "needs": [tests]}`` is looked up in the calibration registry. A readout without a usable
  cell is marked INCONCLUSIVE IN ADVANCE (WARNING): its result may be reported, never used for a claim, and in
  particular never for a "no effect" conclusion.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import __version__
from . import calibration as C
from . import manifest as mf
from .verdict import FAIL, INFO, PASS, WARNING, Finding, overall


def speaker_overlap(train: list, valid: list, field: str, langs) -> list:
    """FAIL findings for speakers in both partitions of a language that must be speaker-disjoint (pure)."""
    def spk(rows):
        out = defaultdict(set)
        for r in rows:
            s = (r.extra or {}).get(field)
            if s not in (None, ""):
                out[r.lang].add(str(s))
        return out
    a, b = spk(train), spk(valid)
    fs = []
    for lang in sorted(set(a) & set(b)):
        if langs != "*" and lang not in langs:
            continue
        shared = sorted(a[lang] & b[lang])
        if shared:
            fs.append(Finding("preflight.speaker_overlap", FAIL, f"{lang}: {len(shared)} speakers in both train and "
                              f"eval", "evaluate on held-out speakers, or declare the language not speaker-disjoint",
                              group=lang, value=len(shared), examples=shared[:5]))
    if not a and not b:
        fs.append(Finding("preflight.speaker_unknown", WARNING, f"no '{field}' field in either manifest: speaker "
                          "separation cannot be checked", "add speaker ids", kind="statistical"))
    return fs


def readouts(spec: list, reg: dict | None) -> tuple:
    """(rows, findings) of the declared evaluator readouts against the registry (pure)."""
    rows, fs = [], []
    for r in spec:
        ok, cell, why = C.lookup(reg, r["evaluator"], r["measure"], r.get("needs") or ["real_speech"],
                                 lang=r.get("lang"), feature=r.get("feature"), condition=r.get("condition"))
        st = "USABLE" if ok else "INCONCLUSIVE_IN_ADVANCE"
        rows.append({"readout": r.get("name") or r["measure"], "evaluator": r["evaluator"].get("name"),
                     "measure": r["measure"], "lang": r.get("lang"), "feature": r.get("feature"),
                     "condition": r.get("condition"), "status": st, "reason": why,
                     "cell_status": C.derive(cell) if cell else None})
        if not ok:
            fs.append(Finding("preflight.readout_uncalibrated", WARNING,
                              f"{rows[-1]['readout']} ({r['evaluator'].get('name')}, {r.get('lang')} "
                              f"{r.get('feature') or ''}): {why}",
                              "its result is INCONCLUSIVE by construction: report it, never claim from it, and never "
                              "conclude 'no effect' from it", kind="statistical", group=r.get("lang")))
    return rows, fs


def run(train: str, valid: str | None = None, rule: mf.GroupRule | None = None, speaker_field: str = "speaker",
        speaker_disjoint="*", plan: str | None = None, orthography: str | None = None,
        spelling_field: str = "text", readout_spec: list | None = None, reg: dict | None = None,
        exposure_langs=None, workers: int = 1) -> dict:
    from .profile import run as profile_run
    rule = rule or mf.GroupRule()
    prof = profile_run(train, valid=valid, rule=rule, analyze=False, keep_rows=False, workers=workers)
    fs = [f for f in prof["findings"]]
    tr, _ = mf.load(train, rule)
    va, _ = mf.load(valid, rule) if valid else ([], [])
    fs += [f.to_dict() for f in speaker_overlap(tr, va, speaker_field, speaker_disjoint)] if valid else []
    out = {"tool": "stit", "version": __version__, "kind": "preflight", "manifest": train, "valid": valid,
           "rows": {"train": len(tr), "eval": len(va)},
           "integrity": {k: prof["counts"].get(k) for k in ("rows", "audio_missing", "unreadable",
                                                            "audio_missing_with_latents")}}
    if plan:
        p = json.loads(Path(plan).read_text(encoding="utf-8"))
        st = p.get("status") if isinstance(p, dict) else None
        out["plan"] = {"path": plan, "status": st, "problems": (p.get("problems") if isinstance(p, dict) else None)}
        if st is not None and st != "PASS":
            fs.append(Finding("preflight.plan_status", FAIL, f"plan status {st}: {out['plan']['problems']}",
                              "fix the plan before training").to_dict())
    if orthography:
        from .inventory import audit
        rules = {k: v for k, v in json.loads(Path(orthography).read_text(encoding="utf-8")).items()
                 if not k.startswith("_")}
        items, seen = [], set()
        for r in tr:
            if r.key in seen or r.lang not in rules:
                continue
            seen.add(r.key)
            items.append({"lang": r.lang, "key": r.path, "ipa": r.transcript,
                          "spelling": (r.extra or {}).get(spelling_field)})
        inv = audit(items, orthography=rules)
        out["labels"] = {L: {"orthography": d.get("orthography", {}).get("count_rules"),
                             "investigate": inv["summary"][L]["investigate"]} for L, d in inv["languages"].items()}
        fs += [dict(f, level=INFO) for f in inv["findings"]]
    from .atlas import build
    langs = set(exposure_langs) if exposure_langs else None
    at = build([{"lang": r.lang, "ipa": r.transcript, "key": r.path, "seconds": r.duration} for r in tr
                if langs is None or r.lang in langs])
    out["exposure"] = {"languages": at["languages"],
                       "phones": {p: {k: v[k] for k in ("tokens", "utts", "initial_share", "n_langs")}
                                  for p, v in at["phones"].items()}}
    if readout_spec:
        rows, rf = readouts(readout_spec, reg)
        out["readouts"] = rows
        fs += [f.to_dict() for f in rf]
    fs = [f if isinstance(f, dict) else f.to_dict() for f in fs]
    out["findings"] = fs
    out["verdict"] = overall(fs)
    out["hard_fail"] = any(f["level"] == FAIL for f in fs)
    out["note"] = ("hard integrity violations fail the job; label, exposure and readout findings never block; a "
                   "readout marked INCONCLUSIVE_IN_ADVANCE must not support a claim")
    if out["verdict"] not in (FAIL, "NOT_MEASURED") and not out["hard_fail"]:
        out["verdict"] = WARNING if any(f["level"] == WARNING for f in fs) else PASS
    return out


def text_lines(rep: dict, T) -> list:
    out = [f"train {rep['rows']['train']} rows, eval {rep['rows']['eval']} rows; integrity {rep['integrity']}"]
    if rep.get("plan"):
        out.append(f"plan: {rep['plan']['status']}")
    for L, d in (rep.get("labels") or {}).items():
        out.append(f"labels {L}: {d['investigate']} INVESTIGATE findings")
    if rep.get("readouts"):
        out += T(rep["readouts"], ["readout", "evaluator", "lang", "feature", "status"])
    out.append("HARD FAIL: the job must not start" if rep["hard_fail"] else "no hard failure")
    return out
