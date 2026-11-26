"""Report serialisation and human-readable summaries (the JSON report is the source of truth).

Reproducibility: JSON reports are written with sorted keys and without the volatile fields (wall-clock seconds,
cache hit counts), so two runs over the same inputs with the same parameters are byte-identical. Every CLI report
carries a ``header``: tool and schema version, the profile and its version, the parameters that affect the result
(seeds included) and the sha256 of every input file.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import __version__
from .verdict import ORDER

REPORT_SCHEMA = "stit.report/1"
VOLATILE = ("seconds", "cache")
NEXT_STEP = {
    "PASS": "nothing blocks; INFO lines are for reading only.",
    "WARNING": "training may proceed; read the WARNING lines and their '->' actions, and record why they are "
               "acceptable.",
    "HOLD": "do not train or promote yet: a person must review each HOLD line, apply its '->' action or record the "
            "decision, then re-run.",
    "NOT_MEASURED": "a required metric has no data: produce it (see the NOT_MEASURED lines) and re-run; missing data "
                    "is never a pass.",
    "FAIL": "fix every FAIL line (hard integrity or a failed gate) and re-run; FAIL is never downgraded.",
}


def sha256_file(path: str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def header(command: str, params: dict, inputs: list, profile=None) -> dict:
    """The provenance header of a report: versions, parameters, input checksums (reads the inputs)."""
    h = {"schema": REPORT_SCHEMA, "tool": "stit", "tool_version": __version__, "command": command,
         "params": {k: params[k] for k in sorted(params)},
         "inputs": [{"path": p, "sha256": sha256_file(p), "bytes": Path(p).stat().st_size} for p in inputs if p]}
    if profile is not None:
        h["profile"] = profile.name
        h["profile_version"] = profile.version
    return h


def dumps(rep: dict, volatile: bool = False) -> str:
    """Canonical JSON of a report: sorted keys, volatile fields dropped unless ``volatile``."""
    r = rep if volatile else {k: v for k, v in rep.items() if k not in VOLATILE}
    return json.dumps(r, indent=1, ensure_ascii=False, sort_keys=True) + "\n"

SECTIONS = (("integrity", "Integrity (hard failures; MEASURED)"),
            ("statistical", "Statistical findings (STATISTICAL: deviations, not causes)"),
            ("info", "Information (MEASURED)"),
            ("hypothesis", "Hypotheses (causal readings, NOT demonstrated by these inputs)"))


def write_json(rep: dict, path: str | None, volatile: bool = False) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(dumps(rep, volatile), encoding="utf-8")


def findings_text(findings: list, max_per_section: int = 40, md: bool = False) -> list:
    lines = []
    for kind, title in SECTIONS:
        fs = [f for f in findings if f.get("kind", "integrity") == kind]
        if not fs:
            continue
        fs.sort(key=lambda f: (-ORDER[f["level"]], f.get("group") or "", f["check"]))
        lines.append(f"\n### {title}\n" if md else f"{title}:")
        for f in fs[:max_per_section]:
            if md:
                lines.append(f"- **{f['level']}** `{f['check']}`: {f['message']}")
            else:
                lines.append(f"  [{f['level']}] {f['message']}")
            if f.get("action") and (f["level"] not in ("PASS", "INFO") or kind == "hypothesis"):
                lines.append(f"  - fix: {f['action']}" if md else f"      -> {f['action']}")
        if len(fs) > max_per_section:
            lines.append(f"  ... {len(fs) - max_per_section} more in the JSON report")
    return lines


def _table(rows: list, cols: list, md: bool = False) -> list:
    if md:
        out = ["", "| " + " | ".join(map(str, cols)) + " |", "|" + "---|" * len(cols)]
        out += ["| " + " | ".join(str(r.get(c, "")) for c in cols) + " |" for r in rows]
        return out + [""]
    if not rows:
        return ["  (no rows)"]
    w = [max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    out = ["  " + "  ".join(str(c).ljust(x) for c, x in zip(cols, w))]
    for r in rows:
        out.append("  " + "  ".join(str(r.get(c, "")).ljust(x) for c, x in zip(cols, w)))
    return out


def text(rep: dict, md: bool = False) -> str:
    k = rep.get("kind")
    T = lambda rows, cols: _table(rows, cols, md)  # noqa: E731
    title = f"stit {k} {rep.get('version', '')}: {rep.get('manifest') or rep.get('a') or ''}".rstrip()
    L = [f"## {title}" if md else title]
    if k == "profile":
        L.append(f"lines {rep['lines']}, unique {rep['unique_rows']}, measured {rep['measured_rows']} "
                 f"({rep['sampling']}), {rep.get('seconds', '?')} s")
        rows = []
        for g, d in rep["by_lang"].items():
            rows.append({"lang": g, "rows": d["rows"], "hours": d["hours"],
                         "dur_p50": d["duration"].get("p50"), "trail_sil_p50": d["trail_sil_est"].get("p50"),
                         "lead_sil_p50": d["lead_sil_est"].get("p50"),
                         "late_end_p50": d["late_end_bias_est"].get("p50"), "rms_p50": d["rms_dbfs"].get("p50"),
                         "clip_rows": d.get("clipping_rows_share")})
        L.append("Per language (silence and end bias are energy estimates):")
        L += T(rows, ["lang", "rows", "hours", "dur_p50", "lead_sil_p50", "trail_sil_p50", "late_end_p50",
                           "rms_p50", "clip_rows"])
    elif k == "validate":
        L.append(f"profile {rep['profile']}, lines {rep['lines']}, sampling: {rep['sampling']}, seed {rep['seed']}, "
                 f"{rep.get('seconds', '?')} s")
        rows = [{"lang": g, **{c: s.get(c) for c in ("n", "unreadable", "trail_kept_p50", "trail_kept_p90",
                                                       "trail_gt_1.0", "aligned_end_minus_energy_end_p50",
                                                       "keeps_file_end", "no_cut", "internal_pause_gt_1s")}}
                for g, s in rep["per_lang"].items()]
        L.append("Trained EOS target per language (energy estimates; trail = target end - speech end):")
        L += T(rows, ["lang", "n", "unreadable", "trail_kept_p50", "trail_kept_p90", "trail_gt_1.0",
                           "aligned_end_minus_energy_end_p50", "keeps_file_end", "no_cut", "internal_pause_gt_1s"])
    elif k == "gate":
        L.append(f"level {rep['level']}")
        L += T(rep["gates"], ["gate", "metric", "value", "baseline", "verdict"])
    elif k == "overlap":
        L += T(rep["pairs"], ["a", "b", "shared_items", "failed_a", "failed_b", "both", "jaccard", "expected_both",
                              "observed_over_chance", "p_upper", "only_a", "only_b", "p_mcnemar"])
        L.append("p_upper: failures recur beyond chance (hypergeometric); p_mcnemar: the two runs' failure rates "
                 "differ on these matched items (exact McNemar on only_a / only_b)")
        if rep.get("suite"):
            L.append(f"hard-case suite: {rep['suite']['suite_size']} of {rep['suite']['items_evaluated']} items "
                     f"({rep['suite']['rule']}, {rep['suite']['n_runs']} runs)")
    elif k == "ema_inertia":
        L.append(f"decay {rep['decay']}: parent weight = decay^steps")
        L += T(rep["table"], ["steps", "parent_weight", "mostly_parent"])
    elif k == "compare":
        n = sum(len(v) for v in rep["shift"].values())
        L.append(f"A {rep['a']} vs B {rep['b']}: {len(rep['shift'])} groups, {n} metric comparisons")
    elif k == "telemetry":
        L.append(f"last step {rep['last_step']}, consumed {rep['exposure']['total']}: {rep['exposure']['share']}")
    elif k == "phonemes":
        rows = [{"lang": g, "utts": d["utts"], "phones": d["phones"], "rare": len(d["rare_phones"]),
                 "coverage": (d.get("coverage") or {}).get("share", "")} for g, d in rep["languages"].items()]
        L += T(rows, ["lang", "utts", "phones", "rare", "coverage"])
    elif k in KIND_TEXT:
        L += KIND_TEXT[k](rep, T)
    L += findings_text(rep.get("findings", []), md=md)
    v = rep.get("verdict")
    L.append(f"\n**VERDICT: {v}**" if md else f"VERDICT: {v}")
    if v in NEXT_STEP:
        L.append(f"Next step: {NEXT_STEP[v]}")
    return "\n".join(L)


KIND_TEXT: dict = {}   # kind -> fn(rep, table) -> lines, for report kinds defined outside this module


def render(rep: dict, fmt: str = "text") -> str:
    if fmt == "json":
        return dumps(rep).rstrip("\n")
    return text(rep, md=(fmt == "md"))
