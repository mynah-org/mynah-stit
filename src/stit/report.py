"""Human-readable summaries of stit reports (the JSON report is the source of truth)."""
from __future__ import annotations

import json
from pathlib import Path

from .verdict import ORDER

SECTIONS = (("integrity", "Integrity (hard failures)"), ("statistical", "Statistical findings"),
            ("info", "Information"))


def write_json(rep: dict, path: str | None) -> None:
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(rep, indent=1, ensure_ascii=False))


def findings_text(findings: list, max_per_section: int = 40) -> list:
    lines = []
    for kind, title in SECTIONS:
        fs = [f for f in findings if f.get("kind", "integrity") == kind]
        if not fs:
            continue
        fs.sort(key=lambda f: (-ORDER[f["level"]], f.get("group") or "", f["check"]))
        lines.append(f"{title}:")
        for f in fs[:max_per_section]:
            lines.append(f"  [{f['level']}] {f['message']}")
            if f.get("action") and f["level"] not in ("PASS", "INFO"):
                lines.append(f"      -> {f['action']}")
        if len(fs) > max_per_section:
            lines.append(f"  ... {len(fs) - max_per_section} more in the JSON report")
    return lines


def _table(rows: list, cols: list) -> list:
    w = [max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    out = ["  " + "  ".join(str(c).ljust(x) for c, x in zip(cols, w))]
    for r in rows:
        out.append("  " + "  ".join(str(r.get(c, "")).ljust(x) for c, x in zip(cols, w)))
    return out


def text(rep: dict) -> str:
    k = rep.get("kind")
    L = [f"stit {k} {rep.get('version', '')}: {rep.get('manifest') or rep.get('a') or ''}".rstrip()]
    if k == "profile":
        L.append(f"lines {rep['lines']}, unique {rep['unique_rows']}, measured {rep['measured_rows']} "
                 f"({rep['sampling']}), {rep['seconds']} s")
        rows = []
        for g, d in rep["by_lang"].items():
            rows.append({"lang": g, "rows": d["rows"], "hours": d["hours"],
                         "dur_p50": d["duration"].get("p50"), "trail_sil_p50": d["trail_sil_est"].get("p50"),
                         "lead_sil_p50": d["lead_sil_est"].get("p50"),
                         "late_end_p50": d["late_end_bias_est"].get("p50"), "rms_p50": d["rms_dbfs"].get("p50"),
                         "clip_rows": d.get("clipping_rows_share")})
        L.append("Per language (silence and end bias are energy estimates):")
        L += _table(rows, ["lang", "rows", "hours", "dur_p50", "lead_sil_p50", "trail_sil_p50", "late_end_p50",
                           "rms_p50", "clip_rows"])
    elif k == "validate":
        L.append(f"profile {rep['profile']}, lines {rep['lines']}, sampling: {rep['sampling']}, seed {rep['seed']}, "
                 f"{rep['seconds']} s")
        rows = [{"lang": g, **{c: s.get(c) for c in ("n", "unreadable", "trail_kept_p50", "trail_kept_p90",
                                                       "trail_gt_1.0", "aligned_end_minus_energy_end_p50",
                                                       "keeps_file_end", "no_cut", "internal_pause_gt_1s")}}
                for g, s in rep["per_lang"].items()]
        L.append("Trained EOS target per language (energy estimates; trail = target end - speech end):")
        L += _table(rows, ["lang", "n", "unreadable", "trail_kept_p50", "trail_kept_p90", "trail_gt_1.0",
                           "aligned_end_minus_energy_end_p50", "keeps_file_end", "no_cut", "internal_pause_gt_1s"])
    elif k == "gate":
        L.append(f"level {rep['level']}")
        L += _table(rep["gates"], ["gate", "metric", "value", "baseline", "verdict"])
    elif k == "compare":
        n = sum(len(v) for v in rep["shift"].values())
        L.append(f"A {rep['a']} vs B {rep['b']}: {len(rep['shift'])} groups, {n} metric comparisons")
    elif k == "telemetry":
        L.append(f"last step {rep['last_step']}, consumed {rep['exposure']['total']}: {rep['exposure']['share']}")
    elif k == "phonemes":
        rows = [{"lang": g, "utts": d["utts"], "phones": d["phones"], "rare": len(d["rare_phones"]),
                 "coverage": (d.get("coverage") or {}).get("share", "")} for g, d in rep["languages"].items()]
        L += _table(rows, ["lang", "utts", "phones", "rare", "coverage"])
    L += findings_text(rep.get("findings", []))
    L.append(f"VERDICT: {rep.get('verdict')}")
    return "\n".join(L)
