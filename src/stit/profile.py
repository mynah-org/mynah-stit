"""Model-agnostic dataset profile: integrity, audio statistics, alignment boundaries, per-group statistics.

Statistical findings here are deliberately mild (WARNING at most): whether trailing silence or a late alignment
bias matters depends on the model's training contract, which lives in a model profile (``stit.profiles``).
"""
from __future__ import annotations

import time
from collections import defaultdict

from . import __version__
from . import manifest as mf
from .cache import Cache
from .integrity import info_findings, measure_rows, row_findings, summary_counts
from .stats import describe, robust_outliers, share
from .verdict import INFO, WARNING, Finding, overall

ROW_METRICS = {   # name -> getter over measured facts (None = not measurable for that row)
    "duration": lambda f: f.get("duration"),
    "lead_sil_est": lambda f: (f.get("audio") or {}).get("lead_sil_est"),
    "trail_sil_est": lambda f: (f.get("audio") or {}).get("trail_sil_est"),
    "max_internal_pause_est": lambda f: (f.get("audio") or {}).get("max_internal_pause_est"),
    "speech_share_est": lambda f: (f.get("audio") or {}).get("speech_share_est"),
    "rms_dbfs": lambda f: (f.get("audio") or {}).get("rms_dbfs"),
    "peak_dbfs": lambda f: (f.get("audio") or {}).get("peak_dbfs"),
    "clip_rate": lambda f: (f.get("audio") or {}).get("clip_rate"),
    "late_end_bias_est": lambda f: f["align"].get("late_end_bias_est"),
}

LATE_BIAS_WARN_SEC = 0.2
CLIP_ROW_RATE = 0.001      # a row with more than 0.1 % clipped samples counts as clipping
CLIP_SHARE_WARN = 0.05


def group_stats(facts: list, key) -> dict:
    """Per-group distributions of the row metrics plus shares (pure)."""
    by = defaultdict(list)
    for f in facts:
        by[key(f)].append(f)
    out = {}
    for g, F in sorted(by.items()):
        d = {"rows": len(F), "hours": round(sum(f["duration"] for f in F) / 3600, 3),
             "aligned_share": share([f["align"].get("aligned") for f in F], bool),
             "readable_share": share([bool(f.get("readable")) for f in F], bool)}
        for m, get in ROW_METRICS.items():
            d[m] = describe([get(f) for f in F])
        d["clipping_rows_share"] = share([get_clip(f) for f in F], lambda x: x > CLIP_ROW_RATE)
        d["internal_pause_gt_1s_share"] = share([ROW_METRICS["max_internal_pause_est"](f) for f in F],
                                               lambda x: x > 1.0)
        out[g] = d
    return out


def get_clip(f):
    return (f.get("audio") or {}).get("clip_rate")


def statistical_findings(groups: dict, level_key: str) -> list:
    fs = []
    for g, d in groups.items():
        b = d["late_end_bias_est"]
        if b.get("n") and b["p50"] > LATE_BIAS_WARN_SEC:
            fs.append(Finding("alignment.late_end_bias", WARNING,
                              f"{level_key} {g}: the last aligned word ends {b['p50']:+.2f} s (median) after the "
                              f"energy speech end (estimate, n={b['n']})",
                              "the aligner ends words late here: any trim at the last word keeps silence; check "
                              "a few rows by listening, consider re-aligning", kind="statistical", group=g,
                              value=b["p50"], threshold=LATE_BIAS_WARN_SEC))
        c = d.get("clipping_rows_share")
        if c is not None and c > CLIP_SHARE_WARN:
            fs.append(Finding("audio.clipping", WARNING, f"{level_key} {g}: {c:.1%} of rows clip "
                              f"(> {CLIP_ROW_RATE:.1%} of samples at full scale)", "check the source and gain",
                              kind="statistical", group=g, value=c, threshold=CLIP_SHARE_WARN))
        ip = d.get("internal_pause_gt_1s_share")
        if ip:
            fs.append(Finding("audio.internal_pauses", INFO, f"{level_key} {g}: {ip:.1%} of rows hold an internal "
                              "pause > 1 s (estimate)", "information only: pauses inside speech are legitimate",
                              kind="info", group=g, value=ip))
    for m in ("trail_sil_est", "late_end_bias_est", "rms_dbfs", "duration"):
        for g, v, z in robust_outliers({g: d[m].get("p50") for g, d in groups.items()}):
            fs.append(Finding(f"outlier.{m}", WARNING, f"{level_key} {g}: median {m} {v} is an outlier among "
                              f"{level_key}s (robust z {z})", "check whether this group is processed differently",
                              kind="statistical", group=g, value=v))
    return fs


def run(manifest: str, valid: str | None = None, rule: mf.GroupRule | None = None, per_group: int | None = None,
        limit: int | None = None, workers: int = 1, cache: str | None = None, analyze: bool = True,
        require_alignment: bool = False, expect_sr: set | None = None, keep_rows: bool = True,
        latents_rate: float | None = None, latents_key: str = "latents", latents_axis: int = 0) -> dict:
    """Profile one manifest (and optionally its validation manifest): the report dict (JSON-serialisable)."""
    t0 = time.time()
    rule = rule or mf.GroupRule()
    rows, schema = mf.load(manifest, rule, limit)
    total = len(rows)
    findings = list(schema) + mf.duplicates(rows)
    sel = mf.unique(mf.select(rows, per_group))
    ch = Cache(cache)
    facts = measure_rows(sel, analyze=analyze, workers=workers, cache=ch, latents_rate=latents_rate,
                         latents_key=latents_key, latents_axis=latents_axis)
    ch.save()
    findings += row_findings(facts, require_alignment=require_alignment, expect_sr=expect_sr)
    counts = summary_counts(facts)
    findings += info_findings(counts)
    by_lang = group_stats(facts, lambda f: f["lang"])
    by_corpus = group_stats(facts, lambda f: f["corpus"])
    by_lc = group_stats(facts, lambda f: f"{f['lang']}/{f['corpus']}")
    findings += statistical_findings(by_lc if len(by_corpus) > 1 else by_lang, "group")
    rep = {"tool": "stit", "version": __version__, "kind": "profile", "manifest": manifest,
           "lines": total, "unique_rows": len(mf.unique(rows)), "measured_rows": len(sel),
           "sampling": ("all unique rows" if per_group is None and limit is None else
                        f"first {per_group} lines per language" if per_group else f"first {limit} lines"),
           "latents_check": ({"frame_rate": latents_rate, "key": latents_key, "axis": latents_axis}
                             if latents_rate else None),
           "counts": counts, "by_lang": by_lang, "by_corpus": by_corpus, "by_lang_corpus": by_lc}
    if valid:
        vrows, vschema = mf.load(valid, rule)
        vfacts = measure_rows(mf.unique(vrows), analyze=False, workers=workers)
        vf = [Finding(f.check, f.level, f.message, f.action, f.kind, "valid", f.value, f.threshold, f.examples)
              for f in list(vschema) + row_findings(vfacts, require_alignment=False)]
        findings += vf + mf.overlap(rows, vrows)
        rep["valid"] = {"manifest": valid, "lines": len(vrows), "counts": summary_counts(vfacts)}
    rep["findings"] = [f.to_dict() for f in findings]
    rep["verdict"] = overall(findings)
    rep["cache"] = {"hits": ch.hits, "misses": ch.misses} if cache else None
    rep["seconds"] = round(time.time() - t0, 2)
    if keep_rows:
        rep["rows"] = [{"lang": f["lang"], "corpus": f["corpus"], **{m: g(f) for m, g in ROW_METRICS.items()}}
                       for f in facts]
    return rep
