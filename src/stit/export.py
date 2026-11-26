"""Listening export: the worst rows per check and language, for a human to check by ear.

``stit export-worst`` rebuilds the Pocket TTS targets (the same rows, cuts and measurements as ``stit validate``)
and writes ``worst.json`` into a new output directory: for each check and language, the N rows with the largest
value, each with its path, manifest line, the time window to listen to (seconds in the audio file) and the reason.

Checks:
  - ``trail_kept``      non-speech kept in the trained EOS target after the energy speech end;
  - ``late_end_bias``   last aligned word end minus energy speech end (aligner late-end bias);
  - ``eos_fix_shift``   with ``--proposal``: the largest proposed shifts of a ``stit eos-fix`` proposal.

With ``--clips`` it also writes one short mono WAV per item (the window only) under ``clips/``. Clips are copies
of dataset audio: write them only on the host that holds the data and never commit them. Nothing is overwritten:
the output directory must not already hold an export.
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

from . import __version__
from . import manifest as mf
from .verdict import INFO, Finding, overall

LEAD_SEC = 2.0    # listening context before the speech end
TAIL_SEC = 0.5    # after the target end


def _items_pocket(chosen: list, res: list) -> dict:
    by = {"trail_kept": defaultdict(list), "late_end_bias": defaultdict(list)}
    for (r, t), m in zip(chosen, res):
        if m.get("unreadable") or m.get("too_short"):
            continue
        tgt = t["end"] - t["cut"]
        sp_end = r.start + t["cut"] + tgt - m["trail_kept"]
        t_end = r.start + t["end"]
        base = {"path": r.path, "line": r.line, "lang": r.lang, "utt_start": r.start,
                "speech_end_est": round(sp_end, 3), "target_end": round(t_end, 3),
                "window": [round(max(r.start, sp_end - LEAD_SEC), 3),
                           round(min(r.start + r.duration, t_end + TAIL_SEC), 3)]}
        by["trail_kept"][r.lang].append({**base, "value": m["trail_kept"],
                                         "reason": f"the EOS target keeps {m['trail_kept']:.2f} s after the energy "
                                                   "speech end (estimate)"})
        lw = m.get("last_word_to_energy_end")
        if lw is not None:
            by["late_end_bias"][r.lang].append({**base, "value": round(-lw, 3),
                                                "reason": f"the last aligned word ends {-lw:+.2f} s after the energy "
                                                          "speech end (estimate)"})
    return by


def _items_proposal(prop: dict, meta: dict) -> dict:
    by = defaultdict(list)
    for p, d in prop.get("rows", {}).items():
        if not d.get("modify") or p not in meta:
            continue
        r = meta[p]
        by[d["lang"]].append({"path": p, "line": r.line, "lang": d["lang"], "utt_start": r.start,
                              "old_end": round(r.start + d["old_end"], 3), "new_end": round(r.start + d["new_end"], 3),
                              "end_class": d.get("end_class"), "word": d.get("word"), "value": d["shift"],
                              "window": [round(r.start + max(0.0, d["est"] - LEAD_SEC), 3),
                                         round(r.start + min(r.duration, d["old_end"] + 0.2 + TAIL_SEC), 3)],
                              "reason": f"proposed end {d['shift']:.2f} s earlier ({d.get('end_class')} ending); "
                                        "check the last word is not cut"})
    return {"eos_fix_shift": by}


def _top(by: dict, n: int) -> dict:
    return {chk: {lg: sorted(v, key=lambda x: (-x["value"], x["line"]))[:n] for lg, v in sorted(d.items())}
            for chk, d in by.items()}


def export_worst(manifest: str, out_dir: str, n: int = 10, rule=None, per_lang=None, langs=None, seed: int = 0,
                 limit=None, workers: int = 1, proposal: str | None = None, clips: bool = False) -> dict:
    from .profiles.pocket_tts_phonemic import collect, measure_targets
    od = Path(out_dir)
    if (od / "worst.json").exists() or (od / "clips").exists():
        raise ValueError(f"{od} already holds an export; choose a new --out-dir (nothing is overwritten)")
    rows, schema = mf.load(manifest, rule or mf.GroupRule(), limit)
    chosen, _ = collect(rows, per_lang, langs, seed)
    res = measure_targets(chosen, workers)
    by = _items_pocket(chosen, res)
    first: dict = {}
    for r in rows:
        first.setdefault(r.path, r)
    if proposal:
        by.update(_items_proposal(json.loads(Path(proposal).read_text(encoding="utf-8")), first))
    worst = _top(by, n)
    written = 0
    if clips:
        import soundfile as sf

        from .audio import read_window
        for chk, d in worst.items():
            (od / "clips" / chk).mkdir(parents=True, exist_ok=False)
            for lg, items in d.items():
                for k, it in enumerate(items):
                    x, sr = read_window(first[it["path"]].audio, it["window"][0], it["window"][1])
                    rel = f"clips/{chk}/{lg}_{k:02d}.wav"
                    sf.write(str(od / rel), x, sr)
                    it["clip"] = rel
                    written += 1
    rep = {"tool": "stit", "version": __version__, "kind": "export_worst", "manifest": manifest, "n": n,
           "seed": seed, "sampling": f"first {per_lang} aligned lines per language" if per_lang else "every line",
           "window": {"before_speech_end_sec": LEAD_SEC, "after_target_end_sec": TAIL_SEC},
           "note": "times are seconds in the audio file; values are energy estimates: listen before acting",
           "clips_written": written, "worst": worst}
    fs = list(schema) + [Finding("export.items", INFO, f"{sum(len(v) for d in worst.values() for v in d.values())} "
                                 f"rows exported for listening ({written} clips)", kind="info")]
    rep["findings"] = [f.to_dict() for f in fs]
    rep["verdict"] = overall(fs)
    od.mkdir(parents=True, exist_ok=True)
    return rep


def text_lines(rep: dict, table) -> list:
    rows = [{"check": c, "lang": lg, "items": len(v), "worst": v[0]["value"] if v else None}
            for c, d in rep["worst"].items() for lg, v in d.items()]
    return [f"top {rep['n']} per check and language; {rep['clips_written']} clips"] + \
        table(rows, ["check", "lang", "items", "worst"])
