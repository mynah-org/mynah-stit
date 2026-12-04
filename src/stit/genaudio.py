"""Generated-audio observations from a generation manifest (``stit.generation/0``; numpy + soundfile; EXPERIMENTAL).

A generation manifest is JSONL, one row per generated file:

    {"item": "W_sw_1/iso_base",          # what was asked (text x condition); the statistical unit of a comparison
     "system": "candidate-a",            # checkpoint / runtime / policy that produced the file
     "seed": 11,                         # sampling seed (optional); item + seed = the matched key
     "audio": "wav/W_sw_1__s11.wav",     # absolute, or relative to the manifest's directory (never the cwd)
     "lang": "sw", "text": "...", "ipa": "t͡ʃakˈula",          # requested content (ipa is what the system was told)
     "target_ipa": "t͡ʃakˈula",          # optional: the span whose realisation is checked (a word in a carrier)
     "condition": "isolated",            # optional: position / setting group (e.g. isolated, carrier_final)
     "kind": "word",                     # optional: word | sentence | ... (normal-sentence preservation)
     "settings": {"cfg": 3.0},           # inference settings (recorded, never interpreted)
     "voice_prompt": "voices/sw.wav",    # optional voice prompt (prompt checks, output-vs-prompt level)
     "hit_cap": false,                   # optional: generation stopped at its frame cap (from the generator)
     "frames": 41,                       # optional: generated frame count (from the generator)
     "observations": [{"measure": "voice_cos", "value": 0.98, "evaluator": {"name": "...", "version": "1"}}]}

What this module measures (evaluator ``genaudio`` v1, over ``stit.acoustic`` v1 measures; energy estimates):

    integrity   audio_missing, audio_unreadable, audio_nonfinite (hard integrity: never statistical)
    level       empty (active speech < ``empty_active_s``, or ``frames`` <= ``empty_max_frames`` when the generator
                reports its frame count: a stop at frame 1-2), near_silent (active level < -45 dBFS), very_quiet
                (< -32 dBFS), clipped (clip share > 0.001)
    timing      long_lead (> 0.4 s), long_trail (> 0.5 s), internal_pause (> 0.3 s for <= 12 phones, else 0.6 s),
                premature_end (< 0.045 s of active speech per requested phone), overlong (> 0.22 s per phone),
                cap_hit (from the generator; ABSTAINED when the manifest does not say)
    prompt      prompt_missing / prompt_near_silent / prompt_level_out_of_range (-30..-14 dBFS active level) /
                prompt_snr_low (< 25 dB) / prompt_clipped, and output_minus_prompt_db (numeric)
    numeric     active_s_est, sec_per_phone, active_level_dbfs, snr_db_est, lead / trail / pause seconds

Thresholds are those of the earlier project scripts this module replaces and are configurable (``CFG``); they were
set on one project's short-utterance material and
are not calibrated harm thresholds. Every flag is a boolean observation (True = the failure the gate is about), so
the suite engine (``stit.suite``) can count it over the attempted items with matched seeds. Recogniser-, speaker- and
SSL-based measures are not computed here: they arrive as observations from external runners (``stit.recognition``
for phone transcripts, ``observations`` in the manifest or a separate JSONL for anything else).
"""
from __future__ import annotations

import hashlib
import json
import unicodedata
from pathlib import Path

from . import acoustic
from . import observation as obs
from .manifest import path_base_findings
from .verdict import FAIL, INFO, Finding

SCHEMA = "stit.generation/0"
NAME, VERSION = "genaudio", "1"
CFG = {"empty_active_s": 0.15, "empty_max_frames": 2, "near_silent_dbfs": -45.0, "quiet_dbfs": -32.0,
       "clip_frac": 0.001,
       "long_lead_s": 0.4, "long_trail_s": 0.5, "pause_short_s": 0.3, "pause_long_s": 0.6, "short_phones": 12,
       "premature_s_per_phone": 0.045, "overlong_s_per_phone": 0.22, "prompt_window_s": None,
       "prompt_level_dbfs": [-30.0, -14.0], "prompt_snr_db": 25.0, "prompt_near_silent_dbfs": -45.0}
FLAGS = ("audio_missing", "audio_unreadable", "audio_nonfinite", "empty", "near_silent", "very_quiet", "clipped",
         "long_lead", "long_trail", "internal_pause", "premature_end", "overlong", "cap_hit")
PROMPT_FLAGS = ("prompt_missing", "prompt_near_silent", "prompt_level_out_of_range", "prompt_snr_low",
                "prompt_clipped")
NUMERIC = ("active_s_est", "sec_per_phone", "active_level_dbfs", "snr_db_est", "lead_s_est", "trail_s_est",
           "max_internal_pause_s_est", "duration_s", "output_minus_prompt_db")
INTEGRITY = ("audio_missing", "audio_unreadable", "audio_nonfinite")
# characters that do not count as a phone: stress, length, tie bars, modifiers, tone
DROP = set("ˈˌː͡ʼ’ʰʲʷ˥˦˧˨˩ⁿᵐᵑ.̃ ̩̯")


def nphones(ipa: str) -> int:
    """Requested phone count of an IPA string: base characters without marks, stress, length or tone (pure; the
    definition the timing thresholds were set with). At least 1."""
    return max(1, sum(1 for c in unicodedata.normalize("NFD", ipa or "") if c not in DROP
                      and not unicodedata.combining(c) and not c.isspace()))


def key(row: dict) -> str:
    """The matched key of a generation: item, plus #s<seed> when the row has a seed (pure)."""
    return f"{row['item']}#s{row['seed']}" if row.get("seed") is not None else str(row["item"])


def config(cfg: dict | None = None) -> dict:
    return dict(CFG, **(cfg or {}))


def evaluator(cfg: dict | None = None, acoustic_cfg: dict | None = None) -> dict:
    c = config(cfg)
    return {"name": NAME, "version": VERSION, "weights_sha256": None,
            "config_sha256": hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(),
            "upstream": [acoustic.evaluator(acoustic_cfg)]}


# --------------------------------------------------------------------------------------------- manifest
def item_filter(spec: str | None):
    """The set of item ids a ``--filter`` selects: a file (one id per line, or a JSON list) or a comma list; None =
    every item. Selecting at scoring time keeps a training plan, its hash and its adapter contract untouched."""
    if not spec:
        return None
    p = Path(spec)
    if p.exists():
        txt = p.read_text(encoding="utf-8").strip()
        ids = json.loads(txt) if txt.startswith("[") else [x.strip() for x in txt.splitlines()]
    else:
        ids = spec.split(",")
    return {str(x) for x in ids if str(x).strip()}


def load(path: str, root: str | None = None, only: set | None = None) -> tuple:
    """(rows, findings) of a generation manifest. Relative paths resolve against ``root`` when given, else the
    manifest's directory; paths that only resolve from the working directory are integrity FAILs. Each row gets
    ``key``, ``audio_resolved`` and ``prompt_resolved`` (reads the manifest and file metadata)."""
    base = Path(root).resolve() if root else Path(path).resolve().parent
    rows, fs, seen = [], [], {}
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
        except json.JSONDecodeError as e:
            fs.append(Finding("schema.json", FAIL, f"line {n}: not valid JSON ({e.msg})", "fix the line",
                              examples=[n]))
            continue
        miss = [k for k in ("item", "system", "audio") if not r.get(k) and r.get(k) != 0]
        if miss:
            fs.append(Finding("schema.required", FAIL, f"line {n}: missing {', '.join(miss)}",
                              "every generation row needs item, system and audio", examples=[n]))
            continue
        if only is not None and str(r["item"]) not in only:
            continue
        r = dict(r, line=n, key=key(r))
        k = (r["system"], r["key"])
        if k in seen:
            fs.append(Finding("schema.duplicate_generation", FAIL, f"line {n}: {r['system']} {r['key']} already on "
                              f"line {seen[k]}", "one row per system, item and seed", examples=[n]))
            continue
        seen[k] = n
        for f, out in (("audio", "audio_resolved"), ("voice_prompt", "prompt_resolved")):
            p = r.get(f)
            r[out] = None if not p else str(p if Path(p).is_absolute() else base / p)
        rows.append(r)
    fs += path_base_findings([(r["line"], r["audio"]) for r in rows]
                             + [(r["line"], r["voice_prompt"]) for r in rows if r.get("voice_prompt")], base)
    return rows, fs


def attempted(rows: list) -> dict:
    """The attempted universe for ``stit.suite`` ({key: {lang, condition, unit, kind, n_phones}}), with the systems
    that attempted each key (pure). Every key attempted by any system is in it, so an item one system lost stays in
    that system's denominator. ``n_phones``: requested phone count (``nphones`` of the row's ``ipa``; None without
    one), used for the short-utterance stratum of the backbone-adaptation EOS check."""
    out = {}
    for r in rows:
        u = out.setdefault(r["key"], {"lang": r.get("lang"), "condition": r.get("condition"), "unit": str(r["item"]),
                                      "kind": r.get("kind"), "n_phones": nphones(r["ipa"]) if r.get("ipa") else None,
                                      "systems": []})
        u["systems"].append(r["system"])
    return out


def matching(rows: list, systems: list) -> dict:
    """Which keys each system lacks among the keys the others attempted (pure)."""
    keys = {s: {r["key"] for r in rows if r["system"] == s} for s in systems}
    allk = set().union(*keys.values()) if keys else set()
    return {"keys": len(allk), "matched": len(set.intersection(*keys.values())) if keys else 0,
            "missing": {s: sorted(allk - k)[:20] for s, k in keys.items() if allk - k},
            "missing_counts": {s: len(allk - k) for s, k in keys.items()}}


# --------------------------------------------------------------------------------------------- flags (pure)
def flags(m: dict | None, row: dict, prompt: dict | None, cfg: dict | None = None) -> dict:
    """{measure: True | False | None} of one generation from its acoustic measures (``None`` = cannot be judged,
    e.g. no requested IPA for a per-phone rate, no cap field). ``m`` None = the audio is missing or unreadable."""
    c = config(cfg)
    out = {f: None for f in FLAGS}
    if m is None:
        return out
    n = nphones(row.get("ipa") or "") if row.get("ipa") else None
    act = m.get("active_s_est") or 0.0
    fr = row.get("frames")
    empty = bool(m.get("silent")) or act < c["empty_active_s"] or (
        isinstance(fr, (int, float)) and not isinstance(fr, bool) and fr <= c["empty_max_frames"])
    lvl = m.get("active_level_dbfs")
    out.update(empty=empty, near_silent=empty or lvl is None or lvl < c["near_silent_dbfs"],
               very_quiet=empty or lvl is None or lvl < c["quiet_dbfs"],
               clipped=(m.get("clip_frac") or 0.0) > c["clip_frac"])
    if empty:                       # timing of a clip without speech is not defined: the failure is "empty"
        for f in ("long_lead", "long_trail", "internal_pause", "premature_end", "overlong"):
            out[f] = None
    else:
        out["long_lead"] = (m.get("lead_s_est") or 0.0) > c["long_lead_s"]
        out["long_trail"] = (m.get("trail_s_est") or 0.0) > c["long_trail_s"]
        lim = c["pause_short_s"] if (n or 0) <= c["short_phones"] else c["pause_long_s"]
        out["internal_pause"] = (m.get("max_internal_pause_s_est") or 0.0) > lim
        if n:
            spp = act / n
            out["premature_end"] = spp < c["premature_s_per_phone"]
            out["overlong"] = spp > c["overlong_s_per_phone"]
    if row.get("hit_cap") is not None:
        out["cap_hit"] = bool(row["hit_cap"])
    return out


def prompt_flags(p: dict | None, has_prompt: bool, cfg: dict | None = None) -> dict:
    """Voice-prompt checks: True = the prompt has the problem (pure)."""
    c = config(cfg)
    if not has_prompt:
        return {f: None for f in PROMPT_FLAGS}
    if p is None:
        return {"prompt_missing": True, **{f: None for f in PROMPT_FLAGS[1:]}}
    lvl = p.get("active_level_dbfs")
    lo, hi = c["prompt_level_dbfs"]
    silent = bool(p.get("silent")) or lvl is None
    return {"prompt_missing": False,
            "prompt_near_silent": silent or lvl < c["prompt_near_silent_dbfs"],
            "prompt_level_out_of_range": silent or not (lo <= lvl <= hi),
            "prompt_snr_low": silent or (p.get("snr_db_est") is not None and p["snr_db_est"] < c["prompt_snr_db"]),
            "prompt_clipped": (p.get("clip_frac") or 0.0) > c["clip_frac"]}


# --------------------------------------------------------------------------------------------- measurement
def measure_file(path: str | None, acoustic_cfg: dict | None = None, cache: dict | None = None) -> tuple:
    """(measures | None, problem) of one audio file; ``cache`` {(path, size, mtime_ns): result} is filled in place
    (reads the file)."""
    import os
    if not path or not os.path.exists(path):
        return None, "missing"
    st = os.stat(path)
    ck = (path, st.st_size, st.st_mtime_ns, json.dumps(acoustic.config(acoustic_cfg), sort_keys=True))
    if cache is not None and ck in cache:
        return cache[ck]
    x, sr, prob = acoustic.read(path)
    res = (None, prob) if x is None or prob else (acoustic.measure(x, sr, acoustic_cfg), "")
    if prob and x is not None:
        res = (None, "nonfinite")
    if cache is not None:
        cache[ck] = res
    return res


def observe(rows: list, cfg: dict | None = None, acoustic_cfg: dict | None = None) -> tuple:
    """(observations, per-row measures) for every generation row (reads the audio). Integrity flags are always
    MEASURED; a flag that cannot be judged is ABSTAINED with its reason; extra observations listed in a row are
    passed through (they must name their evaluator)."""
    ev = evaluator(cfg, acoustic_cfg)
    pcfg = dict(acoustic_cfg or {}, window_s=config(cfg)["prompt_window_s"])
    cache: dict = {}
    out, per_row = [], {}
    for r in rows:
        m, prob = measure_file(r["audio_resolved"], acoustic_cfg, cache)
        pm, pprob = (measure_file(r["prompt_resolved"], pcfg, cache) if r.get("prompt_resolved") else (None, ""))
        fl = flags(m, r, pm, cfg)
        fl.update(audio_missing=prob == "missing", audio_unreadable=prob.startswith("unreadable"),
                  audio_nonfinite=prob == "nonfinite")
        pf = prompt_flags(pm, bool(r.get("voice_prompt")), cfg)
        sc = dict(lang=r.get("lang"), condition=r.get("condition"), cluster=str(r["item"]))

        def put(measure, value, why="", unit=None, r=r, sc=sc):
            if value is None:
                out.append(obs.make(r["key"], r["system"], ev, measure, None, obs.ABSTAINED, why or "not defined",
                                    unit, **sc))
            else:
                out.append(obs.make(r["key"], r["system"], ev, measure, value, obs.MEASURED, "", unit, **sc))
        for f in FLAGS:
            v = fl[f]
            why = (f"audio {prob}" if m is None and f not in INTEGRITY else
                   "the manifest gives no cap information" if f == "cap_hit" else
                   "no requested IPA (per-phone rate)" if f in ("premature_end", "overlong") and not r.get("ipa")
                   else "no speech in the clip: timing undefined (see empty)")
            put(f, v, why)
        if r.get("voice_prompt"):
            for f in PROMPT_FLAGS:
                put(f, pf[f], f"prompt {pprob}" if pm is None else "prompt not measurable")
        n = nphones(r.get("ipa") or "") if r.get("ipa") else None
        num = dict(m or {})
        num["sec_per_phone"] = (round(num["active_s_est"] / n, 4) if m and n and num.get("active_s_est") is not None
                                and not num.get("silent") else None)
        num["output_minus_prompt_db"] = (round(m["active_level_dbfs"] - pm["active_level_dbfs"], 2) if m and pm and
                                         m.get("active_level_dbfs") is not None and
                                         pm.get("active_level_dbfs") is not None else None)
        for q in NUMERIC:
            if m is None:
                continue
            put(q, num.get(q), "not defined for this clip", acoustic.UNITS.get(q, "dB" if q.endswith("_db") else
                                                                              "s" if q == "sec_per_phone" else None))
        for x in r.get("observations") or []:
            e = x.get("evaluator") or {}
            if not e.get("name") or not e.get("version"):
                raise ValueError(f"line {r['line']}: a precomputed observation needs evaluator name and version")
            st = x.get("status", obs.MEASURED if x.get("value") is not None else obs.ABSTAINED)
            out.append(obs.make(r["key"], r["system"], e, x["measure"], x.get("value"), st,
                                x.get("reason", "" if st == obs.MEASURED else "no value"), x.get("unit"), **sc))
        per_row[(r["system"], r["key"])] = {"audio": m, "prompt": pm, "flags": fl, "prompt_flags": pf}
    return out, per_row


def integrity_findings(rows: list, per_row: dict) -> list:
    """Hard integrity findings of the generated files (pure)."""
    fs = []
    for f, msg in (("audio_missing", "generated audio file missing"), ("audio_unreadable", "unreadable audio"),
                   ("audio_nonfinite", "NaN or inf samples")):
        bad = [f"{r['system']} {r['key']}: {r['audio']}" for r in rows
               if per_row[(r["system"], r["key"])]["flags"].get(f)]
        if bad:
            fs.append(Finding(f"integrity.{f}", FAIL, f"{len(bad)} generations: {msg}",
                              "an attempted item without usable audio stays in every denominator as a failure; fix "
                              "the generator or the paths", examples=bad[:5], value=len(bad)))
    if not fs:
        fs.append(Finding("integrity.generated_audio", INFO, f"{len(rows)} generated files present and readable",
                          kind="info"))
    return fs
