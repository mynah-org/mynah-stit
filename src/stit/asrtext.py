"""Orthographic ASR transcripts (``stit.asr/0``) and the text measures computed from them (stdlib only; EXPERIMENTAL).

Two evaluator families are kept apart everywhere:

- ORTHOGRAPHIC ASR (this module): a speech recogniser writes TEXT (``stit.asr/0``, runner
  ``examples/runners/omni_asr_runner.py``); measures compare it with the requested text (WER, CER, missing / repeated
  endings, inserted material, prompt leakage, manifest transcript consistency). Observation measures start with
  ``asr_`` or come from the ``text_content`` evaluator with the ASR as ``upstream``.
- ACOUSTIC PHONE RECOGNITION (``stit.recognition``, ``stit.recognition/0``): phones observed in the audio.

An ASR transcript converted to IPA with a G2P is NOT an observation of the acoustic realisation: this module never
writes such a string, and nothing derived from text may be fed to ``stit.recognition`` as ``phones``.

A record (one per transcribed file):

    {"schema": "stit.asr/0", "item": "...", "system": "...",
     "asr": {"name", "version", "weights_sha256", "weights_bytes", "tokens_sha256", "precision", "decoder"},
     "status": "MEASURED" | "ABSTAINED" | "ERROR", "reason": "", "text": "raw transcript",
     "words": [{"w", "t0", "t1", "conf"}] | null, "mean_confidence": 0.93 | null, "audio_sha256": "..."}

Text normalisation: ``stit.content.norm`` (NFKC, lower case, punctuation and symbols removed, single spaces), the
normaliser of the frozen ``text_content`` v1 evaluator; its identity is part of every observation (``TEXTNORM``).

Measures (evaluator ``asr_text`` v1, upstream = the ASR identity):

    asr_wer, asr_cer        word / character error rate against the requested text (numeric)
    asr_gross               asr_cer > 0.5
    asr_empty               normalised transcript under 2 characters for a reference of 5 or more
    asr_extra_head          words before the best match of the reference make up >= 15 % of the transcript and at
                            least 2 words (material inserted before the requested text: echo, continuation)
    asr_prompt_leak         share of the transcript's word bigrams found in the voice prompt's text and not in the
                            requested text (needs the prompt text: field ``prompt_text`` or an ASR record of the
                            prompt with system "prompt"); asr_prompt_leak_flag = > 0.2
plus, through ``stit.content`` (evaluator ``text_content`` v1): tail_missing, tail_missing_frac, prefix_truncation,
tail_error_rate, tail_repeat.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import content
from . import observation as obs
from .phonetics import align

SCHEMA = "stit.asr/0"
NAME, VERSION = "asr_text", "1"
TEXTNORM = {"name": "stit.content.norm", "version": content.VERSION}
CFG = {"gross_cer": 0.5, "extra_head_share": 0.15, "extra_head_words": 2, "leak_flag": 0.2, "empty_chars": 2,
       "empty_min_ref": 5}
FAULT_FLAGS = {"cut_tail": ["tail_missing"], "repeat_tail": ["tail_repeat"],
               "prepend_echo": ["asr_extra_head", "asr_prompt_leak_flag"]}


def validate(r: dict) -> list:
    p = []
    if r.get("schema") != SCHEMA:
        p.append(f"schema must be {SCHEMA}")
    for k in ("item", "system"):
        if not isinstance(r.get(k), str) or not r.get(k):
            p.append(f"{k} must be a non-empty string")
    a = r.get("asr")
    if not isinstance(a, dict) or not a.get("name") or not a.get("version"):
        p.append("asr needs name and version")
    st = r.get("status", "MEASURED")
    if st not in obs.STATUSES:
        p.append(f"status must be one of {obs.STATUSES}")
    if st == "MEASURED" and not isinstance(r.get("text"), str):
        p.append("a MEASURED record needs a text")
    if st != "MEASURED" and not r.get("reason"):
        p.append(f"{st} needs a reason")
    if "phones" in r or "ipa" in r:
        p.append("an orthographic ASR record holds text, never phones / IPA (G2P of ASR text is not an acoustic "
                 "observation)")
    return p


def load(path: str) -> list:
    out = []
    for n, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            r = json.loads(line)
            pr = validate(r)
            if pr:
                raise ValueError(f"{path}:{n}: " + "; ".join(pr))
            out.append(r)
    return out


def asr_id(r: dict) -> dict:
    return {k: v for k, v in (r.get("asr") or {}).items() if v is not None}


def evaluator(asr: dict, cfg: dict | None = None) -> dict:
    c = dict(CFG, **(cfg or {}), textnorm=TEXTNORM)
    return {"name": NAME, "version": VERSION, "weights_sha256": None,
            "config_sha256": hashlib.sha256(json.dumps(c, sort_keys=True).encode()).hexdigest(),
            "upstream": [asr]}


# --------------------------------------------------------------------------------------------- measures (pure)
def _ed(a: list, b: list) -> int:
    return sum(1 for x, y in align(a, b) if x != y)


def wer_cer(ref: str, hyp: str) -> tuple:
    r, h = content.norm(ref), content.norm(hyp)
    rw, hw = r.split(), h.split()
    rc, hc = list(r.replace(" ", "")), list(h.replace(" ", ""))
    wer = _ed(rw, hw) / len(rw) if rw else None
    cer = _ed(rc, hc) / len(rc) if rc else None
    return (None if wer is None else round(wer, 4)), (None if cer is None else round(cer, 4))


def extra_head(ref: str, hyp: str, cfg: dict | None = None) -> tuple:
    """(words before the best semi-global match of the reference, share of the transcript, flag) (pure)."""
    c = dict(CFG, **(cfg or {}))
    r, h = content.norm(ref).split(), content.norm(hyp).split()
    if not r or not h:
        return 0, 0.0, False
    n, m = len(h), len(r)
    prev, start = [0] * (n + 1), list(range(n + 1))          # free start in the transcript
    for i in range(1, m + 1):
        cur, st = [i] + [0] * n, [0] + [0] * n
        for j in range(1, n + 1):
            cand = [(prev[j - 1] + (h[j - 1] != r[i - 1]), start[j - 1]), (prev[j] + 1, start[j]),
                    (cur[j - 1] + 1, st[j - 1])]
            cur[j], st[j] = min(cand)
        prev, start = cur, st
    j = min(range(n + 1), key=lambda k: (prev[k], -k))
    before = start[j]
    share = before / n
    return before, round(share, 4), before >= c["extra_head_words"] and share >= c["extra_head_share"]


def prompt_leak(hyp: str, ref: str, prompt_text: str) -> float:
    def bigrams(s):
        w = content.norm(s).split()
        return [tuple(w[i:i + 2]) for i in range(len(w) - 1)]
    hb, pb, rb = bigrams(hyp), set(bigrams(prompt_text)), set(bigrams(ref))
    return round(sum(1 for b in hb if b in pb and b not in rb) / max(1, len(hb)), 4)


def observe(rows: list, records: list, cfg: dict | None = None, ref_field: str = "text") -> list:
    """Observations of generation-format rows (``key``, ``system``, ``lang``, ``condition``, ``item``, requested text in
    ``ref_field``) from ASR records (pure). A row without a record gets none (counted missing by suites)."""
    c = dict(CFG, **(cfg or {}))
    rec = {(r["system"], r["item"]): r for r in records}
    out, text_rows = [], []
    for row in rows:
        x = rec.get((row["system"], row["key"]))
        if x is None:
            continue
        ev = evaluator(asr_id(x), cfg)
        sc = dict(lang=row.get("lang"), condition=row.get("condition"), cluster=str(row["item"]))
        names = ["asr_wer", "asr_cer", "asr_gross", "asr_empty", "asr_extra_head"]
        ref = row.get(ref_field) or ""
        if x.get("status", "MEASURED") != "MEASURED" or not ref.strip():
            st = x.get("status") if x.get("status", "MEASURED") != "MEASURED" else obs.ABSTAINED
            why = x.get("reason") or f"no requested text ({ref_field})"
            out += [obs.make(row["key"], row["system"], ev, q, None, st, why, None, **sc) for q in names]
            continue
        hyp = x.get("text") or ""
        wer, cer = wer_cer(ref, hyp)
        nh, nr = len(content.norm(hyp).replace(" ", "")), len(content.norm(ref).replace(" ", ""))
        _, _, eh = extra_head(ref, hyp, c)
        vals = {"asr_wer": wer, "asr_cer": cer, "asr_gross": None if cer is None else cer > c["gross_cer"],
                "asr_empty": nr >= c["empty_min_ref"] and nh < c["empty_chars"], "asr_extra_head": eh}
        for q in names:
            v = vals[q]
            out.append(obs.make(row["key"], row["system"], ev, q, v, obs.MEASURED if v is not None else
                                obs.ABSTAINED, "" if v is not None else "empty reference", None, **sc))
        ptext = row.get("prompt_text")
        if ptext is None and row.get("voice_prompt"):
            pr = rec.get(("prompt", row["voice_prompt"]))
            ptext = pr.get("text") if pr and pr.get("status", "MEASURED") == "MEASURED" else None
        if row.get("voice_prompt") or row.get("prompt_text") is not None:
            if ptext is None:
                for q in ("asr_prompt_leak", "asr_prompt_leak_flag"):
                    out.append(obs.make(row["key"], row["system"], ev, q, None, obs.ABSTAINED,
                                        "no text of the voice prompt", None, **sc))
            else:
                lk = prompt_leak(hyp, ref, ptext)
                out.append(obs.make(row["key"], row["system"], ev, "asr_prompt_leak", lk, **sc))
                out.append(obs.make(row["key"], row["system"], ev, "asr_prompt_leak_flag", lk > c["leak_flag"],
                                    **sc))
        text_rows.append({"item": row["key"], "system": row["system"], "lang": row.get("lang"),
                          "condition": row.get("condition"), "ref": ref, "hyp": hyp, "_asr": asr_id(x),
                          "_cluster": str(row["item"])})
    by_asr: dict = {}
    for t in text_rows:
        by_asr.setdefault(json.dumps(t["_asr"], sort_keys=True), []).append(t)
    for k, ts in by_asr.items():
        for o in content.observe([{kk: v for kk, v in t.items() if not kk.startswith("_")} for t in ts],
                                 upstream=[json.loads(k)]):
            o["scope"]["unit"] = next(t["_cluster"] for t in ts if t["item"] == o["item"])
            out.append(o)
    return out


# --------------------------------------------------------------------------------------------- calibration (pure)
def calibrate(clean: list, faulty: list, records: list, max_fp: float = 0.1, min_rate: float = 0.7,
              min_n: int = 10, cfg: dict | None = None, source: str = "", date: str = "") -> dict:
    """Cells per language for the ASR content flags, from REAL recordings (``clean``, system e.g. "real") and the same
    recordings with planted faults (``faulty``, each row with ``fault`` = cut_tail | repeat_tail | prepend_echo and its
    own system name). Tests: ``clean_fp`` (flag rate on clean <= ``max_fp``) and, where a fault targets the flag,
    ``sensitivity`` (flag rate on that fault >= ``min_rate``). Fewer than ``min_n`` items -> not tested."""
    from . import calibration
    o = observe(clean + faulty, records, cfg)
    kind = {(r["system"], r["key"]): r.get("fault") for r in faulty}
    flags = ["asr_gross", "asr_empty", "asr_extra_head", "asr_prompt_leak_flag", "tail_missing", "tail_repeat",
             "prefix_truncation"]
    by: dict = {}
    evs: dict = {}
    for x in o:
        if x["measure"] not in flags or x["status"] != obs.MEASURED or not isinstance(x["value"], bool):
            continue
        f = kind.get((x["system"], x["item"]))
        by.setdefault((x["scope"]["lang"], x["measure"], f or "clean"), []).append(x["value"])
        evs[x["measure"]] = x["evaluator"]
    cells = []
    for lang in sorted({k[0] for k in by}, key=str):
        for m in flags:
            if m not in evs:
                continue
            clean_v = by.get((lang, m, "clean"), [])
            tests = {}
            if len(clean_v) >= min_n:
                fp = sum(clean_v) / len(clean_v)
                tests["clean_fp"] = {"n": len(clean_v), "rate": round(fp, 4), "max": max_fp, "pass": fp <= max_fp,
                                     "data": "real recordings of the requested text"}
                for fault, targets in FAULT_FLAGS.items():
                    if m in targets:
                        fv = by.get((lang, m, fault), [])
                        if len(fv) >= min_n:
                            rate = sum(fv) / len(fv)
                            tests["sensitivity"] = {"fault": fault, "n": len(fv), "rate": round(rate, 4),
                                                    "min": min_rate, "pass": rate >= min_rate}
            c = calibration.cell(evs[m], m, tests, lang=lang, source=source, date=date)
            if not tests:
                c["reason"] = f"{len(clean_v)} clean recordings (< {min_n})"
            cells.append(c)
    return calibration.registry(cells)


def consistency(rows: list, records: list, max_cer: float = 0.5, ref_field: str = "text") -> dict:
    """Manifest audio / transcript consistency (pure): per row the ASR CER against the manifest's text; rows above
    ``max_cer`` are listed as mismatch CANDIDATES (INVESTIGATE: the recogniser may be the one failing; read the
    language's calibration first). Per language: n, median CER, candidates."""
    rec = {(r["system"], r["item"]): r for r in records}
    per: dict = {}
    cands = []
    for row in rows:
        x = rec.get((row["system"], row["key"]))
        if x is None or x.get("status", "MEASURED") != "MEASURED" or not (row.get(ref_field) or "").strip():
            continue
        _, cer = wer_cer(row[ref_field], x.get("text") or "")
        per.setdefault(row.get("lang"), []).append(cer)
        if cer is not None and cer > max_cer:
            cands.append({"key": row["key"], "lang": row.get("lang"), "cer": cer, "ref": row[ref_field][:120],
                          "hyp": (x.get("text") or "")[:120]})
    langs = {}
    for lg, v in per.items():
        v = sorted(x for x in v if x is not None)
        langs[lg] = {"n": len(v), "median_cer": v[len(v) // 2] if v else None,
                     "candidates": sum(1 for x in v if x > max_cer)}
    return {"languages": langs, "candidates": cands[:200], "max_cer": max_cer}


# --------------------------------------------------------------------------------------------- cascade (pure)
CASCADE = {"min_confidence": 0.85, "min_chars": 5, "near_cer": 0.1}
CASCADE_FLAGS = ("asr_gross", "asr_empty", "asr_extra_head", "asr_prompt_leak_flag", "tail_missing", "tail_repeat")


def uncertain(row: dict, record: dict, cfg: dict | None = None, ref_field: str = "text") -> list:
    """Why a first-pass (small model) transcript is uncertain, [] when it is not (pure): an error / abstention, a mean
    CTC confidence under ``min_confidence``, a transcript under ``min_chars`` characters, or a CER within ``near_cer``
    of the gross threshold (the gate's decision could flip)."""
    c = dict(CASCADE, **(cfg or {}))
    if record is None or record.get("status", "MEASURED") != "MEASURED":
        return ["no usable first-pass transcript"]
    why = []
    mc = record.get("mean_confidence")
    if mc is not None and mc < c["min_confidence"]:
        why.append(f"mean confidence {mc} < {c['min_confidence']}")
    if len(content.norm(record.get("text") or "").replace(" ", "")) < c["min_chars"]:
        why.append("empty or very short transcript")
    _, cer = wer_cer(row.get(ref_field) or "", record.get("text") or "")
    if cer is not None and abs(cer - CFG["gross_cer"]) < c["near_cer"]:
        why.append(f"CER {cer} near the gross threshold {CFG['gross_cer']}")
    return why


def cascade_compare(rows: list, first: list, second: list, ref_field: str = "text") -> dict:
    """How often the second model changes a flag of the first, on the rows both transcribed (pure), split into the
    rows the first pass called uncertain and the others."""
    a = {(x["system"], x["item"]): x for x in first}
    b = {(x["system"], x["item"]): x for x in second}
    both = [r for r in rows if (r["system"], r["key"]) in a and (r["system"], r["key"]) in b]

    def flags(recs, rr):
        out = {}
        for o in observe(rr, recs, ref_field=ref_field):
            if o["measure"] in CASCADE_FLAGS and o["status"] == "MEASURED":
                out[(o["system"], o["item"], o["measure"])] = o["value"]
        return out
    fa, fb = flags(first, both), flags(second, both)
    res = {}
    for grp in ("uncertain", "certain"):
        sel = [r for r in both if bool(uncertain(r, a[(r["system"], r["key"])], ref_field=ref_field)) ==
               (grp == "uncertain")]
        changed = items_changed = 0
        n_flags = 0
        for r in sel:
            ch = False
            for m in CASCADE_FLAGS:
                k = (r["system"], r["key"], m)
                if k in fa and k in fb:
                    n_flags += 1
                    if fa[k] != fb[k]:
                        changed += 1
                        ch = True
            items_changed += ch
        res[grp] = {"items": len(sel), "items_with_a_changed_flag": items_changed,
                    "share_items_changed": round(items_changed / len(sel), 4) if sel else None,
                    "flags_compared": n_flags, "flags_changed": changed}
    return {"rows_compared": len(both), "groups": res, "flags": list(CASCADE_FLAGS)}
