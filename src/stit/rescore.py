"""Rescore phone-recognition readouts under the segmentation contract (stdlib only; EXPERIMENTAL).

A scorer that reduces both sides to base letters forgives every marked phone (tʰ scored as t, ã as a, kʼ as k). This
module recomputes phone error rates of an existing evaluation from:

- the evaluation's ``results.json`` (``records``: condition, filename, seed, language, ipa; ``references``: real
  recordings with filename, language, ipa) and, for the old numbers, the scorer's ``per.json`` (``items`` with
  condition, filename, seed, edits, ref_len);
- ``stit.recognition/0`` records of the SAME audio with the recogniser's raw tokens (item ``condition|filename|seed``
  for generations, ``ref|filename`` for real recordings), because the old transcripts were already reduced;
- the recogniser's output inventory, to find the marks it can never emit.

Scoring: both sides through ``stit.ipa-seg/1`` with the recogniser equivalences (``ascii_g``, ``untie``,
``ignore_stress``, ``ignore_tone``) plus ``strip_marks`` of the recogniser-blind marks. Positions whose reference
segment carried a blind mark are counted as UNSUPPORTED (the mark cannot be scored with this recogniser; its base is
still scored), never "recovered". The report gives, per condition and language, the old PER (same items), the new
PER, the real-speech floor old / new, the model-minus-reference-condition difference old / new, and per marked
reference phone how often the recogniser emitted it exactly.
"""
from __future__ import annotations

import collections

from . import __version__
from . import phonetics as P
from . import segmentation as SEG
from .phonemes import SUPRA
from .recognition import RECOGNISER_EQ, hyp_segments


def _per(pairs: list) -> float | None:
    n = sum(len(r) for r, _ in pairs)
    if not n:
        return None
    err = 0
    for r, h in pairs:
        e = P.error_rates(P.align(r, h))
        err += e["sub"] + e["del"] + e["ins"]
    return round(err / n, 4)


def rescore(results: dict, per: dict | None, records: list, vocab: list, reference_condition: str | None = None
            ) -> dict:
    rec = {(r["item"]): r for r in records if r.get("status", "MEASURED") == "MEASURED"}
    label_segs = [s for x in results.get("records", []) + results.get("references", [])
                  for s in SEG.segments(x["ipa"])]
    blind = "".join(c for c in SEG.recogniser_blind_marks(vocab, label_segs) if c not in SUPRA)
    from .recognition import unemittable
    blind_bases = sorted({s for s in unemittable(vocab, sorted({x[:1] for x in label_segs if x and x not in SUPRA
                                                                and x[:1] not in SEG.PREFIX_MARKS}))})
    eq = list(RECOGNISER_EQ) + ([f"strip_marks:{blind}"] if blind else [])
    old = {(i["condition"], i["filename"], i["seed"]): i for i in (per or {}).get("items", [])}
    groups = collections.defaultdict(lambda: {"new": [], "old_edits": 0, "old_len": 0, "unsupported": 0, "n": 0})
    marked = collections.defaultdict(lambda: collections.Counter())

    def score(key_group, ipa, toks):
        full = SEG.segments(ipa, RECOGNISER_EQ)
        ref = SEG.apply(full, eq[len(RECOGNISER_EQ):]) if blind else full
        hyp = hyp_segments(toks, eq)[0]
        g = groups[key_group]
        g["new"].append((ref, hyp))
        g["n"] += 1
        g["unsupported"] += sum(1 for s in full if SEG.marks(s) & set(blind) or s[:1] in blind_bases)
        if len(full) == len(ref):
            for (e, o), f in zip([x for x in P.align(ref, hyp) if x[0] is not None], full):
                if SEG.marks(f) - {"ː", "ˑ"}:
                    k = (key_group[0], key_group[1], f)
                    marked[k]["n"] += 1
                    if SEG.marks(f) & set(blind) or f[:1] in blind_bases:
                        marked[k]["unsupported"] += 1
                    else:
                        marked[k]["exact"] += int(o == e)
        return g
    for x in results.get("records", []):
        k = f"{x['condition']}|{x['filename']}|{x['seed']}"
        if k not in rec:
            continue
        g = score((x["condition"], x["language"]), x["ipa"], rec[k].get("phones") or [])
        o = old.get((x["condition"], x["filename"], x["seed"]))
        if o:
            g["old_edits"] += o["edits"]
            g["old_len"] += o["ref_len"]
    for x in results.get("references", []):
        k = f"ref|{x['filename']}"
        if k in rec:
            score(("real", x["language"]), x["ipa"], rec[k].get("phones") or [])
    rows = []
    for (cond, lang), g in sorted(groups.items()):
        rows.append({"condition": cond, "language": lang, "items": g["n"],
                     "per_old": round(g["old_edits"] / g["old_len"], 4) if g["old_len"] else None,
                     "per_new": _per(g["new"]), "unsupported_positions": g["unsupported"],
                     "ref_segments": sum(len(r) for r, _ in g["new"])})
    floor_old = {k: v.get("per") for k, v in ((per or {}).get("real_speech_floor") or {}).items()}
    for r in rows:
        if r["condition"] == "real":
            r["per_old"] = floor_old.get(r["language"])
            r["note"] = "real-speech floor (old value over every reference of the language)"
    diffs = []
    if reference_condition:
        by = {(r["condition"], r["language"]): r for r in rows}
        for r in rows:
            if r["condition"] in (reference_condition, "real"):
                continue
            role = r["condition"].split("@", 1)[1] if "@" in r["condition"] else ""
            ref_c = f"{reference_condition}@{role}" if role else reference_condition
            b = by.get((ref_c, r["language"]))
            if b and None not in (r["per_old"], b["per_old"], r["per_new"], b["per_new"]):
                diffs.append({"condition": r["condition"], "versus": ref_c, "language": r["language"],
                              "diff_old": round(r["per_old"] - b["per_old"], 4),
                              "diff_new": round(r["per_new"] - b["per_new"], 4)})
    mk = [{"condition": cond, "language": lg, "phone": ph, "n": c["n"],
           "exact_rate": "UNSUPPORTED" if c["unsupported"] else round(c["exact"] / c["n"], 3)}
          for (cond, lg, ph), c in sorted(marked.items(), key=lambda kv: (kv[0][1], kv[0][0], -kv[1]["n"])) if c["n"]]
    return {"tool": "stit", "version": __version__, "kind": "rescore", **SEG.contract_header(eq),
            "recogniser_blind_marks": blind, "recogniser_blind_bases": blind_bases, "rows": rows,
            "differences": diffs, "marked_phones": mk,
            "note": "old = the original scorer's numbers on the same items; new = stit.ipa-seg/1. Reference "
                    "positions with a recogniser-blind mark are UNSUPPORTED for that mark (the base is still scored)",
            "findings": [], "verdict": "INFO"}


def text_lines(rep: dict, T) -> list:
    out = [f"{rep['segmentation']} with {rep['equivalences']}; recogniser-blind marks: "
           f"{rep['recogniser_blind_marks']!r}, bases: {' '.join(rep['recogniser_blind_bases'])}"]
    out += T(rep["rows"], ["condition", "language", "items", "per_old", "per_new", "unsupported_positions"])
    if rep["differences"]:
        out += T(rep["differences"], ["condition", "versus", "language", "diff_old", "diff_new"])
    return out
