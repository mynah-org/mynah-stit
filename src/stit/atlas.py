"""Phonetic exposure atlas of an IPA training manifest (``stit.atlas/0``; stdlib only; EXPERIMENTAL).

The cross-language layer over the label segmentation contract (``stit.segmentation``, ``stit.ipa-seg/1``;
suprasegmentals apart). For every phone: tokens, utterances, word-initial share, tokens per language,
languages with at least ``lang_min`` tokens, optional exposure weight (e.g. expected supervised draws per row); for
every phonetic class (manner and the contrast features of ``stit.phonetics.FEATURES``): the same. Derived lists:

    single_language   phones whose tokens come (>= ``single_share``) from one language
    thin_support      phones with fewer than ``thin`` tokens, or support in fewer than two languages
    absent_classes    classes asked for (``expect_classes``) with no token

It counts LABELS (what the manifest says the audio contains), not acoustics: a phone the G2P writes for a sound the
speakers do not make is still counted, which is why label audits (``stit inventory``) come first. Weighted exposure
needs a weight per row from the caller (``weights``: {path: weight}); without it every row weighs 1.

Three levels of phonetic coverage, never merged into one number (``coverage`` of every phone and class):

    label       (a) symbolic label exposure: the symbol occurs in the training labels (counted here)
    acoustic    (b) verified acoustic exposure: independent evidence that the TRAINING recordings behind those labels
                contain the sound (a calibrated probe or recogniser cell applied to the training audio, with n);
                default ``not_verified`` - absence of evidence is never "present"
    generative  (c) controllable generative capability: the model produces the sound when asked, measured on
                generated audio by a calibrated evaluator, per language / context; default ``not_measured``

Evidence for (b) and (c) comes from the caller as rows ``{"level": "acoustic" | "generative", "phone" | "class",
"lang", "status", "n", "cell": {"evaluator": {...}, "measure", "scope": {...}}, "source"}``. A positive status
(``verified`` / ``shown``) is kept only when the cited cell is in the given calibration registry and validated;
otherwise it is downgraded to ``not_verified`` / ``not_measured`` with the reason. With a reference inventory
(``reference``: the curated / PHOIBLE format of ``stit.inventory``), a phone concentrated in one language whose
reference does not list it is flagged ``label_value_suspect`` (INVESTIGATE): the symbol may not mean the sound its
IPA value says (a label is not a sound), and its acoustic level stays ``not_verified`` until evidence exists.
"""
from __future__ import annotations

import collections
import json
import unicodedata
from pathlib import Path

from . import __version__
from .phonemes import SUPRA
from .phonetics import FEATURES, canon
from .segmentation import segment_word
from .verdict import INFO

SCHEMA = "stit.atlas/0"
MANNER = {"plosive": set("pbtdʈɖcɟkɡgqɢʔ"), "implosive": set("ɓɗʄɠʛ"), "click": set("ǀǃǁǂʘ"),
          "nasal": set("mɱnɳɲŋɴ"), "trill_tap": set("rʀʙɾɽⱱ"), "fricative": set("ɸβfvθðszʃʒʂʐçʝxɣχʁħʕhɦɕʑ"),
          "lateral_fricative": set("ɬɮ"), "lateral": set("lɭʎʟɫ"), "approximant": set("ʋɹɻjɰwɥ"),
          "vowel": set("aeiouyɑɐɒæɛɜəɘɪɨɔøœɵʉʊʌɯɤɞɶɚ")}


def classes(phone: str) -> list:
    """Manner class (by base letter) and contrast features of one phone (pure)."""
    c = canon(phone)
    base = unicodedata.normalize("NFD", c)[:1]
    out = [m for m, s in MANNER.items() if base in s]
    if c.startswith(("ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "tʂ", "dʐ", "pf", "tɬ", "dɮ", "kx")) and len(c) > 1:
        out = ["affricate"]
    out += [f for f, fn in FEATURES.items() if f != "affricate" and fn(c)]
    return sorted(set(out)) or ["other"]


POSITIVE = {"acoustic": "verified", "generative": "shown"}
DEFAULT = {"acoustic": "not_verified", "generative": "not_measured"}
STATUSES = {"acoustic": ("verified", "not_verified", "contradicted", "inconclusive"),
            "generative": ("shown", "not_shown", "inconclusive", "not_measured")}


def _cell_ok(ev: dict, reg: dict | None) -> tuple:
    """(usable, reason) of the cell an evidence row cites (pure)."""
    from . import calibration as C
    c = ev.get("cell") or {}
    if not c or reg is None:
        return False, "no calibration registry / cited cell"
    sc = c.get("scope") or {}
    ok, cell, why = C.lookup(reg, c.get("evaluator") or {}, c.get("measure"), c.get("needs") or ["real_speech"],
                             lang=sc.get("lang"), feature=sc.get("feature"), condition=sc.get("condition"))
    return ok, why


def coverage(phones: dict, classes_: dict, evidence: list | None, reg: dict | None) -> list:
    """Attach the three levels to the phone and class tables in place; returns findings about evidence (pure)."""
    fs = []
    for table in (phones, classes_):
        for v in table.values():
            v["coverage"] = {"label": {"status": "present", "tokens": v["tokens"], "n_langs_min": v["n_langs_min"]},
                             "acoustic": {"status": DEFAULT["acoustic"], "by_lang": {}},
                             "generative": {"status": DEFAULT["generative"], "by_lang": {}}}
    for e in evidence or []:
        lvl = e.get("level")
        if lvl not in POSITIVE:
            raise ValueError(f"evidence level must be acoustic or generative, not {lvl!r}")
        st = e.get("status")
        if st not in STATUSES[lvl]:
            raise ValueError(f"{lvl} status must be one of {STATUSES[lvl]}, not {st!r}")
        tgt = phones.get(e.get("phone")) if e.get("phone") else classes_.get(e.get("class"))
        if tgt is None:
            fs.append({"check": "atlas.evidence_unknown_target", "level": INFO, "kind": "info",
                       "message": f"evidence for {e.get('phone') or e.get('class')} which has no label token",
                       "evidence": "MEASURED"})
            continue
        why = ""
        if st in (POSITIVE[lvl], "contradicted", "not_shown"):
            ok, why = _cell_ok(e, reg)
            if not ok:
                st = DEFAULT[lvl] if st == POSITIVE[lvl] else "inconclusive"
        entry = {"status": st, "n": e.get("n"), "cell": e.get("cell"), "source": e.get("source"),
                 "reason": why if why and st != e.get("status") else ""}
        cov = tgt["coverage"][lvl]
        cov["by_lang"][e.get("lang") or "*"] = entry
        order = list(STATUSES[lvl])
        cov["status"] = min((x["status"] for x in cov["by_lang"].values()), key=order.index)
    return fs


def build(rows, weights: dict | None = None, lang_min: int = 100, thin: int = 200, single_share: float = 0.95,
          expect_classes=None, evidence: list | None = None, registry: dict | None = None,
          reference: dict | None = None, suspect_share: float = 0.9) -> dict:
    """The atlas (pure). ``rows``: iterable of {"lang", "ipa", "key"?, "seconds"?}."""
    P = collections.defaultdict(lambda: {"tokens": 0, "utts": 0, "initial": 0, "exposure": 0.0,
                                         "langs": collections.Counter()})
    L = collections.defaultdict(lambda: {"utts": 0, "tokens": 0, "seconds": 0.0})
    for r in rows:
        lg = r.get("lang") or "unknown"
        w = float((weights or {}).get(r.get("key"), 1.0))
        L[lg]["utts"] += 1
        L[lg]["seconds"] += float(r.get("seconds") or 0.0)
        here = set()
        for word in (r.get("ipa") or "").split():
            seg = [x for x in segment_word(word) if x not in SUPRA]      # the segmentation contract
            for k, p in enumerate(seg):
                d = P[p]
                d["tokens"] += 1
                d["exposure"] += w
                d["langs"][lg] += 1
                d["initial"] += k == 0
                L[lg]["tokens"] += 1
                here.add(p)
        for p in here:
            P[p]["utts"] += 1
    C = collections.defaultdict(lambda: {"tokens": 0, "exposure": 0.0, "phones": set(), "langs": collections.Counter()})
    phones = {}
    for p, d in sorted(P.items(), key=lambda kv: -kv[1]["tokens"]):
        cl = classes(p)
        top_lang, top_n = d["langs"].most_common(1)[0]
        phones[p] = {"tokens": d["tokens"], "utts": d["utts"], "initial_share": round(d["initial"] / d["tokens"], 3),
                     "exposure": round(d["exposure"], 2), "n_langs": len(d["langs"]),
                     "n_langs_min": sum(c >= lang_min for c in d["langs"].values()), "classes": cl,
                     "top_lang": top_lang, "top_share": round(top_n / d["tokens"], 3),
                     "langs": dict(d["langs"].most_common())}
        for c in cl:
            C[c]["tokens"] += d["tokens"]
            C[c]["exposure"] += d["exposure"]
            C[c]["phones"].add(p)
            C[c]["langs"].update(d["langs"])
    cls = {c: {"tokens": v["tokens"], "exposure": round(v["exposure"], 2), "phones": sorted(v["phones"]),
               "n_langs": len(v["langs"]), "n_langs_min": sum(x >= lang_min for x in v["langs"].values()),
               "langs": dict(v["langs"].most_common())} for c, v in sorted(C.items())}
    fs = coverage(phones, cls, evidence, registry)
    if reference:
        from .inventory import coarse_key, merge_references
        ref = merge_references(reference) if not all("sources" in v for v in reference.values()) else reference
        for p, v in phones.items():
            top = v["top_lang"]
            e = ref.get(top)
            if not e or v["top_share"] < suspect_share:
                continue
            known = {coarse_key(x) for x in list(e["phonemes"]) + list(e.get("allophones") or {})
                     + list(e.get("notation") or {})}
            if coarse_key(p) not in known:
                v["label_value_suspect"] = True
                fs.append({"check": "atlas.label_value_suspect", "level": INFO, "kind": "info",
                           "triage": "INVESTIGATE", "group": top, "value": v["tokens"], "evidence": "MEASURED",
                           "message": f"{p}: {v['top_share']:.0%} of its {v['tokens']} tokens are {top}, whose "
                                      f"reference "
                                      f"inventory does not list it: the symbol may not mean the sound its IPA value "
                                      f"says (acoustic level {v['coverage']['acoustic']['status']})",
                           "action": "find which spellings produce it and check the training audio with a "
                                     "calibrated evaluator before any correction"})
    single = sorted(p for p, v in phones.items() if v["top_share"] >= single_share)
    thin_ = sorted(p for p, v in phones.items() if v["tokens"] < thin or v["n_langs_min"] < 2)
    return {"tool": "stit", "version": __version__, "schema": SCHEMA, "kind": "atlas",
            "params": {"lang_min": lang_min, "thin": thin, "single_share": single_share, "weighted": bool(weights),
                       "segmentation": "stit.ipa-seg/1"},
            "languages": {k: {**v, "hours": round(v["seconds"] / 3600, 2)} for k, v in sorted(L.items())},
            "phones": phones, "classes": cls, "single_language": single, "thin_support": thin_,
            "absent_classes": sorted(set(expect_classes or ()) - set(cls)),
            "coverage_levels": {
                "label": "symbolic label exposure (counted here)",
                "acoustic": "verified acoustic exposure in the training audio (evidence + calibration cell)",
                "generative": "controllable generative capability on generated audio (evidence + calibration cell)",
                "known": sorted({lvl for v in phones.values() for lvl in ("acoustic", "generative")
                                 if v["coverage"][lvl]["by_lang"]} | {"label"})},
            "note": "label counts (what the manifest says), not acoustic realisation", "findings": fs,
            "verdict": "INFO"}


def stream(manifest: str, rule=None, unique: bool = False, speaker_field: str = "speaker"):
    """Rows {lang, ipa, key, seconds, start, speaker, has_duration} streamed from a JSONL manifest, keeping only what
    the atlas and the coverage-loss audit need (alignments and other fields are dropped line by line, so a large
    manifest never sits in memory) (reads the manifest)."""
    from .manifest import GroupRule
    rule = rule or GroupRule()
    seen = set()
    with open(manifest, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            for std, own in rule.field_map.items():
                if std not in d and own in d:
                    d[std] = d[own]
            p = str(d.get("path", ""))
            if unique:
                k = (p, d.get("start") or 0.0)
                if k in seen:
                    continue
                seen.add(k)
            yield {"lang": rule.lang(d, p), "ipa": d.get("transcript") or "", "key": p,
                   "seconds": float(d.get("duration") or 0.0), "start": d.get("start") or 0.0,
                   "speaker": d.get(speaker_field), "has_duration": d.get("duration") is not None}


def compare(a: dict, b: dict) -> dict:
    """Token-count agreement of two atlases' phone tables (``stit.atlas/0`` or any exposure JSON with a
    ``phones`` {phone: {tokens, langs}} table) (pure)."""
    pa, pb = a["phones"], b["phones"]
    keys = sorted(set(pa) | set(pb))
    diff = []
    for k in keys:
        ta, tb = (pa.get(k) or {}).get("tokens", 0), (pb.get(k) or {}).get("tokens", 0)
        if ta != tb:
            diff.append({"phone": k, "a": ta, "b": tb, "delta": ta - tb})
    tot_a, tot_b = sum(v.get("tokens", 0) for v in pa.values()), sum(v.get("tokens", 0) for v in pb.values())
    diff.sort(key=lambda d: -abs(d["delta"]))
    return {"phones_a": len(pa), "phones_b": len(pb), "tokens_a": tot_a, "tokens_b": tot_b,
            "identical_phones": sum(1 for k in keys if (pa.get(k) or {}).get("tokens") == (pb.get(k) or {}).get(
                "tokens")), "only_a": sorted(set(pa) - set(pb)), "only_b": sorted(set(pb) - set(pa)),
            "largest_differences": diff[:30]}


def text_lines(rep: dict, T) -> list:
    rows = [{"phone": p, "tokens": v["tokens"], "n_langs_min": v["n_langs_min"], "top": v["top_lang"],
             "top_share": v["top_share"], "acoustic": (v.get("coverage") or {}).get("acoustic", {}).get("status"),
             "generative": (v.get("coverage") or {}).get("generative", {}).get("status"),
             "classes": ",".join(v["classes"])}
            for p, v in list(rep["phones"].items())[:40]]
    known = (rep.get("coverage_levels") or {}).get("known", ["label"])
    head = ("ONLY LEVEL (a) IS KNOWN: these are symbolic label counts; acoustic exposure in the training audio is "
            "not_verified and generative capability is not_measured" if known == ["label"] else
            f"coverage levels with evidence: {', '.join(known)} (per phone: label / acoustic / generative)")
    out = [head, f"{len(rep['phones'])} phones, {len(rep['languages'])} languages; single-language: "
           f"{' '.join(rep['single_language'][:40])}", f"thin support: {' '.join(rep['thin_support'][:60])}"]
    out += T(rows, ["phone", "tokens", "n_langs_min", "top", "top_share", "acoustic", "generative", "classes"])
    out += T([{"class": c, "tokens": v["tokens"], "n_langs_min": v["n_langs_min"], "phones": len(v["phones"])}
              for c, v in rep["classes"].items()], ["class", "tokens", "n_langs_min", "phones"])
    if rep.get("comparison"):
        c = rep["comparison"]
        out.append(f"vs reference: {c['identical_phones']} identical phone counts; phones {c['phones_a']} vs "
                   f"{c['phones_b']}; tokens {c['tokens_a']} vs {c['tokens_b']}")
    return out


def read_json(path: str):
    return json.loads(Path(path).read_text(encoding="utf-8"))
