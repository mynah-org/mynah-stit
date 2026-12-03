"""Phoneme inventory, coverage and exposure of tokenized IPA transcripts (pure Python, read-only).

Segmentation: a base symbol with its combining marks and modifier letters is one phone, a tie-barred affricate
(t͡s) is one phone, stress marks and tone letters are their own items (suprasegmentals, counted apart).
Counts are over UNIQUE utterances (weighted manifests repeat lines); exposure multiplies by what the training loop
consumed. Coverage is nominal: a symbol in the manifest is what the model was TOLD, not acoustic evidence that the
audio contains it, nor that the label is right.
"""
from __future__ import annotations

import collections
import unicodedata

from . import __version__
from .verdict import FAIL, HOLD, INFO, WARNING, Finding, overall

MODS = set("ːˑʰʱʲʷˠˤʼ`ⁿˡ̩̯̪̥̬̝̞̟̠̤̰̹̜̃̚")
SUPRA = set("ˈˌ˥˦˧˨˩ꜜ")
FOREIGN = ("CYRILLIC", "DEVANAGARI", "HANGUL", "ETHIOPIC", "GREEK", "ARMENIAN", "ARABIC", "CJK", "HEBREW",
           "HIRAGANA", "KATAKANA", "BENGALI", "TAMIL", "THAI")
IPA_GREEK = set("βθχ")
FOREIGN_HOLD_SHARE = 0.01


PREFIX = set("ᵑᶢⁿᵐ")     # modifiers written BEFORE their base (prenasalisation, click accompaniments)


def _is_base(c: str) -> bool:
    return not (c in MODS or c in SUPRA or c in PREFIX or c.isspace() or c == "͡"
                or unicodedata.category(c) in ("Mn", "Lm", "Sk"))


def phones(ipa: str, prefix: bool = False, all_modifiers: bool = False) -> list:
    """IPA word -> phones and suprasegmentals (pure). Defaults keep the original behaviour (frozen evaluators depend
    on it). ``prefix``: a prenasal / click-accompaniment letter written before its base (ᵑǃ, ⁿd) belongs to that base.
    ``all_modifiers``: every modifier letter (Unicode Lm, e.g. ˀ, ˞) attaches like the listed ones. Both are on in
    the segmentation contract (``stit.segmentation``)."""
    out, i = [], 0
    while i < len(ipa):
        c = ipa[i]
        if c in SUPRA:
            out.append(c)
            i += 1
            continue
        cur = c
        i += 1
        while prefix and c in PREFIX and i < len(ipa) and ipa[i] in PREFIX:
            cur += ipa[i]
            i += 1
        if prefix and c in PREFIX and i < len(ipa) and ipa[i] not in SUPRA and not ipa[i].isspace():
            cur += ipa[i]
            i += 1
        while i < len(ipa) and (ipa[i] in MODS or unicodedata.category(ipa[i]) == "Mn" or ipa[i] == "͡"
                                or (all_modifiers and unicodedata.category(ipa[i]) == "Lm"
                                    and ipa[i] not in SUPRA and ipa[i] not in PREFIX)):
            if prefix and ipa[i] in PREFIX and i + 1 < len(ipa) and _is_base(ipa[i + 1]):
                break                       # a prefix letter before a base belongs to that base (aⁿda: a | ⁿd | a)
            if ipa[i] == "͡" and i + 1 < len(ipa):
                cur += ipa[i:i + 2]
                i += 2
            else:
                cur += ipa[i]
                i += 1
        out.append(cur)
    return out


def classify(c: str) -> str:
    """Class of one character of an IPA transcript: ipa, foreign_script, uppercase, digit, punctuation (pure)."""
    name = unicodedata.name(c, "")
    cat = unicodedata.category(c)
    if c in IPA_GREEK:
        return "ipa"
    if any(f in name for f in FOREIGN):
        return "foreign_script"
    if cat == "Lu":
        return "uppercase"
    if cat == "Nd":
        return "digit"
    if cat.startswith("P") or cat in ("Sm", "Sc", "So"):
        return "punctuation"
    return "ipa"


def scan(rows) -> dict:
    """Per-language unique-utterance statistics from (lang, key, transcript) triples (pure)."""
    S = collections.defaultdict(lambda: {"utts": 0, "lines": 0, "phone_occ": collections.Counter(),
                                         "phone_utts": collections.Counter(), "class_utts": collections.Counter(),
                                         "class_chars": collections.defaultdict(collections.Counter),
                                         "not_nfc": 0, "supra": collections.Counter()})
    seen = set()
    for lang, key, text in rows:
        s = S[lang]
        s["lines"] += 1
        if key in seen:
            continue
        seen.add(key)
        s["utts"] += 1
        if unicodedata.normalize("NFC", text) != text:
            s["not_nfc"] += 1
        cls_here = set()
        for ch in text:
            if ch.isspace():
                continue
            k = classify(ch)
            if k != "ipa":
                cls_here.add(k)
                s["class_chars"][k][ch] += 1
        for k in cls_here:
            s["class_utts"][k] += 1
        up = set()
        for w in text.split():
            for p in phones(w):
                if p in SUPRA:
                    s["supra"][p] += 1
                    continue
                if classify(p[0]) != "ipa":
                    continue
                s["phone_occ"][p] += 1
                up.add(p)
        for p in up:
            s["phone_utts"][p] += 1
    return S


def exposure(S: dict, samples: dict) -> dict:
    """{phone: (unique occurrences, expected trained occurrences)}: each language's consumed samples spread uniformly
    over its unique utterances (a uniform line sampler with per-language repeat weights does exactly that) (pure)."""
    out = collections.defaultdict(lambda: [0, 0.0])
    for L, s in S.items():
        k = samples.get(L, 0) / max(1, s["utts"])
        for p, n in s["phone_occ"].items():
            out[p][0] += n
            out[p][1] += n * k
    return out


def collapsed_pairs(pairs: list, transform) -> list:
    """Contrast pairs that become identical after ``transform`` (a normaliser or a tokenizer) (pure)."""
    return [(a, b) for a, b in pairs if transform(a) == transform(b)]


def report(rows, reference: dict | None = None, consumed: dict | None = None, min_utts: int = 20,
           contrast_pairs: list | None = None, transform=None, tokenizer: dict | None = None) -> dict:
    """Inventory / coverage / exposure report with findings. rows: (lang, key, transcript) triples; reference:
    {lang: [phones]}; consumed: {lang: samples}; contrast_pairs: [(ipa a, ipa b)] that must stay distinct under
    ``transform`` (default NFC normalisation)."""
    S = scan(rows)
    fs = []
    per = {}
    for L, s in sorted(S.items()):
        d = {"utts": s["utts"], "lines": s["lines"], "phones": len(s["phone_occ"]),
             "rare_phones": sorted([(p, s["phone_utts"][p]) for p in s["phone_occ"] if s["phone_utts"][p] < min_utts],
                                   key=lambda x: x[1]),
             "suprasegmentals": dict(s["supra"]),
             "non_ipa": {k: {"utts": s["class_utts"][k], "chars": dict(s["class_chars"][k].most_common(10))}
                         for k in s["class_utts"]},
             "not_nfc_utts": s["not_nfc"],
             "phone_table": {p: {"occ": n, "utts": s["phone_utts"][p]} for p, n in s["phone_occ"].most_common()}}
        for k, v in d["non_ipa"].items():
            sh = v["utts"] / max(1, s["utts"])
            lv = HOLD if (k == "foreign_script" and sh > FOREIGN_HOLD_SHARE) else WARNING
            if k == "punctuation":
                lv = INFO
            fs.append(Finding(f"phonemes.{k}", lv, f"{L}: {v['utts']} utterances ({sh:.1%}) contain {k} "
                              f"characters {''.join(v['chars'])}",
                              "spelling passed through the G2P or punctuation kept: check the frontend; the model "
                              "must see at inference exactly what it trained on", kind="statistical" if lv != INFO
                              else "info", group=L, value=round(sh, 4)))
        if s["not_nfc"]:
            fs.append(Finding("phonemes.mixed_normalisation", WARNING, f"{L}: {s['not_nfc']} utterances are not NFC",
                              "normalise one way in training and serving: the same phone can otherwise reach the "
                              "tokenizer as two different strings", kind="statistical", group=L, value=s["not_nfc"]))
        if reference and L in reference:
            ref = set(reference[L])
            got = set(s["phone_occ"])
            d["coverage"] = {"reference": len(ref), "covered": len(ref & got),
                             "missing": sorted(ref - got), "unexpected": sorted(got - ref),
                             "share": round(len(ref & got) / max(1, len(ref)), 3)}
            if ref - got:
                fs.append(Finding("phonemes.missing_reference_phones", WARNING,
                                  f"{L}: {len(ref - got)} reference phones never occur: {sorted(ref - got)}",
                                  "the model cannot learn them from this data", kind="statistical", group=L,
                                  value=len(ref - got)))
            if got - ref:
                fs.append(Finding("phonemes.unexpected_phones", WARNING,
                                  f"{L}: {len(got - ref)} phones outside the reference inventory: "
                                  f"{sorted(got - ref)[:20]}", "G2P convention drift or a wrong reference",
                                  kind="statistical", group=L, value=len(got - ref)))
        per[L] = d
    out = {"tool": "stit", "version": __version__, "kind": "phonemes", "min_utts": min_utts, "languages": per}
    if consumed:
        exp = exposure(S, consumed)
        tu = sum(v[0] for v in exp.values()) or 1
        te = sum(v[1] for v in exp.values()) or 1
        out["exposure"] = {p: {"unique_occ": u, "trained_occ": round(e),
                               "ratio": round((e / te) / max(1e-12, u / tu), 3)}
                           for p, (u, e) in sorted(exp.items(), key=lambda kv: -kv[1][1])}
        for L in S:
            if consumed.get(L, 0) == 0:
                fs.append(Finding("phonemes.language_not_consumed", FAIL, f"{L}: in the manifest, 0 consumed samples",
                                  "its phones were never trained", group=L))
    if contrast_pairs:
        tf = transform or (lambda x: unicodedata.normalize("NFC", x))
        bad = collapsed_pairs(contrast_pairs, tf)
        out["contrast_pairs"] = {"n": len(contrast_pairs), "collapsed": bad}
        if bad:
            fs.append(Finding("phonemes.contrast_collapsed", FAIL, f"{len(bad)} of {len(contrast_pairs)} contrast "
                              f"pairs are identical after normalisation / tokenization: {bad[:5]}",
                              "the model cannot be told the contrast: fix the normaliser or the tokenizer",
                              value=len(bad)))
    if tokenizer is not None:
        from .tokenizer import check
        tsum, tfs = check(rows, tokenizer)
        out["tokenizer"] = {"type": tokenizer.get("type"), "byte_fallback": tokenizer.get("byte_fallback"),
                            "byte_level": tokenizer.get("byte_level"), "pieces": len(tokenizer.get("pieces") or ()),
                            "languages": tsum}
        fs += tfs
    out["findings"] = [f.to_dict() for f in fs]
    out["verdict"] = overall(fs)
    return out
