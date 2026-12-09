"""Phonetic round-trip core: compare the IPA a system was given with the phones a recogniser heard (pure Python).

RESEARCH SKELETON (see docs/research/phonetic-roundtrip.md). Nothing here runs a model or reads audio: the caller
supplies recogniser output (any audio-to-IPA model, run elsewhere) and the expected IPA. stdlib only.

Design rules:
- The expected IPA is what the system was TOLD, not ground truth. A disagreement is either a frontend error, an
  acoustic realisation error or a recogniser error; this module cannot tell them apart on its own.
- A recogniser is a measuring instrument with its own biases per language and per feature. A feature may be judged
  on generated audio only if the same recogniser, on REAL speech of the same language, kept the marked member and did
  not invent it on the plain member (``calibrate``). Every other cell is NOT_MEASURED, with the reason.
- A feature the recogniser's inventory cannot emit is NOT_MEASURED by construction (not a failure of the audio).
"""
from __future__ import annotations

import unicodedata

from .phonemes import phones as _phones
from .recurrence import mcnemar_exact
from .verdict import INFO, NOT_MEASURED, PASS, WARNING, Finding

STRESS = set("ˈˌ")
TONE = set("˥˦˧˨˩ꜜꜛ")
DROP = set(".‿|‖")
DEFAULT_EQUIV = {"g": "ɡ", ":": "ː", "ʦ": "t\u0361s", "ʧ": "t\u0361ʃ", "ʤ": "d\u0361ʒ", "ʣ": "d\u0361z"}

# Feature predicates on one canonical phone (tie bar removed). They name what a recogniser must keep for a contrast
# to be checkable; they are not a phonological theory. ``plain`` gives the counterpart class a confusion is counted
# against (None: every phone without the feature).
IMPLOSIVE, CLICK, RETRO = set("ɓɗʄɠʛ"), set("ǀǃǁǂʘ"), set("ʈɖɳʂʐɻɭɽ")
VOWEL = set("aeiouyɑɐɒæɛɜəɘɪɨɔøœɵʉʊʌɯɤɞɶ")
RHOTIC = set("rɾɹɻʀɽ")
AFFR = ("ts", "dz", "tʃ", "dʒ", "tɕ", "dʑ", "tʂ", "dʐ", "pf", "tɬ", "dɮ")


def _base(p: str) -> str:
    return p[0] if p else ""


def _is_consonant(p: str) -> bool:
    b = _base(p)
    return bool(b) and b.isalpha() and b not in VOWEL


FEATURES = {
    "length": lambda p: "ː" in p,
    "aspiration": lambda p: "ʰ" in p or "ʱ" in p,
    "ejective": lambda p: "ʼ" in p,
    "implosive": lambda p: _base(p) in IMPLOSIVE,
    "click": lambda p: any(c in CLICK for c in p),
    "retroflex": lambda p: _base(p) in RETRO,
    "nasal_vowel": lambda p: _base(p) in VOWEL and "̃" in unicodedata.normalize("NFD", p),
    "raised_r": lambda p: p.startswith("r̝"),
    "front_rounded": lambda p: _base(p) in set("yøœʏ"),
    "open_mid": lambda p: _base(p) in set("ɛɔ"),
    "affricate": lambda p: p.startswith(AFFR),
    # quantity split by segment class (``length`` above stays the union: existing cells keep their meaning)
    "vowel_length": lambda p: _base(p) in VOWEL and "ː" in p,
    "geminate": lambda p: _is_consonant(p) and "ː" in p,
    # secondary articulation and phonation, as written on the phone
    "labialized": lambda p: _is_consonant(p) and "ʷ" in p,
    "palatalized": lambda p: _is_consonant(p) and "ʲ" in p,
    "pharyngealized": lambda p: _is_consonant(p) and "ˤ" in p,
    "velarized": lambda p: _is_consonant(p) and ("ˠ" in p or _base(p) == "ɫ"),
    "breathy": lambda p: "\u0324" in unicodedata.normalize("NFD", p),
    "creaky": lambda p: "\u0330" in unicodedata.normalize("NFD", p),
    "rhotic": lambda p: _base(p) in RHOTIC,
}
PLAIN = {
    "vowel_length": lambda p: _base(p) in VOWEL and "ː" not in p,
    "geminate": lambda p: _is_consonant(p) and "ː" not in p,
    "labialized": lambda p: _is_consonant(p) and "ʷ" not in p,
    "palatalized": lambda p: _is_consonant(p) and "ʲ" not in p,
    "pharyngealized": lambda p: _is_consonant(p) and "ˤ" not in p,
    "velarized": lambda p: _is_consonant(p) and "ˠ" not in p and _base(p) != "ɫ",
    "breathy": lambda p: _base(p) in VOWEL and "\u0324" not in unicodedata.normalize("NFD", p),
    "creaky": lambda p: _base(p) in VOWEL and "\u0330" not in unicodedata.normalize("NFD", p),
    "rhotic": lambda p: _base(p) in set("lɫɭʎdjw"),
    "length": lambda p: "ː" not in p,
    "aspiration": lambda p: _base(p) in set("ptkcqbdɡɟʈɖ") and "ʰ" not in p and "ʱ" not in p,
    "ejective": lambda p: _base(p) in set("ptkcqs") and "ʼ" not in p,
    "implosive": lambda p: _base(p) in set("bdɟɡ"),
    "raised_r": lambda p: p in ("r", "ɾ"),
    "front_rounded": lambda p: _base(p) in set("iueo") and len(p) <= 2,
    "open_mid": lambda p: _base(p) in set("eo") and len(p) <= 2,
    "retroflex": lambda p: _base(p) in set("tdnszrl"),
    "affricate": lambda p: _base(p) in set("tdsʃz") and not p.startswith(AFFR),
}


def canon(ipa: str, equiv: dict | None = None, untie: bool = True) -> str:
    """NFC, notation equivalences applied, tie bars removed unless ``untie`` is False (pure)."""
    s = unicodedata.normalize("NFC", ipa)
    for a, b in {**DEFAULT_EQUIV, **(equiv or {})}.items():
        s = s.replace(a, b)
    return s.replace("͡", "").replace("͜", "") if untie else s


def segment(ipa, keep_tone: bool = False, equiv: dict | None = None, prefix: bool = False) -> list:
    """IPA string (or a list of phone tokens) -> canonical phones (pure).

    Stress and syllable marks are dropped (no current recogniser emits them; stress is an acoustic measure here, not
    a symbol check). Tone letters are kept as separate items only with ``keep_tone``. Two identical consecutive phones
    become one long phone (``tt`` -> ``tː``), so both geminate notations compare equal; word boundaries are ignored.
    ``prefix`` (off by default: existing cells were computed without it) keeps a prenasal / click-accompaniment
    letter with its base (``ᵑǀ`` is one phone, not ``ᵑ`` + ``ǀ``), as the segmentation contract does.
    """
    if isinstance(ipa, (list, tuple)):        # already tokenised (a recogniser's phone tokens): one item = one phone
        words = [[canon(x, equiv) for x in ipa]]
    else:
        words = [[canon(x) for x in _phones(w, prefix=prefix)] for w in canon(ipa, equiv, untie=False).split()]
    out = []
    for word in words:
        for p in word:
            if p in STRESS or p in DROP:
                continue
            if p in TONE or all(c in TONE for c in p):
                if keep_tone:
                    out.append(p)
                continue
            p = "".join(c for c in p if c not in STRESS and c not in DROP and (keep_tone or c not in TONE))
            if not p:
                continue
            if out and out[-1] == p and "ː" not in p:
                out[-1] = p + "ː"
            else:
                out.append(p)
    return out


def align(ref: list, hyp: list) -> list:
    """Minimum edit alignment of two phone lists -> [(ref_phone|None, hyp_phone|None)] (pure, deterministic).

    Unit costs; ties prefer a substitution, then a deletion, then an insertion. The alignment only pairs phones; a
    feature-weighted distance (PanPhon, optional) is a separate score, not an alignment cost here.
    """
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        d[i][0] = i
    for j in range(1, m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, out = n, m, []
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            out.append((ref[i - 1], hyp[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            out.append((ref[i - 1], None))
            i -= 1
        else:
            out.append((None, hyp[j - 1]))
            j -= 1
    return out[::-1]


def error_rates(pairs: list) -> dict:
    """Substitutions, deletions, insertions and the phone error rate of one alignment (pure)."""
    s = sum(1 for r, h in pairs if r is not None and h is not None and r != h)
    dl = sum(1 for r, h in pairs if h is None)
    ins = sum(1 for r, h in pairs if r is None)
    n = sum(1 for r, _ in pairs if r is not None)
    return {"n": n, "sub": s, "del": dl, "ins": ins, "per": round((s + dl + ins) / n, 4) if n else None}


def feature_counts(pairs: list, feature: str) -> dict:
    """Two-sided confusion of one feature over an alignment (pure).

    marked: reference phones WITH the feature and what the recogniser kept; plain: reference phones of the plain
    counterpart class and how often the recogniser added the feature. Deleted reference phones count as not kept.
    """
    has, plain = FEATURES[feature], PLAIN.get(feature, lambda p: not FEATURES[feature](p))
    c = {"marked": 0, "kept": 0, "plain": 0, "added": 0}
    for r, h in pairs:
        if r is None:
            continue
        if has(r):
            c["marked"] += 1
            c["kept"] += int(h is not None and has(h))
        elif plain(r):
            c["plain"] += 1
            c["added"] += int(h is not None and has(h))
    return c


def rates(c: dict) -> dict:
    """recall (marked kept), false rate (plain marked) and Youden J = recall - false (pure)."""
    rec = c["kept"] / c["marked"] if c["marked"] else None
    fal = c["added"] / c["plain"] if c["plain"] else None
    j = rec - fal if rec is not None and fal is not None else None
    return {"recall": None if rec is None else round(rec, 3), "false": None if fal is None else round(fal, 3),
            "j": None if j is None else round(j, 3)}


def representable(feature: str, inventory) -> bool:
    """Can the recogniser's output inventory express the feature at all? (pure)"""
    return any(FEATURES[feature](canon(p)) for p in inventory)


def calibrate(rows: list, features=None, inventory=None, min_marked: int = 30, min_recall: float = 0.7,
              min_j: float = 0.5, equiv: dict | None = None, prefix: bool = False) -> dict:
    """Per (language, feature): may this recogniser judge this feature? Decided on REAL speech only (pure).

    ``rows``: [{"lang", "ref" (expected IPA), "hyp" (recognised IPA)}] from real recordings. A cell is USABLE when the
    marked member is kept often enough (recall >= min_recall) AND the plain member is not marked as often
    (J >= min_j). Otherwise UNRELIABLE (the recogniser follows its prior, or the label is wrong), or NOT_MEASURED
    (feature not in the inventory, or fewer than ``min_marked`` real tokens). The expected IPA is a frontend output:
    a low recall can also mean the frontend writes a contrast speakers do not make; the cell stays unusable either way.
    """
    feats = list(features or FEATURES)
    per_lang: dict = {}
    for row in rows:
        pairs = align(segment(row["ref"], equiv=equiv, prefix=prefix), segment(row["hyp"], equiv=equiv, prefix=prefix))
        L = per_lang.setdefault(row["lang"], {"pairs": [], "items": 0})
        L["pairs"] += pairs
        L["items"] += 1
    cells, findings = {}, []
    for lang in sorted(per_lang):
        pairs = per_lang[lang]["pairs"]
        er = error_rates(pairs)
        for f in feats:
            c = feature_counts(pairs, f)
            r = rates(c)
            if inventory is not None and not representable(f, inventory):
                st, why = NOT_MEASURED, "the recogniser cannot emit this feature"
            elif c["marked"] < min_marked:
                st, why = NOT_MEASURED, f"{c['marked']} marked tokens on real speech (< {min_marked})"
            elif r["recall"] < min_recall or r["j"] is None or r["j"] < min_j:
                st, why = "UNRELIABLE", f"real-speech recall {r['recall']}, false {r['false']}, J {r['j']}"
            else:
                st, why = "USABLE", f"real-speech recall {r['recall']}, false {r['false']}, J {r['j']}"
            cells[f"{lang}|{f}"] = {"lang": lang, "feature": f, "status": st, "reason": why, **c, **r}
        cells[f"{lang}|PER"] = {"lang": lang, "feature": "PER", "status": "FLOOR", "items": per_lang[lang]["items"],
                                **er}
    for v in cells.values():
        if v["status"] == "UNRELIABLE":
            findings.append(Finding(f"phonetics.calibration.{v['feature']}", INFO,
                                    f"{v['lang']} {v['feature']}: {v['reason']}",
                                    "do not judge this feature with this recogniser; use an acoustic measure "
                                    "validated on real speech, or report NOT_MEASURED", kind="info", group=v["lang"]))
    return {"cells": cells, "findings": [f.to_dict() for f in findings]}


def compare(base_rows: list, cand_rows: list, calibration: dict, features=None, equiv: dict | None = None,
            min_marked: int = 20, prefix: bool = False) -> dict:
    """Checkpoint-to-checkpoint round trip on the SAME items (key, lang, ref, hyp) for two systems (pure).

    Only calibrated USABLE cells are scored; every other requested cell is NOT_MEASURED with its reason. Per USABLE
    cell: kept rate of marked tokens in each system and an exact McNemar test on the marked tokens both systems were
    scored on (token = item key + position in the reference). PER is reported with the real-speech floor next to it.
    """
    feats = list(features or FEATURES)
    by_key = {r["key"]: r for r in base_rows}
    common = [(by_key[r["key"]], r) for r in cand_rows if r["key"] in by_key]
    langs = sorted({b["lang"] for b, _ in common})
    out, findings = {}, []
    for lang in langs:
        items = [(b, c) for b, c in common if b["lang"] == lang]
        pa_all, pb_all = [], []
        for f in feats:
            cell = calibration["cells"].get(f"{lang}|{f}")
            if cell is None or cell["status"] != "USABLE":
                why = "not calibrated" if cell is None else f"{cell['status']}: {cell['reason']}"
                out[f"{lang}|{f}"] = {"status": NOT_MEASURED, "reason": why}
                continue
            only_a = only_b = both = neither = 0
            for b, c in items:
                ref = segment(b["ref"], equiv=equiv, prefix=prefix)
                ka = _kept_positions(ref, segment(b["hyp"], equiv=equiv, prefix=prefix), f)
                kb = _kept_positions(ref, segment(c["hyp"], equiv=equiv, prefix=prefix), f)
                for pos in ka:
                    x, y = ka[pos], kb.get(pos, False)
                    both += x and y
                    neither += (not x) and (not y)
                    only_a += x and not y
                    only_b += y and not x
            n = both + neither + only_a + only_b
            if n < min_marked:
                out[f"{lang}|{f}"] = {"status": NOT_MEASURED, "reason": f"{n} marked tokens (< {min_marked})"}
                continue
            p = mcnemar_exact(only_a, only_b)
            st = WARNING if only_a > only_b and p < 0.05 else PASS
            out[f"{lang}|{f}"] = {"status": st, "n": n, "kept_base": round((both + only_a) / n, 3),
                                  "kept_cand": round((both + only_b) / n, 3), "only_base": only_a,
                                  "only_cand": only_b, "p_mcnemar": float(f"{p:.3g}")}
            if st == WARNING:
                findings.append(Finding(f"phonetics.regression.{f}", WARNING,
                                        f"{lang} {f}: kept {out[f'{lang}|{f}']['kept_base']} -> "
                                        f"{out[f'{lang}|{f}']['kept_cand']} on {n} matched tokens, p {p:.3g}",
                                        "listen to the tokens lost only by the candidate before promotion",
                                        kind="statistical", group=lang))
        for b, c in items:
            ref = segment(b["ref"], equiv=equiv, prefix=prefix)
            pa_all += align(ref, segment(b["hyp"], equiv=equiv, prefix=prefix))
            pb_all += align(ref, segment(c["hyp"], equiv=equiv, prefix=prefix))
        floor = calibration["cells"].get(f"{lang}|PER", {}).get("per")
        out[f"{lang}|PER"] = {"status": INFO, "base": error_rates(pa_all)["per"], "cand": error_rates(pb_all)["per"],
                              "real_speech_floor": floor}
    return {"cells": out, "findings": [f.to_dict() for f in findings]}


def _kept_positions(ref: list, hyp: list, feature: str) -> dict:
    """{reference position of a marked phone: kept?} for one item (pure)."""
    has, i, out = FEATURES[feature], 0, {}
    for r, h in align(ref, hyp):
        if r is None:
            continue
        if has(r):
            out[i] = h is not None and has(h)
        i += 1
    return out
