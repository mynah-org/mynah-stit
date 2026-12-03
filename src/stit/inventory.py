"""Phonetic inventory discrepancy audit of IPA training labels (``stit.inventory/0``) (pure, stdlib).

A training manifest tells the model which phones exist. Several independent sources say which phones *should* exist,
and where they disagree with the labels there is something to look at:

- a **reference inventory** (a hand-curated JSON with citations, or PHOIBLE-format CSV read at run time from a path
  the user provides: ``load_phoible``; nothing of it is bundled or copied);
- **orthography rules**: what a grapheme of the spelling is documented to write (``sh`` -> ʃ in Hausa), each with a
  citation. They are *expectations*, checked against the labels word by word; they are never applied to a label;
- the **labels themselves**: phone occurrences, the realisation each documented grapheme actually received, by word
  position, and the combining marks and modifiers they carry;
- the **tokenizer**: the pieces each phone is read as, collisions, byte fallback and pieces no training text used;
- **effective exposure**: a weight per utterance (or per word), e.g. the expected supervised-suffix draws after text
  dropout from a supervision-records producer, so each finding says how much supervision the discrepancy touched.

Outputs per language: expected-but-absent phonemes (and suprasegmentals: tone), unexpected label phones, allophones
written as phones, orthography rules with their hit rate, the realisations of the misses (pass-through, substitution),
context-dependent hit rates, many-to-one collapses, cross-language divergences, unsupported marks, tokenizer facts,
and the exposure of every phone. Every finding is ``INFO`` (it never changes a verdict) with a ``triage`` of
``INVESTIGATE`` or ``INFO`` and a ``category``:

    annotation_defect_candidate  the spelling writes a distinction that the labels drop or replace
    unwritten_in_spelling        the spelling does not write it (tone, length): a supervision gap, not a label error
    dialect_variation            inventories of the same language disagree (support < ``SUPPORT_MIN``) or the
                                 reference marks it dialectal
    convention                   a declared notation, or an allophone the label writes instead of the phoneme
    rare                         fewer than ``min_utts`` utterances: a stray symbol, a loanword, a rare phoneme
    reference_incomplete         the reference declares itself incomplete, or lacks a phone the labels use widely
    unknown                      none of the above

A category is a **HYPOTHESIS** (``category_basis``) unless the curated entry it comes from carries an explicit
``category`` with a ``cite``. The audit counts; it never decides that a label is wrong and never rewrites one.

Matching keys: ``strict`` = NFC, ASCII g -> ɡ, tie bars removed; ``coarse`` = strict without place / position
diacritics that inventories write inconsistently (dental, retracted, advanced, lowered, raised-tongue-root marks,
half-length). Length, aspiration, nasality, ejective, breathy and raising marks are kept: they are contrasts.
"""
from __future__ import annotations

import collections
import csv
import difflib
import hashlib
import re
import unicodedata
from pathlib import Path

from . import __version__
from .phonemes import SUPRA, phones
from .verdict import INFO, Finding

SCHEMA = "stit.inventory/0"
CATEGORIES = ("annotation_defect_candidate", "unwritten_in_spelling", "dialect_variation", "convention", "rare",
              "reference_incomplete", "unknown")
INVESTIGATE = "INVESTIGATE"
TONE = set("˥˦˧˨˩ꜜꜛ")
STRESS = set("ˈˌ")
# dental, retracted, advanced, lowered, advanced / retracted tongue root, apical, laminal, more / less rounded,
# half-long. U+031D (raised) is deliberately absent: it is the Czech ř contrast r̝.
COARSE_DROP = set("̪̠̟̞̘̙̺̻̹̜ˑ")
EQUIV = {"g": "ɡ", "'": "ʼ", "’": "ʼ", "ʦ": "ts", "ʧ": "tʃ", "ʤ": "dʒ", "ʣ": "dz"}
SPACING_NON_IPA = set("¨´`^~\"'’‘")   # spacing look-alikes of diacritics, never IPA by themselves
SUPPORT_MIN = 0.5
MIN_TOKENS = 20
MISS_SHARE = 0.5
CONTEXT_GAP = 0.30
COUNT_MIN_WORDS = 5      # count rules: excess words needed for an INVESTIGATE finding
COUNT_SHARE = 0.01       # ... and their share of the words that hold the grapheme or the phones
# word characters, apostrophes and combining marks (Yoruba ọ́ is ọ + U+0301 even in NFC; \w alone splits it).
# The ranges cover the Latin combining blocks; ``_word_chars`` also keeps every other mark (categories Mn / Mc / Me),
# so the vowel signs and the virama of Indic scripts (Tamil கற்றல்) stay inside their word.
WORD_SPLIT = re.compile("[^\\w'’ʼ\u0300-\u036f\u1ab0-\u1aff\u1dc0-\u1dff\u20d0-\u20ff]+", re.UNICODE)


def _word_chars(t: str) -> str:
    """Every character that is not a word character, an apostrophe or a combining mark becomes a space (pure)."""
    return "".join(c if c.isalnum() or c in "_'’ʼ" or unicodedata.category(c).startswith("M") else " " for c in t)


# ------------------------------------------------------------------------------------------------ keys and segments
def strict_key(p: str) -> str:
    s = unicodedata.normalize("NFC", p)
    for a, b in EQUIV.items():
        s = s.replace(a, b)
    return s.replace("͡", "").replace("͜", "")


def coarse_key(p: str) -> str:
    d = unicodedata.normalize("NFD", strict_key(p))
    return unicodedata.normalize("NFC", "".join(c for c in d if c not in COARSE_DROP))


def label_phones(ipa_word: str) -> tuple:
    """(segmental phones, suprasegmentals) of one IPA word, with ``stit.phonemes.phones`` segmentation (pure)."""
    seg, sup = [], []
    for p in phones(ipa_word):
        if p in SUPRA:
            sup.append(p)
        elif p:
            seg.append(p)
    return seg, sup


def marks_of(p: str) -> list:
    """Combining marks and modifier letters of one phone (NFD; the base letter and tie bars excluded) (pure)."""
    d = unicodedata.normalize("NFD", p)
    return [c for c in d[1:] if c not in "͜͡" and (unicodedata.category(c) in ("Mn", "Lm", "Sk"))]


def spelling_words(text: str) -> list:
    """Spelling -> words: NFC, lower case, hyphens joined, punctuation split, apostrophes kept inside words (pure)."""
    t = unicodedata.normalize("NFC", text).lower().replace("-", "")
    out = []
    for w in _word_chars(t).split():
        q = w.replace("’", "'").replace("ʼ", "'")
        if q.startswith("'") and q.endswith("'"):
            q = q.strip("'")                      # a quoted word; a leading apostrophe alone is a letter ('yan)
        q = q.rstrip("'")
        if q.strip("'"):
            out.append(q)
    return out


# ------------------------------------------------------------------------------------------------ reference loading
def load_phoible(path: str, iso: dict, include_marginal: bool = True) -> dict:
    """PHOIBLE-format CSV (``InventoryID, ISO6393, Phoneme, Allophones, Marginal, SegmentClass, Source`` columns) ->
    a reference dict per language code: ``{lang: {"phonemes": {p: support}, "tones": {...}, "allophones": {a: p},
    "marginal": [...], "inventories": [...], "source": {...}}}``. ``iso``: {our code: ISO 639-3}. The file is read
    where it is; its sha256 is recorded so a derived output can name the exact release (the data are not copied)."""
    want = {v: k for k, v in iso.items()}
    inv = collections.defaultdict(dict)                 # (lang) -> {inventory id: {phoneme: row}}
    src = collections.defaultdict(set)
    h = hashlib.sha256()
    with open(path, "rb") as fb:
        for chunk in iter(lambda: fb.read(1 << 20), b""):
            h.update(chunk)
    with open(path, encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            L = want.get(r.get("ISO6393"))
            if not L:
                continue
            marg = (r.get("Marginal") or "").upper() == "TRUE"
            if marg and not include_marginal:
                continue
            iid = r["InventoryID"]
            inv[L].setdefault(iid, {})[r["Phoneme"]] = {
                "marginal": marg, "class": r.get("SegmentClass"),
                "allophones": [a for a in (r.get("Allophones") or "").split() if a and a != "NA"]}
            src[L].add(f"{iid}:{r.get('Source')}")
    out = {}
    for L, invs in inv.items():
        n = len(invs)
        cnt, tones, allo, marg = collections.Counter(), collections.Counter(), {}, collections.Counter()
        for rows in invs.values():
            for p, d in rows.items():
                (tones if d["class"] == "tone" else cnt)[p] += 1
                if d["marginal"]:
                    marg[p] += 1
                for a in d["allophones"]:
                    if a != p:
                        allo.setdefault(a, p)
        out[L] = {"phonemes": {p: round(c / n, 3) for p, c in cnt.items()},
                  "tones": {p: round(c / n, 3) for p, c in tones.items()},
                  "allophones": allo, "marginal": sorted(p for p, c in marg.items() if c * 2 >= cnt.get(p, 1)),
                  "inventories": n,
                  "source": {"kind": "phoible-format csv", "path": str(path), "sha256": h.hexdigest(),
                             "inventories": sorted(src[L]),
                             "licence": "as stated by the release read (PHOIBLE data: CC BY-SA); not redistributed"}}
    return out


def normalise_reference(ref: dict) -> dict:
    """Accept a curated entry ``{"phonemes": [..] | {p: support}, "tones": [..], "allophones": {a: p},
    "notation": {label: [ref, cite]}, "unwritten": [..], "dialectal": [..], "complete": bool, "source": {..}}``
    (pure)."""
    out = {}
    for L, e in ref.items():
        ph = e.get("phonemes") or {}
        ph = {p: 1.0 for p in ph} if isinstance(ph, (list, tuple, set)) else dict(ph)
        tn = e.get("tones") or {}
        tn = {p: 1.0 for p in tn} if isinstance(tn, (list, tuple, set)) else dict(tn)
        out[L] = {**e, "phonemes": ph, "tones": tn, "allophones": dict(e.get("allophones") or {}),
                  "notation": dict(e.get("notation") or {}), "unwritten": list(e.get("unwritten") or []),
                  "dialectal": list(e.get("dialectal") or []), "marginal": list(e.get("marginal") or []),
                  "complete": e.get("complete")}
    return out


def merge_references(*refs: dict) -> dict:
    """Merge several references (a curated one overrides notation / unwritten / dialectal; phoneme supports take the
    maximum) (pure)."""
    out = {}
    for r in refs:
        for L, e in normalise_reference(r).items():
            cur = out.setdefault(L, {"phonemes": {}, "tones": {}, "allophones": {}, "notation": {}, "unwritten": [],
                                     "dialectal": [], "marginal": [], "complete": None, "sources": []})
            for k in ("phonemes", "tones"):
                for p, s in e[k].items():
                    cur[k][p] = max(cur[k].get(p, 0.0), s)
            cur["allophones"].update(e["allophones"])
            cur["notation"].update(e["notation"])
            cur.setdefault("mark_equiv", {}).update(e.get("mark_equiv") or {})
            for k in ("unwritten", "dialectal", "marginal"):
                cur[k] = sorted(set(cur[k]) | set(e[k]))
            if e.get("complete") is not None:
                cur["complete"] = e["complete"]
            if e.get("source"):
                cur["sources"].append(e["source"])
    return out


# ------------------------------------------------------------------------------------------------ orthography
def match_graphemes(word: str, graphemes: list) -> list:
    """Longest-match left-to-right occurrences [(start, end, grapheme)] of the rule graphemes in a spelling word;
    letters that no rule names are skipped (pure)."""
    gs = sorted(set(graphemes), key=len, reverse=True)
    out, i = [], 0
    while i < len(word):
        for g in gs:
            if word.startswith(g, i):
                out.append((i, i + len(g), g))
                i += len(g)
                break
        else:
            i += 1
    return out


def realisation(spell: str, ipa: str, a: int, b: int) -> str:
    """The label phones aligned to spelling characters [a, b) (pure).

    A difflib character alignment of the spelling with the IPA word gives the IPA characters of the span (equal and
    replace blocks proportionally, inserts strictly inside the span); the result is every whole label phone that
    overlaps those characters (``stit.phonemes.phones`` segmentation, suprasegmentals dropped), so a tie-barred
    affricate or a phone with its modifiers is never cut (``p`` inside ``k͡p`` gives ``k͡p``). Approximate by
    construction: a pointer for a reader, never a label."""
    sm = difflib.SequenceMatcher(None, spell, ipa, autojunk=False)
    js = set()
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag == "insert":
            if a < i1 < b:
                js.update(range(j1, j2))
            continue
        lo, hi = max(a, i1), min(b, i2)
        if lo >= hi or tag == "delete":
            continue
        if tag == "equal":
            js.update(range(j1 + lo - i1, j1 + hi - i1))
        else:
            n, m = i2 - i1, j2 - j1
            js.update(range(j1 + (lo - i1) * m // n, j1 + -(-(hi - i1) * m // n)))
    out, pos = [], 0
    for ph in phones(ipa):
        span = range(pos, pos + len(ph))
        pos += len(ph)
        if ph not in SUPRA and any(k in js for k in span):
            out.append("".join(c for c in ph if c not in STRESS))
    return "".join(out)


def _count_key(p: str) -> str:
    """Coarse key without length and aspiration: what a count rule counts (pure)."""
    return coarse_key(p).replace("ː", "").replace("ʰ", "").replace("ʱ", "")


def _position(a: int, b: int, n: int) -> str:
    return "initial" if a == 0 else "final" if b == n else "medial"


# ------------------------------------------------------------------------------------------------ the audit
def audit(rows, reference: dict | None = None, orthography: dict | None = None, tokmap: dict | None = None,
          min_utts: int = 20, examples: int = 5) -> dict:
    """Inventory discrepancy report.

    rows: dicts ``{"lang", "key", "ipa", "spelling" (optional), "weight" (optional float per utterance, or a list of
    one float per IPA word)}``; one row per UNIQUE utterance (the caller deduplicates, as ``stit.phonemes`` does).
    reference: ``merge_references(...)`` output (or a raw curated dict). orthography: ``{lang: {"rules": [{"g":
    "sh", "expect": ["ʃ"], "cite": "...", "category": optional, "note": optional}]}}``; a rule with ``"count":
    [phones]`` instead of ``expect`` is a word-level COUNT rule (no alignment, any script): a word whose labels carry
    more of those phones than the spelling writes the grapheme is an excess (long phones count twice).
    tokmap: ``{"phone_pieces": {phone: [piece, ...]}, "trained": {piece: count}, "lang_pieces": {lang: {piece:
    count}}, "byte_prefix": "<0x"}``
    produced with the real tokenizer by the caller (stdlib here)."""
    ref = merge_references(reference) if reference and not all("sources" in v for v in reference.values()) \
        else (reference or {})
    orth = orthography or {}
    S = collections.defaultdict(lambda: {
        "utts": 0, "paired": 0, "unpaired": 0, "occ": collections.Counter(), "putts": collections.Counter(),
        "words": collections.defaultdict(set), "exp": collections.Counter(), "supra": collections.Counter(),
        "marks": collections.Counter(), "mark_ex": {}, "spacing": collections.Counter(), "nfd_forms": {},
        "rules": {}, "counts": {}, "ex": collections.defaultdict(list)})
    for r in rows:
        L = r["lang"]
        s = S[L]
        s["utts"] += 1
        ipa_words = (r.get("ipa") or "").split()
        wts = r.get("weight", 1.0)
        wlist = wts if isinstance(wts, (list, tuple)) and len(wts) == len(ipa_words) else \
            [float(wts) if not isinstance(wts, (list, tuple)) else (sum(wts) / max(1, len(wts)))] * len(ipa_words)
        here = set()
        for w, wt in zip(ipa_words, wlist):
            seg, sup = label_phones(w)
            for p in sup:
                s["supra"][p] += 1
            for ch in w:
                if ch in SPACING_NON_IPA:
                    s["spacing"][ch] += 1
            for p in seg:
                s["occ"][p] += 1
                s["exp"][p] += wt
                here.add(p)
                if len(s["words"][p]) < 5000:
                    s["words"][p].add(w)
                for m in marks_of(p):
                    s["marks"][m] += 1
                    s["mark_ex"].setdefault(m, p)
                nfc = unicodedata.normalize("NFC", p)
                if nfc != p:
                    s["nfd_forms"][nfc] = s["nfd_forms"].get(nfc, 0) + 1
        for p in here:
            s["putts"][p] += 1
        rules = (orth.get(L) or {}).get("rules") or []
        if not rules or not r.get("spelling"):
            continue
        sp = spelling_words(r["spelling"])
        if len(sp) != len(ipa_words):
            s["unpaired"] += 1
            continue
        s["paired"] += 1
        for rule in (x for x in rules if x.get("count")):        # word-level count rules (no alignment)
            want = {_count_key(x) for x in rule["count"]}
            st = s["counts"].setdefault(rule["g"], {"words": 0, "excess": 0, "deficit": 0, "excess_exp": 0.0,
                                                    "utts": set(), "ex": [], "deficit_ex": []})
            for sw, iw, wt in zip(sp, ipa_words, wlist):
                ng = sw.count(rule["g"])
                npn = sum(1 + ("ː" in p) for p in label_phones(unicodedata.normalize("NFC", iw))[0]
                          if _count_key(p) in want)
                if not ng and not npn:
                    continue
                st["words"] += 1
                if npn > ng:
                    st["excess"] += 1
                    st["excess_exp"] += wt
                    st["utts"].add(r["key"])
                    if len(st["ex"]) < examples:
                        st["ex"].append(f"{sw} -> {iw} ({rule['g']} x{ng}, {'/'.join(rule['count'])} x{npn})")
                elif npn < ng:
                    st["deficit"] += 1
                    if len(st["deficit_ex"]) < examples:
                        st["deficit_ex"].append(f"{sw} -> {iw}")
        rules = [x for x in rules if not x.get("count")]
        graph = [x["g"] for x in rules]
        by_g = {x["g"]: x for x in rules}
        for sw, iw, wt in zip(sp, ipa_words, wlist):
            for a, b, g in match_graphemes(sw, graph):
                rule = by_g[g]
                st = s["rules"].setdefault(g, {"tokens": 0, "hits": 0, "exp": 0.0, "miss_exp": 0.0, "utts": set(),
                                               "miss_utts": set(), "types": set(), "miss_types": set(),
                                               "real": collections.Counter(), "miss_real": collections.Counter(),
                                               "pos": collections.Counter(),
                                               "pos_hit": collections.Counter(), "ex": []})
                obs = realisation(sw, unicodedata.normalize("NFC", iw), a, b)
                # an expectation is met when its coarse form occurs inside the realisation (``ᶢǁʱ`` meets ǁ)
                ok = coarse_key("".join(label_phones(obs)[0]))
                hit = any(coarse_key(x) in ok for x in rule["expect"])
                pos = _position(a, b, len(sw))
                st["tokens"] += 1
                st["exp"] += wt
                st["utts"].add(r["key"])
                st["types"].add(sw)
                st["pos"][pos] += 1
                st["real"][obs] += 1
                if hit:
                    st["hits"] += 1
                    st["pos_hit"][pos] += 1
                else:
                    st["miss_exp"] += wt
                    st["miss_real"][obs] += 1
                    st["miss_utts"].add(r["key"])
                    st["miss_types"].add(sw)
                    if len(st["ex"]) < examples:
                        st["ex"].append(f"{sw} -> {iw} ({g}: {obs or '∅'})")
    langs, fs = {}, []
    dominant = {}                                   # (lang, g) -> dominant realisation
    for L in sorted(S):
        s = S[L]
        e = ref.get(L)
        d = {"utts": s["utts"], "phones": len(s["occ"]),
             "phone_table": {p: {"occ": n, "utts": s["putts"][p], "words": len(s["words"][p]),
                                 "exposure": round(s["exp"][p], 2)} for p, n in s["occ"].most_common()},
             "suprasegmentals": dict(s["supra"]), "marks": dict(s["marks"].most_common())}
        tot_occ = sum(s["occ"].values()) or 1
        tot_exp = sum(s["exp"].values()) or 1.0

        def F(check, cat, msg, triage, basis="HYPOTHESIS", value=None, ex=(), cite=None, phones_=(), s=s, L=L,
              tot_occ=tot_occ, tot_exp=tot_exp):
            occ = sum(s["occ"].get(p, 0) for p in phones_)
            f = Finding(f"inventory.{check}", INFO, msg, kind="info", group=L, value=value,
                        examples=list(ex)[:examples])
            dd = f.to_dict()
            dd.update({"triage": triage, "category": cat, "category_basis": basis})
            if cite:
                dd["cite"] = cite
            if phones_:
                dd["affected"] = {"occ": occ, "share": round(occ / tot_occ, 5),
                                  "exposure": round(sum(s["exp"].get(p, 0) for p in phones_), 2),
                                  "exposure_share": round(sum(s["exp"].get(p, 0) for p in phones_) / tot_exp, 5)}
            fs.append(dd)

        # ---- reference comparison
        if e:
            rk = {coarse_key(p): p for p in e["phonemes"]}
            ak = {coarse_key(a): p for a, p in e["allophones"].items()}
            nk = {coarse_key(k): v for k, v in e["notation"].items()}
            meq = e.get("mark_equiv") or {}

            def lkey(p, meq=meq):           # a label phone's key, with the language's declared mark notation
                for x, y in meq.items():
                    p = p.replace(x, y)
                return coarse_key(p)
            gk = collections.defaultdict(int)
            for p, n in s["occ"].items():
                gk[lkey(p)] += n
            unwritten = {coarse_key(p) for p in e["unwritten"]}
            dialectal = {coarse_key(p) for p in e["dialectal"]}
            marginal = {coarse_key(p) for p in e["marginal"]}
            notation_targets = {coarse_key(v[0] if isinstance(v, (list, tuple)) else v) for v in e["notation"].values()}
            absent, unexpected, allo = [], [], []
            for k, p in sorted(rk.items()):
                if gk.get(k):
                    continue
                if k in notation_targets:
                    continue                    # written with a declared notation symbol
                sup = e["phonemes"][p]
                absent.append(p)
                via = sorted(q for q in s["occ"] if ak.get(coarse_key(q)) == p)
                if via:
                    F("expected_absent", "convention", f"{L}: reference phoneme {p} is written only as its "
                      f"allophone(s) {via}", "INFO", value=sup, phones_=via)
                    continue
                if k in unwritten or ("length" in e["unwritten"] and "ː" in p
                                      and gk.get(coarse_key(p.replace("ː", "")))):
                    cat, tri = "unwritten_in_spelling", "INFO"
                elif k in dialectal or sup < SUPPORT_MIN:
                    cat, tri = "dialect_variation", "INFO"
                elif k in marginal:
                    cat, tri = "rare", "INFO"
                else:
                    cat, tri = "unknown", INVESTIGATE
                    for g, st in (s["rules"] or {}).items():
                        rule = next(x for x in orth[L]["rules"] if x["g"] == g)
                        if k in {coarse_key(x) for x in rule["expect"]} and st["tokens"]:
                            cat = "annotation_defect_candidate"
                F("expected_absent", cat, f"{L}: reference phoneme {p} (support {sup}) never occurs in the labels",
                  tri, value=sup)
            for p in sorted(s["occ"], key=lambda x: -s["occ"][x]):
                k = lkey(p)
                if k in rk:
                    continue
                if k in nk:
                    v = nk[k]
                    tgt, cite = (v[0], v[1] if len(v) > 1 else None) if isinstance(v, (list, tuple)) else (v, None)
                    F("notation", "convention", f"{L}: label {p} is the declared notation for {tgt}", "INFO",
                      basis="cited" if cite else "HYPOTHESIS", cite=cite, phones_=[p])
                    continue
                if k in ak:
                    allo.append(p)
                    F("allophone_written", "convention", f"{L}: label {p} is an allophone of /{ak[k]}/ in the "
                      f"reference, written as a phone ({s['occ'][p]} occurrences)", "INFO", phones_=[p])
                    continue
                unexpected.append(p)
                if s["putts"][p] < min_utts:
                    cat, tri = "rare", "INFO"
                elif e.get("complete") is False:
                    cat, tri = "reference_incomplete", INVESTIGATE
                else:
                    cat, tri = "unknown", INVESTIGATE
                F("unexpected", cat, f"{L}: label phone {p} ({s['occ'][p]} occurrences, {s['putts'][p]} utterances) "
                  f"is not in the reference", tri, value=s["occ"][p], ex=sorted(s["words"][p])[:examples],
                  phones_=[p])
            if e["tones"] and not any(t in s["supra"] for t in TONE) and not any(
                    any(c in TONE for c in p) for p in s["occ"]):
                ton = sorted(e["tones"])
                cat = "unwritten_in_spelling" if "tone" in e["unwritten"] else "unknown"
                F("expected_absent_tone", cat, f"{L}: the reference has tones {ton}; the labels carry no tone letter",
                  "INFO" if cat != "unknown" else INVESTIGATE)
            d["reference"] = {"phonemes": len(rk), "covered": sum(1 for k in rk if gk.get(k)),
                              "absent": absent, "unexpected": unexpected, "allophones_written": allo,
                              "sources": e.get("sources", [])}
        # ---- orthography rules
        rules_out = {}
        for g, st in s["rules"].items():
            rule = next(x for x in orth[L]["rules"] if x["g"] == g)
            miss = st["tokens"] - st["hits"]
            real = st["real"].most_common(5)
            dom = real[0] if real else ("", 0)
            dominant[(L, g)] = (dom[0], dom[1] / max(1, st["tokens"]), rule)
            ro = {"expect": rule["expect"], "cite": rule.get("cite"), "tokens": st["tokens"], "hits": st["hits"],
                  "miss_share": round(miss / max(1, st["tokens"]), 4), "types": len(st["types"]),
                  "miss_types": len(st["miss_types"]), "utts": len(st["utts"]), "miss_utts": len(st["miss_utts"]),
                  "exposure": round(st["exp"], 2), "miss_exposure": round(st["miss_exp"], 2),
                  "realisations": real, "miss_realisations": st["miss_real"].most_common(5),
                  "by_position": {p: [st["pos_hit"][p], n] for p, n in st["pos"].items()},
                  "examples": st["ex"]}
            rules_out[g] = ro
            basis = "cited" if rule.get("category") and rule.get("cite") else "HYPOTHESIS"
            if st["tokens"] >= MIN_TOKENS and ro["miss_share"] >= MISS_SHARE:
                pass_n = sum(n for o, n in st["miss_real"].items() if unicodedata.normalize("NFC", o) == g)
                mreal = st["miss_real"].most_common(1)
                if pass_n * 2 >= miss:
                    chk, msg = "pass_through", (f"{L}: grapheme '{g}' (documented {rule['expect']}) is copied into the "
                                                f"labels as '{g}' in {pass_n} of {st['tokens']} tokens")
                else:
                    chk, msg = "substitution", (f"{L}: grapheme '{g}' (documented {rule['expect']}) is labelled "
                                                f"{mreal[0][0] if mreal else '?'} in {mreal[0][1] if mreal else 0} of "
                                                f"{st['tokens']} tokens")
                F(chk, rule.get("category") or "annotation_defect_candidate",
                  msg + f"; {len(st['miss_types'])} word types, {len(st['miss_utts'])} utterances, exposure "
                  f"{st['miss_exp']:.1f}", INVESTIGATE, basis=basis, value=ro["miss_share"], ex=st["ex"],
                  cite=rule.get("cite"))
            elif miss and st["tokens"] >= MIN_TOKENS:
                F("rule_misses", rule.get("category") or "unknown",
                  f"{L}: grapheme '{g}' misses {rule['expect']} in {miss} of {st['tokens']} tokens", "INFO",
                  basis=basis, value=ro["miss_share"], ex=st["ex"], cite=rule.get("cite"))
            rates = {p: h_n[0] / h_n[1] for p, h_n in ro["by_position"].items() if h_n[1] >= MIN_TOKENS}
            if len(rates) >= 2 and max(rates.values()) - min(rates.values()) >= CONTEXT_GAP:
                F("context_dependent", "unknown", f"{L}: '{g}' hit rate by word position "
                  f"{ {p: round(v, 2) for p, v in rates.items()} }", INVESTIGATE, value=rates, cite=rule.get("cite"))
        counts_out = {}
        for g, st in s["counts"].items():
            rule = next(x for x in orth[L]["rules"] if x["g"] == g)
            share = st["excess"] / max(1, st["words"])
            counts_out[g] = {"count": rule["count"], "cite": rule.get("cite"), "words": st["words"],
                             "excess_words": st["excess"], "excess_share": round(share, 4),
                             "deficit_words": st["deficit"], "excess_utts": len(st["utts"]),
                             "excess_exposure": round(st["excess_exp"], 2), "examples": st["ex"],
                             "deficit_examples": st["deficit_ex"]}
            basis = "cited" if rule.get("category") and rule.get("cite") else "HYPOTHESIS"
            if st["excess"] >= COUNT_MIN_WORDS and share >= COUNT_SHARE:
                F("count_excess", rule.get("category") or "annotation_defect_candidate",
                  f"{L}: {st['excess']} of {st['words']} words ({share:.1%}) carry more {'/'.join(rule['count'])} "
                  f"than the spelling writes '{g}'; {len(st['utts'])} utterances, exposure {st['excess_exp']:.1f}",
                  INVESTIGATE, basis=basis, value=round(share, 4), ex=st["ex"], cite=rule.get("cite"))
            elif st["excess"]:
                F("count_excess_minor", rule.get("category") or "unknown",
                  f"{L}: {st['excess']} of {st['words']} words carry more {'/'.join(rule['count'])} than '{g}'",
                  "INFO", basis=basis, value=round(share, 4), ex=st["ex"], cite=rule.get("cite"))
        if rules_out or counts_out:
            d["orthography"] = {"paired_utts": s["paired"], "unpaired_utts": s["unpaired"], "rules": rules_out,
                                "count_rules": counts_out}
        if rules_out:
            by_obs = collections.defaultdict(list)
            for g, ro in rules_out.items():
                o, share, rule = dominant[(L, g)]
                if o and share >= MISS_SHARE and ro["tokens"] >= MIN_TOKENS:
                    by_obs[strict_key(o)].append((g, tuple(sorted(coarse_key(x) for x in rule["expect"]))))
            for o, lst in by_obs.items():
                if len({x[1] for x in lst}) >= 2:
                    F("many_to_one", "annotation_defect_candidate", f"{L}: graphemes {[x[0] for x in lst]} with "
                      f"different documented phonemes {[list(x[1]) for x in lst]} are all labelled {o}",
                      INVESTIGATE, value=[x[0] for x in lst])
        # ---- marks, spacing look-alikes, normalisation
        allowed = set()
        if e:
            for p in list(e["phonemes"]) + list(e["allophones"]) + list(e["notation"]):
                allowed |= set(marks_of(p))
            for v in e["notation"].values():
                allowed |= set(marks_of(v[0] if isinstance(v, (list, tuple)) else v))
        for m, n in s["marks"].items():
            if e and m not in allowed:
                users = sorted(p for p in s["occ"] if m in marks_of(p))
                F("unsupported_mark", "unknown" if n >= min_utts else "rare",
                  f"{L}: mark U+{ord(m):04X} ({unicodedata.name(m, '?')}) on {users[:8]} ({n} uses) is in no "
                  f"reference phoneme", INVESTIGATE if n >= min_utts else "INFO", value=n, phones_=users)
        for ch, n in s["spacing"].items():
            F("spacing_lookalike", "annotation_defect_candidate", f"{L}: spacing character {ch!r} "
              f"(U+{ord(ch):04X}) in the labels {n} times: not an IPA symbol", INVESTIGATE, value=n)
        for p, n in s["nfd_forms"].items():
            F("mixed_normalisation", "annotation_defect_candidate", f"{L}: phone {p} also written decomposed "
              f"({n} times): two strings for one phone", INVESTIGATE, value=n)
        # ---- tokenizer
        if tokmap:
            pp = tokmap.get("phone_pieces") or {}
            trained = tokmap.get("trained") or {}
            bp = tokmap.get("byte_prefix", "<0x")
            tk = {}
            for p in s["occ"]:
                pcs = pp.get(p)
                if pcs is None:
                    continue
                tk[p] = {"pieces": pcs, "bytes": any(str(x).startswith(bp) for x in pcs),
                         "untrained": [x for x in pcs if trained and not trained.get(x)]}
                if tk[p]["bytes"]:
                    F("byte_fallback", "unknown", f"{L}: phone {p} is read through byte fallback {pcs}",
                      INVESTIGATE, phones_=[p])
                if tk[p]["untrained"]:
                    F("untrained_piece", "unknown", f"{L}: phone {p} uses pieces no training transcript used: "
                      f"{tk[p]['untrained']}", INVESTIGATE if s["putts"][p] >= min_utts else "INFO", phones_=[p])
            seqs = collections.defaultdict(list)
            for p, v in tk.items():
                seqs[tuple(v["pieces"])].append(p)
            for sq, ps in seqs.items():
                if len({strict_key(p) for p in ps}) >= 2:
                    F("tokenizer_collision", "annotation_defect_candidate", f"{L}: distinct phones {ps} are read as "
                      f"the same pieces {list(sq)}", INVESTIGATE, phones_=ps)
            lp = (tokmap.get("lang_pieces") or {}).get(L)
            if lp and trained:
                un = {x: n for x, n in lp.items() if not trained.get(x)}
                tot = sum(lp.values()) or 1
                d["tokenizer"] = {"piece_uses": tot, "untrained_piece_uses": sum(un.values()),
                                  "untrained_share": round(sum(un.values()) / tot, 5),
                                  "untrained_top": sorted(un.items(), key=lambda kv: -kv[1])[:15]}
                if un:
                    F("untrained_pieces_language", "unknown", f"{L}: {len(un)} pieces never used by the training "
                      f"text carry {sum(un.values()) / tot:.2%} of the piece uses",
                      INVESTIGATE if sum(un.values()) / tot >= 0.001 else "INFO",
                      value=round(sum(un.values()) / tot, 5))
            d["tokenizer_phones"] = tk
        langs[L] = d
    # ---- cross-language divergence of the same documented grapheme
    by_rule = collections.defaultdict(list)
    for (L, g), (o, share, rule) in dominant.items():
        if o and share >= MISS_SHARE:
            by_rule[(g, tuple(sorted(coarse_key(x) for x in rule["expect"])))].append((L, strict_key(o)))
    for (g, exp), lst in sorted(by_rule.items()):
        if len({o for _, o in lst}) >= 2:
            fs.append({**Finding("inventory.cross_language_divergence", INFO,
                                 f"grapheme '{g}' (documented {list(exp)}) is labelled differently across languages: "
                                 f"{dict(lst)}", kind="info", value=dict(lst)).to_dict(),
                       "triage": INVESTIGATE, "category": "annotation_defect_candidate",
                       "category_basis": "HYPOTHESIS"})
    tri = collections.Counter((f.get("group"), f["triage"]) for f in fs)
    return {"tool": "stit", "version": __version__, "schema": SCHEMA, "kind": "inventory", "min_utts": min_utts,
            "languages": langs, "findings": fs,
            "summary": {L: {"investigate": tri[(L, INVESTIGATE)], "info": tri[(L, "INFO")]} for L in langs},
            "verdict": INFO,
            "note": "every finding is INFO (never a verdict); categories are HYPOTHESIS unless category_basis is "
                    "'cited'; labels are never rewritten"}


def text_lines(rep: dict, T=None) -> list:
    """Per-language summary table for ``stit.report.render`` (pure)."""
    rows = []
    for L, d in rep["languages"].items():
        r = d.get("reference") or {}
        rows.append({"lang": L, "utts": d["utts"], "phones": d["phones"],
                     "ref_covered": f"{r['covered']}/{r['phonemes']}" if r else "",
                     "absent": len(r.get("absent", [])), "unexpected": len(r.get("unexpected", [])),
                     "investigate": rep["summary"][L]["investigate"]})
    cols = ["lang", "utts", "phones", "ref_covered", "absent", "unexpected", "investigate"]
    out = [f"{rep['schema']}: every finding is INFO; triage INVESTIGATE marks what a person should read"]
    return out + (T(rows, cols) if T else [str(r) for r in rows])


def read_json(path: str):
    import json
    return json.loads(Path(path).read_text(encoding="utf-8"))
