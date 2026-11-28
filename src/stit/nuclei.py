"""Syllable nuclei of an IPA word: vowels, stress, tone-bearing units, positions (``stit.nuclei/0``) (pure, stdlib).

Token miners for stress, tone and context-dependent consonant contrasts all need the same three answers about a word:
which of its phones are vowels, which vowel carries the stress mark, and where a vowel sits in the word. Before this
module each miner tested ``phone[0] in "aeiou…"`` with its own short vowel string. That silently dropped every vowel
the string forgot (Italian espeak-ng ɪ ʊ: 615 of 5,880 vowels of the P4 slice) and every vowel whose first code point
is a precomposed letter after NFC (Yoruba nasal ĩ ũ, Portuguese ã õ), which moves positions and changes the
"other vowels of the word" a relative cue is computed against.

Rules (one place, tested over the full inventory):
- A vowel is a phone whose NFD base letter (first code point after canonical decomposition) is an IPA vowel letter
  and that does not carry the non-syllabic mark U+032F (``i̯`` is a glide). Length, nasality, tone letters, stress
  marks, tie bars and other combining marks never change the answer, in NFC or NFD.
- A syllabic consonant (U+0329 / U+030D) is a nucleus but not a vowel; ``tbu`` additionally counts a nasal followed
  by a tone letter (the Yoruba rule tables write syllabic ń as ``ŋ˥``) as a tone-bearing unit.
- A stress mark (ˈ primary, ˌ secondary) belongs to the FIRST vowel after it in the same word, whether the notation
  puts the mark before the syllable onset (Wiktionary ``ˈka.za``) or right before the vowel (espeak-ng ``kˈaza``).
  A mark with no vowel after it is reported, never moved backwards.
- The phone list is exactly ``stit.phonetics.segment`` of the word (asserted): indices returned here index the list
  the aligner was given, so a miner can never count a different word than the one it aligned.
"""
from __future__ import annotations

import unicodedata

from .phonemes import phones as _phones
from .phonetics import DEFAULT_EQUIV, DROP, STRESS, TONE, canon, segment

SCHEMA = "stit.nuclei/0"
# IPA vowel letters (the full chart plus the common extensions); a base letter, never a whole phone.
VOWEL_BASES = frozenset("iyɨʉɯuɪʏʊeøɘɵɤoəɛœɜɞʌɔæɐaɶɑɒɚɝ")
NON_SYLLABIC = "̯"
SYLLABIC_MARKS = ("̩", "̍")
NASALS = frozenset("mnŋɲɱɳ")
PRIMARY, SECONDARY = "ˈ", "ˌ"


def base(phone: str) -> str:
    """The NFD base letter of a phone (first code point after canonical decomposition); '' for an empty phone."""
    d = unicodedata.normalize("NFD", phone or "")
    return d[0] if d else ""


def is_vowel(phone: str) -> bool:
    """True for a vowel phone in any normalisation, with any length / nasality / tone / diacritic (pure)."""
    d = unicodedata.normalize("NFD", phone or "")
    return bool(d) and d[0] in VOWEL_BASES and NON_SYLLABIC not in d


def is_syllabic_consonant(phone: str) -> bool:
    d = unicodedata.normalize("NFD", phone or "")
    return bool(d) and d[0] not in VOWEL_BASES and any(m in d for m in SYLLABIC_MARKS)


def _segment_with_marks(word: str, keep_tone: bool, equiv: dict | None) -> tuple:
    """``segment`` of ONE word, replicated step by step, plus the stress mark pending before each output phone."""
    out, marks, pending = [], [], None
    for w in canon(word, equiv, untie=False).split():
        for p in (canon(x) for x in _phones(w)):
            if p in STRESS:
                pending = p if pending != PRIMARY else pending      # ˈ wins over ˌ when both precede one vowel
                continue
            if p in DROP:
                continue
            if p in TONE or all(c in TONE for c in p):
                if keep_tone:
                    out.append(p)
                    marks.append(None)
                continue
            inner = [c for c in p if c in STRESS]
            if inner:
                pending = PRIMARY if PRIMARY in inner else (pending or SECONDARY)
            p = "".join(c for c in p if c not in STRESS and c not in DROP and (keep_tone or c not in TONE))
            if not p:
                continue
            here = pending if is_vowel(p) else None
            if is_vowel(p):
                pending = None
            if out and out[-1] == p and "ː" not in p:
                out[-1] = p + "ː"
                marks[-1] = marks[-1] or here
            else:
                out.append(p)
                marks.append(here)
    return out, marks, pending


def word_nuclei(word: str, keep_tone: bool = False, tbu: bool = False, equiv: dict | None = None) -> dict:
    """Nuclei of one IPA word (pure).

    Returns ``{"phones": segment(word, keep_tone), "nuclei": [...], "primary": ordinal | None, "n_primary",
    "n_secondary", "dangling_stress": bool}``. Each nucleus: ``{"i": index in phones, "phone", "ordinal",
    "from_end", "stress": "primary" | "secondary" | None, "kind": "vowel" | "syllabic" | "nasal_tone",
    "tone": tone letters after it in the word or None}``. ``nasal_tone`` nuclei appear only with ``tbu`` (and need
    ``keep_tone``). ``primary`` is the ordinal of the single primary-stressed nucleus, None if there is not exactly
    one.
    """
    if tbu and not keep_tone:
        raise ValueError("tbu needs keep_tone (a nasal is a tone-bearing unit only when a tone letter follows it)")
    ph, marks, dangling = _segment_with_marks(word, keep_tone, equiv)
    ref = segment(word, keep_tone=keep_tone, equiv=equiv)
    if ph != ref:                                            # never index a different list than the aligner's
        raise AssertionError(f"nuclei phones {ph!r} != segment {ref!r} for {word!r}")
    is_tone = [bool(p) and all(c in TONE for c in p) for p in ph]
    nuc = []
    for i, p in enumerate(ph):
        if is_tone[i]:
            continue
        tone = None
        if keep_tone:
            k = i + 1
            while k < len(ph) and is_tone[k]:
                k += 1
            tone = "".join(ph[i + 1:k]) or None
        if is_vowel(p):
            kind = "vowel"
        elif is_syllabic_consonant(p):
            kind = "syllabic"
        elif tbu and base(p) in NASALS and tone:
            kind = "nasal_tone"
        else:
            continue
        st = {PRIMARY: "primary", SECONDARY: "secondary"}.get(marks[i])
        nuc.append({"i": i, "phone": p, "ordinal": len(nuc), "stress": st, "kind": kind, "tone": tone})
    for n in nuc:
        n["from_end"] = len(nuc) - 1 - n["ordinal"]
    prim = [n["ordinal"] for n in nuc if n["stress"] == "primary"]
    return {"schema": SCHEMA, "phones": ph, "nuclei": nuc, "primary": prim[0] if len(prim) == 1 else None,
            "n_primary": len(prim), "n_secondary": sum(n["stress"] == "secondary" for n in nuc),
            "dangling_stress": dangling is not None}


def vowel_indices(phones: list) -> list:
    """Indices of the vowel phones of an already segmented list (pure)."""
    return [i for i, p in enumerate(phones) if is_vowel(p)]


def next_vowel_context(phones: list, j: int, other: str = "C#") -> str:
    """Context of phone j by the NEXT phone: its vowel base letter (length / nasality stripped) or ``other``."""
    if j + 1 < len(phones) and is_vowel(phones[j + 1]):
        return base(phones[j + 1])
    return other


def inventory_omissions(phones, kept: set) -> dict:
    """Audit helper: {phone: count} of vowel phones (by this module's rule) that a miner's ``p[0] in kept``
    test drops."""
    out = {}
    for p in phones:
        if is_vowel(p) and not (p and p[0] in kept):
            out[p] = out.get(p, 0) + 1
    return out


__all__ = ["SCHEMA", "VOWEL_BASES", "base", "is_vowel", "is_syllabic_consonant", "word_nuclei", "vowel_indices",
           "next_vowel_context", "inventory_omissions", "DEFAULT_EQUIV"]
