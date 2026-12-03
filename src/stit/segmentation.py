"""The IPA segmentation contract ``stit.ipa-seg/1`` and its declared equivalence layer (stdlib only).

One segmentation for every STIT path that compares phones (alignment, contrast, probes, regression). It is
``stit.phonemes.phones`` with its contract options (``prefix=True``, ``all_modifiers=True``) applied to NFC text:

- a SEGMENT is one base letter with everything articulated with it, kept together and never dropped:
  aspiration ʰ, breathy voice ʱ / ̤, ejective ʼ, palatalisation ʲ, labialisation ʷ, velarisation ˠ / ̴,
  pharyngealisation ˤ, nasalisation ̃, length ː / half-length ˑ (kept on the segment: removing it is a declared
  equivalence, never a default), syllabicity ̩, voicelessness ̥ / ̊, dental ̪, raised ̝, lowered ̞, advanced /
  retracted, creaky ̰, any other combining mark or modifier letter;
- a tie bar joins two bases into one segment (affricates t͡s, double articulations k͡p);
- prenasalisation and click accompaniments written BEFORE the base (ⁿd, ᵑǃ, ᶢǃ) belong to that base;
- precomposed letters stay letters: ç is the palatal fricative, not c + cedilla (input is normalised to NFC first;
  segments are returned in NFC, so composed and decomposed input give the same segments);
- tone letters (˥ ˦ ˧ ˨ ˩) and stress marks (ˈ ˌ) are SUPRASEGMENTAL items of their own, kept in order;
- words are split on whitespace; joining the segments of a word reproduces its NFC form exactly.

EQUIVALENCES are a separate, optional, named layer. They are never applied implicitly: a caller passes their names,
and every report that used them records the list (``contract_header``):

    ascii_g          g -> ɡ
    ignore_length    drop ː and ˑ
    ignore_tone      drop tone letters
    ignore_stress    drop stress marks
    untie            remove tie bars (t͡ʃ -> tʃ as one segment)
    strip_marks:<chars>  remove the listed marks (e.g. the marks a recogniser cannot emit), declared per use
"""
from __future__ import annotations

import unicodedata

from .phonemes import PREFIX, SUPRA, phones

CONTRACT = "stit.ipa-seg/1"
PREFIX_MARKS = PREFIX          # letters written before their base (prenasalisation, click accompaniments)
TONES = set("˥˦˧˨˩ꜜꜛ")
STRESS = set("ˈˌ")
BASIC = ("ascii_g", "ignore_length", "ignore_tone", "ignore_stress", "untie")


def segment_word(word: str) -> list:
    """One whitespace-free word -> contract segments (NFC) (pure)."""
    w = unicodedata.normalize("NFC", word)
    return [unicodedata.normalize("NFC", s) for s in phones(w, prefix=True, all_modifiers=True)]


def segment_text(text: str) -> list:
    """Words of contract segments (pure)."""
    return [segment_word(w) for w in unicodedata.normalize("NFC", text or "").split()]


def segments(text: str, equivalences=()) -> list:
    """Flat contract segments of a text, after the declared equivalences (pure)."""
    return apply([s for w in segment_text(text) for s in w], equivalences)


def _check(equivalences) -> list:
    out = []
    for e in equivalences or ():
        if e not in BASIC and not e.startswith("strip_marks:"):
            raise ValueError(f"unknown equivalence {e!r}: declare one of {BASIC} or strip_marks:<chars>")
        out.append(e)
    return out


def apply(segs: list, equivalences=()) -> list:
    """Apply named equivalences to contract segments (pure). Segments emptied by an equivalence disappear."""
    eq = _check(equivalences)
    if not eq:
        return list(segs)
    strip = set()
    for e in eq:
        if e.startswith("strip_marks:"):
            strip |= set(unicodedata.normalize("NFD", e.split(":", 1)[1]))
    out = []
    for s in segs:
        if s in SUPRA:
            if (s in TONES and "ignore_tone" in eq) or (s in STRESS and "ignore_stress" in eq):
                continue
            out.append(s)
            continue
        if "ascii_g" in eq:
            s = s.replace("g", "ɡ")
        if "ignore_length" in eq:
            s = s.replace("ː", "").replace("ˑ", "")
        if "untie" in eq:
            s = s.replace("͡", "").replace("͜", "")
        if strip:
            s = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", s) if c not in strip))
        if s:
            out.append(s)
    return out


def contract_header(equivalences=()) -> dict:
    """What every report that compared phones must record (pure)."""
    return {"segmentation": CONTRACT, "equivalences": _check(equivalences)}


def marks(segment: str) -> set:
    """The marks (combining characters and modifier letters) of one segment, NFD (pure)."""
    d = unicodedata.normalize("NFD", segment)
    return {c for c in d if unicodedata.combining(c) or unicodedata.category(c) in ("Lm", "Sk")}


def recogniser_blind_marks(inventory, label_segments) -> str:
    """Marks that occur in the labels but in no token of a recogniser's output inventory (pure). Scoring through
    that recogniser must declare them (``strip_marks:<these>``) and report the affected cells UNSUPPORTED."""
    have = set()
    for t in inventory:
        have |= marks(unicodedata.normalize("NFC", t))
    need = set()
    for s in label_segments:
        need |= marks(s)
    return "".join(sorted(need - have - {"͡", "͜"}))
