"""stit.nuclei: vowel inventory, stress, tone-bearing units, positions (regression for the P4 miner defects)."""
import unicodedata

import pytest

from stit.nuclei import (
    VOWEL_BASES,
    base,
    inventory_omissions,
    is_syllabic_consonant,
    is_vowel,
    next_vowel_context,
    vowel_indices,
    word_nuclei,
)
from stit.phonetics import VOWEL, segment

NFD = lambda s: unicodedata.normalize("NFD", s)  # noqa: E731
NFC = lambda s: unicodedata.normalize("NFC", s)  # noqa: E731

# Every vowel phone the frontends emitted on the P4 slices (espeak-ng it / cs, the yo rule table), counted on the
# real data before this module existed; plus forms other languages' frontends write.
IT_ESPEAK = ["a", "e", "o", "i", "ɪ", "ɛ", "ʊ", "ɔ", "u", "iː", "uː", "aː", "oː", "ɛː", "ɔː", "eː"]
YO_RULES = ["i", "ä", "o", "e", "ɔ", "u", "ɛ", "ɔ̃", "ã", "ĩ", "ũ", "äː", "iː", "oː", "eː", "ɛ̃"]
CS_ESPEAK = ["e", "o", "a", "i", "iː", "u", "aː", "eː", "uː", "ʊ", "ɪ", "oː", "ɛ", "ə", "y"]
OTHER = ["ʏ", "ø", "œ", "ɐ", "æ", "ɑ̃", "ɔ̃", "õ", "ẽ", "ɯ", "ɤ", "ɨ", "ʉ", "ə", "ɜ", "ʌ", "ɒ", "ɶ", "ɞ", "ɘ", "ɵ",
         "ɚ", "ɝ", "aː", "a˥", "ɛ˩", "i˧"]


@pytest.mark.parametrize("p", IT_ESPEAK + YO_RULES + CS_ESPEAK + OTHER)
def test_every_inventory_vowel_is_a_vowel_in_nfc_and_nfd(p):
    assert is_vowel(NFC(p)) and is_vowel(NFD(p))


def test_vowel_bases_cover_the_phonetics_vowel_set():
    assert set(VOWEL) <= VOWEL_BASES


@pytest.mark.parametrize("p", ["j", "w", "ɥ", "ɰ", "i̯", "u̯", "ʊ̯", "r", "r̝", "kʼ", "ɓ", "ɗ", "ʔʲ", "t͡s", "ŋ", "h",
                               "˥", "ˈ", ""])
def test_non_vowels(p):
    assert not is_vowel(p) and not is_vowel(NFD(p))


def test_precomposed_vowels_are_the_miner_defect_class():
    # the P4 Yoruba miner tested p[0] in "aeiouɛɔäã": NFC ĩ / ũ have a first code point outside that string
    assert NFC("ĩ") == "ĩ" and "ĩ"[0] not in set("aeiouɛɔäã")
    assert is_vowel("ĩ") and base("ĩ") == "i"
    assert inventory_omissions(["ĩ", "ũ", "ã", "ɔ̃", "a"], set("aeiouɛɔäã")) == {"ĩ": 1, "ũ": 1}


def test_italian_lax_vowels_are_the_italian_defect():
    assert inventory_omissions(segment("d͡ʒokatˈorɪ") + segment("ˈaltrʊ"), set("aeiouɛɔ")) == {"ɪ": 1, "ʊ": 1}
    assert inventory_omissions([p for p in IT_ESPEAK], VOWEL_BASES) == {}


def test_syllabic_consonants_and_tone_bearing_nasals():
    assert is_syllabic_consonant("n̩") and is_syllabic_consonant("r̩") and not is_vowel("r̩")
    r = word_nuclei("ŋ˥lo˩", keep_tone=True, tbu=True)
    assert [(n["phone"], n["kind"], n["tone"]) for n in r["nuclei"]] == [("ŋ", "nasal_tone", "˥"), ("o", "vowel", "˩")]
    r = word_nuclei("ŋ˥lo˩", keep_tone=True)                     # without tbu: only the vowel
    assert [n["phone"] for n in r["nuclei"]] == ["o"]
    assert [n["kind"] for n in word_nuclei("vl̩k").get("nuclei")] == ["syllabic"]
    with pytest.raises(ValueError):
        word_nuclei("ŋ˥", tbu=True)


def test_coda_nasal_after_a_toned_vowel_is_not_a_tbu():
    # rule table: án -> ä˥ŋ; the tone belongs to ä, ŋ is a coda without its own tone letter
    r = word_nuclei("ä˥ŋ", keep_tone=True, tbu=True)
    assert [(n["phone"], n["tone"]) for n in r["nuclei"]] == [("ä", "˥")]


@pytest.mark.parametrize("w,primary,phones", [
    ("d͡ʒokatˈorɪ", 2, None),          # stressed o is penultimate: the old miner said final (ɪ dropped)
    ("kˈaza", 0, None), ("ˈka.za", 0, ["k", "a", "z", "a"]),   # mark before the vowel / before the onset
    ("ˈaltrʊ", 0, None), ("t͡ʃitːˈa", 1, None), ("partˈiːre", 1, None),
])
def test_primary_stress_ordinal_and_position(w, primary, phones):
    r = word_nuclei(w)
    assert r["primary"] == primary
    assert r["phones"] == segment(w)
    if phones:
        assert r["phones"] == phones
    n = r["nuclei"]
    assert [x["from_end"] for x in n] == list(range(len(n) - 1, -1, -1))


def test_giocatori_positions():
    n = word_nuclei("d͡ʒokatˈorɪ")["nuclei"]
    assert [x["phone"] for x in n] == ["o", "a", "o", "ɪ"]
    st = [x for x in n if x["stress"] == "primary"]
    assert len(st) == 1 and st[0]["from_end"] == 1 and st[0]["ordinal"] == 2


def test_secondary_primary_dangling_and_double_marks():
    r = word_nuclei("ˌintern̪ˈatsjonale")
    assert r["n_secondary"] == 1 and r["n_primary"] == 1 and r["primary"] == 2
    assert r["nuclei"][0]["stress"] == "secondary"
    assert word_nuclei("kaˈ")["dangling_stress"] and word_nuclei("kaˈ")["primary"] is None
    two = word_nuclei("ˈkaˈza")
    assert two["n_primary"] == 2 and two["primary"] is None
    assert word_nuclei("ˌˈka")["nuclei"][0]["stress"] == "primary"


def test_nfc_nfd_words_give_identical_nuclei():
    for w in ["ohũ", "ɔ̃˩", "ˈkãw̃", "ä˥wɔ̃", "mˈɛ̃ː"]:
        a, b = word_nuclei(NFC(w), keep_tone=True), word_nuclei(NFD(w), keep_tone=True)
        assert [(n["phone"], n["ordinal"]) for n in a["nuclei"]] == [(n["phone"], n["ordinal"]) for n in b["nuclei"]]
    assert [n["phone"] for n in word_nuclei("ohũ")["nuclei"]] == ["o", "ũ"]


def test_tone_letters_attach_to_their_vowel():
    r = word_nuclei("di˩i˥di˩", keep_tone=True)
    assert [(n["phone"], n["tone"]) for n in r["nuclei"]] == [("i", "˩"), ("i", "˥"), ("i", "˩")]
    assert word_nuclei("di˩i˥di˩")["phones"] == segment("di˩i˥di˩")     # tone dropped without keep_tone


def test_phones_always_equal_segment_including_merges():
    words = ["nˈotte", "aˈa", "kːˈa", "ʃtˈaːt", "r̝ˈiːkaːm", "waɗanda", "bukʼataɾ", "t͡sakijaɾ", "ˈɡra.tis",
             "k͡peɾɾj", "ä˩wɔ̃", "lä˥ti", "ŋi˥lo˩"]
    for w in words:
        for kt in (False, True):
            assert word_nuclei(w, keep_tone=kt)["phones"] == segment(w, keep_tone=kt)
    # identical vowels across a stress mark merge into one long vowel, which keeps the stress
    r = word_nuclei("aˈa")
    assert r["phones"] == ["aː"] and r["nuclei"][0]["stress"] == "primary"


def test_hausa_and_czech_contexts():
    ph = segment("waɗanda")
    assert [ph[i] for i in vowel_indices(ph)] == ["a", "a", "a"]
    assert next_vowel_context(["r̝", "iː"], 0) == "i"
    assert next_vowel_context(["r", "ĩ"], 0) == "i"
    assert next_vowel_context(["r̝", "k"], 0) == "C#" and next_vowel_context(["r̝"], 0) == "C#"
    assert [n["phone"] for n in word_nuclei("daidai")["nuclei"]] == ["a", "i", "a", "i"]
