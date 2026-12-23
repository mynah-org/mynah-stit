from stit import independence as I
from stit.phonetics import FEATURES, PLAIN, align, calibrate, feature_counts, segment

XLSR = {"name": "facebook/wav2vec2-xlsr-53-espeak-cv-ft", "weights_sha256": "a" * 64,
        "derived_from": ["facebook/wav2vec2-large-xlsr-53"]}
TEACHER = {"name": "wav2vec2-xlsr-53-espeak-cv-ft", "weights_sha256": "a" * 64}
ZIPA = {"name": "anyspeech/zipa-small-crctc-500k", "weights_sha256": "b" * 64, "derived_from": []}


def test_same_weights_are_circular_whatever_the_names_say():
    assert I.relation(XLSR, TEACHER)[0] == I.CIRCULAR
    renamed = {**TEACHER, "name": "teacher-layer-12"}
    assert I.relation(XLSR, renamed)[0] == I.CIRCULAR


def test_same_name_without_a_hash_is_circular_and_different_hashes_are_not():
    assert I.relation({"name": "m"}, {"name": "org/M"})[0] == I.CIRCULAR
    assert I.relation({"name": "m", "weights_sha256": "1" * 64}, {"name": "m",
        "weights_sha256": "2" * 64})[0] != I.CIRCULAR


def test_shared_ancestor_is_related():
    other = {"name": "xlsr-finetune-b", "weights_sha256": "c" * 64, "derived_from": ["wav2vec2-large-xlsr-53"]}
    rel, why = I.relation(XLSR, other)
    assert rel == I.RELATED and "xlsr-53" in why
    base = {"name": "facebook/wav2vec2-large-xlsr-53", "weights_sha256": "d" * 64, "derived_from": []}
    assert I.relation(XLSR, base)[0] == I.RELATED


def test_undeclared_lineage_is_unknown_never_independent():
    assert I.relation(ZIPA, {"name": "some-teacher", "weights_sha256": "e" * 64})[0] == I.UNKNOWN
    assert I.relation(ZIPA, {"name": "some-teacher", "weights_sha256": "e" * 64,
        "derived_from": []})[0] == I.INDEPENDENT


def test_check_takes_the_worst_relation_and_none_is_not_an_empty_list():
    r = I.check(XLSR, [{"name": "t2", "weights_sha256": "f" * 64, "derived_from": []}, TEACHER])
    assert r["relation"] == I.CIRCULAR and not I.usable(r)
    assert I.check(XLSR, [])["relation"] == I.INDEPENDENT
    assert I.check(XLSR, None)["relation"] == I.UNKNOWN


def test_findings_block_only_the_circular_system():
    f = {x["group"]: x for x in I.findings(XLSR, {"ssl_aligned": [TEACHER], "plain": [], "undeclared": None})}
    assert f["ssl_aligned"]["level"] == "NOT_MEASURED" and f["ssl_aligned"]["check"] == "independence.circular"
    assert f["plain"]["level"] == "INFO"
    assert f["undeclared"]["level"] == "WARNING"
    assert I.split_evaluators([XLSR, ZIPA], [TEACHER])[I.CIRCULAR] == ["wav2vec2-xlsr-53-espeak-cv-ft"]


def test_quantity_is_split_by_segment_class_and_length_is_unchanged():
    assert FEATURES["length"]("aː") and FEATURES["length"]("tː")
    assert FEATURES["vowel_length"]("aː") and not FEATURES["vowel_length"]("tː")
    assert FEATURES["geminate"]("tː") and not FEATURES["geminate"]("aː")
    pairs = align(segment("atta ata"), segment("ata ata"))      # tt -> tː by the segmenter
    c = feature_counts(pairs, "geminate")
    assert c["marked"] == 1 and c["kept"] == 0 and c["plain"] == 1 and c["added"] == 0


def test_secondary_articulation_and_phonation_predicates():
    assert FEATURES["labialized"]("kʷ") and PLAIN["labialized"]("k") and not PLAIN["labialized"]("a")
    assert FEATURES["palatalized"]("tʲ") and FEATURES["pharyngealized"]("sˤ") and FEATURES["velarized"]("ɫ")
    assert FEATURES["breathy"]("a̤") and FEATURES["creaky"]("a̰") and PLAIN["creaky"]("a")
    assert FEATURES["rhotic"]("r") and FEATURES["rhotic"]("ɾ") and PLAIN["rhotic"]("l") and not FEATURES["rhotic"]("ʁ")


def test_new_cells_follow_the_same_real_speech_rule():
    rows = [{"lang": "x", "ref": "akʷa aka", "hyp": ["a", "kʷ", "a", "a", "k", "a"]}] * 40
    cells = calibrate(rows, features=["labialized"], min_marked=30)["cells"]
    assert cells["x|labialized"]["status"] == "USABLE"
    lost = [{"lang": "x", "ref": "akʷa aka", "hyp": ["a", "k", "a", "a", "k", "a"]}] * 40
    one_sided = [{"lang": "x", "ref": "akʷa", "hyp": ["a", "kʷ", "a"]}] * 40      # no plain member: not two-sided
    assert calibrate(one_sided, features=["labialized"],
        min_marked=30)["cells"]["x|labialized"]["status"] == "UNRELIABLE"
    assert calibrate(lost, features=["labialized"], min_marked=30)["cells"]["x|labialized"]["status"] == "UNRELIABLE"
