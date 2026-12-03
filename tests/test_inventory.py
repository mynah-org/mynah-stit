"""stit.inventory: synthetic positive controls for every finding type, plus the no-rewrite guarantee."""
import copy
import json

from stit import inventory as I
from stit.cli import main

REF = {"xx": {"phonemes": ["a", "i", "u", "s", "h", "ʃ", "t", "k", "kʼ", "sʼ", "ǁ", "r", "ɓ", "d"],
              "tones": ["˥", "˩"], "unwritten": ["tone"], "allophones": {"ɾ": "r"},
              "notation": {"ɽ": ["r", "a cited notation"]}, "dialectal": ["ɓ"], "complete": True,
              "source": {"kind": "curated", "cite": "synthetic"}},
       "yy": {"phonemes": ["a", "i", "ǁ", "k"], "source": {"kind": "curated"}}}
ORTH = {"xx": {"rules": [{"g": "sh", "expect": ["ʃ"], "cite": "orthography A"},
                         {"g": "ts", "expect": ["sʼ"], "cite": "orthography B"},
                         {"g": "x", "expect": ["ǁ"], "cite": "orthography C"},
                         {"g": "ƙ", "expect": ["kʼ"], "cite": "orthography D"},
                         {"g": "d", "expect": ["d"]}]},
        "yy": {"rules": [{"g": "x", "expect": ["ǁ"], "cite": "orthography C"}]}}


def rows():
    out = []
    for i in range(30):                                  # sh copied through, ts -> t͡s, x -> ǂ, ƙ fine
        out.append({"lang": "xx", "key": f"x{i}", "spelling": "Shi tsaya xaxa ƙasa.",
                    "ipa": "shi t͡saja ǂaǂa kʼasa", "weight": [1.0, 0.5, 0.5, 0.0]})
    for i in range(25):                                  # d: hit word-initially, miss finally (context-dependent)
        out.append({"lang": "xx", "key": f"d{i}", "spelling": "da ad", "ipa": "da at"})
        out.append({"lang": "xx", "key": f"e{i}", "spelling": "da", "ipa": "da"})
    out.append({"lang": "xx", "key": "stray", "spelling": "", "ipa": "a¨ ɾa ɽa ũ"})
    for i in range(25):
        out.append({"lang": "yy", "key": f"y{i}", "spelling": "xaxa", "ipa": "ǁaǁa"})
    return out


def test_keys_and_realisation():
    assert I.coarse_key("t̪") == "t" and I.coarse_key("r̝") == "r̝" and I.strict_key("t͡s") == "ts"
    assert I.strict_key("g") == "ɡ"
    assert I.realisation("tsaya", "t͡saja", 0, 2) == "t͡s"
    assert I.realisation("shi", "shi", 0, 2) == "sh"
    assert I.realisation("xaxa", "ǂaǂa", 2, 3) == "ǂ"
    assert I.realisation("ƙasa", "kʼasa", 0, 1) == "kʼ"
    assert I.realisation("ropo", "ɾok͡po", 2, 3) == "k͡p"                 # never cuts a tie-barred phone
    assert I.realisation("конец", "kʌnʲˈet͡s", 4, 5) == "t͡s"
    assert I.realisation("põtru", "pˈɵtːru", 1, 2) == "ɵ"                 # stress marks dropped
    assert I.match_graphemes("ngxa", ["x", "gx", "ngx"]) == [(0, 3, "ngx")]
    assert I.spelling_words("Ire-iren, ruwa.") == ["ireiren", "ruwa"]
    assert I.spelling_words("’yan 'kasa' su’") == ["'yan", "kasa", "su"]
    assert I.spelling_words("Ọ́mọ náà lọ̀.") == ["ọ́mọ", "náà", "lọ̀"]
    # Indic vowel signs and the virama are combining marks outside the Latin blocks: they stay in the word
    assert I.spelling_words("கற்றல் பள்ளி, மழை.") == ["கற்றல்", "பள்ளி", "மழை"]
    assert I.spelling_words("नमस्ते दुनिया") == ["नमस्ते", "दुनिया"]


def _by(rep, check, lang=None):
    return [f for f in rep["findings"]
            if f["check"] == f"inventory.{check}" and (lang is None or f.get("group") == lang)]


def test_positive_controls():
    rep = I.audit(rows(), REF, ORTH)
    assert rep["verdict"] == "INFO" and all(f["level"] == "INFO" for f in rep["findings"])
    pt = _by(rep, "pass_through", "xx")
    assert len(pt) == 1 and "'sh'" in pt[0]["message"] and pt[0]["triage"] == "INVESTIGATE"
    assert pt[0]["category"] == "annotation_defect_candidate" and pt[0]["category_basis"] == "HYPOTHESIS"
    sub = {f["message"].split("'")[1]: f for f in _by(rep, "substitution", "xx")}
    assert set(sub) == {"ts", "x"} and "t͡s" in sub["ts"]["message"] and "ǂ" in sub["x"]["message"]
    r = rep["languages"]["xx"]["orthography"]["rules"]
    assert r["sh"]["tokens"] == 30 and r["sh"]["hits"] == 0 and r["sh"]["miss_utts"] == 30
    assert r["sh"]["exposure"] == 30.0 and r["ts"]["miss_exposure"] == 15.0
    assert r["ƙ"]["hits"] == 30
    ctx = _by(rep, "context_dependent", "xx")
    assert len(ctx) == 1 and "'d'" in ctx[0]["message"]
    absent = {f["message"].split()[3]: f for f in _by(rep, "expected_absent", "xx")}
    assert absent["ʃ"]["category"] == "annotation_defect_candidate"
    assert absent["sʼ"]["category"] == "annotation_defect_candidate"
    assert absent["ɓ"]["category"] == "dialect_variation" and absent["ɓ"]["triage"] == "INFO"
    assert "r" not in absent                                   # written with the declared notation ɽ
    tone = _by(rep, "expected_absent_tone", "xx")
    assert tone and tone[0]["category"] == "unwritten_in_spelling"
    unexp = {f["message"].split()[3]: f for f in _by(rep, "unexpected", "xx")}
    assert unexp["t͡s"]["triage"] == "INVESTIGATE" and unexp["ǂ"]["affected"]["occ"] == 60
    assert unexp["ũ"]["category"] == "rare"
    assert _by(rep, "allophone_written", "xx") and _by(rep, "notation", "xx")[0]["category_basis"] == "cited"
    assert _by(rep, "spacing_lookalike", "xx")
    assert any("U+0303" in f["message"] for f in _by(rep, "unsupported_mark", "xx"))
    div = _by(rep, "cross_language_divergence")
    assert len(div) == 1 and div[0]["value"] == {"xx": "ǂ", "yy": "ǁ"}


def test_many_to_one_and_cited_category():
    orth = {"zz": {"rules": [{"g": "c", "expect": ["t͡ʃ"]}, {"g": "ch", "expect": ["ʃ"], "category": "convention",
                                                              "cite": "a reference"}]}}
    rs = [{"lang": "zz", "key": f"z{i}", "spelling": "ca cha", "ipa": "ka ka"} for i in range(25)]
    rep = I.audit(rs, None, orth)
    m = _by(rep, "many_to_one", "zz")
    assert len(m) == 1 and set(m[0]["value"]) == {"c", "ch"}
    sub = {f["message"].split("'")[1]: f for f in _by(rep, "substitution", "zz")}
    assert sub["ch"]["category"] == "convention" and sub["ch"]["category_basis"] == "cited"
    assert sub["c"]["category_basis"] == "HYPOTHESIS"


def test_tokenizer_facts():
    tm = {"phone_pieces": {"a": ["a"], "ǁ": ["ǁ"], "ǂ": ["<0xC7>", "<0x82>"], "t͡s": ["t͡s"], "ts": ["t͡s"]},
          "trained": {"a": 10, "t͡s": 3, "<0xC7>": 1, "<0x82>": 1}, "lang_pieces": {"yy": {"ǁ": 50, "a": 50}}}
    rs = rows() + [{"lang": "xx", "key": "ts", "ipa": "ts"}]
    rep = I.audit(rs, REF, ORTH, tokmap=tm)
    assert _by(rep, "byte_fallback", "xx") and _by(rep, "untrained_piece", "yy")
    col = _by(rep, "tokenizer_collision", "xx")
    assert col == [] or all("t͡s" in f["message"] for f in col)  # same strict key: not a collision
    assert rep["languages"]["yy"]["tokenizer"]["untrained_share"] == 0.5


def test_tokenizer_collision_between_distinct_phones():
    tm = {"phone_pieces": {"a": ["a"], "ã": ["a"]}, "trained": {"a": 1}}
    rep = I.audit([{"lang": "q", "key": "1", "ipa": "a ã"}], None, None, tokmap=tm)
    assert len(_by(rep, "tokenizer_collision", "q")) == 1


def test_never_rewrites_inputs():
    rs = rows()
    before = copy.deepcopy(rs)
    I.audit(rs, REF, ORTH)
    assert rs == before


def test_phoible_importer(tmp_path):
    p = tmp_path / "inv.csv"
    p.write_text('"InventoryID","Glottocode","ISO6393","LanguageName","SpecificDialect","GlyphID","Phoneme",'
                 '"Allophones","Marginal","SegmentClass","Source"\n'
                 '1,"g","hau","H",NA,"x","ɓ","ɓ",FALSE,"consonant","s1"\n'
                 '1,"g","hau","H",NA,"x","r","r ɾ",FALSE,"consonant","s1"\n'
                 '1,"g","hau","H",NA,"x","˥","˥",NA,"tone","s1"\n'
                 '2,"g","hau","H",NA,"x","r","r",FALSE,"consonant","s2"\n'
                 '2,"g","hau","H",NA,"x","pʼ","pʼ",TRUE,"consonant","s2"\n'
                 '3,"g","eng","E",NA,"x","θ","θ",FALSE,"consonant","s3"\n', encoding="utf-8")
    ref = I.load_phoible(str(p), {"ha": "hau"})
    assert set(ref) == {"ha"} and ref["ha"]["inventories"] == 2
    assert ref["ha"]["phonemes"] == {"ɓ": 0.5, "r": 1.0, "pʼ": 0.5} and ref["ha"]["tones"] == {"˥": 0.5}
    assert ref["ha"]["allophones"] == {"ɾ": "r"} and ref["ha"]["marginal"] == ["pʼ"]
    assert len(ref["ha"]["source"]["sha256"]) == 64
    rep = I.audit([{"lang": "ha", "key": "1", "ipa": "ɾa"}], ref, None)
    assert _by(rep, "allophone_written", "ha")
    ab = {f["message"].split()[3]: f for f in _by(rep, "expected_absent", "ha")}
    assert ab["ɓ"]["category"] == "unknown" and ab["ɓ"]["triage"] == "INVESTIGATE"   # support 0.5 is not < 0.5
    assert ab["r"]["category"] == "convention" and ab["r"]["triage"] == "INFO"       # written as allophone ɾ


def test_cli(tmp_path, capsys):
    man = tmp_path / "m.jsonl"
    man.write_text("\n".join(json.dumps({"path": f"data/xx/a{i}.wav", "duration": 1.0, "lang": "xx",
                                         "transcript": r["ipa"], "transcript_orig": r["spelling"]})
                             for i, r in enumerate(rows()) if r["lang"] == "xx") + "\n", encoding="utf-8")
    (tmp_path / "ref.json").write_text(json.dumps(REF), encoding="utf-8")
    (tmp_path / "orth.json").write_text(json.dumps(ORTH), encoding="utf-8")
    out = tmp_path / "rep.json"
    rc = main(["inventory", str(man), "--reference", str(tmp_path / "ref.json"), "--orthography",
               str(tmp_path / "orth.json"), "--out", str(out), "--quiet"])
    assert rc == 0
    rep = json.loads(out.read_text())
    assert rep["kind"] == "inventory" and _by(rep, "pass_through", "xx")


def test_mark_equiv_and_unwritten_length():
    ref = {"q": {"phonemes": ["b̤", "a", "t", "tː"], "mark_equiv": {"ʱ": "\u0324"}, "unwritten": ["length"]}}
    rep = I.audit([{"lang": "q", "key": "1", "ipa": "bʱata"}], ref, None)
    assert rep["languages"]["q"]["reference"]["unexpected"] == []
    ab = {f["message"].split()[3]: f for f in _by(rep, "expected_absent", "q")}
    assert ab["tː"]["category"] == "unwritten_in_spelling"
