from stit import continuation as C

REF = list("sopatikelunaferidomu")


def cls(hyp, **kw):
    return C.classify(REF, hyp, **kw)["class"]


def test_complete_and_silence():
    assert cls(list(REF), duration_s=3.0, speech_end_s=2.9) == "COMPLETE"
    assert cls(list(REF), duration_s=6.0, speech_end_s=2.9) == "COMPLETE_PLUS_SILENCE"
    r = C.classify(REF, list(REF))
    assert r["class"] == "COMPLETE" and "not measured" in r["reason"]


def test_recogniser_noise_after_the_end_is_not_a_continuation():
    assert cls(list(REF) + ["h", "ə"], duration_s=3.0, speech_end_s=2.95) == "COMPLETE"


def test_repeated_vowel():
    r = C.classify(REF, list(REF) + ["u", "u", "u", "ə", "u", "u"], duration_s=9.0, speech_end_s=8.9)
    assert r["class"] == "REPEATED_VOWEL" and r["tail_phones"] == 6


def test_repeated_speech():
    r = C.classify(REF, list(REF) + list("kelunaferi"))
    assert r["class"] == "REPEATED_SPEECH" and r["tail_repeat_error"] == 0.0
    assert cls(list(REF) + list("kelonaferi")) == "REPEATED_SPEECH"          # one substitution in ten


def test_extra_content():
    assert cls(list(REF) + list("ʃtrvzgbnʒx")) == "EXTRA_CONTENT"


def test_incomplete_content_wins_over_what_follows():
    assert cls(REF[:12]) == "INCOMPLETE_CONTENT"
    assert cls(REF[:12] + ["a", "a", "a", "a"]) == "INCOMPLETE_CONTENT"


def test_abstentions():
    assert cls(None) == "ABSTAINED"
    assert C.classify([], ["a"])["class"] == "ABSTAINED"
    far = C.classify(REF, list("ʃʒxɣʁħʕβθð") * 2)
    assert far["class"] in ("ABSTAINED", "INCOMPLETE_CONTENT")


def test_content_end_prefers_the_shortest_best_prefix_and_reports_the_tail_time():
    hyp = list(REF) + ["s", "o", "p", "a"]
    j, dist, deleted = C.content_end(REF, hyp)
    assert (j, dist, deleted) == (len(REF), 0, [])
    times = [[i * 0.1, i * 0.1 + 0.1] for i in range(len(hyp))]
    assert C.classify(REF, hyp, times=times)["tail_start_s"] == times[len(REF)][0]


def test_summarise():
    rows = [{"class": "COMPLETE", "g": "a"}, {"class": "COMPLETE", "g": "a"}, {"class": "EXTRA_CONTENT", "g": "b"}]
    assert C.summarise(rows, by=("g",)) == {"a": {"COMPLETE": 2}, "b": {"EXTRA_CONTENT": 1}}
