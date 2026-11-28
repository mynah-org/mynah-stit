"""Owner engineering tolerances: frozen profile, non-blocking priority warnings, no verdict from uncalibrated rows."""
import pytest

from stit import gross, tolerance, verdict

ALLOWED = {"PRIORITY_WARNING", "INVESTIGATE", "NOT_CALIBRATED", "NOT_MEASURED"}


def _lang(lang, n, cand, base=lambda u: 0.05, per=2, cand_eval=None):
    c, b = [], []
    for u in range(n):
        for s in range(per):
            k = f"{lang}{u}s{s}"
            ev = cand_eval(u) if cand_eval else "measured"
            c.append({"item": k, "lang": lang, "unit": f"{lang}{u}", "cer": None if ev != "measured" else cand(u),
                      "wer": None, "audio": "ok", "evaluator": ev})
            b.append({"item": k, "lang": lang, "unit": f"{lang}{u}", "cer": base(u), "wer": base(u), "audio": "ok",
                      "evaluator": "measured"})
    return c, b


def _world(spec, n=24):
    c, b = [], []
    for lang, f in spec.items():
        cc, bb = _lang(lang, n, f)
        c += cc
        b += bb
    return c, b


def _jit(delta, amp=0.002):
    return lambda u: 0.05 + delta + (amp if u % 2 else -amp)


def _check(sc):
    assert sc["status"] in ALLOWED
    assert all(r["status"] in ALLOWED for r in sc["languages"].values())
    for r in list(sc["languages"].values()):
        for row in (r["cer"], r["gross_rate"]):
            assert row["interval_status"] == "NOT_CALIBRATED" and row["would_be"] not in ("PASS", "FAIL")
    return sc


def test_profile_is_frozen_labelled_and_names_the_frozen_gross_definition():
    assert tolerance.profile_sha256() == tolerance.PROFILE_SHA256       # a change is a new version
    p = tolerance.PROFILE
    assert p["status"] == "engineering_tolerance, not calibrated" and p["version"] == 1
    assert p["tolerances"]["cer"] == dict(p["tolerances"]["cer"], macro=0.01, language=0.03)
    assert p["tolerances"]["gross_rate"] == dict(p["tolerances"]["gross_rate"], macro=0.01, language=0.03)
    assert p["warning_multiple"] == 2.0
    assert any("E1" in x for x in p["is_not"]) and any("acoustic" in x for x in p["is_not"])
    assert gross.definition_sha256() == gross.DEFINITION_SHA256 == p["gross_definition_sha256"]


def test_a_small_tight_change_is_pass_evidence_but_never_a_pass():
    sc = _check(tolerance.screen(*_world({"en": _jit(0.0), "it": _jit(0.0)}), not_established={}))
    r = sc["languages"]["en"]
    assert r["status"] == "NOT_CALIBRATED" and r["cer"]["would_be"] == "PASS-evidence"
    assert sc["status"] == "NOT_CALIBRATED" and sc["macro"]["cer"]["would_be"] == "PASS-evidence"
    assert sc["priority_warnings"] == [] and sc["not_established"] == []


def test_fail_evidence_below_the_warning_level_is_investigate_not_fail():
    sc = _check(tolerance.screen(*_world({"en": _jit(0.045), "it": _jit(0.0)}), not_established={}))
    r = sc["languages"]["en"]
    assert r["cer"]["would_be"] == "FAIL-evidence" and not r["cer"]["priority_warning"]
    assert r["status"] == "INVESTIGATE" and "not confirmed" in r["reason"]
    assert sc["status"] == "PRIORITY_WARNING"          # macro .0225 > 2 x .01: the macro warning outranks it
    assert sc["priority_warnings"] == ["macro"]


def test_cer_above_twice_the_tolerance_is_a_priority_warning():
    sc = _check(tolerance.screen(*_world({"sw": _jit(0.07, 0.05), "yo": _jit(0.0)}), not_established={}))
    r = sc["languages"]["sw"]
    assert r["status"] == "PRIORITY_WARNING" and r["cer"]["priority_warning"] and r["cer"]["warn_above"] == 0.06
    assert "sw" in sc["priority_warnings"] and sc["status"] == "PRIORITY_WARNING"


def test_gross_rate_above_twice_its_tolerance_warns_even_with_a_small_cer_change():
    c, b = _lang("am", 24, lambda u: 0.5 if u < 4 else 0.45, base=lambda u: 0.45)
    sc = _check(tolerance.screen(c, b, not_established={}))
    r = sc["languages"]["am"]
    assert r["cer"]["change"] == pytest.approx(4 / 24 * 0.05, abs=1e-6) and not r["cer"]["priority_warning"]
    assert r["gross_rate"]["change"] == pytest.approx(4 / 24, abs=1e-6) and r["gross_rate"]["priority_warning"]
    assert r["gross_rate"]["rate_candidate"] == pytest.approx(4 / 24, abs=1e-4)
    assert r["status"] == "PRIORITY_WARNING" and r["gross_rate"]["sign_test"]["units_worse"] == 4


def test_gross_failures_stay_in_the_cer_denominator():
    c, b = _lang("en", 24, lambda u: 0.9 if u == 0 else 0.05)
    sc = tolerance.screen(c, b, not_established={})
    assert sc["languages"]["en"]["cer"]["change"] == pytest.approx(0.85 / 24, abs=1e-6)


def test_macro_warning_fires_when_every_language_moves_a_little():
    sc = _check(tolerance.screen(*_world({lg: _jit(0.025) for lg in ("en", "it", "fr")}), not_established={}))
    assert all(r["status"] == "NOT_CALIBRATED" for r in sc["languages"].values())
    assert sc["macro"]["cer"]["priority_warning"] and sc["status"] == "PRIORITY_WARNING"
    assert sc["priority_warnings"] == ["macro"]


def test_macro_fail_evidence_without_a_warning_is_investigate():
    sc = _check(tolerance.screen(*_world({lg: _jit(0.015) for lg in ("en", "it", "fr")}), not_established={}))
    m = sc["macro"]["cer"]
    assert m["would_be"] == "FAIL-evidence" and not m["priority_warning"] and m["interval_status"] == "NOT_CALIBRATED"
    assert sc["status"] == "INVESTIGATE"


def test_hindi_kinyarwanda_amharic_and_short_rows_are_not_established():
    w = {lg: _jit(0.0) for lg in ("hi", "rw", "am", "sw")}
    sc = _check(tolerance.screen(*_world(w)))
    assert sc["not_established"] == ["am", "hi", "rw"]
    assert "power" in sc["languages"]["rw"]["not_established"] or "+.10" in sc["languages"]["rw"]["not_established"]
    c, b = _lang("en", 12, _jit(0.0))
    r = tolerance.screen(c, b, not_established={})["languages"]["en"]
    assert not r["established"] and "12 sentences < 20" in r["not_established"]
    assert r["status"] == "NOT_CALIBRATED"                      # still reported, and still able to warn
    c, b = _lang("hi", 12, _jit(0.08, 0.01))
    assert tolerance.screen(c, b)["languages"]["hi"]["status"] == "PRIORITY_WARNING"


def test_no_paired_measurement_is_not_measured():
    c, b = _lang("en", 24, _jit(0.0), cand_eval=lambda u: "abstained")
    sc = tolerance.screen(c, b, not_established={})
    assert sc["languages"]["en"]["status"] == "NOT_MEASURED" and sc["status"] == "NOT_MEASURED"


def test_unequal_abstention_keeps_macro_pass_evidence_inconclusive():
    c, b = _lang("en", 24, _jit(0.0), cand_eval=lambda u: "abstained" if u < 4 else "measured")
    c2, b2 = _lang("it", 24, _jit(0.0))
    sc = tolerance.screen(c + c2, b + b2, not_established={})
    assert sc["macro"]["cer"]["would_be"] == "INCONCLUSIVE" and "abstention" in sc["macro"]["cer"]["reason"]


def test_t_floor_uses_the_training_variability_floor_only_where_given():
    w = _world({"en": _jit(0.0), "it": _jit(0.0)})
    plain = tolerance.screen(*w, not_established={})
    fl = tolerance.screen(*w, method="t_floor", sd_floor={"en": 0.2}, not_established={})
    assert fl["languages"]["en"]["interval_method"] == "t_floor" and fl["languages"]["it"]["interval_method"] == "t"
    pw, fw = (x["languages"]["en"]["cer"]["interval95"] for x in (plain, fl))
    assert fw[1] - fw[0] > pw[1] - pw[0]
    assert fl["macro"]["cer"]["interval95"][1] > plain["macro"]["cer"]["interval95"][1]
    # the floor is a CER sd: the gross-rate rows keep the plain interval
    assert fl["languages"]["en"]["gross_rate"]["interval95"] == plain["languages"]["en"]["gross_rate"]["interval95"]
    assert fl["macro"]["gross_rate"]["interval95"] == plain["macro"]["gross_rate"]["interval95"]
    assert fl["languages"]["en"]["gross_interval_method"] == "t"


def test_a_profile_for_another_gross_definition_is_refused():
    bad = dict(tolerance.PROFILE, gross_definition_sha256="0" * 64)
    with pytest.raises(ValueError, match="another gross_content_failure"):
        tolerance.screen(*_world({"en": _jit(0.0)}), profile=bad)


def test_not_calibrated_level_neither_passes_nor_blocks():
    assert verdict.EXIT_CODES["NOT_CALIBRATED"] == 0
    assert verdict.overall([{"level": "PASS"}, {"level": "NOT_CALIBRATED"}]) == "NOT_CALIBRATED"
    assert verdict.overall([{"level": "NOT_CALIBRATED"}, {"level": "WARNING"}]) == "WARNING"
    assert verdict.overall([{"level": "NOT_CALIBRATED"}, {"level": "FAIL"}]) == "FAIL"


def test_suite_keeps_measurement_defects_blocking():
    from stit import observation, suite
    ev = {"name": "asr_cer", "version": "1", "weights_sha256": None, "config_sha256": None}
    ev2 = dict(ev, version="2")
    att, cand, base = {}, [], []
    for u in range(24):
        k = f"en/{u}"
        att[k] = {"lang": "en", "unit": f"t{u}"}
        for m in ("cer", "wer"):
            cand.append(observation.make(k, "cand", ev, m, 0.05, lang="en"))
            base.append(observation.make(k, "base", ev2, m, 0.05, lang="en"))
    t = {"id": "content", "kind": "content", "evaluator": "asr_cer"}
    rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, cand, base, att, None, "cand", "base")
    assert rep["verdict"] == "NOT_MEASURED" and any("differs" in (r.get("reason") or "") for r in rep["rows"])


# ---------------------------------------------------------------- candidate profile v2 (net clustered gross count)
def _gross_lang(lang, n, worse_units, per=2, better_units=(), items_hit=None):
    """n sentences x per items; candidate items of ``worse_units`` gross, of ``better_units`` the baseline's.
    ``items_hit``: how many items of a worse unit are gross (default all). CER .55: gross, small CER change."""
    c, b = [], []
    for u in range(n):
        for s in range(per):
            k = f"{lang}{u}s{s}"
            hit = u in worse_units and s < (per if items_hit is None else items_hit)
            cv = 0.55 if hit else 0.05
            bv = 0.55 if u in better_units else 0.05
            c.append({"item": k, "lang": lang, "unit": f"{lang}{u}", "cer": cv, "wer": cv, "audio": "ok",
                      "evaluator": "measured"})
            b.append({"item": k, "lang": lang, "unit": f"{lang}{u}", "cer": bv, "wer": bv, "audio": "ok",
                      "evaluator": "measured"})
    return c, b


def test_v2_is_a_separate_frozen_candidate_and_v1_stays_the_default():
    p2 = tolerance.PROFILE_V2
    assert tolerance.profile_sha256(p2) == tolerance.PROFILE_V2_SHA256 != tolerance.PROFILE_SHA256
    assert tolerance.profile_sha256() == tolerance.PROFILE_SHA256          # v1 untouched
    # literal pins: v1 never changed; v2 re-pinned in 0.1.0 (source text only, was bc696767...dddb6)
    assert tolerance.PROFILE_SHA256 == "f1b34f4986048968d0090227995558e5d9b0fd2ae736d204f8f5a740ba7fd42e"
    assert tolerance.PROFILE_V2_SHA256 == "d58c0e424e56e6614c6079c5e70cd665f21b1e175caa7b45e134c108cb19be0d"
    assert p2["version"] == 2 and "not the default" in p2["status"] and "not calibrated" in p2["status"]
    assert p2["tolerances"] == tolerance.PROFILE["tolerances"] and p2["warning_multiple"] == 2.0
    assert p2["gross_warning"]["min_net_clustered"] == 3
    assert p2["gross_definition_sha256"] == gross.DEFINITION_SHA256 == gross.definition_sha256()
    c, b = _gross_lang("am", 24, {0, 1})
    assert tolerance.screen(c, b, not_established={})["profile"] == "content_engineering_tolerance/1"
    assert tolerance.get_profile("content_engineering_tolerance/2") is p2
    assert tolerance.get_profile(("content_engineering_tolerance", 1)) is tolerance.PROFILE
    with pytest.raises(ValueError, match="unknown tolerance profile"):
        tolerance.get_profile("content_engineering_tolerance/3")


def test_gross_net_counts_raw_items_and_text_clusters():
    c, b = _gross_lang("en", 12, {0, 1, 2}, per=4, better_units={5})
    n = tolerance.gross_net(c, b)
    assert (n["items_candidate"], n["items_baseline"], n["net_items"]) == (12, 4, 8)
    assert (n["clusters_worse"], n["clusters_better"], n["net_clustered"], n["cluster_key"]) == (3, 1, 2, "unit")
    # one sentence gross in all four items: four raw items, one cluster
    c, b = _gross_lang("en", 12, {0}, per=4)
    assert tolerance.gross_net(c, b)["net_items"] == 4 and tolerance.gross_net(c, b)["net_clustered"] == 1
    # abstained items leave the count; a text_cluster on every row overrides the unit
    c[0]["evaluator"], c[0]["cer"] = "abstained", None
    assert tolerance.gross_net(c, b)["net_items"] == 3
    c, b = _gross_lang("en", 12, {0, 1, 2}, per=1)
    for r in c + b:
        r["text_cluster"] = "src0" if r["unit"] in ("en0", "en1", "en2") else r["unit"]
    n = tolerance.gross_net(c, b)
    assert n["net_clustered"] == 1 and n["cluster_key"] == "text_cluster"


def test_v2_suppresses_a_two_sentence_gross_warning_but_keeps_every_raw_difference():
    c, b = _gross_lang("am", 24, {0, 1})                      # 2 net sentences: +.083 > .06
    v1 = _check(tolerance.screen(c, b, not_established={}))
    v2 = _check(tolerance.screen(c, b, profile=tolerance.PROFILE_V2, not_established={}))
    g1, g2 = v1["languages"]["am"]["gross_rate"], v2["languages"]["am"]["gross_rate"]
    assert g1["priority_warning"] and g1["point_warning"] and g1["warning_suppressed"] is None
    assert v1["languages"]["am"]["status"] == "PRIORITY_WARNING"
    assert not g2["priority_warning"] and g2["point_warning"] and "net clustered gross count 2 < 3" in \
        g2["warning_suppressed"]
    for k in ("change", "interval95", "would_be", "tolerance", "warn_above", "rate_candidate", "rate_baseline",
              "sign_test", "net_gross"):
        assert g1[k] == g2[k]                                 # raw descriptive differences retained
    assert g2["net_gross"]["net_clustered"] == 2 and g2["net_gross"]["net_items"] == 4
    assert v2["languages"]["am"]["status"] != "PRIORITY_WARNING" and "suppressed" in v2["languages"]["am"]["reason"]
    assert v2["suppressed_warnings"] == ["am", "macro"] and v1["suppressed_warnings"] == []
    assert v2["profile"] == "content_engineering_tolerance/2" and v2["profile_sha256"] == tolerance.PROFILE_V2_SHA256
    assert v1["languages"]["am"]["cer"] == v2["languages"]["am"]["cer"]  # gross items stay in the CER rows


def test_v2_warns_from_three_net_sentences_and_not_from_one_sentence_in_every_item():
    c, b = _gross_lang("am", 24, {0, 1, 2})
    r = _check(tolerance.screen(c, b, profile=tolerance.PROFILE_V2, not_established={}))["languages"]["am"]
    assert r["gross_rate"]["priority_warning"] and r["status"] == "PRIORITY_WARNING"
    c, b = _gross_lang("en", 12, {0}, per=4)                  # one sentence, four gross items: +.083
    v1 = tolerance.screen(c, b, not_established={})["languages"]["en"]["gross_rate"]
    v2 = tolerance.screen(c, b, profile="content_engineering_tolerance/2",
                          not_established={})["languages"]["en"]["gross_rate"]
    assert v1["priority_warning"] and not v2["priority_warning"] and v2["net_gross"]["net_items"] == 4
    c, b = _gross_lang("am", 24, {0, 1, 2, 3}, better_units={10, 11})   # 4 worse, 2 better: net 2
    r = tolerance.screen(c, b, profile=tolerance.PROFILE_V2, not_established={})["languages"]["am"]["gross_rate"]
    assert r["change"] == pytest.approx(2 / 24, abs=1e-6) and not r["priority_warning"]


def test_v2_leaves_cer_warnings_alone_and_clusters_translations_in_the_macro_row():
    sc = _check(tolerance.screen(*_world({"sw": _jit(0.07, 0.05), "yo": _jit(0.0)}), profile=tolerance.PROFILE_V2,
                                 not_established={}))
    assert sc["languages"]["sw"]["status"] == "PRIORITY_WARNING" and sc["languages"]["sw"]["cer"]["priority_warning"]
    c, b = [], []
    for lg in ("en", "it", "fr"):                             # one net gross sentence in each language: macro +.042
        cc, bb = _gross_lang(lg, 24, {0})
        c += cc
        b += bb
    m = tolerance.screen(c, b, profile=tolerance.PROFILE_V2, not_established={})["macro"]["gross_rate"]
    assert m["point_warning"] and m["priority_warning"] and m["net_gross"]["net_clustered"] == 3
    for r in c + b:                                           # the same source sentence in the three languages
        r["text_cluster"] = "fleurs-7" if r["unit"].endswith("0") and len(r["unit"]) == 3 else r["unit"]
    m = tolerance.screen(c, b, profile=tolerance.PROFILE_V2, not_established={})["macro"]["gross_rate"]
    assert m["point_warning"] and not m["priority_warning"] and m["net_gross"]["net_clustered"] == 1
    assert m["change"] is not None and m["interval95"] is not None


def test_suite_content_rows_accept_the_v2_candidate_by_name():
    from stit import observation, suite
    ev = {"name": "asr_cer", "version": "1", "weights_sha256": None, "config_sha256": None}
    att, cand, base = {}, [], []
    for u in range(24):
        for s in range(2):
            k = f"am/{u}/{s}"
            att[k] = {"lang": "am", "unit": f"t{u}"}
            cv = 0.55 if u < 2 else 0.05
            for m in ("cer", "wer"):
                cand.append(observation.make(k, "cand", ev, m, cv, lang="am"))
                base.append(observation.make(k, "base", ev, m, 0.05, lang="am"))
    out = {}
    for prof in (None, "content_engineering_tolerance/2"):
        t = {"id": "content", "kind": "content", "evaluator": "asr_cer", "not_established": {}}
        if prof:
            t["tolerance"] = prof
        rep = suite.evaluate({"schema": suite.SCHEMA, "tests": [t]}, cand, base, att, None, "cand", "base")
        rows = {r["group"]: r for r in rep["rows"] if r.get("decision")}
        out[prof] = rows
        assert rep["verdict"] in ("WARNING", "NOT_CALIBRATED")
    assert out[None]["am"]["decision"] == "PRIORITY_WARNING" and out[None]["overall"]["profile"].endswith("/1")
    v2 = out["content_engineering_tolerance/2"]
    assert v2["am"]["decision"] != "PRIORITY_WARNING" and v2["overall"]["profile"].endswith("/2")
    assert v2["am"]["screen"]["gross_rate"]["warning_suppressed"] and v2["am"]["screen"]["gross_rate"]["point_warning"]
