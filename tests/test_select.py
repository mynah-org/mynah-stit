"""stit.select: coverage selection under an audio budget against its matched random baseline (synthetic rows)."""

import random

from stit import select as S

COMMON = ["pa ta ka", "ta ka pa", "ka pa ta", "pa ka ta", "ta pa ka"]
RARE = ["ʃa ʒa", "ŋa ɲa", "ʁa χa", "θa ða"]


def corpus(seed=0, speakers=10, n=400):
    """Mostly common sentences; each rare sentence type appears a handful of times, on few speakers."""
    r = random.Random(seed)
    rows = []
    for i in range(n):
        rare = r.random() < 0.04
        rows.append(
            {
                "id": f"u{i:04d}",
                "ipa": r.choice(RARE if rare else COMMON),
                "duration": r.choice([3.0, 4.0, 5.0]),
                "speaker": f"s{r.randrange(2) if rare else r.randrange(speakers)}",
            }
        )
    return rows


def test_budget_speaker_cap_and_limits_are_respected_by_both_methods():
    rows = corpus()
    for out in (
        S.greedy(rows, 120.0, speaker_cap_s=30.0, min_s=3.5),
        S.random_matched(rows, 120.0, 1, speaker_cap_s=30.0, min_s=3.5),
    ):
        sel = out["rows"]
        assert sum(r["duration"] for r in sel) <= 120.0 and all(r["duration"] >= 3.5 for r in sel)
        per = {}
        for r in sel:
            per[r["speaker"]] = per.get(r["speaker"], 0) + r["duration"]
        assert max(per.values()) <= 30.0
        assert out["removed_before_selection"]["duration_limits"] > 0 and out["coverage"]["seconds"] <= 120.0


def test_greedy_covers_rare_phones_that_a_matched_random_draw_misses():
    rows = corpus()
    g = S.greedy(rows, 60.0)["coverage"]
    assert g["phones"]["missing"] == []  # every phone of the pool within one minute
    misses = [len(S.random_matched(rows, 60.0, s)["coverage"]["phones"]["missing"]) for s in range(20)]
    assert sum(m > 0 for m in misses) >= 15  # the random baseline usually misses some
    assert g["contexts"]["covered"] >= max(
        S.random_matched(rows, 60.0, s)["coverage"]["contexts"]["covered"] for s in range(20)
    )


def test_concave_counts_prefer_balance_over_repeating_one_sentence():
    rows = [{"id": f"a{i}", "ipa": "pa ta ka", "duration": 3.0, "speaker": "s0"} for i in range(30)]
    rows += [{"id": f"b{i}", "ipa": "ʃa ʒa", "duration": 3.0, "speaker": "s1"} for i in range(30)]
    sel = S.greedy(rows, 60.0, weights="uniform")["rows"]
    kinds = [r["ipa"] for r in sel]
    assert 6 <= kinds.count("ʃa ʒa") <= 14 and len(sel) == 20  # both kinds, neither alone


def test_held_out_material_never_enters_a_selection():
    rows = corpus()
    ex = {"ids": ["u0001", "u0002"], "speakers": ["s0"], "texts": ["ʁa χa"]}
    for out in (S.greedy(rows, 300.0, exclude=ex), S.random_matched(rows, 300.0, 3, exclude=ex)):
        sel = out["rows"]
        assert not {r["id"] for r in sel} & {"u0001", "u0002"}
        assert all(r["speaker"] != "s0" and r["ipa"] != "ʁa χa" for r in sel)
        assert out["removed_before_selection"]["excluded_speaker"] > 0


def test_selection_is_deterministic_and_the_baseline_depends_only_on_its_seed():
    rows = corpus()
    shuffled = list(rows)
    random.Random(9).shuffle(shuffled)
    assert [r["id"] for r in S.greedy(rows, 90.0)["rows"]] == [r["id"] for r in S.greedy(shuffled, 90.0)["rows"]]
    a, b, c = (S.random_matched(x, 90.0, s)["rows"] for x, s in ((rows, 5), (shuffled, 5), (rows, 6)))
    assert [r["id"] for r in a] == [r["id"] for r in b] != [r["id"] for r in c]


def test_custom_weights_pull_named_units_first_and_quality_scales_the_gain():
    rows = corpus()
    plain = S.greedy(rows, 30.0, weights="uniform")["rows"]
    pulled = S.greedy(rows, 30.0, weights={"θ": 50.0, "ð": 50.0})["rows"]
    assert sum("θ" in r["ipa"] for r in pulled) > sum("θ" in r["ipa"] for r in plain)
    noisy = [{**r, "quality": 0.01 if "ʃ" in r["ipa"] else 1.0} for r in rows]
    assert sum("ʃ" in r["ipa"] for r in S.greedy(noisy, 30.0)["rows"]) <= sum(
        "ʃ" in r["ipa"] for r in S.greedy(rows, 30.0)["rows"]
    )


def test_rows_without_duration_or_labels_are_counted_not_used():
    rows = corpus() + [
        {"id": "x1", "ipa": "", "duration": 3.0, "speaker": "s0"},
        {"id": "x2", "ipa": "pa", "duration": 0, "speaker": "s0"},
    ]
    out = S.greedy(rows, 60.0)
    assert out["removed_before_selection"]["no_duration_or_labels"] == 2 and not {"x1", "x2"} & {
        r["id"] for r in out["rows"]
    }


def test_describe_reports_thin_coverage_and_repeats():
    rows = [
        {"id": "a", "ipa": "pa ta", "duration": 2.0, "speaker": "s0"},
        {"id": "b", "ipa": "pa ta", "duration": 2.0, "speaker": "s0"},
        {"id": "c", "ipa": "ʃa", "duration": 2.0, "speaker": "s1"},
    ]
    d = S.describe(rows[:2], rows)
    assert (
        d["phones"]["missing"] == ["ʃ"]
        and d["repeated_texts"] == 1
        and d["speakers"] == 1
        and d["largest_speaker_share"] == 1.0
    )
    assert set(d["phones"]["with_fewer_than_5"]) == {"p", "a", "t"}


def test_describe_reports_exposure_not_only_presence():
    """A context seen once is covered but hardly learnable: the description counts contexts by how often they occur
    and the share of the pool's spoken contexts that the subset holds."""
    rows = [{"id": f"a{i}", "ipa": "pa ta", "duration": 2.0, "speaker": "s0"} for i in range(6)]
    rows += [{"id": "b", "ipa": "ʃa ʒa", "duration": 2.0, "speaker": "s1"}]
    d = S.describe(rows, rows)
    cx = d["contexts"]
    assert cx["covered"] == 6 and cx["with_at_least"] == {"2": 3, "3": 3, "5": 3, "10": 0}
    assert cx["share_of_pool_tokens_covered"] == 1.0 and d["phones"]["with_at_least"]["5"] == 3
    part = S.describe(rows[:6], rows)  # without the rare sentence: 3 of 6 context types, most of the tokens
    assert part["contexts"]["covered"] == 3 and part["contexts"]["share_of_pool_tokens_covered"] == round(18 / 21, 4)


def skewed(seed=3):
    """A corpus where a few sentence types are very frequent and many are rare: where breadth and depth differ."""
    r = random.Random(seed)
    frequent = ["pa ta ka", "ta ka pa", "ka pa ta"]
    rare = [f"{a}a {b}i {c}u" for a in "ʃʒŋ" for b in "ɲʁχ" for c in "θð"]
    rows = []
    for i in range(600):
        ipa = r.choice(rare) if r.random() < 0.25 else r.choice(frequent)
        rows.append({"id": f"u{i:04d}", "ipa": ipa, "duration": 4.0, "speaker": f"s{r.randrange(12)}"})
    return rows


def test_profiles_trade_breadth_for_depth_on_the_same_corpus():
    """One corpus, different subsets: at the same budget the depth profile holds more contexts with at least five
    examples than the breadth profile, which never holds fewer types. Neither is 'better': different objectives."""
    rows = skewed()
    b = S.greedy(rows, 80.0, profile="breadth")["coverage"]["contexts"]
    d = S.greedy(rows, 80.0, profile="depth")["coverage"]["contexts"]
    assert b["covered"] >= d["covered"]  # breadth never holds fewer types
    assert d["with_at_least"]["5"] > b["with_at_least"]["5"]  # depth holds more contexts with enough examples


def test_target_utility_stops_paying_after_the_target():
    rows = [{"id": f"a{i:02d}", "ipa": "pa", "duration": 2.0, "speaker": f"s{i}"} for i in range(30)]
    rows += [{"id": f"b{i:02d}", "ipa": "ʃi", "duration": 2.0, "speaker": f"t{i}"} for i in range(30)]
    sel = S.greedy(rows, 40.0, profile={"utility": "target", "target": 5, "context_target": 5, "weights": "uniform"})[
        "rows"
    ]
    kinds = [r["ipa"] for r in sel]
    assert (
        kinds.count("pa") == 10 and kinds.count("ʃi") == 10 and set(kinds[:10]) == {"pa", "ʃi"}
    )  # both to the target first


def test_rare_floor_brings_every_phone_to_its_minimum_before_anything_else():
    rows = skewed()
    floor = S.greedy(
        rows,
        400.0,
        profile={"utility": "target", "target": 6, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
    )
    assert floor["coverage"]["phones"]["with_at_least"]["5"] == floor["coverage"]["phones"]["covered"]
    rnd = S.random_matched(rows, 400.0, 1)["coverage"]["phones"]
    assert rnd["with_at_least"]["5"] <= floor["coverage"]["phones"]["with_at_least"]["5"]


def test_speaker_bonus_spreads_each_unit_over_speakers():
    rows = [{"id": f"a{i:02d}", "ipa": "ʃa", "duration": 2.0, "speaker": "s0"} for i in range(20)]
    rows += [{"id": f"b{i:02d}", "ipa": "ʃa", "duration": 2.0, "speaker": f"t{i}"} for i in range(4)]
    plain = S.greedy(rows, 10.0, profile={"utility": "target", "target": 5, "weights": "uniform"})["rows"]
    spread = S.greedy(
        rows,
        10.0,
        profile={"utility": "target", "target": 5, "weights": "uniform", "speaker_bonus": 1.0, "speaker_target": 5},
    )["rows"]
    assert len({r["speaker"] for r in plain}) == 1 and len({r["speaker"] for r in spread}) == 5


def test_retention_profile_protects_named_units_first():
    rows = skewed()
    protect = ["θ", "ð", "χ"]
    kept = S.greedy(rows, 120.0, profile={**S.PROFILES["retention"], "protect": protect})
    plain = S.greedy(rows, 120.0, profile="depth")

    def tokens(out):
        return sum(r["ipa"].count(u) for r in out["rows"] for u in protect)

    assert tokens(kept) > tokens(plain) and kept["settings"]["profile"]["protect"] == sorted(protect)


def test_unknown_profile_settings_are_refused_and_no_profile_is_the_first_selector():
    rows = corpus()
    try:
        S.greedy(rows, 60.0, profile={"quality_score": 1})
        raise AssertionError("accepted an unknown setting")
    except ValueError:
        pass
    assert [r["id"] for r in S.greedy(rows, 60.0)["rows"]] == [
        r["id"] for r in S.greedy(rows, 60.0, profile="breadth")["rows"]
    ]


def test_curves_compare_profiles_with_the_random_baseline_at_each_budget():
    out = S.curves(skewed(), [120.0, 240.0], profiles=("breadth", "depth"), seeds=(1, 2, 3))
    assert set(out["methods"]) == {"random", "breadth", "depth"} and set(out["methods"]["depth"]) == {"120.0", "240.0"}
    r, b = out["methods"]["random"]["240.0"], out["methods"]["breadth"]["240.0"]
    assert (
        b["contexts"] >= r["contexts_min_max"][1]
        and r["contexts_min_max"][0] <= r["contexts"] <= r["contexts_min_max"][1]
    )
    assert out["methods"]["depth"]["240.0"]["contexts_at_least"]["5"] >= r["contexts_at_least_5_min_max"][0]


# --- regression cases from the independent code review of 2026-12-13 ------------------------------------------------
def test_case_repeats_inside_a_row_are_counted_as_repeats():
    """Every occurrence of a unit in a row was scored as a first example, so a row repeating one phone beat a row
    with two different phones."""
    rows = [
        {"id": "rep", "ipa": "p p p", "duration": 2.0, "speaker": "s0"},
        {"id": "div", "ipa": "p t", "duration": 2.0, "speaker": "s1"},
    ]
    prof = {"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"}
    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, profile=prof)["rows"]] == ["div"]
    rows = [
        {"id": "rep", "ipa": "pa pa pa", "duration": 2.0, "speaker": "s0"},
        {"id": "div", "ipa": "pa ti k", "duration": 2.0, "speaker": "s1"},
    ]
    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, weights="uniform")["rows"]] == ["div"]


def test_case_held_out_texts_are_matched_after_normalisation_and_exclude_keys_are_checked():
    """Exclusion texts were compared raw against normalised rows, and a misspelled key excluded nothing."""
    rows = [
        {"id": "u1", "text": "Hello  World", "ipa": "x a", "duration": 2.0, "speaker": "s1"},
        {"id": "u2", "text": "other", "ipa": "p a", "duration": 2.0, "speaker": "s2"},
    ]
    for held in (["Hello World"], ["hello  world"], ["HELLO WORLD"]):
        keep, why = S.admissible(rows, {"texts": held})
        assert [r["id"] for r in keep] == ["u2"] and why == {"excluded_text": 1}
    for bad in ({"speaker": ["s1"]}, {"text": ["other"]}):
        try:
            S.admissible(rows, bad)
            raise AssertionError("accepted a misspelled exclude key")
        except ValueError:
            pass


def test_ties_go_to_the_smaller_id_even_after_a_requeue():
    rows = [
        {"id": "0", "ipa": "p k", "duration": 1.0, "speaker": "s"},
        {"id": "b", "ipa": "p t", "duration": 1.0, "speaker": "s"},
        {"id": "a", "ipa": "t", "duration": 1.0, "speaker": "s"},
    ]
    prof = {"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"}
    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, profile=prof)["rows"]] == ["0", "a"]


def test_invalid_profiles_are_refused_and_edge_budgets_do_not_crash():
    rows = corpus()
    for bad in (
        {"utility": "linear"},
        {"utility": "target", "target": 0},
        {"residual": -1},
        {"other_weight": 0.1},
        "retention",
    ):
        try:
            S.greedy(rows, 60.0, profile=bad)
            raise AssertionError(f"accepted {bad}")
        except ValueError:
            pass
    out = S.curves(rows, [1.0], profiles=("breadth",), seeds=(1, 2))  # a budget below the shortest row
    assert out["methods"]["random"]["1.0"]["rows"] == 0 and out["methods"]["random"]["1.0"]["median_row_s"] is None
    assert S.greedy(rows, 60.0, profile={"utility": "target", "target": 100, "residual": 0.02})["coverage"]["rows"] > 0
    two = [
        {"id": "a", "ipa": "pa", "duration": 2.0, "speaker": "s"},
        {"id": "b", "ipa": "pa", "duration": 4.0, "speaker": "s"},
    ]
    assert S.describe(two, [])["duration_s"]["q50"] == 2.0  # the median of two rows is not the maximum


def test_target_utility_differs_from_the_log_utility_on_asymmetric_rows():
    """With the target utility "pata" pays until its phones and contexts have five examples, then nothing, and the
    selection switches; the log utility keeps taking it."""
    prof = {"utility": "target", "target": 5, "context_target": 5, "weights": "uniform", "residual": 0.0}
    rows = [{"id": f"a{i:02d}", "ipa": "pata", "duration": 2.0, "speaker": f"s{i}"} for i in range(30)]
    rows += [{"id": f"b{i:02d}", "ipa": "ʃ", "duration": 2.0, "speaker": f"t{i}"} for i in range(30)]
    order = [r["ipa"] for r in S.greedy(rows, 24.0, profile=prof)["rows"]]
    assert order[:5] == ["pata"] * 5 and order[5:10] == ["ʃ"] * 5
    log_order = [r["ipa"] for r in S.greedy(rows, 24.0, profile={"utility": "log", "weights": "uniform"})["rows"]]
    assert log_order[:6] == ["pata"] * 6  # the log utility keeps paying for the sixth example; the target does not


def test_quality_scales_the_gain_and_a_missing_score_is_neutral():
    two = [
        {"id": "a", "ipa": "ʃa", "duration": 2.0, "speaker": "s0", "quality": 0.01},
        {"id": "b", "ipa": "pa", "duration": 2.0, "speaker": "s1"},
    ]
    assert [r["id"] for r in S.greedy(two, 2.0, weights="uniform")["rows"]] == ["b"]  # the low-quality row loses
    assert [r["id"] for r in S.greedy([{**two[0], "quality": None}, two[1]], 2.0, weights="uniform")["rows"]] == ["a"]


def test_rare_floor_reaches_every_phone_of_the_pool():
    floor = S.greedy(
        skewed(),
        400.0,
        profile={"utility": "target", "target": 6, "context_target": 2, "weights": "uniform", "context_weight": 0.2},
    )
    ph = floor["coverage"]["phones"]
    assert ph["missing"] == [] and ph["with_at_least"]["5"] == ph["in_pool"]


def test_case_ties_within_rounding_noise_terminate():
    """Regression of the tie-break fix itself: a row whose recomputed gain tied with the next one within rounding
    noise, but was smaller by that noise, was requeued on top of the heap for ever. Many equal rows with float
    durations and weights make such ties."""
    r = random.Random(1)
    phones = ["pa", "ta", "ka", "ʃi", "ʒu", "ŋo", "ʁe", "θa", "ða", "mi", "nu", "lo"]
    rows = [
        {
            "id": f"{1000 + k}_{i:06d}",
            "ipa": " ".join(r.choice(phones) for _ in range(6)),
            "duration": r.choice([6.0, 9.0, 12.0]),
            "speaker": str(k),
        }
        for k in range(12)
        for i in range(24)
    ]
    for weights in ("rare", "uniform"):
        out = S.greedy(rows, 1800.0, speaker_cap_s=150.0, weights=weights)
        assert 0 < out["coverage"]["seconds"] <= 1800.0
    assert S.greedy(rows, 900.0, profile="depth")["coverage"]["rows"] > 0


# --- follow-up review of 2026-12-13: defects of the fixes themselves and mutations that survived ----------------------
def test_case_a_dense_pool_does_not_trip_the_progress_guard():
    """The first termination guard counted every pop: a valid selection on rows that share their phones needs many
    more pops than rows and was refused."""
    rows = [{"id": f"r{i:04d}", "ipa": "a", "duration": 1.0, "speaker": "s0"} for i in range(200)]
    out = S.greedy(rows, 150.0, weights="uniform")
    assert out["coverage"]["rows"] == 150


def test_case_ties_among_three_rows_go_to_the_smallest_id():
    rows = [
        {"id": k, "ipa": "p t", "duration": 1.0 + e, "speaker": "s"}
        for k, e in (("c", 0.0), ("b", 1e-15), ("a", 2e-15))
    ]
    assert [r["id"] for r in S.greedy(rows, 1.0 + 1e-9, context=False, weights="uniform")["rows"]] == ["a"]
    rows = [{"id": k, "ipa": "p t", "duration": 1.0, "speaker": "s"} for k in ("c", "b", "a")] + [
        {"id": "0", "ipa": "p k", "duration": 1.0, "speaker": "s"}
    ]
    prof = {"utility": "target", "target": 1, "residual": 0.0, "weights": "uniform"}
    assert [r["id"] for r in S.greedy(rows, 2.0, context=False, profile=prof)["rows"]] == ["0", "a"]


def test_case_the_retention_profile_fails_closed_also_as_a_copy_and_bad_values_are_refused():
    rows = corpus()
    for bad in (
        {**S.PROFILES["retention"]},
        {**S.PROFILES["retention"], "protect": "zˤ"},
        {"residual": float("nan")},
        {"context_weight": -1.0},
        {**S.PROFILES["retention"], "protect": ["θ"], "other_weight": -0.1},
    ):
        try:
            S.greedy(rows, 60.0, profile=bad)
            raise AssertionError(f"accepted {bad}")
        except (ValueError, TypeError):
            pass
    for bad_rows in ([{**rows[0], "quality": -1.0}], [{**rows[0], "quality": float("nan")}]):
        try:
            S.greedy(bad_rows + rows[1:], 60.0)
            raise AssertionError("accepted a bad quality")
        except ValueError:
            pass
    for bad_ex in ({"speakers": "s1"}, {"ids": None}):
        try:
            S.admissible(rows, bad_ex)
            raise AssertionError("accepted a bare value in exclude")
        except TypeError:
            pass


def test_case_the_step_after_the_target_never_pays_more_than_the_step_before_it():
    """Invariant: an example beyond the target is taken after every example up to a target. (The cap that keeps the
    post-target step from exceeding the pre-target step — 0.02 · log 2 = 0.0139 against 0.01 here — protects the
    lazy evaluation's assumption that gains only shrink; removing it does not change this order, because a gain
    that RISES is never recomputed by a lazy greedy. Stated so that nobody reads this test as proof of the cap.)"""
    seen_p = [
        {"id": f"p{i:03d}", "ipa": "p", "duration": 1.0, "speaker": "s"} for i in range(100)
    ]  # p reaches its target of 100
    seen_t = [{"id": f"t{i:03d}", "ipa": "t", "duration": 1.0, "speaker": "s"} for i in range(100)]
    extra = [{"id": "zz_more_p", "ipa": "p", "duration": 1.0, "speaker": "s"}]
    prof = {"utility": "target", "target": 100, "residual": 0.02, "weights": "uniform"}
    order = [r["id"] for r in S.greedy(seen_p + seen_t + extra, 201.0, context=False, profile=prof)["rows"]]
    assert (
        len(order) == 201 and order[-1] == "zz_more_p"
    )  # the example beyond the target comes after every example up to a target


def test_case_repeats_are_counted_not_merely_deduplicated():
    """ "pa pa" holds two examples of p and of a: with a target of two it must beat "pa" per second — a selector that
    only deduplicated units inside a row would see them as equal and take the smaller id."""
    rows = [
        {"id": "a_single", "ipa": "pa", "duration": 1.0, "speaker": "s"},
        {"id": "b_double", "ipa": "pa pa", "duration": 1.0, "speaker": "s"},
    ]
    prof = {"utility": "target", "target": 2, "residual": 0.0, "weights": "uniform"}
    assert [r["id"] for r in S.greedy(rows, 1.0, context=False, profile=prof)["rows"]] == ["b_double"]
    d = S.describe([{"id": "z", "ipa": "p", "duration": 0.0, "speaker": "s"}], [])
    assert d["largest_speaker_share"] is None  # no division by a zero total


# --- third independent review of 2026-12-13 ---------------------------------------------------------------------------
def test_case_a_very_small_positive_gain_still_beats_a_zero_gain():
    """Version 4 rounded gains to nine DECIMALS: a gain under 5e-10 became zero and the zero-gain row with the smaller
    id was selected instead."""
    rows = [
        {"id": "a", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 0.0},
        {"id": "b", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 1e-9},
    ]
    assert [r["id"] for r in S.greedy(rows, 10.0, weights="uniform", context=False)["rows"]] == ["b"]


def test_case_small_gains_keep_their_order_at_any_scale():
    """Two rows whose gains differ by a third stay ordered when both are scaled down by quality (nine decimals made
    them equal below about 1e-9 and the smaller id won)."""
    for scale in (1.0, 1e-6, 1e-9, 1e-12, 1e-15):
        rows = [
            {"id": "a", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 0.75 * scale},
            {"id": "b", "ipa": "pa", "duration": 10.0, "speaker": "s", "quality": 1.0 * scale},
        ]
        assert [r["id"] for r in S.greedy(rows, 10.0, weights="uniform", context=False)["rows"]] == ["b"], scale


def test_case_gains_equal_up_to_rounding_noise_go_to_the_smaller_id_at_small_scale():
    """"a" is smaller than the others by one part in 1e14 — rounding noise, not a difference. With the gains compared
    at twelve significant digits the three are equal and the smallest id wins; compared raw, "b" would."""
    rows = [{"id": i, "ipa": "pa", "duration": 10.0, "speaker": "s",
             "quality": 3e-11 * (1 - 1e-14 if i == "a" else 1.0)}
            for i in ("c", "a", "b")]
    assert rows[1]["quality"] < rows[0]["quality"]  # the perturbation is representable
    assert [r["id"] for r in S.greedy(rows, 10.0, weights="uniform", context=False)["rows"]] == ["a"]
