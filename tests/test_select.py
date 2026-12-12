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
        profile={"utility": "target", "target": 5, "weights": "uniform", "speaker_bonus": 1.0, "speaker_target": 4},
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
