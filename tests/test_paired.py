"""The shared paired-comparison core: units, intervals, rule of three, margins, minimum evidence."""
from stit import paired


def _pairs(n_units, per, worse_units=0, better_units=0):
    out = []
    for u in range(n_units):
        c = 1 if u < worse_units else 0
        b = 1 if worse_units <= u < worse_units + better_units else 0
        out += [(f"u{u}", c, b)] * per
    return out


def test_no_change_needs_enough_items_and_a_margin():
    r = paired.compare(_pairs(5, 1), margin=0.02)
    assert r["verdict"] == "INCONCLUSIVE" and r["interval95"] == [0.0, 0.6]          # 3 / 5
    r = paired.compare(_pairs(200, 1), margin=0.02)
    assert r["verdict"] == "PASS" and r["interval95"][1] == 0.015
    assert paired.compare(_pairs(200, 1))["verdict"] == "INCONCLUSIVE"               # no margin: cannot pass


def test_clear_worsening_fails_and_balanced_change_is_inconclusive():
    assert paired.compare(_pairs(60, 2, worse_units=20), margin=0.05)["verdict"] == "FAIL"
    assert paired.compare(_pairs(60, 2, worse_units=12))["verdict"] == "FAIL"        # sign test, no margin
    r = paired.compare(_pairs(60, 2, worse_units=5, better_units=5), margin=0.02)
    assert r["verdict"] == "INCONCLUSIVE" and r["interval95"][0] < 0 < r["interval95"][1]


def test_seeds_of_a_unit_are_one_observation_and_unknowns_are_counted():
    r = paired.compare([("x1", 1, 0), ("x1", 1, 0), ("x2", None, 0)] + _pairs(30, 1), margin=0.5)
    assert r["units"] == 31 and r["items"] == 32 and r["items_unknown"] == 1 and r["units_worse"] == 1


def test_numeric_values_and_direction():
    pairs = [(f"u{i}", 2.0, 1.0) for i in range(20)]                                 # candidate higher
    assert paired.compare(pairs, "numeric", margin=0.5)["verdict"] == "FAIL"           # higher is worse
    assert paired.compare(pairs, "numeric", margin=0.5, higher_is_worse=False)["verdict"] == "PASS"     # improved
    assert paired.compare(pairs[:5], "numeric", margin=0.5, higher_is_worse=False)["verdict"] == "INCONCLUSIVE"


def test_t_interval_and_quantile():
    assert abs(paired.t_quantile(0.975, 10) - 2.228) < 0.005 and abs(paired.t_quantile(0.975, 30) - 2.042) < 0.002
    lo, hi = paired.t_interval([1.0, 2.0, 3.0, 4.0])
    assert lo < 2.5 < hi and paired.t_interval([1.0]) == (None, None)


def test_numeric_without_margin_never_fails_on_a_median_shift():
    pairs = [(f"u{i}", 1.0, 0.0) for i in range(30)] + [(f"v{i}", -3.0, 0.0) for i in range(10)]   # mean 0
    r = paired.compare(pairs, "numeric")
    assert r["units_worse"] > r["units_better"] and r["verdict"] == "INCONCLUSIVE"


def test_unequal_abstention_cannot_hide_a_worsening_behind_a_pass():
    base = [(f"u{i}", 0, 0) for i in range(200)]                                     # PASS at margin .02 alone
    assert paired.compare(base, margin=0.02)["verdict"] == "PASS"
    hidden = base + [(f"h{i}", None, 0) for i in range(10)]                          # candidate abstains on 10 more
    r = paired.compare(hidden, margin=0.02)
    assert r["items_unknown_candidate"] == 10 and r["items_unknown_baseline"] == 0
    assert r["verdict"] == "INCONCLUSIVE" and "abstains" in r["reason"]
    assert paired.compare(hidden, margin=0.02, unknown_bound=None)["verdict"] == "PASS"
    even = hidden + [(f"b{i}", 0, None) for i in range(10)]                          # equal abstention: no excess
    r = paired.compare(even, margin=0.02)
    assert r["unknown_excess"] == 0 and r["verdict"] == "PASS"


def test_binary_interval_is_on_the_item_scale_for_multi_item_units():
    one = [(f"u{i}", 1 if i < 8 else 0, 0) for i in range(24)]
    two = [(f"u{i}", 1 if i < 8 else 0, 0) for i in range(24) for _ in range(2)]   # 2 seeds of each unit, same values
    a, b = paired.compare(one, margin=0.03), paired.compare(two, margin=0.03)
    assert a["interval95"] == b["interval95"]                     # the unit is what is independent, not the item
    lo, hi = b["interval95"]
    assert lo < b["mean_change"] == round(8 / 24, 6) < hi        # the interval contains the rate change it estimates
