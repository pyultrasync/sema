"""Tests for ai_sema.factors (pure, network-free; synthetic dicts only)."""
from ai_sema import factors


def test_zscore_mean_approximately_zero():
    z = factors.zscore_cross_section([1.0, 2.0, 3.0, 4.0, 5.0])
    assert abs(sum(z) / len(z)) < 1e-9


def test_zscore_none_is_neutral_zero_and_no_crash():
    z = factors.zscore_cross_section([10.0, None, 30.0])
    assert z[1] == 0.0
    assert len(z) == 3


def test_zscore_degenerate_inputs_all_zero():
    assert factors.zscore_cross_section([]) == []
    assert factors.zscore_cross_section([5.0]) == [0.0]
    assert factors.zscore_cross_section([7.0, 7.0, 7.0]) == [0.0, 0.0, 0.0]


def test_zscore_winsorized_to_fixed_sigma():
    vals = [0.0] * 20 + [1000.0]
    z = factors.zscore_cross_section(vals)
    assert max(abs(x) for x in z) <= factors.WINSORIZE_SIGMA + 1e-9


def test_value_score_cheaper_ranks_higher():
    funds = {
        "CHEAP": {"pe": 5.0, "pb": 1.0, "ps": 0.5, "evebitda": 4.0, "divyield": 0.05},
        "PRICEY": {"pe": 50.0, "pb": 10.0, "ps": 8.0, "evebitda": 30.0, "divyield": 0.0},
    }
    vs = factors.value_score(funds)
    assert vs["CHEAP"] > vs["PRICEY"]


def test_quality_score_higher_quality_ranks_higher():
    funds = {
        "GOOD": {"roe": 0.30, "roic": 0.25, "grossmargin": 0.6, "netmargin": 0.2, "de": 0.1},
        "BAD": {"roe": 0.02, "roic": 0.01, "grossmargin": 0.1, "netmargin": 0.01, "de": 3.0},
    }
    qs = factors.quality_score(funds)
    assert qs["GOOD"] > qs["BAD"]


def test_composite_cheaper_and_higher_quality_wins():
    funds = {
        "WINNER": {"pe": 5.0, "pb": 1.0, "roe": 0.30, "de": 0.1},
        "LOSER": {"pe": 50.0, "pb": 10.0, "roe": 0.02, "de": 3.0},
    }
    comp = factors.composite_score(funds)
    assert comp["WINNER"] > comp["LOSER"]


def test_composite_missing_metric_is_neutral_no_crash():
    funds = {
        "A": {"pe": 5.0, "roe": 0.3},
        "B": {"pe": 50.0},  # missing roe entirely
    }
    comp = factors.composite_score(funds)
    assert set(comp) == {"A", "B"}


def test_composite_monotonic_in_momentum():
    funds = {"A": {"pe": 10.0}, "B": {"pe": 10.0}}
    base = factors.composite_score(funds)
    boosted = factors.composite_score(funds, momentum_z={"A": 2.0})
    assert boosted["A"] > base["A"]
    assert boosted["B"] == base["B"]


def test_composite_weights_override_zeroing_a_factor():
    funds = {
        "A": {"pe": 5.0, "roe": 0.02},
        "B": {"pe": 50.0, "roe": 0.30},
    }
    only_quality = factors.composite_score(funds, weights={"value": 0.0})
    assert only_quality["B"] > only_quality["A"]
