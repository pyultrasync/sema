import pytest
from ai_sema import factors
from ai_sema.composite import combine_signals


def _sorted_universe(signal_scores):
    return sorted(set().union(*[set(s) for s in signal_scores.values()]))


def test_single_signal_equals_zscore():
    scores = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    signal_scores = {"s1": scores}
    universe = _sorted_universe(signal_scores)
    expected_z = factors.zscore_cross_section([scores[t] for t in universe])
    expected = dict(zip(universe, expected_z))
    result = combine_signals(signal_scores)
    assert result == pytest.approx(expected)


def test_equal_weight_two_signals():
    s1 = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    s2 = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    signal_scores = {"s1": s1, "s2": s2}
    universe = _sorted_universe(signal_scores)
    z1 = factors.zscore_cross_section([s1[t] for t in universe])
    z2 = factors.zscore_cross_section([s2[t] for t in universe])
    expected = {t: z1[i] + z2[i] for i, t in enumerate(universe)}
    result = combine_signals(signal_scores)
    assert result == pytest.approx(expected)


def test_custom_weights_scale_contribution():
    s1 = {"A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0}
    s2 = {"A": 4.0, "B": 3.0, "C": 2.0, "D": 1.0}
    signal_scores = {"s1": s1, "s2": s2}
    universe = _sorted_universe(signal_scores)
    z1 = factors.zscore_cross_section([s1[t] for t in universe])
    z2 = factors.zscore_cross_section([s2[t] for t in universe])

    # s1 weight=2.0, s2 weight=1.0
    result_weighted = combine_signals(signal_scores, weights={"s1": 2.0, "s2": 1.0})
    expected_weighted = {t: 2.0 * z1[i] + 1.0 * z2[i] for i, t in enumerate(universe)}
    assert result_weighted == pytest.approx(expected_weighted)

    # omit s2 -> s2 weight defaults to 0.0
    result_omit_s2 = combine_signals(signal_scores, weights={"s1": 1.0})
    expected_omit_s2 = {t: z1[i] for i, t in enumerate(universe)}
    assert result_omit_s2 == pytest.approx(expected_omit_s2)


def test_ticker_absent_from_some_signals():
    # "X" only in s1; "Y" only in s2; "Z" in both
    s1 = {"X": 1.0, "Z": 2.0}
    s2 = {"Y": 3.0, "Z": 4.0}
    signal_scores = {"s1": s1, "s2": s2}
    universe = _sorted_universe(signal_scores)  # ["X", "Y", "Z"]

    col1 = [s1.get(t) for t in universe]  # [1.0, None, 2.0]
    col2 = [s2.get(t) for t in universe]  # [None, 3.0, 4.0]
    z1 = factors.zscore_cross_section(col1)
    z2 = factors.zscore_cross_section(col2)
    expected = {t: z1[i] + z2[i] for i, t in enumerate(universe)}
    result = combine_signals(signal_scores)
    assert result == pytest.approx(expected)

    # absent ticker in s2 contributes 0.0 to that signal's z
    idx_x = universe.index("X")
    assert z2[idx_x] == pytest.approx(0.0)


def test_winsorization_bound_small_sample():
    # Small sample: outlier's contribution bounded by WINSORIZE_SIGMA
    scores = {"A": 1.0, "B": 1.0, "C": 1.0, "D": 1000.0}
    result = combine_signals({"s1": scores})
    for v in result.values():
        assert abs(v) <= factors.WINSORIZE_SIGMA + 1e-9


def test_winsorization_exact_cap_large_sample():
    # >=12 tickers; one extreme outlier should be capped exactly at WINSORIZE_SIGMA
    base = {f"T{i}": float(i) for i in range(12)}
    base["OUTLIER"] = 1e9
    result = combine_signals({"s1": base})
    assert result["OUTLIER"] == pytest.approx(factors.WINSORIZE_SIGMA)


def test_empty_signal_scores_returns_empty():
    assert combine_signals({}) == {}


def test_all_empty_inner_maps_returns_empty():
    assert combine_signals({"s1": {}}) == {}
    assert combine_signals({"s1": {}, "s2": {}}) == {}


def test_identical_inputs_produce_identical_output():
    s1 = {"A": 1.0, "B": 2.0, "C": 3.0}
    s2 = {"A": 3.0, "B": 1.0, "C": 2.0}
    signal_scores = {"s1": s1, "s2": s2}
    assert combine_signals(signal_scores) == combine_signals(signal_scores)


def test_result_keys_equal_sorted_union():
    s1 = {"A": 1.0, "C": 3.0}
    s2 = {"B": 2.0, "C": 4.0}
    signal_scores = {"s1": s1, "s2": s2}
    result = combine_signals(signal_scores)
    assert list(result.keys()) == sorted({"A", "B", "C"})
