import math
from ai_sema.relative_strength import (
    window_return,
    relative_strength,
    rs_vs_benchmarks,
    rank_universe,
)


def _geom(rate, n, start=100.0):
    return [start * (1.0 + rate) ** i for i in range(n)]


def test_window_return_basic():
    closes = [100.0, 101.0, 102.0, 110.0]
    assert window_return(closes, 3) == 110.0 / 100.0 - 1


def test_window_return_insufficient_returns_zero():
    assert window_return([100.0, 101.0], 5) == 0.0
    assert window_return([], 1) == 0.0


def test_outperformer_positive():
    n = 200
    bench = _geom(0.0003, n)
    tick = _geom(0.0008, n)
    assert relative_strength(tick, bench) > 0
    assert rs_vs_benchmarks(tick, bench, list(bench)) > 0


def test_underperformer_negative():
    n = 200
    bench = _geom(0.0008, n)
    tick = _geom(0.0003, n)
    assert relative_strength(tick, bench) < 0
    assert rs_vs_benchmarks(tick, bench, list(bench)) < 0


def test_identical_series_near_zero():
    n = 200
    s = _geom(0.0005, n)
    assert relative_strength(s, list(s)) == 0.0
    assert abs(rs_vs_benchmarks(s, list(s), list(s))) < 1e-9


def test_scores_within_bounds_even_when_explosive():
    n = 200
    bench = [100.0] * n
    tick = _geom(1.0, n)  # doubles every bar -> huge excess
    r = relative_strength(tick, bench)
    assert -1.0 <= r <= 1.0
    r2 = rs_vs_benchmarks(tick, bench, list(bench))
    assert -1.0 <= r2 <= 1.0


def test_rank_universe_strongest_first():
    n = 200
    spy = _geom(0.0004, n)
    qqq = _geom(0.0004, n)
    strong = _geom(0.0010, n)
    weak = _geom(0.0001, n)
    universe = {"WEAK": weak, "STRONG": strong}
    ranked = rank_universe(universe, spy, qqq)
    assert [d["ticker"] for d in ranked] == ["STRONG", "WEAK"]
    assert ranked[0]["rs"] > ranked[1]["rs"]
    for d in ranked:
        assert -1.0 <= d["rs"] <= 1.0


def test_insufficient_data_zero_and_does_not_crash():
    n = 200
    spy = _geom(0.0004, n)
    qqq = _geom(0.0004, n)
    good = _geom(0.0010, n)
    short = [100.0, 101.0]
    universe = {"SHORT": short, "GOOD": good}
    ranked = rank_universe(universe, spy, qqq)
    rs_map = {d["ticker"]: d["rs"] for d in ranked}
    assert rs_map["SHORT"] == 0.0
    assert ranked[-1]["ticker"] == "SHORT"


def test_insufficient_sorts_last_among_equals():
    n = 200
    spy = _geom(0.0004, n)
    qqq = _geom(0.0004, n)
    inline = list(spy)  # identical to benchmarks -> rs 0.0 but sufficient
    short = [100.0, 101.0]  # insufficient -> rs 0.0
    universe = {"SHORT": short, "INLINE": inline}
    ranked = rank_universe(universe, spy, qqq)
    rs_map = {d["ticker"]: d["rs"] for d in ranked}
    assert rs_map["SHORT"] == 0.0
    assert rs_map["INLINE"] == 0.0
    assert ranked[-1]["ticker"] == "SHORT"


def test_window_return_none_endpoint_returns_zero():
    assert window_return([100.0, 101.0, None, 103.0, None], 1) == 0.0
    assert window_return([None, 101.0, 102.0, 103.0], 3) == 0.0
    assert window_return([100.0, 101.0, 102.0, 110.0], 3) == 110.0 / 100.0 - 1


def test_rs_and_rank_tolerate_none_entries():
    n = 200
    spy = _geom(0.0004, n)
    qqq = _geom(0.0004, n)
    good = _geom(0.0010, n)
    good_none = list(good)
    good_none[-1] = None
    spy_none = list(spy)
    spy_none[-1] = None
    r = rs_vs_benchmarks(good_none, spy_none, qqq)
    assert -1.0 <= r <= 1.0
    ranked = rank_universe({"G": good_none, "H": good}, spy_none, qqq)
    for d in ranked:
        assert -1.0 <= d["rs"] <= 1.0
