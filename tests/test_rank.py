import re

from ai_sema.rank import (
    VERDICT_T_THRESHOLD,
    _verdict,
    cross_sectional_walk_forward,
    evaluate_ranking,
)
from ai_sema.rank import (
    _pit_slice_return,
    _summarize,
    pit_cross_sectional_walk_forward,
)
from ai_sema.rank import (
    build_bias_comparison,
    format_bias_comparison,
)


def series(drift, n):
    out = [100.0]
    for _ in range(n - 1):
        out.append(out[-1] * (1 + drift))
    return out


def test_outperforming_subset_beats_benchmark():
    """Strategy selecting strong tickers should outperform equal-weight benchmark."""
    history = {
        'A': series(0.004, 200),
        'B': series(0.004, 200),
        'C': series(-0.002, 200),
        'D': series(-0.002, 200),
        'E': series(-0.002, 200),
    }
    spy = series(0.0, 200)
    qqq = series(0.0, 200)

    strategy = cross_sectional_walk_forward(
        history, spy, qqq, top_n=2, train=130, test=20, step=20, cost_bps=0.0
    )
    benchmark = evaluate_ranking(
        history, spy, qqq, top_n_values=(2,), train=130, test=20, step=20, cost_bps=0.0
    )['benchmark']

    assert strategy['pooled_return'] > benchmark['pooled_return']


def test_fold_count_arithmetic():
    """Fold count must equal (L - train - test) // step + 1."""
    L = 210
    train = 130
    test = 20
    step = 20
    expected_folds = (L - train - test) // step + 1  # = 4

    history = {'A': series(0.001, L), 'B': series(0.001, L)}
    spy = series(0.0, L)
    qqq = series(0.0, L)

    result = cross_sectional_walk_forward(
        history, spy, qqq, top_n=2, train=train, test=test, step=step, cost_bps=0.0
    )

    assert result['fold_count'] == expected_folds


def test_higher_cost_never_increases_return():
    """Higher cost_bps must not increase pooled_return or mean_fold_return."""
    history = {'A': series(0.002, 200), 'B': series(0.001, 200)}
    spy = series(0.0, 200)
    qqq = series(0.0, 200)

    net_low = cross_sectional_walk_forward(
        history, spy, qqq, top_n=2, train=130, test=20, step=20, cost_bps=0.0
    )
    net_high = cross_sectional_walk_forward(
        history, spy, qqq, top_n=2, train=130, test=20, step=20, cost_bps=50.0
    )

    assert net_high['pooled_return'] <= net_low['pooled_return']
    assert net_high['mean_fold_return'] <= net_low['mean_fold_return']


def test_insufficient_folds_is_safe():
    """Series shorter than train+test should return safe zero-fold defaults."""
    history = {'A': series(0.001, 10), 'B': series(0.001, 10)}
    spy = series(0.0, 10)
    qqq = series(0.0, 10)

    result = cross_sectional_walk_forward(
        history, spy, qqq, top_n=2, train=130, test=20, step=20, cost_bps=1.0
    )

    assert result['fold_count'] == 0
    assert result['pooled_return'] == 0.0
    assert result['annualized'] == 0.0
    assert result['sharpe'] == 0.0
    assert result['fold_returns'] == []


def test_top_n_clamps_to_universe():
    """top_n > universe size should clamp and not raise."""
    history = {
        'A': series(0.002, 200),
        'B': series(0.001, 200),
        'C': series(0.0, 200),
    }
    spy = series(0.0, 200)
    qqq = series(0.0, 200)

    result_large = cross_sectional_walk_forward(
        history, spy, qqq, top_n=10, train=130, test=20, step=20, cost_bps=0.0
    )
    result_exact = cross_sectional_walk_forward(
        history, spy, qqq, top_n=3, train=130, test=20, step=20, cost_bps=0.0
    )

    assert result_large['fold_count'] > 0
    assert result_large['pooled_return'] == result_exact['pooled_return']


def test_evaluate_ranking_shape():
    """evaluate_ranking should return correct keys and structure."""
    history = {
        'A': series(0.002, 200),
        'B': series(0.001, 200),
        'C': series(0.0, 200),
    }
    spy = series(0.0, 200)
    qqq = series(0.0, 200)

    results = evaluate_ranking(
        history, spy, qqq, top_n_values=(2, 3), train=130, test=20, step=20, cost_bps=1.0
    )

    assert set(results.keys()) >= {2, 3, 'benchmark'}

    expected_keys = {
        'pooled_return',
        'annualized',
        'fold_returns',
        'mean_fold_return',
        'median_fold_return',
        'sharpe',
        'worst_fold_return',
        'fold_count',
    }

    for key in (2, 3, 'benchmark'):
        assert set(results[key].keys()) == expected_keys


def _verdict_results(strat_folds, bench_folds, strat_pooled=1.0, bench_pooled=0.0):
    """Build a minimal results-shaped dict for _verdict (one strategy + benchmark)."""
    return {
        5: {
            'fold_count': len(strat_folds),
            'fold_returns': list(strat_folds),
            'pooled_return': strat_pooled,
        },
        'benchmark': {
            'fold_count': len(bench_folds),
            'fold_returns': list(bench_folds),
            'pooled_return': bench_pooled,
        },
    }


def test_verdict_equal_to_benchmark_is_within_noise():
    folds = [0.01, 0.02, -0.01, 0.03]
    msg = _verdict(_verdict_results(folds, folds))
    assert 'WITHIN NOISE' in msg
    assert 'EXCEEDS' not in msg


def test_verdict_uniform_outperformance_exceeds_noise():
    strat = [0.05, 0.06, 0.055, 0.052, 0.058]
    bench = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg = _verdict(_verdict_results(strat, bench))
    assert 'EXCEEDS' in msg


def test_verdict_single_fold_is_within_noise():
    msg = _verdict(_verdict_results([0.05], [0.0]))
    assert 'WITHIN NOISE' in msg


def test_verdict_uniform_outperformance_positive_t():
    strat = [0.05, 0.06, 0.055, 0.052, 0.058]
    bench = [0.0, 0.0, 0.0, 0.0, 0.0]
    msg = _verdict(_verdict_results(strat, bench))
    match = re.search(r't=(-?\d+\.\d+)', msg)
    assert match is not None
    assert float(match.group(1)) > 0.0


def test_verdict_threshold_constant_is_two():
    assert VERDICT_T_THRESHOLD == 2.0


def test_pit_slice_return_needs_two_observations():
    # invariant (a): None when fewer than 2 non-None observations
    assert _pit_slice_return([]) is None
    assert _pit_slice_return([None]) is None
    assert _pit_slice_return([None, None]) is None
    assert _pit_slice_return([100.0, None]) is None


def test_pit_slice_return_ignores_none_gaps():
    # invariant (b): None gaps are filtered; first->last over observed values
    base = [100.0, 121.0, 110.0]
    gappy = [None, 100.0, None, 121.0, 110.0, None]
    assert _pit_slice_return(base) is not None
    assert _pit_slice_return(base) > 0.0
    assert _pit_slice_return(gappy) == _pit_slice_return(base)


def test_pit_walk_forward_has_summary_keys_plus_pit_keys():
    # invariant (c): result has every _summarize key plus avg_eligible + dropped_selections
    panel = {
        'A': series(0.01, 120),
        'B': series(0.005, 120),
        'C': series(-0.002, 120),
    }
    spy = series(0.0, 120)
    qqq = series(0.0, 120)
    members = {'A', 'B', 'C'}
    result = pit_cross_sectional_walk_forward(
        panel, lambda i: members, spy, qqq,
        top_n=2, train=60, test=20, step=20, cost_bps=0.0,
    )
    for key in _summarize([], 20):
        assert key in result
    assert 'avg_eligible' in result
    assert 'dropped_selections' in result
    assert result['fold_count'] > 0


def test_pit_walk_forward_excludes_non_members_and_gappy_train():
    # invariant (d): only as-of members with gap-free train windows are eligible
    n = 120
    panel = {
        'A': series(0.01, n),
        'B': series(0.005, n),  # excluded by membership callable below
        'G': [None] * 60 + series(0.02, n - 60),  # gap across every train window
    }
    spy = series(0.0, n)
    qqq = series(0.0, n)
    result = pit_cross_sectional_walk_forward(
        panel, lambda i: {'A', 'G'}, spy, qqq,
        top_n=5, train=60, test=20, step=20, cost_bps=0.0,
    )
    # B is never a member; G's train window always contains None -> only A eligible
    assert result['avg_eligible'] == 1.0
    assert isinstance(result['dropped_selections'], int)


def test_pit_walk_forward_no_folds_is_safe():
    # invariant (e): too-short panel yields a well-formed zero summary, no raise
    result = pit_cross_sectional_walk_forward(
        {'A': series(0.01, 10)}, lambda i: {'A'}, series(0.0, 10), series(0.0, 10),
        top_n=5, train=60, test=20, step=20, cost_bps=0.0,
    )
    assert result['fold_count'] == 0
    assert result['avg_eligible'] == 0.0
    assert result['dropped_selections'] == 0


def _bias_results(pooled):
    """survivor/pit-shaped dict keyed by int n, each with a pooled_return."""
    return {n: {'pooled_return': p} for n, p in pooled.items()}


def test_build_bias_comparison_inflation_is_survivor_minus_pit():
    survivor = _bias_results({3: 0.30, 5: 0.20})
    pit = _bias_results({3: 0.10, 5: 0.05})
    comp = build_bias_comparison(survivor, pit, (3, 5))
    for n in (3, 5):
        row = comp['by_top_n'][n]
        assert row['inflation'] == row['survivor_pooled'] - row['pit_pooled']


def test_build_bias_comparison_omits_n_in_only_one_input():
    survivor = _bias_results({3: 0.30, 5: 0.20})
    pit = _bias_results({3: 0.10})
    comp = build_bias_comparison(survivor, pit, (3, 5))
    assert 3 in comp['by_top_n']
    assert 5 not in comp['by_top_n']


def test_build_bias_comparison_never_raises_on_bad_keys():
    survivor = _bias_results({3: 0.30})
    pit = {3: {}, 5: None}  # missing pooled_return / non-dict entry
    comp = build_bias_comparison(survivor, pit, (3, 5, 7))
    assert comp['by_top_n'] == {}
    assert isinstance(comp['note'], str) and comp['note']


def test_format_bias_comparison_rows_note_and_coverage():
    survivor = _bias_results({3: 0.30, 5: 0.20})
    pit = _bias_results({3: 0.10, 5: 0.05})
    comp = build_bias_comparison(survivor, pit, (3, 5))
    out = format_bias_comparison(comp)
    lines = [ln for ln in out.splitlines() if ln.strip()]
    assert any(ln.split() and ln.split()[0] == '3' for ln in lines)
    assert any(ln.split() and ln.split()[0] == '5' for ln in lines)
    assert comp['note'] in out
    assert 'PIT price coverage' not in out
    coverage = {'requested': 10, 'retrieved': 8, 'missing': [], 'coverage_pct': 0.8}
    out_cov = format_bias_comparison(comp, coverage=coverage)
    assert 'PIT price coverage: 8/10' in out_cov


def test_pit_uses_sfp_benchmarks_and_runs(monkeypatch, capsys):
    # invariant (b): --pit sources SPY/QQQ from SFP (not the SEP panel) and runs
    import pandas as pd
    import ai_sema.rank as rank
    from ai_sema import market_data, universe

    n = 120
    monkeypatch.setattr(market_data, "get_tracked_tickers", lambda: ["A", "B", "SPY", "QQQ"])
    monkeypatch.setattr(
        market_data, "fetch_index_history", lambda t, days: pd.Series(series(0.001, n))
    )
    panel = {
        "dates": [str(i) for i in range(n)],
        # NOTE: SPY/QQQ deliberately absent from the SEP panel (the bug scenario)
        "closes": {"A": series(0.004, n), "B": series(-0.001, n)},
        "coverage": {"requested": 2, "retrieved": 2, "missing": [], "coverage_pct": 1.0},
    }
    monkeypatch.setattr(universe, "pit_membership", lambda as_of: {"A", "B"})
    monkeypatch.setattr(universe, "pit_price_panel", lambda tickers, start, end: panel)
    monkeypatch.setattr(
        universe, "fetch_fund_aligned", lambda ticker, dates: series(0.0, len(dates))
    )

    rank.main(["--live", "--pit", "--train", "60", "--test", "20", "--step", "20", "--top-n", "2"])
    out = capsys.readouterr().out
    assert "Survivorship-bias comparison" in out
    assert "PIT price coverage" in out
    assert "unavailable" not in out


def test_pit_all_none_benchmark_skips_with_notice(monkeypatch, capsys):
    # invariant (c): an all-None SFP benchmark skips the comparison with the notice
    import pandas as pd
    import ai_sema.rank as rank
    from ai_sema import market_data, universe

    n = 120
    monkeypatch.setattr(market_data, "get_tracked_tickers", lambda: ["A", "B", "SPY", "QQQ"])
    monkeypatch.setattr(
        market_data, "fetch_index_history", lambda t, days: pd.Series(series(0.001, n))
    )
    panel = {
        "dates": [str(i) for i in range(n)],
        "closes": {"A": series(0.001, n), "B": series(0.001, n)},
        "coverage": {"requested": 2, "retrieved": 2, "missing": [], "coverage_pct": 1.0},
    }
    monkeypatch.setattr(universe, "pit_membership", lambda as_of: {"A", "B"})
    monkeypatch.setattr(universe, "pit_price_panel", lambda tickers, start, end: panel)
    monkeypatch.setattr(
        universe, "fetch_fund_aligned", lambda ticker, dates: [None] * len(dates)
    )

    rank.main(["--live", "--pit", "--train", "60", "--test", "20", "--step", "20", "--top-n", "2"])
    out = capsys.readouterr().out
    assert "PIT comparison needs SPY/QQQ from Sharadar SFP — unavailable" in out
    # the survivor table still printed (header line is present)
    assert "pooled_ret" in out
