"""Single-trial score evaluator: hand-computed statistics, haircut, sub-periods and refusals."""
from __future__ import annotations

import dataclasses
import math
import statistics

import numpy as np
import pandas as pd
import pytest

from ai_sema import month_end_returns, score_evaluator, score_trainer

TICKERS = ["A", "B", "C", "D"]
EXACT = 1e-12


def _scores(rows: dict[str, list[float]], tickers=TICKERS) -> pd.Series:
    index = pd.MultiIndex.from_tuples([(m, t) for m in rows for t in tickers], names=["month", "ticker"])
    return pd.Series([v for m in rows for v in rows[m]], index=index, dtype="float64")


def _panel(returns: dict[str, list[float]], delisted: dict[str, list[bool]] | None = None, tickers=TICKERS):
    """('return'|'delisted', 'stock', ticker) columns over realised months, as in test_score_trainer._panel."""
    months = list(returns)
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in tickers])
    rets = pd.DataFrame([returns[m] for m in months], index=months, columns=cols, dtype="float64")
    flags = pd.DataFrame(False, index=months, columns=cols)
    for m, row in (delisted or {}).items():
        flags.loc[m] = row
    return pd.concat({"return": rets, "delisted": flags}, axis=1)


# Formation 2005-01..2005-03. 2005-02: D is delisted when realised (2005-03).
# 2005-03: A and B tie (top-2 takes C then A by ticker); C's realised return is NaN.
SCORES = {
    "2005-01": [4.0, 3.0, 2.0, 1.0],
    "2005-02": [3.0, 4.0, 2.0, 1.0],
    "2005-03": [2.0, 2.0, 3.0, 1.0],
}
RETURNS = {
    "2005-02": [0.04, 0.02, 0.01, -0.02],
    "2005-03": [0.03, -0.01, 0.02, 0.05],
    "2005-04": [0.01, 0.03, np.nan, 0.00],
}
DELISTED = {"2005-03": [False, False, False, True]}
MONTHS = ["2005-01", "2005-02", "2005-03"]


def _evaluate(**kwargs):
    return score_evaluator.evaluate(_scores(SCORES), _panel(RETURNS, DELISTED), top_n=2, cost_bps=20, **kwargs)


def test_hand_computed_statistics(monkeypatch):
    monkeypatch.setenv(score_evaluator.COSTED_BENCHMARK_ENV, "0")  # hand figures below are the uncosted benchmark
    result = _evaluate()
    # 2005-01: ranks agree exactly -> 1.0.
    # 2005-02: score ranks (3,4,2,1), return ranks (4,2,3,1) with D at -0.30 -> 2/5.
    # 2005-03: score ranks (2.5,2.5,4,1), return ranks (3,4,1,2) with C at -0.30 -> -1.5/sqrt(22.5).
    assert list(result.rank_correlation.index) == MONTHS
    assert list(result.rank_correlation) == pytest.approx([1.0, 0.4, -0.31622776601683794], abs=EXACT)
    assert result.rank_correlation_mean == pytest.approx(0.36125741132772066, abs=EXACT)
    assert result.rank_correlation_t == pytest.approx(0.9495386957902074, abs=EXACT)
    # Gross: A,B -> 0.03; B,A -> 0.01; C,A -> (-0.30 + 0.01) / 2 = -0.145.
    # Benchmark: 0.05/4 = 0.0125; (0.03 - 0.01 + 0.02 - 0.30)/4 = -0.065; (0.01 + 0.03 - 0.30 + 0)/4 = -0.065.
    assert list(result.gross_excess.index) == MONTHS
    assert list(result.gross_excess) == pytest.approx([0.0175, 0.075, -0.08], abs=EXACT)
    # Turnover: from cash 1.0; same book 0.0; A,B -> A,C is 1.0. Cost = 0.002 * turnover.
    assert list(result.turnover.index) == MONTHS
    assert list(result.turnover) == pytest.approx([1.0, 0.0, 1.0], abs=EXACT)
    assert result.mean_turnover == pytest.approx(0.6666666666666666, abs=EXACT)
    assert list(result.net_excess.index) == MONTHS
    assert list(result.net_excess) == pytest.approx([0.0155, 0.075, -0.082], abs=EXACT)
    assert result.net_excess_mean == pytest.approx(0.0028333333333333314, abs=EXACT)


def test_missing_or_delisted_held_name_takes_minus_30(monkeypatch):
    monkeypatch.setenv(score_evaluator.COSTED_BENCHMARK_ENV, "0")  # -0.227 below is the uncosted benchmark
    scores = _scores({"2005-01": [4.0, 3.0, 2.0, 1.0]})
    panel = _panel({"2005-02": [0.50, np.nan, 0.10, 0.20]}, {"2005-02": [True, False, False, False]})
    result = score_evaluator.evaluate(scores, panel, top_n=2, cost_bps=20)
    # Held A (delisted) and B (NaN) each -0.30 -> gross -0.30; benchmark (-0.30 - 0.30 + 0.10 + 0.20)/4 = -0.075.
    assert result.gross_excess["2005-01"] == pytest.approx(-0.225, abs=EXACT)
    assert result.net_excess["2005-01"] == pytest.approx(-0.227, abs=EXACT)


def test_default_sub_periods_and_override():
    assert score_evaluator.DEFAULT_SUB_PERIODS == {
        "2004-06": ("2004-01", "2006-12"),
        "2007-09": ("2007-01", "2009-12"),
        "2010-12": ("2010-01", "2012-12"),
    }
    tickers = ["A", "B", "C"]
    month_scores = [3.0, 2.0, 1.0]
    scores = _scores({m: month_scores for m in ("2004-03", "2008-05", "2008-07", "2011-02")}, tickers)
    panel = _panel(
        {
            "2004-04": [0.03, 0.02, 0.01],  # IC 1.0
            "2008-06": [0.03, 0.01, 0.02],  # IC 0.5
            "2008-08": [0.01, 0.02, 0.03],  # IC -1.0
            "2011-03": [0.01, 0.03, 0.02],  # IC -0.5
        },
        tickers=tickers,
    )
    default = score_evaluator.evaluate(scores, panel, top_n=1)
    assert set(default.sub_period_means) == {"2004-06", "2007-09", "2010-12"}
    assert default.sub_period_means["2004-06"] == pytest.approx(1.0, abs=EXACT)
    assert default.sub_period_means["2007-09"] == pytest.approx(-0.25, abs=EXACT)
    assert default.sub_period_means["2010-12"] == pytest.approx(-0.5, abs=EXACT)
    override = score_evaluator.evaluate(scores, panel, top_n=1, sub_periods={"x": ("2008-01", "2008-12")})
    assert list(override.sub_period_means) == ["x"]
    assert override.sub_period_means["x"] == pytest.approx(-0.25, abs=EXACT)


def test_cap_crossing_refused(monkeypatch):
    def _boom(*args, **kwargs):
        raise AssertionError("holding_returns must not run")

    monkeypatch.setattr(score_trainer, "holding_returns", _boom)
    scores = _scores({"2017-11": [4.0, 3.0, 2.0, 1.0], "2017-12": [4.0, 3.0, 2.0, 1.0]})
    panel = _panel({"2017-12": [0.01] * 4, "2018-01": [0.01] * 4})
    with pytest.raises(score_evaluator.EvaluationRefused) as exc:
        score_evaluator.evaluate(scores, panel, top_n=2)
    assert exc.value.reason == "cap-crossing"
    assert "2018-01" in str(exc.value)


def test_bad_input_refused():
    scores, panel = _scores(SCORES), _panel(RETURNS, DELISTED)
    cases = [(scores.to_frame("score"), 2), (scores, 0), (scores, True)]
    for bad_scores, top_n in cases:
        with pytest.raises(score_evaluator.EvaluationRefused) as exc:
            score_evaluator.evaluate(bad_scores, panel, top_n=top_n)
        assert exc.value.reason == "bad-input"


def test_missing_realised_row_refused():
    panel = _panel({m: RETURNS[m] for m in ("2005-02", "2005-03")}, DELISTED)
    with pytest.raises(score_evaluator.EvaluationRefused) as exc:
        score_evaluator.evaluate(_scores(SCORES), panel, top_n=2)
    assert exc.value.reason == "snapshot-lacks-data"
    assert "2005-04" in str(exc.value)


PROXY_KEY = ("return", "sp500-proxy", month_end_returns.SP500_PROXY)
PROXY_RETURNS = [0.02, -0.01, 0.03]


def _proxy_panel(values=PROXY_RETURNS):
    """_panel(RETURNS, DELISTED) plus the sp500 proxy return column on realised months 2005-02..2005-04."""
    panel = _panel(RETURNS, DELISTED)
    panel[PROXY_KEY] = pd.Series(values, index=list(RETURNS), dtype="float64")
    return panel


def test_index_context_hand_computed():
    index_return, index_sharpe = score_evaluator.index_context(MONTHS, _proxy_panel())
    assert index_return == pytest.approx((1.02 * 0.99 * 1.03) - 1, abs=EXACT)
    expected_sharpe = statistics.mean(PROXY_RETURNS) / statistics.stdev(PROXY_RETURNS) * math.sqrt(12)
    assert index_sharpe == pytest.approx(expected_sharpe, abs=EXACT)


def test_index_context_absent_series():
    assert score_evaluator.index_context(MONTHS, _panel(RETURNS, DELISTED)) == (None, None)


def test_index_context_gap_not_filled():
    panel = _proxy_panel([0.02, np.nan, 0.03])
    assert score_evaluator.index_context(MONTHS, panel) == (None, None)


def test_index_context_single_month_sharpe_unavailable():
    index_return, index_sharpe = score_evaluator.index_context(["2005-01"], _proxy_panel())
    assert index_return == pytest.approx(0.02, abs=EXACT)
    assert index_sharpe is None


def test_evaluate_ignores_index_series():
    without = score_evaluator.evaluate(_scores(SCORES), _panel(RETURNS, DELISTED), top_n=2, cost_bps=20)
    with_proxy = score_evaluator.evaluate(_scores(SCORES), _proxy_panel(), top_n=2, cost_bps=20)
    for field in dataclasses.fields(score_evaluator.TrialEvaluation):
        a, b = getattr(without, field.name), getattr(with_proxy, field.name)
        if isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b)
        elif isinstance(a, float):
            assert (math.isnan(a) and math.isnan(b)) or a == b, field.name
        else:
            assert a == b, field.name
