"""Offline, network-free checks of the monthly TSMOM backtest.

The backtest runs on month-end prices generated here from a fixed seed, and its figures on them
are pinned, so a change in the calculation fails. They say nothing about trading performance.
"""
import random

import pytest

from ai_sema import tsmom
from ai_sema import tsmom_backtest as bt

PINNED = {
    "sharpe": 1.1399992347519436,
    "t_stat": 3.589941879438615,
    "max_drawdown": -0.1023236837024154,
    "ann_return": 0.11276909288758485,
    "n_periods": 119,
}


def _synthetic_panel() -> dict[str, list[float]]:
    """120 month-end closes per ETF from a fixed seed, in the shape backtest_stats takes.

    Each ETF's drift changes sign every 24 months, and part of every move is shared by all ETFs.
    """
    rng = random.Random(20260630)  # Mersenne Twister; only random() is used, its sequence is stable
    shared = [2.0 * rng.random() - 1.0 for _ in range(120)]
    panel = {}
    for j, etf in enumerate(tsmom.TSMOM_ETFS):
        closes = [100.0]
        for t in range(1, 120):
            drift = 0.01 if ((t + 5 * j) // 24) % 2 == 0 else -0.01
            noise = (0.02 + 0.005 * j) * (shared[t] + 2.0 * rng.random() - 1.0)
            closes.append(closes[-1] * (1.0 + drift + noise))
        panel[etf] = closes
    return panel


def test_compute_stats_hand_checked():
    # constant +1% per period: zero variance -> sharpe/t defined as 0.0; geometric ann return
    r = [0.01] * 12
    s = bt.compute_stats(r, periods_per_year=12)
    assert s["n_periods"] == 12
    assert s["sharpe"] == 0.0 and s["t_stat"] == 0.0  # zero variance guard
    assert s["max_drawdown"] == 0.0  # monotile increasing -> no drawdown
    assert s["ann_return"] == pytest.approx((1.01 ** 12) ** (12 / 12) - 1.0, rel=1e-9)


def test_compute_stats_positive_mean_has_positive_sharpe_and_t():
    r = [0.02, -0.01, 0.03, 0.00, 0.01, -0.005, 0.02, 0.01]
    s = bt.compute_stats(r, periods_per_year=12)
    assert s["sharpe"] > 0.0
    assert s["t_stat"] > 0.0
    assert s["max_drawdown"] <= 0.0


def test_compute_stats_degenerate():
    assert bt.compute_stats([])["n_periods"] == 0
    assert bt.compute_stats([0.01])["sharpe"] == 0.0


def test_aligned_panel_intersects_months_with_injected_fetch():
    import pandas as pd

    # two ETFs with different inception; alignment must keep only common months
    def fake_fetch(table, ticker, date):
        if ticker == "SPY":
            rows = [("2020-01-31", 100.0), ("2020-02-28", 101.0), ("2020-03-31", 99.0)]
        else:  # HYG starts a month later
            rows = [("2020-02-28", 50.0), ("2020-03-31", 51.0), ("2020-04-30", 52.0)]
        return pd.DataFrame(rows, columns=["date", "closeadj"])

    panel, keys = bt._aligned_monthly_panel(("SPY", "HYG"), "2020-01-01", "2020-12-31", fetch_table=fake_fetch)
    assert keys == ["2020-02", "2020-03"]  # intersection only
    assert len(panel["SPY"]) == len(panel["HYG"]) == 2
    assert panel["SPY"] == [101.0, 99.0]
    assert panel["HYG"] == [50.0, 51.0]


def test_synthetic_panel_is_deterministic():
    assert _synthetic_panel() == _synthetic_panel()


def test_backtest_stats_pinned_on_synthetic_panel():
    panel = _synthetic_panel()
    # every ETF's trend turns, so the pinned book goes both long and short
    for closes in panel.values():
        signs = {tsmom.trend_sign(closes[: t + 1]) for t in range(tsmom.DEFAULT_LOOKBACK, len(closes))}
        assert signs == {1.0, -1.0}
    # calculation pins on made-up prices, not evidence of performance
    assert bt.backtest_stats(panel) == pytest.approx(PINNED, rel=1e-9)
