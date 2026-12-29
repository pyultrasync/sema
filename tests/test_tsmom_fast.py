from __future__ import annotations

import pandas as pd
import pytest

from ai_sema import tsmom_fast
from ai_sema import universe


# ---------------------------------------------------------------------------
# (b) _fast_target_weights — pure, water-fill cap over FAST_ETFS
# ---------------------------------------------------------------------------
def _rising(n: int, step: float = 0.5, base: float = 100.0) -> list[float]:
    return [base + j * step for j in range(n)]


def test_fast_target_weights_sum_to_one():
    n = tsmom_fast.FAST_LOOKBACK + tsmom_fast.FAST_VOL_WINDOW + 5
    prices_by_etf = {etf: _rising(n) for etf in tsmom_fast.FAST_ETFS}
    w = tsmom_fast._fast_target_weights(prices_by_etf)
    assert abs(sum(abs(x) for x in w.values()) - 1.0) < 1e-9


def test_fast_target_weights_cap_respected():
    n = tsmom_fast.FAST_LOOKBACK + tsmom_fast.FAST_VOL_WINDOW + 5
    prices_by_etf = {etf: _rising(n) for etf in tsmom_fast.FAST_ETFS}
    # make one ETF nearly flat (tiny vol) -> huge inverse-vol weight -> must be capped
    prices_by_etf["SPY"] = [100.0 + j * 0.001 for j in range(n)]
    w = tsmom_fast._fast_target_weights(prices_by_etf)
    tol = 1e-9
    assert all(abs(x) <= tsmom_fast.FAST_WEIGHT_CAP + tol for x in w.values())
    assert abs(w["SPY"]) == pytest.approx(tsmom_fast.FAST_WEIGHT_CAP, abs=1e-6)


def test_fast_target_weights_deterministic():
    n = tsmom_fast.FAST_LOOKBACK + tsmom_fast.FAST_VOL_WINDOW + 5
    prices_by_etf = {etf: _rising(n) for etf in tsmom_fast.FAST_ETFS}
    assert tsmom_fast._fast_target_weights(prices_by_etf) == tsmom_fast._fast_target_weights(prices_by_etf)


# ---------------------------------------------------------------------------
# (c) todays_fast_book / fast_basket_rows — monkeypatched universe._fetch_table
# ---------------------------------------------------------------------------
def _daily_frame(table, **params):
    n = tsmom_fast.FAST_LOOKBACK + tsmom_fast.FAST_VOL_WINDOW + 30
    prices = _rising(n)
    dates = [f"2024-{(j // 28) % 12 + 1:02d}-{(j % 28) + 1:02d}" for j in range(n)]
    return pd.DataFrame({universe.SEP_DATE_COL: dates, universe.SFP_CLOSE_COL: prices})


def test_todays_fast_book_normal(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", _daily_frame)
    book = tsmom_fast.todays_fast_book()
    assert isinstance(book, dict) and book
    tol = 1e-6
    cap = tsmom_fast.FAST_WEIGHT_CAP * tsmom_fast.FAST_LEV_CAP + tol
    for w in book.values():
        assert abs(w) <= cap


def test_todays_fast_book_empty_safe(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", lambda *a, **kw: pd.DataFrame())
    with pytest.warns(UserWarning):
        book = tsmom_fast.todays_fast_book()
    assert book == {}


def test_todays_fast_book_deterministic(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", _daily_frame)
    assert tsmom_fast.todays_fast_book() == tsmom_fast.todays_fast_book()


def test_fast_basket_rows_allocates_and_attaches_holds(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", _daily_frame)
    budget = 10000.0
    rows = tsmom_fast.fast_basket_rows(budget)
    assert rows  # all-rising series -> every ETF is a long
    assert abs(sum(r["amount"] for r in rows) - budget) < 1e-6
    for r in rows:
        assert set(r) == {"ticker", "amount", "pct", "cluster", "trail_ret", "hold_days"}
        assert r["hold_days"] is None
        assert r["cluster"] == tsmom_fast.FAST_CLUSTER[r["ticker"]]
    # sorted by descending cash
    amounts = [r["amount"] for r in rows]
    assert amounts == sorted(amounts, reverse=True)


def test_fast_basket_rows_empty_budget(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", _daily_frame)
    assert tsmom_fast.fast_basket_rows(0.0) == []


def test_fast_basket_rows_no_data_safe(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", lambda *a, **kw: pd.DataFrame())
    with pytest.warns(UserWarning):
        rows = tsmom_fast.fast_basket_rows(10000.0)
    assert rows == []


# ---------------------------------------------------------------------------
# (d) the monthly module is untouched — fast constants are distinct
# ---------------------------------------------------------------------------
def test_fast_universe_supersets_macro_17():
    from ai_sema import tsmom
    assert set(tsmom.TSMOM_ETFS).issubset(set(tsmom_fast.FAST_ETFS))
    assert len(tsmom_fast.FAST_ETFS) == 41
    assert set(tsmom_fast.FAST_CLUSTER) == set(tsmom_fast.FAST_ETFS)
