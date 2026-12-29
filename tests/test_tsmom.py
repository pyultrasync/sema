from __future__ import annotations

import datetime
import math
import statistics

import pandas as pd
import pytest

from ai_sema import market_data
from ai_sema import tsmom
from ai_sema import universe


# ---------------------------------------------------------------------------
# (a) trend_sign
# ---------------------------------------------------------------------------

def test_trend_sign_monotone_up():
    prices = [float(i) for i in range(1, 15)]
    assert tsmom.trend_sign(prices, 12) == 1.0


def test_trend_sign_monotone_down():
    prices = [14.0 - float(i) for i in range(14)]
    assert tsmom.trend_sign(prices, 12) == -1.0


def test_trend_sign_too_short():
    assert tsmom.trend_sign([1.0, 2.0], 12) is None


def test_trend_sign_nonpositive_denominator():
    # With lookback=12 and len=13, prices[-13] == prices[0] == 0.0 -> None
    prices = [0.0] + [1.0] * 12
    assert tsmom.trend_sign(prices, 12) is None


def test_trend_sign_equal_endpoints():
    prices = [5.0] * 14
    assert tsmom.trend_sign(prices, 12) == 0.0


# ---------------------------------------------------------------------------
# (b) target_weights
# ---------------------------------------------------------------------------

def _full_panel() -> dict[str, list[float]]:
    N = tsmom.DEFAULT_LOOKBACK + tsmom.DEFAULT_VOL_WINDOW + 2
    return {etf: [float(j + 1) for j in range(N)] for etf in tsmom.TSMOM_ETFS}


def test_target_weights_sum_to_one():
    weights = tsmom.target_weights(_full_panel())
    assert sum(abs(w) for w in weights.values()) == pytest.approx(1.0, abs=1e-9)


def test_target_weights_cap_respected():
    weights = tsmom.target_weights(_full_panel())
    assert all(abs(w) <= tsmom.DEFAULT_WEIGHT_CAP + 1e-9 for w in weights.values())


def test_target_weights_sparse_omits_short_etfs():
    N = tsmom.DEFAULT_LOOKBACK + tsmom.DEFAULT_VOL_WINDOW + 2
    included = {"SPY", "TLT", "GLD"}
    prices_by_etf: dict[str, list[float]] = {}
    for etf in tsmom.TSMOM_ETFS:
        if etf in included:
            prices_by_etf[etf] = [float(j + 1) for j in range(N)]
        else:
            prices_by_etf[etf] = [1.0]  # too short
    weights = tsmom.target_weights(prices_by_etf)
    for etf in tsmom.TSMOM_ETFS:
        if etf not in included:
            assert etf not in weights, f"{etf} should be absent from weights"


def test_target_weights_deterministic():
    panel = _full_panel()
    r1 = tsmom.target_weights(panel)
    r2 = tsmom.target_weights(panel)
    assert r1 == r2


# ---------------------------------------------------------------------------
# (c) realized_vol_scale
# ---------------------------------------------------------------------------

def test_realized_vol_scale_too_few_returns():
    assert tsmom.realized_vol_scale([0.01, 0.02, 0.01]) == 1.0


def test_realized_vol_scale_high_vol_scales_down():
    high_vol = [0.1, -0.1] * tsmom.DEFAULT_VOL_WINDOW
    scale = tsmom.realized_vol_scale(high_vol)
    assert scale < 1.0
    assert scale >= 0.0
    assert scale <= tsmom.DEFAULT_LEV_CAP


def test_realized_vol_scale_zero_realized_vol():
    constant = [0.01] * tsmom.DEFAULT_VOL_WINDOW
    assert tsmom.realized_vol_scale(constant) == tsmom.DEFAULT_LEV_CAP


def test_realized_vol_scale_always_bounded():
    for returns in [
        [0.05] * tsmom.DEFAULT_VOL_WINDOW,
        [0.0] * tsmom.DEFAULT_VOL_WINDOW,
        [0.5, -0.5] * tsmom.DEFAULT_VOL_WINDOW,
        list(range(tsmom.DEFAULT_VOL_WINDOW)),
    ]:
        scale = tsmom.realized_vol_scale(returns)
        assert scale >= 0.0
        assert scale <= tsmom.DEFAULT_LEV_CAP


# ---------------------------------------------------------------------------
# (d) RISK-MODEL LOCK — deterministic correlated panel
# ---------------------------------------------------------------------------

def test_risk_model_lock():
    N = 40
    panel: dict[str, list[float]] = {}
    for i, etf in enumerate(tsmom.TSMOM_ETFS):
        panel[etf] = [100.0 + t * 0.3 + (i % 5) * 0.01 * ((t % 3) - 1) for t in range(N)]

    returns_series = tsmom.backtest(panel)
    realized_ann_vol = statistics.pstdev(returns_series) * math.sqrt(tsmom.PERIODS_PER_YEAR)
    bound = tsmom.DEFAULT_TARGET_VOL * tsmom.DEFAULT_LEV_CAP * 1.5
    assert realized_ann_vol <= bound, (
        f"Realized annualized vol {realized_ann_vol:.6f} exceeds bound {bound:.6f}. "
        "Likely a zero-correlation (sum-of-variances) risk-model blowup."
    )


# ---------------------------------------------------------------------------
# (e) book_return — hand-checked cases
# ---------------------------------------------------------------------------

def test_book_return_case1():
    # gross = 0.5*0.02 + 0.5*(-0.01) = 0.005
    # turnover = |1.0*0.5 - 0| + |1.0*0.5 - 0| = 1.0
    # expected = 0.005 - 0.001*1.0 = 0.004
    result = tsmom.book_return(
        weights={"A": 0.5, "B": 0.5},
        asset_returns={"A": 0.02, "B": -0.01},
        prev_weights={},
        cost=0.001,
        scale=1.0,
    )
    assert result == pytest.approx(0.004)


def test_book_return_case2():
    # gross = 2.0 * 0.6 * 0.05 = 0.06
    # turnover = |2.0*0.6 - 0.5| = |1.2 - 0.5| = 0.7
    # expected = 0.06 - 0.002*0.7 = 0.0586
    result = tsmom.book_return(
        weights={"A": 0.6},
        asset_returns={"A": 0.05},
        prev_weights={"A": 0.5},
        cost=0.002,
        scale=2.0,
    )
    assert result == pytest.approx(0.0586)


# ---------------------------------------------------------------------------
# (f) todays_book — monkeypatched universe._fetch_table
# ---------------------------------------------------------------------------

def _make_dates_and_prices():
    # todays_book resamples daily SFP closes to MONTH-END, so the synthetic series must
    # span >= lookback+vol_window distinct months. Emit one date per distinct month.
    N = tsmom.DEFAULT_LOOKBACK + tsmom.DEFAULT_VOL_WINDOW + 5
    prices = [100.0 + j * 0.5 for j in range(N)]
    dates = []
    y, m = 2022, 1
    for _ in range(N):
        dates.append(f"{y}-{m:02d}-15")
        m += 1
        if m > 12:
            m = 1
            y += 1
    return dates, prices


def test_todays_book_normal(monkeypatch):
    dates, prices = _make_dates_and_prices()

    def make_frame(table, **params):
        return pd.DataFrame({
            universe.SEP_DATE_COL: dates,
            universe.SFP_CLOSE_COL: prices,
        })

    monkeypatch.setattr(universe, "_fetch_table", make_frame)
    result = tsmom.todays_book()
    assert isinstance(result, dict)
    tol = 1e-6
    for etf, w in result.items():
        assert abs(w) <= tsmom.DEFAULT_WEIGHT_CAP * tsmom.DEFAULT_LEV_CAP + tol


def test_todays_book_empty_safe(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", lambda *a, **kw: pd.DataFrame())
    with pytest.warns(UserWarning):
        result = tsmom.todays_book()
    assert result == {}


def test_todays_book_deterministic(monkeypatch):
    dates, prices = _make_dates_and_prices()

    def make_frame(table, **params):
        return pd.DataFrame({
            universe.SEP_DATE_COL: dates,
            universe.SFP_CLOSE_COL: prices,
        })

    monkeypatch.setattr(universe, "_fetch_table", make_frame)
    r1 = tsmom.todays_book()
    r2 = tsmom.todays_book()
    assert r1 == r2


def test_todays_book_warn_and_continue_one_empty(monkeypatch):
    dates, prices = _make_dates_and_prices()
    bad_etf = tsmom.TSMOM_ETFS[0]

    def mixed_fetch(table, **params):
        if params.get("ticker") == bad_etf:
            return pd.DataFrame()
        return pd.DataFrame({
            universe.SEP_DATE_COL: dates,
            universe.SFP_CLOSE_COL: prices,
        })

    monkeypatch.setattr(universe, "_fetch_table", mixed_fetch)
    with pytest.warns(UserWarning):
        result = tsmom.todays_book()
    assert bad_etf not in result


def test_todays_book_warn_and_continue_missing_col(monkeypatch):
    dates, _ = _make_dates_and_prices()

    def missing_col_fetch(table, **params):
        return pd.DataFrame({universe.SEP_DATE_COL: dates})  # SFP_CLOSE_COL absent

    monkeypatch.setattr(universe, "_fetch_table", missing_col_fetch)
    with pytest.warns(UserWarning):
        result = tsmom.todays_book()
    assert result == {}


# ---------------------------------------------------------------------------
# (g) todays_book — completed calendar months only, on both price sources
# ---------------------------------------------------------------------------

BUILD_DAYS = [datetime.date(2026, 3, d) for d in (1, 16, 31)]
BOOK_SOURCES = [tsmom.BOOK_PRICE_SOURCE, tsmom.KEYLESS_PRICE_SOURCE]


def _daily_closes(etf, last_day="2026-03-31"):
    """Business-day closes rising into 2026-02, then in 2026-03 far below every earlier close."""
    k = tsmom.TSMOM_ETFS.index(etf)
    days = pd.bdate_range("2023-07-03", last_day)
    closes = [100.0 + 0.3 * i + (k + 1) * ((i // 21) % 3) for i in range(len(days))]
    return pd.Series([c if d < pd.Timestamp("2026-03-01") else 10.0 for d, c in zip(days, closes)], index=days)


def _stub_sources(monkeypatch, last_day="2026-03-31"):
    def paid(table, *, ticker, date):
        s = _daily_closes(ticker, last_day).loc[date["gte"]:date["lte"]]
        return pd.DataFrame({universe.SEP_DATE_COL: s.index, universe.SFP_CLOSE_COL: s.values})

    def keyless(ticker, period):
        return _daily_closes(ticker, last_day).tz_localize("America/New_York").to_frame("Close")

    monkeypatch.setattr(universe, "_fetch_table", paid)
    monkeypatch.setattr(market_data, "_download_history", keyless)


def _book_at_previous_month_end():
    """The book formed from the 30 month-end closes 2023-09 .. 2026-02."""
    panel = {}
    for etf in tsmom.TSMOM_ETFS:
        s = _daily_closes(etf).loc["2023-09-01":"2026-02-28"]
        panel[etf] = s.groupby(s.index.strftime("%Y-%m")).last().tolist()
    assert {len(v) for v in panel.values()} == {30}
    scale = tsmom.realized_vol_scale(tsmom.backtest(panel))
    return {etf: scale * w for etf, w in tsmom.target_weights(panel).items()}


@pytest.mark.parametrize("source", BOOK_SOURCES)
def test_todays_book_same_all_month_and_long_stays_long(monkeypatch, source):
    _stub_sources(monkeypatch)
    expected = _book_at_previous_month_end()
    assert set(expected) == set(tsmom.TSMOM_ETFS)
    for day in BUILD_DAYS:
        book = tsmom.todays_book(asof=day, source=source)
        assert book == expected
        assert all(w > 0 for w in book.values())


@pytest.mark.parametrize("source", BOOK_SOURCES)
def test_todays_book_first_day_without_new_close_counts_previous_month(monkeypatch, source):
    _stub_sources(monkeypatch, last_day="2026-02-27")
    assert tsmom.todays_book(asof=BUILD_DAYS[0], source=source) == _book_at_previous_month_end()


def test_sell_advice_still_counts_the_month_in_progress(monkeypatch):
    _stub_sources(monkeypatch)
    (row,) = tsmom.sell_advice([(10, "SPY")], asof=BUILD_DAYS[1])
    assert row["sell_pct"] == 100.0


# ---------------------------------------------------------------------------
# long_only_basket
# ---------------------------------------------------------------------------

def test_long_only_basket_sums_to_budget_and_drops_shorts():
    book = {"SPY": 0.30, "TLT": 0.20, "GLD": -0.50}  # GLD is short -> excluded
    alloc = tsmom.long_only_basket(book, 10000.0)
    assert set(alloc) == {"SPY", "TLT"}
    assert sum(alloc.values()) == pytest.approx(10000.0, abs=1e-6)
    # weights split 0.30/0.20 -> 60% / 40%
    assert alloc["SPY"] == pytest.approx(6000.0, abs=1e-6)
    assert alloc["TLT"] == pytest.approx(4000.0, abs=1e-6)


def test_long_only_basket_caps_to_top_n():
    book = {"A": 0.5, "B": 0.3, "C": 0.2}
    alloc = tsmom.long_only_basket(book, 1000.0, n=2)
    assert set(alloc) == {"A", "B"}  # top-2 by weight
    assert sum(alloc.values()) == pytest.approx(1000.0, abs=1e-6)


def test_long_only_basket_empty_when_no_longs_or_zero_budget():
    assert tsmom.long_only_basket({"X": -0.5}, 1000.0) == {}
    assert tsmom.long_only_basket({"X": 0.5}, 0.0) == {}


# ---------------------------------------------------------------------------
# trend_sell_fraction
# ---------------------------------------------------------------------------

def test_trend_sell_fraction_grades_by_trend():
    n = tsmom.DEFAULT_LOOKBACK + 1
    up = [100.0] * (n - 1) + [140.0]      # +40% over lookback -> hold
    assert tsmom.trend_sell_fraction(up) == pytest.approx(0.0)
    down = [100.0] * (n - 1) + [60.0]     # -40% -> sell all
    assert tsmom.trend_sell_fraction(down) == pytest.approx(1.0)
    flat = [100.0] * n                    # 0% -> trim half
    assert tsmom.trend_sell_fraction(flat) == pytest.approx(0.5)


def test_trend_sell_fraction_insufficient_history_returns_none():
    assert tsmom.trend_sell_fraction([100.0, 101.0]) is None


def test_sell_advice_grades_holdings(monkeypatch):
    # one ticker trending up, one trending down; monthly span via month-stepped dates
    months = tsmom.DEFAULT_LOOKBACK + 4
    dates = []
    y, m = 2023, 1
    for _ in range(months):
        dates.append(f"{y}-{m:02d}-15")
        m += 1
        if m > 12:
            m, y = 1, y + 1

    def fetch(table, **params):
        tk = params.get("ticker")
        if tk == "UP":
            prices = [100.0 + 3 * j for j in range(months)]   # rising
        elif tk == "DOWN":
            prices = [200.0 - 6 * j for j in range(months)]   # falling
        else:
            return pd.DataFrame()  # no data
        return pd.DataFrame({universe.SEP_DATE_COL: dates, universe.SEP_CLOSE_COL: prices})

    monkeypatch.setattr(universe, "_fetch_table", fetch)
    out = {r["ticker"]: r for r in tsmom.sell_advice([(100, "UP"), (50, "DOWN")])}
    assert out["UP"]["ok"] and out["UP"]["sell_pct"] < 50      # uptrend -> low/zero sell
    assert out["DOWN"]["ok"] and out["DOWN"]["sell_pct"] > 50  # downtrend -> high sell
    assert out["DOWN"]["shares_to_sell"] <= 50
