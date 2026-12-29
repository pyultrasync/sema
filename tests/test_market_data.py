import pandas as pd
import pytest

from ai_sema import market_data


def _fixture_frame() -> pd.DataFrame:
    """A minimal yfinance-shaped frame: a 'Close' column indexed by date."""
    return pd.DataFrame(
        {"Close": [100.0, 101.5, 99.25]},
        index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
    )


def test_fetch_index_history_returns_close_series(monkeypatch):
    monkeypatch.setattr(
        market_data, "_download_history", lambda ticker, period: _fixture_frame()
    )
    series = market_data.fetch_index_history("^GSPC", lookback_days=3)
    assert isinstance(series, pd.Series)
    assert list(series) == [100.0, 101.5, 99.25]
    assert series.name == "^GSPC"


def test_fetch_index_history_passes_period(monkeypatch):
    captured = {}

    def fake_download(ticker, period):
        captured["ticker"] = ticker
        captured["period"] = period
        return _fixture_frame()

    monkeypatch.setattr(market_data, "_download_history", fake_download)
    market_data.fetch_index_history("^IXIC", lookback_days=14)
    assert captured == {"ticker": "^IXIC", "period": "14d"}


def test_get_tracked_tickers_default(monkeypatch):
    monkeypatch.delenv(market_data.TICKERS_ENV_VAR, raising=False)
    assert market_data.get_tracked_tickers() == list(market_data.DEFAULT_TICKERS)


def test_default_tickers_combine_indices_and_stocks(monkeypatch):
    monkeypatch.delenv(market_data.TICKERS_ENV_VAR, raising=False)
    tickers = market_data.get_tracked_tickers()
    # indices still present, and a healthy roster of major stocks added
    assert {"^GSPC", "^IXIC", "AAPL", "MSFT", "NVDA", "BRK-B"} <= set(tickers)
    assert len(tickers) >= 25


def test_get_tracked_tickers_from_env(monkeypatch):
    monkeypatch.setenv(market_data.TICKERS_ENV_VAR, "^IXIC, ^GSPC ,")
    assert market_data.get_tracked_tickers() == ["^IXIC", "^GSPC"]


def test_fetch_index_history_rejects_nonpositive_lookback():
    with pytest.raises(ValueError):
        market_data.fetch_index_history("^GSPC", lookback_days=0)


def test_fetch_index_history_empty_frame_raises(monkeypatch):
    monkeypatch.setattr(
        market_data, "_download_history", lambda ticker, period: pd.DataFrame()
    )
    with pytest.raises(ValueError):
        market_data.fetch_index_history("^GSPC")


def _sharadar_frame(rows):
    """Build a SEP/SFP-shaped frame from (ticker, date_str, closeadj) rows."""
    return pd.DataFrame(
        {
            market_data.SHARADAR_TICKER_COL: [r[0] for r in rows],
            market_data.SHARADAR_DATE_COL: [r[1] for r in rows],
            market_data.SHARADAR_CLOSE_COL: [r[2] for r in rows],
        }
    )


def test_index_symbol_fetches_etf_proxy_from_sfp(monkeypatch):
    calls = []

    def fake_fetch(table, **params):
        calls.append((table, params))
        return _sharadar_frame(
            [("SPY", "2024-01-03", 470.0), ("SPY", "2024-01-02", 469.0)]
        )

    monkeypatch.setattr(market_data, "_sharadar_fetch", fake_fetch)
    out = market_data.fetch_histories(["^GSPC"])
    assert "^GSPC" in out
    assert isinstance(out["^GSPC"], pd.Series)
    # proxy SPY was requested against the SFP fund table
    assert calls[0][0] == market_data.SFP_TABLE
    assert calls[0][1]["ticker"] == ["SPY"]


def test_stock_symbol_fetches_from_sep(monkeypatch):
    calls = []

    def fake_fetch(table, **params):
        calls.append((table, params))
        return _sharadar_frame(
            [("AAPL", "2024-01-02", 185.0), ("AAPL", "2024-01-03", 187.0)]
        )

    monkeypatch.setattr(market_data, "_sharadar_fetch", fake_fetch)
    out = market_data.fetch_histories(["AAPL"])
    assert "AAPL" in out
    assert calls[0][0] == market_data.SEP_TABLE
    assert calls[0][1]["ticker"] == ["AAPL"]


def test_returned_series_is_ascending_by_date(monkeypatch):
    # rows supplied out of order; result must be sorted ascending
    monkeypatch.setattr(
        market_data,
        "_sharadar_fetch",
        lambda table, **params: _sharadar_frame(
            [
                ("AAPL", "2024-01-04", 3.0),
                ("AAPL", "2024-01-02", 1.0),
                ("AAPL", "2024-01-03", 2.0),
            ]
        ),
    )
    out = market_data.fetch_histories(["AAPL"])
    series = out["AAPL"]
    assert list(series.index) == sorted(series.index)
    assert list(series) == [1.0, 2.0, 3.0]


def test_large_request_is_chunked(monkeypatch):
    tickers = [f"T{n:03d}" for n in range(150)]
    calls = []

    def fake_fetch(table, **params):
        chunk = params["ticker"]
        calls.append(chunk)
        return _sharadar_frame(
            [(sym, "2024-01-02", 10.0) for sym in chunk]
        )

    monkeypatch.setattr(market_data, "_sharadar_fetch", fake_fetch)
    out = market_data.fetch_histories(tickers)
    # 150 SEP symbols -> 2 chunked calls of <= 100
    assert len(calls) >= 2
    assert all(len(chunk) <= 100 for chunk in calls)
    assert len(out) == 150


def test_ticker_with_no_rows_is_omitted(monkeypatch):
    # frame returns only AAPL rows; MSFT has none -> omitted
    monkeypatch.setattr(
        market_data,
        "_sharadar_fetch",
        lambda table, **params: _sharadar_frame(
            [("AAPL", "2024-01-02", 185.0)]
        ),
    )
    out = market_data.fetch_histories(["AAPL", "MSFT"])
    assert "AAPL" in out
    assert "MSFT" not in out


def test_sharadar_fetch_missing_key_raises(monkeypatch):
    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        market_data._sharadar_fetch(market_data.SEP_TABLE, ticker=["AAPL"])
