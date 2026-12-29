"""Hermetic tests for the us-batched / us-free snapshot store and pin paths.

Every provider boundary is monkeypatched, the snapshot root is ``tmp_path``
and the only clock used is ``date.today()`` (symmetrically with the code).
"""

import datetime

import pandas as pd
import pytest

from ai_sema import market_data, snapshot_store
from ai_sema import tsmom_backtest as bt

TODAY = datetime.date.today()


@pytest.fixture(autouse=True)
def _isolated_store(monkeypatch, tmp_path):
    monkeypatch.delenv(bt.SNAPSHOT_PIN_ENV, raising=False)
    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", tmp_path)


def _raise(*args, **kwargs):
    raise AssertionError("provider must not be called")


def _sharadar_fake(calls):
    """Fake ``_sharadar_fetch`` returning rows for every ticker in the chunk."""

    def fake(table, **params):
        chunk = list(params["ticker"])
        calls.append((table, chunk))
        rows = []
        for i, symbol in enumerate(chunk):
            for d, px in (("2024-01-02", 10.0), ("2024-01-03", 11.0)):
                rows.append({"ticker": symbol, "date": d, "closeadj": px + i})
        return pd.DataFrame(rows, columns=["ticker", "date", "closeadj"])

    return fake


def _yf_fake(calls):
    """Fake ``_download_history`` returning a Close column indexed by date."""

    def fake(ticker, period):
        calls.append((ticker, period))
        return pd.DataFrame(
            {"Close": [100.0, 101.5, 99.25]},
            index=pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"]),
        )

    return fake


def test_batched_store_on_saves_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(market_data, "_sharadar_fetch", _sharadar_fake([]))
    market_data.fetch_histories(["AAPL", "^GSPC"])
    name = snapshot_store.snapshot_name("us-batched", TODAY, TODAY)
    assert snapshot_store.list_snapshots(tmp_path) == [name]
    loaded = snapshot_store.load_snapshot(name, tmp_path)
    assert list(loaded.columns) == ["AAPL", "^GSPC"]


def test_batched_pin_replays_without_key_or_network(monkeypatch, tmp_path):
    monkeypatch.setattr(market_data, "_sharadar_fetch", _sharadar_fake([]))
    saved = market_data.fetch_histories(["AAPL", "^GSPC"])
    name = snapshot_store.snapshot_name("us-batched", TODAY, TODAY)

    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, name)
    monkeypatch.setattr(market_data, "_sharadar_fetch", _raise)
    monkeypatch.setattr(market_data, "_download_history", _raise)

    got = market_data.fetch_histories(["^GSPC", "AAPL"])
    assert set(got) == {"^GSPC", "AAPL"}
    for t in got:
        pd.testing.assert_series_equal(saved[t], got[t], check_freq=False)


def test_batched_same_day_batches_merge(monkeypatch, tmp_path):
    monkeypatch.setattr(market_data, "_sharadar_fetch", _sharadar_fake([]))
    market_data.fetch_histories(["MSFT"])
    market_data.fetch_histories(["AAPL"])
    name = snapshot_store.snapshot_name("us-batched", TODAY, TODAY)
    assert snapshot_store.list_snapshots(tmp_path) == [name]
    loaded = snapshot_store.load_snapshot(name, tmp_path)
    assert set(loaded.columns) == {"AAPL", "MSFT"}


def test_free_store_on_saves_snapshot(monkeypatch, tmp_path):
    monkeypatch.setattr(market_data, "_download_history", _yf_fake([]))
    market_data.fetch_index_history("^GSPC")
    name = snapshot_store.snapshot_name("us-free", TODAY, TODAY)
    assert snapshot_store.list_snapshots(tmp_path) == [name]


def test_free_pin_replays_without_key_or_network(monkeypatch, tmp_path):
    monkeypatch.setattr(market_data, "_download_history", _yf_fake([]))
    saved = market_data.fetch_index_history("^GSPC")
    name = snapshot_store.snapshot_name("us-free", TODAY, TODAY)

    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, name)
    monkeypatch.setattr(market_data, "_sharadar_fetch", _raise)
    monkeypatch.setattr(market_data, "_download_history", _raise)

    got = market_data.fetch_index_history("^GSPC")
    pd.testing.assert_series_equal(saved, got, check_freq=False)
    with pytest.raises(ValueError):
        market_data.fetch_index_history("^NDX")


def test_pin_of_other_source_raises_without_provider_call(monkeypatch):
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, "tsmom-panel__2020-12-31__2021-01-05")
    monkeypatch.setattr(market_data, "_sharadar_fetch", _raise)
    monkeypatch.setattr(market_data, "_download_history", _raise)
    with pytest.raises(ValueError):
        market_data.fetch_histories(["AAPL"])
    with pytest.raises(ValueError):
        market_data.fetch_index_history("^GSPC")


def test_saving_adds_no_provider_call(monkeypatch, tmp_path):
    sharadar_calls: list = []
    yf_calls: list = []
    monkeypatch.setattr(market_data, "_sharadar_fetch", _sharadar_fake(sharadar_calls))
    monkeypatch.setattr(market_data, "_download_history", _yf_fake(yf_calls))

    batched = market_data.fetch_histories(["AAPL", "^GSPC"])
    assert set(batched) == {"AAPL", "^GSPC"}
    assert batched["AAPL"].tolist() == [10.0, 11.0]
    assert sharadar_calls == [
        (market_data.SEP_TABLE, ["AAPL"]),
        (market_data.SFP_TABLE, ["SPY"]),
    ]

    free = market_data.fetch_index_history("^GSPC")
    assert free.tolist() == [100.0, 101.5, 99.25]
    assert yf_calls == [("^GSPC", "30d")]

    assert snapshot_store.list_snapshots(tmp_path) == [
        snapshot_store.snapshot_name("us-batched", TODAY, TODAY),
        snapshot_store.snapshot_name("us-free", TODAY, TODAY),
    ]
