"""Hermetic tests for the delisting and listing lookups' provider boundary:
each live TICKERS pull is saved as one snapshot and
AI_SEMA_SNAPSHOT_PIN naming that source serves it with no provider call. No network,
no wall clock, tmp_path roots only."""
from __future__ import annotations

import datetime
import socket

import nasdaqdatalink
import pandas as pd
import pytest

from ai_sema import delisting, snapshot_store
from ai_sema import tsmom_backtest as bt
from ai_sema.month_end_universe import LISTING_SOURCE

PULLED = datetime.date(2021, 1, 5)
DELIST_NAME = "delisting-info__2021-01-05__2021-01-05"
LISTING_NAME = "us-listing-metadata__2021-01-05__2021-01-05"

DELIST_FRAME = pd.DataFrame(
    [
        ("AAPL", "N", None, "6 - Mega"),
        ("LEHMQ", "Y", "2008-09-15", "2 - Micro"),
    ],
    columns=["ticker", "isdelisted", "lastpricedate", "scalemarketcap"],
)

LISTING_FRAME = pd.DataFrame(
    [
        ("SMALL1", "Domestic Common Stock", "NASDAQ", "3 - Small"),
        ("MEGA1", "Domestic Common Stock", "NASDAQ", "6 - Mega"),
        ("MICRO1", "Domestic Common Stock", "NYSE", "2 - Micro"),
    ],
    columns=["ticker", "category", "exchange", "scalemarketcap"],
)


def _clear(monkeypatch):
    monkeypatch.delenv(bt.SNAPSHOT_PIN_ENV, raising=False)
    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)


def _network_called(*a, **k):
    raise AssertionError("network called")


def _no_network(monkeypatch):
    monkeypatch.setattr(nasdaqdatalink, "get_table", _network_called)
    monkeypatch.setattr(socket.socket, "connect", _network_called)


def _raising_provider(*a, **k):
    raise AssertionError("provider called")


def test_delisting_store_on_saves_snapshot(monkeypatch, tmp_path):
    _clear(monkeypatch)
    delisting.fetch_delisting_info(
        ["AAPL", "LEHMQ"],
        fetch_tickers=lambda tks: DELIST_FRAME,
        pulled_on=PULLED,
        snapshot_root=tmp_path,
    )
    assert snapshot_store.list_snapshots(tmp_path) == [DELIST_NAME]
    pd.testing.assert_frame_equal(snapshot_store.load_snapshot(DELIST_NAME, tmp_path), DELIST_FRAME)


def test_delisting_pin_replays_without_key_or_network(monkeypatch, tmp_path):
    _clear(monkeypatch)
    saved = delisting.fetch_delisting_info(
        ["AAPL", "LEHMQ"],
        fetch_tickers=lambda tks: DELIST_FRAME,
        pulled_on=PULLED,
        snapshot_root=tmp_path,
    )
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, DELIST_NAME)
    _no_network(monkeypatch)
    replayed = delisting.fetch_delisting_info(["AAPL", "LEHMQ"], snapshot_root=tmp_path)
    assert replayed == saved


def test_listing_store_on_saves_snapshot(monkeypatch, tmp_path):
    _clear(monkeypatch)
    delisting.stored_lookup(LISTING_SOURCE, lambda: LISTING_FRAME, PULLED, tmp_path)
    assert snapshot_store.list_snapshots(tmp_path) == [LISTING_NAME]
    pd.testing.assert_frame_equal(snapshot_store.load_snapshot(LISTING_NAME, tmp_path), LISTING_FRAME)


def test_listing_pin_replays_without_key_or_network(monkeypatch, tmp_path):
    _clear(monkeypatch)
    saved = delisting.stored_lookup(LISTING_SOURCE, lambda: LISTING_FRAME, PULLED, tmp_path)
    assert saved["ticker"].tolist() == ["SMALL1", "MEGA1", "MICRO1"]
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, LISTING_NAME)
    _no_network(monkeypatch)
    replayed = delisting.stored_lookup(LISTING_SOURCE, _raising_provider, snapshot_root=tmp_path)
    pd.testing.assert_frame_equal(replayed, saved)


def test_second_delisting_fetch_same_day_keeps_first_snapshot(monkeypatch, tmp_path):
    _clear(monkeypatch)
    changed = DELIST_FRAME.copy()
    changed.loc[changed["ticker"] == "AAPL", "isdelisted"] = "Y"
    calls = []

    def fetch(tks):
        calls.append(list(tks))
        return DELIST_FRAME if len(calls) == 1 else changed

    def lookup(pulled_on):
        return delisting.fetch_delisting_info(
            ["AAPL", "LEHMQ"], fetch_tickers=fetch, pulled_on=pulled_on, snapshot_root=tmp_path
        )

    first = lookup(PULLED)
    (held,) = tmp_path.iterdir()
    before = held.read_bytes()
    second = lookup(PULLED)

    assert first["AAPL"]["isdelisted"] is False
    assert second["AAPL"]["isdelisted"] is True
    assert calls == [["AAPL", "LEHMQ"]] * 2
    assert snapshot_store.list_snapshots(tmp_path) == [DELIST_NAME]
    assert held.read_bytes() == before

    lookup(PULLED + datetime.timedelta(days=1))
    assert snapshot_store.list_snapshots(tmp_path) == [DELIST_NAME, "delisting-info__2021-01-06__2021-01-06"]


def test_pin_for_other_source_is_ignored(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, "tsmom-panel__2020-12-31__2021-01-05")
    delist_calls = []
    listing_calls = []

    def delist_fetch(tks):
        delist_calls.append(list(tks))
        return DELIST_FRAME

    def listing_fetch():
        listing_calls.append(True)
        return LISTING_FRAME

    delisting.fetch_delisting_info(
        ["AAPL", "LEHMQ"], fetch_tickers=delist_fetch, pulled_on=PULLED, snapshot_root=tmp_path
    )
    delisting.stored_lookup(LISTING_SOURCE, listing_fetch, PULLED, tmp_path)
    assert delist_calls == [["AAPL", "LEHMQ"]]
    assert listing_calls == [True]
    assert snapshot_store.list_snapshots(tmp_path) == [DELIST_NAME, LISTING_NAME]


def test_missing_pinned_snapshot_raises_without_provider_call(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, DELIST_NAME)
    with pytest.raises(snapshot_store.SnapshotNotFoundError):
        delisting.fetch_delisting_info(
            ["AAPL", "LEHMQ"], fetch_tickers=_raising_provider, snapshot_root=tmp_path
        )
    assert snapshot_store.list_snapshots(tmp_path) == []
