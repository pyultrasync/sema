"""Hermetic tests for the trend backtest's provider boundary: each live pull
is saved as one snapshot and AI_SEMA_SNAPSHOT_PIN serves a saved one
with no provider call. No network, no wall clock, tmp_path roots only."""
from __future__ import annotations

import datetime

import pandas as pd
import pytest

from ai_sema import snapshot_store, universe
from ai_sema import tsmom_backtest as bt

ETFS = ("SPY", "HYG")
START = "2020-01-01"
END = "2020-12-31"
PULLED = datetime.date(2021, 1, 5)
SAVED_NAME = "tsmom-panel__2020-12-31__2021-01-05"

_ROWS = {
    "SPY": [("2020-01-31", 100.0), ("2020-02-28", 101.0), ("2020-03-31", 99.0)],
    "HYG": [("2020-02-28", 50.0), ("2020-03-31", 51.0), ("2020-04-30", 52.0)],
}


def _recording_fetch(calls):
    def fetch(table, ticker=None, date=None):
        calls.append((table, ticker, date))
        return pd.DataFrame(_ROWS[ticker], columns=[universe.SEP_DATE_COL, universe.SFP_CLOSE_COL])

    return fetch


def _raising_fetch(*a, **k):
    raise AssertionError("provider called")


def _clear(monkeypatch):
    monkeypatch.delenv(bt.SNAPSHOT_PIN_ENV, raising=False)


def test_pin_resolves_off_when_unset(monkeypatch):
    _clear(monkeypatch)
    assert bt._pinned_name() is None


def test_store_on_saves_live_pull_under_as_of_and_pull_date(tmp_path, monkeypatch):
    _clear(monkeypatch)
    panel, keys = bt._aligned_monthly_panel(
        ETFS, START, END, fetch_table=_recording_fetch([]), pulled_on=PULLED, snapshot_root=tmp_path
    )
    assert snapshot_store.list_snapshots(tmp_path) == [SAVED_NAME]
    pd.testing.assert_frame_equal(
        snapshot_store.load_snapshot(SAVED_NAME, tmp_path),
        pd.DataFrame(panel, index=keys),
        check_exact=True,
    )


def test_pin_serves_saved_snapshot_with_no_network(tmp_path, monkeypatch):
    _clear(monkeypatch)
    panel, keys = bt._aligned_monthly_panel(
        ETFS, START, END, fetch_table=_recording_fetch([]), pulled_on=PULLED, snapshot_root=tmp_path
    )
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, SAVED_NAME)
    monkeypatch.delenv(universe.PRIMARY_API_KEY_ENV, raising=False)
    monkeypatch.delenv(universe.FALLBACK_API_KEY_ENV, raising=False)
    monkeypatch.setattr(universe, "_fetch_table", _raising_fetch)
    result = bt._aligned_monthly_panel(ETFS, START, END, snapshot_root=tmp_path)
    assert result == (panel, keys)
    assert list(result[0]) == list(panel)
    assert all(type(v) is float for vs in result[0].values() for v in vs)


def test_saving_adds_no_provider_call(tmp_path, monkeypatch):
    _clear(monkeypatch)
    calls = []
    root = tmp_path / "snapshots"
    result = bt._aligned_monthly_panel(
        ETFS, START, END, fetch_table=_recording_fetch(calls), pulled_on=PULLED, snapshot_root=root
    )
    assert calls == [(universe.SFP_TABLE, e, {"gte": START, "lte": END}) for e in ETFS]
    assert result == ({"SPY": [101.0, 99.0], "HYG": [50.0, 51.0]}, ["2020-02", "2020-03"])
    assert snapshot_store.list_snapshots(root) == [SAVED_NAME]


def test_second_pull_same_day_keeps_first_snapshot(tmp_path, monkeypatch):
    _clear(monkeypatch)
    first_fetch = _recording_fetch([])

    def doubled_fetch(table, ticker=None, date=None):
        frame = first_fetch(table, ticker=ticker, date=date)
        frame[universe.SFP_CLOSE_COL] *= 2
        return frame

    def pull(fetch_table, pulled_on):
        panel, _ = bt._aligned_monthly_panel(
            ETFS, START, END, fetch_table=fetch_table, pulled_on=pulled_on, snapshot_root=tmp_path
        )
        return panel

    first = pull(first_fetch, PULLED)
    (held,) = tmp_path.iterdir()
    before = held.read_bytes()
    second = pull(doubled_fetch, PULLED)

    assert first["SPY"] == [101.0, 99.0]
    assert second["SPY"] == [202.0, 198.0]
    assert snapshot_store.list_snapshots(tmp_path) == [SAVED_NAME]
    assert held.read_bytes() == before

    pull(doubled_fetch, PULLED + datetime.timedelta(days=1))
    assert snapshot_store.list_snapshots(tmp_path) == [SAVED_NAME, "tsmom-panel__2020-12-31__2021-01-06"]


def test_missing_pin_raises_named_error_with_no_network(tmp_path, monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, "tsmom-panel__2020-12-31__1999-01-01")
    monkeypatch.setattr(universe, "_fetch_table", _raising_fetch)
    with pytest.raises(snapshot_store.SnapshotNotFoundError):
        bt._aligned_monthly_panel(ETFS, START, END, fetch_table=_raising_fetch, snapshot_root=tmp_path)
