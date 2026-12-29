"""Hermetic tests for the Canadian provider snapshot boundary in canada._fetch_canada_panel.

Temporary roots only; no network, no wall clock.
"""

from __future__ import annotations

import datetime
import types

import pytest

from ai_sema import canada, eodhd, snapshot_store
from ai_sema import tsmom_backtest as bt

SYMS = ["XIU.TO", "IVV.US"]
ASOF = datetime.date(2024, 6, 28)
PULLED = datetime.date(2024, 7, 2)
SAVED_M = "eodhd-canada-m__2024-06-28__2024-07-02"
SAVED_D = "eodhd-canada-d__2024-06-28__2024-07-02"

# Unequal lengths on purpose: the panel is a dict of per-symbol lists, not an aligned frame.
ROWS: dict[str, list[tuple[str, float]]] = {
    "XIU.TO": [("2024-04-30", 31.0), ("2024-05-31", 32.5), ("2024-06-28", 33.25)],
    "IVV.US": [("2024-03-28", 510.0), ("2024-04-30", 505.5), ("2024-05-31", 530.0), ("2024-06-28", 545.75)],
}


def _clear(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(bt.SNAPSHOT_PIN_ENV, raising=False)


def _recording_fetch(calls: list[tuple[str, str, str, str]]):
    def fetch(symbol: str, start: str, end: str, period: str = "d"):
        calls.append((symbol, start, end, period))
        return ROWS[symbol]

    return fetch


def _growing_fetch(growth: float):
    """Fake reply of 30 rising closes, slightly uneven so their volatility is not zero."""
    def fetch(symbol: str, start: str, end: str, period: str = "d"):
        first_day = datetime.date(2022, 1, 1)
        return [
            ((first_day + datetime.timedelta(days=30 * i)).isoformat(), 100.0 * growth**i + 0.1 * (i % 2))
            for i in range(30)
        ]

    return fetch


def _raising(*a, **k):
    raise AssertionError("network called")


def test_store_on_saves_canadian_pull(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _recording_fetch([]))

    panel = canada._fetch_canada_panel(SYMS, ASOF, "m", 900, pulled_on=PULLED, snapshot_root=tmp_path)

    assert snapshot_store.list_snapshots(tmp_path) == [SAVED_M]
    assert {k: list(v) for k, v in snapshot_store.load_snapshot(SAVED_M, tmp_path).items()} == panel


def test_pin_replays_with_no_key_and_no_network(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _recording_fetch([]))
    saved = canada._fetch_canada_panel(SYMS, ASOF, "m", 900, pulled_on=PULLED, snapshot_root=tmp_path)

    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, SAVED_M)
    monkeypatch.delenv(eodhd.EODHD_API_KEY_ENV, raising=False)
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _raising)
    monkeypatch.setattr(eodhd.urllib.request, "urlopen", _raising)

    assert canada._fetch_canada_panel(SYMS, ASOF, "m", 900, snapshot_root=tmp_path) == saved


def test_saving_adds_no_vendor_call(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    calls: list[tuple[str, str, str, str]] = []
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _recording_fetch(calls))

    panel = canada._fetch_canada_panel(SYMS, ASOF, "m", 900, pulled_on=PULLED, snapshot_root=tmp_path)

    start = (ASOF - datetime.timedelta(days=900)).isoformat()
    assert panel == {
        "XIU.TO": [close for _, close in ROWS["XIU.TO"]],
        "IVV.US": [close for _, close in ROWS["IVV.US"]],
    }
    assert calls == [(s, start, "2024-06-28", "m") for s in SYMS]
    assert snapshot_store.list_snapshots(tmp_path) == [SAVED_M]


def test_second_reply_same_day_keeps_first_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    _clear(monkeypatch)
    # Fixed pull date, so a run across midnight cannot make the two calls land on two days.
    fixed_day = types.SimpleNamespace(
        date=types.SimpleNamespace(today=lambda: PULLED), timedelta=datetime.timedelta
    )
    monkeypatch.setattr(canada, "datetime", fixed_day)
    monkeypatch.setattr(canada, "load_canada", lambda: (SYMS, {}))

    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _growing_fetch(1.01))
    first = canada.canada_basket_rows(1000.0, asof=ASOF)
    (held,) = snapshot_store.DEFAULT_ROOT.iterdir()
    before = held.read_bytes()

    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _growing_fetch(1.02))
    second = canada.canada_basket_rows(1000.0, asof=ASOF)

    assert first and second
    assert {r["symbol"]: r["trail_ret"] for r in first} != {r["symbol"]: r["trail_ret"] for r in second}
    assert list(snapshot_store.DEFAULT_ROOT.iterdir()) == [held]
    assert held.read_bytes() == before


def test_next_day_writes_its_own_snapshot(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _recording_fetch([]))

    for pulled_on in (PULLED, PULLED + datetime.timedelta(days=1)):
        canada._fetch_canada_panel(SYMS, ASOF, "m", 900, pulled_on=pulled_on, snapshot_root=tmp_path)

    assert snapshot_store.list_snapshots(tmp_path) == [SAVED_M, "eodhd-canada-m__2024-06-28__2024-07-03"]


def test_fast_and_monthly_names_do_not_collide(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _recording_fetch([]))

    canada._fetch_canada_panel(SYMS, ASOF, "m", 900, pulled_on=PULLED, snapshot_root=tmp_path)
    canada._fetch_canada_panel(SYMS, ASOF, "d", 730, pulled_on=PULLED, snapshot_root=tmp_path)

    assert snapshot_store.list_snapshots(tmp_path) == sorted([SAVED_D, SAVED_M])


def test_pin_from_other_source_raises_with_no_network(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, "tsmom-panel__2024-06-28__2024-07-02")
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _raising)

    with pytest.raises(ValueError):
        canada._fetch_canada_panel(SYMS, ASOF, "m", 900, snapshot_root=tmp_path)


def test_missing_pin_raises_named_error(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    _clear(monkeypatch)
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, SAVED_M)
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _raising)

    with pytest.raises(snapshot_store.SnapshotNotFoundError):
        canada._fetch_canada_panel(SYMS, ASOF, "m", 900, snapshot_root=tmp_path)
