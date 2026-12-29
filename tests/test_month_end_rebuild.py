"""Hermetic tests for the by-hand month-end rebuild and its command."""
import socket
from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import __main__ as ai_sema_main
from ai_sema import month_end_returns, month_end_universe, snapshot_store
from ai_sema.cli import cli
from ai_sema.month_end_rebuild import RebuildRefused

TODAY = date(2026, 10, 1)
MONTH_END = "2026-09-30"
FIRST_DAY = date(2026, 7, 1)
TICKERS = ("AAA", "BBB")
DAYS = ("2026-07-15", "2026-07-31", "2026-08-14", "2026-08-31", "2026-09-15", "2026-09-30")


def _within(frame, first, last):
    dates = pd.to_datetime(frame["date"])
    keep = (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
    return frame[keep].reset_index(drop=True)


class FakeUniverse:
    def __init__(self):
        self.calls = []

    def listings(self):
        self.calls.append(("listings",))
        return pd.DataFrame(
            [(t, "Domestic Common Stock", "Technology", "N", None) for t in TICKERS],
            columns=list(month_end_universe.LISTING_COLUMNS),
        )

    def month_prices(self, first, last):
        self.calls.append(("month_prices", first, last))
        if last < FIRST_DAY:
            return pd.DataFrame()
        rows = [(t, d, 50.0, 100_000.0, 50.0) for d in DAYS for t in TICKERS]
        return _within(pd.DataFrame(rows, columns=list(month_end_universe.PRICE_COLUMNS)), first, last)


class FakePanel:
    def __init__(self):
        self.calls = []

    def month_prices(self, first, last):
        self.calls.append(("month_prices", first, last))
        if last < FIRST_DAY:
            return pd.DataFrame()
        rows = [(t, d, 10.0 + i) for i, d in enumerate(DAYS) for t in TICKERS]
        return _within(pd.DataFrame(rows, columns=list(month_end_returns.PRICE_COLUMNS)), first, last)

    def proxy_prices(self, first, last):
        self.calls.append(("proxy_prices", first, last))
        if last < FIRST_DAY:
            return pd.DataFrame()
        rows = []
        for i, d in enumerate(DAYS):
            rows.append((month_end_returns.SP500_PROXY, d, 100.0 + i))
            rows.append((month_end_returns.NASDAQ100_PROXY, d, 200.0 + i))
        return _within(pd.DataFrame(rows, columns=list(month_end_returns.PRICE_COLUMNS)), first, last)


def _no_network(*args, **kwargs):
    raise AssertionError("network access attempted in a hermetic test")


def _bytes(root):
    if not root.is_dir():
        return {}
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())}


def _sources(root):
    return [n.split(snapshot_store.NAME_SEPARATOR)[0] for n in snapshot_store.list_snapshots(root)]


@pytest.fixture(autouse=True)
def hermetic(monkeypatch):
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(month_end_universe, "SharadarUniverseProvider", FakeUniverse)
    monkeypatch.setattr(month_end_returns, "SharadarReturnProvider", FakePanel)
    monkeypatch.setattr(month_end_returns, "_today", lambda: TODAY)
    monkeypatch.setenv("AI_SEMA_SHARADAR_EXPORT", "1")


@pytest.fixture
def builders(monkeypatch):
    calls = []
    for label, module in (("universe", month_end_universe), ("panel", month_end_returns)):
        original = module.build_and_save

        def recorder(*args, _label=label, _original=original, **kwargs):
            calls.append(_label)
            return _original(*args, **kwargs)

        monkeypatch.setattr(module, "build_and_save", recorder)
    return calls


def _run(root, *args):
    return CliRunner().invoke(cli, ["month-end-rebuild", *args, "--store-root", str(root)])


def test_one_run_saves_universe_then_panel(tmp_path, builders):
    result = _run(tmp_path, "--month-end", MONTH_END)
    assert result.exit_code == 0, result.output
    assert builders == ["universe", "panel"]
    names = snapshot_store.list_snapshots(tmp_path)
    assert len(names) == 3
    by_source = {n.split(snapshot_store.NAME_SEPARATOR)[0]: n for n in names}
    universe = by_source[month_end_universe.SNAPSHOT_SOURCE]
    panel = by_source[month_end_returns.SNAPSHOT_SOURCE]
    assert by_source[month_end_universe.LISTING_SOURCE].split(snapshot_store.NAME_SEPARATOR)[1] == MONTH_END
    for name in (universe, panel):
        assert name.split(snapshot_store.NAME_SEPARATOR)[1] == MONTH_END
    assert result.output.splitlines() == [f"saved {universe}", f"saved {panel}"]
    assert snapshot_store.load_snapshot(panel, tmp_path).index[-1] == "2026-09"


@pytest.mark.parametrize("month_end", ["2026-08-31", "2026-10-31"])
def test_wrong_month_refused_before_any_build(tmp_path, builders, month_end):
    result = _run(tmp_path, "--month-end", month_end)
    assert result.exit_code == 2
    assert len(result.output.splitlines()) == 1
    assert "wrong-month" in result.output and "2026-09" in result.output
    assert builders == []
    assert snapshot_store.list_snapshots(tmp_path) == []


@pytest.mark.parametrize("args", [(), ("--month-end", "2026-09"), ("--month-end", "20260930")])
def test_bad_month_end_refused(tmp_path, builders, args):
    result = _run(tmp_path, *args)
    assert result.exit_code == 2
    assert "bad-month-end" in result.output
    assert builders == []


def test_existing_panel_refused_before_any_build(tmp_path, builders):
    snapshot_store.save_snapshot(
        pd.DataFrame({"x": [1.0]}),
        source=month_end_returns.SNAPSHOT_SOURCE,
        as_of=date(2026, 8, 31),
        pulled_on=date(2026, 9, 1),
        root=tmp_path,
    )
    before = _bytes(tmp_path)
    result = _run(tmp_path, "--month-end", MONTH_END)
    assert result.exit_code == 2
    assert "panel-exists" in result.output
    assert builders == []
    assert _bytes(tmp_path) == before


@pytest.mark.parametrize("value", [None, "0"])
def test_export_off_refused_before_any_build(monkeypatch, tmp_path, builders, value):
    if value is None:
        monkeypatch.delenv("AI_SEMA_SHARADAR_EXPORT", raising=False)
    else:
        monkeypatch.setenv("AI_SEMA_SHARADAR_EXPORT", value)
    result = _run(tmp_path, "--month-end", MONTH_END)
    assert result.exit_code == 2
    assert "export-off" in result.output and "AI_SEMA_SHARADAR_EXPORT" in result.output
    assert builders == []
    assert snapshot_store.list_snapshots(tmp_path) == []


def test_universe_saving_nothing_stops_panel(monkeypatch, tmp_path, builders):
    def saves_nothing(*args, **kwargs):
        builders.append("universe")
        return "us-month-end-universe__2026-09-30__2026-10-01"

    monkeypatch.setattr(month_end_universe, "build_and_save", saves_nothing)
    result = _run(tmp_path, "--month-end", MONTH_END)
    assert result.exit_code == 2
    assert "no-new-universe" in result.output
    assert "panel" not in builders
    assert month_end_returns.SNAPSHOT_SOURCE not in _sources(tmp_path)


def test_universe_refusal_stops_panel(monkeypatch, tmp_path, builders):
    def vendor_down(self):
        raise RuntimeError("vendor down")

    monkeypatch.setattr(FakeUniverse, "listings", vendor_down)
    result = _run(tmp_path, "--month-end", MONTH_END)
    assert result.exit_code == 2
    assert "build-refused" in result.output and "provider-error" in result.output
    assert "panel" not in builders
    assert snapshot_store.list_snapshots(tmp_path) == []


def test_module_entry_point(monkeypatch, tmp_path):
    monkeypatch.delenv("AI_SEMA_SHARADAR_EXPORT", raising=False)
    with pytest.raises(SystemExit) as caught:
        ai_sema_main.main(
            ["month-end-rebuild", "--month-end", MONTH_END, "--store-root", str(tmp_path)]
        )
    assert caught.value.code == 2


def test_refusal_reasons_enforced():
    with pytest.raises(ValueError):
        RebuildRefused("bogus", "x")
