"""Hermetic tests for the by-hand month-end snapshot refresh and its command."""
import importlib.util
import os
from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import __main__ as ai_sema_main
from ai_sema import month_end_returns, month_end_universe, snapshot_purge, snapshot_store
from ai_sema.cli import cli

TODAY = date(2026, 10, 1)
SEED_AS_OF = date(2026, 8, 31)
SEED_PULLED_ON = date(2026, 9, 1)
TICKERS = ("AAA", "BBB")
DAYS = ("2026-07-15", "2026-07-31", "2026-08-14", "2026-08-31", "2026-09-15", "2026-09-30")
SEED_MONTHS = [(date(2026, 7, 1), date(2026, 7, 31)), (date(2026, 8, 1), date(2026, 8, 31))]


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
        rows = [(t, d, 50.0, 100_000.0, 50.0) for d in DAYS for t in TICKERS]
        return _within(pd.DataFrame(rows, columns=list(month_end_universe.PRICE_COLUMNS)), first, last)


class FakePanel:
    def __init__(self):
        self.calls = []

    def month_prices(self, first, last):
        self.calls.append(("month_prices", first, last))
        rows = [(t, d, 10.0 + i) for i, d in enumerate(DAYS) for t in TICKERS]
        return _within(pd.DataFrame(rows, columns=list(month_end_returns.PRICE_COLUMNS)), first, last)

    def proxy_prices(self, first, last):
        self.calls.append(("proxy_prices", first, last))
        rows = []
        for i, d in enumerate(DAYS):
            rows.append((month_end_returns.SP500_PROXY, d, 100.0 + i))
            rows.append((month_end_returns.NASDAQ100_PROXY, d, 200.0 + i))
        return _within(pd.DataFrame(rows, columns=list(month_end_returns.PRICE_COLUMNS)), first, last)


def _seed(root):
    universe = month_end_universe.build_universe(FakeUniverse(), SEED_PULLED_ON)
    panel = month_end_returns.build_panel(FakePanel(), universe, SEED_MONTHS)
    for frame, source in (
        (universe, month_end_universe.SNAPSHOT_SOURCE),
        (panel, month_end_returns.SNAPSHOT_SOURCE),
    ):
        snapshot_store.save_snapshot(
            frame, source=source, as_of=SEED_AS_OF, pulled_on=SEED_PULLED_ON, root=root
        )
    return universe, panel


def _bytes(root):
    if not root.is_dir():
        return {}
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())}


def _newest(root, source):
    return snapshot_store.load_snapshot(month_end_returns._newest(source, root), root)


@pytest.fixture
def fakes(monkeypatch):
    universe, panel = FakeUniverse(), FakePanel()
    monkeypatch.setattr(month_end_universe, "SharadarUniverseProvider", lambda: universe)
    monkeypatch.setattr(month_end_returns, "SharadarReturnProvider", lambda: panel)
    monkeypatch.setattr(month_end_returns, "_today", lambda: TODAY)
    return universe, panel


def _run(root):
    return CliRunner().invoke(cli, ["snapshot-refresh", "--store-root", str(root)])


def test_refresh_adds_one_month_through_command(monkeypatch, tmp_path, fakes):
    universe_fake, _ = fakes
    seeded_universe, seeded_panel = _seed(tmp_path)
    seeded_bytes = _bytes(tmp_path)
    for name in [n for n in os.environ if n.startswith("AI_SEMA_")]:
        monkeypatch.delenv(name)
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert len([l for l in result.output.splitlines() if l.startswith("saved ")]) == 2
    for name, data in seeded_bytes.items():
        assert (tmp_path / name).read_bytes() == data
    universe = _newest(tmp_path, month_end_universe.SNAPSHOT_SOURCE)
    assert set(universe["month"]) == {"2026-07", "2026-08", "2026-09"}
    pd.testing.assert_frame_equal(
        universe[universe["month"] <= "2026-08"].reset_index(drop=True), seeded_universe
    )
    panel = _newest(tmp_path, month_end_returns.SNAPSHOT_SOURCE)
    assert list(panel.index) == list(seeded_panel.index) + ["2026-09"]
    pd.testing.assert_frame_equal(
        panel.loc[seeded_panel.index, seeded_panel.columns], seeded_panel
    )
    month_calls = [c[1:] for c in universe_fake.calls if c[0] == "month_prices"]
    assert month_calls == [(date(2026, 9, 1), date(2026, 9, 30))]


def test_second_run_adds_nothing(tmp_path, fakes):
    universe_fake, panel_fake = fakes
    _seed(tmp_path)
    assert _run(tmp_path).exit_code == 0
    names = snapshot_store.list_snapshots(tmp_path)
    before = _bytes(tmp_path)
    universe_fake.calls.clear()
    panel_fake.calls.clear()
    result = _run(tmp_path)
    assert result.exit_code == 0, result.output
    assert "up to date" in result.output
    assert snapshot_store.list_snapshots(tmp_path) == names
    assert _bytes(tmp_path) == before
    assert universe_fake.calls == [] and panel_fake.calls == []


def test_import_makes_no_vendor_call(fakes):
    spec = importlib.util.find_spec("ai_sema.snapshot_refresh")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    universe_fake, panel_fake = fakes
    assert universe_fake.calls == [] and panel_fake.calls == []


def test_purge_removes_everything_refresh_wrote(tmp_path, fakes):
    _seed(tmp_path)
    before = set(snapshot_store.list_snapshots(tmp_path))
    assert _run(tmp_path).exit_code == 0
    saved = set(snapshot_store.list_snapshots(tmp_path)) - before
    assert len(saved) == 2
    result = CliRunner().invoke(
        cli, ["snapshot-purge", "--provider", "sharadar", "--store-root", str(tmp_path)]
    )
    assert result.exit_code == 0, result.output
    for name in saved:
        assert not (tmp_path / f"{name}{snapshot_store.SNAPSHOT_SUFFIX}").exists()


def test_refresh_sources_declared_under_sharadar():
    for source in (month_end_universe.SNAPSHOT_SOURCE, month_end_returns.SNAPSHOT_SOURCE):
        assert snapshot_purge.PROVIDER_BY_SOURCE[source] == snapshot_purge.SHARADAR


def test_no_credentials_one_line(monkeypatch, tmp_path):
    _seed(tmp_path)
    # The universe already holds 2026-09, so the real return provider is the first call made.
    snapshot_store.save_snapshot(
        month_end_universe.build_universe(FakeUniverse(), TODAY),
        source=month_end_universe.SNAPSHOT_SOURCE,
        as_of=date(2026, 9, 30),
        pulled_on=TODAY,
        root=tmp_path,
    )
    monkeypatch.setattr(month_end_returns, "_today", lambda: TODAY)
    for key in ("SHARADAR_API_KEY","NASDAQ_DATA_LINK_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    before = _bytes(tmp_path)
    result = _run(tmp_path)
    assert result.exit_code == 2
    assert len(result.output.splitlines()) == 1
    assert "provider-error" in result.output and "SHARADAR_API_KEY" in result.output
    assert "Traceback" not in result.output
    assert _bytes(tmp_path) == before


def test_no_snapshot_one_line(tmp_path, fakes):
    result = _run(tmp_path)
    assert result.exit_code == 2
    assert len(result.output.splitlines()) == 1
    assert "no-snapshot" in result.output
    assert month_end_universe.SNAPSHOT_SOURCE in result.output
    assert "Traceback" not in result.output
    assert snapshot_store.list_snapshots(tmp_path) == []


def test_module_entry_point(tmp_path):
    with pytest.raises(SystemExit) as caught:
        ai_sema_main.main(["snapshot-refresh", "--store-root", str(tmp_path)])
    assert caught.value.code == 2
