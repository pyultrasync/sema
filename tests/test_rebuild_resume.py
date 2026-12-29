"""Hermetic tests for the month-end rebuild's --resume download cache."""
import socket
import subprocess
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import (
    month_end_rebuild,
    month_end_returns,
    month_end_universe,
    sharadar_export,
    snapshot_store,
    universe,
)
from ai_sema.cli import cli
from ai_sema.month_end_rebuild import RebuildRefused, rebuild

REPO_ROOT = Path(__file__).resolve().parent.parent
MONTH_END = "2026-09-30"
TODAY = date(2026, 10, 1)
YEARS = range(1998, 2027)
TICKERS = ("AAA", "BBB")
DAYS = (
    date(2026, 7, 15), date(2026, 7, 31), date(2026, 8, 14),
    date(2026, 8, 31), date(2026, 9, 15), date(2026, 9, 30),
)
SEP_COLUMNS = ["ticker", "date", "close", "volume", "closeunadj", "closeadj"]


def _year(y):
    return (date(y, 1, 1), date(y, 12, 31))


class FakeExport:
    """The one sharadar_export.fetch_window fake: records every (first, last) window."""

    def __init__(self):
        self.calls = []
        self.fail_year = None

    def __call__(self, first, last):
        self.calls.append((first, last))
        if first.year == self.fail_year:
            raise RuntimeError(f"export for {first.year} failed")
        rows = [
            (t, pd.Timestamp(d), 50.0, 100_000.0, 50.0, 10.0 + i)
            for i, d in enumerate(DAYS) if d.year == first.year for t in TICKERS
        ]
        frame = pd.DataFrame(rows, columns=SEP_COLUMNS)
        frame["date"] = pd.to_datetime(frame["date"])
        return frame


class FakeTables:
    """The one universe._fetch_table fake: listings and the SFP proxy rows only."""

    def __init__(self):
        self.listings_calls = 0
        self.fail_sfp = False

    def __call__(self, table, /, **params):
        if table == month_end_universe.TICKERS_TABLE:
            self.listings_calls += 1
            return pd.DataFrame(
                [(t, "Domestic Common Stock", "Technology", "N", None) for t in TICKERS],
                columns=list(month_end_universe.LISTING_COLUMNS),
            )
        if table == universe.SFP_TABLE:
            if self.fail_sfp:
                raise RuntimeError("SFP pull failed")
            rows = []
            for i, d in enumerate(DAYS):
                if params["date"]["gte"] <= d.isoformat() <= params["date"]["lte"]:
                    rows.append((month_end_returns.SP500_PROXY, d.isoformat(), 100.0 + i))
                    rows.append((month_end_returns.NASDAQ100_PROXY, d.isoformat(), 200.0 + i))
            return pd.DataFrame(rows, columns=list(month_end_returns.PRICE_COLUMNS))
        raise AssertionError(f"unexpected table {table!r}")


@pytest.fixture
def fakes(monkeypatch):
    def _no_network(*args, **kwargs):
        raise AssertionError("network access attempted")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setenv("AI_SEMA_SHARADAR_EXPORT", "1")
    monkeypatch.setattr(month_end_returns, "_today", lambda: TODAY)
    export, tables = FakeExport(), FakeTables()
    monkeypatch.setattr(sharadar_export, "fetch_window", export)
    monkeypatch.setattr(universe, "_fetch_table", tables)
    return export, tables


def _rebuild(base, resume):
    return rebuild(
        MONTH_END, root=base / "snapshots", download_root=base / "downloads", today=TODAY, resume=resume
    )


def _loaded(base, names):
    return [snapshot_store.load_snapshot(n, base / "snapshots") for n in names]


def _reference(base, fakes):
    """Universe and panel from an uninterrupted resume run under ``base``; resets the fakes."""
    export, tables = fakes
    frames = _loaded(base, _rebuild(base, resume=True))
    export.calls.clear()
    tables.listings_calls = 0
    return frames


def _universes(root):
    prefix = month_end_universe.SNAPSHOT_SOURCE + snapshot_store.NAME_SEPARATOR
    return [n for n in snapshot_store.list_snapshots(root) if n.startswith(prefix)]


def _assert_same(got, want):
    for g, w in zip(got, want):
        pd.testing.assert_frame_equal(g, w)


def test_resume_off_same_calls_no_folder(fakes, tmp_path):
    export, _ = fakes
    _rebuild(tmp_path, resume=False)
    assert export.calls == [_year(y) for y in YEARS] * 2
    assert not (tmp_path / "downloads").exists()


def test_resume_off_same_day_universe_unchanged(fakes, tmp_path):
    snapshot_store.save_snapshot(
        pd.DataFrame({"x": [1]}),
        source=month_end_universe.SNAPSHOT_SOURCE,
        as_of=date(2026, 9, 30),
        pulled_on=TODAY,
        root=tmp_path / "snapshots",
    )
    with pytest.raises(RebuildRefused) as caught:
        _rebuild(tmp_path, resume=False)
    assert caught.value.reason == "build-refused"
    assert "snapshot-exists" in caught.value.detail


def test_universe_failure_then_rerun(fakes, tmp_path):
    export, _ = fakes
    want = _reference(tmp_path / "reference", fakes)
    base = tmp_path / "run"
    cache = base / "downloads" / MONTH_END
    export.fail_year = 2010
    with pytest.raises(RebuildRefused) as caught:
        _rebuild(base, resume=True)
    assert caught.value.reason == "build-refused"
    assert {p.name for p in cache.iterdir()} == {f"{y}.pkl" for y in range(1998, 2010)}
    assert snapshot_store.list_snapshots(base / "snapshots") == []
    export.fail_year = None
    export.calls.clear()
    got = _loaded(base, _rebuild(base, resume=True))
    assert export.calls == [_year(y) for y in range(2010, 2027)]
    _assert_same(got, want)
    assert not cache.exists()


def test_panel_failure_reuses_saved_universe(fakes, tmp_path):
    export, tables = fakes
    want = _reference(tmp_path / "reference", fakes)
    base = tmp_path / "run"
    root = base / "snapshots"
    tables.fail_sfp = True
    with pytest.raises(RebuildRefused) as caught:
        _rebuild(base, resume=True)
    assert caught.value.reason == "build-refused"
    [saved] = _universes(root)
    saved_bytes = (root / f"{saved}{snapshot_store.SNAPSHOT_SUFFIX}").read_bytes()
    tables.fail_sfp = False
    tables.listings_calls = 0
    export.calls.clear()
    names = _rebuild(base, resume=True)
    assert tables.listings_calls == 0
    assert export.calls == []
    assert names[0] == saved
    assert (root / f"{saved}{snapshot_store.SNAPSHOT_SUFFIX}").read_bytes() == saved_bytes
    assert _universes(root) == [saved]
    pd.testing.assert_frame_equal(_loaded(base, names)[1], want[1])


def test_partial_tmp_never_reused(fakes, tmp_path):
    export, _ = fakes
    want = _reference(tmp_path / "reference", fakes)
    base = tmp_path / "run"
    cache = base / "downloads" / MONTH_END
    cache.mkdir(parents=True)
    (cache / "2010.pkl.tmp").write_bytes(b"not a pickle")
    got = _loaded(base, _rebuild(base, resume=True))
    assert _year(2010) in export.calls
    _assert_same(got, want)


@pytest.mark.parametrize(
    "as_of, pulled_on",
    [(date(2026, 9, 30), TODAY - timedelta(days=1)), (date(2026, 8, 31), TODAY)],
    ids=["other-day", "other-month"],
)
def test_other_day_or_month_not_reused(fakes, tmp_path, as_of, pulled_on):
    _, tables = fakes
    planted = snapshot_store.save_snapshot(
        pd.DataFrame({"x": [1]}),
        source=month_end_universe.SNAPSHOT_SOURCE,
        as_of=as_of,
        pulled_on=pulled_on,
        root=tmp_path / "snapshots",
    )
    names = _rebuild(tmp_path, resume=True)
    assert tables.listings_calls > 0
    assert names[0] != planted
    assert set(_universes(tmp_path / "snapshots")) == {planted, names[0]}


def test_success_removes_month_end_folder(fakes, tmp_path):
    _rebuild(tmp_path, resume=True)
    assert not (tmp_path / "downloads" / MONTH_END).exists()


def test_download_root_gitignored():
    relative = month_end_rebuild.DOWNLOAD_ROOT.relative_to(REPO_ROOT)
    assert relative.parts[0] == "state"
    assert not month_end_rebuild.DOWNLOAD_ROOT.is_relative_to(snapshot_store.DEFAULT_ROOT)
    result = subprocess.run(
        ["git", "check-ignore", "-q", str(relative / MONTH_END / "2010.pkl")],
        cwd=REPO_ROOT,
        capture_output=True,
        check=False,
    )
    assert result.returncode == 0


def test_cli_resume_flag(fakes, monkeypatch, tmp_path):
    monkeypatch.setattr(month_end_rebuild, "DOWNLOAD_ROOT", tmp_path / "dl")
    result = CliRunner().invoke(
        cli,
        ["month-end-rebuild", "--month-end", MONTH_END, "--store-root", str(tmp_path / "snapshots"), "--resume"],
    )
    assert result.exit_code == 0, result.output
    assert len([line for line in result.output.splitlines() if line.startswith("saved ")]) == 2
    assert not (tmp_path / "dl" / MONTH_END).exists()
