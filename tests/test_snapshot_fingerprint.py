"""Hermetic tests for the read-only snapshot-fingerprint listing and command."""

import datetime
import hashlib

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import month_end_returns, month_end_universe, snapshot_store
from ai_sema.cli import cli
from ai_sema.snapshot_fingerprint import (
    BAD_NAME,
    NOT_A_FRAME,
    UNREADABLE,
    FingerprintRefused,
    fingerprint,
    fingerprints,
    missing_tickers,
    render,
)

UNIVERSE_SOURCE = month_end_universe.SNAPSHOT_SOURCE
PANEL_SOURCE = month_end_returns.SNAPSHOT_SOURCE
AS_OF = datetime.date(2026, 9, 30)


def _universe() -> pd.DataFrame:
    rows = [
        ("2026-08", "AAA"),
        ("2026-08", "BBB"),
        ("2026-09", "AAA"),
        ("2026-09", "BBB"),
        ("2026-09", "CCC"),
    ]
    return pd.DataFrame(
        {
            "month": [m for m, _ in rows],
            "ticker": [t for _, t in rows],
            "sector": ["Tech"] * 5,
            "close_unadj": [10.0, 20.0, 11.0, 21.0, 30.0],
            "dollar_volume": [1e6] * 5,
            "last_price_date": ["2026-08-31"] * 2 + ["2026-09-30"] * 3,
        }
    )


def _panel(stock_tickers=("AAA", "CCC")) -> pd.DataFrame:
    keys = [("adj_close", "stock", t) for t in stock_tickers]
    keys.append(("adj_close", "sp500-proxy", "BBB"))
    columns = pd.MultiIndex.from_tuples(keys)
    data = [[float(i + j) for j in range(len(keys))] for i in range(3)]
    return pd.DataFrame(data, index=["2026-07", "2026-08", "2026-09"], columns=columns)


def _save(data, source, pulled_on, root) -> str:
    return snapshot_store.save_snapshot(
        data, source=source, as_of=AS_OF, pulled_on=pulled_on, root=root
    )


def _pair(root) -> tuple[str, str]:
    universe = _save(_universe(), UNIVERSE_SOURCE, datetime.date(2026, 10, 14), root)
    panel = _save(_panel(), PANEL_SOURCE, datetime.date(2026, 10, 15), root)
    return universe, panel


def _path(root, name):
    return root / f"{name}{snapshot_store.SNAPSHOT_SUFFIX}"


def test_listing_fields(tmp_path):
    universe, panel = _pair(tmp_path)
    rows = fingerprints(tmp_path)
    assert [r.name for r in rows] == sorted([universe, panel])
    by_name = {r.name: r for r in rows}
    u = by_name[universe]
    assert (u.source, u.as_of, u.pulled_on) == (UNIVERSE_SOURCE, "2026-09-30", "2026-10-14")
    assert (u.first_month, u.last_month, u.rows, u.error) == ("2026-08", "2026-09", 5, "")
    assert u.sha256 == hashlib.sha256(_path(tmp_path, universe).read_bytes()).hexdigest()
    p = by_name[panel]
    assert (p.first_month, p.last_month, p.rows) == ("2026-07", "2026-09", 3)


def test_hash_deterministic_and_byte_sensitive(tmp_path):
    universe, _ = _pair(tmp_path)
    first = fingerprint(universe, tmp_path).sha256
    assert fingerprint(universe, tmp_path).sha256 == first
    path = _path(tmp_path, universe)
    data = bytearray(path.read_bytes())
    data[-1] ^= 1
    path.write_bytes(bytes(data))
    assert fingerprint(universe, tmp_path).sha256 != first


def test_unreadable_reported_not_skipped(tmp_path):
    (tmp_path / "x__2026-01-31__2026-02-01.pkl").write_bytes(b"")
    pd.to_pickle([1, 2], tmp_path / "y__2026-01-31__2026-02-01.pkl")
    pd.to_pickle(_universe(), tmp_path / "odd.pkl")
    valid = _save(_universe(), UNIVERSE_SOURCE, datetime.date(2026, 10, 14), tmp_path)
    rows = fingerprints(tmp_path)
    assert len(rows) == 4
    errors = {r.name: r.error for r in rows}
    assert errors == {
        "x__2026-01-31__2026-02-01": UNREADABLE,
        "y__2026-01-31__2026-02-01": NOT_A_FRAME,
        "odd": BAD_NAME,
        valid: "",
    }
    for r in rows:
        if r.error in (UNREADABLE, NOT_A_FRAME):
            assert r.rows is None
            assert r.sha256
    assert any("error=unreadable" in line for line in render(rows, tmp_path))


def test_missing_tickers_reports_absent(tmp_path):
    universe, panel = _pair(tmp_path)
    assert missing_tickers(universe, panel, tmp_path) == ["BBB"]
    full = _save(
        _panel(("AAA", "BBB", "CCC")), PANEL_SOURCE, datetime.date(2026, 10, 16), tmp_path
    )
    assert missing_tickers(universe, full, tmp_path) == []


def test_missing_tickers_refusals(tmp_path):
    universe, panel = _pair(tmp_path)
    unheld = snapshot_store.snapshot_name(PANEL_SOURCE, AS_OF, datetime.date(2026, 1, 1))
    for u_name, p_name in [(universe, unheld), (panel, panel), (universe, universe)]:
        with pytest.raises(FingerprintRefused) as caught:
            missing_tickers(u_name, p_name, tmp_path)
        assert caught.value.reason == "snapshot-missing"
    flat = _save(
        pd.DataFrame({"AAA": [1.0]}, index=["2026-09"]),
        PANEL_SOURCE,
        datetime.date(2026, 10, 17),
        tmp_path,
    )
    with pytest.raises(FingerprintRefused) as caught:
        missing_tickers(universe, flat, tmp_path)
    assert caught.value.reason == "snapshot-lacks-data"


def test_cli_lists_and_reports(tmp_path):
    universe, panel = _pair(tmp_path)
    run = CliRunner().invoke(
        cli,
        ["snapshot-fingerprint", "--store-root", str(tmp_path), "--universe", universe, "--panel", panel],
    )
    assert run.exit_code == 0, run.output
    assert universe in run.output and panel in run.output
    assert fingerprint(universe, tmp_path).sha256 in run.output
    assert "missing BBB" in run.output

    run = CliRunner().invoke(
        cli, ["snapshot-fingerprint", "--store-root", str(tmp_path), "--universe", universe]
    )
    assert run.exit_code == 2
    assert "usage" in run.output

    empty = tmp_path / "empty"
    run = CliRunner().invoke(cli, ["snapshot-fingerprint", "--store-root", str(empty)])
    assert run.exit_code == 0, run.output
    assert "no snapshots under" in run.output


def test_cli_writes_nothing(tmp_path):
    universe, panel = _pair(tmp_path)

    def state():
        return {
            str(p.relative_to(tmp_path)): (p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(tmp_path.rglob("*"))
        }

    before = state()
    run = CliRunner().invoke(
        cli,
        ["snapshot-fingerprint", "--store-root", str(tmp_path), "--universe", universe, "--panel", panel],
    )
    assert run.exit_code == 0, run.output
    assert state() == before
