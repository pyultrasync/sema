"""Hermetic tests for the listing-metadata copy saved with the month-end universe."""
import datetime

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import month_end_universe, snapshot_store
from ai_sema.cli import cli
from ai_sema.month_end_universe import (
    LISTING_COLUMNS,
    LISTING_METADATA_COLUMNS,
    LISTING_SOURCE,
    PRICE_COLUMNS,
    build_universe,
    load_listing_metadata,
)

FAKE_LISTING_COLUMNS = LISTING_COLUMNS + ("firstpricedate",)
PULLED_ON = datetime.date(1998, 3, 2)
AS_OF = datetime.date(1998, 2, 28)

LISTINGS = [
    ("LIVE", "Domestic Common Stock", "Technology", "N", "2026-10-01", "1990-01-02"),
    ("DEAD", "Domestic Common Stock", "Energy", "Y", "1998-02-27", "1985-06-03"),
    ("ETFX", "ETF", "", "N", "2026-10-01", "1995-03-01"),
]


def _prices():
    rows = []
    for ticker, _, _, _, _, _ in LISTINGS:
        for day in pd.date_range("1998-01-01", "1998-02-28", freq="W-FRI"):
            rows.append(dict(zip(PRICE_COLUMNS, (ticker, day, 50.0, 1_000_000.0, 50.0))))
    return rows


class FakeProvider:
    def __init__(self):
        self._listings = pd.DataFrame(
            [dict(zip(FAKE_LISTING_COLUMNS, row)) for row in LISTINGS],
            columns=list(FAKE_LISTING_COLUMNS),
        )
        self._prices = pd.DataFrame(_prices(), columns=list(PRICE_COLUMNS))
        self.calls = []

    def listings(self):
        self.calls.append(("listings",))
        return self._listings

    def month_prices(self, first, last):
        self.calls.append(("month_prices", first, last))
        dates = pd.to_datetime(self._prices["date"])
        keep = (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
        return self._prices[keep].reset_index(drop=True)


def _build(monkeypatch, tmp_path, fake):
    return month_end_universe.build_and_save(lambda: fake, root=tmp_path, pulled_on=PULLED_ON)


def _expected_listing_frame(fake):
    return fake._listings.reindex(columns=list(LISTING_METADATA_COLUMNS)).reset_index(drop=True)


def _dir_bytes(root):
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())}


def test_build_writes_listing_copy_keyed_to_as_of(monkeypatch, tmp_path):
    fake = FakeProvider()
    _build(monkeypatch, tmp_path, fake)
    names = snapshot_store.list_snapshots(tmp_path)
    expected = snapshot_store.snapshot_name(LISTING_SOURCE, AS_OF, PULLED_ON)
    assert expected in names
    listing_names = [n for n in names if n.split(snapshot_store.NAME_SEPARATOR)[0] == LISTING_SOURCE]
    assert listing_names == [expected]
    assert listing_names[0].split(snapshot_store.NAME_SEPARATOR)[1] == "1998-02-28"
    assert [c for c in fake.calls if c[0] == "listings"] == [("listings",)]


def test_read_back_equal_per_listing(monkeypatch, tmp_path):
    fake = FakeProvider()
    _build(monkeypatch, tmp_path, fake)
    name, frame = load_listing_metadata(AS_OF, tmp_path)
    assert name == snapshot_store.snapshot_name(LISTING_SOURCE, AS_OF, PULLED_ON)
    assert list(frame.columns) == list(LISTING_METADATA_COLUMNS)
    by_ticker = frame.set_index("ticker")
    for ticker, category, _, _, lastpricedate, firstpricedate in LISTINGS:
        assert by_ticker.loc[ticker, "category"] == category
        assert by_ticker.loc[ticker, "lastpricedate"] == lastpricedate
        assert by_ticker.loc[ticker, "firstpricedate"] == firstpricedate
    pd.testing.assert_frame_equal(frame, _expected_listing_frame(fake))


def test_newest_pull_wins_and_missing_refused(tmp_path):
    fake = FakeProvider()
    frame = _expected_listing_frame(fake)
    for pulled_on in (datetime.date(1998, 3, 2), datetime.date(1998, 3, 5)):
        snapshot_store.save_snapshot(
            frame, source=LISTING_SOURCE, as_of=AS_OF, pulled_on=pulled_on, root=tmp_path
        )
    name, loaded = load_listing_metadata(AS_OF, tmp_path)
    assert name == snapshot_store.snapshot_name(LISTING_SOURCE, AS_OF, datetime.date(1998, 3, 5))
    pd.testing.assert_frame_equal(loaded, frame)
    with pytest.raises(snapshot_store.SnapshotNotFoundError):
        load_listing_metadata(datetime.date(1998, 1, 31), tmp_path)
    with pytest.raises(TypeError):
        load_listing_metadata("1998-02-28", tmp_path)


def test_command_reads_back(monkeypatch, tmp_path):
    _build(monkeypatch, tmp_path, FakeProvider())
    name, _ = load_listing_metadata(AS_OF, tmp_path)
    runner = CliRunner()
    ok = runner.invoke(cli, ["listing-metadata", "--as-of", "1998-02-28", "--store-root", str(tmp_path)])
    assert ok.exit_code == 0, ok.output
    assert ok.output.strip() == f"{name} rows=3"
    for args in (["--as-of", "1998-2-28"], []):
        bad = runner.invoke(cli, ["listing-metadata", *args, "--store-root", str(tmp_path)])
        assert bad.exit_code == 2
        lines = bad.output.strip().splitlines()
        assert len(lines) == 1
        assert lines[0].startswith("listing-metadata: ")


def test_universe_unchanged_by_copy(monkeypatch, tmp_path):
    universe_name = _build(monkeypatch, tmp_path, FakeProvider())
    assert universe_name.split(snapshot_store.NAME_SEPARATOR)[0] == month_end_universe.SNAPSHOT_SOURCE
    saved = snapshot_store.load_snapshot(universe_name, tmp_path)
    expected = build_universe(FakeProvider(), PULLED_ON)
    assert not expected.empty
    pd.testing.assert_frame_equal(saved, expected)
