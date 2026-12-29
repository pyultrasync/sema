"""Hermetic tests for the month-end universe build and the universe-snapshot command."""
import os

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import __main__ as ai_sema_main
from ai_sema import month_end_universe, snapshot_store
from ai_sema.cli import cli
from ai_sema.month_end_universe import (
    LISTING_COLUMNS,
    MIN_DOLLAR_VOLUME,
    MIN_UNADJUSTED_PRICE,
    PRICE_COLUMNS,
    SECTOR_UNKNOWN,
)

COMMON = "Domestic Common Stock"


def _listing(ticker, category=COMMON, sector="Technology", isdelisted="N", lastpricedate="2026-10-01"):
    return dict(zip(LISTING_COLUMNS, (ticker, category, sector, isdelisted, lastpricedate)))


def _prices(ticker, start, end, close=50.0, volume=100_000.0, closeunadj=None):
    """Weekly rows for ``ticker`` from start to end (inclusive)."""
    unadj = close if closeunadj is None else closeunadj
    return [
        dict(zip(PRICE_COLUMNS, (ticker, day, close, volume, unadj)))
        for day in pd.date_range(start, end, freq="W-FRI")
    ]


class FakeProvider:
    def __init__(self, listings, prices, listings_error=None):
        self._listings = pd.DataFrame(listings, columns=list(LISTING_COLUMNS))
        self._prices = pd.DataFrame(prices, columns=list(PRICE_COLUMNS))
        self._listings_error = listings_error
        self.calls = []

    def listings(self):
        self.calls.append(("listings",))
        if self._listings_error is not None:
            raise self._listings_error
        return self._listings

    def month_prices(self, first, last):
        self.calls.append(("month_prices", first, last))
        dates = pd.to_datetime(self._prices["date"])
        keep = (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
        return self._prices[keep].reset_index(drop=True)


def _run(monkeypatch, tmp_path, fake):
    monkeypatch.setattr(month_end_universe, "SharadarUniverseProvider", lambda: fake)
    result = CliRunner().invoke(cli, ["universe-snapshot", "--store-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    names = snapshot_store.list_snapshots(tmp_path)
    assert len(names) == 2
    universe_names = [n for n in names if n.split(snapshot_store.NAME_SEPARATOR)[0] == month_end_universe.SNAPSHOT_SOURCE]
    assert len(universe_names) == 1
    return snapshot_store.load_snapshot(universe_names[0], root=tmp_path)


def _months_of(frame, ticker):
    return set(frame.loc[frame["ticker"] == ticker, "month"])


def _in(frame, month, ticker):
    return ((frame["month"] == month) & (frame["ticker"] == ticker)).any()


def test_delisted_name_present_until_last_price_date(monkeypatch, tmp_path):
    fake = FakeProvider(
        [_listing("DEAD", isdelisted="Y", lastpricedate="2005-06-15")],
        _prices("DEAD", "2004-01-01", "2005-06-15"),
    )
    frame = _run(monkeypatch, tmp_path, fake)
    expected = {m.strftime("%Y-%m") for m in pd.period_range("2004-01", "2005-06", freq="M")}
    assert _months_of(frame, "DEAD") == expected


def test_price_and_dollar_volume_floors(monkeypatch, tmp_path):
    low_volume = (MIN_DOLLAR_VOLUME / 50.0) / 2
    prices = (
        _prices("LOWP", "2010-01-01", "2010-01-31")
        + _prices("LOWP", "2010-02-01", "2010-02-28", closeunadj=MIN_UNADJUSTED_PRICE - 1)
        + _prices("LOWP", "2010-03-01", "2010-03-31")
        + _prices("LOWV", "2010-01-01", "2010-01-31")
        + _prices("LOWV", "2010-02-01", "2010-02-28", volume=low_volume)
        + _prices("LOWV", "2010-03-01", "2010-03-31")
    )
    fake = FakeProvider([_listing("LOWP"), _listing("LOWV")], prices)
    frame = _run(monkeypatch, tmp_path, fake)
    assert _months_of(frame, "LOWP") == {"2010-01", "2010-03"}
    assert _months_of(frame, "LOWV") == {"2010-01", "2010-03"}


def test_primary_class_kept_secondary_dropped(monkeypatch, tmp_path):
    fake = FakeProvider(
        [
            _listing("XA", category="Domestic Common Stock Primary Class"),
            _listing("XB", category="Domestic Common Stock Secondary Class"),
        ],
        _prices("XA", "2012-05-01", "2012-05-31") + _prices("XB", "2012-05-01", "2012-05-31"),
    )
    frame = _run(monkeypatch, tmp_path, fake)
    assert _in(frame, "2012-05", "XA")
    assert not _in(frame, "2012-05", "XB")


def test_price_screen_uses_unadjusted_price(monkeypatch, tmp_path):
    prices = _prices("SPLT", "2015-03-01", "2015-03-31", close=25.0, closeunadj=100.0) + _prices(
        "RSPL", "2015-03-01", "2015-03-31", close=30.0, closeunadj=3.0
    )
    fake = FakeProvider([_listing("SPLT"), _listing("RSPL")], prices)
    frame = _run(monkeypatch, tmp_path, fake)
    assert _in(frame, "2015-03", "SPLT")
    assert not _in(frame, "2015-03", "RSPL")
    assert frame.loc[frame["ticker"] == "SPLT", "close_unadj"].tolist() == [100.0]


def test_rows_carry_sector_and_delisted_last_price_date(monkeypatch, tmp_path):
    fake = FakeProvider(
        [
            _listing("LIVE", sector="Healthcare"),
            _listing("NOSEC", sector=""),
            _listing("GONE", sector="Energy", isdelisted="Y", lastpricedate="2001-02-09"),
        ],
        _prices("LIVE", "2000-11-01", "2001-03-31")
        + _prices("NOSEC", "2000-11-01", "2001-03-31")
        + _prices("GONE", "2000-11-01", "2001-02-09"),
    )
    frame = _run(monkeypatch, tmp_path, fake)
    assert not frame.empty
    assert (frame["sector"].str.len() > 0).all()
    assert set(frame.loc[frame["ticker"] == "NOSEC", "sector"]) == {SECTOR_UNKNOWN}
    assert set(frame.loc[frame["ticker"] == "GONE", "last_price_date"]) == {"2001-02-09"}
    assert set(frame.loc[frame["ticker"] == "LIVE", "last_price_date"]) == {""}
    assert set(frame.loc[frame["ticker"] == "NOSEC", "last_price_date"]) == {""}


def test_bare_command_one_line_no_traceback(monkeypatch, capsys):
    for key in list(os.environ):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        ai_sema_main.main(["universe-snapshot"])
    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    text = (captured.out + captured.err).strip()
    assert len(text.splitlines()) == 1
    assert "Traceback" not in text


def test_provider_error_is_one_line(monkeypatch, tmp_path):
    fake = FakeProvider([], [], listings_error=RuntimeError("no key\nmore"))
    monkeypatch.setattr(month_end_universe, "SharadarUniverseProvider", lambda: fake)
    result = CliRunner().invoke(cli, ["universe-snapshot", "--store-root", str(tmp_path)])
    assert result.exit_code != 0
    lines = result.output.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("universe-snapshot: provider-error:")
    assert snapshot_store.list_snapshots(tmp_path) == []
