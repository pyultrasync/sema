"""Hermetic equivalence of the paged SEP read and the bulk export across the snapshot builds.

Every network call goes through one fake per seam: universe._fetch_table and
sharadar_export._http_get. Every snapshot is written under tmp_path.
"""
import datetime
import io
import json
import urllib.parse
import zipfile

import pandas as pd
import pytest

from ai_sema import (
    month_end_returns,
    month_end_universe,
    sharadar_export,
    snapshot_refresh,
    snapshot_store,
    universe,
)

LINK = "https://example.invalid/SHARADAR_SEP.zip"
HEADER = (
    "ticker", "date", "open", "high", "low", "close", "volume", "closeadj", "closeunadj", "lastupdated",
)
DAYS = (
    "1998-01-15", "1998-01-30", "1998-02-13", "1998-02-27",
    "1998-03-13", "1998-03-31", "1998-04-15", "1998-04-30",
)
SEP_ROWS = tuple(
    (ticker, day, base + i, base + i, base + i, base + i, 200000.0, base + i * 0.5, base + i, day)
    for ticker, base in (("NA", 10.0), ("AAA", 20.0))
    for i, day in enumerate(DAYS)
)
LISTINGS = pd.DataFrame(
    [
        ("NA", "Domestic Common Stock", "Technology", "N", "1998-04-30"),
        ("AAA", "Domestic Common Stock Primary Class", "Industrials", "N", "1998-04-30"),
    ],
    columns=list(month_end_universe.LISTING_COLUMNS),
)
PROXY_ROWS = tuple(
    (ticker, day, base + i)
    for ticker, base in (("SPY", 100.0), ("QQQ", 50.0))
    for i, day in enumerate(DAYS)
)


def _in_window(day, window):
    return window["gte"] <= day <= window["lte"]


class PagedRead:
    """Stands in for universe._fetch_table(table, /, **params)."""

    def __init__(self):
        self.sep_calls = []

    def __call__(self, table, /, **params):
        if table == month_end_universe.TICKERS_TABLE:
            return LISTINGS.copy()
        if table == universe.SEP_TABLE:
            self.sep_calls.append(params["date"])
            rows = [r for r in SEP_ROWS if _in_window(r[1], params["date"])]
            frame = pd.DataFrame(rows, columns=list(HEADER))
            frame["date"] = pd.to_datetime(frame["date"])
            frame["lastupdated"] = pd.to_datetime(frame["lastupdated"])
            return frame
        if table == universe.SFP_TABLE:
            tickers = params["ticker"]
            rows = [r for r in PROXY_ROWS if r[0] in tickers and _in_window(r[1], params["date"])]
            frame = pd.DataFrame(rows, columns=["ticker", "date", "closeadj"])
            frame["date"] = pd.to_datetime(frame["date"])
            return frame
        raise AssertionError(f"unexpected table {table}")


class ExportHttp:
    """Stands in for sharadar_export._http_get(url): export JSON for EXPORT_URL queries, zip bytes for LINK."""

    def __init__(self):
        self.urls = []
        self.year = None

    def __call__(self, url):
        self.urls.append(url)
        if url.startswith(sharadar_export.EXPORT_URL):
            query = urllib.parse.parse_qs(urllib.parse.urlsplit(url).query)
            self.year = query["date.gte"][0][:4]
            return json.dumps(
                {"datatable_bulk_download": {"file": {"status": "fresh", "link": LINK}}}
            ).encode()
        if url == LINK:
            lines = [",".join(HEADER)]
            lines += [",".join(str(v) for v in r) for r in SEP_ROWS if r[1][:4] == self.year]
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("SHARADAR_SEP.csv", "\n".join(lines) + "\n")
            return buf.getvalue()
        raise AssertionError(f"unexpected url {url}")


def _no_sleep(seconds):
    raise AssertionError("export polling slept")


@pytest.fixture
def stand_ins(monkeypatch):
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, "test-key")
    paged = PagedRead()
    export = ExportHttp()
    monkeypatch.setattr(universe, "_fetch_table", paged)
    monkeypatch.setattr(sharadar_export, "_http_get", export)
    monkeypatch.setattr(sharadar_export, "_sleep", _no_sleep)
    return paged, export


def _switch(monkeypatch, on: bool):
    if on:
        monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")
    else:
        monkeypatch.delenv(sharadar_export.EXPORT_ENV, raising=False)


def _assert_same(names_off, names_on, root_off, root_on):
    assert names_off == names_on
    for name in names_off:
        pd.testing.assert_frame_equal(
            snapshot_store.load_snapshot(name, root_off),
            snapshot_store.load_snapshot(name, root_on),
        )


def test_universe_build_equivalent(tmp_path, monkeypatch, stand_ins):
    paged, export = stand_ins
    off, on = tmp_path / "off", tmp_path / "on"
    pulled_on = datetime.date(1998, 5, 2)

    _switch(monkeypatch, False)
    name_off = month_end_universe.build_and_save(root=off, pulled_on=pulled_on)
    assert export.urls == []
    paged.sep_calls.clear()

    _switch(monkeypatch, True)
    name_on = month_end_universe.build_and_save(root=on, pulled_on=pulled_on)
    assert paged.sep_calls == []
    assert export.urls != []

    _assert_same([name_off], [name_on], off, on)
    tickers = snapshot_store.load_snapshot(name_on, on)["ticker"]
    assert "NA" in set(tickers)
    assert not tickers.isna().any()


def test_return_panel_build_equivalent(tmp_path, monkeypatch, stand_ins):
    paged, export = stand_ins
    off, on = tmp_path / "off", tmp_path / "on"
    pulled_on = datetime.date(1998, 5, 2)

    _switch(monkeypatch, False)
    for root in (off, on):
        month_end_universe.build_and_save(root=root, pulled_on=pulled_on)
    export.urls.clear()
    paged.sep_calls.clear()

    name_off = month_end_returns.build_and_save(root=off, pulled_on=pulled_on)
    assert export.urls == []
    paged.sep_calls.clear()

    _switch(monkeypatch, True)
    name_on = month_end_returns.build_and_save(root=on, pulled_on=pulled_on)
    assert paged.sep_calls == []

    _assert_same([name_off], [name_on], off, on)
    adj_close = snapshot_store.load_snapshot(name_on, on)["adj_close"]
    assert ("stock", "NA") in adj_close.columns
    assert not adj_close[("stock", "NA")].isna().any()


def test_refresh_equivalent(tmp_path, monkeypatch, stand_ins):
    paged, export = stand_ins
    off, on = tmp_path / "off", tmp_path / "on"
    seeded_on, pulled_on = datetime.date(1998, 3, 2), datetime.date(1998, 5, 2)

    _switch(monkeypatch, False)
    for root in (off, on):
        month_end_universe.build_and_save(root=root, pulled_on=seeded_on)
        month_end_returns.build_and_save(root=root, pulled_on=seeded_on)
    export.urls.clear()
    paged.sep_calls.clear()

    names_off = snapshot_refresh.refresh(root=off, pulled_on=pulled_on)
    assert export.urls == []
    paged.sep_calls.clear()

    _switch(monkeypatch, True)
    names_on = snapshot_refresh.refresh(root=on, pulled_on=pulled_on)
    assert paged.sep_calls == []
    assert export.urls != []

    assert len(names_on) == 2
    _assert_same(names_off, names_on, off, on)
    frame = snapshot_store.load_snapshot(names_on[0], on)
    for month in ("1998-03", "1998-04"):
        assert "NA" in set(frame.loc[frame["month"] == month, "ticker"])
