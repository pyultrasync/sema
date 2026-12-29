"""Output lock for month_end_returns.build_panel and sharadar_export.fetch_window on synthetic payloads.

The expected JSON under tests/fixtures/ was generated once from unmodified HEAD code and
is compared with exact equality (float tolerance 0); NaN and NaT are encoded as null.
Index, column order, dtype strings and index name are all part of the lock.

Only EXACT duplicate rows are used: _collect picks the last closeadj after
sort_values("date"), which is not a stable sort, so same-date rows with differing
values would lock an unspecified winner.

Every network call goes through one fake per seam: sharadar_export._http_get and
universe._fetch_table.
"""
import io
import json
import urllib.parse
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd
import pytest

from ai_sema import month_end_returns, month_end_universe, sharadar_export, universe

LINK = "https://example.invalid/SHARADAR_SEP.zip"
HEADER = (
    "ticker", "date", "open", "high", "low", "close", "volume", "closeadj", "closeunadj", "lastupdated",
)
SEP_ROWS = (
    # AAA: full history, but its last 2009-12 row is mid-month; one exact duplicate on 2010-01-29.
    "AAA,2009-11-13,10.10,10.40,10.00,10.25,150000,10.37,10.25,2009-11-13",
    "AAA,2009-11-30,10.50,10.90,10.45,10.80,180000,10.93,10.80,2009-11-30",
    "AAA,2009-12-15,11.00,11.20,10.95,11.05,,11.19,11.05,2009-12-15",
    "AAA,2010-01-15,11.30,11.60,11.25,11.45,210000,11.61,11.45,2010-01-15",
    "AAA,2010-01-29,11.10,11.20,10.70,10.85,190000,11.03,10.85,2010-01-29",
    "AAA,2010-01-29,11.10,11.20,10.70,10.85,190000,11.03,10.85,2010-01-29",
    "AAA,2010-02-26,11.50,11.95,11.40,11.90,175000,12.07,11.90,2010-02-26",
    # BBB: history starts in 2010-01; its final 2010-02 row has no closeadj, so 2010-02-25 wins.
    "BBB,2010-01-15,25.00,25.40,24.80,25.20,320000,24.91,25.20,2010-01-15",
    "BBB,2010-01-29,25.30,25.90,25.10,25.75,310000,25.46,25.75,2010-01-29",
    "BBB,2010-02-25,26.10,26.40,25.95,26.33,290000,26.03,26.33,2010-02-25",
    "BBB,2010-02-26,26.35,26.50,26.00,26.12,280000,,26.12,2010-02-26",
    # CCC: delisted, rows only through 2009-12-15.
    "CCC,2009-11-30,4.20,4.35,4.05,4.11,95000,3.97,4.11,2009-11-30",
    "CCC,2009-12-15,3.90,3.95,3.60,3.71,140000,3.58,3.71,2009-12-15",
    # DDD: no rows in 2010-01 (corporate-action gap), resumes 2010-02.
    "DDD,2009-11-30,52.00,52.80,51.70,52.45,60000,51.83,52.45,2009-11-30",
    "DDD,2009-12-31,53.10,53.60,52.90,53.27,58000,52.64,53.27,2009-12-31",
    "DDD,2010-02-26,49.80,50.20,49.10,49.66,72000,49.07,49.66,2010-02-26",
    # ZZZ: in the export but absent from the universe.
    "ZZZ,2009-11-30,7.00,7.10,6.90,7.05,40000,6.98,7.05,2009-11-30",
    "ZZZ,2010-01-29,7.40,7.55,7.30,7.48,,7.41,7.48,2010-01-29",
)
PROXY_ROWS = (
    (month_end_returns.SP500_PROXY, "2009-11-30", 89.73),
    (month_end_returns.SP500_PROXY, "2009-12-31", 91.29),
    (month_end_returns.SP500_PROXY, "2010-01-29", 88.03),
    (month_end_returns.SP500_PROXY, "2010-02-26", 90.81),
    (month_end_returns.NASDAQ100_PROXY, "2009-11-30", 41.87),
    (month_end_returns.NASDAQ100_PROXY, "2010-01-29", 42.39),
    (month_end_returns.NASDAQ100_PROXY, "2010-02-26", 44.17),
)
ACTIVE = "2026-10-30"
UNIVERSE = pd.DataFrame(
    [
        (month, ticker, "Technology", 50.0, 2_000_000.0, last_price_date)
        for month, ticker, last_price_date in (
            ("2009-11", "AAA", ACTIVE),
            ("2009-11", "CCC", "2009-12-15"),
            ("2009-11", "DDD", ACTIVE),
            ("2009-12", "AAA", ACTIVE),
            ("2009-12", "CCC", "2009-12-15"),
            ("2009-12", "DDD", ACTIVE),
            ("2010-01", "AAA", ACTIVE),
            ("2010-01", "BBB", ACTIVE),
            ("2010-02", "AAA", ACTIVE),
            ("2010-02", "BBB", ACTIVE),
            ("2010-02", "DDD", ACTIVE),
        )
    ],
    columns=list(month_end_universe.COLUMNS),
)
MONTHS = [
    (date(2009, 11, 1), date(2009, 11, 30)),
    (date(2009, 12, 1), date(2009, 12, 31)),
    (date(2010, 1, 1), date(2010, 1, 31)),
    (date(2010, 2, 1), date(2010, 2, 28)),
]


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
            lines += [r for r in SEP_ROWS if r.split(",")[1][:4] == self.year]
            buf = io.BytesIO()
            with zipfile.ZipFile(buf, "w") as zf:
                zf.writestr("SHARADAR_SEP.csv", "\n".join(lines) + "\n")
            return buf.getvalue()
        raise AssertionError(f"unexpected url {url}")


def _fetch_table(table, /, **params):
    """Stands in for universe._fetch_table: only the SFP proxy read is allowed, so SEP is never paged."""
    if table != universe.SFP_TABLE:
        raise AssertionError(f"unexpected table {table}")
    window = params["date"]
    rows = [
        r for r in PROXY_ROWS
        if r[0] in params["ticker"] and window["gte"] <= r[1] <= window["lte"]
    ]
    frame = pd.DataFrame(rows, columns=["ticker", "date", "closeadj"])
    frame["date"] = pd.to_datetime(frame["date"])
    return frame


def _no_sleep(seconds):
    raise AssertionError("export polling slept")


@pytest.fixture
def stand_ins(monkeypatch):
    monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, "test-key")
    monkeypatch.setattr(sharadar_export, "_http_get", ExportHttp())
    monkeypatch.setattr(universe, "_fetch_table", _fetch_table)
    monkeypatch.setattr(sharadar_export, "_sleep", _no_sleep)


def _cell(kind, v):
    if kind == "f":
        return None if pd.isna(v) else float(v)
    if kind == "b":
        return bool(v)
    if kind == "M":
        return None if pd.isna(v) else v.isoformat()
    return None if pd.isna(v) else str(v)


def _encode(frame) -> dict:
    """Exact JSON-ready form of a frame: labels, dtypes and column-major cells."""
    return {
        "index": [v if isinstance(v, int) else str(v) for v in frame.index],
        "index_dtype": str(frame.index.dtype),
        "index_name": frame.index.name,
        "columns": [list(c) if isinstance(c, tuple) else c for c in frame.columns],
        "dtypes": [str(d) for d in frame.dtypes],
        "data": [
            [_cell(frame.dtypes.iloc[i].kind, v) for v in frame.iloc[:, i]]
            for i in range(frame.shape[1])
        ],
    }


def _expected(name):
    return json.loads((Path(__file__).parent / "fixtures" / name).read_text())


def test_export_parse_matches_lock(stand_ins):
    for year in (2009, 2010):
        parsed = sharadar_export.fetch_window(date(year, 1, 1), date(year, 12, 31))
        assert _encode(parsed) == _expected("sep_export_parse_lock.json")[str(year)]


def test_return_panel_matches_lock(stand_ins):
    panel = month_end_returns.build_panel(month_end_returns.SharadarReturnProvider(), UNIVERSE, MONTHS)
    assert _encode(panel) == _expected("return_panel_lock.json")["panel"]


def test_extended_panel_matches_lock(stand_ins):
    build = month_end_returns.build_panel
    prior = build(month_end_returns.SharadarReturnProvider(), UNIVERSE[UNIVERSE["month"] <= "2009-12"], MONTHS[:2])
    extended = build(month_end_returns.SharadarReturnProvider(), UNIVERSE, MONTHS[2:], prior)
    assert _encode(extended) == _expected("return_panel_lock.json")["extended"]


def _cell_at(encoded, column, month):
    return encoded["data"][encoded["columns"].index(column)][encoded["index"].index(month)]


def test_lock_covers_edge_cases():
    lock = _expected("return_panel_lock.json")
    panel, extended = lock["panel"], lock["extended"]
    assert not any("ZZZ" in c for c in panel["columns"])
    assert _cell_at(panel, ["adj_close", "stock", "DDD"], "2010-01") is None
    assert _cell_at(panel, ["delisted", "stock", "CCC"], "2009-12") is True
    assert _cell_at(panel, ["return", "stock", "BBB"], "2010-01") is None
    assert _cell_at(panel, ["adj_close", "nasdaq100-proxy", "QQQ"], "2009-12") is None
    assert ["delisted", "stock", "BBB"] in extended["columns"]
    parse = _expected("sep_export_parse_lock.json")["2009"]
    assert None in parse["data"][parse["columns"].index("volume")]
