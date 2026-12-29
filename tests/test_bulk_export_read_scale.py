"""One-year SHARADAR/SEP export read: under a wall-clock bound, with HEAD's shape and dtypes.

The scale test reads a synthetic year (TICKERS x DAYS rows in the real SEP layout)
through fetch_window and runs only in the slow tier. The empty-export test locks
HEAD's dtypes for a header-only export and runs in the default tier. The only
network seam is sharadar_export._http_get, faked once per test.
"""
from __future__ import annotations

import datetime
import io
import json
import time
import zipfile

import numpy as np
import pandas as pd
import pytest

from ai_sema import sharadar_export, universe

HEADER = ("ticker", "date", "open", "high", "low", "close", "volume", "closeadj", "closeunadj", "lastupdated")
LINK = "https://example.invalid/SHARADAR_SEP.zip"
TICKERS = 8000
DAYS = 252
ROWS = TICKERS * DAYS
BOUND_SECONDS = 60
FLOAT_COLUMNS = HEADER[2:9]


def _zip_bytes(csv_text: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("SHARADAR_SEP.csv", csv_text)
    return buffer.getvalue()


def _year_csv() -> str:
    """Deterministic synthetic year, ticker-major, in the real 10-column SEP layout."""
    rng = np.random.default_rng(0)
    dates = pd.bdate_range("2024-01-01", "2024-12-31")[:DAYS].strftime("%Y-%m-%d")
    tickers = [f"T{i:05d}" for i in range(TICKERS)]
    date_col = np.tile(np.asarray(dates), TICKERS)
    columns = {"ticker": np.repeat(tickers, DAYS), "date": date_col}
    for column in FLOAT_COLUMNS:
        if column == "volume":
            columns[column] = rng.integers(1_000, 10_000_000, size=ROWS).astype(str)
        else:
            columns[column] = np.round(rng.uniform(1.0, 500.0, size=ROWS), 2)
    columns["lastupdated"] = date_col
    return pd.DataFrame(columns, columns=list(HEADER)).to_csv(index=False)


class _ExportHttp:
    """Fake _http_get: a fresh export reply for the request, the payload for the link."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload

    def __call__(self, url: str) -> bytes:
        if url.startswith(sharadar_export.EXPORT_URL):
            return json.dumps({"datatable_bulk_download": {"file": {"status": "fresh", "link": LINK}}}).encode()
        if url == LINK:
            return self.payload
        raise AssertionError(f"unexpected url {url}")


@pytest.fixture
def stand_ins(monkeypatch):
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, "test-key")

    def _no_sleep(seconds):
        raise AssertionError("export poll should not wait")

    monkeypatch.setattr(sharadar_export, "_sleep", _no_sleep)

    def install(payload: bytes) -> None:
        monkeypatch.setattr(sharadar_export, "_http_get", _ExportHttp(payload))

    return install


def _assert_shape(frame, rows, dtypes):
    assert len(frame) == rows
    assert list(frame.columns) == list(HEADER)
    assert str(frame.index.dtype) == "int64"
    assert frame.index.name == "None"
    assert [str(d) for d in frame.dtypes] == dtypes


def test_one_year_read_under_bound(stand_ins):
    stand_ins(_zip_bytes(_year_csv()))
    start = time.perf_counter()
    frame = sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    elapsed = time.perf_counter() - start
    assert elapsed < BOUND_SECONDS, f"one-year fetch_window took {elapsed:.1f}s, bound {BOUND_SECONDS}s"
    _assert_shape(frame, ROWS, ["str", "datetime64[s]"] + ["float64"] * 7 + ["datetime64[s]"])
    assert frame["ticker"].nunique() == TICKERS
    assert frame["date"].nunique() == DAYS


def test_empty_export_keeps_head_dtypes(stand_ins):
    stand_ins(_zip_bytes(",".join(HEADER) + "\n"))
    frame = sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    _assert_shape(frame, 0, ["str", "str"] + ["float64"] * 7 + ["str"])
