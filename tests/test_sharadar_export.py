"""Hermetic tests for the SHARADAR/SEP bulk-export price source.

Every network call goes through one fake: sharadar_export._http_get.
"""
import datetime
import io
import json
import zipfile
from pathlib import Path

import pandas as pd
import pytest

from ai_sema import month_end_returns, month_end_universe, sharadar_export, universe
from ai_sema.month_end_universe import LISTING_COLUMNS

ROOT = Path(__file__).resolve().parent.parent
LINK = "https://example.invalid/SHARADAR_SEP.zip"
HEADER = "ticker,date,open,high,low,close,volume,closeadj,closeunadj,lastupdated"
DEFAULT_ROWS = (
    "NA,2024-01-02,10.0,11.0,9.5,10.5,1000,10.4,10.5,2024-01-03",
    "AAA,2024-01-03,20.0,,19.0,20.5,2000,20.4,20.5,2024-01-04",
)


def _zip_bytes(rows=DEFAULT_ROWS) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("SHARADAR_SEP.csv", "\n".join((HEADER, *rows)) + "\n")
    return buf.getvalue()


class FakeHttp:
    """Stands in for _http_get: export JSON for EXPORT_URL queries, zip bytes for the link."""

    def __init__(self, status="fresh", rows=DEFAULT_ROWS):
        self.status = status
        self.rows = rows
        self.urls = []

    def __call__(self, url):
        self.urls.append(url)
        if url.startswith(sharadar_export.EXPORT_URL):
            return json.dumps(
                {"datatable_bulk_download": {"file": {"status": self.status, "link": LINK}}}
            ).encode()
        if url == LINK:
            return _zip_bytes(self.rows)
        raise AssertionError(f"unexpected url {url}")

    @property
    def queries(self):
        return [u for u in self.urls if u.startswith(sharadar_export.EXPORT_URL)]


@pytest.fixture
def http(monkeypatch):
    fake = FakeHttp()
    monkeypatch.setattr(sharadar_export, "_http_get", fake)
    monkeypatch.setenv("SHARADAR_API_KEY", "test-key")
    monkeypatch.delenv(sharadar_export.EXPORT_ENV, raising=False)
    return fake


@pytest.fixture
def sleeps(monkeypatch):
    now = [0.0]
    recorded = []

    def fake_sleep(seconds):
        recorded.append(seconds)
        now[0] += sharadar_export.POLL_SECONDS

    monkeypatch.setattr(sharadar_export, "_clock", lambda: now[0])
    monkeypatch.setattr(sharadar_export, "_sleep", fake_sleep)
    return recorded


def test_switch_defaults_off(monkeypatch):
    monkeypatch.delenv(sharadar_export.EXPORT_ENV, raising=False)
    assert sharadar_export.export_enabled() is False
    monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")
    assert sharadar_export.export_enabled() is True


def test_window_spanning_years_refused(http):
    with pytest.raises(ValueError):
        sharadar_export.fetch_window(datetime.date(2023, 12, 1), datetime.date(2024, 1, 31))
    assert http.urls == []


def test_frame_equals_paged_read(http, sleeps):
    header = HEADER.split(",")
    d = datetime.date
    rows = [
        ["NA", d(2024, 1, 2), 10.0, 11.0, 9.5, 10.5, 1000.0, 10.4, 10.5, d(2024, 1, 3)],
        ["AAA", d(2024, 1, 3), 20.0, None, 19.0, 20.5, 2000.0, 20.4, 20.5, d(2024, 1, 4)],
    ]
    expected = pd.DataFrame(rows, columns=header)
    for column in ("date", "lastupdated"):
        expected[column] = expected[column].apply(pd.to_datetime)
    expected.index.name = str(expected.index.name)

    frame = sharadar_export.fetch_window(d(2024, 1, 1), d(2024, 12, 31))

    pd.testing.assert_frame_equal(frame, expected)
    assert frame.loc[0, "ticker"] == "NA"
    assert not frame["ticker"].isna().any()


def test_temp_file_outside_repo_and_removed(http, sleeps, monkeypatch):
    real_read = sharadar_export._read_zip
    seen = []

    def spy(path):
        seen.append((path, path.exists(), path.resolve().is_relative_to(ROOT)))
        return real_read(path)

    monkeypatch.setattr(sharadar_export, "_read_zip", spy)
    sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    path, existed, under_root = seen[0]
    assert existed
    assert not under_root
    assert not path.exists()

    failed = []

    def raising_spy(path):
        failed.append(path)
        raise RuntimeError("boom")

    monkeypatch.setattr(sharadar_export, "_read_zip", raising_spy)
    with pytest.raises(RuntimeError):
        sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    assert not failed[0].exists()


def test_never_ready_refuses_with_provider_error(http, sleeps, monkeypatch, tmp_path):
    http.status = "creating"
    with pytest.raises(RuntimeError, match="not ready"):
        sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    assert sleeps
    assert all(s == sharadar_export.POLL_SECONDS for s in sleeps)

    monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")
    listings = pd.DataFrame(
        [("AAA", "Domestic Common Stock", "Technology", "N", "2026-10-01")],
        columns=list(LISTING_COLUMNS),
    )
    monkeypatch.setattr(universe, "_fetch_table", lambda table, /, **params: listings)
    with pytest.raises(month_end_universe.UniverseBuildError) as info:
        month_end_universe.build_and_save(root=tmp_path, pulled_on=datetime.date(1998, 3, 2))
    assert info.value.reason == "provider-error"
    assert "\n" not in str(info.value)
    assert "test-key" not in str(info.value)


def test_unrecognised_status_refuses(http, sleeps):
    http.status = "weird"
    with pytest.raises(RuntimeError, match="unrecognised"):
        sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    assert sleeps == []


def test_missing_key_refuses_before_network(http, monkeypatch):
    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="No Sharadar API key"):
        sharadar_export.fetch_window(datetime.date(2024, 1, 1), datetime.date(2024, 12, 31))
    assert http.urls == []


def test_one_export_per_year_and_month_slices(http, sleeps, monkeypatch):
    monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")
    http.rows = tuple(
        f"AAA,{day},1,1,1,1,1,1,1,{day}"
        for day in ("2023-11-30", "2023-12-01", "2023-12-29", "2024-01-02")
    )
    d = datetime.date
    sep = sharadar_export.SepMonthPrices()
    nov = sep.month(d(2023, 11, 1), d(2023, 11, 30))
    dec = sep.month(d(2023, 12, 1), d(2023, 12, 31))
    jan = sep.month(d(2024, 1, 1), d(2024, 1, 31))

    assert len(http.queries) == 2

    def days(frame):
        return [t.date().isoformat() for t in frame["date"]]

    assert days(nov) == ["2023-11-30"]
    assert days(dec) == ["2023-12-01", "2023-12-29"]
    assert days(jan) == ["2024-01-02"]


def test_switch_off_uses_paged_read_only(http, monkeypatch):
    sentinel = pd.DataFrame({"ticker": ["AAA"]})
    calls = []

    def fake_fetch(*args, **kwargs):
        calls.append((args, kwargs))
        return sentinel

    monkeypatch.setattr(universe, "_fetch_table", fake_fetch)
    d1, d2 = datetime.date(2024, 3, 1), datetime.date(2024, 3, 31)
    assert month_end_universe.SharadarUniverseProvider().month_prices(d1, d2) is sentinel
    assert month_end_returns.SharadarReturnProvider().month_prices(d1, d2) is sentinel
    expected = ((universe.SEP_TABLE,), {"date": {"gte": d1.isoformat(), "lte": d2.isoformat()}})
    assert calls == [expected, expected]
    assert http.urls == []


def test_switch_on_providers_use_export(http, sleeps, monkeypatch):
    monkeypatch.setenv(sharadar_export.EXPORT_ENV, "1")

    def forbidden(*args, **kwargs):
        raise AssertionError("paged read used with the export on")

    monkeypatch.setattr(universe, "_fetch_table", forbidden)
    d1, d2 = datetime.date(2024, 1, 1), datetime.date(2024, 1, 31)
    first = month_end_universe.SharadarUniverseProvider().month_prices(d1, d2)
    second = month_end_returns.SharadarReturnProvider().month_prices(d1, d2)
    assert len(http.queries) == 2
    assert first["ticker"].tolist() == ["NA", "AAA"]
    assert second["ticker"].tolist() == ["NA", "AAA"]
