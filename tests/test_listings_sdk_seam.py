"""Hermetic SDK-seam tests: the listings pull and build_universe reach nasdaqdatalink.get_table.

Only nasdaqdatalink.get_table is replaced; universe._fetch_table runs unmodified,
so a call that cannot bind (e.g. a ``table`` filter colliding with the datatable
argument) fails here instead of being hidden by a higher-level fake.
"""

import datetime
import socket

import nasdaqdatalink
import pandas as pd

from ai_sema import month_end_universe, universe

PULLED = datetime.date(1998, 3, 15)
LISTINGS = pd.DataFrame(
    [("AAA", "Domestic Common Stock", "Technology", "N", None)],
    columns=list(month_end_universe.LISTING_COLUMNS),
)
JAN_PRICES = pd.DataFrame(
    [("AAA", "1998-01-30", 10.0, 200_000, 10.0)],
    columns=list(month_end_universe.PRICE_COLUMNS),
)


def _seam(monkeypatch):
    monkeypatch.delenv(universe.FALLBACK_API_KEY_ENV, raising=False)
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, "test-key")
    monkeypatch.setattr(nasdaqdatalink.ApiConfig, "api_key", None)

    def no_network(*args, **kwargs):
        raise AssertionError("network called")

    monkeypatch.setattr(socket.socket, "connect", no_network)
    calls = []

    def fake_get_table(datatable_code, **options):
        calls.append((datatable_code, options))
        if datatable_code == month_end_universe.TICKERS_TABLE:
            return LISTINGS
        if options.get("date", {}).get("gte") == "1998-01-01":
            return JAN_PRICES
        return pd.DataFrame()

    monkeypatch.setattr(nasdaqdatalink, "get_table", fake_get_table)
    return calls


def test_listings_request_reaches_sdk_with_table_filter(monkeypatch):
    calls = _seam(monkeypatch)
    frame = month_end_universe.SharadarUniverseProvider().listings()
    assert calls == [("SHARADAR/TICKERS", {"paginate": True, "table": "SEP"})]
    assert frame is LISTINGS


def test_build_universe_drives_provider_through_sdk_seam(monkeypatch):
    calls = _seam(monkeypatch)
    out = month_end_universe.build_universe(month_end_universe.SharadarUniverseProvider(), PULLED)
    assert calls == [
        ("SHARADAR/TICKERS", {"paginate": True, "table": "SEP"}),
        ("SHARADAR/SEP", {"paginate": True, "date": {"gte": "1998-01-01", "lte": "1998-01-31"}}),
        ("SHARADAR/SEP", {"paginate": True, "date": {"gte": "1998-02-01", "lte": "1998-02-28"}}),
    ]
    assert out["ticker"].tolist() == ["AAA"]
    assert out["month"].tolist() == ["1998-01"]
