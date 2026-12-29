"""US stock routing in tracker._fetch_series: stocks and dotted share classes fall
back to Sharadar SEP, funds stay on SFP, exchange suffixes stay on EODHD.

Hermetic: fakes sit on universe._fetch_table and eodhd.fetch_eod_closes, and
mark_basket runs the default _fetch_series (no fetch_series injection)."""

import pandas as pd
import pytest

from ai_sema import eodhd, tracker, universe

ENTRY = "2026-06-18"
ASOF = "2026-07-02"


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = str(tmp_path / "baskets.jsonl")
    monkeypatch.setenv(tracker.LEDGER_ENV, path)
    return path


@pytest.fixture
def providers(monkeypatch):
    tables: dict = {}
    eod_rows: dict = {}
    table_calls: list = []
    eod_calls: list = []

    def fake_table(table, **kw):
        table_calls.append((table, kw["ticker"]))
        rows = tables.get((table, kw["ticker"]))
        if rows is None:
            return pd.DataFrame()
        close_col = universe.SFP_CLOSE_COL if table == universe.SFP_TABLE else universe.SEP_CLOSE_COL
        return pd.DataFrame({universe.SEP_DATE_COL: [d for d, _ in rows], close_col: [c for _, c in rows]})

    def fake_eod(ticker, start, end):
        eod_calls.append(ticker)
        return eod_rows.get(ticker, [])

    monkeypatch.setattr(universe, "_fetch_table", fake_table)
    monkeypatch.setattr(eodhd, "fetch_eod_closes", fake_eod)
    return {"tables": tables, "eod": eod_rows, "table_calls": table_calls, "eod_calls": eod_calls}


def _rows(start, end):
    return [(ENTRY, start), ("2026-06-25", (start + end) / 2), (ASOF, end)]


def _by_ticker(mark):
    return {r["ticker"]: r for r in mark["rows"]}


def test_stock_basket_marked_from_sep_not_cost(ledger, providers):
    providers["tables"][(universe.SEP_TABLE, "AAPL")] = _rows(100.0, 110.0)
    providers["tables"][(universe.SEP_TABLE, "MSFT")] = _rows(50.0, 45.0)
    entry = tracker.record_basket("stocks", {"AAPL": 1000.0, "MSFT": 1000.0}, 2000.0, asof=ENTRY)

    mark = tracker.mark_basket(entry, asof=ASOF)

    assert mark["missing"] == []
    rows = _by_ticker(mark)
    assert rows["AAPL"]["ret"] == pytest.approx(0.10)
    assert rows["MSFT"]["ret"] == pytest.approx(-0.10)
    assert all(r["ret"] is not None for r in mark["rows"])


def test_dotted_share_class_routes_to_us_sep(ledger, providers):
    providers["tables"][(universe.SEP_TABLE, "BRK.B")] = _rows(400.0, 420.0)
    entry = tracker.record_basket("stocks", {"BRK.B": 1000.0}, 1000.0, asof=ENTRY)

    mark = tracker.mark_basket(entry, asof=ASOF)

    assert providers["eod_calls"] == []
    assert (universe.SEP_TABLE, "BRK.B") in providers["table_calls"]
    assert mark["missing"] == []
    assert _by_ticker(mark)["BRK.B"]["ret"] == pytest.approx(0.05)


def test_stock_without_price_carried_at_cost_and_flagged(ledger, providers):
    providers["tables"][(universe.SEP_TABLE, "AAPL")] = _rows(100.0, 110.0)
    entry = tracker.record_basket("stocks", {"AAPL": 1000.0, "GONE": 500.0}, 1500.0, asof=ENTRY)

    mark = tracker.mark_basket(entry, asof=ASOF)

    assert mark["missing"] == ["GONE"]
    gone = _by_ticker(mark)["GONE"]
    assert gone["ret"] is None
    assert gone["pnl"] == 0.0
    assert mark["total_now"] == pytest.approx(1000.0 * 1.10 + 500.0)


def test_fund_priced_from_sfp_without_sep_query(ledger, providers):
    providers["tables"][(universe.SFP_TABLE, "SPY")] = _rows(500.0, 525.0)
    entry = tracker.record_basket("basket", {"SPY": 1000.0}, 1000.0, asof=ENTRY)

    mark = tracker.mark_basket(entry, asof=ASOF)

    assert all(table != universe.SEP_TABLE for table, _ in providers["table_calls"])
    assert mark["missing"] == []
    assert _by_ticker(mark)["SPY"]["ret"] == pytest.approx(0.05)


def test_exchange_suffixes_still_route_to_eodhd(ledger, providers):
    providers["eod"]["XIU.TO"] = _rows(30.0, 33.0)
    providers["eod"]["IVV.US"] = _rows(600.0, 594.0)
    entry = tracker.record_basket("canada", {"XIU.TO": 500.0, "IVV.US": 500.0}, 1000.0, asof=ENTRY)

    mark = tracker.mark_basket(entry, asof=ASOF)

    assert providers["eod_calls"] == ["XIU.TO", "IVV.US"]
    assert providers["table_calls"] == []
    assert mark["missing"] == []


def test_is_us_share_class_exact():
    for ticker in ("BRK.B", "BF.A", "HEI.C"):
        assert tracker._is_us_share_class(ticker) is True, ticker
    for ticker in ("XIU.TO", "IVV.US", "AAPL", "X.V", ".B", "BRK.B.C", "1A.B"):
        assert tracker._is_us_share_class(ticker) is False, ticker
