from __future__ import annotations

from ai_sema import canada


# ---------------------------------------------------------------------------
# (a) load_canada — reads the real repo canada.json fresh each call
# ---------------------------------------------------------------------------
def test_load_canada_parses_symbols_and_clusters():
    symbols, cluster = canada.load_canada()
    assert "XIU.TO" in symbols and "IVV.US" in symbols
    assert cluster["XIU.TO"] == "eq"        # broad_equity
    assert cluster["XBB.TO"] == "bond"      # cash_bonds
    assert cluster["XEI.TO"] == "sector"    # canadian_sectors
    assert cluster["CGL.TO"] == "cmdty"     # commodities_crypto
    assert cluster["XEQT.TO"] == "allinone"  # all_in_one
    assert set(cluster) == set(symbols)


def test_load_canada_is_fresh_each_call(monkeypatch, tmp_path):
    f = tmp_path / "canada.json"
    f.write_text('{"cash_bonds": ["AAA.TO"]}')
    monkeypatch.setattr(canada, "CANADA_JSON", f)
    assert canada.load_canada() == (["AAA.TO"], {"AAA.TO": "bond"})
    f.write_text('{"broad_equity": ["BBB.TO", "CCC.US"]}')
    assert canada.load_canada() == (["BBB.TO", "CCC.US"], {"BBB.TO": "eq", "CCC.US": "eq"})


def test_load_canada_missing_file_safe(monkeypatch, tmp_path):
    monkeypatch.setattr(canada, "CANADA_JSON", tmp_path / "nope.json")
    import pytest
    with pytest.warns(UserWarning):
        assert canada.load_canada() == ([], {})


def test_bare_strips_exchange():
    assert canada._bare("XIU.TO") == "XIU"
    assert canada._bare("IVV.US") == "IVV"


# ---------------------------------------------------------------------------
# (b) _canada_target_weights — pure water-fill over a given universe
# ---------------------------------------------------------------------------
def _rising(n, step=0.5, base=100.0):
    return [base + j * step for j in range(n)]


def test_canada_target_weights_sum_to_one_and_capped():
    syms = [f"S{i}.TO" for i in range(8)]
    prices = {s: _rising(30) for s in syms}
    prices["S0.TO"] = [100.0 + j * 0.001 for j in range(30)]  # tiny vol -> would blow up -> capped
    w = canada._canada_target_weights(prices, syms, lookback=12, vol_window=12, periods_per_year=12)
    tol = 1e-9
    assert abs(sum(abs(x) for x in w.values()) - 1.0) < 1e-9
    assert all(abs(x) <= canada.WEIGHT_CAP + tol for x in w.values())


def test_canada_target_weights_deterministic():
    syms = [f"S{i}.TO" for i in range(6)]
    prices = {s: _rising(30) for s in syms}
    assert canada._canada_target_weights(prices, syms, 12, 12, 12) == \
        canada._canada_target_weights(prices, syms, 12, 12, 12)


# ---------------------------------------------------------------------------
# (c) canada_basket_rows — monkeypatched EODHD boundary
# ---------------------------------------------------------------------------
def _fake_fetch(symbol, start, end, period="d"):
    # rising series -> every symbol is an uptrend long
    return [(f"2020-{(i % 12) + 1:02d}-{(i // 12) + 1:02d}", 100.0 + i) for i in range(60)]


def test_canada_basket_rows_monthly_allocates_budget(monkeypatch):
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _fake_fetch)
    rows = canada.canada_basket_rows(10000.0, fast=False)
    assert rows
    assert abs(sum(r["amount"] for r in rows) - 10000.0) < 1e-6
    for r in rows:
        assert set(r) == {"ticker", "symbol", "amount", "pct", "cluster", "trail_ret", "hold_days"}
        assert "." not in r["ticker"]            # bare
        assert r["hold_days"] is None            # monthly: no hold estimate
    amounts = [r["amount"] for r in rows]
    assert amounts == sorted(amounts, reverse=True)


def test_canada_basket_rows_fast_has_hold_days(monkeypatch):
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _fake_fetch)
    rows = canada.canada_basket_rows(5000.0, n=5, fast=True)
    assert rows and len(rows) <= 5
    for r in rows:
        assert r["hold_days"] is None


def test_canada_basket_rows_zero_budget(monkeypatch):
    monkeypatch.setattr(canada.eodhd, "fetch_eod_closes", _fake_fetch)
    assert canada.canada_basket_rows(0.0) == []


def test_canada_basket_rows_empty_universe(monkeypatch):
    monkeypatch.setattr(canada, "load_canada", lambda: ([], {}))
    assert canada.canada_basket_rows(10000.0) == []
