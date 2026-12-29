"""Tests for ai_sema.universe.

Every test monkeypatches universe._fetch_table to return synthetic DataFrames and
makes NO network call, imports no real key, and never touches nasdaqdatalink.
"""
import pandas as pd
import pytest

from ai_sema import universe


def _patch_fetch(monkeypatch, func):
    monkeypatch.setattr(universe, "_fetch_table", func)


def test_pit_membership_most_recent_snapshot_wins(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "AAA", "CCC"],
            "action": ["historical", "historical", "historical", "historical"],
            "date": ["2018-12-31", "2018-12-31", "2019-12-31", "2019-12-31"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    members = universe.pit_membership("2020-01-01")
    assert members == {"AAA", "CCC"}
    assert "BBB" not in members


def test_pit_membership_snapshots_after_as_of_ignored(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "CCC"],
            "action": ["historical", "historical", "historical"],
            "date": ["2018-12-31", "2018-12-31", "2021-12-31"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    members = universe.pit_membership("2020-01-01")
    assert members == {"AAA", "BBB"}
    assert "CCC" not in members


def test_pit_membership_no_snapshot_before_as_of_returns_empty(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["DDD"],
            "action": ["historical"],
            "date": ["2021-12-31"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    assert universe.pit_membership("2020-01-01") == set()


def test_pit_membership_survivorship_correctness_two_dates(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB", "AAA"],
            "action": ["historical", "historical", "historical"],
            "date": ["2018-12-31", "2018-12-31", "2019-12-31"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    members_early = universe.pit_membership("2018-12-31")
    members_late = universe.pit_membership("2019-12-31")
    assert "BBB" in members_early
    assert "BBB" not in members_late
    assert "AAA" in members_early
    assert "AAA" in members_late


def test_pit_membership_current_action_counts_as_snapshot(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["AAA", "BBB"],
            "action": ["current", "current"],
            "date": ["2020-12-31", "2020-12-31"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    members = universe.pit_membership("2021-01-01")
    assert members == {"AAA", "BBB"}


def test_pit_membership_action_case_insensitive_snapshot(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["EEE", "FFF"],
            "action": ["HISTORICAL", "Current"],
            "date": ["2020-12-31", "2020-12-31"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    members = universe.pit_membership("2021-01-01")
    assert members == {"EEE", "FFF"}


def test_pit_membership_added_removed_only_returns_empty(monkeypatch):
    df = pd.DataFrame(
        {
            "ticker": ["GGG", "HHH"],
            "action": ["added", "removed"],
            "date": ["2020-01-01", "2020-06-01"],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    members = universe.pit_membership("2021-01-01")
    assert members == set()


def test_pit_membership_missing_column_warns_and_returns_empty(monkeypatch):
    df = pd.DataFrame({"ticker": ["JJJ"], "action": ["historical"]})  # no date column
    _patch_fetch(monkeypatch, lambda table, **params: df)
    with pytest.warns(UserWarning):
        assert universe.pit_membership("2020-01-01") == set()


def test_fetch_prices_ascending_order_and_omits_empty(monkeypatch):
    frames = {
        "AAA": pd.DataFrame(
            {
                "date": ["2020-01-03", "2020-01-01", "2020-01-02"],
                "closeadj": [3.0, 1.0, 2.0],
            }
        ),
        "BBB": pd.DataFrame({"date": [], "closeadj": []}),
    }

    def fake(table, **params):
        return frames[params["ticker"]]

    _patch_fetch(monkeypatch, fake)
    prices = universe.fetch_prices(["AAA", "BBB"], "2020-01-01", "2020-12-31")
    assert prices == {"AAA": [1.0, 2.0, 3.0]}
    assert "BBB" not in prices


def test_fetch_prices_missing_column_warns_and_skips(monkeypatch):
    df = pd.DataFrame({"date": ["2020-01-01"]})  # no closeadj column
    _patch_fetch(monkeypatch, lambda table, **params: df)
    with pytest.warns(UserWarning):
        assert universe.fetch_prices(["AAA"], "2020-01-01", "2020-12-31") == {}


def test_price_coverage_missing_accounting(monkeypatch):
    cov = universe.price_coverage(["AAA", "BBB", "CCC"], {"AAA": [1.0]})
    assert cov["missing"] == ["BBB", "CCC"]
    assert 0.0 <= cov["coverage_pct"] <= 1.0
    assert cov["coverage_pct"] == pytest.approx(1 / 3)


def test_price_coverage_empty_requested_is_zero():
    cov = universe.price_coverage([], {})
    assert cov["coverage_pct"] == 0.0
    assert cov["missing"] == []


def test_fetch_table_raises_runtimeerror_without_api_key(monkeypatch):
    monkeypatch.delenv("SHARADAR_API_KEY", raising=False)
    monkeypatch.delenv("NASDAQ_DATA_LINK_API_KEY", raising=False)
    with pytest.raises(RuntimeError):
        universe._fetch_table("SHARADAR/SP500")


def test_pit_price_panel_dates_are_sorted_union(monkeypatch):
    frames = {
        "AAA": pd.DataFrame(
            {"date": ["2020-01-03", "2020-01-01"], "closeadj": [3.0, 1.0]}
        ),
        "BBB": pd.DataFrame({"date": ["2020-01-02"], "closeadj": [9.0]}),
    }

    def fake(table, **params):
        return frames[params["ticker"]]

    _patch_fetch(monkeypatch, fake)
    panel = universe.pit_price_panel(["AAA", "BBB"], "2020-01-01", "2020-12-31")
    assert panel["dates"] == ["2020-01-01", "2020-01-02", "2020-01-03"]


def test_pit_price_panel_aligns_with_none_in_gaps(monkeypatch):
    frames = {
        "AAA": pd.DataFrame(
            {"date": ["2020-01-01", "2020-01-03"], "closeadj": [1.0, 3.0]}
        ),
        "BBB": pd.DataFrame({"date": ["2020-01-02"], "closeadj": [9.0]}),
    }

    def fake(table, **params):
        return frames[params["ticker"]]

    _patch_fetch(monkeypatch, fake)
    panel = universe.pit_price_panel(["AAA", "BBB"], "2020-01-01", "2020-12-31")
    dates = panel["dates"]
    assert dates == ["2020-01-01", "2020-01-02", "2020-01-03"]
    assert panel["closes"]["AAA"] == [1.0, None, 3.0]
    assert panel["closes"]["BBB"] == [None, 9.0, None]
    for ticker in panel["closes"]:
        assert len(panel["closes"][ticker]) == len(dates)


def test_pit_price_panel_zero_row_ticker_in_missing_and_absent(monkeypatch):
    frames = {
        "AAA": pd.DataFrame({"date": ["2020-01-01"], "closeadj": [1.0]}),
        "ZZZ": pd.DataFrame({"date": [], "closeadj": []}),
    }

    def fake(table, **params):
        return frames[params["ticker"]]

    _patch_fetch(monkeypatch, fake)
    panel = universe.pit_price_panel(["AAA", "ZZZ"], "2020-01-01", "2020-12-31")
    assert "ZZZ" not in panel["closes"]
    assert "ZZZ" in panel["coverage"]["missing"]


def test_pit_price_panel_coverage_pct_in_unit_interval(monkeypatch):
    frames = {
        "AAA": pd.DataFrame({"date": ["2020-01-01"], "closeadj": [1.0]}),
        "ZZZ": pd.DataFrame({"date": [], "closeadj": []}),
    }

    def fake(table, **params):
        return frames[params["ticker"]]

    _patch_fetch(monkeypatch, fake)
    panel = universe.pit_price_panel(["AAA", "ZZZ"], "2020-01-01", "2020-12-31")
    assert 0.0 <= panel["coverage"]["coverage_pct"] <= 1.0


def test_fetch_fundamentals_never_returns_post_as_of_row(monkeypatch):
    df = pd.DataFrame(
        {
            "datekey": ["2019-03-31", "2020-09-30"],
            "pe": [10.0, 99.0],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    funds = universe.fetch_fundamentals(["AAA"], "2020-01-01", ["pe"])
    # 2020-09-30 row straddles past as_of and must be excluded; the 2019 row wins.
    assert funds["AAA"]["pe"] != 99.0
    assert funds["AAA"]["pe"] == 10.0


def test_fetch_fundamentals_most_recent_qualifying_row_wins(monkeypatch):
    df = pd.DataFrame(
        {
            "datekey": ["2018-12-31", "2019-12-31"],
            "roe": [0.1, 0.2],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: df)
    funds = universe.fetch_fundamentals(["AAA"], "2020-01-01", ["roe"])
    assert funds["AAA"]["roe"] == 0.2


def test_fetch_fundamentals_omits_ticker_with_no_qualifying_row(monkeypatch):
    df = pd.DataFrame({"datekey": ["2021-06-30"], "pe": [12.0]})
    _patch_fetch(monkeypatch, lambda table, **params: df)
    funds = universe.fetch_fundamentals(["AAA"], "2020-01-01", ["pe"])
    assert "AAA" not in funds


def test_fetch_fundamentals_omits_empty_frame_ticker(monkeypatch):
    frames = {
        "AAA": pd.DataFrame({"datekey": ["2019-06-30"], "pe": [8.0]}),
        "ZZZ": pd.DataFrame({"datekey": [], "pe": []}),
    }

    def fake(table, **params):
        return frames[params["ticker"]]

    _patch_fetch(monkeypatch, fake)
    funds = universe.fetch_fundamentals(["AAA", "ZZZ"], "2020-01-01", ["pe"])
    assert "ZZZ" not in funds
    assert funds["AAA"]["pe"] == 8.0


def test_fetch_fundamentals_missing_datekey_column_warns_and_skips(monkeypatch):
    df = pd.DataFrame({"pe": [10.0]})  # no datekey column
    _patch_fetch(monkeypatch, lambda table, **params: df)
    with pytest.warns(UserWarning):
        funds = universe.fetch_fundamentals(["AAA"], "2020-01-01", ["pe"])
    assert "AAA" not in funds


def test_fetch_fundamentals_missing_field_column_warns_and_omits_field(monkeypatch):
    df = pd.DataFrame({"datekey": ["2019-06-30"], "pe": [10.0]})  # no roe column
    _patch_fetch(monkeypatch, lambda table, **params: df)
    with pytest.warns(UserWarning):
        funds = universe.fetch_fundamentals(["AAA"], "2020-01-01", ["pe", "roe"])
    assert funds["AAA"]["pe"] == 10.0
    assert "roe" not in funds["AAA"]


def test_fetch_fund_aligned_constants_exist():
    assert universe.SFP_TABLE == "SHARADAR/SFP"
    assert universe.SFP_CLOSE_COL == "closeadj"


def test_fetch_fund_aligned_normalizes_and_aligns_with_none(monkeypatch):
    # panel dates carry a time component; SFP rows are date-only -> normalization joins them
    dates = ["2020-01-01 00:00:00", "2020-01-02 00:00:00", "2020-01-03 00:00:00"]
    frame = pd.DataFrame(
        {
            universe.SEP_DATE_COL: ["2020-01-01", "2020-01-03"],
            universe.SFP_CLOSE_COL: [10.0, 30.0],
        }
    )
    _patch_fetch(monkeypatch, lambda table, **params: frame)
    out = universe.fetch_fund_aligned("SPY", dates)
    assert out == [10.0, None, 30.0]
    assert len(out) == len(dates)


def test_fetch_fund_aligned_does_not_pass_paginate(monkeypatch):
    captured = {}

    def fake(table, **params):
        captured["table"] = table
        captured["params"] = params
        return pd.DataFrame(
            {
                universe.SEP_DATE_COL: ["2020-01-01"],
                universe.SFP_CLOSE_COL: [10.0],
            }
        )

    _patch_fetch(monkeypatch, fake)
    universe.fetch_fund_aligned("SPY", ["2020-01-01"])
    assert captured["table"] == "SHARADAR/SFP"
    assert "paginate" not in captured["params"]


def test_fetch_fund_aligned_empty_dates_returns_empty(monkeypatch):
    _patch_fetch(
        monkeypatch,
        lambda table, **params: pd.DataFrame(
            {
                universe.SEP_DATE_COL: ["2020-01-01"],
                universe.SFP_CLOSE_COL: [1.0],
            }
        ),
    )
    assert universe.fetch_fund_aligned("SPY", []) == []


def test_fetch_fund_aligned_empty_frame_is_all_none(monkeypatch):
    dates = ["2020-01-01", "2020-01-02"]
    _patch_fetch(
        monkeypatch,
        lambda table, **params: pd.DataFrame(
            {universe.SEP_DATE_COL: [], universe.SFP_CLOSE_COL: []}
        ),
    )
    out = universe.fetch_fund_aligned("QQQ", dates)
    assert out == [None, None]
    assert len(out) == len(dates)


def test_fetch_fund_aligned_missing_column_warns_and_returns_all_none(monkeypatch):
    dates = ["2020-01-01", "2020-01-02"]
    frame = pd.DataFrame(
        {universe.SEP_DATE_COL: ["2020-01-01"]}
    )  # no closeadj column
    _patch_fetch(monkeypatch, lambda table, **params: frame)
    with pytest.warns(UserWarning):
        out = universe.fetch_fund_aligned("SPY", dates)
    assert out == [None, None]
