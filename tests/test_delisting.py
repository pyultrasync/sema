import pandas as pd
import pytest

from ai_sema import delisting, rank


def test_adjusted_return_matches_legacy_when_not_delisted():
    obs = [100.0, 110.0, 120.0]
    assert delisting.adjusted_return(obs, delisted=False) == rank._pit_slice_return(obs)
    assert delisting.adjusted_return(obs, delisted=False) == pytest.approx(0.2)


def test_adjusted_return_applies_haircut_when_delisted():
    # 100 -> 90 observed, then delist haircut -30% on the last price
    r = delisting.adjusted_return([100.0, 90.0], delisted=True, delist_return=-0.30)
    assert r == (90.0 * 0.70) / 100.0 - 1.0  # -0.37


def test_adjusted_return_degenerate():
    assert delisting.adjusted_return([100.0], delisted=True) is None
    assert delisting.adjusted_return([0.0, 100.0], delisted=False) is None


def test_fetch_delisting_info_via_injected_frame():
    frame = pd.DataFrame(
        [
            {"ticker": "AAPL", "isdelisted": "N", "lastpricedate": "2026-07-01", "scalemarketcap": "6 - Mega"},
            {"ticker": "LEHMQ", "isdelisted": "Y", "lastpricedate": "2008-10-15", "scalemarketcap": "5 - Large"},
        ]
    )
    info = delisting.fetch_delisting_info(["AAPL", "LEHMQ"], fetch_tickers=lambda tks: frame)
    assert info["AAPL"]["isdelisted"] is False
    assert info["LEHMQ"]["isdelisted"] is True
    assert info["LEHMQ"]["lastpricedate"] == "2008-10-15"


def test_delisted_within_window():
    info = {"LEHMQ": {"isdelisted": True, "lastpricedate": "2008-10-15"}}
    assert delisting.delisted_within(info, "LEHMQ", "2008-01-01", "2008-12-31") is True
    assert delisting.delisted_within(info, "LEHMQ", "2009-01-01", "2009-12-31") is False
    assert delisting.delisted_within(info, "AAPL", "2008-01-01", "2008-12-31") is False


def _rising_panel():
    # two survivors + one that "delists" (goes flat/gap) inside the test window
    n = 320
    good = [100.0 + i for i in range(n)]
    panel = {"A": list(good), "B": list(good), "DEAD": list(good)}
    return panel


def test_walk_forward_delisting_hook_lowers_returns():
    panel = _rising_panel()
    members = lambda i: ["A", "B", "DEAD"]
    spy = [100.0 + i * 0.5 for i in range(len(panel["A"]))]
    qqq = list(spy)
    base = rank.pit_cross_sectional_walk_forward(panel, members, spy, qqq, top_n=3, train=200, test=60, step=60)
    # mark DEAD as delisted in every test window -> its return is haircut, dragging the mean down
    with_delist = rank.pit_cross_sectional_walk_forward(
        panel, members, spy, qqq, top_n=3, train=200, test=60, step=60,
        delisted_in_test=lambda t, lo, hi: t == "DEAD", delist_return=-0.30,
    )
    assert with_delist["pooled_return"] < base["pooled_return"]


def test_walk_forward_default_behavior_unchanged():
    panel = _rising_panel()
    members = lambda i: ["A", "B", "DEAD"]
    spy = [100.0 + i * 0.5 for i in range(len(panel["A"]))]
    qqq = list(spy)
    a = rank.pit_cross_sectional_walk_forward(panel, members, spy, qqq, top_n=3, train=200, test=60, step=60)
    b = rank.pit_cross_sectional_walk_forward(
        panel, members, spy, qqq, top_n=3, train=200, test=60, step=60, delisted_in_test=None
    )
    assert a["pooled_return"] == b["pooled_return"]
