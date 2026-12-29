"""Tests for ai_sema.holdout: loader branches and the pure crossing check."""

import json
from datetime import date, datetime

import pytest

from ai_sema.holdout import (
    NO_POLICY,
    HoldoutCheck,
    HoldoutPolicy,
    HoldoutPolicyError,
    check_crossing,
    load_holdout_policy,
)


def _write(tmp_path, data):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _policy(reserved_period, tickers):
    return {
        "format_version": 1,
        "policy": {"reserved_period": reserved_period, "held_out_tickers": tickers},
    }


PERIOD_2025 = {"start": "2025-01-01", "end": "2025-12-31"}


def test_shipped_declaration_is_first_holdout():
    policy = load_holdout_policy()
    assert policy.period_start is None and policy.held_out_tickers == frozenset()
    assert [p.name for p in policy.periods] == ["forward", "stock-momentum-basket-final"]
    trend = "tsmom-backtest"
    assert check_crossing(policy, date(2006, 1, 1), date(2026, 10, 31), {"SPY"}, hypothesis=trend) == HoldoutCheck(False, ())
    assert check_crossing(policy, date(2006, 1, 1), date(2026, 11, 1), {"SPY"}, hypothesis=trend).crosses is True


def test_no_policy_never_crosses(tmp_path):
    policy = load_holdout_policy(_write(tmp_path, {"format_version": 1, "policy": None}))
    assert policy is NO_POLICY
    requests = [
        (date(2000, 1, 1), date(2000, 1, 1), set()),
        (date(2024, 6, 1), date(2025, 6, 1), {"SPY", "XYZ"}),
        (date(2025, 1, 1), date(2025, 12, 31), ["AAA", "ZZZ"]),
        (date(1990, 1, 1), date(2099, 12, 31), ("QQQ",)),
    ]
    for start, end, tickers in requests:
        result = check_crossing(policy, start, end, tickers)
        assert result.crosses is False
        assert result.reasons == ()


def test_window_overlapping_period_crosses(tmp_path):
    policy = load_holdout_policy(_write(tmp_path, _policy(PERIOD_2025, ["XYZ"])))
    result = check_crossing(policy, date(2024, 6, 1), date(2025, 1, 1), {"SPY"})
    assert result.crosses is True
    assert (
        "window 2024-06-01..2025-01-01 overlaps reserved period 2025-01-01..2025-12-31"
        in result.reasons
    )


def test_held_out_ticker_crosses(tmp_path):
    policy = load_holdout_policy(_write(tmp_path, _policy(PERIOD_2025, ["XYZ"])))
    result = check_crossing(policy, date(2020, 1, 1), date(2024, 12, 31), {"XYZ", "SPY"})
    assert result.crosses is True
    assert result.reasons == ("ticker XYZ is held out",)


def test_request_outside_policy_does_not_cross(tmp_path):
    policy = load_holdout_policy(_write(tmp_path, _policy(PERIOD_2025, ["XYZ"])))
    result = check_crossing(policy, date(2020, 1, 1), date(2024, 12, 31), {"SPY"})
    assert result == HoldoutCheck(False, ())


def test_both_reasons_reported_in_order(tmp_path):
    policy = load_holdout_policy(_write(tmp_path, _policy(PERIOD_2025, ["ZZZ", "AAA"])))
    result = check_crossing(policy, date(2025, 6, 1), date(2025, 6, 30), {"ZZZ", "SPY", "AAA"})
    assert result.crosses is True
    assert result.reasons == (
        "window 2025-06-01..2025-06-30 overlaps reserved period 2025-01-01..2025-12-31",
        "ticker AAA is held out",
        "ticker ZZZ is held out",
    )


def test_ticker_only_policy(tmp_path):
    policy = load_holdout_policy(_write(tmp_path, _policy(None, ["XYZ"])))
    assert policy is not NO_POLICY
    assert policy.period_start is None
    assert policy.period_end is None
    assert policy.held_out_tickers == frozenset({"XYZ"})
    for start, end in [
        (date(2000, 1, 1), date(2000, 12, 31)),
        (date(2025, 1, 1), date(2025, 12, 31)),
        (date(1990, 1, 1), date(2099, 12, 31)),
    ]:
        assert check_crossing(policy, start, end, {"SPY", "QQQ"}) == HoldoutCheck(False, ())
    assert check_crossing(policy, date(2025, 1, 1), date(2025, 1, 2), {"XYZ"}).crosses is True


MALFORMED_CASES = {
    "unparseable_date": _policy({"start": "2025-13-01", "end": "2025-12-31"}, ["XYZ"]),
    "non_strict_date": _policy({"start": "20250101", "end": "2025-12-31"}, ["XYZ"]),
    "inverted_period": _policy({"start": "2025-12-31", "end": "2025-01-01"}, ["XYZ"]),
    "format_version_2": {"format_version": 2, "policy": None},
    "unknown_top_key": {"format_version": 1, "policy": None, "extra": 1},
    "unknown_policy_key": {
        "format_version": 1,
        "policy": {"reserved_period": PERIOD_2025, "held_out_tickers": ["XYZ"], "extra": 1},
    },
    "tickers_not_a_list": _policy(PERIOD_2025, "XYZ"),
    "empty_string_ticker": _policy(PERIOD_2025, [""]),
    "duplicate_ticker": _policy(PERIOD_2025, ["XYZ", "XYZ"]),
    "null_period_empty_tickers": _policy(None, []),
}


@pytest.mark.parametrize(
    "case",
    [*MALFORMED_CASES, "invalid_json", "missing_file"],
)
def test_malformed_policy_fails_loud(tmp_path, case):
    if case == "invalid_json":
        path = tmp_path / "p.json"
        path.write_text("{not json", encoding="utf-8")
    elif case == "missing_file":
        path = tmp_path / "does_not_exist.json"
    else:
        path = _write(tmp_path, MALFORMED_CASES[case])
    with pytest.raises(HoldoutPolicyError):
        load_holdout_policy(path)


def test_malformed_is_not_no_policy(tmp_path):
    path = _write(tmp_path, _policy({"start": "2025-12-31", "end": "2025-01-01"}, ["XYZ"]))
    with pytest.raises(HoldoutPolicyError, match="inverted reserved period"):
        load_holdout_policy(path)


def test_inverted_request_window_raises():
    with pytest.raises(ValueError):
        check_crossing(NO_POLICY, date(2025, 1, 2), date(2025, 1, 1), {"SPY"})


def test_request_dates_must_be_dates():
    with pytest.raises(TypeError):
        check_crossing(NO_POLICY, datetime(2025, 1, 1), date(2025, 1, 2), {"SPY"})
