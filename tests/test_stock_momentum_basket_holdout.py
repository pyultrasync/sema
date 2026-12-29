from datetime import date

import pytest

from ai_sema import holdout, tsmom, tsmom_backtest as bt

BASKET = "stock-momentum-basket"
BASKET_REASON_PERIOD = "stock-momentum-basket-final 2018-01-01..2026-10-31"
LEGACY_FORWARD = holdout.HoldoutPolicy(date(2026, 11, 1), date(2027, 10, 31), frozenset())


@pytest.mark.parametrize("end", [date(2018, 1, 1), date(2022, 6, 15), date(2026, 10, 31)])
def test_basket_refused_reaching_any_day_from_2018(end):
    check = holdout.check_crossing(holdout.load_holdout_policy(), date(2010, 1, 1), end, [], hypothesis=BASKET)
    assert check.crosses is True
    assert BASKET_REASON_PERIOD in check.reasons[0]
    assert "reserved for hypothesis stock-momentum-basket" in check.reasons[0]


def test_basket_window_inside_period_refused():
    check = holdout.check_crossing(
        holdout.load_holdout_policy(), date(2019, 1, 1), date(2019, 12, 31), [], hypothesis=BASKET
    )
    assert check.crosses is True
    assert len(check.reasons) == 1
    assert BASKET_REASON_PERIOD in check.reasons[0]


def test_basket_allowed_ending_2017_12_31():
    check = holdout.check_crossing(
        holdout.load_holdout_policy(), date(2007, 1, 1), date(2017, 12, 31), [], hypothesis=BASKET
    )
    assert check == holdout.HoldoutCheck(False, ())


def test_trend_2007_to_2026_09_allowed():
    check = holdout.check_crossing(
        holdout.load_holdout_policy(),
        date(2007, 1, 1),
        date(2026, 9, 30),
        tsmom.TSMOM_ETFS,
        hypothesis=bt.TREND_HYPOTHESIS,
    )
    assert check == holdout.HoldoutCheck(False, ())


def test_no_hypothesis_refused_inside_basket_period():
    check = holdout.check_crossing(holdout.load_holdout_policy(), date(2019, 1, 1), date(2019, 12, 31), [])
    assert check.crosses is True
    assert check.reasons[0].endswith("; request names no hypothesis")


def test_forward_reservation_unchanged():
    policy = holdout.load_holdout_policy()
    assert policy.periods[0] == holdout.ReservedPeriod("forward", date(2026, 11, 1), date(2027, 10, 31), None)
    assert policy.held_out_tickers == frozenset()
    assert policy.periods[1].hypothesis == BASKET
    windows = (
        (date(2023, 11, 1), date(2026, 10, 31)),
        (date(2023, 11, 1), date(2026, 11, 1)),
        (date(2027, 10, 31), date(2027, 10, 31)),
        (date(2027, 11, 1), date(2028, 1, 1)),
    )
    for h in (bt.TREND_HYPOTHESIS, "value-test"):
        for window in windows:
            assert (
                holdout.check_crossing(policy, *window, [], hypothesis=h).crosses
                == holdout.check_crossing(LEGACY_FORWARD, *window, [], hypothesis=h).crosses
            )
    basket_windows = (
        (date(2026, 11, 1), date(2026, 11, 1)),
        (date(2027, 10, 31), date(2027, 10, 31)),
        (date(2027, 11, 1), date(2028, 1, 1)),
    )
    for window in basket_windows:
        assert (
            holdout.check_crossing(policy, *window, [], hypothesis=BASKET).crosses
            == holdout.check_crossing(LEGACY_FORWARD, *window, [], hypothesis=BASKET).crosses
        )
