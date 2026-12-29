"""The development role: a window that is development data for one hypothesis, never its final test."""

import dataclasses
import json
from datetime import date

import pytest

from ai_sema import experiment_runner, holdout, tsmom_backtest as bt

PRE_CHANGE = {
    "format_version": 1,
    "policy": {
        "periods": [
            {"name": "forward", "start": "2026-11-01", "end": "2027-10-31", "hypothesis": None},
            {
                "name": "stock-momentum-basket-final",
                "start": "2018-01-01",
                "end": "2026-10-31",
                "hypothesis": "stock-momentum-basket",
            },
        ],
        "held_out_tickers": [],
    },
}

LR = "learned-ranker"
DEV = holdout.DevelopmentWindow("learned-ranker-development", date(2018, 1, 1), date(2026, 10, 31), LR)


def _dev_entry() -> dict:
    entry = dataclasses.asdict(DEV)
    entry["start"] = DEV.start.isoformat()
    entry["end"] = DEV.end.isoformat()
    return entry


def _load(tmp_path, data, name="policy.json"):
    path = tmp_path / name
    path.write_text(json.dumps(data), encoding="utf-8")
    return holdout.load_holdout_policy(path)


def _reason(start: date, end: date) -> str:
    return (
        f"final evaluation window {start.isoformat()}..{end.isoformat()} overlaps development window "
        f"learned-ranker-development 2018-01-01..2026-10-31: "
        f"development data for hypothesis learned-ranker, never its final test"
    )


def test_shipped_declares_learned_ranker_development():
    assert holdout.load_holdout_policy().development == (DEV,)


def test_learned_ranker_final_inside_window_refused():
    shipped = holdout.load_holdout_policy()
    start, end = date(2020, 1, 1), date(2020, 12, 31)
    check = holdout.check_crossing(shipped, start, end, [], hypothesis=LR, final_evaluation=True)
    assert check.crosses is True
    assert check.reasons == (_reason(start, end),)
    assert "development data for hypothesis learned-ranker" in check.reasons[0]


@pytest.mark.parametrize("day", [date(2018, 1, 1), date(2026, 10, 31)])
def test_development_boundaries_inclusive(day):
    shipped = holdout.load_holdout_policy()
    check = holdout.check_crossing(shipped, day, day, [], hypothesis=LR, final_evaluation=True)
    assert check.crosses is True
    assert check.reasons == (_reason(day, day),)


def test_development_boundary_day_before_is_clear():
    shipped = holdout.load_holdout_policy()
    day = date(2017, 12, 31)
    check = holdout.check_crossing(shipped, day, day, [], hypothesis=LR, final_evaluation=True)
    assert check == holdout.HoldoutCheck(False, ())


def test_learned_ranker_non_final_unaffected():
    shipped = holdout.load_holdout_policy()
    check = holdout.check_crossing(shipped, date(2020, 1, 1), date(2020, 12, 31), [], hypothesis=LR)
    assert check == holdout.HoldoutCheck(False, ())


WINDOWS = [
    (date(2006, 1, 1), date(2017, 12, 31)),
    (date(2006, 1, 1), date(2026, 10, 31)),
    (date(2020, 1, 1), date(2020, 12, 31)),
    (date(2006, 1, 1), date(2026, 11, 1)),
    (date(2026, 11, 1), date(2027, 10, 31)),
]
HYPOTHESES = (bt.TREND_HYPOTHESIS, experiment_runner.BASKET_KIND, "walk-forward-search", "value-test", None)


def test_existing_answers_unchanged(tmp_path):
    shipped = holdout.load_holdout_policy()
    pre_change = _load(tmp_path, PRE_CHANGE)
    for h in HYPOTHESES:
        for start, end in WINDOWS:
            before = holdout.check_crossing(pre_change, start, end, [], hypothesis=h)
            assert holdout.check_crossing(shipped, start, end, [], hypothesis=h) == before
            if h is not None and h != LR:
                final = holdout.check_crossing(shipped, start, end, [], hypothesis=h, final_evaluation=True)
                assert final == before


def test_basket_reserved_period_lookup_unchanged():
    shipped = holdout.load_holdout_policy()
    assert [p for p in shipped.periods if p.hypothesis == experiment_runner.BASKET_KIND] == [
        holdout.ReservedPeriod(
            "stock-momentum-basket-final", date(2018, 1, 1), date(2026, 10, 31), "stock-momentum-basket"
        )
    ]


def test_final_without_hypothesis_refused_by_development(tmp_path):
    data = {
        "format_version": 1,
        "policy": {"periods": [], "development": [_dev_entry()], "held_out_tickers": []},
    }
    policy = _load(tmp_path, data)
    assert policy.development == (DEV,)
    check = holdout.check_crossing(policy, date(2020, 1, 1), date(2020, 12, 31), [], final_evaluation=True)
    assert check.crosses is True
    assert check.reasons[0].endswith("; request names no hypothesis")


def _with_development(development) -> dict:
    data = json.loads(json.dumps(PRE_CHANGE))
    data["policy"]["development"] = development
    return data


def _entry(**changes) -> dict:
    entry = _dev_entry()
    entry.update(changes)
    return entry


def _missing_key() -> dict:
    entry = _dev_entry()
    del entry["end"]
    return entry


MALFORMED_DEVELOPMENT = {
    "null hypothesis": [_entry(hypothesis=None)],
    "empty hypothesis": [_entry(hypothesis="")],
    "extra key": [_entry(note="x")],
    "missing key": [_missing_key()],
    "inverted dates": [_entry(start="2026-10-31", end="2018-01-01")],
    "non-strict date": [_entry(start="2018-1-1")],
    "not a list": _dev_entry(),
    "empty list": [],
    "name duplicates a period": [_entry(name="forward")],
}


@pytest.mark.parametrize("development", MALFORMED_DEVELOPMENT.values(), ids=MALFORMED_DEVELOPMENT.keys())
def test_malformed_development_fails_loud(tmp_path, development):
    with pytest.raises(holdout.HoldoutPolicyError):
        _load(tmp_path, _with_development(development))


def test_final_evaluation_must_be_bool():
    shipped = holdout.load_holdout_policy()
    with pytest.raises(TypeError):
        holdout.check_crossing(shipped, date(2020, 1, 1), date(2020, 12, 31), [], hypothesis=LR, final_evaluation=1)
