import json
from datetime import date

import pytest

from ai_sema import experiment_runner, holdout, tsmom_backtest as bt

MULTI = {
    "format_version": 1,
    "policy": {
        "periods": [
            {"name": "forward", "start": "2026-11-01", "end": "2027-10-31", "hypothesis": None},
            {"name": "hist-2015", "start": "2015-01-01", "end": "2015-12-31", "hypothesis": "value-test"},
        ],
        "held_out_tickers": [],
    },
}

WINDOW_2015 = (date(2015, 3, 1), date(2015, 4, 30))


def _write(tmp_path, data):
    path = tmp_path / "p.json"
    path.write_text(json.dumps(data))
    return path


def _multi(tmp_path):
    return holdout.load_holdout_policy(_write(tmp_path, MULTI))


def _scoped(tmp_path, hypothesis):
    return _write(
        tmp_path,
        {
            "format_version": 1,
            "policy": {
                "periods": [{"name": "hist-2015", "start": "2015-01-01", "end": "2015-12-31", "hypothesis": hypothesis}],
                "held_out_tickers": [],
            },
        },
    )


def test_two_named_periods_load(tmp_path):
    policy = _multi(tmp_path)
    assert policy.periods == (
        holdout.ReservedPeriod("forward", date(2026, 11, 1), date(2027, 10, 31), None),
        holdout.ReservedPeriod("hist-2015", date(2015, 1, 1), date(2015, 12, 31), "value-test"),
    )
    assert policy.period_start is None


def test_unscoped_period_refuses_and_names_it(tmp_path):
    check = holdout.check_crossing(
        _multi(tmp_path), date(2026, 6, 1), date(2026, 12, 31), [], hypothesis=bt.TREND_HYPOTHESIS
    )
    assert check.reasons == (
        "window 2026-06-01..2026-12-31 overlaps reserved period forward 2026-11-01..2027-10-31",
    )


def test_scoped_period_refuses_own_hypothesis(tmp_path):
    check = holdout.check_crossing(_multi(tmp_path), *WINDOW_2015, [], hypothesis="value-test")
    assert check.crosses
    assert len(check.reasons) == 1
    assert "hist-2015" in check.reasons[0]
    assert "reserved for hypothesis value-test" in check.reasons[0]


def test_trend_passes_other_scoped_period(tmp_path):
    check = holdout.check_crossing(_multi(tmp_path), *WINDOW_2015, [], hypothesis=bt.TREND_HYPOTHESIS)
    assert check == holdout.HoldoutCheck(False, ())


def test_no_hypothesis_refused_by_scoped_period(tmp_path):
    check = holdout.check_crossing(_multi(tmp_path), *WINDOW_2015, [])
    assert check.crosses
    assert check.reasons[0].endswith("; request names no hypothesis")


def test_shipped_forward_period_refuses_every_hypothesis():
    policy = holdout.load_holdout_policy()
    assert policy.periods[0] == holdout.ReservedPeriod("forward", date(2026, 11, 1), date(2027, 10, 31), None)
    for hypothesis in (bt.TREND_HYPOTHESIS, "value-test"):
        check = holdout.check_crossing(policy, date(2006, 1, 1), date(2026, 11, 1), [], hypothesis=hypothesis)
        assert check.reasons == (
            "window 2006-01-01..2026-11-01 overlaps reserved period forward 2026-11-01..2027-10-31",
        )
        check = holdout.check_crossing(policy, date(2006, 1, 1), date(2026, 10, 31), [], hypothesis=hypothesis)
        assert not check.crosses


def test_invalid_request_hypothesis_raises(tmp_path):
    with pytest.raises(ValueError):
        holdout.check_crossing(_multi(tmp_path), *WINDOW_2015, [], hypothesis="")


def _period(**overrides):
    entry = {"name": "x", "start": "2015-01-01", "end": "2015-12-31", "hypothesis": None}
    entry.update(overrides)
    return entry


def _policy(periods, **extra):
    return {"format_version": 1, "policy": {"periods": periods, "held_out_tickers": [], **extra}}


_missing_key = _period()
del _missing_key["hypothesis"]

MALFORMED_MULTI = [
    pytest.param(_policy([_period(), _period()]), "duplicate period name 'x'", id="duplicate-name"),
    pytest.param(_policy([_period(name="")]), None, id="empty-name"),
    pytest.param(_policy([_period(name=3)]), None, id="non-str-name"),
    pytest.param(_policy([_period(hypothesis="")]), None, id="empty-hypothesis"),
    pytest.param(_policy([_period(hypothesis=5)]), None, id="non-str-hypothesis"),
    pytest.param(_policy([_missing_key]), None, id="missing-period-key"),
    pytest.param(_policy([_period(extra=1)]), None, id="extra-period-key"),
    pytest.param(_policy({"name": "x"}), None, id="periods-not-list"),
    pytest.param(_policy([_period(start="2015-12-31", end="2015-01-01")]), None, id="inverted-period"),
    pytest.param(_policy([]), None, id="empty-periods-and-tickers"),
    pytest.param(_policy([_period()], reserved_period=None), None, id="mixed-keys"),
]


@pytest.mark.parametrize("data,match", MALFORMED_MULTI)
def test_malformed_multi_policy_fails_loud(tmp_path, data, match):
    with pytest.raises(holdout.HoldoutPolicyError, match=match):
        holdout.load_holdout_policy(_write(tmp_path, data))


def test_trend_hypothesis_matches_runner_kind():
    assert experiment_runner.TREND_KIND == bt.TREND_HYPOTHESIS


def test_runner_names_trend_hypothesis(tmp_path):
    request = tmp_path / "req.json"
    request.write_text(
        json.dumps({"kind": experiment_runner.TREND_KIND, "snapshot": "absent", "start": "2015-01-01", "end": "2015-12-31"})
    )
    snaps = tmp_path / "snaps"
    snaps.mkdir()

    policy_dir = tmp_path / "trend"
    policy_dir.mkdir()
    with pytest.raises(experiment_runner.RequestRefused) as exc:
        experiment_runner.run_request(
            request, snapshot_root=snaps, holdout_policy_path=_scoped(policy_dir, experiment_runner.TREND_KIND)
        )
    assert exc.value.reason == "holdout-crossing"

    policy_dir = tmp_path / "value"
    policy_dir.mkdir()
    with pytest.raises(experiment_runner.RequestRefused) as exc:
        experiment_runner.run_request(request, snapshot_root=snaps, holdout_policy_path=_scoped(policy_dir, "value-test"))
    assert exc.value.reason == "snapshot-missing"


def test_pinned_run_names_trend_hypothesis(tmp_path, monkeypatch):
    monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, "x")
    monkeypatch.setattr(bt, "_aligned_monthly_panel", lambda *a, **k: ({}, []))

    policy_dir = tmp_path / "trend"
    policy_dir.mkdir()
    with pytest.raises(holdout.HoldoutCrossingError):
        bt.run("2015-01-01", "2015-12-31", holdout_policy_path=_scoped(policy_dir, bt.TREND_HYPOTHESIS))

    policy_dir = tmp_path / "value"
    policy_dir.mkdir()
    result = bt.run("2015-01-01", "2015-12-31", holdout_policy_path=_scoped(policy_dir, "value-test"))
    assert isinstance(result, dict)
