"""Hermetic tests for holdout enforcement on the pinned trend backtest: a pinned
request that crosses the declared holdout is refused unless it carries an explicit
final-evaluation mark, which is recorded once. No network, no wall clock, tmp_path roots only."""
from __future__ import annotations

import datetime
import inspect
import json

import pandas as pd
import pytest

from ai_sema import holdout, snapshot_store, universe
from ai_sema import tsmom_backtest as bt
from ai_sema.experiment_registry import ExperimentRegistry, RecordError, canonical_digest

ETFS = ("SPY", "HYG")
START = "2020-01-01"
END = "2020-12-31"
AS_OF = datetime.date(2020, 12, 31)
PULLED = datetime.date(2021, 1, 5)

_PANEL = pd.DataFrame(
    {"SPY": [100.0, 101.0, 99.0], "HYG": [50.0, 51.0, 52.0]},
    index=["2020-01", "2020-02", "2020-03"],
)

_ROWS = {
    "SPY": [("2020-01-31", 100.0), ("2020-02-28", 101.0), ("2020-03-31", 99.0)],
    "HYG": [("2020-01-31", 50.0), ("2020-02-28", 51.0), ("2020-03-31", 52.0)],
}

VALID = {
    "hypothesis_id": "H-1",
    "config_digest": canonical_digest({"a": 1}),
    "data_snapshot_id": "snap-1",
    "repository_commit": "abc1234",
    "metrics": {"sharpe": 0.7},
    "verdict": "rejected",
    "format_version": 1,
}

WINDOW_POLICY = {"reserved_period": {"start": "2020-06-01", "end": "2020-12-31"}, "held_out_tickers": []}
TICKER_POLICY = {"reserved_period": None, "held_out_tickers": ["HYG"]}


def _raising_fetch(*a, **k):
    raise AssertionError("provider called")


def _recording_fetch(calls):
    def fetch(table, ticker=None, date=None):
        calls.append((table, ticker, date))
        return pd.DataFrame(_ROWS[ticker], columns=[universe.SEP_DATE_COL, universe.SFP_CLOSE_COL])

    return fetch


def _setup(tmp_path, monkeypatch, *, pin=True):
    monkeypatch.delenv(bt.SNAPSHOT_PIN_ENV, raising=False)
    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", tmp_path)
    name = snapshot_store.save_snapshot(
        _PANEL, source=bt.SNAPSHOT_SOURCE, as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    if pin:
        monkeypatch.setenv(bt.SNAPSHOT_PIN_ENV, name)
    return name


def _policy_file(tmp_path, policy, filename="policy.json"):
    path = tmp_path / filename
    path.write_text(json.dumps({"format_version": 1, "policy": policy}), encoding="utf-8")
    return path


def _registry(tmp_path):
    reg = ExperimentRegistry(str(tmp_path / "reg.jsonl"))
    return reg, reg.append(VALID)


def _snapshot_panel(tmp_path, name):
    frame = snapshot_store.load_snapshot(name, tmp_path)
    return {etf: frame[etf].tolist() for etf in frame.columns}


def test_pinned_window_crossing_refused_with_check_reason(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    path = _policy_file(tmp_path, WINDOW_POLICY)
    expected = holdout.check_crossing(
        holdout.load_holdout_policy(path), datetime.date(2020, 1, 1), datetime.date(2020, 12, 31), {"SPY", "HYG"}
    )
    with pytest.raises(holdout.HoldoutCrossingError) as exc:
        bt.run(START, END, ETFS, fetch_table=_raising_fetch, holdout_policy_path=path)
    assert expected.crosses
    assert exc.value.reasons == expected.reasons


def test_pinned_held_out_ticker_refused_with_check_reason(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    path = _policy_file(tmp_path, TICKER_POLICY)
    expected = holdout.check_crossing(
        holdout.load_holdout_policy(path), datetime.date(2020, 1, 1), datetime.date(2020, 12, 31), {"SPY", "HYG"}
    )
    with pytest.raises(holdout.HoldoutCrossingError) as exc:
        bt.run(START, END, ETFS, fetch_table=_raising_fetch, holdout_policy_path=path)
    assert exc.value.reasons == expected.reasons
    assert "ticker HYG is held out" in exc.value.reasons


def test_marked_final_evaluation_allowed_and_recorded_once(tmp_path, monkeypatch):
    name = _setup(tmp_path, monkeypatch)
    path = _policy_file(tmp_path, WINDOW_POLICY)
    reg, exp_id = _registry(tmp_path)
    result = bt.run(
        START,
        END,
        ETFS,
        fetch_table=_raising_fetch,
        final_evaluation=bt.FinalEvaluationMark(exp_id, "holdout-1", "accepted"),
        holdout_policy_path=path,
        registry=reg,
    )
    assert result["stats"] == bt.backtest_stats(_snapshot_panel(tmp_path, name))
    records = reg.final_evaluations()
    assert len(records) == 1
    assert records[0]["experiment_id"] == exp_id
    assert records[0]["holdout_id"] == "holdout-1"
    assert records[0]["verdict"] == "accepted"
    assert records[0]["metrics"] == result["stats"]


def test_repeated_marked_evaluation_writes_no_second_record(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    path = _policy_file(tmp_path, WINDOW_POLICY)
    reg, exp_id = _registry(tmp_path)
    mark = bt.FinalEvaluationMark(exp_id, "holdout-1", "accepted")
    bt.run(START, END, ETFS, fetch_table=_raising_fetch, final_evaluation=mark, holdout_policy_path=path, registry=reg)
    with pytest.raises(RecordError):
        bt.run(START, END, ETFS, fetch_table=_raising_fetch, final_evaluation=mark, holdout_policy_path=path, registry=reg)
    assert len(reg.final_evaluations()) == 1


def test_no_policy_pinned_unchanged_and_no_record(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch)
    path = _policy_file(tmp_path, None)
    reg_path = tmp_path / "reg.jsonl"
    result = bt.run(
        START, END, ETFS, fetch_table=_raising_fetch, holdout_policy_path=path, registry=ExperimentRegistry(str(reg_path))
    )
    assert result == bt.run(START, END, ETFS, fetch_table=_raising_fetch)
    assert not reg_path.exists()


def test_unpinned_access_unchanged_and_no_record(tmp_path, monkeypatch):
    _setup(tmp_path, monkeypatch, pin=False)
    crossing = _policy_file(tmp_path, WINDOW_POLICY)
    null = _policy_file(tmp_path, None, "null.json")
    reg_path = tmp_path / "reg.jsonl"
    calls = []
    result = bt.run(
        START,
        END,
        ETFS,
        fetch_table=_recording_fetch(calls),
        holdout_policy_path=crossing,
        registry=ExperimentRegistry(str(reg_path)),
    )
    assert calls
    assert result == bt.run(START, END, ETFS, fetch_table=_recording_fetch([]), holdout_policy_path=null)
    assert not reg_path.exists()


def test_mark_is_keyword_only_and_off_by_default():
    param = inspect.signature(bt.run).parameters["final_evaluation"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None
