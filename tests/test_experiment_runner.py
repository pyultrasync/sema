"""Hermetic tests for the headless experiment runner: no fetch, no send, no ledger."""

import json
import os
import socket
from datetime import date

import pandas as pd
import pytest

from ai_sema import (
    experiment_runner,
    holdout,
    market_data,
    snapshot_store,
    tracker,
    tsmom,
    tsmom_backtest,
    universe,
)
from ai_sema.experiment_registry import ExperimentRegistry, canonical_digest
from telegram_bot import notifier

RequestRefused = experiment_runner.RequestRefused


def _forbidden(name):
    def _raise(*args, **kwargs):
        raise AssertionError(f"{name} must not be called")

    return _raise


@pytest.fixture(autouse=True)
def sealed(monkeypatch, tmp_path):
    monkeypatch.delenv("AI_SEMA_SNAPSHOT_PIN", raising=False)
    paper = tmp_path / "paper.jsonl"
    baskets = tmp_path / "baskets.json"
    monkeypatch.setenv("AI_SEMA_LEDGER_PATH", str(paper))
    monkeypatch.setenv("SEMA_TRACK_LEDGER", str(baskets))
    monkeypatch.setattr(universe, "_fetch_table", _forbidden("universe._fetch_table"))
    monkeypatch.setattr(market_data, "_download_history", _forbidden("market_data._download_history"))
    monkeypatch.setattr(market_data, "_sharadar_fetch", _forbidden("market_data._sharadar_fetch"))
    monkeypatch.setattr(tracker, "record_basket", _forbidden("tracker.record_basket"))
    monkeypatch.setattr(notifier, "send_telegram_message", _forbidden("notifier.send_telegram_message"))
    monkeypatch.setattr(socket.socket, "connect", _forbidden("socket.socket.connect"))
    yield
    assert not paper.exists()
    assert not baskets.exists()


def _frame(months=36, drop=None):
    index = [f"{2010 + i // 12}-{i % 12 + 1:02d}" for i in range(months)]
    frame = pd.DataFrame(
        {etf: [100 * (1 + 0.01 * i * (j + 1)) for i in range(months)] for j, etf in enumerate(tsmom.TSMOM_ETFS)},
        index=index,
    )
    return frame.drop(columns=[drop]) if drop is not None else frame


def _save(frame, root):
    return snapshot_store.save_snapshot(
        frame, source="tsmom-panel", as_of=date(2012, 12, 31), pulled_on=date(2013, 1, 1), root=root
    )


def _snapshot(root, months=36, drop=None):
    return _save(_frame(months, drop), root)


def _request(tmp_path, **over):
    body = {"kind": experiment_runner.TREND_KIND, "start": "2010-01-01", "end": "2012-12-31"}
    body.update(over)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(body))
    return path


def _policy(tmp_path, policy=None):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({"format_version": 1, "policy": policy}))
    return path


def _registry(tmp_path):
    return ExperimentRegistry(str(tmp_path / "reg.jsonl"))


def _run(tmp_path, req, policy_path=None):
    return experiment_runner.run_request(
        req,
        snapshot_root=tmp_path / "snaps",
        registry=_registry(tmp_path),
        holdout_policy_path=_policy(tmp_path) if policy_path is None else policy_path,
        commit_reader=lambda: "abc123",
    )


def _refusal(tmp_path, req, policy_path=None):
    with pytest.raises(RequestRefused) as info:
        _run(tmp_path, req, policy_path)
    assert not (tmp_path / "reg.jsonl").exists()
    return info.value.reason


def test_allowed_request_writes_one_complete_record(tmp_path):
    name = _snapshot(tmp_path / "snaps")
    record_id = _run(tmp_path, _request(tmp_path, snapshot=name))
    records = _registry(tmp_path).records()
    assert len(records) == 1
    rec = records[0]
    assert rec.record_id == record_id
    assert rec.hypothesis_id == experiment_runner.TREND_KIND
    assert rec.data_snapshot_id == name
    assert rec.repository_commit == "abc123"
    assert rec.verdict == experiment_runner.RECORD_VERDICT
    assert rec.format_version == 1
    assert rec.config_digest == canonical_digest(
        {"kind": experiment_runner.TREND_KIND, "start": "2010-01-01", "end": "2012-12-31", "etfs": list(tsmom.TSMOM_ETFS)}
    )
    frame = _frame()
    panel = {etf: [float(v) for v in frame[etf]] for etf in tsmom.TSMOM_ETFS}
    assert rec.metrics == tsmom_backtest.backtest_stats(panel)


@pytest.mark.parametrize("kind", ["tsmom-backtest-v2", "TSMOM-BACKTEST"])
def test_disallowed_kind_refused(tmp_path, kind):
    name = _snapshot(tmp_path / "snaps")
    assert _refusal(tmp_path, _request(tmp_path, snapshot=name, kind=kind)) == "kind-not-allowed"


def test_missing_snapshot_refused(tmp_path):
    _snapshot(tmp_path / "snaps")
    assert _refusal(tmp_path, _request(tmp_path, snapshot="tsmom-panel__2099-01-01__2099-01-02")) == "snapshot-missing"


def _nan_frame():
    frame = _frame()
    frame.loc["2011-06", tsmom.TSMOM_ETFS[0]] = float("nan")
    return frame


LACKING = {
    "dropped-etf": (lambda: _frame(drop=tsmom.TSMOM_ETFS[0]), {}),
    "start-before": (_frame, {"start": "2009-06-01"}),
    "end-after": (_frame, {"end": "2014-01-31"}),
    "nan-in-window": (_nan_frame, {}),
}


@pytest.mark.parametrize("case", sorted(LACKING))
def test_snapshot_lacking_data_refused(tmp_path, case):
    build, over = LACKING[case]
    name = _save(build(), tmp_path / "snaps")
    assert _refusal(tmp_path, _request(tmp_path, snapshot=name, **over)) == "snapshot-lacks-data"


def _write(tmp_path, text):
    path = tmp_path / "request.json"
    path.write_text(text)
    return path


MALFORMED = {
    "invalid-json": lambda t, n: _write(t, "{not json"),
    "json-list": lambda t, n: _write(t, json.dumps([n])),
    "missing-key": lambda t, n: _write(t, json.dumps({"kind": experiment_runner.TREND_KIND, "snapshot": n, "start": "2010-01-01"})),
    "extra-key": lambda t, n: _request(t, snapshot=n, extra="x"),
    "non-iso-date": lambda t, n: _request(t, snapshot=n, start="2010-1-1"),
    "start-after-end": lambda t, n: _request(t, snapshot=n, start="2012-12-31", end="2010-01-01"),
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_malformed_request_refused(tmp_path, case):
    name = _snapshot(tmp_path / "snaps")
    assert _refusal(tmp_path, MALFORMED[case](tmp_path, name)) == "request-malformed"


HOLDOUT = {"reserved_period": {"start": "2011-01-01", "end": "2011-12-31"}, "held_out_tickers": []}


def test_holdout_crossing_refused(tmp_path):
    name = _snapshot(tmp_path / "snaps")
    policy_path = _policy(tmp_path, HOLDOUT)
    assert isinstance(holdout.load_holdout_policy(policy_path), holdout.HoldoutPolicy)
    assert _refusal(tmp_path, _request(tmp_path, snapshot=name), policy_path) == "holdout-crossing"


def _snapshot_to_2026_10(root):
    index = list(pd.period_range("2023-11", "2026-10", freq="M").strftime("%Y-%m"))
    frame = pd.DataFrame(
        {etf: [100 * (1 + 0.01 * i * (j + 1)) for i in range(len(index))] for j, etf in enumerate(tsmom.TSMOM_ETFS)},
        index=index,
    )
    return snapshot_store.save_snapshot(
        frame, source="tsmom-panel", as_of=date(2026, 10, 31), pulled_on=date(2026, 10, 14), root=root
    )


def test_shipped_holdout_allows_window_ending_2026_10_31(tmp_path):
    name = _snapshot_to_2026_10(tmp_path / "snaps")
    req = _request(tmp_path, snapshot=name, start="2023-11-01", end="2026-10-31")
    _run(tmp_path, req, holdout.DEFAULT_POLICY_PATH)
    assert len(_registry(tmp_path).records()) == 1


def test_shipped_holdout_refuses_window_ending_2026_11_01(tmp_path):
    name = _snapshot_to_2026_10(tmp_path / "snaps")
    req = _request(tmp_path, snapshot=name, start="2023-11-01", end="2026-11-01")
    assert _refusal(tmp_path, req, holdout.DEFAULT_POLICY_PATH) == "holdout-crossing"


def test_repeat_request_refused_by_registry(tmp_path):
    name = _snapshot(tmp_path / "snaps")
    req = _request(tmp_path, snapshot=name)
    _run(tmp_path, req)
    with pytest.raises(RequestRefused) as info:
        _run(tmp_path, req)
    assert info.value.reason == "registry-refused"
    assert len(_registry(tmp_path).records()) == 1


def test_every_emitted_reason_is_in_fixed_set(tmp_path):
    reasons = set()

    def collect(sub, req_of, policy=None):
        sub.mkdir()
        name = _snapshot(sub / "snaps")
        with pytest.raises(RequestRefused) as info:
            _run(sub, req_of(sub, name), _policy(sub, policy))
        reasons.add(info.value.reason)

    collect(tmp_path / "a", lambda t, n: _write(t, "{not json"))
    collect(tmp_path / "b", lambda t, n: _request(t, snapshot=n, kind="other"))
    collect(tmp_path / "c", lambda t, n: _request(t, snapshot=n), HOLDOUT)
    collect(tmp_path / "d", lambda t, n: _request(t, snapshot="tsmom-panel__2099-01-01__2099-01-02"))
    collect(tmp_path / "e", lambda t, n: _request(t, snapshot=n, end="2014-01-31"))

    sub = tmp_path / "f"
    sub.mkdir()
    req = _request(sub, snapshot=_snapshot(sub / "snaps"))
    _run(sub, req)
    with pytest.raises(RequestRefused) as info:
        _run(sub, req)
    reasons.add(info.value.reason)

    assert reasons == set(experiment_runner.REFUSAL_REASONS)
    with pytest.raises(ValueError):
        RequestRefused("bogus", "x")


def _main(tmp_path, args):
    return experiment_runner.main(
        args,
        snapshot_root=tmp_path / "snaps",
        registry=_registry(tmp_path),
        holdout_policy_path=_policy(tmp_path),
        commit_reader=lambda: "abc123",
    )


def test_bare_call_prints_usage_exits_zero(tmp_path, capsys):
    assert _main(tmp_path, []) == 0
    assert experiment_runner.USAGE in capsys.readouterr().out
    assert not (tmp_path / "reg.jsonl").exists()


def test_main_runs_by_default_and_refuses(tmp_path, monkeypatch, capsys):
    for key in [k for k in os.environ if k.startswith("AI_SEMA_") and k != "AI_SEMA_LEDGER_PATH"]:
        monkeypatch.delenv(key)
    name = _snapshot(tmp_path / "snaps")
    assert _main(tmp_path, [str(_request(tmp_path, snapshot=name))]) == 0
    records = _registry(tmp_path).records()
    assert len(records) == 1
    assert capsys.readouterr().out == f"recorded {records[0].record_id}\n"
    assert _main(tmp_path, [str(_request(tmp_path, snapshot=name, kind="other"))]) == 1
    assert capsys.readouterr().err.startswith("refused: kind-not-allowed")
    assert len(_registry(tmp_path).records()) == 1
