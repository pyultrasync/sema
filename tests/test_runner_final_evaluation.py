"""Hermetic tests for the stock-momentum-basket single final evaluation through the experiment runner."""

import json
import math

import pytest

from ai_sema import basket_trial, experiment_runner, holdout, month_end_returns, snapshot_store
from ai_sema import stock_momentum_basket as smb
from ai_sema.experiment_registry import ExperimentRegistry, canonical_digest
from tests.test_runner_basket_trial import CONFIG, _exact_prices, _panel, _save, _universe, sealed  # noqa: F401

RequestRefused = experiment_runner.RequestRefused

BASE = dict(net=[0.02, 0.01] * 9, exc=[0.012, 0.008] * 9, sp=[0.01, 0.0] * 9)
T_FAIL = {**BASE, "exc": [0.01, -0.01] * 9}
NET_FAIL = {**BASE, "sp": [0.10, -0.05] * 9}
SHARPE_FAIL = {**BASE, "sp": [0.006, 0.004] * 9}
DD_FAIL = dict(net=[0.2] * 8 + [-0.65] + [0.2] * 9, exc=BASE["exc"], sp=[0.0] * 18)


def _policy(tmp_path, extra=()):
    body = {
        "format_version": 1,
        "policy": {
            "periods": [
                {"name": "forward", "start": "2007-07-01", "end": "2008-06-30", "hypothesis": None},
                {"name": "basket-final", "start": "2006-01-01", "end": "2007-06-30", "hypothesis": smb.HYPOTHESIS},
                *extra,
            ],
            "held_out_tickers": [],
        },
    }
    path = tmp_path / "policy.json"
    path.write_text(json.dumps(body))
    return path


def _final_request(tmp_path, names, **over):
    body = {
        "kind": smb.HYPOTHESIS, "universe_snapshot": names[0], "panel_snapshot": names[1],
        "start": "2006-01-01", "end": "2007-06-30", "config": dict(CONFIG), "trials": 3, "final": True,
    }
    body.update(over)
    body = {k: v for k, v in body.items() if v is not None}
    path = tmp_path / "request.json"
    path.write_text(json.dumps(body))
    return path


def _registry(tmp_path):
    return ExperimentRegistry(str(tmp_path / "reg.jsonl"))


def _run(tmp_path, req, policy):
    return experiment_runner.run_request(
        req,
        snapshot_root=tmp_path / "snaps",
        registry=_registry(tmp_path),
        holdout_policy_path=policy,
        commit_reader=lambda: "abc123",
    )


def _fake_steps(net, exc, sp):
    months = basket_trial.realised_months("2006-01-01", "2007-06-30")
    assert len(months) == len(net) == len(exc) == len(sp) == 18
    return [
        basket_trial.TrialMonth(
            month=m,
            formation=basket_trial._formation(m),
            weights=(),
            benchmark_names=(),
            gross_return=n,
            turnover=0.0,
            net_return=n,
            benchmark_return=n - e,
            proxy_returns=(("sp500-proxy", s), ("nasdaq100-proxy", 0.0)),
        )
        for m, n, e, s in zip(months, net, exc, sp)
    ]


def _install(monkeypatch, series):
    steps = _fake_steps(**series)
    monkeypatch.setattr(basket_trial, "walk_forward", lambda *a, **k: steps)


def _forbid_data(monkeypatch):
    def _raise(*a, **k):
        raise AssertionError("data must not be read")

    monkeypatch.setattr(snapshot_store, "list_snapshots", _raise)
    monkeypatch.setattr(snapshot_store, "load_snapshot", _raise)
    monkeypatch.setattr(basket_trial, "walk_forward", _raise)


def _final_entry(tmp_path, series, monkeypatch, **over):
    _install(monkeypatch, series)
    names = _save(tmp_path / "snaps")
    record_id = _run(tmp_path, _final_request(tmp_path, names, **over), _policy(tmp_path))
    (entry,) = _registry(tmp_path).final_evaluations()
    assert entry["experiment_id"] == record_id
    return entry


def _failed(entry):
    return {name for name, c in entry["metrics"]["conditions"].items() if not c["passed"]}


def test_one_sided_t_hand_computed():
    assert basket_trial.one_sided_t([0.01, 0.03, 0.02]) == pytest.approx(2 * math.sqrt(3))
    assert basket_trial.one_sided_t([0.01]) == 0.0
    assert basket_trial.one_sided_t([0.01, 0.01]) == 0.0


def test_sp_proxy_role_declared():
    assert basket_trial.SP_PROXY_ROLE in dict(month_end_returns.PROXY_ROLES)


def test_final_records_single_verdict_end_to_end(tmp_path):
    names = _save(tmp_path / "snaps")
    record_id = _run(tmp_path, _final_request(tmp_path, names), _policy(tmp_path))
    reg = _registry(tmp_path)
    records, finals = reg.records(), reg.final_evaluations()
    assert len(records) == 1 and len(finals) == 1
    entry = finals[0]
    assert entry["holdout_id"] == "basket-final"
    assert entry["experiment_id"] == record_id == records[0].record_id
    conditions = entry["metrics"]["conditions"]
    assert set(conditions) == set(basket_trial.FINAL_CONDITIONS)
    for c in conditions.values():
        assert set(c) == {"value", "threshold", "passed"}
    assert entry["verdict"] == records[0].verdict
    assert entry["verdict"] in {"pass", "fail"}


def test_all_conditions_pass_base(tmp_path, monkeypatch):
    entry = _final_entry(tmp_path, BASE, monkeypatch)
    assert _failed(entry) == set()
    assert entry["verdict"] == "pass"
    assert _registry(tmp_path).records()[0].verdict == "pass"


@pytest.mark.parametrize(
    "series, expected",
    [
        (T_FAIL, "t_net_excess_vs_equal_weight"),
        (NET_FAIL, "net_return_vs_sp500_proxy"),
        (SHARPE_FAIL, "sharpe_vs_sp500_proxy"),
        (DD_FAIL, "max_drawdown_within_limit"),
    ],
)
def test_each_condition_fails_alone(tmp_path, monkeypatch, series, expected):
    entry = _final_entry(tmp_path, series, monkeypatch)
    assert _failed(entry) == {expected}
    assert entry["verdict"] == "fail"


def test_drawdown_limit_default_and_override(tmp_path, monkeypatch):
    default = tmp_path / "default"
    default.mkdir()
    entry = _final_entry(default, DD_FAIL, monkeypatch)
    dd = entry["metrics"]["conditions"]["max_drawdown_within_limit"]
    assert dd["threshold"] == pytest.approx(0.6)
    assert dd["passed"] is False

    override = tmp_path / "override"
    override.mkdir()
    entry = _final_entry(override, DD_FAIL, monkeypatch, max_drawdown_limit=0.7)
    dd = entry["metrics"]["conditions"]["max_drawdown_within_limit"]
    assert dd["threshold"] == pytest.approx(0.7)
    assert dd["passed"] is True
    assert entry["verdict"] == "pass"


def test_second_final_refused_and_unchanged(tmp_path, monkeypatch):
    _install(monkeypatch, BASE)
    names = _save(tmp_path / "snaps")
    _run(tmp_path, _final_request(tmp_path, names), _policy(tmp_path))
    finals = _registry(tmp_path).final_evaluations()
    records = _registry(tmp_path).records()
    assert len(finals) == 1 and len(records) == 1
    with pytest.raises(RequestRefused) as info:
        _run(tmp_path, _final_request(tmp_path, names, trials=5), _policy(tmp_path))
    assert info.value.reason == "registry-refused"
    assert "already recorded" in info.value.detail
    assert _registry(tmp_path).final_evaluations() == finals
    assert _registry(tmp_path).records() == records


def _refused(tmp_path, req, policy, reason):
    with pytest.raises(RequestRefused) as info:
        _run(tmp_path, req, policy)
    assert info.value.reason == reason
    assert not (tmp_path / "reg.jsonl").exists()
    return info.value


def test_development_request_cannot_reach_2018(tmp_path, monkeypatch):
    _forbid_data(monkeypatch)
    names = ("x", "y")
    dev = _final_request(tmp_path, names, start="2017-06-01", end="2018-01-31", final=None)
    _refused(tmp_path, dev, holdout.DEFAULT_POLICY_PATH, "holdout-crossing")
    not_final = _final_request(tmp_path, names, start="2017-06-01", end="2018-01-31", final=False)
    _refused(tmp_path, not_final, holdout.DEFAULT_POLICY_PATH, "request-malformed")


@pytest.mark.parametrize(
    "over, extra",
    [
        ({"start": "2005-12-01"}, ()),
        ({"end": "2007-07-31"}, ()),
        ({}, ({"name": "trend-reserve", "start": "2005-01-01", "end": "2005-03-31", "hypothesis": "tsmom-backtest"},)),
    ],
)
def test_final_outside_reserved_period_refused(tmp_path, monkeypatch, over, extra):
    _forbid_data(monkeypatch)
    req = _final_request(tmp_path, ("x", "y"), **over)
    _refused(tmp_path, req, _policy(tmp_path, extra), "holdout-crossing")


def test_final_default_policy_gate(tmp_path):
    names = ("x", "y")
    inside = _final_request(tmp_path, names, start="2018-01-01", end="2026-10-31")
    _refused(tmp_path, inside, holdout.DEFAULT_POLICY_PATH, "snapshot-missing")
    beyond = _final_request(tmp_path, names, start="2018-01-01", end="2026-11-30")
    _refused(tmp_path, beyond, holdout.DEFAULT_POLICY_PATH, "holdout-crossing")


def test_final_without_reserved_period(tmp_path):
    path = tmp_path / "forward-only.json"
    path.write_text(json.dumps({
        "format_version": 1,
        "policy": {
            "periods": [{"name": "forward", "start": "2007-07-01", "end": "2008-06-30", "hypothesis": None}],
            "held_out_tickers": [],
        },
    }))
    _refused(tmp_path, _final_request(tmp_path, ("x", "y")), path, "kind-not-allowed")


@pytest.mark.parametrize(
    "over",
    [
        {"final": "yes"},
        {"max_drawdown_limit": 0},
        {"max_drawdown_limit": 1.5},
        {"max_drawdown_limit": True},
        {"max_drawdown_limit": float("nan")},
    ],
)
def test_final_request_malformed(tmp_path, over):
    req = _final_request(tmp_path, ("x", "y"), **over)
    _refused(tmp_path, req, _policy(tmp_path), "request-malformed")


PIN_FINAL_CONFIG_DIGEST = "30cb84a2314d4e8666f4681eec14da3a10549aed9746d45c6de7b4a8c74814fb"
PIN_FINAL_METRICS_DIGEST = "75440a86fb9779ed09aea578319db2909e68bfb9ba0b5c8df73ef860f63196cf"
PIN_FINAL_DEFLATED_P = 1.060060327094811e-12
PIN_FINAL_ENTRY_DIGEST = "6f6b2646d49ab73c453cda35422c299c5067ba1f03cd6efc0ca0640e3d9608ce"
LIQUID = ("AAA", "BBB", "CCC", "DDD", "EEE")


def _forward_only(tmp_path):
    path = tmp_path / "forward-only.json"
    path.write_text(json.dumps({
        "format_version": 1,
        "policy": {
            "periods": [{"name": "forward", "start": "2007-07-01", "end": "2008-06-30", "hypothesis": None}],
            "held_out_tickers": [],
        },
    }))
    return path


def test_final_without_new_settings_matches_pin(tmp_path):
    names = _save(tmp_path / "snaps", panel=_panel(_exact_prices()))
    _run(tmp_path, _final_request(tmp_path, names), _policy(tmp_path))
    reg = _registry(tmp_path)
    [rec] = reg.records()
    [entry] = reg.final_evaluations()
    assert rec.config_digest == PIN_FINAL_CONFIG_DIGEST
    rest = {k: v for k, v in rec.metrics.items() if k != "deflated_p_value"}
    assert canonical_digest(rest) == PIN_FINAL_METRICS_DIGEST
    assert rec.metrics["deflated_p_value"] == pytest.approx(PIN_FINAL_DEFLATED_P, rel=1e-9)
    assert canonical_digest(entry["metrics"]) == PIN_FINAL_ENTRY_DIGEST
    assert entry["verdict"] == "fail"


def test_final_floor_and_gate_off_match_trial(tmp_path, monkeypatch):
    u = _universe()
    u["dollar_volume"] = [2e7 if t in LIQUID else 3e6 for t in u["ticker"]]
    p = _panel()
    p.loc[p.index >= "2006-06", smb.INDEX_COLUMN] = 150.0
    cfg = {**CONFIG, "min_dollar_volume": 5e6, "regime_gate": False}
    real = basket_trial.walk_forward
    captured = []
    monkeypatch.setattr(basket_trial, "walk_forward", lambda *a, **k: captured.append(real(*a, **k)) or captured[-1])
    final = tmp_path / "final"
    names = _save(final / "snaps", universe_frame=u, panel=p)
    _run(final, _final_request(final, names, config=cfg), _policy(final))
    [fin] = _registry(final).records()
    trial = tmp_path / "trial"
    names = _save(trial / "snaps", universe_frame=u, panel=p)
    _run(trial, _final_request(trial, names, config=cfg, final=None), _forward_only(trial))
    [tri] = _registry(trial).records()
    assert fin.metrics == tri.metrics
    steps = captured[0]
    for step in steps:
        assert {t for t, _ in step.weights} <= set(LIQUID)
        assert step.benchmark_names == LIQUID
    months = basket_trial.realised_months("2006-01-01", "2007-06-30")
    on = real(u[u["dollar_volume"] >= 5e6], p, months, basket_trial.parse_config({**CONFIG, "min_dollar_volume": 5e6}))
    closed = [i for i, s in enumerate(on) if s.weights == ()]
    assert closed
    for i in closed:
        assert steps[i].weights != ()


def test_final_floor_without_dollar_volume_refused(tmp_path):
    names = _save(tmp_path / "snaps", universe_frame=_universe().drop(columns=["dollar_volume"]))
    req = _final_request(tmp_path, names, config={**CONFIG, "min_dollar_volume": 5e6})
    err = _refused(tmp_path, req, _policy(tmp_path), "snapshot-lacks-data")
    assert "lacks dollar volume" in err.detail


@pytest.mark.parametrize("over", [{"regime_gate": 1}, {"min_dollar_volume": "5e6"}, {"min_dollar_volume": 1_000_000.0}])
def test_final_new_setting_validation_matches_trial(tmp_path, over):
    _refused(tmp_path, _final_request(tmp_path, ("x", "y"), config={**CONFIG, **over}), _policy(tmp_path), "request-malformed")
