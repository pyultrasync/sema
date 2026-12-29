"""Hermetic tests for the read-only final evaluation readiness check."""

import json
from datetime import date

import pytest
from click.testing import CliRunner

from ai_sema import experiment_runner, final_readiness, month_end_returns, month_end_universe, snapshot_store
from ai_sema.cli import cli
from ai_sema.experiment_registry import ExperimentRegistry
from tests.test_runner_basket_trial import CONFIG, _panel, _save, _universe, sealed  # noqa: F401
from tests.test_runner_final_evaluation import _final_request, _policy

RequestRefused = experiment_runner.RequestRefused
MISSING_UNIVERSE = "us-month-end-universe__2007-06-30__2099-01-01"
MISSING_PANEL = "us-month-end-return-panel__2007-06-30__2099-01-01"


def _save_at(root, universe_frame=None, panel=None, as_of=date(2007, 6, 30), pulled_on=date(2007, 7, 15)):
    u = snapshot_store.save_snapshot(
        _universe() if universe_frame is None else universe_frame,
        source=month_end_universe.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=pulled_on, root=root,
    )
    p = snapshot_store.save_snapshot(
        _panel() if panel is None else panel,
        source=month_end_returns.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=pulled_on, root=root,
    )
    return u, p


def _registry(tmp_path):
    return ExperimentRegistry(str(tmp_path / "reg.jsonl"))


def _check(tmp_path, req, policy):
    return final_readiness.check(
        req, snapshot_root=tmp_path / "snaps", registry=_registry(tmp_path), holdout_policy_path=policy
    )


def _runner(tmp_path, req, policy):
    return experiment_runner.run_request(
        req,
        snapshot_root=tmp_path / "snaps",
        registry=_registry(tmp_path),
        holdout_policy_path=policy,
        commit_reader=lambda: "abc123",
    )


def _names(result):
    return {r for r, _ in result.reasons}


def _cli(tmp_path, req, policy):
    return CliRunner().invoke(
        cli,
        [
            "final-readiness", str(req),
            "--store-root", str(tmp_path / "snaps"),
            "--registry", str(tmp_path / "reg.jsonl"),
            "--holdout-policy", str(policy),
        ],
    )


def _ready(tmp_path):
    names = _save_at(tmp_path / "snaps")
    return _final_request(tmp_path, names), _policy(tmp_path)


def _malformed(tmp_path):
    names = _save_at(tmp_path / "snaps")
    return _final_request(tmp_path, names, trials=0), _policy(tmp_path)


def _no_basket_period(tmp_path):
    names = _save_at(tmp_path / "snaps")
    body = {
        "format_version": 1,
        "policy": {
            "periods": [{"name": "forward", "start": "2007-07-01", "end": "2008-06-30", "hypothesis": None}],
            "held_out_tickers": [],
        },
    }
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps(body))
    return _final_request(tmp_path, names), policy


def _crossing(tmp_path):
    names = _save_at(tmp_path / "snaps")
    return _final_request(tmp_path, names, end="2007-05-31"), _policy(tmp_path)


def _missing(tmp_path):
    names = _save_at(tmp_path / "snaps")
    return _final_request(tmp_path, names, universe_snapshot=MISSING_UNIVERSE), _policy(tmp_path)


def _lacks_data(tmp_path):
    tickers = sorted(_universe()["ticker"].unique())
    members = {m: tickers for m in _panel().index if m != "2006-03"}
    names = _save_at(tmp_path / "snaps", universe_frame=_universe(members))
    return _final_request(tmp_path, names), _policy(tmp_path)


def _already_recorded(tmp_path):
    req, policy = _ready(tmp_path)
    _runner(tmp_path, req, policy)
    return req, policy


SCENARIOS = {
    "request-malformed": _malformed,
    "kind-not-allowed": _no_basket_period,
    "holdout-crossing": _crossing,
    "snapshot-missing": _missing,
    "snapshot-lacks-data": _lacks_data,
    "registry-refused": _already_recorded,
}


def test_scenarios_cover_every_runner_reason():
    assert set(SCENARIOS) == set(experiment_runner.REFUSAL_REASONS)


@pytest.mark.parametrize("reason", sorted(SCENARIOS))
def test_check_names_runner_reason(tmp_path, reason):
    req, policy = SCENARIOS[reason](tmp_path)
    names = _names(_check(tmp_path, req, policy))
    assert reason in names
    with pytest.raises(RequestRefused) as info:
        _runner(tmp_path, req, policy)
    assert info.value.reason == reason
    assert info.value.reason in names


def test_ready_request(tmp_path):
    req, policy = _ready(tmp_path)
    result = _check(tmp_path, req, policy)
    assert result.ready is True
    assert result.reasons == ()
    assert result.last_month == "2007-06"
    assert [role for role, _, _ in result.snapshot_ends] == ["universe", "panel"]
    assert all(ok for _, _, ok in result.snapshot_ends)
    out = _cli(tmp_path, req, policy)
    assert out.exit_code == 0, out.output
    assert out.output.strip().splitlines()[-1] == "ready"


def test_all_reasons_listed(tmp_path):
    names = _save_at(tmp_path / "snaps")
    req = _final_request(tmp_path, names, end="2007-05-31", panel_snapshot=MISSING_PANEL)
    policy = _policy(tmp_path)
    found = _names(_check(tmp_path, req, policy))
    assert {"holdout-crossing", "snapshot-missing", final_readiness.NOT_AT_LAST_MONTH} <= found
    with pytest.raises(RequestRefused) as info:
        _runner(tmp_path, req, policy)
    assert info.value.reason == "holdout-crossing"


def test_snapshot_not_at_last_month(tmp_path):
    names = _save(tmp_path / "snaps")
    result = _check(tmp_path, _final_request(tmp_path, names), _policy(tmp_path))
    assert [r for r, _ in result.reasons] == [final_readiness.NOT_AT_LAST_MONTH] * 2
    assert [ok for _, _, ok in result.snapshot_ends] == [False, False]
    lines = final_readiness.render(result)
    assert [line for line in lines if " snapshot " in line and ": ends in " in line] == [
        f"universe snapshot {names[0]}: ends in 2007-06: no",
        f"panel snapshot {names[1]}: ends in 2007-06: no",
    ]
    assert lines[-1] == "not ready"


def test_not_final_request(tmp_path):
    names = _save_at(tmp_path / "snaps")
    policy = _policy(tmp_path)
    result = _check(tmp_path, _final_request(tmp_path, names, final=None), policy)
    assert _names(result) == {final_readiness.NOT_FINAL}
    assert result.snapshot_ends == ()
    trend = tmp_path / "trend.json"
    trend.write_text(
        json.dumps({"kind": experiment_runner.TREND_KIND, "snapshot": "s", "start": "2006-01-01", "end": "2007-06-30"})
    )
    assert _names(_check(tmp_path, trend, policy)) == {final_readiness.NOT_FINAL}


def test_check_writes_nothing(tmp_path):
    req, policy = _already_recorded(tmp_path)
    before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert not _check(tmp_path, req, policy).ready
    out = _cli(tmp_path, req, policy)
    assert out.exit_code == 1, out.output
    after = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
    assert after == before
    absent = tmp_path / "absent.jsonl"
    final_readiness.check(
        req, snapshot_root=tmp_path / "snaps", registry=ExperimentRegistry(str(absent)), holdout_policy_path=policy
    )
    assert not absent.exists()


def test_cli_not_ready_exit_1(tmp_path):
    req, policy = _missing(tmp_path)
    out = _cli(tmp_path, req, policy)
    assert out.exit_code == 1, out.output
    lines = out.output.strip().splitlines()
    assert any(line.startswith("not ready: snapshot-missing:") for line in lines)
    assert lines[-1] == "not ready"
