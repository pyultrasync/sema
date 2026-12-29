import datetime
import json

from ai_sema import basket_artifact, experiment_registry
from ai_sema import stock_momentum_basket as smb
from ai_sema.experiment_registry import ExperimentRegistry
from tests.test_stock_momentum_basket import MONTH, SECTORS, _default_prices, _store

TODAY = datetime.date(2007, 1, 15)


def _record(hypothesis_id: str, metrics: dict) -> dict:
    return {
        "hypothesis_id": hypothesis_id,
        "config_digest": "digest",
        "data_snapshot_id": "snapshot",
        "repository_commit": "commit",
        "metrics": metrics,
        "verdict": "unreviewed" if hypothesis_id == smb.HYPOTHESIS else "rejected",
        "format_version": experiment_registry.FORMAT_VERSION,
    }


def _registry(tmp_path) -> str:
    path = str(tmp_path / "experiments.jsonl")
    registry = ExperimentRegistry(path)
    registry.append(_record(
        smb.HYPOTHESIS,
        {"benchmark_returns": [0.01, 0.02], "excess_vs_equal_weight": 0.03, "sharpe": 0.4},
    ))
    registry.append(_record("other-hypothesis", {"sharpe": 9.9}))
    return path


def _run(tmp_path, monkeypatch, *, root=None, registry_path=None):
    out = tmp_path / "artifacts" / "a.json"
    code = basket_artifact.main(
        [],
        root=_store(tmp_path) if root is None else root,
        registry_path=_registry(tmp_path) if registry_path is None else registry_path,
        path=out,
        today=TODAY,
    )
    assert code == 0
    return json.loads(out.read_text(encoding="utf-8")), out


def _one_err_line(capsys) -> str:
    err = capsys.readouterr().err
    assert "Traceback" not in err
    lines = err.strip().splitlines()
    assert len(lines) == 1
    return lines[0]


def test_writes_complete_artifact(tmp_path, monkeypatch):
    artifact, _ = _run(tmp_path, monkeypatch)
    assert artifact["date"] == "2007-01-15"
    holdings = artifact["gated"]["holdings"]
    assert isinstance(holdings, list) and holdings
    for h in holdings:
        assert isinstance(h, dict)
        assert "ticker" in h and "weight" in h
    assert "baseline" in artifact
    assert artifact["regime"]["state"] in smb.GATE_STATES
    experiment = artifact["experiment"]
    assert experiment["status"] == "recorded"
    assert experiment["verdict"] == "unreviewed"
    assert experiment["label"] == smb.LABEL
    assert len(artifact["benchmark_lines"]) == 2


def test_snapshot_month_is_fixture_month(tmp_path, monkeypatch):
    artifact, _ = _run(tmp_path, monkeypatch)
    assert artifact["snapshot_month"] == MONTH


def test_baseline_at_least_five_names(tmp_path, monkeypatch):
    artifact, _ = _run(tmp_path, monkeypatch)
    baseline = artifact["baseline"]
    assert len(baseline["holdings"]) >= smb.MIN_BASELINE_NAMES
    assert baseline["complete"] is True
    assert baseline["reason"] is None


def test_short_baseline_records_reason(tmp_path, monkeypatch):
    keep = sorted(SECTORS)[:3]
    sectors = {t: SECTORS[t] for t in keep}
    prices = {t: p for t, p in _default_prices().items() if t in keep}
    artifact, _ = _run(tmp_path, monkeypatch, root=_store(tmp_path, sectors=sectors, prices=prices))
    assert "baseline" in artifact
    assert artifact["baseline"]["complete"] is False
    assert artifact["baseline"]["reason"] == "only 3 eligible names; at least 5 required"


def test_bare_run_one_line_no_traceback(tmp_path, monkeypatch, capsys):
    out = tmp_path / "a.json"
    code = basket_artifact.main(
        [], root=tmp_path / "empty", registry_path=str(tmp_path / "r.jsonl"), path=out
    )
    assert code == 1
    line = _one_err_line(capsys)
    assert line.startswith("basket-artifact: ")
    assert not out.exists()


def test_holdout_refusal_one_line(tmp_path, monkeypatch, capsys):
    policy = tmp_path / "policy.json"
    policy.write_text(json.dumps({
        "format_version": 1,
        "policy": {
            "periods": [{"name": "test", "start": "2006-01-01", "end": "2006-12-31", "hypothesis": None}],
            "held_out_tickers": [],
        },
    }), encoding="utf-8")
    out = tmp_path / "a.json"
    code = basket_artifact.main(
        [],
        root=_store(tmp_path),
        registry_path=_registry(tmp_path),
        policy_path=policy,
        path=out,
        today=datetime.date(2007, 3, 1),
    )
    assert code != 0
    assert "holdout-crossing" in _one_err_line(capsys)
    assert not out.exists()


def test_no_experiment_record(tmp_path, monkeypatch):
    artifact, _ = _run(tmp_path, monkeypatch, registry_path=str(tmp_path / "empty.jsonl"))
    assert artifact["experiment"]["status"] == "none"
    assert artifact["benchmark_lines"] == ["no benchmark recorded for stock-momentum-basket"]


def test_atomic_write_leaves_no_tmp(tmp_path, monkeypatch):
    _, out = _run(tmp_path, monkeypatch)
    assert out.exists()
    assert list(out.parent.glob("*.tmp")) == []


def test_extra_args_print_usage(tmp_path, monkeypatch, capsys):
    out = tmp_path / "a.json"
    assert basket_artifact.main(["x"], registry_path=str(tmp_path / "r.jsonl"), path=out) == 2
    assert capsys.readouterr().err.strip() == basket_artifact.USAGE
    assert not out.exists()
