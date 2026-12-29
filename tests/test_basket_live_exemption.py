"""Hermetic tests for the live basket artifact's default build: it needs no setting, writes only
today's or the previous calendar month, and never records. Only the artifact writer skips the
reservation refusal; every other path still refuses. No network, no wall clock, tmp_path roots only."""

import ast
import datetime
import inspect
import json
import socket
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai_sema import basket_artifact, basket_command, experiment_runner, holdout
from ai_sema import stock_momentum_basket as smb
from ai_sema import tsmom_backtest as bt
from ai_sema.cli import cli
from tests.test_basket_artifact import _registry
from tests.test_experiment_runner import HOLDOUT
from tests.test_experiment_runner import _policy as trend_policy
from tests.test_experiment_runner import _request as trend_request
from tests.test_experiment_runner import _run as trend_run
from tests.test_experiment_runner import _snapshot as trend_snapshot
from tests.test_pinned_holdout_enforcement import END, ETFS, START, WINDOW_POLICY, _policy_file, _raising_fetch
from tests.test_pinned_holdout_enforcement import _setup as pin_setup
from tests.test_runner_final_evaluation import _final_request
from tests.test_runner_final_evaluation import _policy as final_policy
from tests.test_runner_final_evaluation import _run as final_run
from tests.test_stock_momentum_basket import MONTH, _store

ROOT = Path(__file__).resolve().parent.parent
REMOVED_SETTINGS = ("AI_SEMA_BASKET_ARTIFACT", "AI_SEMA_BASKET_LIVE_EXEMPT")


def _reserved_policy(tmp_path):
    path = tmp_path / "policy.json"
    path.write_text(json.dumps({
        "format_version": 1,
        "policy": {
            "periods": [
                {"name": "basket-final", "start": "2006-01-01", "end": "2006-12-31", "hypothesis": smb.HYPOTHESIS},
                {"name": "forward", "start": "2007-01-01", "end": "2007-12-31", "hypothesis": None},
            ],
            "held_out_tickers": [],
        },
    }))
    return path


def _main(tmp_path, monkeypatch, today, *, registry_path, root=None, policy_path=None, setting=None):
    for name in REMOVED_SETTINGS:
        if setting is None:
            monkeypatch.delenv(name, raising=False)
        else:
            monkeypatch.setenv(name, setting)
    out = tmp_path / "artifacts" / "a.json"
    code = basket_artifact.main(
        [],
        root=_store(tmp_path) if root is None else root,
        registry_path=registry_path,
        policy_path=_reserved_policy(tmp_path) if policy_path is None else policy_path,
        path=out,
        today=today,
    )
    return code, out


def test_default_current_month_written_registry_unchanged(tmp_path, monkeypatch):
    reg = _registry(tmp_path)
    before = Path(reg).read_bytes()
    code, out = _main(tmp_path, monkeypatch, datetime.date(2006, 12, 31), registry_path=reg)
    assert code == 0
    artifact = json.loads(out.read_text(encoding="utf-8"))
    assert artifact["snapshot_month"] == MONTH
    assert artifact["label"] == smb.LABEL
    assert "EXPERIMENTAL" in artifact["label"]
    assert Path(reg).read_bytes() == before


def test_default_absent_registry_stays_absent(tmp_path, monkeypatch):
    reg = tmp_path / "none.jsonl"
    code, _ = _main(tmp_path, monkeypatch, datetime.date(2006, 12, 31), registry_path=str(reg))
    assert code == 0
    assert not reg.exists()


def test_default_previous_month_written_across_year(tmp_path, monkeypatch):
    code, out = _main(tmp_path, monkeypatch, datetime.date(2007, 1, 15), registry_path=_registry(tmp_path))
    assert code == 0
    assert out.exists()
    assert json.loads(out.read_text(encoding="utf-8"))["snapshot_month"] == MONTH


def test_older_reserved_month_refused(tmp_path, monkeypatch, capsys):
    code, out = _main(tmp_path, monkeypatch, datetime.date(2007, 2, 1), registry_path=_registry(tmp_path))
    assert code == 1
    policy = tmp_path / "policy.json"
    reasons = holdout.check_crossing(
        holdout.load_holdout_policy(policy),
        datetime.date(2005, 12, 1),
        datetime.date(2006, 12, 31),
        [],
        hypothesis=smb.HYPOTHESIS,
    ).reasons
    assert capsys.readouterr().err.strip() == "basket-artifact: basket-refused: holdout-crossing: " + "; ".join(reasons)
    assert not out.exists()


def test_older_unreserved_month_refused(tmp_path, monkeypatch, capsys):
    code, out = _main(
        tmp_path,
        monkeypatch,
        datetime.date(2007, 2, 1),
        registry_path=_registry(tmp_path),
        policy_path=holdout.DEFAULT_POLICY_PATH,
    )
    assert code == 1
    assert not out.exists()
    assert capsys.readouterr().err.startswith("basket-artifact: old-month: 2006-12 ")


@pytest.mark.parametrize("setting", ["1", "0", ""])
def test_leftover_setting_values_are_ignored(tmp_path, monkeypatch, setting):
    code, out = _main(
        tmp_path, monkeypatch, datetime.date(2006, 12, 31), registry_path=_registry(tmp_path), setting=setting
    )
    assert code == 0
    assert out.exists()

    sub = tmp_path / "older"
    sub.mkdir()
    code, out = _main(sub, monkeypatch, datetime.date(2007, 2, 1), registry_path=_registry(sub), setting=setting)
    assert code == 1
    assert not out.exists()


def _trend_experiment(tmp_path, monkeypatch):
    name = trend_snapshot(tmp_path / "snaps")
    with pytest.raises(experiment_runner.RequestRefused) as exc:
        trend_run(tmp_path, trend_request(tmp_path, snapshot=name), trend_policy(tmp_path, HOLDOUT))
    return f"{exc.value.reason}|{exc.value}"


def _basket_trial(tmp_path, monkeypatch):
    req = _final_request(tmp_path, ("x", "y"), start="2017-06-01", end="2018-01-31", final=None)
    with pytest.raises(experiment_runner.RequestRefused) as exc:
        final_run(tmp_path, req, holdout.DEFAULT_POLICY_PATH)
    return f"{exc.value.reason}|{exc.value}"


def _final_evaluation(tmp_path, monkeypatch):
    req = _final_request(tmp_path, ("x", "y"), start="2005-12-01")
    with pytest.raises(experiment_runner.RequestRefused) as exc:
        final_run(tmp_path, req, final_policy(tmp_path))
    return f"{exc.value.reason}|{exc.value}"


def _stock_basket_command(tmp_path, monkeypatch):
    result = CliRunner().invoke(cli, ["stock-basket", "--month", "2026-10", "--store-root", str(tmp_path / "empty")])
    return f"{result.exit_code}|{result.output}"


def _pinned_trend_backtest(tmp_path, monkeypatch):
    pin_setup(tmp_path, monkeypatch)
    with pytest.raises(holdout.HoldoutCrossingError) as exc:
        bt.run(START, END, ETFS, fetch_table=_raising_fetch, holdout_policy_path=_policy_file(tmp_path, WINDOW_POLICY))
    return str(exc.value)


SCENARIOS = {
    "trend-experiment": _trend_experiment,
    "basket-trial": _basket_trial,
    "final-evaluation": _final_evaluation,
    "stock-basket-command": _stock_basket_command,
    "pinned-trend-backtest": _pinned_trend_backtest,
}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_other_paths_still_refuse_reserved_windows(tmp_path, monkeypatch, scenario):
    text = SCENARIOS[scenario](tmp_path, monkeypatch)
    assert "holdout" in text or "overlaps reserved period" in text


def test_holdout_exempt_keyword_only_default_off():
    p = inspect.signature(smb.load_and_build).parameters["holdout_exempt"]
    assert p.kind is inspect.Parameter.KEYWORD_ONLY
    assert p.default is False
    assert "live_exempt" not in inspect.signature(basket_artifact.build_artifact).parameters


def test_only_artifact_writer_passes_holdout_exempt():
    files = sorted((ROOT / "ai_sema").rglob("*.py")) + sorted((ROOT / "telegram_bot").rglob("*.py"))
    found = set()
    for path in files:
        if "__pycache__" in path.parts or ".venv" in path.parts:
            continue
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(k.arg == "holdout_exempt" for k in node.keywords):
                found.add(path.relative_to(ROOT).as_posix())
    assert found == {"ai_sema/basket_artifact.py"}


def test_absent_month_end_data_writes_nothing_and_returns(tmp_path, monkeypatch, capsys):
    today = datetime.date(2007, 1, 15)
    root = tmp_path / "empty"
    reg = _registry(tmp_path)
    kept = tmp_path / "artifacts" / "a.json"
    kept.parent.mkdir(parents=True)
    kept.write_bytes(b"kept")

    code, out = _main(tmp_path, monkeypatch, today, registry_path=reg, root=root)
    assert code == 1
    assert out == kept
    assert kept.read_bytes() == b"kept"
    err = capsys.readouterr().err
    assert len(err.splitlines()) == 1
    assert err.startswith("basket-artifact: no-snapshot:")

    kept.unlink()
    code, _ = _main(tmp_path, monkeypatch, today, registry_path=reg, root=root)
    assert code == 1
    assert not kept.exists()


def test_default_build_makes_no_network_call(tmp_path, monkeypatch):
    def _refuse(*args, **kwargs):
        raise AssertionError("network call during the default build")

    monkeypatch.setattr(socket.socket, "connect", _refuse)
    code, _ = _main(tmp_path, monkeypatch, datetime.date(2006, 12, 31), registry_path=_registry(tmp_path))
    assert code == 0


def test_bot_reply_from_default_build_is_labelled(tmp_path, monkeypatch):
    today = datetime.date(2007, 1, 15)
    code, out = _main(tmp_path, monkeypatch, today, registry_path=_registry(tmp_path))
    assert code == 0
    text = basket_command.reply(path=out, today=today, ledger_path=str(tmp_path / "baskets.jsonl"))
    assert "EXPERIMENTAL" in text
    assert MONTH in text
    assert not text.startswith(basket_command.STALE_PREFIX)


def test_setting_names_are_gone():
    files = [
        path
        for folder in ("ai_sema", "telegram_bot", "scripts")
        for path in sorted((ROOT / folder).rglob("*.py"))
        if "__pycache__" not in path.parts
    ]
    files += [ROOT / name for name in (".env.example", "README.md")]
    files += sorted((ROOT / "docs").glob("*.md"))
    naming = []
    for path in files:
        text = path.read_text(encoding="utf-8")
        if any(name in text for name in REMOVED_SETTINGS):
            naming.append(path.relative_to(ROOT).as_posix())
    assert not naming, f"removed settings still named in: {naming}"
