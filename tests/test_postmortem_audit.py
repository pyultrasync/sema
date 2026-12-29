"""Hermetic tests for the read-only post-mortem audit: the registration gate, the three measurements and no writes."""

import hashlib
import json
import re
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import basket_trial, holdout, month_end_returns, month_end_universe, postmortem_audit
from ai_sema.cli import cli
from ai_sema.experiment_registry import ExperimentRegistry, canonical_digest

MONTHS = ["2005-01", "2005-02", "2005-03", "2005-04"]
M1, M2, M3 = MONTHS[1:]
TICKERS = ("A", "B", "C", "D")
STOCK = month_end_returns.STOCK_ROLE
QUESTION = {"question": "how exposed was the run to revised tickers?"}
CONFIG = {"top_n": 2, "name_cap": 0.5, "sector_cap": 1.0, "cost_bps": 10, "delisting_haircut": -0.3}
UNIVERSE_NAME = f"{month_end_universe.SNAPSHOT_SOURCE}__2005-04-30__2026-01-01"
PANEL_NAME = f"{month_end_returns.SNAPSHOT_SOURCE}__2005-04-30__2026-01-01"
NAN = float("nan")
PREFIXES = (
    "postmortem-audit:",
    "months:",
    "revised-ticker exposure:",
    "delisting haircut, strategy:",
    "delisting haircut, benchmark:",
    "turnover (",
    "cost at ",
)
BANNED = ("verdict", "pass", "fail", "sharpe", "p&l", "pnl", "excess")


def _panel(returns=None, delisted=()):
    """Month-end return panel: every stock return 0.0 and not delisted unless stated."""
    data = {}
    for t in TICKERS:
        data[("return", STOCK, t)] = [(returns or {}).get((m, t), 0.0) for m in MONTHS]
        data[("delisted", STOCK, t)] = [(m, t) in delisted for m in MONTHS]
    for role, ticker in month_end_returns.PROXY_ROLES:
        data[("return", role, ticker)] = [0.01] * len(MONTHS)
    frame = pd.DataFrame(data, index=MONTHS)
    frame.columns = pd.MultiIndex.from_tuples(frame.columns)
    return frame


def _universe():
    return pd.DataFrame([{"month": m, "ticker": t, "sector": "Tech"} for m in MONTHS[:3] for t in TICKERS])


def _step(month, weights, turnover, names=TICKERS):
    return basket_trial.TrialMonth(
        month=month,
        formation=basket_trial._formation(month),
        weights=tuple(sorted(weights.items())),
        benchmark_names=tuple(names),
        gross_return=0.0,
        turnover=turnover,
        net_return=0.0,
        benchmark_return=0.0,
        proxy_returns=tuple((role, 0.0) for role, _ in month_end_returns.PROXY_ROLES),
    )


def _steps():
    """Recorded turnover is hand-worked against the previous month's targets: 0.8, 0.8 and 1.0."""
    return [_step(M1, {"A": 0.5, "B": 0.3}, 0.8), _step(M2, {"A": 0.5, "C": 0.5}, 0.8), _step(M3, {"A": 1.0}, 1.0)]


def _moved_panel():
    return _panel({(M1, "A"): 0.10, (M1, "B"): -0.50, (M2, "C"): 0.2}, delisted={(M2, "C")})


def _forbidden(*args, **kwargs):
    raise AssertionError("basket_trial.walk_forward must not be called")


def _setup(tmp_path, *, registered=QUESTION, start="2005-02-01", end="2005-04-30"):
    """Write every input file under tmp_path and return the CLI arguments."""
    snaps = tmp_path / "snaps"
    snaps.mkdir()
    _universe().to_pickle(snaps / f"{UNIVERSE_NAME}.pkl")
    _moved_panel().to_pickle(snaps / f"{PANEL_NAME}.pkl")
    request = {
        "kind": basket_trial.KIND, "universe_snapshot": UNIVERSE_NAME, "panel_snapshot": PANEL_NAME,
        "start": start, "end": end, "config": CONFIG, "trials": 1,
    }
    (tmp_path / "question.json").write_text(json.dumps(QUESTION), encoding="utf-8")
    (tmp_path / "request.json").write_text(json.dumps(request), encoding="utf-8")
    (tmp_path / "tickers.txt").write_text("B\n\n C \n", encoding="utf-8")
    (tmp_path / "policy.json").write_text(holdout.DEFAULT_POLICY_PATH.read_text(encoding="utf-8"), encoding="utf-8")
    if registered is not None:
        ExperimentRegistry(str(tmp_path / "reg.jsonl")).append({
            "hypothesis_id": postmortem_audit.QUESTION_HYPOTHESIS, "config_digest": canonical_digest(registered),
            "data_snapshot_id": "n/a", "repository_commit": "n/a", "metrics": {}, "verdict": "unreviewed", "format_version": 1,
        })
        (tmp_path / "reg.jsonl.lock").unlink()  # the test's own append made it; the audit must never make one
    return [
        "postmortem-audit",
        "--question", str(tmp_path / "question.json"),
        "--request", str(tmp_path / "request.json"),
        "--tickers", str(tmp_path / "tickers.txt"),
        "--store-root", str(snaps),
        "--registry", str(tmp_path / "reg.jsonl"),
        "--holdout-policy", str(tmp_path / "policy.json"),
    ]


def _refused(args, reason):
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 2, result.output
    assert result.exception is None or isinstance(result.exception, SystemExit)
    assert result.stdout == ""
    assert result.stderr.startswith(f"postmortem-audit: {reason}: ")
    assert len(result.stderr.splitlines()) == 1
    assert "Traceback" not in result.stderr


def _tree(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(root.rglob("*")) if p.is_file()
    }


def test_refuses_unregistered_and_computes_nothing(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_trial, "walk_forward", _forbidden)
    _refused(_setup(tmp_path, registered=None), "question-unregistered")


def test_refuses_hash_mismatch(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_trial, "walk_forward", _forbidden)
    _refused(_setup(tmp_path, registered={"question": "a different one"}), "question-hash-mismatch")


@pytest.mark.parametrize("text", ["not json", "[1, 2]"])
def test_refuses_unparseable_question(tmp_path, monkeypatch, text):
    monkeypatch.setattr(basket_trial, "walk_forward", _forbidden)
    args = _setup(tmp_path)
    (tmp_path / "question.json").write_text(text, encoding="utf-8")
    _refused(args, "question-unparseable")


def test_refuses_unreadable_registry(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_trial, "walk_forward", _forbidden)
    args = _setup(tmp_path, registered=None)
    (tmp_path / "reg.jsonl").write_text("{not json\n", encoding="utf-8")
    _refused(args, "registry-unreadable")


def test_refuses_holdout_window_without_final(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_trial, "walk_forward", _forbidden)
    _refused(_setup(tmp_path, start="2018-01-01", end="2018-03-31"), "holdout-crossing")


def test_exposure_hand_worked():
    steps = [_step(M1, {"A": 0.5, "B": 0.3}, 0.8), _step(M2, {"A": 0.5, "C": 0.5}, 0.8)]
    revised, positions, share = postmortem_audit.exposure(steps, frozenset({"B", "C"}))
    assert (revised, positions) == (2, 4)
    assert share == pytest.approx(100 * 0.8 / 1.8)
    assert postmortem_audit.exposure(steps, frozenset({"b", "AB"})) == (0, 4, 0.0)  # exact strings only


def test_haircut_counts_hand_worked():
    panel = _panel({(M1, "A"): 0.05, (M1, "B"): NAN, (M1, "C"): NAN}, delisted={(M1, "A"), (M1, "B")})
    cases = [postmortem_audit.haircut_case(panel, M1, t) for t in TICKERS]
    assert cases == ["replaced-observed", "no-observed-return", "no-observed-return", None]
    for t, case in zip(TICKERS, cases):  # the split covers exactly the months _holding_return haircuts
        assert (basket_trial._holding_return(panel, M1, t, -0.3) == -0.3) == (case is not None)
    steps = [_step(M1, {"A": 0.5, "B": 0.5}, 1.0), _step(M2, {"C": 0.5, "D": 0.5}, 2.0, names=("A", "C"))]
    assert postmortem_audit.haircut_counts(steps, panel) == {
        "strategy": {"positions": 4, "replaced-observed": 1, "no-observed-return": 1},
        "benchmark": {"positions": 6, "replaced-observed": 1, "no-observed-return": 2},
    }


def test_drift_hand_worked():
    panel, steps = _moved_panel(), _steps()
    first = postmortem_audit.drifted_weights({"A": 0.5, "B": 0.3}, panel, M1, -0.3, 1.0)
    assert first == pytest.approx({"A": 0.55 / 0.9, "B": 0.15 / 0.9})
    second = postmortem_audit.drifted_weights({"A": 0.5, "C": 0.5}, panel, M2, -0.3, 1.0)
    assert second == pytest.approx({"A": 0.5 / 0.85, "C": 0.35 / 0.85})  # C takes the haircut, not its observed 0.2
    drifted = postmortem_audit.drift_turnover(steps, panel, -0.3, 1.0)
    assert drifted == pytest.approx([0.8, 0.777778, 0.823529], abs=1e-6)
    assert drifted[0] == steps[0].turnover
    assert [s.turnover for s in steps] == [0.8, 0.8, 1.0]
    lines = postmortem_audit.render(3, (0, 0, 0.0), postmortem_audit.haircut_counts(steps, panel), [0.8, 0.8, 1.0], drifted, 10)
    cost = [float(x) for x in re.findall(r"mean (\d+\.\d+)%", lines[6])]
    assert cost == pytest.approx([100 * sum(v) / 3 * 0.001 for v in ([0.8, 0.8, 1.0], drifted)], abs=5e-5)
    assert postmortem_audit.drifted_weights({"A": 1.0}, _panel({(M1, "A"): -1.0}), M1, -0.3, 1.0) == {}


def test_zero_movement_drift_equals_recorded():
    steps = _steps()
    assert postmortem_audit.drift_turnover(steps, _panel(), -0.3, 1.0) == [s.turnover for s in steps]


def test_files_byte_identical_success_and_refusal(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_trial, "walk_forward", lambda *args: _steps())
    args = _setup(tmp_path)
    before = _tree(tmp_path)
    result = CliRunner().invoke(cli, args)
    assert result.exit_code == 0, result.output
    assert _tree(tmp_path) == before
    (tmp_path / "question.json").write_text(json.dumps({"question": "changed after registration"}), encoding="utf-8")
    before = _tree(tmp_path)
    _refused(args, "question-hash-mismatch")
    assert _tree(tmp_path) == before
    assert not any(name.endswith(".lock") for name in before)


def test_output_shape(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_trial, "walk_forward", lambda *args: _steps())
    result = CliRunner().invoke(cli, _setup(tmp_path))
    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    assert len(lines) == len(PREFIXES)
    assert all(line.startswith(prefix) for line, prefix in zip(lines, PREFIXES))
    assert not any(word in result.stdout.lower() for word in BANNED)
    assert all(number.endswith("%") for number in re.findall(r"\d+\.\d+%?", result.stdout))
    assert lines[1] == "months: 3"
    assert lines[2] == "revised-ticker exposure: position-periods 2/5 (40.00%); weight share 28.57%"
    assert lines[3].endswith("return 1/5 (20.00%); no observed return 0/5 (0.00%)")
    assert lines[4].endswith("return 1/12 (8.33%); no observed return 0/12 (0.00%)")
    assert lines[5].endswith("as recorded mean 86.67% per month; drifted mean 80.04% per month")
    assert lines[6] == "cost at 10 bps of turnover: as recorded mean 0.0867% per month; drifted mean 0.0800% per month"
