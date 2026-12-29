"""UNGATED ols_alpha: closed-form OLS intercept of basket_net on the costed benchmark, its CLI lines and verdict."""
from __future__ import annotations

import math
import re

import numpy as np
import pandas as pd
import pytest

from ai_sema import multi_trial, score_evaluator, score_trainer
from ai_sema.commands import evaluate_trials
from tests.test_evaluate_trials_command import (
    PANEL_MONTHS,
    TRAINER_MONTHS,
    _assert_one_refusal,
    _frame,
    _inputs,
    _lines,
    _run,
)

ENV = score_evaluator.COSTED_BENCHMARK_ENV
TOP_N = "5"


def _evaluation(paths: dict[str, str], spec: str) -> score_evaluator.TrialEvaluation:
    """The evaluator's figures for one single-trial run, read exactly as the command reads them."""
    panel = pd.read_pickle(paths["returns"]).loc[[m for m in PANEL_MONTHS if m <= "2017-12"]]
    if spec == "feature:momentum":
        scores = pd.read_pickle(paths["features"])["momentum"]
    else:
        scores = pd.read_pickle(paths["trainer"])[spec.rpartition(":")[2]]
    return score_evaluator.evaluate(scores, panel, top_n=int(TOP_N))


def _single(paths: dict[str, str], spec: str, *extra: str):
    return _run(["--trial", spec, "--returns", paths["returns"], "--features", paths["features"], "--top-n", TOP_N, *extra])


def _ungated(output: str) -> list[str]:
    return [line for line in _lines(output) if " ungated " in line]


def _t_line(output: str, spec: str) -> str:
    (line,) = [line for line in _ungated(output) if line.startswith(f"trial {spec}: ungated ols_alpha_t=")]
    return line


def test_fixture_alpha_and_t():
    alpha, t, reason = score_evaluator.ungated_alpha(
        pd.Series([0.03, 0.01, 0.04, 0.00]), pd.Series([0.02, 0.00, 0.03, 0.01])
    )
    assert reason is None
    assert alpha == pytest.approx(0.002, abs=1e-12)
    assert t == pytest.approx(0.002 / math.sqrt(0.000098), abs=1e-12)
    assert round(t, 4) == 0.2020


@pytest.mark.parametrize("n", [1, 2])
def test_insufficient_too_few_months(n):
    alpha, t, reason = score_evaluator.ungated_alpha(
        pd.Series([0.03, 0.01][:n]), pd.Series([0.02, 0.00][:n])
    )
    assert (alpha, t) == (None, None)
    assert "too few months" in reason


def test_insufficient_zero_benchmark_variance():
    alpha, t, reason = score_evaluator.ungated_alpha(pd.Series([0.03, 0.01, 0.04, 0.00]), pd.Series([0.01] * 4))
    assert (alpha, t, reason) == (None, None, "zero benchmark variance")


def test_insufficient_zero_residual_variance():
    """An exact line y = 0.001 + 1.5x leaves residual variance at or below UNGATED_TOLERANCE = 1e-18, so it is zero."""
    assert score_evaluator.UNGATED_TOLERANCE == 1e-18
    x = np.array([0.02, 0.00, 0.03, 0.01])
    alpha, t, reason = score_evaluator.ungated_alpha(pd.Series(0.001 + 1.5 * x), pd.Series(x))
    assert (alpha, t, reason) == (None, None, "zero residual variance")


def test_cli_insufficient_data_lines(tmp_path):
    paths = _inputs(tmp_path, trainer=_frame(TRAINER_MONTHS[:2], score_trainer.FAMILIES, seed=8))
    spec = f"{paths['trainer']}:ridge"
    run = _single(paths, spec, "--trial-count", "3")
    assert run.exit_code == 0, run.output
    lines = _ungated(run.output)
    assert len(lines) == 2
    for line in lines:
        assert "insufficient data (too few months" in line
        assert "below" not in line and "clears" not in line
        assert re.search(r"ols_alpha(_t)?=-?\d", line) is None


@pytest.mark.parametrize(
    ("which", "k", "word"),
    [("feature:momentum", 1, "clears"), ("ridge", 1000, "below")],
    ids=["test_verdict_clears", "test_verdict_below"],
)
def test_verdict(tmp_path, which, k, word):
    paths = _inputs(tmp_path)
    spec = which if which.startswith("feature:") else f"{paths['trainer']}:{which}"
    run = _single(paths, spec, f"--trial-count={k}")
    assert run.exit_code == 0, run.output
    e = _evaluation(paths, spec)
    alpha, t, reason = score_evaluator.ungated_alpha(e.basket_net, e.costed_benchmark)
    assert reason is None
    bar = multi_trial.bonferroni_bar(k)
    computed = "clears" if t >= bar else "below"
    assert computed == word
    assert _t_line(run.output, spec) == (
        f"trial {spec}: ungated ols_alpha_t={t:.2f} {word} the multiple-trial bar {bar:.2f} "
        f"at trial count {k} {evaluate_trials.UNGATED_LABEL}"
    )
    assert f"trial {spec}: ungated ols_alpha={alpha:.4f} {evaluate_trials.UNGATED_LABEL}" in _ungated(run.output)


def test_no_verdict_without_count(tmp_path):
    paths = _inputs(tmp_path)
    spec = f"{paths['trainer']}:ridge"
    run = _single(paths, spec)
    assert run.exit_code == 0, run.output
    e = _evaluation(paths, spec)
    _, t, _ = score_evaluator.ungated_alpha(e.basket_net, e.costed_benchmark)
    line = _t_line(run.output, spec)
    assert line == f"trial {spec}: ungated ols_alpha_t={t:.2f} {evaluate_trials.UNGATED_LABEL}"
    assert "below" not in line and "clears" not in line and "multiple-trial bar" not in line


@pytest.mark.parametrize("value", ["0", "-1"])
def test_trial_count_below_one_refused(tmp_path, value):
    paths = _inputs(tmp_path)
    run = _single(paths, f"{paths['trainer']}:ridge", f"--trial-count={value}")
    _assert_one_refusal(run, "--trial-count")
    assert "trial " not in run.output


def _two_trials(paths: dict[str, str], *extra: str):
    return _run([
        "--trial", "feature:momentum", "--trial", f"{paths['trainer']}:ridge", "--returns", paths["returns"],
        "--features", paths["features"], "--top-n", TOP_N, "--blocks", "4", *extra,
    ])


def test_ungated_lines_identical_costed_on_off(tmp_path, monkeypatch):
    paths = _inputs(tmp_path)
    monkeypatch.setenv(ENV, "0")
    off = _two_trials(paths)
    monkeypatch.delenv(ENV, raising=False)
    on = _two_trials(paths)
    assert off.exit_code == 0 and on.exit_code == 0
    assert len(_ungated(on.output)) == 4
    assert _ungated(off.output) == _ungated(on.output)


def test_costed_net_excess_identity(tmp_path, monkeypatch):
    monkeypatch.delenv(ENV, raising=False)
    paths = _inputs(tmp_path)
    e = _evaluation(paths, f"{paths['trainer']}:ridge")
    pd.testing.assert_series_equal(e.basket_net - e.costed_benchmark, e.net_excess, check_names=False, atol=1e-15)


@pytest.mark.parametrize("env", ["0", None])
def test_existing_lines_unchanged(tmp_path, monkeypatch, env):
    if env is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, env)
    paths = _inputs(tmp_path)
    plain, counted = _two_trials(paths), _two_trials(paths, "--trial-count=5")
    assert plain.exit_code == 0 and counted.exit_code == 0
    for run in (plain, counted):
        ungated = _ungated(run.output)
        assert len(ungated) == 2 * 2
        assert all("bonferroni_bar" not in line for line in ungated)
    rest = [[line for line in _lines(run.output) if " ungated " not in line] for run in (plain, counted)]
    assert rest[0] == rest[1]
    assert rest[0] == [line for line in _lines(plain.output) if line not in _ungated(plain.output)]
