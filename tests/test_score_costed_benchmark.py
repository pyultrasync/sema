"""Costed benchmark setting: on by default (unset/blank), explicit off reproduces the pre-change figures (regression lock)."""
from __future__ import annotations

import dataclasses
import statistics

import numpy as np
import pandas as pd
import pytest

from ai_sema import experiment_registry, feature_panel, score_evaluator, score_trainer, search_loop
from tests.test_evaluate_trials_command import _inputs, _run
from tests.test_score_evaluator import DELISTED, EXACT, MONTHS, RETURNS, SCORES, _panel, _scores

ENV = score_evaluator.COSTED_BENCHMARK_ENV
LABEL = score_evaluator.COSTED_BENCHMARK_LABEL
OFF_METRIC_KEYS = {
    "rank_ic_mean",
    "rank_ic_t",
    "gap",
    "standard_error",
    "null_threshold",
    "pbo",
    "shuffled_champion_t",
    "decision",
    "outcome",
    "outcome_reason",
}


def _set(monkeypatch, value: str | None) -> None:
    if value is None:
        monkeypatch.delenv(ENV, raising=False)
    else:
        monkeypatch.setenv(ENV, value)


def _evaluate(scores=SCORES):
    return score_evaluator.evaluate(_scores(scores), _panel(RETURNS, DELISTED), top_n=2, cost_bps=20)


def _assert_same(left, right) -> None:
    for field in dataclasses.fields(score_evaluator.TrialEvaluation):
        a, b = getattr(left, field.name), getattr(right, field.name)
        if isinstance(a, pd.Series):
            pd.testing.assert_series_equal(a, b)
        elif isinstance(a, float) and np.isnan(a):
            assert np.isnan(b), field.name
        else:
            assert a == b, field.name


def test_on_by_default_explicit_off_unchanged(monkeypatch):
    _set(monkeypatch, "0")
    off = _evaluate()
    assert list(off.net_excess.index) == MONTHS
    assert list(off.net_excess) == pytest.approx([0.0155, 0.075, -0.082], abs=EXACT)
    assert off.net_excess_mean == pytest.approx(0.0028333333333333314, abs=EXACT)
    assert off.net_excess_basis is None
    for value in ("off", "false", "no"):
        _set(monkeypatch, value)
        _assert_same(_evaluate(), off)
    _set(monkeypatch, "1")
    on = _evaluate()
    assert on.net_excess_basis == LABEL
    for value in (None, "", "  "):
        _set(monkeypatch, value)
        _assert_same(_evaluate(), on)


def test_on_hand_computed(monkeypatch):
    _set(monkeypatch, "0")
    off = _evaluate()
    _set(monkeypatch, None)
    on = _evaluate()
    # Benchmark turnover [1.0, 0.0, 0.0] at 20 bps: cost 0.002 in the first month only.
    expected = [0.0155 + 0.002, 0.075, -0.082]
    assert list(on.net_excess.index) == MONTHS
    assert list(on.net_excess) == pytest.approx(expected, abs=EXACT)
    assert on.net_excess_mean == pytest.approx(statistics.fmean(expected), abs=EXACT)
    pd.testing.assert_series_equal(on.gross_excess, off.gross_excess)
    pd.testing.assert_series_equal(on.turnover, off.turnover)
    pd.testing.assert_series_equal(on.rank_correlation, off.rank_correlation)
    assert on.sub_period_means == off.sub_period_means
    assert on.net_excess_basis == LABEL


def test_on_membership_change(monkeypatch):
    scores = {m: list(v) for m, v in SCORES.items()}
    scores["2005-02"][3] = np.nan  # D drops out: 4 names, then 3, then 4.
    _set(monkeypatch, "0")
    off = _evaluate(scores)
    _set(monkeypatch, None)
    on = _evaluate(scores)
    # Benchmark turnover [1.0, 0.5, 0.5]: |1/3 - 1/4| * 3 + 1/4 = 0.5 each way.
    assert list((off.net_excess - on.net_excess)) == pytest.approx([-0.002, -0.001, -0.001], abs=EXACT)


def test_invalid_value_refused(monkeypatch):
    _set(monkeypatch, "maybe")
    with pytest.raises(score_evaluator.EvaluationRefused) as exc:
        _evaluate()
    assert exc.value.reason == "setting-invalid"


def _search_metrics(tmp_path, name: str) -> list[dict]:
    index = pd.MultiIndex.from_product([MONTHS, ["A", "B", "C", "D"]], names=list(feature_panel.INDEX_NAMES))
    values = np.random.default_rng(7).random((len(index), len(feature_panel.FEATURES)))
    features = pd.DataFrame(values, index=index, columns=list(feature_panel.FEATURES), dtype="float64")
    registry = experiment_registry.ExperimentRegistry(str(tmp_path / name / "trials.jsonl"))
    candidates = [
        score_trainer.training_config("ridge", features=("momentum",)),
        score_trainer.training_config("ridge", features=("reversal",)),
    ]
    search_loop.run_search(
        features,
        _panel(RETURNS, DELISTED),
        registry,
        candidates,
        data_snapshot_id="features+returns",
        repository_commit="abc123",
    )
    return [dict(r.metrics) for r in registry.records()]


def test_registry_off_unchanged_on_labelled(tmp_path, monkeypatch):
    monkeypatch.setenv(search_loop.SEARCH_ENV, "1")
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(tmp_path / "default" / "experiments.jsonl"))
    monkeypatch.setattr(search_loop, "_family_scores", lambda *args, **kwargs: _scores(SCORES))
    monkeypatch.setattr(search_loop, "NULL_DRAWS", 5)
    _set(monkeypatch, "0")
    off = _search_metrics(tmp_path, "off")
    assert off
    assert all(set(m) == OFF_METRIC_KEYS for m in off)
    _set(monkeypatch, None)
    unset = _search_metrics(tmp_path, "unset")
    _set(monkeypatch, "1")
    on = _search_metrics(tmp_path, "on")
    assert unset == on == [{**m, "pbo_benchmark": LABEL} for m in off]


def test_cli_labels_and_off_identity(tmp_path, monkeypatch):
    paths = _inputs(tmp_path)
    args = [
        "--trial", f"feature:{feature_panel.FEATURES[0]}",
        "--trial", f"feature:{feature_panel.FEATURES[1]}",
        "--returns", paths["returns"], "--features", paths["features"], "--top-n", "5", "--blocks", "4",
    ]
    _set(monkeypatch, "0")
    off = _run(args)
    assert off.exit_code == 0, off.output
    assert LABEL not in off.output
    _set(monkeypatch, None)
    unset = _run(args)
    assert unset.exit_code == 0, unset.output
    _set(monkeypatch, "1")
    on = _run(args)
    assert on.exit_code == 0, on.output
    assert unset.output == on.output
    lines = unset.output.splitlines()
    net = [line for line in lines if "net_excess_mean=" in line]
    dsr = [line for line in lines if "deflated_sharpe=" in line]
    pbo = [line for line in lines if line.startswith("pbo:")]
    assert len(net) == 2 and len(dsr) == 2 and len(pbo) == 1
    suffix = f" [{LABEL}]"
    assert all(f"{suffix} mean_turnover=" in line for line in net)
    assert all(line.endswith(suffix) for line in dsr)
    assert suffix in pbo[0]
    unset_lines = unset.output.splitlines()
    off_lines = off.output.splitlines()
    assert len(unset_lines) == len(off_lines)
    for u, o in zip(unset_lines, off_lines):
        if "net_excess_mean=" in u:
            assert u.split(" net_excess_mean=")[0] == o.split(" net_excess_mean=")[0]
            assert u.split(" mean_turnover=")[1] == o.split(" mean_turnover=")[1]
        elif "deflated_sharpe=" in u or u.startswith("pbo:"):
            continue  # built from net excess
        else:
            assert u == o
