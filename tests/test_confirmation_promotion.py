"""Confirmation promotion: on by default, budget of six, refusals before any write, block-read listing."""
from __future__ import annotations

import datetime
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import (
    confirmation_promotion,
    experiment_registry,
    experiment_runner,
    feature_panel,
    month_end_returns,
    multi_trial,
    score_evaluator,
    score_trainer,
    search_loop,
    snapshot_store,
)
from ai_sema.cli import cli
from ai_sema.confirmation_promotion import (
    BLOCK,
    HYPOTHESIS,
    READ_BLOCK_KEY,
    PromotionRefused,
)

FIXTURE = Path(__file__).parent / "fixtures" / "experiment_registry.jsonl"
TICKERS = [f"T{i:02d}" for i in range(10)]
REGS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)


@pytest.fixture(autouse=True)
def _hermetic(tmp_path, monkeypatch):
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(tmp_path / "default" / "experiments.jsonl"))
    monkeypatch.delenv(search_loop.SEARCH_ENV, raising=False)
    monkeypatch.delenv(score_trainer.SECOND_BLOCK_ENV, raising=False)
    monkeypatch.setattr(experiment_runner, "_git_commit", lambda: "abc123")


def _months(first: str, last: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def _features() -> pd.DataFrame:
    index = pd.MultiIndex.from_product([_months("2004-01", "2018-06"), TICKERS], names=list(feature_panel.INDEX_NAMES))
    values = np.random.default_rng(7).random((len(index), len(feature_panel.FEATURES)))
    return pd.DataFrame(values, index=index, columns=list(feature_panel.FEATURES), dtype="float64")


def _panel() -> pd.DataFrame:
    months = _months("2004-01", "2018-12")
    rets = 0.02 * np.random.default_rng(3).standard_normal((len(months), len(TICKERS)))
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in TICKERS])
    returns = pd.DataFrame(rets, index=months, columns=cols)
    delisted = pd.DataFrame(False, index=months, columns=cols)
    return pd.concat({"return": returns, "delisted": delisted}, axis=1)


def _config(reg: float) -> score_trainer.TrainingConfig:
    return score_trainer.training_config("ridge", features=("momentum",), regularisation=reg)


def _registry(tmp_path) -> experiment_registry.ExperimentRegistry:
    return experiment_registry.ExperimentRegistry(str(tmp_path / "reg" / "experiments.jsonl"))


def _promote(registry, reg, features=None, panel=None):
    return confirmation_promotion.promote(
        _features() if features is None else features,
        _panel() if panel is None else panel,
        registry,
        _config(reg),
        data_snapshot_id="features+returns",
        repository_commit="abc123",
    )


def _other(hypothesis: str, n: int) -> dict:
    return {
        "hypothesis_id": hypothesis,
        "config_digest": experiment_registry.canonical_digest({"n": n}),
        "data_snapshot_id": "snap",
        "repository_commit": "abc123",
        "metrics": {},
        "verdict": "rejected",
        "format_version": experiment_registry.FORMAT_VERSION,
    }


def _promotions(registry) -> list:
    return [r for r in registry.records() if r.hypothesis_id == HYPOTHESIS]


def test_command_promotes_with_no_setting(tmp_path):
    store = tmp_path / "store"
    store.mkdir()
    day = datetime.date(2026, 11, 1)
    snapshot_store.save_snapshot(_features(), source=feature_panel.SNAPSHOT_SOURCE, as_of=day, pulled_on=day, root=store)
    snapshot_store.save_snapshot(_panel(), source=month_end_returns.SNAPSHOT_SOURCE, as_of=day, pulled_on=day, root=store)
    path = tmp_path / "reg.jsonl"
    run = CliRunner().invoke(
        cli,
        ["confirmation-promote", "--family", "ridge", "--feature", "momentum", "--registry", str(path), "--store-root", str(store)],
    )
    assert run.exit_code == 0, run.output
    records = experiment_registry.ExperimentRegistry(str(path)).records()
    assert [r.hypothesis_id for r in records] == [HYPOTHESIS]
    assert records[0].repository_commit == "abc123"
    assert "promotion 1 of 6" in run.output
    assert f"read block {BLOCK}" in run.output


def test_seventh_refused_budget(tmp_path):
    registry = _registry(tmp_path)
    features, panel = _features(), _panel()
    for i, reg in enumerate(REGS, 1):
        assert _promote(registry, reg, features, panel).promotion == i
    with pytest.raises(PromotionRefused) as exc:
        _promote(registry, 0.5, features, panel)
    assert exc.value.reason == "budget-exhausted"
    assert "6" in exc.value.detail


def test_duplicate_refused(tmp_path):
    registry = _registry(tmp_path)
    _promote(registry, 1.0)
    with pytest.raises(PromotionRefused) as exc:
        _promote(registry, 1.0)
    assert exc.value.reason == "duplicate-config"


def test_refusals_write_nothing(tmp_path, monkeypatch):
    registry = _registry(tmp_path)
    features, panel = _features(), _panel()
    for reg in REGS:
        _promote(registry, reg, features, panel)

    def refuse(*args, **kwargs):
        raise AssertionError("build_scores must not be called")

    monkeypatch.setattr(score_trainer, "build_scores", refuse)
    folder = os.path.dirname(registry.path)
    for reg, reason in ((1.0, "duplicate-config"), (0.5, "budget-exhausted")):
        listing = sorted(os.listdir(folder))
        data = Path(registry.path).read_bytes()
        count = len(_promotions(registry))
        with pytest.raises(PromotionRefused) as exc:
            _promote(registry, reg, features, panel)
        assert exc.value.reason == reason
        assert sorted(os.listdir(folder)) == listing
        assert Path(registry.path).read_bytes() == data
        assert len(_promotions(registry)) == count


def test_refusal_on_fresh_registry_creates_no_file(tmp_path):
    with pytest.raises(PromotionRefused) as exc:
        confirmation_promotion.run_from_store(str(tmp_path / "reg" / "x.jsonl"), tmp_path / "empty", _config(1.0))
    assert exc.value.reason == "no-inputs"
    assert not (tmp_path / "reg").exists()


def test_bar_counts_basket_trials_plus_promotions(tmp_path):
    registry = _registry(tmp_path)
    registry.append(_other("stock-momentum-basket", 1))
    registry.append(_other(search_loop.SEARCH_HYPOTHESIS, 2))
    features, panel = _features(), _panel()
    for i, reg in enumerate(REGS):
        result = _promote(registry, reg, features, panel)
        k = 14 + i
        assert result.trial_count == k
        assert result.bar == multi_trial.bonferroni_bar(k)
    metrics = [r.metrics for r in _promotions(registry)]
    assert [m["trial_count"] for m in metrics] == list(range(14, 20))
    assert [m["bar"] for m in metrics] == [multi_trial.bonferroni_bar(k) for k in range(14, 20)]
    assert all(r.verdict in ("clears-bar", "below-bar") for r in _promotions(registry))


def test_formation_months_end_2017_11(tmp_path, monkeypatch):
    evaluated, trained = [], []
    real_evaluate, real_build = score_evaluator.evaluate, score_trainer.build_scores

    def spy_evaluate(scores, panel, **kwargs):
        evaluated.append(scores)
        return real_evaluate(scores, panel, **kwargs)

    def spy_build(features, panel, *args, **kwargs):
        trained.append((features, panel))
        return real_build(features, panel, *args, **kwargs)

    monkeypatch.setattr(score_evaluator, "evaluate", spy_evaluate)
    monkeypatch.setattr(score_trainer, "build_scores", spy_build)
    registry = _registry(tmp_path)
    result = _promote(registry, 1.0)
    months = set(evaluated[0].index.get_level_values(0))
    assert max(months) == "2017-11"
    assert min(months) == "2013-01"
    assert max(trained[0][0].index.get_level_values(0)) < "2017-12"
    assert max(trained[0][1].index) == "2017-12"
    assert result.months[0] == "2013-01" and result.months[-1] == "2017-11"
    assert registry.records()[0].metrics["formation_last"] == "2017-11"


def test_record_names_block_config_run(tmp_path):
    registry = _registry(tmp_path)
    result = _promote(registry, 1.0)
    (record,) = registry.records()
    assert record.metrics[READ_BLOCK_KEY] == "2013-01..2017-12"
    assert record.config_digest == confirmation_promotion.config_identity(_config(1.0))
    assert record.record_id == result.record_id
    run_id = record.metrics["run_id"]
    assert isinstance(run_id, str) and run_id
    assert run_id == result.run_id
    assert record.metrics["config"]["features"] == ["momentum"]


def test_block_reads_lists_reader_only(tmp_path):
    registry = _registry(tmp_path)
    other_id = registry.append(_other(search_loop.SEARCH_HYPOTHESIS, 1))
    result = _promote(registry, 1.0)
    lock = Path(registry.path + ".lock")
    if lock.exists():
        lock.unlink()
    data = Path(registry.path).read_bytes()
    reads = confirmation_promotion.block_reads(registry)
    assert [(r.record_id, r.read_block) for r in reads] == [(other_id, False), (result.record_id, True)]
    assert Path(registry.path).read_bytes() == data
    assert not lock.exists()
    run = CliRunner().invoke(cli, ["experiments", "block-reads", "--registry", registry.path])
    assert run.exit_code == 0, run.output
    lines = run.output.splitlines()
    assert any(result.record_id in line and "read 2013-01..2017-12" in line and "not-read" not in line for line in lines)
    assert any(other_id in line and "not-read" in line for line in lines)
    assert not lock.exists()


def test_block_reads_empty_registry(tmp_path):
    run = CliRunner().invoke(cli, ["experiments", "block-reads", "--registry", str(tmp_path / "none.jsonl")])
    assert run.exit_code == 0
    assert "no experiment records" in run.output


def test_old_format_registry_reads_unchanged(tmp_path):
    copy = tmp_path / "old.jsonl"
    shutil.copy(FIXTURE, copy)
    data = copy.read_bytes()
    registry = experiment_registry.ExperimentRegistry(str(copy))
    assert registry.records() == experiment_registry.ExperimentRegistry(str(FIXTURE)).records()
    reads = confirmation_promotion.block_reads(registry)
    assert len(reads) == 2
    assert all(r.read_block is False for r in reads)
    assert copy.read_bytes() == data


def test_search_loop_refusal_unchanged(tmp_path):
    _promote(_registry(tmp_path), 1.0)
    assert search_loop.SEALED_FIRST == "2013-01"
    assert search_loop.SEALED_LAST == "2017-12"
    for period in pd.period_range("2013-01", "2017-12", freq="M"):
        m = period.strftime("%Y-%m")
        for hypothesis in (search_loop.SEARCH_HYPOTHESIS, score_trainer.LEARNED_RANKER_HYPOTHESIS):
            for kwargs in ({"formation_months": [m]}, {"return_months": [m]}):
                with pytest.raises(search_loop.SearchWindowRefused) as exc:
                    search_loop.check_window(**kwargs, hypothesis=hypothesis)
                assert exc.value.reason == "window-crossing"


def test_refusal_reason_is_declared():
    with pytest.raises(ValueError):
        PromotionRefused("tired", "no")
