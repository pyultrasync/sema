"""Search loop: inert when off, fixed window, promotion and stop rules, one registry record per trial."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import (
    experiment_registry,
    feature_panel,
    month_end_returns,
    score_trainer,
    search_loop,
)
from ai_sema.cli import cli
from ai_sema.search_loop import Outcome, SearchStep

TICKERS = [f"T{i:02d}" for i in range(30)]
FEATURE_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2004-01", "2012-11", freq="M")]
PANEL_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2004-01", "2012-12", freq="M")]
NOISE_SEED = 56  # seeded noise panel whose three single-feature trials pause with PBO well under the limit
PLANTED_SEED = 11
SINGLE_FEATURES = ("momentum", "reversal", "volatility")


@pytest.fixture(autouse=True)
def _default_registry(tmp_path, monkeypatch):
    path = tmp_path / "default" / "experiments.jsonl"
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(path))
    return path


def _on(monkeypatch) -> None:
    monkeypatch.setenv(search_loop.SEARCH_ENV, "1")


def _months(first: str, last: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def _features(months=FEATURE_MONTHS, seed: int = 7) -> pd.DataFrame:
    index = pd.MultiIndex.from_product([months, TICKERS], names=list(feature_panel.INDEX_NAMES))
    values = np.random.default_rng(seed).random((len(index), len(feature_panel.FEATURES)))
    return pd.DataFrame(values, index=index, columns=list(feature_panel.FEATURES), dtype="float64")


def _panel(features: pd.DataFrame, *, planted: bool, seed: int, months=PANEL_MONTHS) -> pd.DataFrame:
    """Planted: return of m+1 is standardised momentum at m plus small noise. Noise: independent of features."""
    noise = np.random.default_rng(seed).standard_normal((len(months), len(TICKERS)))
    if planted:
        momentum = features["momentum"].unstack("ticker").reindex(columns=TICKERS)
        momentum.index = [score_trainer._realised(m) for m in momentum.index]
        signal = (momentum.reindex(months).fillna(0.5).to_numpy() - 0.5) / 0.29
        rets = 0.02 * (signal + 0.3 * noise)
    else:
        rets = 0.02 * noise
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in TICKERS])
    returns = pd.DataFrame(rets, index=months, columns=cols)
    delisted = pd.DataFrame(False, index=months, columns=cols)
    return pd.concat({"return": returns, "delisted": delisted}, axis=1)


def _candidates(names=SINGLE_FEATURES):
    return [score_trainer.training_config("ridge", features=(n,)) for n in names]


def _registry(tmp_path) -> experiment_registry.ExperimentRegistry:
    return experiment_registry.ExperimentRegistry(str(tmp_path / "search" / "trials.jsonl"))


def _search(features, panel, registry, candidates):
    return search_loop.run_search(
        features, panel, registry, candidates, data_snapshot_id="features+returns", repository_commit="abc123"
    )


def _forbid_training(monkeypatch) -> None:
    def refuse(*args, **kwargs):
        raise AssertionError("build_scores must not be called")

    monkeypatch.setattr(score_trainer, "build_scores", refuse)


def _ic(values: dict[str, float]) -> pd.Series:
    return pd.Series(values, dtype="float64")


def _all_months_ic(value: float, jitter: float = 0.01) -> pd.Series:
    months = _months("2005-01", "2012-11")
    return pd.Series([value + (jitter if i % 2 else -jitter) for i in range(len(months))], index=months, dtype="float64")


NULL = np.linspace(-0.02, 0.02, 200)


def _step(**overrides) -> SearchStep:
    base = dict(
        trial=1,
        family="ridge",
        promoted=False,
        reason=search_loop.GAP_REASON,
        champion_changed=False,
        champion_above_null=True,
        pbo=None,
        shuffled_champion_t=None,
    )
    return SearchStep(**{**base, **overrides})


def test_promotes_when_all_conditions_hold():
    decision = search_loop.decide_promotion(None, _all_months_ic(0.10), NULL)
    assert decision.promoted is True
    assert decision.reason == search_loop.PROMOTED
    assert decision.gap > decision.standard_error
    assert decision.null_threshold == pytest.approx(float(np.percentile(NULL, 95)))


def test_rejects_gap_not_above_one_se():
    champion = _all_months_ic(0.10)
    decision = search_loop.decide_promotion(champion, champion + 0.0, NULL)
    assert decision.promoted is False
    assert decision.reason == search_loop.GAP_REASON


@pytest.mark.parametrize("period", ["2004-06", "2007-09", "2010-12"])
def test_rejects_stress_month_not_positive(period):
    first, last = search_loop.STRESS_PERIODS[period]
    ic = _all_months_ic(0.10)
    inside = [m for m in ic.index if first <= m <= last]
    ic.loc[inside] = -0.05
    decision = search_loop.decide_promotion(None, ic, np.full(200, -1.0))
    assert decision.promoted is False
    assert decision.reason == search_loop.STRESS_REASON


def test_rejects_below_null_95th():
    decision = search_loop.decide_promotion(None, _all_months_ic(0.10), np.full(200, 0.10))
    assert decision.promoted is False
    assert decision.reason == search_loop.NULL_REASON


def test_window_refused_by_default(monkeypatch):
    monkeypatch.delenv(score_trainer.SECOND_BLOCK_ENV, raising=False)
    with pytest.raises(search_loop.SearchWindowRefused) as exc:
        search_loop.check_window(return_months=["2013-01"])
    assert exc.value.reason == "window-crossing"
    search_loop.check_window(formation_months=["2004-01", "2012-11"], return_months=["2003-12", "2012-12"])
    for month in ("2003-12", "2012-12"):
        with pytest.raises(search_loop.SearchWindowRefused):
            search_loop.check_window(formation_months=[month])
    assert search_loop.search_window(score_trainer.LEARNED_RANKER_HYPOTHESIS) == search_loop.FIRST_BLOCK
    for hypothesis in (search_loop.SEARCH_HYPOTHESIS, score_trainer.LEARNED_RANKER_HYPOTHESIS):
        for month in ("2013-01", "2017-12", "2018-01", "2026-10", "2026-11"):
            with pytest.raises(search_loop.SearchWindowRefused) as exc:
                search_loop.check_window(formation_months=[month], hypothesis=hypothesis)
            assert exc.value.reason == "window-crossing"


def test_window_inputs_slices(monkeypatch):
    monkeypatch.delenv(score_trainer.SECOND_BLOCK_ENV, raising=False)
    features = _features(_months("2002-01", "2013-06"))
    panel = _panel(features, planted=False, seed=1, months=_months("2002-01", "2014-06"))
    sliced_features, sliced_panel = search_loop.window_inputs(features, panel)
    months = sorted(set(sliced_features.index.get_level_values(0)))
    assert months[0] == "2004-01" and months[-1] == "2012-11"
    assert max(sliced_panel.index) == "2012-12"
    search_loop.check_window(months, list(sliced_panel.index))


def test_family_limit_stops_at_50_not_49():
    head = [_step(champion_changed=True)]
    assert search_loop.next_step(head + [_step()] * 49) == Outcome("continue", "none")
    assert search_loop.next_step(head + [_step()] * 50) == Outcome("stop", "family-trial-limit")
    other = [_step(family="boosted_tree", champion_changed=True)]
    assert search_loop.next_step(head + [_step()] * 49 + other) == Outcome("continue", "none")


def test_pbo_stops_above_half_not_at_half():
    assert search_loop.next_step([_step(pbo=0.5)]) == Outcome("continue", "none")
    assert search_loop.next_step([_step(pbo=0.51)]) == Outcome("stop", "pbo-above-limit")


def test_shuffled_champion_t_above_2_stops():
    assert search_loop.next_step([_step(shuffled_champion_t=2.0)]) == Outcome("continue", "none")
    assert search_loop.next_step([_step(shuffled_champion_t=2.01)]) == Outcome(
        "stop", "shuffled-champion-t-above-limit"
    )


def test_pause_after_three_and_reset():
    off = _step(champion_above_null=False)
    on = _step(champion_above_null=True)
    assert search_loop.next_step([off, off]) == Outcome("continue", "none")
    assert search_loop.next_step([off, off, off]) == Outcome("pause", "no-champion-above-null")
    assert search_loop.next_step([off, off, on, off, off]) == Outcome("continue", "none")


def test_outcome_refuses_undeclared_values():
    with pytest.raises(ValueError):
        Outcome("halt", "none")
    with pytest.raises(ValueError):
        Outcome("stop", "bored")
    with pytest.raises(ValueError):
        search_loop.SearchRefused("tired", "no")


def test_off_by_default_loop_inert(tmp_path, monkeypatch):
    monkeypatch.delenv(search_loop.SEARCH_ENV, raising=False)
    assert search_loop.search_enabled() is False
    _forbid_training(monkeypatch)
    registry = _registry(tmp_path)
    features = _features()
    with pytest.raises(search_loop.SearchRefused) as exc:
        _search(features, _panel(features, planted=False, seed=NOISE_SEED), registry, _candidates())
    assert exc.value.reason == "search-off"
    assert not (tmp_path / "search" / "trials.jsonl").exists()


def test_noise_only_pauses_champion_unchanged(tmp_path, monkeypatch):
    _on(monkeypatch)
    features = _features()
    result = _search(features, _panel(features, planted=False, seed=NOISE_SEED), _registry(tmp_path), _candidates())
    assert result.champion is None
    assert result.outcome == Outcome("pause", "no-champion-above-null")
    assert len(result.steps) == search_loop.PAUSE_AFTER
    assert not any(step.promoted for step in result.steps)


def test_planted_signal_promoted(tmp_path, monkeypatch):
    _on(monkeypatch)
    features = _features()
    candidates = _candidates(("momentum", "reversal"))
    result = _search(features, _panel(features, planted=True, seed=PLANTED_SEED), _registry(tmp_path), candidates)
    assert result.champion == candidates[0]
    assert result.steps[0].promoted
    assert result.steps[0].champion_above_null


def test_one_record_per_trial(tmp_path, monkeypatch):
    _on(monkeypatch)
    features = _features()
    registry = _registry(tmp_path)
    result = _search(features, _panel(features, planted=False, seed=NOISE_SEED), registry, _candidates())
    records = registry.records()
    assert len(records) == len(result.steps)
    with open(registry.path, encoding="utf-8") as handle:
        assert sum(1 for line in handle if line.strip()) == len(result.steps)
    assert {r.hypothesis_id for r in records} == {search_loop.SEARCH_HYPOTHESIS}
    assert [r.metrics["decision"] for r in records] == [s.reason for s in result.steps]
    assert records[0].metrics["pbo"] is None
    assert records[-1].metrics["outcome"] == "pause"


def test_refuses_default_registry(tmp_path, monkeypatch, _default_registry):
    _on(monkeypatch)
    _forbid_training(monkeypatch)
    features = _features()
    with pytest.raises(search_loop.SearchRefused) as exc:
        _search(
            features,
            _panel(features, planted=False, seed=NOISE_SEED),
            experiment_registry.ExperimentRegistry(),
            _candidates(),
        )
    assert exc.value.reason == "default-registry"
    assert not _default_registry.exists()


def test_never_reads_after_2012_12(tmp_path, monkeypatch):
    monkeypatch.delenv(score_trainer.SECOND_BLOCK_ENV, raising=False)
    _on(monkeypatch)
    features = _features()
    panel = _panel(features, planted=False, seed=NOISE_SEED)
    result = _search(features, panel, _registry(tmp_path), _candidates(("momentum",)))
    assert len(result.steps) == 1
    crossing = _panel(features, planted=False, seed=NOISE_SEED, months=_months("2004-01", "2013-01"))
    _forbid_training(monkeypatch)
    other = experiment_registry.ExperimentRegistry(str(tmp_path / "other.jsonl"))
    with pytest.raises(search_loop.SearchWindowRefused):
        _search(features, crossing, other, _candidates(("momentum",)))
    assert not (tmp_path / "other.jsonl").exists()


def test_shuffled_null_deterministic():
    features = _features()
    panel = _panel(features, planted=True, seed=PLANTED_SEED)
    scores = features["momentum"].loc[lambda s: s.index.get_level_values(0) >= "2005-01"]
    first = search_loop.shuffled_null(scores, panel, search_loop.NULL_DRAWS, np.random.default_rng(3))
    second = search_loop.shuffled_null(scores, panel, search_loop.NULL_DRAWS, np.random.default_rng(3))
    assert len(first) == search_loop.NULL_DRAWS
    np.testing.assert_array_equal(first, second)
    assert np.percentile(first, 95) < 0.1


def test_shuffled_panel_permutes_return_and_delisted_together():
    features = _features()
    panel = _panel(features, planted=False, seed=1)
    panel.loc["2005-03", ("delisted", month_end_returns.STOCK_ROLE, "T04")] = True
    shuffled = search_loop._shuffled_panel(panel, np.random.default_rng(0))
    row = shuffled.loc["2005-03"]
    moved = row["delisted"][month_end_returns.STOCK_ROLE]
    target = moved[moved.astype(bool)].index
    assert len(target) == 1
    assert row["return"][month_end_returns.STOCK_ROLE][target[0]] == panel.loc[
        "2005-03", ("return", month_end_returns.STOCK_ROLE, "T04")
    ]
    assert sorted(shuffled["return"].loc["2005-03"]) == sorted(panel["return"].loc["2005-03"])


def test_candidate_grid_uses_existing_families():
    configs = search_loop.candidate_grid(score_trainer.FAMILIES, 3)
    assert len(configs) == 3 * len(score_trainer.FAMILIES)
    assert all(config.family in score_trainer.FAMILIES for config in configs)
    ridge = [config for config in configs if config.family == "ridge"]
    assert all(config.seed is None for config in ridge)
    assert [config.regularisation for config in ridge] == list(search_loop.REGULARISATION_GRID)


def _command(args):
    return CliRunner().invoke(cli, ["search-loop", *args])


def test_command_off_refuses(tmp_path, monkeypatch):
    monkeypatch.delenv(search_loop.SEARCH_ENV, raising=False)
    run = _command(["--registry", str(tmp_path / "trials.jsonl"), "--store-root", str(tmp_path)])
    assert run.exit_code == 2
    assert "search-off" in run.output


def test_command_needs_registry(tmp_path, monkeypatch):
    _on(monkeypatch)
    run = _command(["--store-root", str(tmp_path)])
    assert run.exit_code == 2
    assert "registry-missing" in run.output


def test_command_refuses_default_registry(tmp_path, monkeypatch, _default_registry):
    _on(monkeypatch)
    run = _command(["--registry", str(_default_registry), "--store-root", str(tmp_path)])
    assert run.exit_code == 2
    assert "default-registry" in run.output
    assert not _default_registry.exists()
