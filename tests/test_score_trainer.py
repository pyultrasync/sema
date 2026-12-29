"""Walk-forward score trainer: refusals, labels, purge/embargo, signal recovery, cap, byte identity."""
from __future__ import annotations

import datetime
import inspect
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from click.testing import CliRunner
from sklearn.exceptions import ConvergenceWarning

from ai_sema import (
    basket_trial,
    delisting,
    experiment_runner,
    feature_panel,
    month_end_returns,
    score_trainer,
    score_evaluator,
    snapshot_purge,
    snapshot_store,
)
from ai_sema.cli import cli
from ai_sema.commands import evaluate_trials

TICKERS = [f"T{i:03d}" for i in range(200)]
FEATURE_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2012-01", "2017-11", freq="M")]
PANEL_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2012-01", "2018-03", freq="M")]
MIN_TRAIN = 24
INPUT_AS_OF = datetime.date(2018, 3, 31)
PULLED_ON = datetime.date(2026, 10, 1)


def _features(seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    index = pd.MultiIndex.from_product([FEATURE_MONTHS, TICKERS], names=list(feature_panel.INDEX_NAMES))
    values = rng.random((len(index), len(feature_panel.FEATURES)))
    return pd.DataFrame(values, index=index, columns=list(feature_panel.FEATURES), dtype="float64")


def _panel(features: pd.DataFrame, signal: float, seed: int = 11) -> pd.DataFrame:
    """Return of month m+1 is signal * standardised momentum at m plus unit noise, scaled small."""
    rng = np.random.default_rng(seed)
    momentum = features["momentum"].unstack("ticker").reindex(columns=TICKERS)
    shifted = momentum.copy()
    shifted.index = [score_trainer._realised(m) for m in momentum.index]
    shifted = shifted.reindex(PANEL_MONTHS).fillna(0.5)
    noise = rng.standard_normal((len(PANEL_MONTHS), len(TICKERS)))
    rets = 0.02 * (signal * (shifted.to_numpy() - 0.5) / 0.29 + noise)
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in TICKERS])
    returns = pd.DataFrame(rets, index=PANEL_MONTHS, columns=cols)
    delisted = pd.DataFrame(False, index=PANEL_MONTHS, columns=cols)
    return pd.concat({"return": returns, "delisted": delisted}, axis=1)


def _save_inputs(root: Path, features=None, panel=None) -> None:
    features = _features() if features is None else features
    panel = _panel(features, 1.0) if panel is None else panel
    for frame, source in (
        (features, feature_panel.SNAPSHOT_SOURCE),
        (panel, month_end_returns.SNAPSHOT_SOURCE),
    ):
        snapshot_store.save_snapshot(frame, source=source, as_of=INPUT_AS_OF, pulled_on=PULLED_ON, root=root)


def _held(root: Path) -> list[Path]:
    return sorted(root.glob(f"{score_trainer.SNAPSHOT_SOURCE}__*{snapshot_store.SNAPSHOT_SUFFIX}"))


def _mean_spearman(scores: pd.Series, target: pd.Series) -> float:
    joined = pd.concat({"s": scores, "t": target}, axis=1, join="inner")
    per_month = [g["s"].corr(g["t"], method="spearman") for _, g in joined.groupby(level=0)]
    return float(np.mean(per_month))


def test_bare_run_no_panel_one_line(tmp_path):
    root = tmp_path / "snapshots"
    run = CliRunner().invoke(cli, ["score-panel", "--store-root", str(root)])
    assert run.exit_code == 2
    lines = [line for line in run.output.splitlines() if line.strip()]
    assert len(lines) == 1 and lines[0].startswith("score-panel: no-inputs")
    assert _held(root) == []


def test_missing_and_delisted_return_take_haircut():
    features = _features().loc[["2015-03"]]
    panel = _panel(_features(), 0.0)
    realised = "2015-04"
    panel.loc[realised, ("return", month_end_returns.STOCK_ROLE, "T000")] = float("nan")
    panel.loc[realised, ("delisted", month_end_returns.STOCK_ROLE, "T001")] = True
    panel = panel.drop(columns=[(f, month_end_returns.STOCK_ROLE, "T002") for f in ("return", "delisted")])
    raw = score_trainer.holding_returns(features, panel)
    for ticker in ("T000", "T001", "T002"):
        assert raw.loc[("2015-03", ticker)] == delisting.DEFAULT_DELIST_RETURN
    for month, ticker in features.index:
        expected = basket_trial._holding_return(panel, realised, ticker, delisting.DEFAULT_DELIST_RETURN)
        assert raw.loc[(month, ticker)] == expected
    others = raw.drop([("2015-03", t) for t in ("T000", "T001", "T002")])
    assert (others > delisting.DEFAULT_DELIST_RETURN).all()
    y = score_trainer.labels(features, panel)
    lowest = 2.0 / len(TICKERS)
    for ticker in ("T000", "T001", "T002"):
        assert y.loc[("2015-03", ticker)] == pytest.approx(lowest)
    assert (y.drop([("2015-03", t) for t in ("T000", "T001", "T002")]) > lowest).all()


def test_fill_middle_value():
    features = _features().loc[["2015-03", "2015-04"]].copy()
    features.loc[("2015-03", "T000"), "momentum"] = float("nan")
    features.loc["2015-04", "reversal"] = float("nan")
    filled = score_trainer.fill_middle(features)
    expected = features.loc["2015-03", "momentum"].dropna().median()
    assert filled.loc[("2015-03", "T000"), "momentum"] == pytest.approx(expected)
    assert (filled.loc["2015-04", "reversal"] == score_trainer.MIDDLE_RANK).all()
    assert not filled.isna().any().any()
    pd.testing.assert_frame_equal(filled.drop(("2015-03", "T000")).drop(columns="reversal"),
                                  features.drop(("2015-03", "T000")).drop(columns="reversal"))


def test_refit_purge_and_embargo():
    schedule = score_trainer.refit_schedule(FEATURE_MONTHS, MIN_TRAIN)
    assert schedule
    years = [scored[0][:4] for _, scored in schedule]
    assert len(years) == len(set(years))
    for train, scored in schedule:
        assert pd.Period(max(train), freq="M") <= pd.Period(min(scored), freq="M") - 2
        assert not set(train) & set(scored)
        assert {m[:4] for m in scored} == {scored[0][:4]}
        assert len(train) >= MIN_TRAIN


def test_shuffled_labels_no_signal():
    features = _features()
    panel = _panel(features, 0.0)
    scores = score_trainer.build_scores(features, panel, MIN_TRAIN)
    target = score_trainer.labels(features, panel)
    for family in score_trainer.FAMILIES:
        assert abs(_mean_spearman(scores[family], target)) < 0.05, family


def test_planted_signal_recovered():
    features = _features()
    panel = _panel(features, 1.0)
    scores = score_trainer.build_scores(features, panel, MIN_TRAIN)
    target = score_trainer.labels(features, panel)
    planted = _mean_spearman(features["momentum"].loc[scores.index], target)
    assert planted > 0.1
    for family in score_trainer.FAMILIES:
        assert _mean_spearman(scores[family], target) >= 0.5 * planted, family


def test_cap_refused_by_default(tmp_path, monkeypatch):
    monkeypatch.delenv(score_trainer.SECOND_BLOCK_ENV, raising=False)
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.check_cap(["2017-12"])
    assert exc.value.reason == "cap-crossing"
    score_trainer.check_cap(["2017-11"])
    for hypothesis in (score_trainer.LEARNED_RANKER_HYPOTHESIS, "walk-forward-search", "stock-momentum-basket"):
        for month in ("2017-12", "2018-01"):
            with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
                score_trainer.check_cap([month], hypothesis=hypothesis)
            assert exc.value.reason == "cap-crossing"
    root = tmp_path / "snapshots"
    _save_inputs(root)
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.build_and_save(end_month="2017-12", root=root, pulled_on=PULLED_ON)
    assert exc.value.reason == "cap-crossing"
    monkeypatch.setattr(experiment_runner, "_recorded_final", lambda reg: {"experiment_id": "x"})
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.build_and_save(end_month="2017-12", root=root, pulled_on=PULLED_ON)
    assert exc.value.reason == "cap-crossing"
    assert _held(root) == []
    extra = _features().loc[["2017-11"]].rename(index={"2017-11": "2017-12"}, level=0)
    features = pd.concat([_features(), extra])
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.build_scores(features, _panel(_features(), 1.0), MIN_TRAIN)
    assert exc.value.reason == "cap-crossing"


def test_rows_after_cap_never_change_scores():
    features = _features()
    panel = _panel(features, 1.0)
    poisoned = panel.copy()
    after = poisoned.index > score_trainer.REALISED_CAP
    poisoned.loc[after, "return"] = 1e6
    poisoned.loc[after, "delisted"] = True
    pd.testing.assert_frame_equal(
        score_trainer.build_scores(features, panel, MIN_TRAIN),
        score_trainer.build_scores(features, poisoned, MIN_TRAIN),
    )


def test_rebuild_byte_identical(tmp_path):
    paths = []
    for name in ("a", "b"):
        root = tmp_path / name
        _save_inputs(root)
        saved = score_trainer.build_and_save(root=root, pulled_on=PULLED_ON, min_train=MIN_TRAIN)
        assert saved.startswith(f"{score_trainer.SNAPSHOT_SOURCE}__2017-11-30")
        paths.append(root / f"{saved}{snapshot_store.SNAPSHOT_SUFFIX}")
    assert paths[0].read_bytes() == paths[1].read_bytes()
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.build_and_save(root=tmp_path / "a", pulled_on=PULLED_ON, min_train=MIN_TRAIN)
    assert exc.value.reason == "snapshot-exists"


def test_panel_shape_and_purge_declared():
    features = _features()
    scores = score_trainer.build_scores(features, _panel(features, 1.0), MIN_TRAIN)
    assert list(scores.index.names) == list(feature_panel.INDEX_NAMES)
    assert list(scores.columns) == list(score_trainer.FAMILIES)
    assert (scores.dtypes == "float64").all()
    assert scores.index.is_monotonic_increasing
    assert not scores.isna().any().any()
    assert score_trainer.SNAPSHOT_SOURCE in snapshot_purge.PROVIDER_BY_SOURCE


def test_tree_fixed_no_early_stopping():
    assert score_trainer.TREE_PARAMS["early_stopping"] is False
    params = score_trainer._models()["boosted_tree"].get_params()
    assert params["early_stopping"] is False
    assert params["random_state"] == score_trainer.SEED
    assert score_trainer._models()["ridge"].get_params()["solver"] == "cholesky"
    for fn in (score_trainer.build_and_save, score_trainer.build_scores, score_trainer.check_cap):
        assert not any("cap" in p.lower() for p in inspect.signature(fn).parameters)
    source = Path(score_trainer.__file__).read_text()
    assert source.count("os.environ") == 1 and "os.environ.get(SECOND_BLOCK_ENV" in source and "getenv" not in source


def test_ranker_grades_within_month():
    f = _features()
    panel = _panel(f, 1.0)
    g = score_trainer.relevance_grades(f, panel)
    assert g.dtype == "int64"
    assert set(g.unique()) <= set(range(score_trainer.RANK_GRADES))
    for _, month in g.groupby(level=0):
        expected = len(month) // score_trainer.RANK_GRADES
        counts = month.value_counts()
        assert sorted(counts.index) == list(range(score_trainer.RANK_GRADES))
        assert (counts == expected).all()
    flat = panel.copy()
    flat.loc[score_trainer._realised("2015-03"), "return"] = 0.01
    flat.loc[score_trainer._realised("2015-03"), "delisted"] = False
    flat_grades = score_trainer.relevance_grades(f, flat)
    assert (flat_grades.loc["2015-03"] == 0).all()
    y = score_trainer.labels(f, panel)
    for month, grades in g.groupby(level=0):
        by_grade = y.loc[grades.index].groupby(grades)
        lows, highs = by_grade.min().sort_index(), by_grade.max().sort_index()
        assert (lows.iloc[1:].to_numpy() >= highs.cummax().iloc[:-1].to_numpy()).all(), month


def test_ranker_groups_match_month_rows():
    idx = _features().sort_index().index
    months = idx.get_level_values(0)
    expected = months.value_counts(sort=False).reindex(sorted(set(months))).to_numpy()
    groups = score_trainer.month_groups(idx)
    assert list(groups) == list(expected)
    assert groups.sum() == len(idx)
    with pytest.raises(ValueError):
        score_trainer.month_groups(idx[::2].append(idx[1::2]))


def test_ranker_purge():
    features = _features()
    panel = _panel(features, 1.0)
    base = score_trainer.build_scores(features, panel, MIN_TRAIN)
    schedule = score_trainer.refit_schedule(FEATURE_MONTHS, MIN_TRAIN)
    assert schedule
    for train, scored in schedule:
        assert score_trainer._realised(max(train)) < min(scored)
        poisoned = panel.copy()
        later = (poisoned.index >= min(scored)) & (poisoned.index <= score_trainer.REALISED_CAP)
        poisoned.loc[later, "return"] = 1e6
        rebuilt = score_trainer.build_scores(features, poisoned, MIN_TRAIN)
        rows = base.index.get_level_values(0).isin(scored)
        pd.testing.assert_series_equal(
            rebuilt.loc[rows, "boosted_ranker"], base.loc[rows, "boosted_ranker"], check_exact=True
        )


def test_existing_families_unaffected(monkeypatch):
    features = _features()
    panel = _panel(features, 1.0)
    full = score_trainer.build_scores(features, panel, MIN_TRAIN)
    original = score_trainer._models
    monkeypatch.setattr(
        score_trainer, "_models", lambda: {k: v for k, v in original().items() if k != "boosted_ranker"}
    )
    rebuilt = score_trainer.build_scores(features, panel, MIN_TRAIN)
    for family in ("ridge", "boosted_tree"):
        pd.testing.assert_series_equal(rebuilt[family], full[family], check_exact=True)


def test_ranker_fixed_params():
    params = score_trainer._models()["boosted_ranker"].get_params()
    assert params["objective"] == "rank:pairwise"
    assert params["random_state"] == score_trainer.SEED
    assert params["n_jobs"] == score_trainer.FIT_THREADS
    assert "boosted_ranker" in score_trainer.FAMILIES


def test_mlp_ensemble_selectable_through_evaluator(tmp_path):
    features = _features()
    panel = _panel(features, 1.0)
    scores = score_trainer.build_scores(features, panel, MIN_TRAIN)
    path = tmp_path / "scores.pkl"
    scores.to_pickle(path)
    selected = evaluate_trials._trial_scores(f"{path}:mlp_ensemble", None)
    pd.testing.assert_series_equal(selected, scores["mlp_ensemble"])
    with pytest.raises(evaluate_trials.TrialSourceRefused, match="is not one of"):
        evaluate_trials._trial_scores(f"{path}:mlp_unknown", None)
    result = score_evaluator.evaluate(selected, panel, top_n=20)
    assert len(result.rank_correlation) == len(set(scores.index.get_level_values(0)))
    assert result.rank_correlation_mean > 0


def test_mlp_ensemble_deterministic():
    features = _features()
    panel = _panel(features, 1.0)
    a = score_trainer.build_scores(features, panel, MIN_TRAIN)
    b = score_trainer.build_scores(features, panel, MIN_TRAIN)
    pd.testing.assert_series_equal(a["mlp_ensemble"], b["mlp_ensemble"], check_exact=True)


def test_mlp_ensemble_is_member_mean():
    model = score_trainer._models()["mlp_ensemble"]
    feats = _features()
    sub = feats.loc[["2015-03", "2015-04"]]
    assert len(sub) > 0
    X = score_trainer.fill_middle(sub)[list(feature_panel.FEATURES)].to_numpy()
    y = score_trainer.labels(feats, _panel(feats, 1.0)).loc[sub.index].to_numpy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        model.fit(X, y)
    members = [est.predict(X) for est in model.estimators_]
    assert len(members) == len(score_trainer.MLP_SEEDS) >= 2
    assert [est[-1].random_state for est in model.estimators_] == list(score_trainer.MLP_SEEDS)
    assert not np.array_equal(members[0], members[1])
    np.testing.assert_allclose(model.predict(X), np.mean(np.column_stack(members), axis=1), rtol=0, atol=1e-12)


def test_mlp_ensemble_no_look_ahead():
    features = _features()
    panel = _panel(features, 1.0)
    base = score_trainer.build_scores(features, panel, MIN_TRAIN)
    schedule = score_trainer.refit_schedule(FEATURE_MONTHS, MIN_TRAIN)
    assert schedule
    for train, scored in schedule:
        assert score_trainer._realised(max(train)) < min(scored)
        poisoned_panel = panel.copy()
        later = (poisoned_panel.index >= min(scored)) & (poisoned_panel.index <= score_trainer.REALISED_CAP)
        poisoned_panel.loc[later, "return"] = 1e6
        poisoned_features = features.copy()
        poisoned_features.loc[poisoned_features.index.get_level_values(0) > max(scored), :] = 1e6
        rebuilt = score_trainer.build_scores(poisoned_features, poisoned_panel, MIN_TRAIN)
        rows = base.index.get_level_values(0).isin(scored)
        pd.testing.assert_series_equal(
            rebuilt.loc[rows, "mlp_ensemble"], base.loc[rows, "mlp_ensemble"], check_exact=True
        )


def test_mlp_ensemble_leaves_other_families_unchanged(monkeypatch):
    features = _features()
    panel = _panel(features, 1.0)
    full = score_trainer.build_scores(features, panel, MIN_TRAIN)
    original = score_trainer._models
    monkeypatch.setattr(
        score_trainer, "_models", lambda: {k: v for k, v in original().items() if k != "mlp_ensemble"}
    )
    rebuilt = score_trainer.build_scores(features, panel, MIN_TRAIN)
    for family in ("ridge", "boosted_tree", "boosted_ranker"):
        pd.testing.assert_series_equal(rebuilt[family], full[family], check_exact=True)
