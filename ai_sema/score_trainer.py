"""Walk-forward ridge and boosted-tree scores trained by hand on the saved feature panel.

Research only. Reads the newest us-month-end-feature-panel and
us-month-end-return-panel snapshots and, for each calendar year of formation
months, refits one ridge, one boosted-tree regression and one boosted-tree ranking model on earlier months only,
leaving a one-month purge plus a one-month embargo between the last training
month and the first scored month. The label is each stock's next-month return
(a missing or delisted return takes delisting.DEFAULT_DELIST_RETURN, exactly
as basket_trial._holding_return) ranked within its formation month. Fixed parameters, no validation split, no tuning.

The ranking family (boosted_ranker, xgboost rank:pairwise) is trained on relevance_grades
(RANK_GRADES integer grades of next-month return within each month) with one group per month.

The MLP-ensemble family (mlp_ensemble) is the equal-weight mean of one StandardScaler + MLPRegressor
per MLP_SEEDS seed, fitted on the filled training window only; ConvergenceWarning is silenced because
MLP_PARAMS max_iter is a fixed budget.

A hard cap stops any realised return after 2017-12 from being read: the
REALISED_CAP literal is raised by no argument, flag or recorded final evaluation.
One setting, SECOND_BLOCK_ENV (off unless set; an unrecognised value is refused),
lets only LEARNED_RANKER_HYPOTHESIS, when named, read the separate second block of
formation months from SECOND_BLOCK_FIRST realising on or before SECOND_BLOCK_CAP.
No realised month after CEILING is read under any setting. The result is always
saved; this module makes no network calls.
"""
from __future__ import annotations

import dataclasses
import datetime
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, VotingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits
from xgboost import XGBRanker

from ai_sema import (
    delisting,
    feature_panel,
    month_end_returns,
    snapshot_store,
    tsmom_backtest,
)

SNAPSHOT_SOURCE = "us-month-end-score-panel"
FAMILIES = ("ridge", "boosted_tree", "boosted_ranker", "mlp_ensemble")
REALISED_CAP = "2017-12"  # literal; never read from a setting or argument
DEFAULT_END_MONTH = "2017-11"
CEILING = "2026-10"  # literal; no realised month after it is read under any setting
LEARNED_RANKER_HYPOTHESIS = "learned-ranker"  # holdout_policy.json development window learned-ranker-development
SECOND_BLOCK_ENV = "AI_SEMA_LEARNED_RANKER_SECOND_BLOCK"
SECOND_BLOCK_FIRST = "2018-01"  # literal; first formation month of the learned-ranker second block
SECOND_BLOCK_CAP = "2026-10"  # literal; last realised month of the learned-ranker second block
SETTING_OFF_VALUES = frozenset({"", "0", "false", "no", "off"})
PURGE_MONTHS = 1
EMBARGO_MONTHS = 1
GAP_MONTHS = PURGE_MONTHS + EMBARGO_MONTHS
MIN_TRAIN_MONTHS = 36
SEED = 0
FIT_THREADS = 1  # one thread: fixed float summation order, and no OpenMP oversubscription
MIDDLE_RANK = 0.5
RIDGE_PARAMS = {"alpha": 1.0, "solver": "cholesky"}
TREE_PARAMS = {
    "max_iter": 200,
    "learning_rate": 0.05,
    "max_leaf_nodes": 15,
    "min_samples_leaf": 20,
    "l2_regularization": 0.0,
    "early_stopping": False,
    "random_state": SEED,
}
RANK_GRADES = 5  # integer relevance grades 0..4 within each formation month; ties share the lower grade
RANKER_PARAMS = {
    "objective": "rank:pairwise",
    "lambdarank_pair_method": "mean",
    "lambdarank_num_pair_per_sample": 1,
    "n_estimators": 200,
    "learning_rate": 0.05,
    "max_depth": 4,
    "min_child_weight": 1.0,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "tree_method": "hist",
    "max_bin": 256,
    "n_jobs": FIT_THREADS,
    "random_state": SEED,
}
MLP_SEEDS = (SEED, SEED + 1, SEED + 2)  # one fixed seed per ensemble member
MLP_PARAMS = {
    "hidden_layer_sizes": (8,),
    "activation": "tanh",
    "solver": "lbfgs",
    "alpha": 1e-3,
    "max_iter": 50,  # a fixed budget, not a convergence target
}
REFUSAL_REASONS = (
    "month-malformed",
    "cap-crossing",
    "no-inputs",
    "snapshot-lacks-data",
    "too-few-months",
    "snapshot-exists",
    "config-unknown-key",
    "config-unknown-family",
    "config-inapplicable",
    "config-invalid",
    "config-unknown-feature",
    "setting-invalid",
)


class ScoreTrainerRefused(Exception):
    """A build was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


CONFIG_SETTINGS = {  # declared setting -> the family parameter it routes to; a setting absent here does not apply
    "ridge": {"regularisation": "alpha"},
    "boosted_tree": {
        "depth": "max_depth",
        "learning_rate": "learning_rate",
        "regularisation": "l2_regularization",
        "seed": "random_state",
    },
    "boosted_ranker": {
        "depth": "max_depth",
        "learning_rate": "learning_rate",
        "regularisation": "reg_lambda",
        "seed": "random_state",
    },
    "mlp_ensemble": {"regularisation": "alpha", "seed": "random_state"},
}
SETTING_TYPES = {"depth": (int,), "learning_rate": (int, float), "regularisation": (int, float), "seed": (int,)}
POSITIVE_SETTINGS = ("depth", "learning_rate")  # must be > 0; the other settings must be >= 0
FAMILY_PARAMS = {  # today's fixed parameters per family; the MLP seed is its first member's seed
    "ridge": RIDGE_PARAMS,
    "boosted_tree": TREE_PARAMS,
    "boosted_ranker": RANKER_PARAMS,
    "mlp_ensemble": {**MLP_PARAMS, "random_state": MLP_SEEDS[0]},
}


@dataclasses.dataclass(frozen=True)
class TrainingConfig:
    """One family's declared walk-forward settings, validated on construction. A refusal is ScoreTrainerRefused."""

    family: str
    features: tuple[str, ...]
    depth: int | None = None
    learning_rate: float | None = None
    regularisation: float | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if self.family not in FAMILIES:
            raise ScoreTrainerRefused("config-unknown-family", f"unknown family {self.family!r}")
        names = self.features
        if type(names) is not tuple or not names or len(set(names)) != len(names) or any(type(n) is not str for n in names):
            raise ScoreTrainerRefused("config-invalid", "features must be a non-empty tuple of distinct names")
        for setting, types in SETTING_TYPES.items():
            value = getattr(self, setting)
            param = CONFIG_SETTINGS[self.family].get(setting)
            if param is None:
                if value is not None:
                    raise ScoreTrainerRefused("config-inapplicable", f"{setting} does not apply to {self.family}")
                continue
            if value is None and FAMILY_PARAMS[self.family].get(param) is None:
                continue  # today's value is the library default, declared as None
            if type(value) not in types or value < 0 or (value == 0 and setting in POSITIVE_SETTINGS):
                raise ScoreTrainerRefused("config-invalid", f"{setting}={value!r} is not valid for {self.family}")


def training_config(family: str, **settings) -> TrainingConfig:
    """Today's fixed settings for ``family``, with ``settings`` declared over them. An undeclared key is refused."""
    unknown = sorted(set(settings) - {"features", *SETTING_TYPES})
    if unknown:
        raise ScoreTrainerRefused("config-unknown-key", f"unknown training setting {unknown[0]!r}")
    if family not in FAMILIES:
        raise ScoreTrainerRefused("config-unknown-family", f"unknown family {family!r}")
    today = {setting: FAMILY_PARAMS[family].get(param) for setting, param in CONFIG_SETTINGS[family].items()}
    return TrainingConfig(family, **{"features": tuple(feature_panel.FEATURES), **today, **settings})


def _model(config: TrainingConfig):
    """One estimator for ``config.family``: its fixed parameters, with each declared setting routed in."""
    params = dict(FAMILY_PARAMS[config.family])
    params.update({param: getattr(config, setting) for setting, param in CONFIG_SETTINGS[config.family].items()})
    if config.family == "ridge":
        return Ridge(**params)
    if config.family == "boosted_tree":
        return HistGradientBoostingRegressor(**params)
    if config.family == "boosted_ranker":
        return XGBRanker(**params)
    first = params.pop("random_state")
    # Equal-weight mean of one scaler+MLP per seed; each scaler is fitted on the training window only.
    return VotingRegressor(
        [
            (f"seed_{seed}", make_pipeline(StandardScaler(), MLPRegressor(**params, random_state=seed)))
            for seed in (first + s - MLP_SEEDS[0] for s in MLP_SEEDS)
        ]
    )


def _realised(month: str) -> str:
    return (pd.Period(month, freq="M") + 1).strftime("%Y-%m")


def second_block_open(hypothesis: str | None) -> bool:
    """True only when ``hypothesis`` is LEARNED_RANKER_HYPOTHESIS and SECOND_BLOCK_ENV is on; an unrecognised value is refused."""
    raw = os.environ.get(SECOND_BLOCK_ENV, "")
    value = raw.strip().lower()
    if value not in tsmom_backtest._STORE_ON_VALUES and value not in SETTING_OFF_VALUES:
        raise ScoreTrainerRefused(
            "setting-invalid",
            f"{SECOND_BLOCK_ENV} must be one of {sorted(tsmom_backtest._STORE_ON_VALUES | SETTING_OFF_VALUES)}, got {raw!r}",
        )
    return value in tsmom_backtest._STORE_ON_VALUES and hypothesis == LEARNED_RANKER_HYPOTHESIS


def check_cap(months, *, hypothesis: str | None = None) -> None:
    """Refuse a realised month after CEILING under any setting, then any month outside the hypothesis's block; reads no registry.

    With no ``hypothesis`` the setting is not read and the REALISED_CAP refusal is exactly as before.
    """
    months = list(months)
    late = sorted(m for m in months if _realised(m) > CEILING)
    if late:
        raise ScoreTrainerRefused(
            "cap-crossing", f"formation month {late[-1]} realises {_realised(late[-1])}, after the {CEILING} ceiling"
        )
    if hypothesis is not None and second_block_open(hypothesis):
        outside = sorted(m for m in months if m < SECOND_BLOCK_FIRST or _realised(m) > SECOND_BLOCK_CAP)
        if outside:
            raise ScoreTrainerRefused(
                "cap-crossing",
                f"formation month {outside[0]} outside the second block {SECOND_BLOCK_FIRST}..{SECOND_BLOCK_CAP}",
            )
        return
    bad = sorted(m for m in months if _realised(m) > REALISED_CAP)
    if bad:
        raise ScoreTrainerRefused(
            "cap-crossing",
            f"formation month {bad[-1]} realises {_realised(bad[-1])}, after the {REALISED_CAP} cap",
        )


def _stock_field(panel: pd.DataFrame, field: str, months, tickers) -> pd.DataFrame:
    if field in panel.columns.get_level_values(0) and month_end_returns.STOCK_ROLE in panel[field].columns:
        frame = panel[field][month_end_returns.STOCK_ROLE]
    else:
        frame = pd.DataFrame(index=panel.index)
    return frame.reindex(index=months, columns=tickers)


def holding_returns(features: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """basket_trial._holding_return with DEFAULT_DELIST_RETURN for every (month, ticker), vectorised.

    A delisted flag, a missing return or a ticker absent from the panel takes the haircut.
    """
    formation = features.index.get_level_values(0)
    by_month = {m: _realised(m) for m in set(formation)}
    realised = [by_month[m] for m in formation]
    missing = sorted(set(realised) - set(panel.index))
    if missing:
        raise ScoreTrainerRefused("snapshot-lacks-data", f"return panel has no row for realised month {missing[0]}")
    tickers = list(features.index.get_level_values(1))
    months, tick = sorted(set(realised)), sorted(set(tickers))
    rows = pd.Index(months).get_indexer(realised)
    cols = pd.Index(tick).get_indexer(tickers)
    returns = _stock_field(panel, "return", months, tick).to_numpy(dtype="float64")[rows, cols]
    flags = _stock_field(panel, "delisted", months, tick)
    delisted = flags.where(flags.notna(), False).astype(bool).to_numpy()[rows, cols]
    raw = np.where(delisted | np.isnan(returns), delisting.DEFAULT_DELIST_RETURN, returns)
    return pd.Series(raw, index=features.index, name="label", dtype="float64")


def labels(features: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Next-month holding return per (month, ticker), ranked within its formation month."""
    return holding_returns(features, panel).groupby(level=0).rank(method="average", pct=True)


def relevance_grades(features: pd.DataFrame, panel: pd.DataFrame) -> pd.Series:
    """Integer grade 0..RANK_GRADES-1 of next-month holding return within its formation month.

    grade = (min-rank - 1) * RANK_GRADES // month size, in integer arithmetic, so tied returns share a grade.
    """
    grouped = holding_returns(features, panel).groupby(level=0)
    ranks = grouped.rank(method="min").astype("int64")
    sizes = grouped.transform("size").astype("int64")
    return ((ranks - 1) * RANK_GRADES // sizes).rename("grade")


def month_groups(index: pd.MultiIndex) -> np.ndarray:
    """Row count of each contiguous formation-month run, in row order; a month split across runs raises."""
    months = index.get_level_values(0).to_numpy()
    bounds = np.r_[0, np.flatnonzero(months[1:] != months[:-1]) + 1, len(months)]
    if len(bounds) - 1 != len(set(months)):
        raise ValueError("rows are not contiguous by formation month")
    return np.diff(bounds)


def fill_middle(features: pd.DataFrame) -> pd.DataFrame:
    """Each missing feature takes its month's median, or MIDDLE_RANK when the month has none."""
    medians = features.groupby(level=0).transform("median").fillna(MIDDLE_RANK)
    return features.fillna(medians)


def refit_schedule(months, min_train: int = MIN_TRAIN_MONTHS) -> list[tuple[tuple[str, ...], tuple[str, ...]]]:
    """One (train, scored) pair per calendar year; train ends GAP_MONTHS before the year's first month."""
    months = sorted(months)
    schedule = []
    for year in sorted({m[:4] for m in months}):
        scored = tuple(m for m in months if m[:4] == year)
        cutoff = (pd.Period(scored[0], freq="M") - GAP_MONTHS).strftime("%Y-%m")
        train = tuple(m for m in months if m <= cutoff)
        if len(train) >= min_train:
            schedule.append((train, scored))
    return schedule


def _models() -> dict:
    return {family: _model(training_config(family)) for family in FAMILIES}


def build_scores(
    features: pd.DataFrame,
    panel: pd.DataFrame,
    min_train: int = MIN_TRAIN_MONTHS,
    config: TrainingConfig | None = None,
    eligibility: str = feature_panel.UNIVERSE_RULE,
    hypothesis: str | None = None,
) -> pd.DataFrame:
    """Out-of-sample (month, ticker) by FAMILIES scores for every month with enough history.

    With ``config``, only ``config.family`` is trained, on ``config.features`` with its declared settings.
    With ``hypothesis``, check_cap applies that hypothesis's block (see second_block_open).
    """
    if eligibility not in feature_panel.ELIGIBILITY_RULES:
        raise ValueError(f"unknown eligibility rule: {eligibility!r}")
    columns = list(feature_panel.FEATURES) if config is None else list(config.features)
    if config is not None:
        missing = [c for c in columns if c not in features.columns]
        if missing:
            raise ScoreTrainerRefused("config-unknown-feature", f"feature panel has no column {missing[0]!r}")
    families = list(FAMILIES) if config is None else [config.family]
    features = features.sort_index()
    if eligibility == feature_panel.BASKET_RULE:
        features = features[feature_panel.eligible_mask(features.index, panel)]
    months = sorted(set(features.index.get_level_values(0)))
    check_cap(months, hypothesis=hypothesis)
    y = labels(features, panel)
    grades = relevance_grades(features, panel)
    filled = fill_middle(features)
    schedule = refit_schedule(months, min_train)
    if not schedule:
        raise ScoreTrainerRefused(
            "too-few-months", f"{len(months)} formation months leave no year with {min_train} training months"
        )
    level = features.index.get_level_values(0)
    parts = []
    for train, scored in schedule:
        train_mask = level.isin(train)
        scored_mask = level.isin(scored)
        part = pd.DataFrame(index=features.index[scored_mask], columns=families, dtype="float64")
        models = _models() if config is None else {config.family: _model(config)}
        for family, model in models.items():
            # The trees handle missing values natively; ridge and the MLPs need them filled.
            X = filled if family in ("ridge", "mlp_ensemble") else features
            target = grades if family == "boosted_ranker" else y
            # One ranking group per training month; features is sorted, so month rows are contiguous.
            fit = {"group": month_groups(features.index[train_mask])} if family == "boosted_ranker" else {}
            with threadpool_limits(limits=FIT_THREADS), warnings.catch_warnings():
                # MLP_PARAMS max_iter is a fixed budget; hitting it is expected, not an error.
                warnings.simplefilter("ignore", ConvergenceWarning)
                model.fit(X.loc[train_mask, columns].to_numpy(), target[train_mask].to_numpy(), **fit)
                part[family] = model.predict(X.loc[scored_mask, columns].to_numpy())
        parts.append(part)
    frame = pd.concat(parts).astype("float64").sort_index()
    frame.index.names = list(feature_panel.INDEX_NAMES)
    frame.attrs[feature_panel.ELIGIBILITY_ATTR] = eligibility
    return frame


def _load_inputs(root) -> tuple[pd.DataFrame, pd.DataFrame]:
    features_name = month_end_returns._newest(feature_panel.SNAPSHOT_SOURCE, root)
    panel_name = month_end_returns._newest(month_end_returns.SNAPSHOT_SOURCE, root)
    if features_name is None or panel_name is None:
        raise ScoreTrainerRefused(
            "no-inputs",
            f"need {feature_panel.SNAPSHOT_SOURCE} and {month_end_returns.SNAPSHOT_SOURCE} snapshots under {root}",
        )
    features = snapshot_store.load_snapshot(features_name, root)
    panel = snapshot_store.load_snapshot(panel_name, root)
    missing = [c for c in feature_panel.FEATURES if c not in getattr(features, "columns", ())]
    if missing:
        raise ScoreTrainerRefused("snapshot-lacks-data", f"{features_name} missing columns {missing}")
    fields = set(panel.columns.get_level_values(0)) if isinstance(panel.columns, pd.MultiIndex) else set()
    if "return" not in fields:
        raise ScoreTrainerRefused("snapshot-lacks-data", f"{panel_name} missing field 'return'")
    return features, panel


def build_and_save(
    *,
    end_month=DEFAULT_END_MONTH,
    root=snapshot_store.DEFAULT_ROOT,
    pulled_on: datetime.date | None = None,
    min_train: int = MIN_TRAIN_MONTHS,
) -> str:
    """Train scores for formation months up to ``end_month`` and save them; refusals are ScoreTrainerRefused."""
    if not feature_panel._well_formed(end_month):
        raise ScoreTrainerRefused("month-malformed", f"end month must be YYYY-MM, got {end_month!r}")
    # The cap runs before any snapshot is listed or loaded.
    check_cap([end_month])
    features, panel = _load_inputs(root)
    features = features[features.index.get_level_values(0) <= end_month]
    if features.empty:
        raise ScoreTrainerRefused("no-inputs", f"no feature month on or before {end_month}")
    on = feature_panel.eligibility_setting() == feature_panel.BASKET_RULE
    rule = feature_panel.BASKET_RULE if on else feature_panel.eligibility_rule(features)
    frame = build_scores(features, panel, min_train, eligibility=rule)
    last = max(frame.index.get_level_values(0))
    as_of = pd.Period(last, freq="M").to_timestamp(how="end").date()
    try:
        return snapshot_store.save_snapshot(
            frame,
            source=SNAPSHOT_SOURCE,
            as_of=as_of,
            pulled_on=pulled_on or datetime.date.today(),
            root=root,
        )
    except snapshot_store.SnapshotExistsError as exc:
        raise ScoreTrainerRefused("snapshot-exists", str(exc)) from None
