"""Walk-forward candidate search over the 2004-01..2012-11 formation window, by hand.

Research only. Off unless AI_SEMA_SEARCH_LOOP is on. Each candidate is trained
only through score_trainer.build_scores(config=...) and evaluated with
score_evaluator.evaluate. The search window is fixed by literals: formation
months 2004-01..2012-11 and return months on or before 2012-12. Only the
learned-ranker hypothesis, with score_trainer.SECOND_BLOCK_ENV on, searches the
separate SECOND_BLOCK (formation 2018-01..2026-09, returns 2018-01..2026-10).
Under any setting, no month in SEALED_FIRST..SEALED_LAST (the 2013-2017
confirmation block) and none after score_trainer.CEILING is read.

A challenger replaces the champion only when, in this order, its monthly
rank-IC gap over the champion is above one standard error, its mean rank IC is
positive in every stress period (score_evaluator.DEFAULT_SUB_PERIODS), and its
mean rank IC is above the 95th percentile of a within-month label-permutation
null drawn with np.random.default_rng(SEARCH_SEED + trial). After each trial
the loop stops, pauses or continues by next_step.

Writes go only through the ExperimentRegistry it is handed (append_trial), one
record per trial; the default registry is refused before any training. No
network.
"""
from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pandas as pd

from ai_sema import (
    experiment_registry,
    month_end_returns,
    multi_trial,
    score_evaluator,
    score_trainer,
    tsmom_backtest,
)

SEARCH_ENV = "AI_SEMA_SEARCH_LOOP"
FORMATION_FIRST = "2004-01"  # literal; never read from a setting or argument
FORMATION_LAST = "2012-11"  # literal; never read from a setting or argument
RETURN_LAST = "2012-12"  # literal; never read from a setting or argument
SEALED_FIRST = "2013-01"  # literal; the champion confirmation block, never searched
SEALED_LAST = "2017-12"  # literal
FIRST_BLOCK = (FORMATION_FIRST, FORMATION_LAST, None, RETURN_LAST)  # formation first, last; return first, last
SECOND_BLOCK = (score_trainer.SECOND_BLOCK_FIRST, "2026-09", "2018-01", score_trainer.SECOND_BLOCK_CAP)
SEARCH_HYPOTHESIS = "walk-forward-search"
SEARCH_MIN_TRAIN_MONTHS = 11  # first scored year 2005, trained on 2004-01..2004-11
SEARCH_TOP_N = 20
NULL_DRAWS = 200
NULL_PERCENTILE = 95
SEARCH_SEED = score_trainer.SEED
PBO_BLOCKS = 8
FAMILY_TRIAL_LIMIT = 50
PBO_LIMIT = 0.5
SHUFFLED_T_LIMIT = 2.0
PAUSE_AFTER = 3
REGULARISATION_GRID = (0.1, 1.0, 10.0)
STRESS_PERIODS = score_evaluator.DEFAULT_SUB_PERIODS
PROMOTED = "promoted"
GAP_REASON = "ic-gap-not-above-one-se"
STRESS_REASON = "stress-month-not-positive"
NULL_REASON = "below-null-95th"
ACTIONS = ("continue", "stop", "pause")
OUTCOME_REASONS = (
    "none",
    "family-trial-limit",
    "pbo-above-limit",
    "shuffled-champion-t-above-limit",
    "no-champion-above-null",
)
REFUSAL_REASONS = ("search-off", "registry-missing", "default-registry", "window-crossing", "no-inputs", "setting-invalid")


class SearchRefused(Exception):
    """A search was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class SearchWindowRefused(SearchRefused):
    """A series or panel crosses the search window."""


@dataclasses.dataclass(frozen=True)
class Promotion:
    promoted: bool
    reason: str
    gap: float
    standard_error: float
    null_threshold: float


@dataclasses.dataclass(frozen=True)
class Outcome:
    action: str
    reason: str

    def __post_init__(self) -> None:
        if self.action not in ACTIONS:
            raise ValueError(f"unknown outcome action: {self.action!r}")
        if self.reason not in OUTCOME_REASONS:
            raise ValueError(f"unknown outcome reason: {self.reason!r}")


@dataclasses.dataclass(frozen=True)
class SearchStep:
    trial: int
    family: str
    promoted: bool
    reason: str
    champion_changed: bool
    champion_above_null: bool
    pbo: float | None
    shuffled_champion_t: float | None


@dataclasses.dataclass(frozen=True)
class SearchResult:
    champion: score_trainer.TrainingConfig | None
    steps: tuple[SearchStep, ...]
    outcome: Outcome


def search_enabled() -> bool:
    """True only when AI_SEMA_SEARCH_LOOP is one of tsmom_backtest._STORE_ON_VALUES (case-insensitive)."""
    return os.environ.get(SEARCH_ENV, "").strip().lower() in tsmom_backtest._STORE_ON_VALUES


def search_window(hypothesis: str) -> tuple[str, str, str | None, str]:
    """SECOND_BLOCK only for the learned ranker with the setting on, else FIRST_BLOCK; never one merged window."""
    try:
        opened = score_trainer.second_block_open(hypothesis)
    except score_trainer.ScoreTrainerRefused as exc:
        raise SearchRefused(exc.reason, exc.detail) from None
    return SECOND_BLOCK if opened else FIRST_BLOCK


def check_window(formation_months=(), return_months=(), *, hypothesis: str = SEARCH_HYPOTHESIS) -> None:
    """Refuse a sealed or post-ceiling month under any setting, then any month outside the hypothesis's block."""
    for m in sorted([*formation_months, *return_months]):
        if SEALED_FIRST <= m <= SEALED_LAST:
            raise SearchWindowRefused("window-crossing", f"month {m} inside the sealed block {SEALED_FIRST}..{SEALED_LAST}")
        if m > score_trainer.CEILING:
            raise SearchWindowRefused("window-crossing", f"month {m} after the {score_trainer.CEILING} ceiling")
    first, last, return_first, return_last = search_window(hypothesis)
    for m in sorted(formation_months):
        if m < first or m > last:
            raise SearchWindowRefused("window-crossing", f"formation month {m} outside {first}..{last}")
    for m in sorted(return_months):
        if (return_first is not None and m < return_first) or m > return_last:
            raise SearchWindowRefused("window-crossing", f"return month {m} outside {return_first or ''}..{return_last}")


def window_inputs(features: pd.DataFrame, panel: pd.DataFrame, *, hypothesis: str = SEARCH_HYPOTHESIS) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature rows with formation months in the hypothesis's block and panel rows in its return range, by index label only."""
    first, last, return_first, return_last = search_window(hypothesis)
    months = features.index.get_level_values(0)
    inside = [first <= m <= last for m in months]
    rows = [r for r in panel.index if (return_first is None or r >= return_first) and r <= return_last]
    return features[inside], panel.loc[rows]


def decide_promotion(champion_ic: pd.Series | None, challenger_ic: pd.Series, null_means) -> Promotion:
    """Promote only when the gap, stress and null conditions all hold; the first failure is the reason."""
    if champion_ic is None:
        champion_ic = pd.Series(0.0, index=challenger_ic.index, dtype="float64")
    common = challenger_ic.index.intersection(champion_ic.index)
    diff = (challenger_ic.loc[common] - champion_ic.loc[common]).dropna()
    n = len(diff)
    gap = float(diff.mean()) if n else math.nan
    se = float(diff.std(ddof=1)) / math.sqrt(n) if n >= 2 else math.nan
    null_threshold = float(np.percentile(np.asarray(null_means, dtype="float64"), NULL_PERCENTILE))

    def verdict(promoted: bool, reason: str) -> Promotion:
        return Promotion(promoted, reason, gap, se, null_threshold)

    if not gap > se:
        return verdict(False, GAP_REASON)
    clean = challenger_ic.dropna()
    for _name, (first, last) in STRESS_PERIODS.items():
        inside = clean[[first <= m <= last for m in clean.index]]
        mean = float(inside.mean()) if len(inside) else math.nan
        if not mean > 0:
            return verdict(False, STRESS_REASON)
    if not float(clean.mean()) > null_threshold:
        return verdict(False, NULL_REASON)
    return verdict(True, PROMOTED)


def shuffled_null(scores: pd.Series, panel: pd.DataFrame, draws: int, rng: np.random.Generator) -> np.ndarray:
    """Mean monthly rank IC of ``scores`` against within-month permuted holding returns, once per draw."""
    scores = scores.dropna().sort_index()
    returns = score_trainer.holding_returns(scores.to_frame("score"), panel)
    months = []
    for m in sorted(set(scores.index.get_level_values(0))):
        score_m, ret_m = scores.xs(m, level=0), returns.xs(m, level=0)
        if len(score_m) < 2:
            continue
        a = score_m.rank(method="average").to_numpy(dtype="float64")
        b = ret_m.rank(method="average").to_numpy(dtype="float64")
        a, b = a - a.mean(), b - b.mean()
        denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
        if denom == 0:
            continue
        months.append((a, b, denom))
    out = np.full(draws, math.nan)
    if not months:
        return out
    for d in range(draws):
        out[d] = np.mean([np.dot(a, rng.permutation(b)) / denom for a, b, denom in months])
    return out


def _shuffled_panel(panel: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """One per-row permutation of the stock tickers, applied identically to the return and delisted fields."""
    out = panel.copy()
    fields = out.columns.get_level_values(0)
    roles = out.columns.get_level_values(1)
    names = out.columns.get_level_values(-1)
    ret_pos = np.flatnonzero((fields == "return") & (roles == month_end_returns.STOCK_ROLE))
    tickers = list(names[ret_pos])
    order = np.argsort(rng.random((len(out), len(tickers))), axis=1)
    values = out.iloc[:, ret_pos].to_numpy(dtype="float64")
    out.iloc[:, ret_pos] = np.take_along_axis(values, order, axis=1)
    del_pos = np.flatnonzero((fields == "delisted") & (roles == month_end_returns.STOCK_ROLE))
    if len(del_pos):
        flags = out.iloc[:, del_pos]
        flags.columns = list(names[del_pos])
        aligned = flags.reindex(columns=tickers).to_numpy(dtype=object)
        aligned = np.where(pd.isna(aligned), False, aligned)
        permuted = np.take_along_axis(aligned, order, axis=1)
        at = pd.Index(tickers).get_indexer(list(names[del_pos]))
        present = at >= 0
        out.iloc[:, del_pos[present]] = permuted[:, at[present]].astype(bool)
    return out


def next_step(steps) -> Outcome:
    """Stop, pause or continue after the latest step; the first rule that fires decides."""
    steps = list(steps)
    since: dict[str, int] = {}
    for step in steps:
        since[step.family] = 0 if step.champion_changed else since.get(step.family, 0) + 1
    if any(count >= FAMILY_TRIAL_LIMIT for count in since.values()):
        return Outcome("stop", "family-trial-limit")
    if steps:
        last = steps[-1]
        if last.pbo is not None and last.pbo > PBO_LIMIT:
            return Outcome("stop", "pbo-above-limit")
        if last.shuffled_champion_t is not None and last.shuffled_champion_t > SHUFFLED_T_LIMIT:
            return Outcome("stop", "shuffled-champion-t-above-limit")
    if len(steps) >= PAUSE_AFTER and not any(s.champion_above_null for s in steps[-PAUSE_AFTER:]):
        return Outcome("pause", "no-champion-above-null")
    return Outcome("continue", "none")


def candidate_grid(families, per_family: int) -> list[score_trainer.TrainingConfig]:
    """``per_family`` configs per family, interleaved, cycling REGULARISATION_GRID and seeding where it applies."""
    configs = []
    for i in range(per_family):
        for family in families:
            settings = {"regularisation": REGULARISATION_GRID[i % len(REGULARISATION_GRID)]}
            if "seed" in score_trainer.CONFIG_SETTINGS[family]:
                settings["seed"] = i
            configs.append(score_trainer.training_config(family, **settings))
    return configs


def _finite(value) -> float | None:
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _family_scores(features, panel, min_train, config, hypothesis=SEARCH_HYPOTHESIS) -> pd.Series:
    return score_trainer.build_scores(features, panel, min_train, config=config, hypothesis=hypothesis)[config.family]


def run_search(
    features: pd.DataFrame,
    panel: pd.DataFrame,
    registry: experiment_registry.ExperimentRegistry,
    candidates,
    *,
    data_snapshot_id: str,
    repository_commit: str,
    min_train: int = SEARCH_MIN_TRAIN_MONTHS,
    top_n: int = SEARCH_TOP_N,
    seed: int = SEARCH_SEED,
    hypothesis: str = SEARCH_HYPOTHESIS,
) -> SearchResult:
    """Train, judge and record each candidate in turn until next_step stops or pauses; refusals are SearchRefused."""
    if not search_enabled():
        raise SearchRefused("search-off", f"set {SEARCH_ENV}=1 to run the search loop")
    if os.path.abspath(registry.path) == os.path.abspath(experiment_registry.DEFAULT_REGISTRY_PATH):
        raise SearchRefused("default-registry", f"refusing the default registry {registry.path}; give another file")
    check_window(set(features.index.get_level_values(0)), list(panel.index), hypothesis=hypothesis)
    champion_config, champion_ic = None, None
    steps: list[SearchStep] = []
    net_excess: list[pd.Series] = []
    outcome = Outcome("continue", "none")
    for trial, config in enumerate(candidates, 1):
        scores = _family_scores(features, panel, min_train, config, hypothesis)
        ev = score_evaluator.evaluate(scores, panel, top_n=top_n, hypothesis=hypothesis)
        rng = np.random.default_rng(seed + trial)
        null = shuffled_null(scores, panel, NULL_DRAWS, rng)
        decision = decide_promotion(champion_ic, ev.rank_correlation, null)
        if decision.promoted:
            champion_config, champion_ic = config, ev.rank_correlation
        above_null = champion_ic is not None and float(champion_ic.dropna().mean()) > decision.null_threshold
        shuffled_t = None
        if champion_config is not None:
            shuffled = _family_scores(features, _shuffled_panel(panel, rng), min_train, champion_config, hypothesis)
            shuffled_t = score_evaluator.evaluate(shuffled, panel, top_n=top_n, hypothesis=hypothesis).rank_correlation_t
        net_excess.append(ev.net_excess.rename(trial))
        pbo = None
        if len(net_excess) >= 2:
            try:
                pbo = multi_trial.cscv_pbo(pd.concat(net_excess, axis=1).dropna(), PBO_BLOCKS)
            except multi_trial.MultiTrialRefused:
                pbo = None
        steps.append(
            SearchStep(
                trial=trial,
                family=config.family,
                promoted=decision.promoted,
                reason=decision.reason,
                champion_changed=decision.promoted,
                champion_above_null=above_null,
                pbo=pbo,
                shuffled_champion_t=_finite(shuffled_t),
            )
        )
        outcome = next_step(steps)
        registry.append_trial(
            {
                "hypothesis_id": hypothesis,
                "config_digest": experiment_registry.canonical_digest({"trial": trial, **dataclasses.asdict(config)}),
                "data_snapshot_id": data_snapshot_id,
                "repository_commit": repository_commit,
                "metrics": {
                    "rank_ic_mean": _finite(ev.rank_correlation_mean),
                    "rank_ic_t": _finite(ev.rank_correlation_t),
                    "gap": _finite(decision.gap),
                    "standard_error": _finite(decision.standard_error),
                    "null_threshold": _finite(decision.null_threshold),
                    "pbo": _finite(pbo),
                    "shuffled_champion_t": _finite(shuffled_t),
                    "decision": decision.reason,
                    "outcome": outcome.action,
                    "outcome_reason": outcome.reason,
                    **({} if ev.net_excess_basis is None else {"pbo_benchmark": ev.net_excess_basis}),
                },
                "verdict": "promoted" if decision.promoted else "rejected",
                "format_version": experiment_registry.FORMAT_VERSION,
            }
        )
        if outcome.action != "continue":
            break
    return SearchResult(champion_config, tuple(steps), outcome)


def run_from_store(registry_path, root, families, per_family, *, hypothesis: str = SEARCH_HYPOTHESIS) -> SearchResult:
    """Run the search on the newest saved snapshots, sliced to the window; refusals are SearchRefused."""
    if not search_enabled():
        raise SearchRefused("search-off", f"set {SEARCH_ENV}=1 to run the search loop")
    if registry_path is None:
        raise SearchRefused("registry-missing", "give --registry; the default registry is refused")
    registry = experiment_registry.ExperimentRegistry(registry_path)
    if os.path.abspath(registry.path) == os.path.abspath(experiment_registry.DEFAULT_REGISTRY_PATH):
        raise SearchRefused("default-registry", f"refusing the default registry {registry.path}; give another file")
    try:
        features, panel = score_trainer._load_inputs(root)
    except score_trainer.ScoreTrainerRefused as exc:
        raise SearchRefused("no-inputs", str(exc)) from None
    features, panel = window_inputs(features, panel, hypothesis=hypothesis)
    data_snapshot_id = "+".join(
        str(month_end_returns._newest(source, root))
        for source in (score_trainer.feature_panel.SNAPSHOT_SOURCE, month_end_returns.SNAPSHOT_SOURCE)
    )
    from ai_sema.experiment_runner import _git_commit

    return run_search(
        features,
        panel,
        registry,
        candidate_grid(families or score_trainer.FAMILIES, per_family),
        data_snapshot_id=data_snapshot_id,
        repository_commit=_git_commit(),
        hypothesis=hypothesis,
    )
