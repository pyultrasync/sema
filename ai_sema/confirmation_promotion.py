"""Promote one search champion configuration to the 2013-2017 confirmation block, by hand.

Research only. On by default with no setting. A promotion trains one
TrainingConfig walk-forward on formation months TRAIN_FIRST..BLOCK_FORMATION_LAST
(returns through RETURN_LAST) and evaluates it on the confirmation block's
formation months BLOCK_FORMATION_FIRST..BLOCK_FORMATION_LAST only.

The programme budget is BUDGET promotions. A configuration already promoted is
refused, and so is a request once the budget is spent; both refusals happen
before any snapshot load, training or write. The multiple-trial bar counts the
BASKET_TRIALS stock-momentum-basket development trials plus the promotions made,
the current one included.

Each promotion writes one ordinary format-version-1 record through
ExperimentRegistry.append; its metrics carry READ_BLOCK_KEY = BLOCK, which
block_reads lists. This module never calls search_loop.check_window and never
changes the search window: the search loop still refuses every 2013-2017 month.
No network.
"""
from __future__ import annotations

import dataclasses

import pandas as pd

from ai_sema import (
    experiment_registry,
    month_end_returns,
    multi_trial,
    score_evaluator,
    score_trainer,
    search_loop,
)

NAME = "confirmation-promote"
HYPOTHESIS = "confirmation-promotion"
BLOCK = f"{search_loop.SEALED_FIRST}..{search_loop.SEALED_LAST}"  # "2013-01..2017-12"
READ_BLOCK_KEY = "read_block"
TRAIN_FIRST = search_loop.FORMATION_FIRST
BLOCK_FORMATION_FIRST = search_loop.SEALED_FIRST
BLOCK_FORMATION_LAST = "2017-11"  # literal; never read from a setting or argument
RETURN_LAST = search_loop.SEALED_LAST
BUDGET = 6  # literal; promotions allowed across the programme
BASKET_TRIALS = 13  # literal; the 13 stock-momentum-basket development trials
REFUSAL_REASONS = ("budget-exhausted", "duplicate-config", "no-inputs", "snapshot-lacks-data")


class PromotionRefused(Exception):
    """A promotion was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class PromotionResult:
    record_id: str
    run_id: str
    config_digest: str
    promotion: int
    trial_count: int
    bar: float
    months: tuple[str, ...]
    rank_ic_mean: float | None
    rank_ic_t: float | None
    verdict: str


@dataclasses.dataclass(frozen=True)
class BlockRead:
    record_id: str
    hypothesis_id: str
    config_digest: str
    read_block: bool


def _config_dict(config: score_trainer.TrainingConfig) -> dict:
    return {**dataclasses.asdict(config), "features": list(config.features)}


def config_identity(config: score_trainer.TrainingConfig) -> str:
    """The configuration's own digest: no trial counter, so a repeat request is recognised."""
    return experiment_registry.canonical_digest(_config_dict(config))


def check_request(registry: experiment_registry.ExperimentRegistry, config) -> tuple[str, int]:
    """(digest, promotions made); refuses a duplicate configuration, then an exhausted budget. Reads only."""
    made = [r for r in registry.records() if r.hypothesis_id == HYPOTHESIS]
    digest = config_identity(config)
    if any(r.config_digest == digest for r in made):
        raise PromotionRefused("duplicate-config", f"configuration {digest[:12]} already promoted to {BLOCK}")
    if len(made) >= BUDGET:
        raise PromotionRefused("budget-exhausted", f"confirmation budget of {BUDGET} promotions exhausted")
    return digest, len(made)


def block_inputs(features: pd.DataFrame, panel: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Features with formation months TRAIN_FIRST..BLOCK_FORMATION_LAST and panel rows through RETURN_LAST."""
    level = features.index.get_level_values(0).astype(str)
    kept = features[(level >= TRAIN_FIRST) & (level <= BLOCK_FORMATION_LAST)]
    rows = panel.index.astype(str)
    panel = panel[rows <= RETURN_LAST]
    if not any(m >= BLOCK_FORMATION_FIRST for m in set(kept.index.get_level_values(0).astype(str))):
        raise PromotionRefused(
            "no-inputs", f"feature panel has no formation month in {BLOCK_FORMATION_FIRST}..{BLOCK_FORMATION_LAST}"
        )
    return kept, panel


def promote(
    features: pd.DataFrame,
    panel: pd.DataFrame,
    registry: experiment_registry.ExperimentRegistry,
    config: score_trainer.TrainingConfig,
    *,
    data_snapshot_id: str,
    repository_commit: str,
) -> PromotionResult:
    """Check the request, train, evaluate on the block and write one record; refusals write nothing."""
    digest, made = check_request(registry, config)
    features, panel = block_inputs(features, panel)
    scores = score_trainer.build_scores(features, panel, search_loop.SEARCH_MIN_TRAIN_MONTHS, config=config)[config.family]
    scores = scores.dropna()
    level = scores.index.get_level_values(0).astype(str)
    block = scores[(level >= BLOCK_FORMATION_FIRST) & (level <= BLOCK_FORMATION_LAST)]
    if block.empty:
        raise PromotionRefused(
            "snapshot-lacks-data", f"no scored formation month in {BLOCK_FORMATION_FIRST}..{BLOCK_FORMATION_LAST}"
        )
    months = tuple(sorted(set(block.index.get_level_values(0).astype(str))))
    ev = score_evaluator.evaluate(block, panel, top_n=search_loop.SEARCH_TOP_N)
    promotion = made + 1
    k = BASKET_TRIALS + promotion
    bar = multi_trial.bonferroni_bar(k)
    t = search_loop._finite(ev.rank_correlation_t)
    rank_ic_mean = search_loop._finite(ev.rank_correlation_mean)
    verdict = "clears-bar" if t is not None and t >= bar else "below-bar"
    run_id = experiment_registry.canonical_digest(
        {
            "config_digest": digest,
            "data_snapshot_id": data_snapshot_id,
            "repository_commit": repository_commit,
            "promotion": promotion,
        }
    )[:12]
    record_id = registry.append(
        {
            "hypothesis_id": HYPOTHESIS,
            "config_digest": digest,
            "data_snapshot_id": data_snapshot_id,
            "repository_commit": repository_commit,
            "metrics": {
                READ_BLOCK_KEY: BLOCK,
                "run_id": run_id,
                "config": _config_dict(config),
                "promotion": promotion,
                "budget": BUDGET,
                "trial_count": k,
                "bar": bar,
                "formation_first": months[0],
                "formation_last": months[-1],
                "rank_ic_mean": rank_ic_mean,
                "rank_ic_t": t,
                "net_excess_mean": search_loop._finite(ev.net_excess_mean),
            },
            "verdict": verdict,
            "format_version": experiment_registry.FORMAT_VERSION,
        }
    )
    return PromotionResult(record_id, run_id, digest, promotion, k, bar, months, rank_ic_mean, t, verdict)


def run_from_store(registry_path, root, config: score_trainer.TrainingConfig) -> PromotionResult:
    """Promote ``config`` on the newest saved snapshots; the request is checked before any snapshot is loaded."""
    registry = experiment_registry.ExperimentRegistry(registry_path)
    check_request(registry, config)
    try:
        features, panel = score_trainer._load_inputs(root)
    except score_trainer.ScoreTrainerRefused as exc:
        reason = exc.reason if exc.reason in REFUSAL_REASONS else "snapshot-lacks-data"
        raise PromotionRefused(reason, exc.detail) from None
    data_snapshot_id = "+".join(
        str(month_end_returns._newest(source, root))
        for source in (score_trainer.feature_panel.SNAPSHOT_SOURCE, month_end_returns.SNAPSHOT_SOURCE)
    )
    from ai_sema.experiment_runner import _git_commit

    return promote(
        features, panel, registry, config, data_snapshot_id=data_snapshot_id, repository_commit=_git_commit()
    )


def block_reads(registry: experiment_registry.ExperimentRegistry) -> tuple[BlockRead, ...]:
    """Every record in file order, flagged by whether it read BLOCK; read-only, opens no lock."""
    return tuple(
        BlockRead(r.record_id, r.hypothesis_id, r.config_digest, r.metrics.get(READ_BLOCK_KEY) == BLOCK)
        for r in registry.records()
    )
