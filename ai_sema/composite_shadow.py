"""Read-only shadow stage: unfitted equal-weight composite vs the momentum input, the learned-ranker kill test.

Research only. Nothing is fitted: every input direction is a literal fixed in advance. The stage
reads no setting, writes no registry, records no trial count and places no trade. The block is
bounded by the search_loop.SECOND_BLOCK literals and not by score_trainer.SECOND_BLOCK_ENV, and no
month in search_loop.SEALED_FIRST..SEALED_LAST is read.
"""

from __future__ import annotations

import dataclasses
import math

import pandas as pd

from ai_sema import feature_panel, score_evaluator, score_trainer, search_loop

NAME = "composite-shadow"
BLOCK = search_loop.SECOND_BLOCK  # (formation first, formation last, return first, return last)
MOMENTUM = "momentum"
DIRECTIONS = {  # fixed in advance; never derived from data
    "momentum": 1,  # stock_momentum_basket ranks 12-1 momentum descending
    "reversal": -1,  # short-term reversal: recent losers score positive
    "volatility": -1,  # stock_momentum_basket weights by inverse volatility
    "drawdown": 1,  # stated constant: nearer the 12-month high ranks higher
    "size_proxy": -1,  # stated constant: smaller ranks higher
    "liquidity_proxy": -1,  # stated constant: less liquid ranks higher
}
STOP_RULE = (
    "stop the learned-ranker track unless the equal-weight composite's mean monthly rank correlation"
    " is strictly above the momentum input's alone over the same months"
)
SCOPE = "the learned-ranker track only; not confirmation promotion"
VERDICTS = ("stop", "continue")
REFUSAL_REASONS = ("month-malformed", "window-crossing", "no-inputs", "snapshot-lacks-data")


class ShadowRefused(Exception):
    """A shadow run was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class ShadowResult:
    months: tuple[str, ...]
    composite_ic: pd.Series
    momentum_ic: pd.Series
    composite_mean: float
    momentum_mean: float
    verdict: str


def check_months(months) -> None:
    """Refuse a malformed month, a sealed month or a formation month outside the second block."""
    for m in months:
        if not feature_panel._well_formed(m):
            raise ShadowRefused("month-malformed", f"month {m!r} is not YYYY-MM")
    for m in sorted(months):
        if search_loop.SEALED_FIRST <= m <= search_loop.SEALED_LAST:
            raise ShadowRefused(
                "window-crossing",
                f"month {m} inside the sealed block {search_loop.SEALED_FIRST}..{search_loop.SEALED_LAST}",
            )
        elif m < BLOCK[0] or m > BLOCK[1]:
            raise ShadowRefused(
                "window-crossing", f"formation month {m} outside the second block {BLOCK[0]}..{BLOCK[1]}"
            )


def composite(features: pd.DataFrame, directions=DIRECTIONS) -> pd.Series:
    """Equal-weight mean of the signed inputs; NaN where any named input is missing."""
    cols = list(directions)
    signs = pd.Series(directions, dtype="float64")[cols]
    return (features[cols] * signs).mean(axis=1, skipna=False).rename("score")


def monthly_rank_correlation(scores: pd.Series, returns: pd.Series, months) -> pd.Series:
    """Per-month Spearman rank correlation of score against holding return, tickers sorted."""
    ic = {}
    for m in months:
        s = scores.xs(m, level=0)
        r = returns.xs(m, level=0)
        tickers = sorted(s.index)
        ic[m] = score_evaluator._spearman(s.loc[tickers], r.loc[tickers])
    return pd.Series(ic, index=list(months), dtype="float64")


def verdict(composite_mean: float, momentum_mean: float) -> str:
    """'continue' only when both means are finite and the composite's is strictly higher."""
    if math.isfinite(composite_mean) and math.isfinite(momentum_mean) and composite_mean > momentum_mean:
        return "continue"
    return "stop"


def run_shadow(features, panel, months=()) -> ShadowResult:
    """Score the composite and the momentum input on identical complete rows inside the block."""
    check_months(months)
    first, last, return_first, return_last = BLOCK
    level = features.index.get_level_values(0)
    present = sorted({m for m in level if first <= m <= last})
    wanted = sorted(set(months)) or present
    if not wanted:
        raise ShadowRefused("no-inputs", f"feature panel has no formation month in {first}..{last}")
    lacking = [m for m in wanted if m not in present]
    if lacking:
        raise ShadowRefused("snapshot-lacks-data", f"feature panel has no rows for month {lacking[0]}")
    rows = features[level.isin(wanted)][list(feature_panel.FEATURES)]
    rows = rows[rows.notna().all(axis=1)].sort_index()
    if rows.empty:
        raise ShadowRefused("no-inputs", "no row has every input present")
    block_panel = panel.loc[[r for r in panel.index if return_first <= r <= return_last]]
    try:
        returns = score_trainer.holding_returns(rows, block_panel)
    except score_trainer.ScoreTrainerRefused as exc:
        raise ShadowRefused("snapshot-lacks-data", exc.detail) from None
    used = sorted(set(rows.index.get_level_values(0)))
    comp_ic = monthly_rank_correlation(composite(rows), returns, used)
    mom_ic = monthly_rank_correlation(composite(rows, {MOMENTUM: DIRECTIONS[MOMENTUM]}), returns, used)
    cm = score_evaluator._mean(comp_ic)
    mm = score_evaluator._mean(mom_ic)
    return ShadowResult(tuple(used), comp_ic, mom_ic, cm, mm, verdict(cm, mm))


def run_from_store(root, months=()) -> ShadowResult:
    """check_months, then load the newest saved feature and return snapshots and run the shadow."""
    check_months(months)
    try:
        features, panel = score_trainer._load_inputs(root)
    except score_trainer.ScoreTrainerRefused as exc:
        if exc.reason in REFUSAL_REASONS:
            raise ShadowRefused(exc.reason, exc.detail) from None
        raise ShadowRefused("snapshot-lacks-data", f"{exc.reason}: {exc.detail}") from None
    return run_shadow(features, panel, months)


def render_report(result: ShadowResult) -> list[str]:
    lines = [
        f"{NAME}: learned-ranker kill test (shadow; read-only, nothing fitted, no registry write, no trial count, no trade)",
        f"block: formation {BLOCK[0]}..{BLOCK[1]}, returns to {BLOCK[3]}",
    ]
    lines += [f"input {name} direction {DIRECTIONS[name]:+d}" for name in feature_panel.FEATURES]
    lines += [
        f"months: {len(result.months)} ({result.months[0]}..{result.months[-1]})",
        f"composite mean rank correlation: {result.composite_mean:.6f}",
        f"momentum mean rank correlation: {result.momentum_mean:.6f}",
        f"stop rule: {STOP_RULE}",
        f"scope: {SCOPE}",
        f"verdict: {result.verdict}",
    ]
    return lines
