"""Single-trial evaluation of one saved (month, ticker) score series against the return panel.

Research only. Pure functions: one setting, COSTED_BENCHMARK_ENV (a named hypothesis reads
score_trainer.second_block_open), no I/O, no network, no registry
write and no randomness.

Conventions:

- The realised month is the formation month + 1.
- Each (month, ticker) holding return is score_trainer.holding_returns, which
  applies delisting.DEFAULT_DELIST_RETURN (-0.30) to a delisted flag, a missing
  return or an absent ticker, exactly as basket_trial._holding_return.
- The universe for a formation month is the tickers with a non-NaN score.
- Spearman is the Pearson correlation of average ranks (pandas
  rank(method="average")) of score vs holding return; a month with fewer than
  2 names or zero rank variance gives NaN.
- Mean and t use the non-NaN months; t = mean / (std(ddof=1) / sqrt(n)), NaN
  when n < 2 or std == 0.
- Sub-periods filter on the formation month, both ends inclusive.
- Top-N is the first min(top_n, k) names sorted by (-score, ticker), equal weight.
- The benchmark is the equal-weight mean over the whole universe, and the
  benchmark also takes the -30% haircut, matching basket_trial.walk_forward.
- Turnover is the sum over tickers of |w_m - w_prev| on target weights; the
  book starts empty, so first-month turnover is from cash (=1.0), matching
  basket_trial.walk_forward.
- Cost = turnover * cost_bps / 10_000. Net excess = gross - cost - benchmark.
- COSTED_BENCHMARK_ENV (on unless set to an off value 0/false/no/off; unset or blank is on; other values refused): the benchmark is charged its own cost, computed from its equal-weight target-weight turnover under the same convention and cost_bps. Net excess becomes gross - cost - (benchmark - benchmark cost), and net_excess_basis = COSTED_BENCHMARK_LABEL. Off: net_excess_basis is None and net excess is gross - cost - benchmark.
- index_context is CONTEXT ONLY: the SP_PROXY_ROLE proxy's compounded return and annualised Sharpe (basket_trial.compounded_return / annualised_sharpe, zero risk-free, sqrt(12)) over the realised months of the trial's formation months. It is not part of TrialEvaluation and no bar or promotion decision reads it.
- ungated_alpha is UNGATED: the monthly OLS intercept (with its t, standard OLS SE, residual variance on n-2 dof) of basket_net (gross - own cost) on costed_benchmark (benchmark - its own turnover cost), always costed whatever COSTED_BENCHMARK_ENV says; no bar or promotion decision reads it.
"""
from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import pandas as pd

from ai_sema import basket_trial, month_end_returns, score_trainer, tsmom_backtest

REALISED_CAP = score_trainer.REALISED_CAP
DEFAULT_COST_BPS = 20.0
DEFAULT_SUB_PERIODS = {
    "2004-06": ("2004-01", "2006-12"),
    "2007-09": ("2007-01", "2009-12"),
    "2010-12": ("2010-01", "2012-12"),
}
REFUSAL_REASONS = ("bad-input", "cap-crossing", "snapshot-lacks-data", "setting-invalid")
COSTED_BENCHMARK_ENV = "AI_SEMA_SCORE_COSTED_BENCHMARK"
COSTED_BENCHMARK_LABEL = "costed-benchmark"
UNGATED_MIN_MONTHS = 3  # OLS with intercept needs n - 2 >= 1 residual degrees of freedom
UNGATED_TOLERANCE = 1e-18  # benchmark sum of squared deviations or residual variance at or below this is zero


class EvaluationRefused(Exception):
    """An evaluation was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class TrialEvaluation:
    """Per-month series are indexed by formation month."""

    rank_correlation: pd.Series
    rank_correlation_mean: float
    rank_correlation_t: float
    sub_period_means: dict[str, float]
    gross_excess: pd.Series
    net_excess: pd.Series
    net_excess_mean: float
    turnover: pd.Series
    mean_turnover: float
    net_excess_basis: str | None = None  # COSTED_BENCHMARK_LABEL when the benchmark is charged its turnover cost; labels net_excess, net_excess_mean and everything built from them
    basket_net: pd.Series | None = None  # gross - own turnover cost per formation month; read only by ungated_alpha
    costed_benchmark: pd.Series | None = None  # equal-weight benchmark - its own turnover cost, computed whatever COSTED_BENCHMARK_ENV says; read only by ungated_alpha


def _check(scores, panel, top_n, hypothesis=None) -> None:
    """Refuse bad inputs, a cap crossing or a missing realised row before anything is computed."""
    if not isinstance(scores, pd.Series):
        raise EvaluationRefused("bad-input", f"scores must be a pandas Series, got {type(scores).__name__}")
    if not isinstance(scores.index, pd.MultiIndex) or scores.index.nlevels != 2:
        raise EvaluationRefused("bad-input", "scores index must be a 2-level (month, ticker) MultiIndex")
    if not isinstance(top_n, int) or isinstance(top_n, bool) or top_n < 1:
        raise EvaluationRefused("bad-input", f"top_n must be an int >= 1, got {top_n!r}")
    if not isinstance(getattr(panel, "columns", None), pd.MultiIndex):
        raise EvaluationRefused("bad-input", "panel columns must be a MultiIndex")
    months = sorted(set(scores.index.get_level_values(0)))
    try:
        score_trainer.check_cap(months, hypothesis=hypothesis)
    except score_trainer.ScoreTrainerRefused as exc:
        raise EvaluationRefused(exc.reason, exc.detail) from None
    rows = set(panel.index)
    for m in months:
        r = score_trainer._realised(m)
        if r not in rows:
            raise EvaluationRefused("snapshot-lacks-data", f"return panel has no row for realised month {r}")


def _t_stat(values: pd.Series) -> float:
    clean = values.dropna()
    n = len(clean)
    if n < 2:
        return math.nan
    std = float(clean.std(ddof=1))
    if std == 0:
        return math.nan
    return float(clean.mean()) / (std / math.sqrt(n))


def _spearman(score: pd.Series, ret: pd.Series) -> float:
    if len(score) < 2:
        return math.nan
    a = score.rank(method="average").to_numpy(dtype="float64")
    b = ret.rank(method="average").to_numpy(dtype="float64")
    a = a - a.mean()
    b = b - b.mean()
    denom = math.sqrt(float(np.dot(a, a)) * float(np.dot(b, b)))
    if denom == 0:
        return math.nan
    return float(np.dot(a, b)) / denom


def _mean(values: pd.Series) -> float:
    clean = values.dropna()
    return float(clean.mean()) if len(clean) else math.nan


def _turnover(weights: dict[str, float], prev: dict[str, float]) -> float:
    return sum(abs(weights.get(t, 0.0) - prev.get(t, 0.0)) for t in sorted(set(weights) | set(prev)))


def costed_benchmark_on() -> bool:
    """True unless COSTED_BENCHMARK_ENV is an explicit off value; unset or blank is the on default (recorded as net_excess_basis = COSTED_BENCHMARK_LABEL); any other value is refused as setting-invalid."""
    raw = os.environ.get(COSTED_BENCHMARK_ENV, "")
    value = raw.strip().lower()
    if value == "" or value in tsmom_backtest._STORE_ON_VALUES:
        return True
    if value in score_trainer.SETTING_OFF_VALUES:
        return False
    allowed = sorted(tsmom_backtest._STORE_ON_VALUES | score_trainer.SETTING_OFF_VALUES)
    raise EvaluationRefused("setting-invalid", f"{COSTED_BENCHMARK_ENV} must be one of {allowed}, got {raw!r}")


def evaluate(
    scores: pd.Series,
    panel: pd.DataFrame,
    *,
    top_n: int,
    sub_periods: dict[str, tuple[str, str]] | None = None,
    cost_bps: float = DEFAULT_COST_BPS,
    hypothesis: str | None = None,
) -> TrialEvaluation:
    """Rank correlation, top-N excess return and turnover of one score series; refusals are EvaluationRefused."""
    _check(scores, panel, top_n, hypothesis)
    costed = costed_benchmark_on()
    scores = scores.dropna().sort_index()
    returns = score_trainer.holding_returns(scores.to_frame("score"), panel)
    months = sorted(set(scores.index.get_level_values(0)))
    ic, gross_excess, net_excess, turnover = {}, {}, {}, {}
    basket_net, costed_bench = {}, {}
    prev: dict[str, float] = {}
    prev_bench: dict[str, float] = {}
    for m in months:
        score_m = scores.xs(m, level=0)
        ret_m = returns.xs(m, level=0)
        tickers = sorted(score_m.index)
        score_m, ret_m = score_m.loc[tickers], ret_m.loc[tickers]
        ic[m] = _spearman(score_m, ret_m)
        ranked = sorted(tickers, key=lambda t: (-float(score_m[t]), t))
        held = ranked[: min(top_n, len(ranked))]
        weights = {t: 1.0 / len(held) for t in held}
        gross = sum(weights[t] * float(ret_m[t]) for t in sorted(weights))
        bench = sum(float(ret_m[t]) for t in tickers) / len(tickers)
        traded = _turnover(weights, prev)
        cost = traded * cost_bps / 10_000
        bench_weights = {t: 1.0 / len(tickers) for t in tickers}
        gross_excess[m] = gross - bench
        bench_cost = _turnover(bench_weights, prev_bench) * cost_bps / 10_000
        if costed:
            net_excess[m] = gross - cost - (bench - bench_cost)
        else:
            net_excess[m] = gross - cost - bench
        basket_net[m] = gross - cost
        costed_bench[m] = bench - bench_cost
        turnover[m] = traded
        prev = weights
        prev_bench = bench_weights
    ic_series = pd.Series(ic, index=months, dtype="float64")
    periods = DEFAULT_SUB_PERIODS if sub_periods is None else sub_periods
    sub_means = {}
    for name, (first, last) in periods.items():
        inside = [m for m in months if first <= m <= last]
        sub_means[name] = _mean(ic_series.loc[inside])
    net_series = pd.Series(net_excess, index=months, dtype="float64")
    turnover_series = pd.Series(turnover, index=months, dtype="float64")
    return TrialEvaluation(
        rank_correlation=ic_series,
        rank_correlation_mean=_mean(ic_series),
        rank_correlation_t=_t_stat(ic_series),
        sub_period_means=sub_means,
        gross_excess=pd.Series(gross_excess, index=months, dtype="float64"),
        net_excess=net_series,
        net_excess_mean=_mean(net_series),
        turnover=turnover_series,
        mean_turnover=_mean(turnover_series),
        net_excess_basis=COSTED_BENCHMARK_LABEL if costed else None,
        basket_net=pd.Series(basket_net, index=months, dtype="float64"),
        costed_benchmark=pd.Series(costed_bench, index=months, dtype="float64"),
    )


def index_context(formation_months, panel: pd.DataFrame) -> tuple[float | None, float | None]:
    """CONTEXT ONLY (return, sharpe) of the basket_trial.SP_PROXY_ROLE proxy over the realised months of ``formation_months``.

    Both are None when the proxy return column is absent or any realised month lacks a row or a finite value;
    gaps are never filled. Sharpe is None with fewer than 2 months. No bar or promotion decision reads this.
    """
    role = basket_trial.SP_PROXY_ROLE
    key = ("return", role, dict(month_end_returns.PROXY_ROLES)[role])
    months = [score_trainer._realised(m) for m in sorted(set(formation_months))]
    if not months or key not in panel.columns:
        return None, None
    values = []
    for m in months:
        value = float(panel.loc[m, key]) if m in panel.index else math.nan
        if not math.isfinite(value):
            return None, None
        values.append(value)
    sharpe = basket_trial.annualised_sharpe(values) if len(values) >= 2 else None
    return basket_trial.compounded_return(values), sharpe


def ungated_alpha(basket_net: pd.Series, benchmark: pd.Series) -> tuple[float | None, float | None, str | None]:
    """UNGATED (alpha, t, None) of OLS basket_net = a + b*benchmark + e, or (None, None, reason). No bar or promotion decision reads it."""
    joined = pd.concat([basket_net, benchmark], axis=1, join="inner").dropna()
    y = joined.iloc[:, 0].to_numpy(dtype="float64")
    x = joined.iloc[:, 1].to_numpy(dtype="float64")
    n = len(x)
    if n < UNGATED_MIN_MONTHS:
        return None, None, f"too few months (n={n}, need >= {UNGATED_MIN_MONTHS})"
    xbar, ybar = float(np.mean(x)), float(np.mean(y))
    sxx = float(np.sum((x - xbar) ** 2))
    if sxx <= UNGATED_TOLERANCE:
        return None, None, "zero benchmark variance"
    beta = float(np.sum((x - xbar) * (y - ybar))) / sxx
    alpha = ybar - beta * xbar
    resid = y - alpha - beta * x
    s2 = float(np.sum(resid**2)) / (n - 2)
    if s2 <= UNGATED_TOLERANCE:
        return None, None, "zero residual variance"
    se = math.sqrt(s2 * (1.0 / n + xbar**2 / sxx))
    return float(alpha), float(alpha / se), None
