"""By-hand, read-only check of the trend book's lookback, volatility window and weight cap without hindsight.

Research only. A fixed grid of settings around the current ones is scored on the first half of the
window alone and one variant is picked there; only then is the second half evaluated, once. The
check fetches nothing, writes nothing, adds no registry record and changes no setting.
"""

from __future__ import annotations

import calendar
import dataclasses
import datetime
import itertools
import math
import statistics

import numpy as np
import pandas as pd

from ai_sema import holdout, month_end_returns, multi_trial, snapshot_store, tsmom, tsmom_backtest

NAME = "trend-settings-check"
# The default window of price months.
DEFAULT_START = "2007-04"
DEFAULT_END = "2026-06"
CURRENT = (tsmom.DEFAULT_LOOKBACK, tsmom.DEFAULT_VOL_WINDOW, tsmom.DEFAULT_WEIGHT_CAP)
# Variants are (lookback, vol_window, weight_cap).
GRID = tuple(itertools.product((6, CURRENT[0], 18), (6, CURRENT[1], 18), (0.10, CURRENT[2], 0.30)))
WARMUP = max(max(lookback, window) for lookback, window, _ in GRID)
PBO_BLOCKS = 8  # not multi_trial.DEFAULT_BLOCKS: 16 blocks means 12,870 splits per run
MIN_HALF_MONTHS = 12
RULE = (
    "keep the current settings unless the picked variant's mean monthly net return on the second half"
    " exceeds theirs by strictly more than one standard error of the monthly return gap"
)


class SettingsCheckRefused(Exception):
    """The check was refused; the message states the reason."""


@dataclasses.dataclass(frozen=True)
class CheckResult:
    first_months: list[str]
    second_months: list[str]
    first: dict[tuple, list[float]]  # variant -> monthly net returns
    second: dict[tuple, list[float]]
    pick: tuple
    gap_mean: float
    gap_se: float
    verdict: str


def _window(start: str, end: str) -> tuple[datetime.date, datetime.date]:
    """The first day of month ``start`` and the last day of month ``end``."""
    days = []
    for month in (start, end):
        try:
            days.append(datetime.date.fromisoformat(f"{month}-01"))
        except ValueError:
            raise SettingsCheckRefused(f"month {month!r} is not YYYY-MM") from None
    first, last = days
    if first > last:
        raise SettingsCheckRefused(f"start {start} is after end {end}")
    return first, last.replace(day=calendar.monthrange(last.year, last.month)[1])


def load_window(start: str, end: str, root) -> tuple[str, pd.DataFrame]:
    """The newest saved trend panel's name and its prices for start..end; the holdout check runs first."""
    first, last = _window(start, end)
    check = holdout.check_crossing(
        holdout.load_holdout_policy(), first, last, tsmom.TSMOM_ETFS, hypothesis=tsmom_backtest.TREND_HYPOTHESIS
    )
    if check.crosses:
        raise SettingsCheckRefused("; ".join(check.reasons))

    name = month_end_returns._newest(tsmom_backtest.SNAPSHOT_SOURCE, root)
    if name is None:
        raise SettingsCheckRefused(f"no saved {tsmom_backtest.SNAPSHOT_SOURCE} snapshot under {root}")
    as_of = name.split(snapshot_store.NAME_SEPARATOR)[1]
    if last.isoformat() > as_of:
        raise SettingsCheckRefused(f"snapshot {name} ends {as_of}, before month {end} is complete")
    try:
        frame = snapshot_store.load_snapshot(name, root)
    except Exception as exc:  # a damaged pickle can raise almost any type
        raise SettingsCheckRefused(f"cannot read snapshot {name}: {type(exc).__name__}") from exc
    etfs = list(tsmom.TSMOM_ETFS)
    if not isinstance(frame, pd.DataFrame) or any(etf not in frame.columns for etf in etfs):
        raise SettingsCheckRefused(f"snapshot {name} is not a trend panel holding every trend book ETF")

    months = frame.index.astype(str)
    prices = frame.loc[(months >= start) & (months <= end), etfs]
    if list(prices.index) != list(pd.period_range(start, end, freq="M").strftime("%Y-%m")):
        raise SettingsCheckRefused(f"snapshot {name} does not hold every month of {start}..{end}")
    # A value that is not a number becomes NaN and is refused below.
    prices = prices.apply(pd.to_numeric, errors="coerce").astype("float64")
    values = prices.to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise SettingsCheckRefused(f"snapshot {name} has a missing or non-positive price in {start}..{end}")
    return name, prices


def _returns(prices: pd.DataFrame) -> dict[tuple, list[float]]:
    """Every variant's monthly net returns after the common warm-up."""
    panel = {etf: prices[etf].tolist() for etf in tsmom.TSMOM_ETFS}
    return {
        v: tsmom.backtest(panel, lookback=v[0], vol_window=v[1], weight_cap=v[2])[WARMUP:]
        for v in GRID
    }


def _sharpe(returns: list[float]) -> float:
    return tsmom_backtest.compute_stats(returns)["sharpe"]


def decide(gap: list[float]) -> tuple[float, float, str]:
    """Mean monthly gap, its standard error and the verdict under RULE."""
    mean = statistics.fmean(gap)
    se = statistics.stdev(gap) / math.sqrt(len(gap))
    return mean, se, "challenger" if se > 0 and mean > se else "keep"


def run_check(prices: pd.DataFrame) -> CheckResult:
    """Pick on the first half alone, then evaluate the second half once."""
    months = list(prices.index)[WARMUP + 1:]  # a return is dated by the month it is earned in
    half = len(months) // 2
    if half < MIN_HALF_MONTHS:
        raise SettingsCheckRefused(f"{len(months)} months after warm-up; need at least {2 * MIN_HALF_MONTHS}")
    # The prices are cut at the first half's last month, so the pick cannot see the second half.
    first = _returns(prices.iloc[: WARMUP + 1 + half])
    pick = max(GRID, key=lambda v: (_sharpe(first[v]), v == CURRENT))
    second = {v: r[half:] for v, r in _returns(prices).items()}
    mean, se, verdict = decide([p - c for p, c in zip(second[pick], second[CURRENT])])
    return CheckResult(months[:half], months[half:], first, second, pick, mean, se, verdict)


def _figures(returns: list[float]) -> str:
    stats = tsmom_backtest.compute_stats(returns)
    return (
        f"sharpe {stats['sharpe']:.3f} mean {statistics.fmean(returns):.5f}"
        f" annual {stats['ann_return']:.3f} drawdown {stats['max_drawdown']:.3f}"
    )


def _label(v: tuple) -> str:
    return f"lookback {v[0]} vol-window {v[1]} cap {v[2]:.2f}"


def render_report(snapshot: str, result: CheckResult) -> list[str]:
    """The report lines; the multiple-trial statistics use first-half returns only."""
    matrix = pd.DataFrame({_label(v): result.first[v] for v in GRID})
    try:
        deflated = multi_trial.deflated_sharpe(matrix)
        pbo = multi_trial.cscv_pbo(matrix, PBO_BLOCKS)
    except multi_trial.MultiTrialRefused as exc:
        raise SettingsCheckRefused(str(exc)) from exc
    pick_t = tsmom_backtest.compute_stats(result.first[result.pick])["t_stat"]
    first, second = result.first_months, result.second_months
    lines = [
        f"{NAME}: read-only evidence; no setting changes whatever the verdict",
        f"snapshot: {snapshot}",
        f"first half: {first[0]}..{first[-1]} ({len(first)} months);"
        f" second half: {second[0]}..{second[-1]} ({len(second)} months)",
        f"split: the first {WARMUP} monthly returns are warm-up and are not scored;"
        " an odd month goes to the second half",
        f"cost: returns are net of {tsmom.DEFAULT_COST:.4f} per unit of turnover",
        f"pick: {_label(result.pick)} (highest first-half sharpe; a tie goes to the current settings)",
    ]
    for v in GRID:
        marks = (" [current]" if v == CURRENT else "") + (" [picked]" if v == result.pick else "")
        lines += [
            _label(v) + marks,
            f"  first half:  {_figures(result.first[v])} deflated-sharpe {deflated[_label(v)]:.3f}",
            f"  second half: {_figures(result.second[v])}",
        ]
    return lines + [
        f"multiple-trial statistics: first-half returns only, trial count {len(GRID)}",
        f"  bonferroni bar {multi_trial.bonferroni_bar(len(GRID)):.3f}; picked variant's first-half t {pick_t:.3f}",
        f"  probability of backtest overfitting {pbo:.3f} ({PBO_BLOCKS} blocks)",
        f"rule: {RULE}",
        "standard error: sample standard deviation of the monthly return gap"
        " divided by the square root of the number of second-half months",
        f"second-half mean monthly gap (picked minus current): {result.gap_mean:.6f}",
        f"second-half standard error of the gap: {result.gap_se:.6f}",
        f"verdict: {result.verdict}",
    ]


def run_from_store(start: str, end: str, root) -> list[str]:
    """Load the newest saved panel, run the check and return the report lines."""
    name, prices = load_window(start, end, root)
    return render_report(name, run_check(prices))
