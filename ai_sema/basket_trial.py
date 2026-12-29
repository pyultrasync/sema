"""EXPERIMENTAL / UNVALIDATED walk-forward development trial of the stock momentum basket.

Research only: this is not a validated edge and places no orders. This module
reads only the universe and return-panel frames it is handed; it reads no
settings and makes no network call.

The basket for realised month m is built at formation month m-1 by
stock_momentum_basket.build_basket, from data dated on or before m-1; only panel
row m is read for the realised returns. Cash earns 0. The budget is fixed at
stock_momentum_basket.DEFAULT_BUDGET.
"""
from __future__ import annotations

import dataclasses
import datetime
import math
import statistics

import pandas as pd

from ai_sema import month_end_returns
from ai_sema import month_end_universe
from ai_sema import stock_momentum_basket as smb

KIND = smb.HYPOTHESIS
CONFIG_KEYS = frozenset({"top_n", "name_cap", "sector_cap", "cost_bps", "delisting_haircut"})
FLOOR_KEY = "min_dollar_volume"
GATE_KEY = "regime_gate"
OPTIONAL_CONFIG_KEYS = frozenset({FLOOR_KEY, GATE_KEY})
DOLLAR_VOLUME_COLUMN = "dollar_volume"
UNIVERSE_COLUMNS = ("month", "ticker", "sector")
MONTHS_PER_YEAR = 12
FINAL_T_THRESHOLD = 2.0
DEFAULT_DRAWDOWN_LIMIT = 0.60
SP_PROXY_ROLE = "sp500-proxy"
FINAL_CONDITIONS = (
    "t_net_excess_vs_equal_weight",
    "net_return_vs_sp500_proxy",
    "sharpe_vs_sp500_proxy",
    "max_drawdown_within_limit",
)


@dataclasses.dataclass(frozen=True)
class TrialConfig:
    basket: smb.BasketConfig
    cost_bps: float
    delisting_haircut: float
    min_dollar_volume: float | None = None  # None: the universe's own floor only
    regime_gate: bool = True


@dataclasses.dataclass(frozen=True)
class TrialMonth:
    month: str
    formation: str
    weights: tuple[tuple[str, float], ...]  # gated basket, sorted by ticker
    benchmark_names: tuple[str, ...]  # sorted
    gross_return: float
    turnover: float
    net_return: float
    benchmark_return: float
    proxy_returns: tuple[tuple[str, float], ...]  # (role, return) in month_end_returns.PROXY_ROLES order


def _number(raw: dict, key: str) -> float:
    value = raw[key]
    if type(value) not in (int, float) or not math.isfinite(value):
        raise ValueError(f"{key} must be a finite number, got {value!r}")
    return float(value)


def parse_config(raw) -> TrialConfig:
    """The trial config for an exact config mapping; raise ValueError on anything else."""
    if not isinstance(raw, dict) or not CONFIG_KEYS <= set(raw) <= CONFIG_KEYS | OPTIONAL_CONFIG_KEYS:
        got = sorted(raw) if isinstance(raw, dict) else type(raw).__name__
        raise ValueError(f"config keys must be {sorted(CONFIG_KEYS)} plus optionally {sorted(OPTIONAL_CONFIG_KEYS)}, got {got}")
    if type(raw["top_n"]) is not int:
        raise ValueError(f"top_n must be an integer, got {raw['top_n']!r}")
    name_cap = _number(raw, "name_cap")
    sector_cap = _number(raw, "sector_cap")
    cost_bps = _number(raw, "cost_bps")
    haircut = _number(raw, "delisting_haircut")
    if cost_bps < 0:
        raise ValueError(f"cost_bps must be >= 0, got {cost_bps!r}")
    if not -1.0 <= haircut <= 0.0:
        raise ValueError(f"delisting_haircut must be in [-1, 0], got {haircut!r}")
    floor = None
    if FLOOR_KEY in raw:
        floor = _number(raw, FLOOR_KEY)
        if floor <= month_end_universe.MIN_DOLLAR_VOLUME:
            raise ValueError(f"{FLOOR_KEY} must exceed the universe floor {month_end_universe.MIN_DOLLAR_VOLUME!r}, got {floor!r}")
    gate = raw.get(GATE_KEY, True)
    if type(gate) is not bool:
        raise ValueError(f"{GATE_KEY} must be true or false, got {gate!r}")
    try:
        basket = smb.BasketConfig(top_n=raw["top_n"], name_cap=name_cap, sector_cap=sector_cap)
    except smb.BasketRefused as exc:
        raise ValueError(exc.detail)
    return TrialConfig(basket, cost_bps, haircut, floor, gate)


def realised_months(start: str, end: str) -> list[str]:
    """The 'YYYY-MM' labels of every month from start's month to end's month."""
    return list(pd.period_range(start[:7], end[:7], freq="M").strftime("%Y-%m"))


def _formation(month: str) -> str:
    return (pd.Period(month, freq="M") - 1).strftime("%Y-%m")


def data_window(start: str, end: str) -> tuple[datetime.date, datetime.date]:
    """Every date the trial reads: the first formation's history through the last realised month."""
    first = (pd.Period(start[:7], freq="M") - 1 - smb.HISTORY_MONTHS).start_time.date()
    last = pd.Period(end[:7], freq="M").end_time.date()
    return first, last


def missing_months(universe: pd.DataFrame, panel: pd.DataFrame, months: list[str]) -> list[str]:
    """Formation months absent from the universe, and formation or realised months absent from the panel."""
    formations = [_formation(m) for m in months]
    return sorted(
        (set(formations) - set(universe["month"]))
        | ((set(formations) | set(months)) - set(panel.index))
    )


def missing_proxy_months(panel: pd.DataFrame, months: list[str]) -> list[str]:
    """Realised months whose index-proxy return is absent or not finite in the panel."""
    missing = set()
    for role, ticker in month_end_returns.PROXY_ROLES:
        key = ("return", role, ticker)
        for m in months:
            if key not in panel.columns or m not in panel.index or not math.isfinite(float(panel.loc[m, key])):
                missing.add(m)
    return sorted(missing)


def missing_dollar_volume(universe: pd.DataFrame, months: list[str]) -> list[str]:
    """Formation months whose universe rows lack a finite dollar volume; every formation month when the column is absent."""
    formations = sorted({_formation(m) for m in months})
    if DOLLAR_VOLUME_COLUMN not in universe.columns:
        return formations
    rows = universe[universe["month"].isin(formations)]
    values = pd.to_numeric(rows[DOLLAR_VOLUME_COLUMN], errors="coerce").astype(float)
    return sorted({str(m) for m in rows.loc[~values.abs().lt(math.inf), "month"]})


def digest_config(raw: dict) -> dict:
    """The config as digested: an explicit regime_gate true digests as if omitted (today's default)."""
    return {k: v for k, v in raw.items() if not (k == GATE_KEY and v is True)}


def _holding_return(panel: pd.DataFrame, month: str, ticker: str, haircut: float) -> float:
    del_key = ("delisted", month_end_returns.STOCK_ROLE, ticker)
    ret_key = ("return", month_end_returns.STOCK_ROLE, ticker)
    if del_key in panel.columns and pd.notna(panel.loc[month, del_key]) and bool(panel.loc[month, del_key]):
        return haircut
    if ret_key not in panel.columns or pd.isna(panel.loc[month, ret_key]):
        return haircut
    return float(panel.loc[month, ret_key])


def walk_forward(
    universe: pd.DataFrame, panel: pd.DataFrame, months: list[str], config: TrialConfig
) -> list[TrialMonth]:
    """One step per realised month; the book starts empty before the first month."""
    if config.min_dollar_volume is not None:
        universe = universe[universe[DOLLAR_VOLUME_COLUMN] >= config.min_dollar_volume]
    steps: list[TrialMonth] = []
    prev: dict[str, float] = {}
    for m in months:
        f = _formation(m)
        result = smb.build_basket(universe, panel, f, config.basket, regime_gate=config.regime_gate)
        weights = {t: w for t, _, w in result.gated.holdings}
        names = tuple(sorted({str(t) for t in universe.loc[universe["month"] == f, "ticker"]}))
        gross = sum(
            weights[t] * _holding_return(panel, m, t, config.delisting_haircut) for t in sorted(weights)
        )
        turnover = sum(
            abs(weights.get(t, 0.0) - prev.get(t, 0.0)) for t in sorted(set(weights) | set(prev))
        )
        net = gross - turnover * config.cost_bps / 10_000
        bench = (
            sum(_holding_return(panel, m, t, config.delisting_haircut) for t in names) / len(names)
            if names
            else 0.0
        )
        proxies = tuple(
            (role, float(panel.loc[m, ("return", role, ticker)])) for role, ticker in month_end_returns.PROXY_ROLES
        )
        steps.append(
            TrialMonth(
                month=m,
                formation=f,
                weights=tuple(sorted(weights.items())),
                benchmark_names=names,
                gross_return=float(gross),
                turnover=float(turnover),
                net_return=float(net),
                benchmark_return=float(bench),
                proxy_returns=proxies,
            )
        )
        prev = weights
    return steps


def compounded_return(returns: list[float]) -> float:
    return float(math.prod(1 + r for r in returns) - 1)


def annualised_sharpe(returns: list[float]) -> float:
    """mean / sample stdev * sqrt(12); 0.0 when fewer than 2 returns or zero stdev."""
    if len(returns) < 2:
        return 0.0
    sd = statistics.stdev(returns)
    if sd == 0:
        return 0.0
    return float(statistics.fmean(returns) / sd * math.sqrt(MONTHS_PER_YEAR))


def max_drawdown(returns: list[float]) -> float:
    """Largest peak-to-trough fall of compounded wealth starting at 1.0, as a fraction >= 0; 0.0 if wealth never falls."""
    wealth = peak = 1.0
    worst = 0.0
    for r in returns:
        wealth *= 1 + r
        peak = max(peak, wealth)
        worst = max(worst, 1 - wealth / peak)
    return float(worst)


def deflated_p_value(returns: list[float], trials: int) -> float:
    """Sidak-deflated one-sided p-value of the Sharpe t-statistic.

    t = annualised_sharpe * sqrt(n / 12) (the monthly mean/stdev t-stat); p = NormalDist().cdf(-t);
    deflated = 1 - (1 - p) ** trials, computed as -expm1(trials * log1p(-p)), which is
    non-decreasing in trials, so more trials never give a stronger (smaller) figure.
    Degenerate series (Sharpe 0.0) give p = 0.5 before deflation.
    """
    if type(trials) is not int or trials < 1:
        raise ValueError(f"trials must be an integer >= 1, got {trials!r}")
    t = annualised_sharpe(returns) * math.sqrt(len(returns) / MONTHS_PER_YEAR)
    p = statistics.NormalDist().cdf(-t)
    if p >= 1.0:
        return 1.0
    return float(-math.expm1(trials * math.log1p(-p)))


def trial_metrics(steps: list[TrialMonth], trials: int) -> dict:
    """Plain-JSON metrics for one registry record.

    Excess figures are compounded-return differences over the development window:
    compounded net return minus the compounded return of the equal-weight benchmark
    or of each index proxy in month_end_returns.PROXY_ROLES.
    """
    turnover = [float(s.turnover) for s in steps]
    net = [float(s.net_return) for s in steps]
    bench = [float(s.benchmark_return) for s in steps]
    metrics = {
        "months": [s.month for s in steps],
        "gross_returns": [float(s.gross_return) for s in steps],
        "net_returns": [float(s.net_return) for s in steps],
        "turnover": turnover,
        "benchmark_returns": [float(s.benchmark_return) for s in steps],
        "net_return": float(math.prod(1 + s.net_return for s in steps) - 1),
        "mean_turnover": float(sum(turnover) / len(steps)) if steps else 0.0,
        "trials": int(trials),
        "sharpe": annualised_sharpe(net),
        "max_drawdown": max_drawdown(net),
        "excess_vs_equal_weight": compounded_return(net) - compounded_return(bench),
        "deflated_p_value": deflated_p_value(net, int(trials)),
    }
    for role, _ in month_end_returns.PROXY_ROLES:
        metrics[f"excess_vs_{role}"] = compounded_return(net) - compounded_return(
            [dict(s.proxy_returns)[role] for s in steps]
        )
    return metrics


def one_sided_t(values: list[float]) -> float:
    """mean / (sample stdev / sqrt(n)), tested one-sided for a mean above 0; 0.0 when fewer than 2 values or zero stdev."""
    if len(values) < 2:
        return 0.0
    sd = statistics.stdev(values)
    if sd == 0:
        return 0.0
    return float(statistics.fmean(values) / (sd / math.sqrt(len(values))))


def final_verdict(steps: list[TrialMonth], drawdown_limit: float) -> dict:
    """The pre-declared final-test verdict over FINAL_CONDITIONS; 'pass' only when every condition passes.

    t is on the per-month net excess (net_return - benchmark_return) over equal weight. Net return, Sharpe
    and drawdown reuse compounded_return, annualised_sharpe and max_drawdown on the net series, against the
    SP_PROXY_ROLE proxy series or the drawdown limit.
    """
    net = [float(s.net_return) for s in steps]
    excess = [float(s.net_return) - float(s.benchmark_return) for s in steps]
    sp = [float(dict(s.proxy_returns)[SP_PROXY_ROLE]) for s in steps]
    measured = (
        (one_sided_t(excess), FINAL_T_THRESHOLD),
        (compounded_return(net), compounded_return(sp)),
        (annualised_sharpe(net), annualised_sharpe(sp)),
        (max_drawdown(net), float(drawdown_limit)),
    )
    conditions = {}
    for name, (value, threshold) in zip(FINAL_CONDITIONS, measured):
        passed = value <= threshold if name == FINAL_CONDITIONS[-1] else value >= threshold
        conditions[name] = {"value": float(value), "threshold": float(threshold), "passed": bool(passed)}
    return {
        "conditions": conditions,
        "drawdown_limit": float(drawdown_limit),
        "verdict": "pass" if all(c["passed"] for c in conditions.values()) else "fail",
    }
