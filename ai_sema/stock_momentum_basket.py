"""EXPERIMENTAL / UNVALIDATED capped, volatility-scaled, trend-gated stock momentum basket.

Research only: this is not a validated edge and places no orders. The basket is
built from the newest saved month-end universe and return-panel snapshots; this
module reads only those saved snapshots, reads no settings and makes no network
call. The holdout policy is checked before any snapshot is listed or loaded.

Names are ranked by 12-1 momentum (adj_close at M-1 over M-12, minus one), ties
broken by ticker. Weights are inverse 12-month volatility, water-filled under a
per-name and a per-sector cap; whatever the caps leave unallocated is cash. The
gated basket is all cash when the S&P 500 proxy closes month M below the mean of
its 12 month-end closes M-11..M. The ungated baseline always holds at least
MIN_BASELINE_NAMES names.
"""
from __future__ import annotations

import dataclasses
import datetime
import math

import pandas as pd

from ai_sema import holdout, month_end_returns, month_end_universe, snapshot_store
from ai_sema.owner_value_contract import EXPERIMENTAL, UNVALIDATED

HYPOTHESIS = "stock-momentum-basket"
DEFAULT_TOP_N = 20
DEFAULT_NAME_CAP = 0.10
DEFAULT_SECTOR_CAP = 0.30
DEFAULT_BUDGET = 1.0
MIN_BASELINE_NAMES = 5
HISTORY_MONTHS = 12
INDEX_COLUMN = ("adj_close", month_end_returns.PROXY_ROLES[0][0], month_end_returns.SP500_PROXY)
MAX_FILL_ITERATIONS = 1000
FILL_EPS = 1e-12
GATE_STATES = ("open", "closed", "no-index-history")
EXCLUSION_REASONS = ("insufficient-history", "zero-volatility", "delisted")
REFUSAL_REASONS = (
    "missing-month",
    "bad-month",
    "bad-config",
    "holdout-crossing",
    "no-universe",
    "no-panel",
    "month-not-in-snapshot",
)
LABEL = f"{EXPERIMENTAL} / {UNVALIDATED}: not a validated edge"


class BasketRefused(Exception):
    """A basket request was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class BasketConfig:
    top_n: int = DEFAULT_TOP_N
    name_cap: float = DEFAULT_NAME_CAP
    sector_cap: float = DEFAULT_SECTOR_CAP
    budget: float = DEFAULT_BUDGET

    def __post_init__(self) -> None:
        if type(self.top_n) is not int or self.top_n < 1:
            raise BasketRefused("bad-config", f"top_n must be an integer >= 1, got {self.top_n!r}")
        if not 0 < self.name_cap <= 1:
            raise BasketRefused("bad-config", f"name_cap must be in (0, 1], got {self.name_cap!r}")
        if not 0 < self.sector_cap <= 1:
            raise BasketRefused("bad-config", f"sector_cap must be in (0, 1], got {self.sector_cap!r}")
        if not (self.budget > 0 and math.isfinite(self.budget)):
            raise BasketRefused("bad-config", f"budget must be positive and finite, got {self.budget!r}")


@dataclasses.dataclass(frozen=True)
class Basket:
    holdings: tuple[tuple[str, str, float], ...]  # (ticker, sector, weight), rank order, weight > 0
    sector_totals: tuple[tuple[str, float], ...]  # sorted by sector
    cash: float


@dataclasses.dataclass(frozen=True)
class BasketResult:
    month: str
    gate_state: str
    gated: Basket
    baseline: Basket
    excluded: tuple[tuple[str, str], ...]  # (ticker, reason), sorted by ticker


def _labels(month: str) -> list[str]:
    """The 13 'YYYY-MM' labels M-12..M, oldest first."""
    period = pd.Period(month, freq="M")
    return [(period - k).strftime("%Y-%m") for k in range(HISTORY_MONTHS, -1, -1)]


def full_history(panel: pd.DataFrame, month: str, tickers) -> frozenset[str]:
    """The basket's thirteen-month rule: tickers with adj_close > 0 at M-12 and M-1 and a return for every month M-11..M.

    Panel rows after ``month`` are ignored; a ticker with no adj_close or return column is ineligible.
    """
    labels = _labels(month)
    panel = panel[panel.index <= month].reindex(labels)
    role = month_end_returns.STOCK_ROLE
    present = sorted(t for t in set(tickers) if ("adj_close", role, t) in panel.columns and ("return", role, t) in panel.columns)
    if not present:
        return frozenset()
    adj = panel[[("adj_close", role, t) for t in present]].astype(float)
    returns = panel[[("return", role, t) for t in present]].iloc[1:].astype(float)
    ok = (adj.iloc[0] > 0).to_numpy() & (adj.iloc[-2] > 0).to_numpy() & ~returns.isna().any().to_numpy()
    return frozenset(t for t, keep in zip(present, ok) if keep)


def water_fill(
    raw: dict[str, float],
    sectors: dict[str, str],
    budget: float,
    name_cap: float,
    sector_cap: float,
) -> dict[str, float]:
    """Fill weights in proportion to ``raw`` until the budget or every cap binds; never breach a cap."""
    name_limit = name_cap * budget
    sector_limit = sector_cap * budget
    weights = {t: 0.0 for t in raw}
    active = set(raw)
    for _ in range(MAX_FILL_ITERATIONS):
        remaining = budget - sum(weights.values())
        if not active or remaining <= FILL_EPS:
            break
        ordered = sorted(active)
        s = remaining / sum(raw[t] for t in ordered)
        for t in ordered:
            s = min(s, (name_limit - weights[t]) / raw[t])
        totals = _sector_totals(weights, sectors)
        for sector in sorted({sectors[t] for t in ordered}):
            members = [t for t in ordered if sectors[t] == sector]
            s = min(s, (sector_limit - totals.get(sector, 0.0)) / sum(raw[t] for t in members))
        s = max(s, 0.0)
        for t in ordered:
            weights[t] += s * raw[t]
        totals = _sector_totals(weights, sectors)
        for t in ordered:
            if weights[t] >= name_limit - FILL_EPS or totals[sectors[t]] >= sector_limit - FILL_EPS:
                active.discard(t)
    return {t: min(w, name_limit) for t, w in weights.items()}


def _sector_totals(weights: dict[str, float], sectors: dict[str, str]) -> dict[str, float]:
    totals: dict[str, float] = {}
    for t in sorted(weights):
        totals[sectors[t]] = totals.get(sectors[t], 0.0) + weights[t]
    return totals


def _basket(ranked, sectors, inv_vol, n: int, config: BasketConfig) -> Basket:
    chosen = ranked[:n]
    raw = {t: inv_vol[t] for t in chosen}
    weights = water_fill(raw, sectors, config.budget, config.name_cap, config.sector_cap)
    holdings = tuple((t, sectors[t], weights[t]) for t in chosen if weights[t] > 0)
    totals = _sector_totals({t: w for t, _, w in holdings}, sectors)
    return Basket(
        holdings=holdings,
        sector_totals=tuple(sorted(totals.items())),
        cash=config.budget - sum(weights.values()),
    )


def _gate(panel: pd.DataFrame, window: list[str]) -> str:
    if INDEX_COLUMN not in panel.columns:
        return "no-index-history"
    values = panel[INDEX_COLUMN].reindex(window).astype(float)
    if values.isna().any():
        return "no-index-history"
    return "closed" if values.iloc[-1] < values.mean() else "open"


def build_basket(
    universe: pd.DataFrame,
    panel: pd.DataFrame,
    month: str,
    config: BasketConfig,
    *,
    regime_gate: bool = True,
) -> BasketResult:
    """Pure: rank, weight and gate the universe at ``month``; panel rows after ``month`` are ignored."""
    labels = _labels(month)
    panel = panel[panel.index <= month].reindex(labels)
    window = labels[1:]
    rows = universe[universe["month"] == month]
    sectors = {str(r.ticker): str(r.sector) for r in rows.itertuples(index=False)}
    eligible = full_history(panel, month, sectors)
    excluded: list[tuple[str, str]] = []
    momentum: dict[str, float] = {}
    inv_vol: dict[str, float] = {}
    for t in sorted(sectors):
        if t not in eligible:
            excluded.append((t, "insufficient-history"))
            continue
        adj = panel[("adj_close", month_end_returns.STOCK_ROLE, t)].astype(float)
        start, last = adj.loc[labels[0]], adj.loc[labels[-2]]
        returns = panel[("return", month_end_returns.STOCK_ROLE, t)].reindex(window).astype(float)
        del_key = ("delisted", month_end_returns.STOCK_ROLE, t)
        flag = panel.loc[month, del_key] if del_key in panel.columns else False
        if pd.notna(flag) and bool(flag):
            excluded.append((t, "delisted"))
            continue
        vol = float(returns.std(ddof=1))
        if vol == 0 or not math.isfinite(vol):
            excluded.append((t, "zero-volatility"))
            continue
        momentum[t] = float(last / start - 1)
        inv_vol[t] = 1.0 / vol
    ranked = sorted(momentum, key=lambda t: (-momentum[t], t))
    gate_state = _gate(panel, window)
    if gate_state == "open" or not regime_gate:
        gated = _basket(ranked, sectors, inv_vol, config.top_n, config)
    else:
        gated = Basket((), (), config.budget)
    baseline = _basket(ranked, sectors, inv_vol, max(config.top_n, MIN_BASELINE_NAMES), config)
    return BasketResult(month, gate_state, gated, baseline, tuple(sorted(excluded)))


def load_and_build(
    month: str | None,
    config: BasketConfig,
    *,
    root=snapshot_store.DEFAULT_ROOT,
    policy_path=holdout.DEFAULT_POLICY_PATH,
    holdout_exempt: bool = False,
) -> BasketResult:
    """Check the holdout, then build the basket from the newest saved snapshots; refusals are BasketRefused. holdout_exempt=True (the live artifact writer only) skips the crossing refusal."""
    if month is None or month == "":
        raise BasketRefused(
            "missing-month",
            f"pass --month YYYY-MM; reads the newest {month_end_universe.SNAPSHOT_SOURCE} and "
            f"{month_end_returns.SNAPSHOT_SOURCE} snapshots under {root}",
        )
    try:
        parsed = datetime.datetime.strptime(month, "%Y-%m")  # noqa: DTZ007 - label parse only
    except ValueError:
        parsed = None
    if parsed is None or parsed.strftime("%Y-%m") != month:
        raise BasketRefused("bad-month", f"month must be YYYY-MM, got {month!r}")
    period = pd.Period(month, freq="M")
    first = (period - HISTORY_MONTHS).start_time.date()
    last = period.end_time.date()
    check = holdout.check_crossing(
        holdout.load_holdout_policy(policy_path), first, last, [], hypothesis=HYPOTHESIS
    )
    if check.crosses and not holdout_exempt:
        raise BasketRefused("holdout-crossing", "; ".join(check.reasons))
    universe_name = month_end_returns._newest(month_end_universe.SNAPSHOT_SOURCE, root)
    if universe_name is None:
        raise BasketRefused(
            "no-universe",
            f"no {month_end_universe.SNAPSHOT_SOURCE} snapshot under {root}; run universe-snapshot first",
        )
    panel_name = month_end_returns._newest(month_end_returns.SNAPSHOT_SOURCE, root)
    if panel_name is None:
        raise BasketRefused(
            "no-panel",
            f"no {month_end_returns.SNAPSHOT_SOURCE} snapshot under {root}; run return-panel first",
        )
    universe = snapshot_store.load_snapshot(universe_name, root)
    panel = snapshot_store.load_snapshot(panel_name, root)
    if month not in set(universe["month"]) or month not in set(panel.index):
        raise BasketRefused(
            "month-not-in-snapshot", f"{month} is not in {universe_name} and {panel_name}"
        )
    return build_basket(universe, panel, month, config)


def _basket_lines(basket: Basket) -> list[str]:
    lines = [f"  {t} {sector} {w:.6f}" for t, sector, w in basket.holdings] or ["  (all cash)"]
    lines += [f"  sector {name} {total:.6f}" for name, total in basket.sector_totals]
    lines.append(f"  cash {basket.cash:.6f}")
    return lines


def render_result(result: BasketResult, config: BasketConfig) -> str:
    lines = [
        f"stock-basket {result.month}  {LABEL}",
        f"gate: {result.gate_state} ({INDEX_COLUMN[2]} vs its 12-month mean)",
        f"gated basket (top {config.top_n}):",
        *_basket_lines(result.gated),
        f"baseline (ungated top {max(config.top_n, MIN_BASELINE_NAMES)}, HIGH RISK, {LABEL}):",
        *_basket_lines(result.baseline),
    ]
    lines += [f"excluded: {t} {reason}" for t, reason in result.excluded] or ["excluded: none"]
    return "\n".join(lines)
