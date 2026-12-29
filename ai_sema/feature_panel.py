"""Leak-safe month-end feature panel built offline from saved snapshots.

For every formation month up to an end month, each stock in that month's own
us-month-end-universe rows gets six cross-sectional percentile ranks computed
from the newest saved us-month-end-universe and us-month-end-return-panel
snapshots. Every window ends at the formation month, so no later price, return,
universe row or delisting date can change a month's features. size_proxy and
liquidity_proxy are proxies from the unadjusted price and traded value, because
market value is not stored.

Months from the start of the stock-momentum-basket reserved period (read from
holdout_policy.json) are refused until that hypothesis's final evaluation is
recorded. The result is always saved to the snapshot store. The only setting this module reads is
AI_SEMA_LEARNING_BASKET_ELIGIBILITY (off by default; when on, only names passing the basket's thirteen-month rule are kept); it makes
no network calls.
"""
from __future__ import annotations

import datetime
import os

import pandas as pd

from ai_sema import (
    basket_trial,
    experiment_runner,
    holdout,
    month_end_returns,
    month_end_universe,
    snapshot_store,
    stock_momentum_basket,
    tsmom_backtest,
)
from ai_sema.experiment_registry import ExperimentRegistry

SNAPSHOT_SOURCE = "us-month-end-feature-panel"
FEATURES = ("momentum", "reversal", "volatility", "drawdown", "size_proxy", "liquidity_proxy")
INDEX_NAMES = ("month", "ticker")
LOOKBACK_MONTHS = 12
UNIVERSE_COLUMNS = ("month", "ticker", "close_unadj", "dollar_volume")
REFUSAL_REASONS = (
    "month-malformed",
    "holdout-locked",
    "no-inputs",
    "snapshot-lacks-data",
    "snapshot-exists",
)
ELIGIBILITY_ENV = "AI_SEMA_LEARNING_BASKET_ELIGIBILITY"
ELIGIBILITY_ATTR = "eligibility_rule"
UNIVERSE_RULE = "universe-month"  # old rule: every universe name of the month
BASKET_RULE = "basket-thirteen-month"  # stock_momentum_basket.full_history
ELIGIBILITY_RULES = (UNIVERSE_RULE, BASKET_RULE)


def eligibility_setting() -> str:
    """BASKET_RULE only when ELIGIBILITY_ENV is one of tsmom_backtest._STORE_ON_VALUES (case-insensitive); else UNIVERSE_RULE."""
    on = os.environ.get(ELIGIBILITY_ENV, "").strip().lower() in tsmom_backtest._STORE_ON_VALUES
    return BASKET_RULE if on else UNIVERSE_RULE


def eligibility_rule(frame) -> str:
    """The rule recorded on a feature panel or score result; a frame saved without it reads as UNIVERSE_RULE."""
    rule = frame.attrs.get(ELIGIBILITY_ATTR, UNIVERSE_RULE)
    if rule not in ELIGIBILITY_RULES:
        raise ValueError(f"unknown eligibility rule: {rule!r}")
    return rule


def eligible_mask(index: pd.MultiIndex, panel: pd.DataFrame) -> list[bool]:
    """True for each (month, ticker) the basket's thirteen-month rule keeps at that month."""
    months = [str(m) for m in index.get_level_values(0)]
    tickers = [str(t) for t in index.get_level_values(1)]
    by_month: dict[str, set[str]] = {}
    for m, t in zip(months, tickers):
        by_month.setdefault(m, set()).add(t)
    keep = {m: stock_momentum_basket.full_history(panel, m, ts) for m, ts in by_month.items()}
    return [t in keep[m] for m, t in zip(months, tickers)]


class FeaturePanelRefused(Exception):
    """A build was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _window(month: str) -> list[str]:
    """The LOOKBACK_MONTHS month labels ending at ``month`` inclusive, oldest first."""
    end = pd.Period(month, freq="M")
    return [(end - k).strftime("%Y-%m") for k in range(LOOKBACK_MONTHS - 1, -1, -1)]


def _month_features(universe, returns, closes, month) -> list[tuple[str, list[float]]]:
    """(ticker, ranked FEATURES) for each of ``month``'s universe tickers."""
    rows = universe.loc[universe["month"] == month]
    tickers = sorted(set(str(t) for t in rows["ticker"]))
    window = _window(month)
    rets = returns.reindex(index=window, columns=tickers).astype(float)
    cl = closes.reindex(index=window, columns=tickers).astype(float)
    # Membership and proxies come from this month's own rows; last_price_date is never read.
    own = rows.assign(ticker=rows["ticker"].astype(str)).drop_duplicates("ticker").set_index("ticker")
    raw = pd.DataFrame(
        {
            # 12-1 momentum: the formation month is skipped.
            "momentum": (1 + rets.iloc[:-1]).prod(skipna=False) - 1,
            "reversal": rets.iloc[-1],
            "volatility": rets.std(ddof=1, skipna=False),
            "drawdown": cl.iloc[-1] / cl.max(skipna=False) - 1,
            "size_proxy": own["close_unadj"].reindex(tickers).astype(float),
            "liquidity_proxy": own["dollar_volume"].reindex(tickers).astype(float),
        },
        index=tickers,
        columns=list(FEATURES),
    )
    ranked = raw.rank(method="average", pct=True, na_option="keep")
    return [(t, [float(v) for v in ranked.loc[t, list(FEATURES)]]) for t in tickers]


def build_panel(
    universe: pd.DataFrame, panel: pd.DataFrame, months: list[str], eligibility: str = UNIVERSE_RULE
) -> pd.DataFrame:
    """The (month, ticker) by FEATURES panel, rebuilt from primitives so the pickle is canonical."""
    if eligibility not in ELIGIBILITY_RULES:
        raise ValueError(f"unknown eligibility rule: {eligibility!r}")
    panel = panel.sort_index().sort_index(axis=1)
    returns = panel["return"][month_end_returns.STOCK_ROLE]
    closes = panel["adj_close"][month_end_returns.STOCK_ROLE]
    universe = universe.assign(month=universe["month"].astype(str))
    if eligibility == BASKET_RULE:
        keys = pd.MultiIndex.from_arrays([universe["month"], universe["ticker"].astype(str)])
        universe = universe[eligible_mask(keys, panel)]
    keys: list[tuple[str, str]] = []
    values: list[list[float]] = []
    for month in sorted(months):
        for ticker, row in _month_features(universe, returns, closes, month):
            keys.append((str(month), str(ticker)))
            values.append(row)
    frame = pd.DataFrame(
        values,
        index=pd.MultiIndex.from_tuples(keys, names=list(INDEX_NAMES)),
        columns=list(FEATURES),
        dtype="float64",
    )
    frame.attrs[ELIGIBILITY_ATTR] = eligibility
    return frame


def _locked_from(policy_path) -> str:
    """First reserved month of the single stock-momentum-basket period; refuses otherwise."""
    policy = holdout.load_holdout_policy(policy_path)
    periods = (
        ()
        if isinstance(policy, holdout.NoHoldoutPolicy)
        else tuple(p for p in policy.periods if p.hypothesis == basket_trial.KIND)
    )
    if len(periods) != 1:
        raise FeaturePanelRefused(
            "holdout-locked",
            f"holdout policy declares {len(periods)} periods for {basket_trial.KIND}; exactly one is required",
        )
    return periods[0].start.strftime("%Y-%m")


def check_gate(end_month: str, registry: ExperimentRegistry, policy_path) -> None:
    """Refuse an end month in the reserved period until the basket final evaluation is recorded."""
    locked = _locked_from(policy_path)
    if end_month >= locked and experiment_runner._recorded_final(registry) is None:
        raise FeaturePanelRefused(
            "holdout-locked",
            f"formation month {end_month} reaches reserved months from {locked}; "
            f"record the {basket_trial.KIND} final evaluation first",
        )


def _well_formed(month) -> bool:
    if type(month) is not str:
        return False
    try:
        return datetime.datetime.strptime(month, "%Y-%m").strftime("%Y-%m") == month
    except ValueError:
        return False


def _load_inputs(root) -> tuple[pd.DataFrame, pd.DataFrame]:
    universe_name = month_end_returns._newest(month_end_universe.SNAPSHOT_SOURCE, root)
    panel_name = month_end_returns._newest(month_end_returns.SNAPSHOT_SOURCE, root)
    if universe_name is None or panel_name is None:
        raise FeaturePanelRefused(
            "no-inputs",
            f"need {month_end_universe.SNAPSHOT_SOURCE} and {month_end_returns.SNAPSHOT_SOURCE} snapshots under {root}",
        )
    universe = snapshot_store.load_snapshot(universe_name, root)
    panel = snapshot_store.load_snapshot(panel_name, root)
    missing = [c for c in UNIVERSE_COLUMNS if c not in getattr(universe, "columns", ())]
    if missing:
        raise FeaturePanelRefused("snapshot-lacks-data", f"{universe_name} missing columns {missing}")
    fields = set(panel.columns.get_level_values(0)) if isinstance(panel.columns, pd.MultiIndex) else set()
    lacking = [f for f in ("return", "adj_close") if f not in fields]
    if lacking:
        raise FeaturePanelRefused("snapshot-lacks-data", f"{panel_name} missing fields {lacking}")
    return universe, panel


def build_and_save(
    *,
    end_month,
    root=snapshot_store.DEFAULT_ROOT,
    registry: ExperimentRegistry | None = None,
    holdout_policy_path=holdout.DEFAULT_POLICY_PATH,
    pulled_on: datetime.date | None = None,
) -> str:
    """Build the panel for every universe month up to ``end_month`` and save it; refusals are FeaturePanelRefused."""
    if not _well_formed(end_month):
        raise FeaturePanelRefused("month-malformed", f"end month must be YYYY-MM, got {end_month!r}")
    # The gate runs before any snapshot is listed or loaded.
    check_gate(end_month, ExperimentRegistry() if registry is None else registry, holdout_policy_path)
    universe, panel = _load_inputs(root)
    months = sorted(m for m in set(universe["month"].astype(str)) if m <= end_month)
    if not months:
        raise FeaturePanelRefused("no-inputs", f"no universe month on or before {end_month}")
    frame = build_panel(universe, panel, months, eligibility=eligibility_setting())
    as_of = (pd.Period(end_month, freq="M").to_timestamp(how="end")).date()
    try:
        return snapshot_store.save_snapshot(
            frame,
            source=SNAPSHOT_SOURCE,
            as_of=as_of,
            pulled_on=pulled_on or datetime.date.today(),
            root=root,
        )
    except snapshot_store.SnapshotExistsError as exc:
        raise FeaturePanelRefused("snapshot-exists", str(exc)) from None
