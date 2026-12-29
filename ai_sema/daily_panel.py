"""Survivorship-free daily SEP price panel, off unless AI_SEMA_DAILY_PANEL is on.

Every SHARADAR/SEP row dated start..end is pulled through
sharadar_export.fetch_window, one export per calendar year, and kept whatever
the ticker's membership or delisting status; each row carries the ticker's
SHARADAR/TICKERS delisting date (NaT while listed). closeadj is taken verbatim
from the export and never derived.

An end date inside the stock-momentum-basket reserved period (start read from
holdout_policy.json) is refused until that hypothesis's final evaluation is
recorded; the gate runs before any provider call. The panel is saved under its
own snapshot source, which the month-end builders never read.
"""
from __future__ import annotations

import datetime
import os

import pandas as pd

from ai_sema import (
    basket_trial,
    experiment_runner,
    holdout,
    sharadar_export,
    snapshot_store,
    tsmom_backtest,
    universe,
)
from ai_sema.experiment_registry import ExperimentRegistry

DAILY_PANEL_ENV = "AI_SEMA_DAILY_PANEL"
SNAPSHOT_SOURCE = "us-daily-price-panel"
TICKERS_TABLE = "SHARADAR/TICKERS"
PRICE_COLUMNS = ("open", "high", "low", "close", "closeunadj", "volume", "closeadj")
META_COLUMNS = ("ticker", "isdelisted", "lastpricedate")
DELISTING_COLUMN = "delisting_date"
INDEX_NAMES = ("date", "ticker")
REFUSAL_REASONS = (
    "panel-off",
    "date-malformed",
    "holdout-locked",
    "export-lacks-data",
    "metadata-lacks-data",
    "no-data",
    "snapshot-exists",
)


class DailyPanelRefused(Exception):
    """A build was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def panel_enabled() -> bool:
    """True only when AI_SEMA_DAILY_PANEL is one of tsmom_backtest._STORE_ON_VALUES (case-insensitive)."""
    return os.environ.get(DAILY_PANEL_ENV, "").strip().lower() in tsmom_backtest._STORE_ON_VALUES


def _locked_from(policy_path) -> datetime.date:
    """First reserved date of the single stock-momentum-basket period; refuses otherwise."""
    policy = holdout.load_holdout_policy(policy_path)
    periods = (
        ()
        if isinstance(policy, holdout.NoHoldoutPolicy)
        else tuple(p for p in policy.periods if p.hypothesis == basket_trial.KIND)
    )
    if len(periods) != 1:
        raise DailyPanelRefused(
            "holdout-locked",
            f"holdout policy declares {len(periods)} periods for {basket_trial.KIND}; exactly one is required",
        )
    return periods[0].start


def check_gate(end: datetime.date, registry: ExperimentRegistry, policy_path) -> None:
    """Refuse an end date in the reserved period until the basket final evaluation is recorded."""
    locked = _locked_from(policy_path)
    if end >= locked and experiment_runner._recorded_final(registry) is None:
        raise DailyPanelRefused(
            "holdout-locked",
            f"end date {end.isoformat()} reaches reserved dates from {locked.isoformat()}; "
            f"record the {basket_trial.KIND} final evaluation first",
        )


def _year_windows(start: datetime.date, end: datetime.date) -> list[tuple[datetime.date, datetime.date]]:
    """start..end split into one inclusive window per calendar year, as fetch_window requires."""
    return [
        (max(start, datetime.date(y, 1, 1)), min(end, datetime.date(y, 12, 31)))
        for y in range(start.year, end.year + 1)
    ]


def _missing(value) -> bool:
    return value is None or value == "" or (not isinstance(value, str) and pd.isna(value))


def build_panel(prices: pd.DataFrame, meta: pd.DataFrame, start, end) -> pd.DataFrame:
    """The (date, ticker) by PRICE_COLUMNS + delisting_date panel; every SEP row in the window is kept."""
    missing = [c for c in ("ticker", "date", *PRICE_COLUMNS) if c not in prices.columns]
    if missing:
        raise DailyPanelRefused("export-lacks-data", f"SEP export missing columns {missing}")
    lacking = [c for c in META_COLUMNS if c not in meta.columns]
    if lacking:
        raise DailyPanelRefused("metadata-lacks-data", f"{TICKERS_TABLE} missing columns {lacking}")
    dates = pd.to_datetime(prices["date"])
    prices = prices.loc[(dates >= pd.Timestamp(start)) & (dates <= pd.Timestamp(end))]
    if prices.empty:
        raise DailyPanelRefused("no-data", f"no SEP rows dated {start}..{end}")
    prices = prices.assign(ticker=prices["ticker"].astype(str), date=pd.to_datetime(prices["date"]))
    meta = meta.assign(ticker=meta["ticker"].astype(str)).sort_values("ticker", kind="stable")
    meta = meta.drop_duplicates("ticker", keep="first")
    delisted = {
        t: pd.Timestamp(str(last))
        for t, flag, last in zip(meta["ticker"], meta["isdelisted"], meta["lastpricedate"])
        if str(flag).strip().upper() == "Y" and not _missing(last)
    }
    frame = prices.set_index(list(INDEX_NAMES))[list(PRICE_COLUMNS)].astype("float64").sort_index()
    frame[DELISTING_COLUMN] = pd.to_datetime(frame.index.get_level_values("ticker").map(delisted))
    return frame


def build_and_save(
    *,
    start,
    end,
    root=snapshot_store.DEFAULT_ROOT,
    registry: ExperimentRegistry | None = None,
    holdout_policy_path=holdout.DEFAULT_POLICY_PATH,
    pulled_on: datetime.date | None = None,
) -> str:
    """Build the daily panel for start..end and save it; refusals are DailyPanelRefused."""
    if not panel_enabled():
        raise DailyPanelRefused("panel-off", f"daily panel off; set {DAILY_PANEL_ENV}=1 to build")
    s, e = experiment_runner._strict_date(start), experiment_runner._strict_date(end)
    if s is None or e is None or s > e:
        raise DailyPanelRefused("date-malformed", f"start and end must be YYYY-MM-DD with start <= end, got {start!r}..{end!r}")
    # The gate runs before any provider call.
    check_gate(e, ExperimentRegistry() if registry is None else registry, holdout_policy_path)
    prices = pd.concat([sharadar_export.fetch_window(a, b) for a, b in _year_windows(s, e)], ignore_index=True)
    meta = universe._fetch_table(TICKERS_TABLE, table="SEP")
    frame = build_panel(prices, meta, s, e)
    try:
        return snapshot_store.save_snapshot(
            frame,
            source=SNAPSHOT_SOURCE,
            as_of=e,
            pulled_on=pulled_on or datetime.date.today(),
            root=root,
        )
    except snapshot_store.SnapshotExistsError as exc:
        raise DailyPanelRefused("snapshot-exists", str(exc)) from None
