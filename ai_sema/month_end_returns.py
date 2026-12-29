"""By-hand month-end adjusted-return panel for the universe plus two index proxies.

Every series gets one "YYYY-MM" label per calendar month, and the panel index is
the union of the months of every series. Gaps stay empty and are never carried
forward. A delisted name is flagged on its last_price_date month. A later run
extends the newest stored panel by new months only.

The panel is always saved; this module reads no settings itself.
"""
from __future__ import annotations

import datetime

import numpy as np
import pandas as pd

from ai_sema import market_data, month_end_universe, sharadar_export, snapshot_store, universe

SNAPSHOT_SOURCE = "us-month-end-return-panel"
STOCK_ROLE = "stock"
SP500_PROXY = market_data.INDEX_ETF_PROXY["^GSPC"]
NASDAQ100_PROXY = market_data.INDEX_ETF_PROXY["^NDX"]
PROXY_ROLES = (("sp500-proxy", SP500_PROXY), ("nasdaq100-proxy", NASDAQ100_PROXY))
FIELDS = ("adj_close", "return", "delisted")
PRICE_COLUMNS = ("ticker", "date", "closeadj")
REFUSAL_REASONS = ("no-universe", "provider-error", "snapshot-exists")


class PanelBuildError(Exception):
    """A build was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class SharadarReturnProvider:
    """One SEP date-range pull per month and one SFP proxy pull per month via universe._fetch_table (SEP via the bulk export when AI_SEMA_SHARADAR_EXPORT is on)."""

    def __init__(self, cache_dir=None) -> None:
        self._sep = sharadar_export.SepMonthPrices(cache_dir)

    def month_prices(self, first: datetime.date, last: datetime.date) -> pd.DataFrame:
        return self._sep.month(first, last)

    def proxy_prices(self, first: datetime.date, last: datetime.date) -> pd.DataFrame:
        return universe._fetch_table(
            universe.SFP_TABLE,
            ticker=[t for _, t in PROXY_ROLES],
            date={"gte": first.isoformat(), "lte": last.isoformat()},
        )


def _today() -> datetime.date:
    return datetime.date.today()


def _newest(source: str, root) -> str | None:
    """The newest snapshot name whose source segment equals ``source`` exactly, or None."""
    names = [
        n for n in snapshot_store.list_snapshots(root)
        if n.split(snapshot_store.NAME_SEPARATOR)[0] == source
    ]
    return names[-1] if names else None


def _require(frame: pd.DataFrame, columns, what: str) -> None:
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise PanelBuildError("provider-error", f"{what} missing columns {missing}")


def _collect(frame: pd.DataFrame, keys: dict, label: str, what: str, closes: dict) -> None:
    """Record the last dated closeadj in the month for every ticker in ``keys``."""
    if frame.empty:
        return
    _require(frame, PRICE_COLUMNS, what)
    frame = frame[frame["ticker"].isin(list(keys)) & frame["closeadj"].notna()]
    last = frame.sort_values("date", kind="stable").groupby("ticker", sort=True)["closeadj"].last()
    for ticker, value in last.items():
        closes.setdefault(keys[ticker], {})[label] = float(value)


def build_panel(provider, universe_frame: pd.DataFrame, months, prior: pd.DataFrame | None = None) -> pd.DataFrame:
    """Wide panel with (field, role, ticker) columns and one row per month label."""
    tickers = set(universe_frame["ticker"])
    if prior is not None:
        tickers |= set(prior["adj_close"][STOCK_ROLE].columns)
    columns = pd.MultiIndex.from_tuples(
        [(STOCK_ROLE, t) for t in sorted(tickers)] + list(PROXY_ROLES)
    )
    stock_keys = {t: (STOCK_ROLE, t) for t in tickers}
    proxy_keys = {t: (r, t) for r, t in PROXY_ROLES}
    closes: dict = {}
    for first, last in months:
        label = first.strftime("%Y-%m")
        _collect(provider.month_prices(first, last), stock_keys, label, f"prices for {label}", closes)
        _collect(provider.proxy_prices(first, last), proxy_keys, label, f"proxy prices for {label}", closes)
    if not closes:
        raise PanelBuildError("provider-error", "no adjusted closes returned for the requested months")
    adj = pd.DataFrame(closes).reindex(columns=columns).astype(float).sort_index()
    if prior is None:
        base = adj
    else:
        base = pd.concat([prior["adj_close"].iloc[[-1]].reindex(columns=columns), adj])
    grid = pd.period_range(base.index[0], base.index[-1], freq="M").strftime("%Y-%m")
    full = base.reindex(grid)
    returns = (full / full.shift(1) - 1).reindex(adj.index)
    flags = np.zeros((len(adj.index), len(columns)), dtype=bool)
    rows = adj.index.get_indexer([str(v)[:7] for v in universe_frame["last_price_date"]])
    cols = columns.get_indexer([(STOCK_ROLE, t) for t in universe_frame["ticker"]])
    hit = (rows >= 0) & (cols >= 0)
    flags[rows[hit], cols[hit]] = True
    delisted = pd.DataFrame(flags, index=adj.index, columns=columns)
    part = pd.concat(dict(zip(FIELDS, (adj, returns, delisted))), axis=1)
    if prior is None:
        return part
    added = [c for c in part.columns if c not in prior.columns]
    prior = prior.reindex(columns=part.columns)
    for c in added:
        if c[0] == "delisted":
            prior[c] = False
    return pd.concat([prior, part])


def build_and_save(
    provider_factory=None,
    *,
    root=snapshot_store.DEFAULT_ROOT,
    pulled_on: datetime.date | None = None,
) -> str:
    """Build or extend the panel and save it; every refusal is a one-line PanelBuildError."""
    universe_name = _newest(month_end_universe.SNAPSHOT_SOURCE, root)
    if universe_name is None:
        raise PanelBuildError(
            "no-universe",
            f"no {month_end_universe.SNAPSHOT_SOURCE} snapshot under {root}; run universe-snapshot first",
        )
    day = pulled_on or _today()
    prior_name = _newest(SNAPSHOT_SOURCE, root)
    prior = None if prior_name is None else snapshot_store.load_snapshot(prior_name, root)
    stored_last = "" if prior is None else prior.index[-1]
    months = [
        (f, l) for f, l in month_end_universe._months(day) if f.strftime("%Y-%m") > stored_last
    ]
    if not months:
        return prior_name
    provider = (provider_factory or SharadarReturnProvider)()
    try:
        frame = build_panel(provider, snapshot_store.load_snapshot(universe_name, root), months, prior)
    except PanelBuildError:
        raise
    except Exception as exc:
        raise PanelBuildError("provider-error", " ".join(f"{type(exc).__name__}: {exc}".split()))
    try:
        return snapshot_store.save_snapshot(
            frame, source=SNAPSHOT_SOURCE, as_of=months[-1][1], pulled_on=day, root=root
        )
    except snapshot_store.SnapshotExistsError as exc:
        raise PanelBuildError("snapshot-exists", " ".join(str(exc).split()))
