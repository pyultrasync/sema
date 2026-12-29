"""Delisting-return modeling for survivorship-honest cross-sectional backtests.

The PIT walk-forward previously treated a delisting as a mere data gap (the price
series just stops), so a company that went to ~zero contributed its LAST observed
return and then silently vanished — inflating measured returns. This module adds
the standard correction: when a held name delists inside the evaluation window,
its realized return is compounded with a delisting return.

Reason codes are not cleanly available from Sharadar ACTIONS (action == 'delisted'
covers both failures and mergers), so we apply a single configurable haircut.
DEFAULT_DELIST_RETURN = -0.30 follows the widely-used Shumway (1997) estimate for
the average performance-related delisting; it is deliberately conservative and, for
merger-heavy universes, pessimistic. Make the assumption explicit, never hidden.
"""
from __future__ import annotations

import datetime
from pathlib import Path
from typing import Callable, Sequence

from ai_sema import snapshot_store, tsmom_backtest

DEFAULT_DELIST_RETURN: float = -0.30


SNAPSHOT_SOURCE = "delisting-info"


def stored_lookup(
    source: str,
    fetch: Callable,
    pulled_on: datetime.date | None = None,
    snapshot_root: Path | None = None,
):
    """Run the zero-argument provider ``fetch`` through the snapshot store under the
    trend backtest's pin setting. AI_SEMA_SNAPSHOT_PIN naming a ``source`` snapshot is served
    with no provider call (SnapshotNotFoundError if absent, no fallback); a pin naming
    another source is ignored. A non-empty live frame is saved with as-of and pull date both
    ``pulled_on`` (default today); the first of the day is kept.
    """
    root = snapshot_store.DEFAULT_ROOT if snapshot_root is None else snapshot_root
    pin = tsmom_backtest._pinned_name()
    if pin is not None and pin.split(snapshot_store.NAME_SEPARATOR)[0] == source:
        return snapshot_store.load_snapshot(pin, root)
    frame = fetch()
    if len(frame) > 0:
        day = datetime.date.today() if pulled_on is None else pulled_on
        snapshot_store.save_snapshot(
            frame, source=source, as_of=day, pulled_on=day, root=root, keep_existing=True
        )
    return frame


def adjusted_return(
    observed: Sequence[float],
    delisted: bool,
    delist_return: float = DEFAULT_DELIST_RETURN,
) -> float | None:
    """First->last simple return over the observed (non-None) prices, compounded with
    ``delist_return`` when ``delisted`` is True.

    Returns None when there are fewer than 2 observations or the first price is <= 0.
    With ``delisted=False`` this is exactly the legacy _pit_slice_return, so existing
    behavior is unchanged unless a caller opts in to delisting.
    """
    obs = [p for p in observed if p is not None]
    if len(obs) < 2 or obs[0] <= 0:
        return None
    base, last = obs[0], obs[-1]
    final = last * (1.0 + delist_return) if delisted else last
    return final / base - 1.0


def fetch_delisting_info(
    tickers: Sequence[str],
    fetch_tickers: Callable | None = None,
    pulled_on: datetime.date | None = None,
    snapshot_root: Path | None = None,
) -> dict[str, dict]:
    """{ticker: {isdelisted: bool, lastpricedate: str|None, scalemarketcap: str|None}}
    from the Sharadar TICKERS metadata table (table='SEP'). ``fetch_tickers`` is
    injectable for tests; when None, queries Nasdaq Data Link directly.
    Routed through stored_lookup (snapshot store and pin setting).
    """
    if fetch_tickers is None:
        import os

        import nasdaqdatalink as ndl

        ndl.ApiConfig.api_key = os.getenv("SHARADAR_API_KEY") or os.getenv("NASDAQ_DATA_LINK_API_KEY")

        def fetch_tickers(tks):
            return ndl.get_table("SHARADAR/TICKERS", table="SEP", ticker=list(tks), paginate=True)

    frame = stored_lookup(SNAPSHOT_SOURCE, lambda: fetch_tickers(list(tickers)), pulled_on, snapshot_root)
    out: dict[str, dict] = {}
    for _, row in frame.iterrows():
        tk = str(row["ticker"])
        last = row.get("lastpricedate")
        out[tk] = {
            "isdelisted": str(row.get("isdelisted", "N")).upper() == "Y",
            "lastpricedate": None if last is None else str(last),
            "scalemarketcap": row.get("scalemarketcap"),
        }
    return out


def delisted_within(info: dict, ticker: str, window_start: str, window_end: str) -> bool:
    """True when ``ticker`` is flagged delisted and its last price falls inside the
    [window_start, window_end] date range (ISO strings) — i.e. it went away mid-hold."""
    rec = info.get(ticker)
    if not rec or not rec.get("isdelisted"):
        return False
    last = rec.get("lastpricedate")
    if not last:
        return False
    return window_start <= last <= window_end
