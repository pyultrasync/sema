"""Canada trend baskets — the engine behind `basket-canada` (monthly) and
`basket-fast-canada` (40-day). Restricts the trend-basket construction to the tickers in
the repo-root canada.json, RELOADED on every call (no import-time cache), and sources
prices from EODHD (ai_sema/eodhd.py) because Sharadar does not cover TSX-listed ETFs.

HONESTY: this universe is NOT backtest-validated. It applies the SAME construction as the
US book (sign of trailing-N trend, inverse-vol, cap, vol-target, long legs) but there is NO
backtest for these names.
The formatter surfaces that plainly. Pure math + a single I/O boundary; mirrors tsmom.py.
This module IMPORTS tsmom's universe-agnostic pure helpers; it does not modify them.
"""
from __future__ import annotations

import datetime
import json
import pathlib
import warnings

import pandas as pd

from ai_sema import eodhd, snapshot_store, tsmom, tsmom_backtest, tsmom_fast

CANADA_JSON = pathlib.Path(__file__).resolve().parents[1] / "canada.json"

# canada.json category -> short cluster tag shown per position.
CATEGORY_CLUSTER: dict[str, str] = {
    "cash_bonds": "bond",
    "broad_equity": "eq",
    "regions": "region",
    "canadian_sectors": "sector",
    "all_in_one": "allinone",
    "commodities_crypto": "cmdty",
}

# Shared construction constants (match the US books).
WEIGHT_CAP: float = 0.20
TARGET_VOL: float = 0.10
LEV_CAP: float = 2.0

# (lookback, vol_window, periods_per_year, cost, eodhd_period, fetch_days_back)
MONTHLY_PARAMS = (12, 12, 12, 0.0005, "m", 900)
FAST_PARAMS = (40, 20, 252, 0.0004, "d", 730)

# Snapshot source label prefix; the EODHD period ('m' or 'd') is appended so monthly and fast pulls never share a name.
SNAPSHOT_SOURCE_PREFIX = "eodhd-canada"


def load_canada() -> tuple[list[str], dict[str, str]]:
    """Read canada.json FRESH (every call) -> (symbols, cluster_by_symbol).

    ``symbols`` is the flat, order-preserving list of ``SYMBOL.EXCH`` entries; ``cluster``
    maps each symbol to its category's short cluster tag. Warn-and-return-empty on a missing
    or malformed file so a command never crashes.
    """
    try:
        data = json.loads(CANADA_JSON.read_text())
    except (OSError, ValueError) as exc:
        warnings.warn(f"canada: cannot load {CANADA_JSON}: {exc}", UserWarning)
        return [], {}
    symbols: list[str] = []
    cluster: dict[str, str] = {}
    for category, syms in data.items():
        tag = CATEGORY_CLUSTER.get(category, "?")
        for sym in syms:
            if sym not in cluster:
                symbols.append(sym)
            cluster[sym] = tag
    return symbols, cluster


def _bare(symbol: str) -> str:
    """'XIU.TO' -> 'XIU' (strip the EODHD exchange suffix for display)."""
    return symbol.rsplit(".", 1)[0]


def _canada_target_weights(
    prices_by_sym: dict[str, list[float]],
    symbols: list[str],
    lookback: int,
    vol_window: int,
    periods_per_year: int,
    weight_cap: float = WEIGHT_CAP,
) -> dict[str, float]:
    """Market-neutral trend weights over ``symbols``: sign(trailing-`lookback`) * (1/ann-vol),
    gross-normalized then iteratively water-filled to ``weight_cap``. Same fixpoint algorithm
    as tsmom.target_weights, parameterized by universe/period; reuses tsmom.trend_sign and
    tsmom.annualized_vol. PURE."""
    raw: dict[str, float] = {}
    for sym in symbols:
        prices = prices_by_sym.get(sym)
        if not prices:
            continue
        sign = tsmom.trend_sign(prices, lookback)
        if sign is None:
            continue
        vol = tsmom.annualized_vol(prices, vol_window, periods_per_year)
        if vol is None or vol == 0:
            continue
        raw[sym] = sign * (1.0 / vol)

    if not raw:
        return {}

    weights = tsmom.cap_to_fixpoint(raw, weight_cap)
    return {sym: weights[sym] for sym in symbols if sym in weights}


def _canada_backtest(
    panel: dict[str, list[float]],
    symbols: list[str],
    lookback: int,
    vol_window: int,
    periods_per_year: int,
    cost: float,
) -> list[float]:
    """Two-pass vol-targeted book returns for the live scalar. Reuses tsmom.book_return +
    tsmom.realized_vol_scale. NO look-ahead. PURE."""
    if not panel:
        return []
    n = min(len(v) for v in panel.values())

    def _fwd(weights_t, t):
        return {
            sym: panel[sym][t + 1] / panel[sym][t] - 1
            for sym in weights_t
            if sym in panel and len(panel[sym]) > t + 1 and panel[sym][t] > 0 and panel[sym][t + 1] > 0
        }

    prev_unscaled: dict[str, float] = {}
    unscaled_series: list[float] = []
    for t in range(n - 1):
        slice_t = {sym: panel[sym][: t + 1] for sym in panel}
        weights_t = _canada_target_weights(slice_t, symbols, lookback, vol_window, periods_per_year)
        unscaled_series.append(tsmom.book_return(weights_t, _fwd(weights_t, t), prev_unscaled, cost=cost, scale=1.0))
        prev_unscaled = weights_t

    prev_scaled: dict[str, float] = {}
    output: list[float] = []
    for t in range(n - 1):
        slice_t = {sym: panel[sym][: t + 1] for sym in panel}
        weights_t = _canada_target_weights(slice_t, symbols, lookback, vol_window, periods_per_year)
        scale = tsmom.realized_vol_scale(unscaled_series[:t], TARGET_VOL, vol_window, LEV_CAP, periods_per_year)
        output.append(tsmom.book_return(weights_t, _fwd(weights_t, t), prev_scaled, cost=cost, scale=scale))
        prev_scaled = {sym: scale * w for sym, w in weights_t.items()}

    return output


def _fetch_canada_panel(
    symbols: list[str], asof: datetime.date, period: str, days_back: int,
    pulled_on: datetime.date | None = None, snapshot_root: pathlib.Path | None = None,
) -> dict[str, list[float]]:
    """Sole I/O: per symbol, EODHD adjusted closes over a trailing window, ascending. Warn-
    and-continue per symbol (mirrors tsmom.todays_book). AI_SEMA_SNAPSHOT_PIN serves the
    named snapshot with no EODHD call (SnapshotNotFoundError if absent, ValueError if its
    source is not this period's; no fallback); each non-empty live pull is saved keyed by
    ``asof`` and ``pulled_on`` (default today), and the first is kept."""
    source = f"{SNAPSHOT_SOURCE_PREFIX}-{period}"
    root = snapshot_store.DEFAULT_ROOT if snapshot_root is None else snapshot_root
    pin = tsmom_backtest._pinned_name()
    if pin is not None:
        if pin.split(snapshot_store.NAME_SEPARATOR)[0] != source:
            raise ValueError(f"pinned snapshot {pin!r} is not a {source!r} snapshot")
        return {sym: list(closes) for sym, closes in snapshot_store.load_snapshot(pin, root).items()}
    start = (asof - datetime.timedelta(days=days_back)).isoformat()
    end = asof.isoformat()
    panel: dict[str, list[float]] = {}
    for sym in symbols:
        try:
            rows = eodhd.fetch_eod_closes(sym, start, end, period)
        except RuntimeError:
            raise
        except Exception as exc:  # noqa: BLE001 - warn-and-continue on any per-symbol fetch error
            warnings.warn(f"canada: fetch failed for {sym}: {exc}", UserWarning)
            continue
        if rows:
            panel[sym] = [close for _, close in rows]
    if panel:
        snapshot_store.save_snapshot(
            pd.Series(panel, dtype=object),
            source=source,
            as_of=asof,
            pulled_on=datetime.date.today() if pulled_on is None else pulled_on,
            root=root,
            keep_existing=True,
        )
    return panel


def _book_from_panel(
    panel: dict[str, list[float]],
    symbols: list[str],
    lookback: int,
    vol_window: int,
    periods_per_year: int,
    cost: float,
) -> dict[str, float]:
    """Vol-targeted neutral book from a fetched panel (PURE part of the pipeline)."""
    if not panel:
        return {}
    base_weights = _canada_target_weights(panel, symbols, lookback, vol_window, periods_per_year)
    book_series = _canada_backtest(panel, symbols, lookback, vol_window, periods_per_year, cost)
    scalar = tsmom.realized_vol_scale(book_series, TARGET_VOL, vol_window, LEV_CAP, periods_per_year)
    return {sym: scalar * w for sym, w in base_weights.items()}


def _trailing_return(prices: list[float], lookback: int) -> float | None:
    """Trailing-`lookback` simple return of a close series; None if unavailable."""
    if len(prices) < lookback + 1:
        return None
    denom = prices[-1 - lookback]
    if denom <= 0:
        return None
    return prices[-1] / denom - 1.0


def canada_basket_rows(
    budget: float, n: int | None = None, fast: bool = False, asof: datetime.date | None = None
) -> list[dict]:
    """Long-only Canada trend basket for `budget`, restricted to canada.json (reloaded now).

    ONE EODHD fetch (monthly closes for the standard basket, daily for the fast basket).
    Reuses tsmom.long_only_basket for the cash split; attaches each position's trailing-trend
    return.
    Returns rows sorted by descending cash then ticker; [] when the universe is empty, there
    are no longs, or budget <= 0. PURE given the fetched panel.
    """
    if asof is None:
        asof = datetime.date.today()
    lookback, vol_window, periods_per_year, cost, period, days_back = FAST_PARAMS if fast else MONTHLY_PARAMS

    symbols, cluster = load_canada()
    if not symbols or budget <= 0:
        return []
    panel = _fetch_canada_panel(symbols, asof, period, days_back)
    if not panel:
        return []
    book = _book_from_panel(panel, symbols, lookback, vol_window, periods_per_year, cost)
    alloc = tsmom.long_only_basket(book, budget, n)
    if not alloc:
        return []
    total = sum(alloc.values())
    rows: list[dict] = []
    for sym, amt in alloc.items():
        trail = _trailing_return(panel[sym], lookback) if sym in panel else None
        rows.append({
            "ticker": _bare(sym),
            "symbol": sym,
            "amount": amt,
            "pct": (amt / total * 100.0) if total else 0.0,
            "cluster": cluster.get(sym, "?"),
            "trail_ret": trail,
            "hold_days": None,  # no hold estimate is published
        })
    rows.sort(key=lambda r: (-r["amount"], r["ticker"]))
    return rows
