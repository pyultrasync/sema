"""Faster-rebalanced cross-asset trend TILT — the engine behind the `basket-fast` command.

HONESTY (read before trusting this): this is NOT a validated fast-timing edge. It is a long-only
40-trading-day trend tilt over 41 liquid ETFs. No performance or hold figure for it is reproduced
in this repository, so `basket-fast` is surfaced as EXPERIMENTAL and shows none. This module only
IMPORTS the universe-agnostic pure helpers of the monthly book (see ai_sema/tsmom.py).

Mirrors tsmom.py discipline: pure math + a single I/O boundary (universe._fetch_table), daily
closes (NO month-end resample), deterministic for a given input.
"""
from __future__ import annotations

import datetime
import warnings

from ai_sema import tsmom, universe

# 41 liquid ETFs: the 17 validated macro + liquid sector/region/style/bond/cmdty breadth.
FAST_ETFS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "SHY", "LQD", "HYG",
    "GLD", "SLV", "DBC", "USO", "DBA",
    "VNQ", "IYR",
    "XLK", "XLE", "XLF", "XLV", "XLI", "XLY", "XLP", "XLU", "XLB", "XLRE", "XLC",
    "VGK", "EWJ", "FXI", "EWZ", "INDA",
    "VTV", "VUG", "MDY",
    "TIP", "EMB", "BIL",
    "GDX", "UNG",
)

FAST_CLUSTER: dict[str, str] = {
    "SPY": "eq", "QQQ": "eq", "IWM": "eq", "EFA": "eq", "EEM": "eq",
    "TLT": "bond", "IEF": "bond", "SHY": "bond", "LQD": "bond", "HYG": "bond",
    "TIP": "bond", "EMB": "bond", "BIL": "bond",
    "GLD": "cmdty", "SLV": "cmdty", "DBC": "cmdty", "USO": "cmdty", "DBA": "cmdty",
    "GDX": "cmdty", "UNG": "cmdty",
    "VNQ": "reit", "IYR": "reit", "XLRE": "reit",
    "XLK": "sector", "XLE": "sector", "XLF": "sector", "XLV": "sector", "XLI": "sector",
    "XLY": "sector", "XLP": "sector", "XLU": "sector", "XLB": "sector", "XLC": "sector",
    "VGK": "region", "EWJ": "region", "FXI": "region", "EWZ": "region", "INDA": "region",
    "VTV": "style", "VUG": "style", "MDY": "style",
}

# DAILY units (lookback/vol_window in TRADING days; PERIODS_PER_YEAR=252). Closes are NOT
# resampled to month-end (that is the monthly book's behaviour, in tsmom.todays_book).
FAST_LOOKBACK: int = 40
FAST_VOL_WINDOW: int = 20
FAST_WEIGHT_CAP: float = 0.20
FAST_TARGET_VOL: float = 0.10
FAST_LEV_CAP: float = 2.0
FAST_PERIODS_PER_YEAR: int = 252
FAST_COST: float = 0.0004
FAST_REBAL_DAYS: int = 5

# The study figures for this tilt came from external scripts that were never checked in, so
# nothing in this repository reproduces them and none are published. The name
# FAST_VALIDATED_STATS is kept because the owner-value contract and the acceptance battery read it.
FAST_FIGURES_NOTE = "not reproduced in this repository, so no performance or hold figure is shown"
FAST_VALIDATED_STATS: dict[str, object] = {"figures": FAST_FIGURES_NOTE}



def _fast_target_weights(prices_by_etf: dict[str, list[float]]) -> dict[str, float]:
    """Market-neutral trend weights over FAST_ETFS: sign(trailing-40d return) * (1/ann-vol),
    gross-normalized then iteratively water-filled to the 20% cap. Same fixpoint algorithm as
    the validated tsmom.target_weights, reusing tsmom.trend_sign + tsmom.annualized_vol with
    DAILY parameters. PURE."""
    raw: dict[str, float] = {}
    for etf in FAST_ETFS:
        if etf not in prices_by_etf:
            continue
        prices = prices_by_etf[etf]
        sign = tsmom.trend_sign(prices, FAST_LOOKBACK)
        if sign is None:
            continue
        vol = tsmom.annualized_vol(prices, FAST_VOL_WINDOW, FAST_PERIODS_PER_YEAR)
        if vol is None or vol == 0:
            continue
        raw[etf] = sign * (1.0 / vol)

    if not raw:
        return {}

    weights = tsmom.cap_to_fixpoint(raw, FAST_WEIGHT_CAP)
    return {etf: weights[etf] for etf in FAST_ETFS if etf in weights}


def _fast_backtest(panel: dict[str, list[float]]) -> list[float]:
    """Two-pass vol-targeted book returns (daily params), reusing tsmom.book_return +
    tsmom.realized_vol_scale. Used ONLY to derive the live vol-target scalar. NO look-ahead:
    weights formed with data through t earn the strictly-forward t->t+1 return. PURE."""
    if not panel:
        return []
    n = len(next(iter(panel.values())))

    def _fwd(weights_t, t):
        return {
            etf: panel[etf][t + 1] / panel[etf][t] - 1
            for etf in weights_t
            if panel[etf][t] > 0 and panel[etf][t + 1] > 0
        }

    prev_unscaled: dict[str, float] = {}
    unscaled_series: list[float] = []
    for t in range(n - 1):
        slice_t = {etf: panel[etf][: t + 1] for etf in panel}
        weights_t = _fast_target_weights(slice_t)
        unscaled_series.append(tsmom.book_return(weights_t, _fwd(weights_t, t), prev_unscaled, cost=FAST_COST, scale=1.0))
        prev_unscaled = weights_t

    prev_scaled: dict[str, float] = {}
    output: list[float] = []
    for t in range(n - 1):
        slice_t = {etf: panel[etf][: t + 1] for etf in panel}
        weights_t = _fast_target_weights(slice_t)
        scale = tsmom.realized_vol_scale(
            unscaled_series[:t], FAST_TARGET_VOL, FAST_VOL_WINDOW, FAST_LEV_CAP, FAST_PERIODS_PER_YEAR
        )
        output.append(tsmom.book_return(weights_t, _fwd(weights_t, t), prev_scaled, cost=FAST_COST, scale=scale))
        prev_scaled = {etf: scale * w for etf, w in weights_t.items()}

    return output


def _fetch_fast_panel(asof: datetime.date | None = None) -> dict[str, list[float]]:
    """Sole I/O boundary: daily SFP closeadj for FAST_ETFS over a trailing ~2yr window, sorted
    ascending, NOT resampled. Warn-and-continue per ticker (mirrors tsmom.todays_book)."""
    if asof is None:
        asof = datetime.date.today()
    start_date = asof - datetime.timedelta(days=730)
    start_str, end_str = start_date.isoformat(), asof.isoformat()

    prices_by_etf: dict[str, list[float]] = {}
    for etf in FAST_ETFS:
        frame = universe._fetch_table(
            universe.SFP_TABLE,
            ticker=etf,
            date={"gte": start_str, "lte": end_str},
        )
        if len(frame) == 0 or universe.SEP_DATE_COL not in frame.columns or universe.SFP_CLOSE_COL not in frame.columns:
            warnings.warn(f"tsmom_fast: no usable SFP data for {etf}", UserWarning)
            continue
        frame = frame.sort_values(universe.SEP_DATE_COL, ascending=True)
        prices_by_etf[etf] = [float(v) for v in frame[universe.SFP_CLOSE_COL].tolist()]

    return prices_by_etf


def _book_from_panel(panel: dict[str, list[float]]) -> dict[str, float]:
    """Vol-targeted neutral book from a fetched daily panel (PURE part of todays_fast_book)."""
    if not panel:
        return {}
    base_weights = _fast_target_weights(panel)
    book_series = _fast_backtest(panel)
    book_scalar = tsmom.realized_vol_scale(
        book_series, FAST_TARGET_VOL, FAST_VOL_WINDOW, FAST_LEV_CAP, FAST_PERIODS_PER_YEAR
    )
    return {etf: book_scalar * w for etf, w in base_weights.items()}


def todays_fast_book(asof: datetime.date | None = None) -> dict[str, float]:
    """Today's vol-targeted 40d-trend neutral book over the 41 liquid ETFs. Mirrors
    tsmom.todays_book but daily (no month-end resample). The `basket-fast` long legs are
    the positive-weight names; the monthly tsmom.todays_book is untouched."""
    return _book_from_panel(_fetch_fast_panel(asof))


def _trailing_return(prices: list[float], lookback: int = FAST_LOOKBACK) -> float | None:
    """Trailing-`lookback` simple return of a daily close series; None if unavailable."""
    if len(prices) < lookback + 1:
        return None
    denom = prices[-1 - lookback]
    if denom <= 0:
        return None
    return prices[-1] / denom - 1.0


def fast_basket_rows(budget: float, n: int | None = None, asof: datetime.date | None = None) -> list[dict]:
    """Orchestrator the bot calls: ONE fetch -> long-only allocation + honest per-position hold.

    Reuses tsmom.long_only_basket for the cash split (long legs of the neutral book). For each
    allocated ticker, attaches the trailing-40d return and its backtest-median hold estimate.
    Returns rows sorted by descending cash then ticker; [] when no longs or budget <= 0. PURE
    given the fetched panel (I/O isolated in _fetch_fast_panel).
    """
    panel = _fetch_fast_panel(asof)
    if not panel:
        return []
    book = _book_from_panel(panel)
    alloc = tsmom.long_only_basket(book, budget, n)
    if not alloc:
        return []
    total = sum(alloc.values())
    rows: list[dict] = []
    for tk, amt in alloc.items():
        trail = _trailing_return(panel[tk]) if tk in panel else None
        rows.append({
            "ticker": tk,
            "amount": amt,
            "pct": (amt / total * 100.0) if total else 0.0,
            "cluster": FAST_CLUSTER.get(tk, "?"),
            "trail_ret": trail,
            "hold_days": None,  # no hold estimate is published
        })
    rows.sort(key=lambda r: (-r["amount"], r["ticker"]))
    return rows
