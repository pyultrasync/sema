from __future__ import annotations

import collections
import datetime
import math
import statistics
import warnings

from ai_sema import market_data, universe

# The 17-ETF basket of the trend book. No performance figure is published (see VALIDATED_STATS).
TSMOM_ETFS: tuple[str, ...] = (
    "SPY", "QQQ", "IWM", "EFA", "EEM",
    "TLT", "IEF", "SHY", "LQD", "HYG",
    "GLD", "SLV", "DBC", "USO", "DBA",
    "VNQ", "IYR",
)

ETF_CLUSTER: dict[str, str] = {
    "SPY": "eq", "QQQ": "eq", "IWM": "eq", "EFA": "eq", "EEM": "eq",
    "TLT": "bond", "IEF": "bond", "SHY": "bond", "LQD": "bond", "HYG": "bond",
    "GLD": "cmdty", "SLV": "cmdty", "DBC": "cmdty", "USO": "cmdty", "DBA": "cmdty",
    "VNQ": "reit", "IYR": "reit",
}

# MONTHLY units (lookback/vol_window in months; PERIODS_PER_YEAR=12). The daily SFP fetch in
# todays_book is resampled to month-end before any signal is computed (see _monthly_closes).
DEFAULT_LOOKBACK: int = 12
DEFAULT_VOL_WINDOW: int = 12
DEFAULT_WEIGHT_CAP: float = 0.20
DEFAULT_TARGET_VOL: float = 0.10
DEFAULT_LEV_CAP: float = 2.0
PERIODS_PER_YEAR: int = 12
DEFAULT_COST: float = 0.0005
# The paid price table todays_book reads when a data key is set.
BOOK_PRICE_SOURCE: str = universe.SFP_TABLE
# The keyless source (market_data.fetch_index_history) todays_book reads when no paid key is set.
KEYLESS_PRICE_SOURCE: str = "Yahoo Finance"

# No performance figure is published in this repository: the licensed prices the book was studied
# on are not included, and there is no free backtest yet. The name VALIDATED_STATS is kept because
# the owner-value contract and the acceptance battery read it.
TREND_FIGURES_NOTE = "no performance figure is published in this repository"
VALIDATED_STATS: dict[str, object] = {"figures": TREND_FIGURES_NOTE}


def _monthly_closes(dates: list, closes: list[float]) -> list[float]:
    """Resample a daily close series to MONTH-END closes (last close of each calendar
    month), chronological. dates are sorted ascending; each date stringifies to an
    ISO-ish 'YYYY-MM-...' prefix. Returns one close per distinct (year, month)."""
    monthly: dict[str, float] = {}
    order: list[str] = []
    for d, c in zip(dates, closes):
        key = str(d)[:7]  # 'YYYY-MM'
        if key not in monthly:
            order.append(key)
        monthly[key] = float(c)  # ascending order -> last assignment is the month's last close
    return [monthly[k] for k in order]


def trend_sign(prices: list[float], lookback: int = DEFAULT_LOOKBACK) -> float | None:
    if len(prices) < lookback + 1:
        return None
    denom = prices[-1 - lookback]
    if denom <= 0:
        return None
    last = prices[-1]
    if last > denom:
        return 1.0
    if last < denom:
        return -1.0
    return 0.0


def annualized_vol(
    prices: list[float],
    window: int = DEFAULT_VOL_WINDOW,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> float | None:
    tail = prices[-(window + 1):]
    if len(tail) < window + 1:
        return None
    if any(p <= 0 for p in tail):
        return None
    returns = [tail[i] / tail[i - 1] - 1 for i in range(1, len(tail))]
    return statistics.pstdev(returns) * math.sqrt(periods_per_year)


def cap_to_fixpoint(raw: dict[str, float], weight_cap: float) -> dict[str, float]:
    """Gross-normalize signed ``raw`` weights to sum(|w|)==1, then water-fill so every
    |w| <= ``weight_cap``, redistributing capped excess proportionally to the remaining
    names' original magnitudes.

    Terminating water-fill: each pass PERMANENTLY pins every name whose share exceeds the
    cap (>=1 per pass, so <= N passes) — a name can never oscillate across the cap boundary.
    This is the standard proportional water-fill fixpoint; the previous inline ``while True``
    form produced the same result wherever it converged but could spin forever on some
    distributions. Returns {} for empty or degenerate (total magnitude 0) input. PURE.
    """
    if not raw:
        return {}
    signs = {k: math.copysign(1.0, w) for k, w in raw.items()}
    mags = {k: abs(w) for k, w in raw.items()}
    total = sum(mags.values())
    if total <= 0:
        return {}
    mags = {k: m / total for k, m in mags.items()}
    pinned: set[str] = set()
    while True:
        budget = 1.0 - weight_cap * len(pinned)
        free = {k: m for k, m in mags.items() if k not in pinned}
        free_gross = sum(free.values())
        if free_gross <= 0 or budget <= 0:
            for k in free:
                mags[k] = 0.0
            break
        scaled = {k: m / free_gross * budget for k, m in free.items()}
        over = [k for k, v in scaled.items() if v > weight_cap + 1e-12]
        if not over:
            mags.update(scaled)
            break
        for k in over:
            pinned.add(k)
            mags[k] = weight_cap
    return {k: signs[k] * mags[k] for k in raw}


def target_weights(
    prices_by_etf: dict[str, list[float]],
    lookback: int = DEFAULT_LOOKBACK,
    vol_window: int = DEFAULT_VOL_WINDOW,
    weight_cap: float = DEFAULT_WEIGHT_CAP,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> dict[str, float]:
    raw: dict[str, float] = {}
    for etf in TSMOM_ETFS:
        if etf not in prices_by_etf:
            continue
        prices = prices_by_etf[etf]
        sign = trend_sign(prices, lookback)
        if sign is None:
            continue
        vol = annualized_vol(prices, vol_window, periods_per_year)
        if vol is None or vol == 0:
            continue
        raw[etf] = sign * (1.0 / vol)

    if not raw:
        return {}

    weights = cap_to_fixpoint(raw, weight_cap)
    return {etf: weights[etf] for etf in TSMOM_ETFS if etf in weights}


def realized_vol_scale(
    book_returns: list[float],
    target_vol: float = DEFAULT_TARGET_VOL,
    window: int = DEFAULT_VOL_WINDOW,
    lev_cap: float = DEFAULT_LEV_CAP,
    periods_per_year: int = PERIODS_PER_YEAR,
) -> float:
    if len(book_returns) < window:
        return 1.0
    realized = statistics.pstdev(book_returns[-window:])
    per_period_target = target_vol / math.sqrt(periods_per_year)
    if realized == 0.0:
        return lev_cap
    scale = per_period_target / realized
    return max(0.0, min(scale, lev_cap))


def book_return(
    weights: dict[str, float],
    asset_returns: dict[str, float],
    prev_weights: dict[str, float],
    cost: float = DEFAULT_COST,
    scale: float = 1.0,
) -> float:
    gross = sum(
        scale * weights[t] * asset_returns[t]
        for t in weights
        if t in asset_returns
    )
    all_tickers = set(weights) | set(prev_weights)
    turnover = sum(
        abs(scale * weights.get(t, 0.0) - prev_weights.get(t, 0.0))
        for t in all_tickers
    )
    return gross - cost * turnover


def backtest(
    panel: dict[str, list[float]],
    lookback: int = DEFAULT_LOOKBACK,
    vol_window: int = DEFAULT_VOL_WINDOW,
    weight_cap: float = DEFAULT_WEIGHT_CAP,
    target_vol: float = DEFAULT_TARGET_VOL,
    lev_cap: float = DEFAULT_LEV_CAP,
    periods_per_year: int = PERIODS_PER_YEAR,
    cost: float = DEFAULT_COST,
) -> list[float]:
    if not panel:
        return []
    n = len(next(iter(panel.values())))

    # NO LOOK-AHEAD: weights formed with data THROUGH t earn the strictly-FORWARD return
    # (t -> t+1). Forming weights at t (signal sees price[t]) and earning the t-1->t return
    # would be look-ahead. Forward returns are guarded so missing/sentinel prices are skipped.
    def _fwd(weights_t, t):
        return {
            etf: panel[etf][t + 1] / panel[etf][t] - 1
            for etf in weights_t
            if panel[etf][t] > 0 and panel[etf][t + 1] > 0
        }

    # Pass 1: unscaled
    prev_unscaled: dict[str, float] = {}
    unscaled_series: list[float] = []
    for t in range(n - 1):
        slice_t = {etf: panel[etf][: t + 1] for etf in panel}
        weights_t = target_weights(slice_t, lookback, vol_window, weight_cap, periods_per_year)
        unscaled_series.append(book_return(weights_t, _fwd(weights_t, t), prev_unscaled, cost=cost, scale=1.0))
        prev_unscaled = weights_t

    # Pass 2: scaled by the TRAILING realized vol of the unscaled series (uses only past returns)
    prev_scaled: dict[str, float] = {}
    output: list[float] = []
    for t in range(n - 1):
        slice_t = {etf: panel[etf][: t + 1] for etf in panel}
        weights_t = target_weights(slice_t, lookback, vol_window, weight_cap, periods_per_year)
        scale = realized_vol_scale(unscaled_series[:t], target_vol, vol_window, lev_cap, periods_per_year)
        output.append(book_return(weights_t, _fwd(weights_t, t), prev_scaled, cost=cost, scale=scale))
        prev_scaled = {etf: scale * w for etf, w in weights_t.items()}

    return output


def book_price_source() -> str:
    """The source a book built now must use: paid when a key is configured, else keyless."""
    try:
        universe._api_key()
    except RuntimeError:
        return KEYLESS_PRICE_SOURCE
    return BOOK_PRICE_SOURCE


def _keyless_monthly_prices(start_date: datetime.date, month_start: datetime.date) -> dict[str, list[float]]:
    """Month-end closes per ETF from the keyless source, over days start_date <= day < month_start.

    backtest() indexes every series by position, so an ETF whose months differ from the most common set is left out.
    """
    lookback_days = (datetime.date.today() - start_date).days + 1
    start, end = start_date.isoformat(), month_start.isoformat()
    months: dict[str, tuple[str, ...]] = {}
    closes: dict[str, list[float]] = {}
    for etf in TSMOM_ETFS:
        try:
            series = market_data.fetch_index_history(etf, lookback_days).dropna().sort_index()
        except ValueError:
            series = {}
        rows = [(str(d)[:10], float(c)) for d, c in series.items() if start <= str(d)[:10] < end]
        if not rows:
            warnings.warn(f"tsmom: no usable {KEYLESS_PRICE_SOURCE} data for {etf}", UserWarning)
            continue
        months[etf] = tuple(dict.fromkeys(day[:7] for day, _ in rows))
        closes[etf] = _monthly_closes([day for day, _ in rows], [c for _, c in rows])
    if not months:
        return {}
    common = collections.Counter(months.values()).most_common(1)[0][0]
    for etf in [e for e in months if months[e] != common]:
        warnings.warn(f"tsmom: incomplete {KEYLESS_PRICE_SOURCE} months for {etf}", UserWarning)
        del closes[etf]
    return closes


def todays_book(
    asof: datetime.date | None = None,
    lookback: int = DEFAULT_LOOKBACK,
    vol_window: int = DEFAULT_VOL_WINDOW,
    weight_cap: float = DEFAULT_WEIGHT_CAP,
    target_vol: float = DEFAULT_TARGET_VOL,
    lev_cap: float = DEFAULT_LEV_CAP,
    periods_per_year: int = PERIODS_PER_YEAR,
    source: str = BOOK_PRICE_SOURCE,
) -> dict[str, float]:
    if source not in (BOOK_PRICE_SOURCE, KEYLESS_PRICE_SOURCE):
        raise ValueError(f"unknown trend book price source {source!r}")
    if asof is None:
        asof = datetime.date.today()
    # Only completed months count: both sources use closes dated before the build month.
    month_start = asof.replace(day=1)

    months_back = lookback + vol_window + 6  # the build month itself supplies no close
    # approximate months_back months earlier
    year = asof.year
    month = asof.month - months_back
    while month <= 0:
        month += 12
        year -= 1
    start_date = datetime.date(year, month, 1)
    start_str = start_date.isoformat()
    end_str = asof.isoformat()

    prices_by_etf: dict[str, list[float]] = {}
    if source == KEYLESS_PRICE_SOURCE:
        prices_by_etf = _keyless_monthly_prices(start_date, month_start)
    for etf in TSMOM_ETFS if source == BOOK_PRICE_SOURCE else ():
        frame = universe._fetch_table(
            BOOK_PRICE_SOURCE,
            ticker=etf,
            date={"gte": start_str, "lte": end_str},
        )
        if len(frame) == 0 or universe.SEP_DATE_COL not in frame.columns or universe.SFP_CLOSE_COL not in frame.columns:
            warnings.warn(f"tsmom: no usable SFP data for {etf}", UserWarning)
            continue
        frame = frame[frame[universe.SEP_DATE_COL].astype(str).str[:10] < month_start.isoformat()]
        frame = frame.sort_values(universe.SEP_DATE_COL, ascending=True)
        # Resample DAILY SFP closes to MONTH-END so lookback/vol_window are in months.
        prices_by_etf[etf] = _monthly_closes(
            list(frame[universe.SEP_DATE_COL]), list(frame[universe.SFP_CLOSE_COL])
        )

    if not prices_by_etf:
        return {}

    base_weights = target_weights(prices_by_etf, lookback, vol_window, weight_cap, periods_per_year)
    book_series = backtest(prices_by_etf, lookback, vol_window, weight_cap, target_vol, lev_cap, periods_per_year)
    book_scalar = realized_vol_scale(book_series, target_vol, vol_window, lev_cap, periods_per_year)
    return {etf: book_scalar * w for etf, w in base_weights.items()}


def long_only_basket(book: dict[str, float], budget: float, n: int | None = None) -> dict[str, float]:
    """The LONG legs of the trend book scaled to a budget — {ticker: cash} summing to budget.

    Takes positions with weight > 0 (assets in 12-month uptrend), optionally caps to the
    top-n by weight, renormalizes, and allocates `budget` proportionally. PURE; returns {}
    when there are no longs or budget <= 0.
    """
    longs = {t: w for t, w in book.items() if w > 0}
    if not longs or budget <= 0:
        return {}
    ordered = sorted(longs.items(), key=lambda kv: (-kv[1], kv[0]))
    if n is not None and n > 0:
        ordered = ordered[:n]
    gross = sum(w for _, w in ordered)
    if gross <= 0:
        return {}
    return {t: budget * w / gross for t, w in ordered}


def trend_sell_fraction(prices: list[float], lookback: int = DEFAULT_LOOKBACK, band: float = 0.20) -> float | None:
    """Graded sell fraction in [0, 1] from the trailing-`lookback` (12-month) return r.

    sell = clip((band - r) / (2*band), 0, 1): r >= +band -> 0.0 (hold, strong uptrend);
    r == 0 -> 0.5 (trim half, flat); r <= -band -> 1.0 (sell all, clear downtrend); linear
    between. PURE. None when there is insufficient history or a non-positive denominator.
    """
    if len(prices) < lookback + 1:
        return None
    denom = prices[-1 - lookback]
    if denom <= 0:
        return None
    r = prices[-1] / denom - 1.0
    return max(0.0, min(1.0, (band - r) / (2.0 * band)))


def sell_advice(holdings: list, asof=None, lookback_months: int = 18) -> list[dict]:
    """For each (shares, ticker) holding, fetch price history (SFP then SEP), resample to
    month-end, and return a graded sell recommendation. I/O via universe._fetch_table;
    warn-and-continue (never raises) on a ticker with no usable data.
    """
    import datetime

    if asof is None:
        asof = datetime.date.today()
    year, month = asof.year, asof.month - lookback_months
    while month <= 0:
        month += 12
        year -= 1
    start, end = datetime.date(year, month, 1).isoformat(), asof.isoformat()

    out: list[dict] = []
    for shares, ticker in holdings:
        monthly = None
        for table in (universe.SFP_TABLE, universe.SEP_TABLE):
            try:
                frame = universe._fetch_table(table, ticker=ticker, date={"gte": start, "lte": end})
            except Exception:
                continue
            if len(frame) and universe.SEP_DATE_COL in frame.columns and universe.SEP_CLOSE_COL in frame.columns:
                frame = frame.sort_values(universe.SEP_DATE_COL)
                monthly = _monthly_closes(list(frame[universe.SEP_DATE_COL]), list(frame[universe.SEP_CLOSE_COL]))
                break
        frac = trend_sell_fraction(monthly) if monthly else None
        if frac is None:
            warnings.warn(f"tsmom.sell_advice: no usable price history for {ticker!r}", UserWarning)
            out.append({"ticker": ticker, "shares": shares, "ok": False})
            continue
        r = monthly[-1] / monthly[-1 - DEFAULT_LOOKBACK] - 1.0
        out.append({
            "ticker": ticker,
            "shares": shares,
            "ok": True,
            "sell_pct": frac * 100.0,
            "shares_to_sell": round(shares * frac),
            "trend": r,
        })
    return out
