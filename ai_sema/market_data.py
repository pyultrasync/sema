"""Market index data fetcher.

Fetches recent closing-price history for a configurable set of major market
indices. The data provider (yfinance) is isolated behind a single private
function `_download_history` so it can be swapped or mocked in tests without a
live network call.
"""
from __future__ import annotations

import os
import warnings
from datetime import date, timedelta

import pandas as pd

# Canonical Yahoo Finance index ticker -> human-readable name. The intent
# referenced "NASDAQ 500", which is NOT a real index; we map to concrete,
# real tickers instead and document the mapping here.
DEFAULT_INDEX_TICKERS: dict[str, str] = {
    "^IXIC": "NASDAQ Composite",
    "^NDX": "NASDAQ-100",
    "^GSPC": "S&P 500",
    "^DJI": "Dow Jones Industrial Average",
    "^RUT": "Russell 2000",
}

# Major large-cap stocks tracked by default alongside the indices. Tickers are
# Yahoo Finance symbols (e.g. Berkshire Hathaway Class B is ``BRK-B``).
DEFAULT_STOCK_TICKERS: dict[str, str] = {
    "AAPL": "Apple",
    "MSFT": "Microsoft",
    "GOOGL": "Alphabet (Class A)",
    "AMZN": "Amazon",
    "NVDA": "NVIDIA",
    "META": "Meta Platforms",
    "TSLA": "Tesla",
    "AVGO": "Broadcom",
    "BRK-B": "Berkshire Hathaway",
    "JPM": "JPMorgan Chase",
    "V": "Visa",
    "MA": "Mastercard",
    "LLY": "Eli Lilly",
    "UNH": "UnitedHealth Group",
    "JNJ": "Johnson & Johnson",
    "XOM": "Exxon Mobil",
    "WMT": "Walmart",
    "PG": "Procter & Gamble",
    "HD": "Home Depot",
    "COST": "Costco",
    "AMD": "Advanced Micro Devices",
    "NFLX": "Netflix",
    "BAC": "Bank of America",
    "DIS": "Walt Disney",
    # Energy / Oil & Gas
    "CVX": "Chevron",
    "COP": "ConocoPhillips",
    "SLB": "Schlumberger",
    "EOG": "EOG Resources",
    "OXY": "Occidental Petroleum",
    "PSX": "Phillips 66",
    "MPC": "Marathon Petroleum",
    "WMB": "Williams Companies (gas pipelines)",
    "KMI": "Kinder Morgan (natural gas)",
    "LNG": "Cheniere Energy (LNG)",
    "DVN": "Devon Energy",
    # Industrials
    "CAT": "Caterpillar",
    "HON": "Honeywell",
    "GE": "GE Aerospace",
    "UNP": "Union Pacific",
    "BA": "Boeing",
    # Utilities
    "NEE": "NextEra Energy",
    "DUK": "Duke Energy",
    "SO": "Southern Company",
    # Materials
    "LIN": "Linde",
    "FCX": "Freeport-McMoRan",
    # Communication services
    "T": "AT&T",
    "VZ": "Verizon",
    "CMCSA": "Comcast",
    # Healthcare (broader)
    "ABBV": "AbbVie",
    "MRK": "Merck",
    "PFE": "Pfizer",
    # Financials (broader)
    "GS": "Goldman Sachs",
    "WFC": "Wells Fargo",
    # Staples (broader)
    "KO": "Coca-Cola",
    "PEP": "PepsiCo",
    # Semis (broader)
    "INTC": "Intel",
    "QCOM": "Qualcomm",
    "TXN": "Texas Instruments",
}

# Sector ETFs — sector-level exposure for rotation analysis (and energy/gas funds).
DEFAULT_SECTOR_ETFS: dict[str, str] = {
    "XLE": "Energy Select Sector",
    "XOP": "Oil & Gas Exploration & Production",
    "UNG": "United States Natural Gas Fund",
    "USO": "United States Oil Fund",
    "XLK": "Technology Select Sector",
    "XLF": "Financials Select Sector",
    "XLV": "Health Care Select Sector",
    "XLP": "Consumer Staples Select Sector",
    "XLY": "Consumer Discretionary Select Sector",
    "XLI": "Industrials Select Sector",
    "XLU": "Utilities Select Sector",
    "XLB": "Materials Select Sector",
    "XLRE": "Real Estate Select Sector",
}

# Everything tracked by default when AI_SEMA_INDEX_TICKERS is unset: the major
# indices, sector ETFs, plus the large-cap stocks above.
DEFAULT_TICKERS: dict[str, str] = {
    **DEFAULT_INDEX_TICKERS,
    **DEFAULT_SECTOR_ETFS,
    **DEFAULT_STOCK_TICKERS,
}

# Comma-separated list of tickers; overrides DEFAULT_TICKERS when set.
TICKERS_ENV_VAR = "AI_SEMA_INDEX_TICKERS"


def get_tracked_tickers() -> list[str]:
    """Return the tickers to track.

    Reads a comma-separated list from the ``AI_SEMA_INDEX_TICKERS`` environment
    variable. Falls back to the keys of ``DEFAULT_TICKERS`` (indices + major
    large-cap stocks) when the variable is unset or empty after stripping.
    """
    raw = os.environ.get(TICKERS_ENV_VAR, "")
    tickers = [part.strip() for part in raw.split(",") if part.strip()]
    return tickers or list(DEFAULT_TICKERS)


def _download_history(ticker: str, period: str) -> pd.DataFrame:
    """Provider boundary: the ONLY function that talks to yfinance.

    yfinance is imported lazily so that importing this module (and mocking this
    function in tests) never requires the network or the yfinance package.
    """
    import yfinance as yf

    return yf.Ticker(ticker).history(period=period)


def fetch_index_history(ticker: str, lookback_days: int = 30) -> pd.Series:
    """Return a pandas Series of closing prices for ``ticker``.

    The series is indexed by date and named after the ticker. Raises
    ``ValueError`` for a non-positive lookback or when the provider returns no
    usable price data.
    AI_SEMA_SNAPSHOT_PIN replays a 'us-free' snapshot with no provider call; each live series is merged into today's snapshot.
    """
    if lookback_days <= 0:
        raise ValueError("lookback_days must be a positive integer")
    pinned = _pinned_frame(US_FREE_SNAPSHOT_SOURCE)
    if pinned is not None:
        if ticker not in pinned.columns:
            raise ValueError(f"No price data returned for ticker {ticker!r}")
        return pinned[ticker].dropna()
    frame =_download_history(ticker, f"{lookback_days}d")
    if frame.empty or "Close" not in frame.columns:
        raise ValueError(f"No price data returned for ticker {ticker!r}")
    close = frame["Close"].copy()
    close.name = ticker
    _store_frame(close.to_frame(), US_FREE_SNAPSHOT_SOURCE)
    return close


# --- Sharadar batched price source (additive; isolated from the yfinance path above) ---

# Yahoo index symbols are absent from Sharadar; map each to a liquid ETF proxy
# that lives in the SFP fund table. Callers stay keyed by the original symbol.
INDEX_ETF_PROXY: dict[str, str] = {
    "^GSPC": "SPY",
    "^NDX": "QQQ",
    "^DJI": "DIA",
    "^RUT": "IWM",
    "^IXIC": "ONEQ",
}

SEP_TABLE = "SHARADAR/SEP"
SFP_TABLE = "SHARADAR/SFP"
SHARADAR_CLOSE_COL = "closeadj"
SHARADAR_DATE_COL = "date"
SHARADAR_TICKER_COL = "ticker"

# Sharadar/get_table accepts many tickers per call; chunk to stay polite.
_SHARADAR_CHUNK_SIZE = 100


def _sharadar_fetch(table: str, **params) -> pd.DataFrame:
    """Provider boundary: the ONLY function that talks to nasdaqdatalink.

    The API key is read from ``SHARADAR_API_KEY`` (falling back to
    ``NASDAQ_DATA_LINK_API_KEY``); a missing key raises a clear ``RuntimeError``
    before any network call. nasdaqdatalink is imported lazily so importing this
    module (and monkeypatching this function in tests) needs no network or key.
    """
    import nasdaqdatalink

    api_key = os.environ.get("SHARADAR_API_KEY") or os.environ.get(
        "NASDAQ_DATA_LINK_API_KEY"
    )
    if not api_key:
        raise RuntimeError(
            "Sharadar API key not set: define SHARADAR_API_KEY "
            "(or NASDAQ_DATA_LINK_API_KEY)"
        )
    nasdaqdatalink.ApiConfig.api_key = api_key
    return nasdaqdatalink.get_table(table, paginate=True, **params)


US_BATCHED_SNAPSHOT_SOURCE = "us-batched"
US_FREE_SNAPSHOT_SOURCE = "us-free"


def _pinned_frame(source: str) -> pd.DataFrame | None:
    """The snapshot named by AI_SEMA_SNAPSHOT_PIN, or None when unset. A pin whose
    source segment is not ``source`` raises ValueError (no provider call, no fallback)."""
    from ai_sema import snapshot_store, tsmom_backtest

    pin = tsmom_backtest._pinned_name()
    if pin is None:
        return None
    if pin.split(snapshot_store.NAME_SEPARATOR)[0] != source:
        raise ValueError(
            f"{tsmom_backtest.SNAPSHOT_PIN_ENV}={pin!r} does not name a {source!r} snapshot"
        )
    return snapshot_store.load_snapshot(pin, snapshot_store.DEFAULT_ROOT)


def _store_frame(frame: pd.DataFrame, source: str) -> None:
    """Merge non-empty ``frame`` into today's
    ``source`` snapshot (new values win; columns sorted)."""
    from ai_sema import snapshot_store

    if frame.empty:
        return
    today = date.today()
    root = snapshot_store.DEFAULT_ROOT
    name = snapshot_store.snapshot_name(source, today, today)
    if name in snapshot_store.list_snapshots(root):
        frame = frame.combine_first(snapshot_store.load_snapshot(name, root))
    snapshot_store.save_snapshot(
        frame.sort_index(axis=1),
        source=source,
        as_of=today,
        pulled_on=today,
        root=root,
        overwrite=True,
    )


def fetch_histories(tickers, lookback_days: int = 400) -> dict[str, pd.Series]:
    """Batched Sharadar close-price history for many tickers.

    Index symbols (e.g. ``^GSPC``) are resolved to their ETF proxy in the SFP
    fund table; all other tickers are read from SEP. Symbols are grouped by
    table and fetched in chunks of <= 100 via :func:`_sharadar_fetch`. Returns a
    mapping from the ORIGINAL requested ticker to an ascending-by-date close
    Series; tickers with no returned rows are omitted.
    AI_SEMA_SNAPSHOT_PIN replays a 'us-batched' snapshot with no provider call; each live result is merged into today's snapshot.
    """
    pinned = _pinned_frame(US_BATCHED_SNAPSHOT_SOURCE)
    if pinned is not None:
        return {t: pinned[t].dropna() for t in tickers if t in pinned.columns}

    start = (date.today() - timedelta(days=lookback_days)).isoformat()

    # original ticker -> (fetch_symbol, table)
    resolved: dict[str, tuple[str, str]] = {}
    for t in tickers:
        if t in INDEX_ETF_PROXY:
            resolved[t] = (INDEX_ETF_PROXY[t], SFP_TABLE)
        else:
            resolved[t] = (t, SEP_TABLE)

    # group unique fetch_symbols by table, preserving request order
    by_table: dict[str, list[str]] = {}
    for fetch_symbol, table in resolved.values():
        bucket = by_table.setdefault(table, [])
        if fetch_symbol not in bucket:
            bucket.append(fetch_symbol)

    series_by_symbol: dict[str, pd.Series] = {}
    for table, symbols in by_table.items():
        for i in range(0, len(symbols), _SHARADAR_CHUNK_SIZE):
            chunk = symbols[i : i + _SHARADAR_CHUNK_SIZE]
            frame = _sharadar_fetch(table, ticker=chunk, date={"gte": start})
            if frame is None or frame.empty:
                continue
            missing = [
                col
                for col in (SHARADAR_TICKER_COL, SHARADAR_DATE_COL, SHARADAR_CLOSE_COL)
                if col not in frame.columns
            ]
            if missing:
                warnings.warn(
                    f"Sharadar table {table} response missing columns {missing!r}; "
                    "skipping chunk"
                )
                continue
            for symbol in chunk:
                rows = frame[frame[SHARADAR_TICKER_COL] == symbol]
                if rows.empty:
                    continue
                s = pd.Series(
                    rows[SHARADAR_CLOSE_COL].to_numpy(),
                    index=pd.to_datetime(rows[SHARADAR_DATE_COL]),
                ).sort_index()
                s.name = symbol
                series_by_symbol[symbol] = s

    out: dict[str, pd.Series] = {}
    for original, (fetch_symbol, _table) in resolved.items():
        if fetch_symbol in series_by_symbol:
            s = series_by_symbol[fetch_symbol].copy()
            s.name = original
            out[original] = s
    _store_frame(pd.DataFrame(out), US_BATCHED_SNAPSHOT_SOURCE)
    return out
