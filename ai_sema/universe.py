"""Point-in-time, survivorship-free S&P 500 universe backed by Sharadar.

Which tickers were *actually* S&P 500 members as of a historical date — including
names since removed/delisted — plus delisting-inclusive adjusted price history, so a
future ranking run can select only from what was knowable then (eliminating
survivorship bias).

The Nasdaq Data Link (Sharadar) SDK is isolated behind a single private boundary
`_fetch_table`, mirroring market_data._download_history: the SDK is imported lazily
so importing this module — and monkeypatching the boundary in tests — never requires
the network, the nasdaqdatalink package, or an API key. This module only creates the
data layer; wiring rank.py to consume it is a deliberately separate future run.
"""
from __future__ import annotations

import os
import warnings

import pandas as pd

# Sharadar table identifiers.
SP500_TABLE = "SHARADAR/SP500"
SEP_TABLE = "SHARADAR/SEP"

# Sharadar SP500 (index-membership actions) column names.
SP500_DATE_COL = "date"
SP500_ACTION_COL = "action"
SP500_TICKER_COL = "ticker"

# Sharadar SEP (delisting-inclusive equity prices) column names.
SEP_TICKER_COL = "ticker"
SEP_DATE_COL = "date"
SEP_CLOSE_COL = "closeadj"

# Sharadar SFP (ETF / fund adjusted prices) identifiers; the SFP 'date' column is
# the same as SEP's, so SEP_DATE_COL is reused for date alignment.
SFP_TABLE = "SHARADAR/SFP"
SFP_CLOSE_COL = "closeadj"

# Membership action literals (compared case-insensitively).
ACTION_ADDED = "added"
ACTION_REMOVED = "removed"
ACTION_HISTORICAL = "historical"
ACTION_CURRENT = "current"

# Sharadar SF1 (point-in-time fundamentals) identifiers.
SF1_TABLE = "SHARADAR/SF1"
SF1_DIMENSION = "ART"
SF1_DATEKEY_COL = "datekey"
SF1_TICKER_COL = "ticker"

# Environment variables holding the Sharadar / Nasdaq Data Link API key.
PRIMARY_API_KEY_ENV = "SHARADAR_API_KEY"
FALLBACK_API_KEY_ENV = "NASDAQ_DATA_LINK_API_KEY"


def _api_key() -> str:
    """The Sharadar API key, or the one-line missing-key RuntimeError."""
    api_key = os.environ.get(PRIMARY_API_KEY_ENV) or os.environ.get(FALLBACK_API_KEY_ENV)
    if not api_key:
        raise RuntimeError(
            f"No Sharadar API key found; set {PRIMARY_API_KEY_ENV} "
            f"(or {FALLBACK_API_KEY_ENV})."
        )
    return api_key


def _fetch_table(table: str, /, **params) -> pd.DataFrame:
    """Provider boundary: the ONLY function that talks to nasdaqdatalink.

    Reads the API key from SHARADAR_API_KEY, falling back to
    NASDAQ_DATA_LINK_API_KEY, and raises a clear RuntimeError naming the env var
    when neither is set. nasdaqdatalink is imported lazily so importing this
    module (and monkeypatching this function in tests) never requires the
    network or the nasdaqdatalink package.

    ``table`` is positional-only, so a column filter that is itself named ``table`` (the SHARADAR/TICKERS ``table="SEP"`` filter) travels in ``params`` to the SDK.
    """
    api_key = _api_key()
    import nasdaqdatalink

    nasdaqdatalink.ApiConfig.api_key = api_key
    return nasdaqdatalink.get_table(table, paginate=True, **params)


def pit_membership(as_of) -> set[str]:
    """Return the set of S&P 500 tickers that were members as of ``as_of``.

    A ticker is a member iff it appears in the most-recent snapshot (action in
    {historical, current}, case-insensitive) dated on-or-before ``as_of``. Rows
    with action in {added, removed} do not contribute to membership. Snapshots
    dated after ``as_of`` are ignored. A missing expected column triggers
    warn-and-continue (returns an empty set).
    """
    frame = _fetch_table(SP500_TABLE)
    for col in (SP500_DATE_COL, SP500_ACTION_COL, SP500_TICKER_COL):
        if col not in frame.columns:
            warnings.warn(
                f"{SP500_TABLE} missing expected column {col!r}; "
                "returning empty membership."
            )
            return set()
    as_of_ts = pd.Timestamp(as_of)
    work = frame.copy()
    work["_date"] = pd.to_datetime(work[SP500_DATE_COL])
    work["_action"] = work[SP500_ACTION_COL].astype(str).str.strip().str.lower()
    snap = work[work["_action"].isin({ACTION_HISTORICAL, ACTION_CURRENT})]
    snap = snap[snap["_date"] <= as_of_ts]
    if snap.empty:
        return set()
    latest_date = snap["_date"].max()
    snap = snap[snap["_date"] == latest_date]
    return set(snap[SP500_TICKER_COL])


def fetch_prices(tickers, start, end) -> dict[str, list[float]]:
    """Return SEP ``closeadj`` price history per ticker, ascending by date.

    Returns dict[str, list[float]] ordered by ascending date. Tickers with no
    returned rows are omitted (never fabricated). A missing expected column
    triggers warn-and-continue (the ticker is skipped).
    """
    out: dict[str, list[float]] = {}
    for ticker in tickers:
        frame = _fetch_table(
            SEP_TABLE,
            ticker=ticker,
            date={"gte": str(start), "lte": str(end)},
        )
        if frame.empty:
            continue
        missing = [c for c in (SEP_DATE_COL, SEP_CLOSE_COL) if c not in frame.columns]
        if missing:
            warnings.warn(
                f"{SEP_TABLE} missing expected column(s) {missing!r} for "
                f"{ticker!r}; skipping."
            )
            continue
        ordered = frame.sort_values(SEP_DATE_COL)
        out[ticker] = [float(v) for v in ordered[SEP_CLOSE_COL].tolist()]
    return out


def fetch_fund_aligned(ticker, dates) -> list[float | None]:
    """Return SHARADAR/SFP ``closeadj`` for ``ticker`` aligned 1:1 to ``dates``.

    Fetches SFP ``closeadj`` over ``[dates[0], dates[-1]]`` through the
    ``_fetch_table`` boundary (which sets ``paginate`` internally; no ``paginate``
    arg is passed here), builds a ``{normalized_date: closeadj}`` map, and returns a
    list the same length as ``dates`` holding the adjusted close where an SFP row
    exists for that date and ``None`` otherwise. Both the SFP row dates and
    ``dates`` are normalized with ``pd.to_datetime(x).strftime('%Y-%m-%d')`` before
    matching, so a time component on either side never defeats the join. An empty
    ``dates`` returns ``[]``; an empty frame or a missing expected column
    warns-and-continues, returning an all-``None`` list (never raising) so the
    caller can skip the comparison gracefully.
    """
    if not dates:
        return []
    lo = pd.to_datetime(dates[0]).strftime("%Y-%m-%d")
    hi = pd.to_datetime(dates[-1]).strftime("%Y-%m-%d")
    frame = _fetch_table(SFP_TABLE, ticker=ticker, date={"gte": lo, "lte": hi})
    if frame.empty:
        return [None] * len(dates)
    missing = [c for c in (SEP_DATE_COL, SFP_CLOSE_COL) if c not in frame.columns]
    if missing:
        warnings.warn(
            f"{SFP_TABLE} missing expected column(s) {missing!r} for "
            f"{ticker!r}; returning all-None."
        )
        return [None] * len(dates)
    date_to_close = {
        pd.to_datetime(d).strftime("%Y-%m-%d"): float(v)
        for d, v in zip(frame[SEP_DATE_COL].tolist(), frame[SFP_CLOSE_COL].tolist())
    }
    return [date_to_close.get(pd.to_datetime(d).strftime("%Y-%m-%d")) for d in dates]


def price_coverage(requested, retrieved) -> dict:
    """Summarize how many requested tickers had price data retrieved.

    Returns {'requested', 'retrieved', 'missing' (sorted), 'coverage_pct'} where
    coverage_pct is len(requested & retrieved) / len(requested) in [0, 1], and is
    0.0 when ``requested`` is empty.
    """
    requested_set = set(requested)
    retrieved_set = set(retrieved)
    missing = sorted(requested_set - retrieved_set)
    covered = requested_set & retrieved_set
    coverage_pct = len(covered) / len(requested_set) if requested_set else 0.0
    return {
        "requested": len(requested_set),
        "retrieved": len(retrieved_set),
        "missing": missing,
        "coverage_pct": coverage_pct,
    }


def pit_price_panel(tickers, start, end) -> dict:
    """Return a date-aligned PIT price panel for ``tickers`` over [start, end].

    Fetches SEP ``closeadj`` rows per ticker through the ``_fetch_table`` boundary
    and aligns them positionally onto the ascending sorted union of every returned
    SEP date. Returns ``{'dates', 'closes', 'coverage'}`` where ``dates`` is the
    ascending sorted union of all returned dates (as strings), ``closes`` maps each
    ticker with >=1 returned row to a list of the same length as ``dates`` (adjusted
    close where a row exists for that date, ``None`` in pre-listing/post-delisting
    gaps, never forward-filled), and ``coverage`` is ``price_coverage(tickers,
    retrieved)`` with ``retrieved`` the tickers having >=1 non-None close. A missing
    expected SEP column triggers warn-and-continue: that ticker is skipped.
    """
    per_ticker: dict[str, dict] = {}
    all_dates: set = set()
    for ticker in tickers:
        frame = _fetch_table(
            SEP_TABLE,
            ticker=ticker,
            date={"gte": str(start), "lte": str(end)},
        )
        if frame.empty:
            continue
        missing = [c for c in (SEP_DATE_COL, SEP_CLOSE_COL) if c not in frame.columns]
        if missing:
            warnings.warn(
                f"{SEP_TABLE} missing expected column(s) {missing!r} for "
                f"{ticker!r}; skipping."
            )
            continue
        ordered = frame.sort_values(SEP_DATE_COL)
        date_to_close = {
            str(d): float(v)
            for d, v in zip(
                ordered[SEP_DATE_COL].tolist(), ordered[SEP_CLOSE_COL].tolist()
            )
        }
        per_ticker[ticker] = date_to_close
        all_dates.update(date_to_close.keys())
    dates = sorted(all_dates)
    closes: dict[str, list] = {}
    for ticker, date_to_close in per_ticker.items():
        closes[ticker] = [date_to_close.get(d) for d in dates]
    retrieved = [t for t, col in closes.items() if any(v is not None for v in col)]
    coverage = price_coverage(tickers, retrieved)
    return {"dates": dates, "closes": closes, "coverage": coverage}


def fetch_fundamentals(tickers, as_of, fields) -> dict[str, dict]:
    """Return most-recent point-in-time SF1 fundamentals per ticker as of ``as_of``.

    Fetches SHARADAR/SF1 (dimension ART) per ticker through the ``_fetch_table``
    boundary, keeps only rows whose ``datekey`` is on-or-before ``as_of`` (no
    look-ahead; ``datekey`` is the PIT key, never ``reportperiod`` or ARQ/MR*),
    selects the single most-recent qualifying row, and reads each requested field.
    Tickers with no qualifying row are omitted (never fabricated). A missing
    ``datekey`` column warns-and-continues (the ticker is skipped); a missing
    requested field column warns-and-continues (that field is omitted, treated
    neutrally downstream). NaN field values are returned as None. Returns
    ``dict[str, dict]`` mapping ticker -> {field: float|None}.
    """
    as_of_ts = pd.Timestamp(as_of)
    out: dict[str, dict] = {}
    for ticker in tickers:
        frame = _fetch_table(
            SF1_TABLE,
            ticker=ticker,
            dimension=SF1_DIMENSION,
        )
        if frame.empty:
            continue
        if SF1_DATEKEY_COL not in frame.columns:
            warnings.warn(
                f"{SF1_TABLE} missing expected column {SF1_DATEKEY_COL!r} for "
                f"{ticker!r}; skipping."
            )
            continue
        work = frame.copy()
        work["_datekey"] = pd.to_datetime(work[SF1_DATEKEY_COL])
        qualifying = work[work["_datekey"] <= as_of_ts]
        if qualifying.empty:
            continue
        row = qualifying.sort_values("_datekey").iloc[-1]
        record: dict = {}
        for field in fields:
            if field not in frame.columns:
                warnings.warn(
                    f"{SF1_TABLE} missing expected column {field!r} for "
                    f"{ticker!r}; treating as neutral."
                )
                continue
            value = row[field]
            record[field] = None if pd.isna(value) else float(value)
        out[ticker] = record
    return out
