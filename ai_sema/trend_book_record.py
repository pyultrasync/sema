"""Live forward record of the recorded trend book beside DBMF: it reads and returns lines only.

A month's row prices the weights as recorded, on the source its ledger entry names, from the
first close after the entry's date to the first close after the next entry's date. The entry
day's own close is not used because it may predate the book. Cost follows tsmom.book_return:
tsmom.DEFAULT_COST on turnover against the previous recorded book, the first book bought from
cash. Prices come straight from the provider boundaries, so nothing is stored or replayed.
"""
from __future__ import annotations

import datetime
import math
from pathlib import Path

from ai_sema import market_data, trend_book_ledger, tsmom, universe

BENCHMARK = "DBMF"
BOUNDARY_DAYS = 10  # calendar days after an entry in which its first close must appear


def _closes(source: str, ticker: str, start: datetime.date, today: datetime.date) -> dict[str, float]:
    """{ISO day: adjusted close} for start < day < today; {} when the source gives nothing."""
    try:
        if source == tsmom.BOOK_PRICE_SOURCE:
            frame = universe._fetch_table(
                source, ticker=ticker, date={"gte": start.isoformat(), "lte": today.isoformat()}
            )
            pairs = list(zip(frame[universe.SEP_DATE_COL], frame[universe.SFP_CLOSE_COL]))
        elif source == tsmom.KEYLESS_PRICE_SOURCE:
            frame = market_data._download_history(ticker, f"{(today - start).days + 1}d")
            pairs = list(frame["Close"].items())
        else:
            return {}
        closes = {str(day)[:10]: float(close) for day, close in pairs}
    except Exception:  # any provider failure is reported as a missing price, never replaced
        return {}
    first, last = start.isoformat(), today.isoformat()
    return {d: c for d, c in closes.items() if first < d < last and math.isfinite(c) and c > 0}


def _boundary(series: dict[str, dict[str, float]], entry_day: datetime.date) -> str | None:
    """The first day after entry_day on which any of the instruments has a close."""
    first = entry_day.isoformat()
    last = (entry_day + datetime.timedelta(days=BOUNDARY_DAYS)).isoformat()
    return min((d for closes in series.values() for d in closes if first < d <= last), default=None)


def _gap_months(day: datetime.date, following: datetime.date) -> list[str]:
    """Calendar months strictly between the months of two entries."""
    first, last = day.year * 12 + day.month, following.year * 12 + following.month
    return [f"{(m - 1) // 12}-{(m - 1) % 12 + 1:02d}" for m in range(first + 1, last)]


def report_lines(path: Path, today: datetime.date, *, book_only: bool = False) -> list[str]:
    """The printable report; raises trend_book_ledger.LedgerUnreadable on a damaged ledger.
    book_only prints the same months and book figures without the benchmark, the price source or the instruments a price is missing for.
    """
    entries = sorted(trend_book_ledger._read_entries(path), key=lambda e: e["date"])
    if not entries:
        return ["Trend book live forward record: no record yet"]
    days = [datetime.date.fromisoformat(e["date"]) for e in entries]
    cache: dict[tuple[str, str], dict[str, float]] = {}
    rows: list[str] = []
    notes: list[str] = []
    priced: list[tuple[float, float]] = []
    previous: dict[str, float] = {}
    for i, entry in enumerate(entries):
        month, source, weights = entry["date"][:7], entry["source"], entry["weights"]
        still_open = f"{month}: still open, left out of the rows, the count and the total"
        if i + 1 == len(entries):
            notes.append(still_open)
            break
        for gap in _gap_months(days[i], days[i + 1]):
            notes.append(f"{gap}: no book recorded; the {month} row runs on to the next recorded book")
        tickers = list(dict.fromkeys([t for t, w in weights.items() if w != 0] + [BENCHMARK]))
        for ticker in tickers:
            if (source, ticker) not in cache:
                cache[source, ticker] = _closes(source, ticker, days[0], today)
        series = {t: cache[source, t] for t in tickers}
        start, end = _boundary(series, days[i]), _boundary(series, days[i + 1])
        before, previous = previous, weights
        waiting = not end and (today - days[i + 1]).days <= BOUNDARY_DAYS
        if waiting and (start or (today - days[i]).days <= BOUNDARY_DAYS):
            notes.append(still_open)
            continue
        missing = [t for t in tickers if start not in series[t] or end not in series[t]]
        if missing:
            detail = (
                f" for {', '.join(missing)} from {source} "
                f"({start or 'no start close'} to {end or 'no end close'})"
            )
            rows.append(f"{month}  not priced: missing price{'' if book_only else detail}")
            continue
        returns = {t: series[t][end] / series[t][start] - 1 for t in tickers}
        book = tsmom.book_return(weights, returns, before, cost=tsmom.DEFAULT_COST)
        priced.append((book, returns[BENCHMARK]))
        beside = "" if book_only else f"  {returns[BENCHMARK]:+10.3%}  {source}"
        rows.append(f"{month}  {start}  {end}  {book:+10.3%}{beside}")
    lines = [
        "Trend book live forward record (not a backtest)",
        f"start date: {entries[0]['date']}",
        f"months priced: {len(priced)}",
        f"book return is after {tsmom.DEFAULT_COST:.2%} cost on turnover; the first book is bought from cash",
        f"{'returns' if book_only else 'both columns'} use closes adjusted for distributions, "
        "from the first close after each entry",
    ]
    if rows:
        beside = "" if book_only else f"  {BENCHMARK:>10}  source"
        lines += ["", f"{'month':7}  {'from':10}  {'to':10}  {'book':>10}{beside}", *rows]
    if priced:
        book_total = math.prod(1 + b for b, _ in priced) - 1
        benchmark_total = math.prod(1 + d for _, d in priced) - 1
        beside = "" if book_only else f"  {benchmark_total:+10.3%}"
        lines.append(f"{'total':31}  {book_total:+10.3%}{beside}  compounded over the priced months")
    return lines + ([""] + notes if notes else [])
