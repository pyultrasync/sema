"""Basket ledger + live mark-to-market — the engine behind the bot's `track` command.

Every basket the bot hands out (basket / basket-fast / basket-canada / …) is
auto-recorded here as {id, kind, entry_date, budget, alloc}. `track` then marks
each open basket to market: entry price = first close ON or AFTER the entry date,
current price = latest close (the same convention used for manual P&L checks).
Only the cash allocation is stored — prices are fetched fresh both ends, so the
ledger stays tiny and marks are always consistent with the provider's adjusted
closes.

Storage: append-only JSONL (default state/baskets.jsonl, override with
SEMA_TRACK_LEDGER). I/O boundaries (`_fetch_series`) are injectable for tests.
US funds come from Sharadar SFP, US common stocks (incl. dotted share classes such as
BRK.B) from Sharadar SEP; symbols with an exchange suffix (e.g. XIU.TO)
come from EODHD. A ticker whose prices can't be fetched is carried at cost and
flagged, never crashes the mark.
"""
from __future__ import annotations

import datetime
import json
import os
from typing import Callable

LEDGER_ENV = "SEMA_TRACK_LEDGER"
DEFAULT_LEDGER = os.path.join("state", "baskets.jsonl")


def _ledger_path(path: str | None = None) -> str:
    if path:
        return path
    value = os.environ.get(LEDGER_ENV, "")
    return value if value.strip() else DEFAULT_LEDGER


def list_baskets(path: str | None = None) -> list[dict]:
    """All recorded baskets, oldest first. Missing/empty ledger -> []."""
    p = _ledger_path(path)
    if not os.path.exists(p):
        return []
    out: list[dict] = []
    with open(p) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def record_basket(
    kind: str,
    alloc: dict[str, float],
    budget: float,
    asof: str | None = None,
    path: str | None = None,
) -> dict:
    """Append a basket to the ledger and return the stored entry (with its id).

    ``alloc`` is {ticker: cash amount at entry}. Empty allocations are not recorded
    (returns {}). The id is 1 + the max existing id, so ids stay stable under
    untrack.
    """
    if not alloc:
        return {}
    if asof is None:
        asof = datetime.date.today().isoformat()
    existing = list_baskets(path)
    next_id = 1 + max((int(e.get("id", 0)) for e in existing), default=0)
    entry = {
        "id": next_id,
        "kind": kind,
        "entry_date": asof,
        "budget": float(budget),
        "alloc": {str(t): float(a) for t, a in alloc.items()},
    }
    p = _ledger_path(path)
    parent = os.path.dirname(p)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(p, "a") as fh:
        fh.write(json.dumps(entry) + "\n")
    return entry


def remove_basket(basket_id: int, path: str | None = None) -> bool:
    """Drop one basket by id (rewrites the ledger). True if something was removed."""
    entries = list_baskets(path)
    kept = [e for e in entries if int(e.get("id", -1)) != int(basket_id)]
    if len(kept) == len(entries):
        return False
    p = _ledger_path(path)
    with open(p, "w") as fh:
        for e in kept:
            fh.write(json.dumps(e) + "\n")
    return True


US_SHARE_CLASSES = frozenset({"A", "B", "C"})


def _is_us_share_class(ticker: str) -> bool:
    """True for a US primary share class written with a dot (BRK.B, BF.A): one dot,
    an alphabetic base and a class letter in US_SHARE_CLASSES. Exchange suffixes
    (XIU.TO, IVV.US) are never share-class letters, so they stay on EODHD."""
    base, sep, cls = ticker.partition(".")
    return sep == "." and base.isalpha() and cls in US_SHARE_CLASSES


def _fetch_series(ticker: str, start: str, end: str) -> list[tuple[str, float]]:
    """[(iso_date, adjusted_close)] ascending. US funds via Sharadar SFP, US common
    stocks (incl. dotted share classes like BRK.B) via Sharadar SEP when SFP has no
    rows; exchange-suffixed symbols (e.g. XIU.TO) via EODHD."""
    if "." in ticker and not _is_us_share_class(ticker):
        from ai_sema import eodhd

        rows = eodhd.fetch_eod_closes(ticker, start, end)
        return sorted(((str(d)[:10], float(c)) for d, c in rows), key=lambda kv: kv[0])
    from ai_sema import universe

    frame = universe._fetch_table(universe.SFP_TABLE, ticker=ticker, date={"gte": start, "lte": end})
    close_col = universe.SFP_CLOSE_COL
    if len(frame) == 0:
        frame = universe._fetch_table(universe.SEP_TABLE, ticker=ticker, date={"gte": start, "lte": end})
        close_col = universe.SEP_CLOSE_COL
    if len(frame) == 0 or universe.SEP_DATE_COL not in frame.columns or close_col not in frame.columns:
        return []
    frame = frame.sort_values(universe.SEP_DATE_COL, ascending=True)
    return [
        (str(d)[:10], float(c))
        for d, c in zip(frame[universe.SEP_DATE_COL], frame[close_col])
    ]


def mark_basket(
    entry: dict,
    asof: str | None = None,
    fetch_series: Callable[[str, str, str], list[tuple[str, float]]] | None = None,
) -> dict:
    """Mark one ledger entry to market. Entry price = first close ON/AFTER entry_date;
    current = latest close <= asof. Unfetchable tickers are carried at cost and listed
    in ``missing``; a basket recorded today (no close yet) is flagged ``pending``.
    """
    if asof is None:
        asof = datetime.date.today().isoformat()
    fetch = fetch_series or _fetch_series
    entry_date = entry["entry_date"]
    fetch_start = (datetime.date.fromisoformat(entry_date) - datetime.timedelta(days=7)).isoformat()
    rows: list[dict] = []
    missing: list[str] = []
    total_now = 0.0
    total_cost = 0.0
    for ticker, amount in entry["alloc"].items():
        total_cost += amount
        try:
            series = fetch(ticker, fetch_start, asof)
        except Exception:
            series = []
        base = next(((d, c) for d, c in series if d >= entry_date), None)
        if base is None or base[1] <= 0:
            missing.append(ticker)
            total_now += amount
            rows.append({"ticker": ticker, "amount": amount, "ret": None, "pnl": 0.0})
            continue
        last_close = series[-1][1]
        ret = last_close / base[1] - 1.0
        value = amount * (1.0 + ret)
        total_now += value
        rows.append({"ticker": ticker, "amount": amount, "ret": ret, "pnl": value - amount})
    rows.sort(key=lambda r: -(r["pnl"]))
    days = (datetime.date.fromisoformat(asof) - datetime.date.fromisoformat(entry_date)).days
    pnl = total_now - total_cost
    return {
        "id": entry["id"],
        "kind": entry["kind"],
        "entry_date": entry_date,
        "days": days,
        "budget": entry.get("budget", total_cost),
        "total_cost": total_cost,
        "total_now": total_now,
        "pnl": pnl,
        "pct": (pnl / total_cost) if total_cost else 0.0,
        "rows": rows,
        "missing": missing,
        "pending": len(missing) == len(rows) and days == 0,
    }


def mark_all(asof: str | None = None, path: str | None = None, fetch_series=None) -> list[dict]:
    """Mark every recorded basket. Order: oldest entry first."""
    return [mark_basket(e, asof=asof, fetch_series=fetch_series) for e in list_baskets(path)]
