"""Glanceable daily paper-portfolio summary built from the on-disk ledger.

Pure: record-in, string-out, so the exact formatting is unit-testable without
any Telegram network call. The daily-cycle run path reads the ledger's equity
rows (see ai_sema/ledger.py) and hands the string to a thin bot send wrapper.
"""
from __future__ import annotations

from collections.abc import Mapping, Sequence

from ai_sema.pnl import compute_pnl


def _equity_rows(records: Sequence[Mapping]) -> list[dict]:
    """Ledger 'equity' rows in append order (ai_sema/ledger.py schema)."""
    return [r for r in records if r.get("kind") == "equity"]


def _tracked_baskets_section(
    baskets: Mapping[str, tuple[Sequence[Mapping], str]],
) -> str:
    lines: list[str] = ["Tracked Baskets"]
    for name, (basket_records, validation_status) in baskets.items():
        result = compute_pnl(list(basket_records))
        if result.pnl is None:
            lines.append(f"  {name}: P&L n/a [{validation_status}]")
        else:
            lines.append(f"  {name}: P&L {result.pnl:+,.2f} [{validation_status}]")
    return "\n".join(lines)


def build_daily_summary(
    records: Sequence[Mapping],
    baskets: Mapping[str, tuple[Sequence[Mapping], str]] | None = None,
) -> str:
    """Build a one-message summary string from ledger records.

    Uses the latest 'equity' row for end-of-day equity + cash, and the prior
    'equity' row (if any) to compute the day change. With no equity rows yet a
    clear 'no data' line is returned; with exactly one row the day change is
    reported as first-day (n/a).

    baskets maps basket_name -> (records, validation_status). When provided, a
    tracked-baskets section is appended showing per-basket P&L from
    ai_sema/pnl.py, each figure labeled with its validation_status.
    """
    rows = _equity_rows(records)
    if not rows:
        parts = ["\U0001F4CA Paper portfolio: no end-of-day equity recorded yet."]
    else:
        latest = rows[-1]
        eod = float(latest["equity"])
        cash = float(latest["cash"])
        as_of = latest.get("date", "?")
        invested = eod - cash
        if len(rows) >= 2:
            prior = float(rows[-2]["equity"])
            change = eod - prior
            pct = (change / prior * 100.0) if prior else 0.0
            day_line = f"Day P&L: {change:+,.2f} ({pct:+.2f}%)"
        else:
            day_line = "Day P&L: n/a (first record)"
        parts = [
            f"\U0001F4CA Paper portfolio — {as_of}",
            f"Equity: ${eod:,.2f}",
            day_line,
            f"Cash: ${cash:,.2f} | Invested: ${invested:,.2f}",
        ]
    if baskets:
        parts.append("")
        parts.append(_tracked_baskets_section(baskets))
    return "\n".join(parts)
