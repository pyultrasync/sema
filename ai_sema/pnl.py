"""Absolute P&L computation from ledger equity records.

Given ledger records for a basket (produced by ai_sema.ledger), returns the
absolute P&L = latest recorded equity price - entry price. No network I/O;
no external price sources. All prices come solely from ledger-recorded values.
"""
from __future__ import annotations

import dataclasses
from collections.abc import Sequence


@dataclasses.dataclass
class PnlResult:
    entry_price: float | None
    latest_price: float | None
    n_days: int
    pnl: float | None


def compute_pnl(records: Sequence[dict]) -> PnlResult:
    """Compute absolute P&L summary from ledger records for one basket.

    Args:
        records: Ledger records (dicts with 'kind', 'date', and kind-specific
                 fields). Only 'equity' kind records are consumed.

    Returns:
        PnlResult with entry_price (first dated equity), latest_price (last
        dated equity), n_days (count of distinct equity dates), and
        pnl = latest_price - entry_price. All fields are None when no equity
        records are present.
    """
    equity_by_date: dict[str, float] = {}
    for rec in records:
        if rec.get("kind") == "equity":
            equity_by_date[rec.get("date", "")] = float(rec["equity"])

    sorted_dates = sorted(equity_by_date)
    n_days = len(sorted_dates)

    if n_days == 0:
        return PnlResult(entry_price=None, latest_price=None, n_days=0, pnl=None)

    entry_price = equity_by_date[sorted_dates[0]]
    latest_price = equity_by_date[sorted_dates[-1]]

    return PnlResult(
        entry_price=entry_price,
        latest_price=latest_price,
        n_days=n_days,
        pnl=latest_price - entry_price,
    )
