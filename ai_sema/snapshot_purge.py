"""By-hand purge of every held snapshot of one provider.

A snapshot's source is the first ``snapshot_store.NAME_SEPARATOR`` segment of
its name; PROVIDER_BY_SOURCE maps each source to the provider it was fetched
from. Nothing deletes automatically: a purge runs only when invoked by hand.
"""

from __future__ import annotations

from pathlib import Path

from ai_sema import snapshot_store

SHARADAR = "sharadar"
YAHOO = "yahoo"
EODHD = "eodhd"

# Mirrors delisting.SNAPSHOT_SOURCE, canada.SNAPSHOT_SOURCE_PREFIX + monthly/fast period, tsmom_backtest.SNAPSHOT_SOURCE, market_data.US_BATCHED_SNAPSHOT_SOURCE, market_data.US_FREE_SNAPSHOT_SOURCE, month_end_returns.SNAPSHOT_SOURCE, month_end_universe.SNAPSHOT_SOURCE, month_end_universe.LISTING_SOURCE, feature_panel.SNAPSHOT_SOURCE, daily_panel.SNAPSHOT_SOURCE, score_trainer.SNAPSHOT_SOURCE.
PROVIDER_BY_SOURCE: dict[str, str] = {
    "delisting-info": SHARADAR,
    "downcap-tickers": SHARADAR,  # writer removed; held snapshots must still purge
    "eodhd-canada-d": EODHD,
    "eodhd-canada-m": EODHD,
    "tsmom-panel": SHARADAR,
    "us-batched": SHARADAR,
    "us-daily-price-panel": SHARADAR,
    "us-free": YAHOO,
    "us-listing-metadata": SHARADAR,
    "us-month-end-feature-panel": SHARADAR,
    "us-month-end-return-panel": SHARADAR,
    "us-month-end-score-panel": SHARADAR,
    "us-month-end-universe": SHARADAR,
}

PROVIDERS = tuple(sorted(set(PROVIDER_BY_SOURCE.values())))

USAGE = "usage: python -m ai_sema snapshot-purge --provider {" + "|".join(PROVIDERS) + "} [--dry-run] [--store-root DIR]"

REFUSAL_REASONS = ("usage", "undeclared-source")


class PurgeRefused(Exception):
    """A purge was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def purge(provider, *, root: Path = snapshot_store.DEFAULT_ROOT, dry_run: bool = False) -> list[Path]:
    """Delete (or with dry_run, only list) every held snapshot of ``provider``.

    Refuses, deleting nothing, on an unknown provider or when any held
    snapshot's source has no declared provider.
    """
    if provider not in PROVIDERS:
        raise PurgeRefused("usage", USAGE)
    names = snapshot_store.list_snapshots(root)
    undeclared = [n for n in names if n.split(snapshot_store.NAME_SEPARATOR)[0] not in PROVIDER_BY_SOURCE]
    if undeclared:
        raise PurgeRefused(
            "undeclared-source",
            "no provider declared; nothing deleted"
            + "".join(
                f"\n{n.split(snapshot_store.NAME_SEPARATOR)[0]} {root / f'{n}{snapshot_store.SNAPSHOT_SUFFIX}'}"
                for n in undeclared
            ),
        )
    paths = [
        root / f"{n}{snapshot_store.SNAPSHOT_SUFFIX}"
        for n in names
        if PROVIDER_BY_SOURCE[n.split(snapshot_store.NAME_SEPARATOR)[0]] == provider
    ]
    if not dry_run:
        for p in paths:
            p.unlink()
    return paths
