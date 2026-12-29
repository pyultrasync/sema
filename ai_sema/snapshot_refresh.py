"""By-hand refresh of the month-end universe and return-panel snapshots.

Adds only the complete months after the newest month each snapshot already
holds. The latest complete month comes from month_end_universe._months, so the
refresh and the first builds agree. Running it is the consent: it calls the
data vendor only when refresh() is called. It writes under the two existing
month-end sources, which snapshot_purge.PROVIDER_BY_SOURCE already declares
under sharadar. A second run adds nothing, because what it adds is decided by
the months already stored. It never waits or retries.
"""
from __future__ import annotations

import datetime

import pandas as pd

from ai_sema import month_end_returns, month_end_universe, snapshot_store

REFUSAL_REASONS = ("no-snapshot", "provider-error", "snapshot-exists")


class RefreshRefused(Exception):
    """A refresh was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


class _NewMonthsOnly:
    """Wrap a universe provider so months at or before ``after`` return no prices."""

    def __init__(self, provider, after: str) -> None:
        self._provider = provider
        self._after = after

    def listings(self) -> pd.DataFrame:
        return self._provider.listings()

    def month_prices(self, first: datetime.date, last: datetime.date) -> pd.DataFrame:
        if first.strftime("%Y-%m") <= self._after:
            return pd.DataFrame()
        return self._provider.month_prices(first, last)


def _one_line(exc: Exception) -> str:
    return " ".join(f"{type(exc).__name__}: {exc}".split())


def _save(frame, source: str, as_of: datetime.date, day: datetime.date, root) -> str:
    try:
        return snapshot_store.save_snapshot(
            frame, source=source, as_of=as_of, pulled_on=day, root=root
        )
    except snapshot_store.SnapshotExistsError as exc:
        raise RefreshRefused("snapshot-exists", " ".join(str(exc).split()))


def refresh(
    universe_factory=None,
    panel_factory=None,
    *,
    root=snapshot_store.DEFAULT_ROOT,
    pulled_on: datetime.date | None = None,
) -> list[str]:
    """Extend both snapshots to the latest complete month; return the names saved."""
    universe_name = month_end_returns._newest(month_end_universe.SNAPSHOT_SOURCE, root)
    panel_name = month_end_returns._newest(month_end_returns.SNAPSHOT_SOURCE, root)
    if universe_name is None or panel_name is None:
        missing_source = (
            month_end_universe.SNAPSHOT_SOURCE
            if universe_name is None
            else month_end_returns.SNAPSHOT_SOURCE
        )
        raise RefreshRefused(
            "no-snapshot",
            f"no {missing_source} snapshot under {root}; run universe-snapshot, then return-panel, first",
        )
    day = pulled_on or month_end_returns._today()
    complete = month_end_universe._months(day)
    month_end = {f.strftime("%Y-%m"): l for f, l in complete}
    universe_frame = snapshot_store.load_snapshot(universe_name, root)
    if universe_frame.empty:
        raise RefreshRefused("no-snapshot", f"{universe_name} holds no months under {root}")
    universe_last = str(universe_frame["month"].max())
    saved = []
    if any(label > universe_last for label in month_end):
        try:
            provider = (universe_factory or month_end_universe.SharadarUniverseProvider)()
            added = month_end_universe.build_universe(_NewMonthsOnly(provider, universe_last), day)
        except Exception as exc:
            raise RefreshRefused("provider-error", _one_line(exc))
        if not added.empty:
            universe_last = str(added["month"].max())
            universe_frame = (
                pd.concat([universe_frame, added])
                .sort_values(["month", "ticker"])
                .reset_index(drop=True)
            )
            saved.append(
                _save(universe_frame, month_end_universe.SNAPSHOT_SOURCE, month_end[universe_last], day, root)
            )
    prior = snapshot_store.load_snapshot(panel_name, root)
    months = [(f, l) for f, l in complete if prior.index[-1] < f.strftime("%Y-%m") <= universe_last]
    if months:
        try:
            provider = (panel_factory or month_end_returns.SharadarReturnProvider)()
            panel = month_end_returns.build_panel(provider, universe_frame, months, prior)
        except Exception as exc:
            raise RefreshRefused("provider-error", _one_line(exc))
        saved.append(_save(panel, month_end_returns.SNAPSHOT_SOURCE, months[-1][1], day, root))
    return saved
