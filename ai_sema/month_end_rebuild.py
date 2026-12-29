"""By-hand one-time rebuild of the month-end universe, then the return panel.

Builds both from scratch through the existing builders and the SEP bulk
export. It reads no settings itself: it reuses sharadar_export.export_enabled().
The stated
month-end must fall in the last complete month from month_end_universe._months,
so the rebuild and the builders agree. An existing return panel is a refusal,
never something to replace. It never waits or retries.
With --resume, finished one-year downloads are kept under state/rebuild-downloads/<month-end>
and today's universe snapshot is reused on a rerun; the folder is removed after success.
"""
from __future__ import annotations

import datetime
import functools
import shutil

from ai_sema import month_end_returns, month_end_universe, sharadar_export, snapshot_store

USAGE = "month-end-rebuild --month-end YYYY-MM-DD [--store-root PATH] [--resume]"
REFUSAL_REASONS = (
    "bad-month-end",
    "wrong-month",
    "panel-exists",
    "export-off",
    "build-refused",
    "no-new-universe",
)

DOWNLOAD_ROOT = snapshot_store.DEFAULT_ROOT.parent / "rebuild-downloads"


class RebuildRefused(Exception):
    """A rebuild was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


def _stated(value) -> datetime.date:
    """The stated month-end as a date; anything but YYYY-MM-DD is refused."""
    refused = RebuildRefused("bad-month-end", f"month-end must be YYYY-MM-DD; usage: {USAGE}")
    if not isinstance(value, str) or len(value) != 10:
        raise refused
    try:
        return datetime.date.fromisoformat(value)
    except ValueError:
        raise refused from None


def _names(source: str, root) -> list[str]:
    """Snapshot names whose first NAME_SEPARATOR segment is exactly ``source``."""
    return [
        n
        for n in snapshot_store.list_snapshots(root)
        if n.split(snapshot_store.NAME_SEPARATOR)[0] == source
    ]


def rebuild(
    month_end,
    universe_factory=None,
    panel_factory=None,
    *,
    root=snapshot_store.DEFAULT_ROOT,
    today: datetime.date | None = None,
    resume: bool = False,
    download_root=None,
) -> list[str]:
    """Build the universe, then the return panel; return both saved names."""
    stated = _stated(month_end)
    day = today or month_end_returns._today()
    last = month_end_universe._months(day)[-1][1]
    if (stated.year, stated.month) != (last.year, last.month):
        raise RebuildRefused(
            "wrong-month",
            f"stated month-end {stated} is not in the last complete month {last:%Y-%m} before {day}",
        )
    names = _names(month_end_returns.SNAPSHOT_SOURCE, root)
    if names:
        raise RebuildRefused(
            "panel-exists", f"{names[-1]} already under {root}; an existing panel is never replaced"
        )
    if not sharadar_export.export_enabled():
        raise RebuildRefused(
            "export-off", f"SEP bulk export off; set {sharadar_export.EXPORT_ENV}=1 to rebuild"
        )
    cache = None
    if resume:
        cache = (DOWNLOAD_ROOT if download_root is None else download_root) / stated.isoformat()
        universe_factory = universe_factory or functools.partial(month_end_universe.SharadarUniverseProvider, cache_dir=cache)
        panel_factory = panel_factory or functools.partial(month_end_returns.SharadarReturnProvider, cache_dir=cache)
    saved_today = snapshot_store.snapshot_name(month_end_universe.SNAPSHOT_SOURCE, last, day)
    before = set(_names(month_end_universe.SNAPSHOT_SOURCE, root))
    if resume and saved_today in before:
        universe_name = saved_today
    else:
        try:
            universe_name = month_end_universe.build_and_save(universe_factory, root=root, pulled_on=day)
        except month_end_universe.UniverseBuildError as exc:
            raise RebuildRefused("build-refused", f"universe: {exc}") from exc
        added = set(_names(month_end_universe.SNAPSHOT_SOURCE, root)) - before
        if added != {universe_name}:
            raise RebuildRefused(
                "no-new-universe",
                f"universe step saved no new {month_end_universe.SNAPSHOT_SOURCE} snapshot "
                f"under {root}; return panel not built",
            )
    try:
        panel_name = month_end_returns.build_and_save(panel_factory, root=root, pulled_on=day)
    except month_end_returns.PanelBuildError as exc:
        raise RebuildRefused("build-refused", f"return panel: {exc}") from exc
    if cache is not None and cache.is_dir():
        shutil.rmtree(cache)
    return [universe_name, panel_name]
