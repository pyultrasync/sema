"""Append-only forward record of the validated trend book: one entry per calendar month.

An entry belongs to the calendar month of the book's as-of date and is accepted only while
that month is current, so a past month is never back-filled. Entries are never edited,
removed or repaired: a ledger with an unreadable or partial line is left as it is and the
call raises LedgerUnreadable. The caller supplies ``today`` (the machine's local date, as in
trend_book_store).
"""
from __future__ import annotations

import contextlib
import datetime
import enum
import fcntl
import json
import math
from collections.abc import Iterator, Mapping
from pathlib import Path

from ai_sema.ledger import append_records

ENTRY_KEYS = frozenset({"date", "source", "weights"})


class LedgerUnreadable(ValueError):
    """The ledger holds a line that cannot be read back; nothing was written."""


class Outcome(enum.Enum):
    RECORDED = "recorded"
    ALREADY_RECORDED = "already recorded this month"
    REFUSED_PAST_MONTH = "refused: as-of date is in a past month"
    REFUSED_FUTURE_DATE = "refused: as-of date is in the future"


def _month(day: datetime.date) -> tuple[int, int]:
    return day.year, day.month


def _valid(entry) -> bool:
    if not isinstance(entry, dict) or set(entry) != ENTRY_KEYS:
        return False
    date, source, weights = entry["date"], entry["source"], entry["weights"]
    try:
        if datetime.date.fromisoformat(date).isoformat() != date:
            return False
    except (TypeError, ValueError):
        return False
    return (
        isinstance(source, str)
        and bool(source)
        and isinstance(weights, dict)
        and bool(weights)
        and all(isinstance(t, str) for t in weights)
        and all(type(w) in (int, float) and math.isfinite(w) for w in weights.values())
    )


def _read_entries(path: Path) -> list[dict]:
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return []
    if raw and not raw.endswith(b"\n"):
        raise LedgerUnreadable(f"{path}: the last line is partial")
    entries = []
    for lineno, line in enumerate(raw.split(b"\n")[:-1], 1):
        try:
            entry = json.loads(line)
        except ValueError:
            raise LedgerUnreadable(f"{path}:{lineno}: invalid JSON") from None
        if not _valid(entry):
            raise LedgerUnreadable(f"{path}:{lineno}: not a trend book entry")
        entries.append(entry)
    return entries


@contextlib.contextmanager
def _lock(path: Path) -> Iterator[None]:
    """Exclusive cross-process lock on a sidecar <path>.lock file (holds no data)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{path}.lock", "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def record_book(
    path: Path, asof: datetime.date, source: str, weights: Mapping[str, float], *, today: datetime.date
) -> Outcome:
    """Append the book as this month's entry unless the month already has one."""
    entry = {"date": asof.isoformat(), "source": source, "weights": dict(weights)}
    if not _valid(entry):
        raise ValueError("not a recordable trend book: needs a date, a source and finite float weights")
    if asof > today:
        return Outcome.REFUSED_FUTURE_DATE
    if _month(asof) != _month(today):
        return Outcome.REFUSED_PAST_MONTH
    with _lock(path):
        months = {_month(datetime.date.fromisoformat(e["date"])) for e in _read_entries(path)}
        if _month(asof) in months:
            return Outcome.ALREADY_RECORDED
        append_records([entry], path=str(path))
    return Outcome.RECORDED
