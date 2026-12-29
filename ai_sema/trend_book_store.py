"""One stored trend book per calendar day, shared by the bot's trend and basket replies.

A successful build is saved as state/trend-books/<YYYY-MM-DD>.json with its date and the
price source that supplied it: the paid table when its key is set, else the keyless source.
A failed or empty build stores nothing, and the newest stored
book is served marked stale. The day is the machine's local date, as in tsmom.todays_book.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import logging
import math
import os
import threading
from pathlib import Path

from ai_sema import trend_book_ledger, tsmom

logger = logging.getLogger(__name__)

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "state" / "trend-books"
RECORD_SUFFIX = ".json"
LEDGER_NAME = "trend-book-ledger.jsonl"
# A build still running after this many seconds no longer blocks a new one.
BUILD_WAIT_SECONDS = 300.0
_BUILD_LOCK = threading.Lock()


class TrendBookUnavailable(Exception):
    """No book could be built and none is stored."""


@dataclasses.dataclass(frozen=True)
class TrendBook:
    date: datetime.date  # the day the book was built
    source: str  # the price source that supplied it
    book: dict[str, float]
    stale: bool = False  # True when served in place of today's book; never stored


def _today() -> datetime.date:
    return datetime.date.today()


def _usable(book) -> bool:
    return (
        isinstance(book, dict)
        and bool(book)
        and all(type(w) in (int, float) and math.isfinite(w) for w in book.values())
    )


def _path(day: datetime.date) -> Path:
    return DEFAULT_ROOT / f"{day.isoformat()}{RECORD_SUFFIX}"


def _read(day: datetime.date) -> TrendBook | None:
    """The book stored for ``day``; an absent or unreadable record is None."""
    try:
        data = json.loads(_path(day).read_text(encoding="utf-8"))
        date, source, book = data["date"], data["source"], data["book"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if date != day.isoformat() or not isinstance(source, str) or not source or not _usable(book):
        return None
    return TrendBook(day, source, book)


def _save(record: TrendBook) -> None:
    path = _path(record.date)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    data = {"date": record.date.isoformat(), "source": record.source, "book": record.book}
    tmp.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def newest_stored() -> TrendBook:
    """The newest readable stored book, stale unless built today. Never calls the vendor."""
    today = _today()
    days = []
    for path in DEFAULT_ROOT.glob(f"*{RECORD_SUFFIX}"):
        try:
            days.append(datetime.date.fromisoformat(path.stem))
        except ValueError:
            continue
    for day in sorted(days, reverse=True):
        record = _read(day) if day <= today else None
        if record is not None:
            return dataclasses.replace(record, stale=day != today)
    raise TrendBookUnavailable("no trend book could be built and none is stored")


def _record_forward(record: TrendBook) -> None:
    """Keep the month's first book in the forward ledger; never breaks the caller."""
    path = DEFAULT_ROOT.parent / LEDGER_NAME
    try:
        outcome = trend_book_ledger.record_book(
            path, record.date, record.source, record.book, today=_today()
        )
    except Exception:
        logger.warning("trend book could not be added to the forward ledger", exc_info=True)
        return
    if outcome is not trend_book_ledger.Outcome.ALREADY_RECORDED:
        logger.info("trend book forward ledger: %s", outcome.value)


def current_book() -> TrendBook:
    """Today's book or the newest stored one, kept once per month in the forward ledger."""
    record = _build_or_load()
    _record_forward(record)
    return record


def _build_or_load() -> TrendBook:
    """Today's book, built at most once per day; the newest stored one when the build fails."""
    record = _read(_today())
    if record is not None:
        return record
    acquired = _BUILD_LOCK.acquire(timeout=BUILD_WAIT_SECONDS)
    try:
        today = _today()
        record = _read(today)
        if record is not None:
            return record
        source = tsmom.book_price_source()
        try:
            book = tsmom.todays_book(asof=today, source=source)
        except Exception as exc:
            logger.warning("trend book build failed: %s", type(exc).__name__)
            return newest_stored()
        if not _usable(book):
            logger.warning("trend book build returned no usable rows")
            return newest_stored()
        record = TrendBook(today, source, book)
        try:
            _save(record)
        except OSError:
            logger.warning("trend book could not be stored", exc_info=True)
        return record
    finally:
        if acquired:
            _BUILD_LOCK.release()
