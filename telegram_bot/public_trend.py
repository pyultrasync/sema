"""Send the month's recorded trend book to the optional public destination.

The message is composed only from parts permitted for it, never from the private message. Any
doubt about the settings, the ledger or the price sources is a refusal with a stated reason.

There is at most one attempt per month: the marker state/trend-book-public-sent/<YYYY-MM>.json
is written before the send and removed only when Telegram definitely rejected the message.
After an unconfirmed send, delete the marker file by hand to allow another attempt.
"""
from __future__ import annotations

import datetime
import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path

from ai_sema import ledger, trend_book_ledger, trend_book_record, tsmom
from ai_sema.advice_line import end_with_not_advice

from . import notifier
from .config import load_public_config
from .formatting import format_side_changes

SENT_DIR_NAME = "trend-book-public-sent"
CLEARED_SOURCES = (tsmom.BOOK_PRICE_SOURCE,)
EXPERIMENTAL_LINE = "This is an experimental research signal."
ROWS_LEFT_OUT = "Monthly rows and notes are left out to fit one message."


class PublicSendRefused(Exception):
    """Nothing was sent; the text is the reason, free of the token and the destination."""


def _destination(value: str) -> int | str:
    if value.startswith("@") and value.isascii() and value[1:].isidentifier():
        return value
    try:
        return int(value)
    except ValueError:
        raise PublicSendRefused("PUBLIC_TREND_CHAT_ID is not one chat id or @channel name") from None


def _check_entries(entries: Sequence[Mapping]) -> None:
    """Every recorded book must be cleared: the forward record shows figures from all of them."""
    for entry in entries:
        month, source = entry["date"][:7], entry.get("source")
        if source == tsmom.KEYLESS_PRICE_SOURCE:
            raise PublicSendRefused(
                f"the {month} book was built from the free keyless price source ({source})"
            )
        if source not in CLEARED_SOURCES:
            raise PublicSendRefused(f"the {month} book has a missing or unrecognised price source")
        if not set(entry["weights"]) <= set(tsmom.TSMOM_ETFS):
            raise PublicSendRefused(
                f"the {month} book holds a ticker outside the United States trend book"
            )


def _compose(
    entry: Mapping, changes: Sequence[str], report: Sequence[str], disclosure: str, credit: str
) -> str:
    """The whole message; the book-only forward record is shortened once when it does not fit."""
    from telegram.constants import MessageLimit

    positions = sorted(entry["weights"].items(), key=lambda kv: (-abs(kv[1]), kv[0]))
    head = [
        EXPERIMENTAL_LINE,
        f"United States cross-asset trend book of {entry['date']}",
        f"Figures: {tsmom.TREND_FIGURES_NOTE}.",
        "",
        *(
            f"{'LONG' if weight >= 0 else 'SHORT'} {ticker} "
            f"[{tsmom.ETF_CLUSTER[ticker]}]  {weight * 100:+.2f}%"
            for ticker, weight in positions
        ),
        "",
        *changes,
    ]
    tail = ["", *([credit] if credit else []), disclosure]
    summary = [
        *itertools.takewhile(bool, report),
        *(line for line in report if line.startswith("total ")),
        ROWS_LEFT_OUT,
    ]
    for record in (report, summary):
        text = end_with_not_advice("\n".join([*head, *record, *tail]))
        if len(text.encode("utf-16-le")) // 2 <= MessageLimit.MAX_TEXT_LENGTH:
            return text
    raise PublicSendRefused("the message does not fit one Telegram message")


def _publish(
    ledger_path: Path, today: datetime.date, token: str, setting: str, disclosure: str, credit: str
) -> str:
    from telegram import error

    month = today.isoformat()[:7]
    marker = ledger_path.parent / SENT_DIR_NAME / f"{month}.json"
    if marker.exists():
        return f"{month} was already sent or attempted"
    destination = _destination(setting)
    if not disclosure:
        raise PublicSendRefused("the holdings-disclosure text PUBLIC_TREND_DISCLOSURE is empty")
    entries = trend_book_ledger._read_entries(ledger_path)
    entry = next((e for e in entries if e["date"][:7] == month), None)
    if entry is None:
        raise PublicSendRefused(f"no trend book is recorded for {month}")
    _check_entries(entries)
    report = trend_book_record.report_lines(ledger_path, today, book_only=True)
    text = _compose(entry, format_side_changes(entries, entry), report, disclosure, credit)
    # Claimed before the send: a post cannot be recalled, so it must never go out twice.
    ledger.append_records([{"month": month, "attempted": today.isoformat()}], path=str(marker))
    try:
        notifier.send_telegram_message(text, token, destination)
    except (
        error.BadRequest,
        error.ChatMigrated,
        error.Conflict,
        error.EndPointNotFound,
        error.Forbidden,
        error.InvalidToken,
        error.RetryAfter,
    ) as exc:  # definite rejections: nothing was posted, so a later run may try again
        marker.unlink()
        raise PublicSendRefused(f"Telegram rejected the message ({type(exc).__name__})") from None
    except Exception as exc:  # the message may have been posted
        return f"{month} send is unconfirmed ({type(exc).__name__}) and is not retried"
    return f"{month} sent"


def publish_month(ledger_path: Path, today: datetime.date, token: str) -> str | None:
    """Send this month's public message if one is due; returns the outcome, None when unset."""
    try:
        setting, disclosure, credit = load_public_config()
        if not setting:
            return None
        return f"public: {_publish(ledger_path, today, token, setting, disclosure, credit)}"
    except (PublicSendRefused, trend_book_ledger.LedgerUnreadable) as exc:
        return f"public: refused, nothing sent: {exc}"
    except Exception as exc:  # the type only: the error text can hold the token
        return f"public: failed, nothing sent ({type(exc).__name__})"
