"""Send the trend book to the configured chat once per calendar month; safe to call every day.

The message is built from the month's entry in the forward ledger, never from newly built
weights, so a retry sends the book that was recorded. A month counts as sent only when its
marker file state/trend-book-sent/<YYYY-MM>.json exists, written after Telegram confirmed the
message. The month is that of the machine's local date, as in trend_book_store.

Residual limit: when Telegram accepts the message but the process dies, the reply times out or
the marker cannot be written, the next run cannot tell and sends the month's message again.
An optional public send follows the private one, see public_trend.
"""
from __future__ import annotations

import datetime
from pathlib import Path

from ai_sema import ledger, trend_book_ledger, trend_book_record, trend_book_store
from ai_sema.advice_line import NOT_ADVICE_LINE, end_with_not_advice

from . import notifier, public_trend
from .config import load_config
from .formatting import format_book_date, format_side_changes, format_tsmom_book

SENT_DIR_NAME = "trend-book-sent"
MESSAGE_LIMIT = 4096  # Telegram's limit for one message, counted in UTF-16 code units
ROWS_LEFT_OUT = (
    "Monthly rows and notes are left out to fit one message; "
    "print them with: python -m ai_sema trend-record"
)


class MonthlySendFailed(Exception):
    """The run did not complete; the text is the reason, free of the token and the chat id."""


def _config() -> tuple[str, int]:
    try:
        token, chat_id = load_config()
    except KeyError as exc:
        raise MonthlySendFailed(f"missing setting {exc.args[0]}; nothing sent") from None
    except ValueError:
        raise MonthlySendFailed("ALLOWED_CHAT_ID is not one integer chat id; nothing sent") from None
    if not token.strip():
        raise MonthlySendFailed("missing setting BOT_TOKEN; nothing sent")
    return token, chat_id


def _entry(path: Path, month: str) -> dict | None:
    """The month's ledger entry, or None."""
    try:
        entries = trend_book_ledger._read_entries(path)
    except trend_book_ledger.LedgerUnreadable as exc:
        raise MonthlySendFailed(f"{exc}; nothing sent") from None
    return next((e for e in entries if e["date"][:7] == month), None)


def _recorded_entry(path: Path, month: str) -> dict:
    """The month's ledger entry, recorded now when the month has none yet."""
    entry = _entry(path, month)
    if entry is None:
        try:
            trend_book_store.current_book()  # records the month's first book in the ledger
        except trend_book_store.TrendBookUnavailable as exc:
            raise MonthlySendFailed(f"{exc}; nothing sent") from None
        entry = _entry(path, month)
    if entry is None:
        raise MonthlySendFailed(f"no trend book could be built and recorded for {month}; nothing sent")
    return entry


def _message(entry: dict, changes: list[str], report: list[str]) -> str:
    """Book, validation label, side changes, forward record and the fixed line, in one Telegram message."""
    record = trend_book_store.TrendBook(
        datetime.date.fromisoformat(entry["date"]), entry["source"], entry["weights"]
    )
    book = format_tsmom_book(record.book, record.source).removesuffix(f"\n{NOT_ADVICE_LINE}")
    head = f"{format_book_date(record)}\n{book}\n\n"
    text = end_with_not_advice(head + "\n".join([*changes, *report]))
    if len(text.encode("utf-16-le")) // 2 <= MESSAGE_LIMIT:
        return text
    summary = report[: report.index("")] + [line for line in report if line.startswith("total ")]
    return end_with_not_advice(head + "\n".join([*changes, *summary, ROWS_LEFT_OUT]))


def _send_private(
    token: str, chat_id: int, today: datetime.date, ledger_path: Path, marker: Path
) -> str:
    """The private send and its marker; the caller holds the month's lock."""
    month = today.isoformat()[:7]
    if marker.exists():
        return f"{month} already sent"
    entry = _recorded_entry(ledger_path, month)
    changes = format_side_changes(trend_book_ledger._read_entries(ledger_path), entry)
    text = _message(entry, changes, trend_book_record.report_lines(ledger_path, today))
    try:
        notifier.send_telegram_message(text, token, chat_id)
    except Exception as exc:  # the type only: Telegram's error text can hold the token
        raise MonthlySendFailed(
            f"Telegram send failed ({type(exc).__name__}); {month} is not marked as sent"
        ) from None
    try:
        ledger.append_records([{"month": month, "sent": today.isoformat()}], path=str(marker))
    except OSError as exc:
        raise MonthlySendFailed(
            f"{month} was sent but could not be marked ({type(exc).__name__}); the next run sends it again"
        ) from None
    return f"{month} sent"


def send_month() -> str:
    """Record and send this month's book unless it was sent; returns the line to print."""
    token, chat_id = _config()
    today = trend_book_store._today()
    month = today.isoformat()[:7]
    state = trend_book_store.DEFAULT_ROOT.parent
    ledger_path = state / trend_book_store.LEDGER_NAME
    marker = state / SENT_DIR_NAME / f"{month}.json"
    with trend_book_ledger._lock(marker):
        line = _send_private(token, chat_id, today, ledger_path, marker)
        public = public_trend.publish_month(ledger_path, today, token)
    return line if public is None else f"{line}; {public}"
