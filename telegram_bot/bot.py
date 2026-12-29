from __future__ import annotations

import asyncio
import contextlib
import datetime
import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from typing import TYPE_CHECKING

from .formatting import (
    format_trend_reply,
    format_book_date,
    format_help,
    format_status,
    format_basket,
    format_basket_fast,
    format_canada_basket,
    format_canada_basket_fast,
    format_sell,
    format_track,
    format_win_prediction,
    CURRENCY_CODE,
)
from ai_sema import tsmom, tsmom_fast, canada, predict, tracker, basket_command, trend_book_store
from ai_sema import basket_artifact, holdout, snapshot_store, trend_book_ledger, trend_book_record
from ai_sema.advice_line import end_with_not_advice


def _parse_holdings(text: str) -> list[tuple[int, str]]:
    """Parse 'sell 100 SPY 50 TLT 200 AAPL' -> [(100,'SPY'),(50,'TLT'),(200,'AAPL')].

    Numbers set the share count for the NEXT ticker token; a ticker with no preceding
    number defaults to 0 shares (still gets a sell %). The leading 'sell' word is dropped.
    """
    tokens = text.strip().split()[1:]
    holdings: list[tuple[int, str]] = []
    pending: int | None = None
    for tok in tokens:
        cleaned = tok.replace(",", "")
        if cleaned.replace(".", "", 1).isdigit():
            pending = int(float(cleaned))
        else:
            holdings.append((pending if pending is not None else 0, tok.upper()))
            pending = None
    return holdings

if TYPE_CHECKING:
    from telegram import Update
    from telegram.ext import ContextTypes

logger = logging.getLogger(__name__)

# Heavy commands hit the network (Sharadar/EODHD) and can run for many seconds;
# bound them so a hung upstream can never make the bot look dead.
HEAVY_TIMEOUT = 90.0
TREND_UNAVAILABLE = (
    "Trend data is unavailable: the price source failed or returned nothing, "
    "and no earlier trend book is stored. Try again later."
)
TREND_RECORD_UNREADABLE = "The trend book's live forward record can't be read: its ledger file is damaged."
HEAVY_CMDS = frozenset(
    {"trend", "trend-record", "basket", "basket-fast", "basket-canada", "basket-fast-canada",
     "predict", "sell", "track"}
)
KNOWN_CMDS = HEAVY_CMDS | {basket_command.COMMAND, "untrack", "status", "about", "help"}

# One line per handled message, always on; rotation caps the total at 3 MB (1 MB file + 2 backups).
COMMAND_LOG_PATH = Path(__file__).resolve().parent.parent / "state" / "bot-commands.log"
COMMAND_LOG_FILE_BYTES = 1_000_000
COMMAND_LOG_BACKUPS = 2
LOG_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"
command_log = logging.getLogger(f"{__name__}.commands")

NO_PRICES = "degraded cause=no-price-data"
NO_ROWS = "degraded cause=no-rows"
STALE_BOOK = "degraded cause=stale-book"
LEDGER_WRITE = "degraded cause=ledger-write"

# How often the running bot compares the local date with the last build's date. A short poll,
# not one sleep until midnight, so a machine that slept past midnight builds soon after waking.
BASKET_CHECK_SECONDS = 600.0
BASKET_TASK = "stock-basket-build"


class _FieldsOnlyFormatter(logging.Formatter):
    """Time, level, logger name, line number and exception class; never the message or traceback."""

    def format(self, record: logging.LogRecord) -> str:
        kind = f" {record.exc_info[0].__name__}" if record.exc_info and record.exc_info[0] else ""
        return f"{self.formatTime(record, self.datefmt)} {record.levelname} {record.name}:{record.lineno}{kind}"


def start_logging() -> None:
    """Open the command log and send error output through the fields-only formatter."""
    with contextlib.suppress(OSError):
        COMMAND_LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    lines = RotatingFileHandler(
        COMMAND_LOG_PATH,
        maxBytes=COMMAND_LOG_FILE_BYTES,
        backupCount=COMMAND_LOG_BACKUPS,
        encoding="utf-8",
        delay=True,
    )
    lines.setFormatter(logging.Formatter("%(asctime)s %(message)s", LOG_DATE_FORMAT))
    command_log.addHandler(lines)
    command_log.setLevel(logging.INFO)
    command_log.propagate = False
    stderr = logging.StreamHandler()
    stderr.setFormatter(_FieldsOnlyFormatter(datefmt=LOG_DATE_FORMAT))
    logging.getLogger().addHandler(stderr)
    logging.captureWarnings(True)
    # A failed log write must neither stop a reply nor print the record.
    logging.raiseExceptions = False


def _failure(exc: BaseException) -> str:
    """The log outcome of a failure: class names only, never the message."""
    root = exc
    for _ in range(10):  # bounded, because a chain can loop
        below = root.__cause__ or root.__context__
        if not isinstance(below, Exception):
            break
        root = below
    return f"failed kind={type(exc).__name__} cause={type(root).__name__}"


def _record_quietly(kind: str, alloc: dict, budget: float) -> str | None:
    """Best-effort ledger write after a basket is handed out — never breaks the reply.

    Returns LEDGER_WRITE when the write fails, else None.
    """
    try:
        tracker.record_basket(kind, alloc, budget)
    except Exception:
        logger.warning("track: failed to record %s basket", kind, exc_info=True)
        return LEDGER_WRITE
    return None


async def _bg(fn, *args):
    """Run a blocking backend call off-thread with a hard timeout."""
    return await asyncio.wait_for(asyncio.to_thread(fn, *args), HEAVY_TIMEOUT)


async def _trend_book() -> trend_book_store.TrendBook:
    """Today's stored trend book; a build that outlives the timeout counts as a failed one."""
    try:
        return await _bg(trend_book_store.current_book)
    except asyncio.TimeoutError:
        return trend_book_store.newest_stored()


class RateLimiter:
    """Minimal per-key cooldown to stop a chat from spamming heavy commands. Pure and
    clock-injectable for testing."""

    def __init__(self, min_interval: float = 2.0, clock=time.monotonic):
        self.min_interval = min_interval
        self.clock = clock
        self._last: dict = {}

    def allow(self, key) -> bool:
        now = self.clock()
        last = self._last.get(key)
        if last is not None and now - last < self.min_interval:
            return False
        self._last[key] = now
        return True


def split_message(text: str, limit: int = 4000) -> list[str]:
    if not text.strip():
        return [text]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0
    for line in text.split("\n"):
        if len(line) > limit:
            if current:
                chunks.append("\n".join(current))
                current = []
                current_len = 0
            for i in range(0, len(line), limit):
                chunks.append(line[i:i + limit])
            continue
        added = len(line) + (1 if current else 0)
        if current and current_len + added > limit:
            chunks.append("\n".join(current))
            current = [line]
            current_len = len(line)
        else:
            current.append(line)
            current_len += added
    if current:
        chunks.append("\n".join(current))
    return chunks


def _plain_text(text: str) -> str:
    """'/basket@my_bot 100 5' -> 'basket 100 5'; text without a leading slash is only stripped.

    A bare '/' or '/@my_bot' names no command and becomes '', which gets the command menu.
    """
    text = text.strip()
    if not text.startswith("/"):
        return text
    word, *args = text.split()
    word = word[1:].partition("@")[0]
    return " ".join([word, *args]) if word else ""


def make_message_handler(allowed_chat_id: int, limiter: "RateLimiter | None" = None):
    limiter = limiter or RateLimiter()

    async def answer(update: "Update", text: str, cmd: list[str]) -> str:
        """Send the reply and return its log outcome: fixed words and class names only."""
        # Only VALIDATED outputs are surfaced. The within-noise commands (orders,
        # relative-strength ranking, per-ticker signals) were removed as misleading.
        # Cooldown on the network-heavy commands so the chat can't spam upstream APIs.
        if cmd and cmd[0] in HEAVY_CMDS and not limiter.allow(update.effective_chat.id):
            await update.message.reply_text("⏳ One moment — still processing your last request.")
            return "cooldown"
        outcome = "answered"
        if cmd == ["trend"]:
            try:
                record = await _trend_book()
                report = format_trend_reply(record)
                if record.stale:
                    outcome = STALE_BOOK
            except trend_book_store.TrendBookUnavailable as exc:
                report = TREND_UNAVAILABLE
                outcome = _failure(exc)
            except Exception as exc:
                report = "Couldn't compute today's trend book. Try again later."
                outcome = _failure(exc)
        elif cmd == ["trend-record"]:
            ledger_path = trend_book_store.DEFAULT_ROOT.parent / trend_book_store.LEDGER_NAME
            try:
                lines = await _bg(trend_book_record.report_lines, ledger_path, trend_book_store._today())
                report = end_with_not_advice("\n".join(lines))
            except trend_book_ledger.LedgerUnreadable as exc:
                report = TREND_RECORD_UNREADABLE
                outcome = _failure(exc)
            except Exception as exc:
                report = "Couldn't compute the trend book's live forward record. Try again later."
                outcome = _failure(exc)
        elif cmd == ["basket"]:
            parts = text.split()
            try:
                budget = float(parts[1].replace(",", "")) if len(parts) >= 2 else 0.0
                n = int(parts[2]) if len(parts) >= 3 else None
            except (ValueError, IndexError):
                budget, n = 0.0, None
            if budget <= 0:
                report = f"Usage: basket <{CURRENCY_CODE} budget> [number of positions] — e.g. 'basket 10000 10'"
            else:
                try:
                    record = await _trend_book()
                    book = record.book
                    total_longs = sum(1 for w in book.values() if w > 0)
                    alloc = tsmom.long_only_basket(book, budget, n)
                    report = f"{format_book_date(record)}\n{format_basket(alloc, budget, n, total_longs, record.source)}"
                    outcome = _record_quietly("basket", alloc, budget) or (STALE_BOOK if record.stale else outcome)
                except trend_book_store.TrendBookUnavailable as exc:
                    report = TREND_UNAVAILABLE
                    outcome = _failure(exc)
                except Exception as exc:
                    report = "Couldn't build the basket. Try again later."
                    outcome = _failure(exc)
        elif cmd == ["basket-fast"]:
            parts = text.split()
            try:
                budget = float(parts[1].replace(",", "")) if len(parts) >= 2 else 0.0
                n = int(parts[2]) if len(parts) >= 3 else None
            except (ValueError, IndexError):
                budget, n = 0.0, None
            if budget <= 0:
                report = (
                    f"Usage: basket-fast <{CURRENCY_CODE} budget> [number of positions] — "
                    "e.g. 'basket-fast 4000 10' (EXPERIMENTAL 40-day trend tilt)"
                )
            else:
                try:
                    rows = await _bg(tsmom_fast.fast_basket_rows, budget, n)
                    report = format_basket_fast(rows, budget, n, len(rows))
                    outcome = _record_quietly("basket-fast", {r["ticker"]: r["amount"] for r in rows}, budget) or (
                        outcome if rows else NO_ROWS
                    )
                except Exception as exc:
                    report = "Couldn't build the fast basket. Try again later."
                    outcome = _failure(exc)
        elif cmd in (["basket-canada"], ["basket-fast-canada"]):
            fast = cmd == ["basket-fast-canada"]
            label = "basket-fast-canada" if fast else "basket-canada"
            parts = text.split()
            try:
                budget = float(parts[1].replace(",", "")) if len(parts) >= 2 else 0.0
                n = int(parts[2]) if len(parts) >= 3 else None
            except (ValueError, IndexError):
                budget, n = 0.0, None
            if budget <= 0:
                report = (
                    f"Usage: {label} <{CURRENCY_CODE} budget> [number of positions] — "
                    f"e.g. '{label} 4000 10' (UNVALIDATED Canada list via EODHD)"
                )
            else:
                try:
                    rows = await _bg(canada.canada_basket_rows, budget, n, fast)
                    report = (
                        format_canada_basket_fast(rows, budget, n)
                        if fast
                        else format_canada_basket(rows, budget, n)
                    )
                    # record the full exchange-suffixed symbol (XIU.TO) so track can price it
                    outcome = _record_quietly(label, {r["symbol"]: r["amount"] for r in rows}, budget) or (
                        outcome if rows else NO_ROWS
                    )
                except RuntimeError as exc:
                    report = f"Canada basket unavailable: {exc}"
                    outcome = _failure(exc)
                except Exception as exc:
                    report = "Couldn't build the Canada basket. Try again later."
                    outcome = _failure(exc)
        elif cmd == ["predict"]:
            parts = text.split()
            if len(parts) < 2:
                report = (
                    "Usage: predict <ticker> — e.g. 'predict AAPL' (US) or 'predict XIU.TO' "
                    "(Canada). Returns calibrated P(win) over 15-30d & 30-60d with the model's "
                    "own out-of-sample skill."
                )
            else:
                try:
                    result = await _bg(predict.predict_ticker, parts[1])
                    report = format_win_prediction(result)
                    if result.get("n_bars") == 0:
                        outcome = NO_PRICES
                except Exception as exc:
                    report = (
                        f"Couldn't compute a prediction for {parts[1].upper()}. Check the ticker "
                        "(Canada needs an exchange suffix like .TO) and try again later."
                    )
                    outcome = _failure(exc)
        elif cmd == ["sell"]:
            holdings = _parse_holdings(text)
            if not holdings:
                report = "Usage: sell <shares> <ticker> … — e.g. 'sell 100 SPY 50 TLT 200 AAPL'"
            else:
                try:
                    advice = await _bg(tsmom.sell_advice, holdings)
                    report = format_sell(advice)
                    if any(not row.get("ok") for row in advice):
                        outcome = NO_PRICES
                except Exception as exc:
                    report = "Couldn't compute sell guidance. Try again later."
                    outcome = _failure(exc)
        elif cmd == ["track"]:
            try:
                marks = await _bg(tracker.mark_all)
                report = format_track(marks)
                if any(m["missing"] and not m.get("pending") for m in marks):
                    outcome = NO_PRICES
            except Exception as exc:
                report = "Couldn't mark the tracked baskets to market. Try again later."
                outcome = _failure(exc)
        elif cmd == ["untrack"]:
            parts = text.split()
            try:
                basket_id = int(parts[1])
            except (ValueError, IndexError):
                basket_id = None
            if basket_id is None:
                report = "Usage: untrack <id> — the id shown by 'track' (e.g. 'untrack 2')."
            elif tracker.remove_basket(basket_id):
                report = f"Removed basket #{basket_id} from tracking."
            else:
                report = f"No tracked basket with id {basket_id}. Run 'track' to see the list."
        elif cmd == [basket_command.COMMAND]:
            try:
                report = basket_command.reply()
            except Exception as exc:
                report = "Couldn't read the stock basket artifact. Try again later."
                outcome = _failure(exc)
        elif cmd in (["status"], ["about"]):
            report = format_status()
        else:
            # 'help', empty, or anything unrecognized -> the command menu.
            report = format_help()
        for chunk in split_message(report):
            await update.message.reply_text(chunk)
        return outcome

    async def handle_message(update: "Update", context: "ContextTypes.DEFAULT_TYPE") -> None:
        if update.effective_chat is None or update.effective_chat.id != allowed_chat_id:
            return
        name = "unrecognized"
        try:
            text = _plain_text(update.message.text or "")
            cmd = text.lower().split()[:1]
            if cmd and cmd[0] in KNOWN_CMDS:
                name = cmd[0]
            outcome = await answer(update, text, cmd)
        except Exception as exc:
            command_log.info("command=%s outcome=%s", name, _failure(exc))
            raise
        command_log.info("command=%s outcome=%s", name, outcome)

    return handle_message


async def _log_error(update: object, context: "ContextTypes.DEFAULT_TYPE") -> None:
    # Last-resort safety net: keeps a stray exception anywhere in update
    # handling from taking the bot down. Per-message failures are already
    # handled in handle_message; this just logs anything that slips through.
    # The update holds the user's text, so it is never logged; handle_message
    # already wrote the command-log line.
    logger.error("Unhandled error while processing an update", exc_info=context.error)


def _today() -> datetime.date:
    return datetime.date.today()


def _write_stock_basket(today: datetime.date) -> None:
    """Build the stock-basket file from held snapshots; reads the registry, never writes it."""
    artifact = basket_artifact.build_artifact(
        root=snapshot_store.DEFAULT_ROOT,
        registry_path=None,
        policy_path=holdout.DEFAULT_POLICY_PATH,
        today=today,
    )
    basket_artifact.write_artifact(artifact, basket_artifact.DEFAULT_PATH)


async def _daily_basket_builds() -> None:
    """Build once at start and once on each later local day; a refusal or failure waits for the next day."""
    attempted = None
    while True:
        today = _today()
        if today != attempted:
            attempted = today
            try:
                await asyncio.to_thread(_write_stock_basket, today)
                outcome = "written"
            except basket_artifact.ArtifactRefused as exc:
                outcome = "refused reason=" + " ".join(str(exc).split())
            except Exception as exc:
                outcome = _failure(exc)
            command_log.info("build=stock-basket outcome=%s", outcome)
        await asyncio.sleep(BASKET_CHECK_SECONDS)


async def _start_basket_builds(application) -> None:
    # Not application.create_task: Application.stop() waits for those, and this loop never ends.
    application.bot_data[BASKET_TASK] = asyncio.create_task(_daily_basket_builds())


async def _stop_basket_builds(application) -> None:
    task = application.bot_data.pop(BASKET_TASK, None)
    if task is not None:  # None when start-up failed before post_init ran
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


def build_application(token: str, allowed_chat_id: int):
    from telegram.ext import ApplicationBuilder, MessageHandler, filters

    application = (
        ApplicationBuilder()
        .token(token)
        .post_init(_start_basket_builds)
        .post_shutdown(_stop_basket_builds)
        .build()
    )
    handler = make_message_handler(allowed_chat_id)
    application.add_handler(MessageHandler(filters.TEXT, handler))
    application.add_error_handler(_log_error)
    return application
