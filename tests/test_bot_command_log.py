"""The command log: one line per handled message, and no text, amount, ticker or token anywhere."""

import asyncio
import datetime as dt
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from telegram import Chat, Message, MessageEntity, Update, User
from telegram.error import InvalidToken, NetworkError
from telegram.ext import Application, ExtBot

from ai_sema import trend_book_store, universe
from ai_sema.owner_value_contract import BOOKKEEPING_COMMANDS, owner_value_contract
from telegram_bot import __main__ as entry
from telegram_bot import bot
from telegram_bot.formatting import format_help, format_status

CHAT = 123
TOKEN = "1:fake-secret"
BOOK = {"SPY": 0.058, "GLD": 0.04, "TLT": -0.12}


def _update(chat_id: int, text: str) -> Update:
    """A real Update; Telegram marks a leading '/word' as a bot_command entity."""
    entities = []
    if text.startswith("/"):
        entities = [MessageEntity(MessageEntity.BOT_COMMAND, 0, len(text.split()[0]))]
    message = Message(
        message_id=1,
        date=dt.datetime(2026, 1, 2, tzinfo=dt.timezone.utc),
        chat=Chat(chat_id, Chat.PRIVATE),
        from_user=User(7, "Tester", False),
        text=text,
        entities=entities,
    )
    return Update(update_id=1, message=message)


def _raiser(exc: Exception):
    def _raise(*args, **kwargs):
        raise exc

    return _raise


@pytest.fixture
def ready(tmp_path, monkeypatch, capsys):
    """The bot with its paths, settings and Telegram calls faked; start() runs main()."""
    monkeypatch.setattr(bot, "COMMAND_LOG_PATH", tmp_path / "logs" / "bot-commands.log")
    ledger = tmp_path / "ledger" / "baskets.jsonl"
    monkeypatch.setenv(bot.tracker.LEDGER_ENV, str(ledger))
    monkeypatch.setattr(trend_book_store, "DEFAULT_ROOT", tmp_path / "state" / "trend-books")
    monkeypatch.setenv("BOT_TOKEN", TOKEN)
    monkeypatch.setenv("ALLOWED_CHAT_ID", str(CHAT))
    monkeypatch.setattr("telegram_bot.config.load_dotenv", lambda *a, **k: None)
    monkeypatch.setattr(ExtBot, "initialize", AsyncMock())
    reply = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", reply)
    applications = []
    monkeypatch.setattr(Application, "run_polling", lambda self, *a, **k: applications.append(self))
    # start_logging changes this global; registering its current value restores it afterwards.
    monkeypatch.setattr(logging, "raiseExceptions", logging.raiseExceptions)
    printed = {"out": "", "err": ""}

    def send(text: str, chat_id: int = CHAT) -> list[str]:
        reply.reset_mock()

        async def _run() -> None:
            await applications[0].initialize()
            await applications[0].process_update(_update(chat_id, text))

        asyncio.run(_run())
        return [call.args[0] for call in reply.await_args_list]

    def lines() -> list[str]:
        path = bot.COMMAND_LOG_PATH
        return path.read_text(encoding="utf-8").splitlines() if path.exists() else []

    def stderr() -> str:
        captured = capsys.readouterr()
        printed["out"] += captured.out
        printed["err"] += captured.err
        return printed["err"]

    def written() -> str:
        stderr()
        files = [p.read_text(encoding="utf-8") for p in sorted(bot.COMMAND_LOG_PATH.parent.glob("*"))]
        return "\n".join([*files, printed["out"], printed["err"]])

    yield SimpleNamespace(
        start=entry.main, send=send, lines=lines, stderr=stderr, written=written, reply=reply, ledger=ledger
    )

    logging.captureWarnings(False)
    root = logging.getLogger()
    for handler in list(root.handlers):
        if isinstance(handler.formatter, bot._FieldsOnlyFormatter):
            root.removeHandler(handler)
            handler.close()
    for handler in list(bot.command_log.handlers):
        bot.command_log.removeHandler(handler)
        handler.close()
    bot.command_log.setLevel(logging.NOTSET)
    bot.command_log.propagate = True


@pytest.fixture
def started(ready):
    """The started bot, for tests that read only the log file.

    pytest replaces the captured stderr and the warning hook between setup and the test, so a
    test that checks printed output takes ``ready`` and calls start() in its own body.
    """
    ready.start()
    return ready


def _only_line(run) -> str:
    """The one command-log line, without its timestamp."""
    (line,) = run.lines()
    stamp, _, rest = line.partition(" ")
    assert dt.datetime.strptime(stamp, bot.LOG_DATE_FORMAT).tzinfo is not None
    return rest


def test_answered_command_gives_one_dated_line(started):
    assert started.send("status") == [format_status()]
    assert _only_line(started) == "command=status outcome=answered"


def test_failed_trend_build_names_the_root_cause(started, monkeypatch):
    monkeypatch.setattr(bot.tsmom, "todays_book", _raiser(ConnectionError("vendor down")))
    assert started.send("trend") == [bot.TREND_UNAVAILABLE]
    assert _only_line(started) == (
        "command=trend outcome=failed kind=TrendBookUnavailable cause=ConnectionError"
    )


def test_older_stored_book_is_degraded(started, monkeypatch):
    monkeypatch.setattr(trend_book_store, "_today", lambda: dt.date(2026, 3, 11))
    trend_book_store._save(trend_book_store.TrendBook(dt.date(2026, 3, 10), "SHARADAR/SFP", BOOK))
    monkeypatch.setattr(bot.tsmom, "todays_book", _raiser(ConnectionError("vendor down")))
    (reply,) = started.send("trend")
    assert "2026-03-10" in reply
    assert _only_line(started) == "command=trend outcome=degraded cause=stale-book"


def test_failed_reply_gives_one_line_and_hides_the_message(ready):
    ready.start()
    ready.reply.side_effect = NetworkError("could not send ZZTK")
    ready.send("status ZZTK")
    assert _only_line(ready) == "command=status outcome=failed kind=NetworkError cause=NetworkError"
    assert "NetworkError" in ready.stderr()
    assert "ZZTK" not in ready.written()


def test_failed_predict_logs_the_cause_without_the_ticker(ready, monkeypatch):
    ready.start()

    def predict_ticker(ticker):
        try:
            raise KeyError("ZZTK")
        except KeyError as exc:
            raise ValueError("no closes for ZZTK") from exc

    monkeypatch.setattr(bot.predict, "predict_ticker", predict_ticker)
    (reply,) = ready.send("predict ZZTK")
    assert "ZZTK" in reply
    assert _only_line(ready) == "command=predict outcome=failed kind=ValueError cause=KeyError"
    assert "ZZTK" not in ready.written()


def test_sell_without_prices_is_degraded_and_warnings_hide_the_tickers(ready, monkeypatch):
    def fetch(table, /, **params):
        raise RuntimeError(f"no rows for {params['ticker']}")

    monkeypatch.setattr(universe, "_fetch_table", fetch)
    ready.start()
    ready.send("sell 4321 ZZTK 8765 QQZX")
    assert _only_line(ready) == "command=sell outcome=degraded cause=no-price-data"
    assert "py.warnings" in ready.stderr()
    for private in ("4321", "ZZTK", "8765", "QQZX"):
        assert private not in ready.written()


def test_basket_logs_neither_budget_nor_tickers(ready, monkeypatch):
    ready.start()
    monkeypatch.setattr(bot.tsmom, "todays_book", lambda **kwargs: dict(BOOK))
    (reply,) = ready.send("basket 98765 7")
    assert "SPY" in reply
    assert "98765" in ready.ledger.read_text(encoding="utf-8")
    assert _only_line(ready) == "command=basket outcome=answered"
    for private in ("98765", *BOOK):
        assert private not in ready.written()


def test_request_log_never_shows_the_token(ready):
    ready.start()
    request_log = logging.getLogger("httpx")
    level = request_log.level
    request_log.setLevel(logging.INFO)
    try:
        with httpx.Client(transport=httpx.MockTransport(lambda request: httpx.Response(200))) as client:
            client.get(f"https://api.telegram.org/bot{TOKEN}/getMe")
    finally:
        request_log.setLevel(level)
    assert "httpx" in ready.stderr()
    assert "fake-secret" not in ready.written()


def test_rejected_token_exit_names_only_the_class(ready, monkeypatch):
    error = InvalidToken(f"The token `{TOKEN}` was rejected by the server.")
    monkeypatch.setattr(Application, "run_polling", _raiser(error))
    with pytest.raises(SystemExit) as stopped:
        ready.start()
    assert stopped.value.code == "telegram_bot: stopped by InvalidToken"
    assert stopped.value.__suppress_context__ is True
    assert "fake-secret" not in ready.written()


def test_rotation_caps_the_total_size(ready, monkeypatch):
    monkeypatch.setattr(bot, "COMMAND_LOG_FILE_BYTES", 500)
    ready.start()
    for _ in range(100):
        ready.send("status")
    files = list(bot.COMMAND_LOG_PATH.parent.iterdir())
    assert len(files) == bot.COMMAND_LOG_BACKUPS + 1
    assert sum(p.stat().st_size for p in files) <= 500 * (bot.COMMAND_LOG_BACKUPS + 1)


def test_unknown_word_is_logged_as_unrecognized(ready):
    ready.start()
    assert ready.send("/ZZTK 5000") == [format_help()]
    assert _only_line(ready) == "command=unrecognized outcome=answered"
    assert "ZZTK" not in ready.written()


def test_unwritable_log_folder_neither_stops_the_reply_nor_prints(ready, tmp_path, monkeypatch):
    blocker = tmp_path / "plain-file"
    blocker.write_text("", encoding="utf-8")
    monkeypatch.setattr(bot, "COMMAND_LOG_PATH", blocker / "logs" / "bot-commands.log")
    ready.start()
    assert ready.send("status") == [format_status()]
    assert ready.stderr() == ""


def test_known_commands_match_the_contract():
    contract = {command for item in owner_value_contract() for command in item["commands"]}
    assert bot.KNOWN_CMDS == contract | set(BOOKKEEPING_COMMANDS) | {"about"}


def test_other_chat_writes_no_line(started):
    assert started.send("status", chat_id=999) == []
    assert started.lines() == []
