"""Slash-prefixed messages through the application's real handler registration and filter."""

import asyncio
import datetime as dt
from unittest.mock import AsyncMock, MagicMock

import pytest
from telegram import Chat, Message, MessageEntity, Update, User
from telegram.ext import ExtBot

from telegram_bot import bot
from telegram_bot.formatting import format_help

CHAT = 123
BOOK = {"SPY": 0.058, "TLT": -0.12}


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


@pytest.fixture
def send(monkeypatch):
    """Send one text through a fresh application's process_update and return its replies."""
    monkeypatch.setattr(ExtBot, "initialize", AsyncMock())
    reply = AsyncMock()
    monkeypatch.setattr(Message, "reply_text", reply)

    def _send(text: str, chat_id: int = CHAT) -> list[str]:
        reply.reset_mock()

        async def _run() -> None:
            application = bot.build_application("1:test", CHAT)
            await application.initialize()
            await application.process_update(_update(chat_id, text))

        asyncio.run(_run())
        return [call.args[0] for call in reply.await_args_list]

    return _send


@pytest.fixture
def todays_book(monkeypatch):
    fake = MagicMock(return_value=BOOK)
    monkeypatch.setattr(bot.tsmom, "todays_book", fake)
    return fake


@pytest.mark.parametrize("word", ["start", "help"])
def test_start_and_help_return_the_menu_in_both_forms(send, word):
    assert send(word) == [format_help()]
    assert send(f"/{word}") == [format_help()]


def test_slash_trend_matches_plain_trend(send, todays_book):
    plain = send("trend")
    assert "SPY" in plain[0]
    assert send("/trend") == plain


@pytest.mark.parametrize("text", ["/nosuchcommand", "/nosuchcommand 5", "/", "/@some_bot"])
def test_unknown_slash_word_returns_the_menu(send, text):
    assert send(text) == [format_help()]


@pytest.mark.parametrize(
    ("slash", "plain"),
    [
        ("/start@some_bot", "start"),
        ("/start payload", "start"),
        ("/STATUS@some_bot", "status"),
        ("/about", "about"),
        ("/basket", "basket"),
        ("/basket-fast", "basket-fast"),
        ("/basket-canada", "basket-canada"),
        ("/basket-fast-canada", "basket-fast-canada"),
        ("/predict", "predict"),
        ("/sell", "sell"),
        ("/untrack", "untrack"),
        ("/stock-basket", "stock-basket"),
    ],
)
def test_slash_form_matches_plain_form(send, monkeypatch, slash, plain):
    monkeypatch.setattr(bot.basket_command, "reply", lambda: "stock basket reply")
    expected = send(plain)
    assert len(expected) == 1
    assert send(slash) == expected


def test_slash_arguments_reach_the_command(send, monkeypatch):
    advice = MagicMock(return_value=[])
    monkeypatch.setattr(bot.tsmom, "sell_advice", advice)
    monkeypatch.setattr(bot, "format_sell", lambda rows: "sell reply")
    assert send("/sell@some_bot 100 SPY 50 tlt") == ["sell reply"]
    advice.assert_called_once_with([(100, "SPY"), (50, "TLT")])


def test_slash_track_matches_plain_track(send, monkeypatch):
    marks = MagicMock(return_value=[])
    monkeypatch.setattr(bot.tracker, "mark_all", marks)
    assert send("/track") == send("track")
    assert marks.call_count == 2


@pytest.mark.parametrize("text", ["/start", "/help", "/trend"])
def test_other_chat_gets_no_reply_and_runs_nothing(send, todays_book, text):
    assert send(text, chat_id=999) == []
    todays_book.assert_not_called()
