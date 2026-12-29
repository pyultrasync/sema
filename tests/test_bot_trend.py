import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from telegram_bot.bot import make_message_handler
from telegram_bot.formatting import format_tsmom_book


def _make_update(chat_id, text):
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.message.text = text
    update.message.reply_text = AsyncMock()
    return update


def _run(handler, update):
    asyncio.run(handler(update, MagicMock()))


def test_format_tsmom_book_renders_positions():
    book = {"SPY": 0.058, "TLT": -0.12, "GLD": 0.04}
    text = format_tsmom_book(book)
    assert text
    for t in ("SPY", "TLT", "GLD"):
        assert t in text
    lines = text.split("\n")
    # TLT has the largest |weight| so it must be the FIRST position line
    # (position lines start with LONG/SHORT; the header lines come before them).
    position_lines = [ln for ln in lines if ln.startswith(("LONG", "SHORT"))]
    assert "TLT" in position_lines[0]
    tlt_line = next(line for line in lines if "TLT" in line)
    spy_line = next(line for line in lines if "SPY" in line)
    gld_line = next(line for line in lines if "GLD" in line)
    assert "SHORT" in tlt_line
    assert "LONG" in spy_line
    assert "LONG" in gld_line
    assert "-12.00%" in tlt_line
    assert "+5.80%" in spy_line
    assert "+4.00%" in gld_line


def test_format_tsmom_book_empty_returns_no_data_line():
    text = format_tsmom_book({})
    assert text
    assert "\n" not in text


def test_format_tsmom_book_is_deterministic():
    book = {"SPY": 0.058, "TLT": -0.12, "GLD": 0.04}
    assert format_tsmom_book(book) == format_tsmom_book(book)


def test_trend_command_dispatches_to_todays_book():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "trend")
    with patch(
        "ai_sema.tsmom.todays_book",
        return_value={"SPY": 0.058, "TLT": -0.12},
    ) as todays_book:
        _run(handler, update)
    todays_book.assert_called_once()
    sent = " ".join(c.args[0] for c in update.message.reply_text.await_args_list)
    assert "SPY" in sent


def test_trend_command_non_allowed_chat_gets_no_reply():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(999, "trend")
    with patch("ai_sema.tsmom.todays_book") as todays_book:
        _run(handler, update)
    todays_book.assert_not_called()
    update.message.reply_text.assert_not_called()
