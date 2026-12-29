import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from telegram_bot import bot
from telegram_bot.bot import RateLimiter, _bg, make_message_handler


def _make_update(chat_id: int, text: str):
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.message.text = text
    update.message.reply_text = AsyncMock()
    return update


def test_rate_limiter_allows_then_blocks_within_interval():
    clock = {"t": 100.0}
    rl = RateLimiter(min_interval=5.0, clock=lambda: clock["t"])
    assert rl.allow("c") is True       # first
    assert rl.allow("c") is False      # immediate repeat blocked
    clock["t"] = 106.0
    assert rl.allow("c") is True       # after interval
    assert rl.allow("other") is True   # independent key


def test_bg_times_out(monkeypatch):
    import time as _t

    monkeypatch.setattr(bot, "HEAVY_TIMEOUT", 0.05)
    with pytest.raises(asyncio.TimeoutError):
        asyncio.run(_bg(lambda: _t.sleep(0.3) or "done"))


def test_bg_returns_value():
    assert asyncio.run(_bg(lambda x: x + 1, 41)) == 42


def test_heavy_command_cooldown(monkeypatch):
    monkeypatch.setattr(bot.tsmom, "todays_book", lambda **k: {})
    frozen = RateLimiter(min_interval=100.0, clock=lambda: 0.0)  # never advances -> 2nd blocked
    handler = make_message_handler(allowed_chat_id=123, limiter=frozen)

    u1 = _make_update(123, "trend")
    asyncio.run(handler(u1, MagicMock()))
    u2 = _make_update(123, "trend")
    asyncio.run(handler(u2, MagicMock()))

    second = u2.message.reply_text.await_args.args[0]
    assert "One moment" in second


def test_help_command_not_rate_limited(monkeypatch):
    frozen = RateLimiter(min_interval=100.0, clock=lambda: 0.0)
    handler = make_message_handler(allowed_chat_id=123, limiter=frozen)
    for _ in range(3):  # help is not a heavy command -> never cooled down
        u = _make_update(123, "help")
        asyncio.run(handler(u, MagicMock()))
        assert "One moment" not in u.message.reply_text.await_args.args[0]
