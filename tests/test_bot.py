from telegram_bot.bot import split_message


def test_every_chunk_within_limit():
    text = "\n".join(f"line {i} " + "x" * 50 for i in range(500))
    limit = 200
    chunks = split_message(text, limit=limit)
    assert chunks
    for chunk in chunks:
        assert len(chunk) <= limit


def test_rejoining_chunks_reproduces_content():
    # Newlines are the only permitted split points, so rejoining chunks with
    # '\n' must reproduce the original text with no characters lost.
    text = "\n".join(f"row {i}" for i in range(300))
    chunks = split_message(text, limit=100)
    assert "\n".join(chunks) == text


def test_single_long_line_is_hard_split():
    limit = 50
    line = "a" * 175  # no newlines, longer than limit
    chunks = split_message(line, limit=limit)
    assert len(chunks) > 1
    for chunk in chunks:
        assert len(chunk) <= limit
    assert "".join(chunks) == line  # no characters lost on hard-split


def test_text_under_limit_is_single_chunk():
    text = "short reply\nsecond line"
    chunks = split_message(text, limit=4000)
    assert chunks == [text]


def test_line_exactly_at_limit_stays_one_piece():
    limit = 10
    line = "x" * limit  # exactly == limit
    chunks = split_message(line, limit=limit)
    assert chunks == [line]


def test_empty_string_yields_one_chunk_and_never_raises():
    assert split_message("") == [""]
    assert split_message("   ") == ["   "]


def test_default_limit_is_4000():
    text = "y" * 4500
    chunks = split_message(text)  # default limit
    for chunk in chunks:
        assert len(chunk) <= 4000
    assert "".join(chunks) == text


import asyncio
from unittest.mock import AsyncMock, MagicMock

from telegram_bot.bot import make_message_handler


def _make_update(chat_id: int, text: str):
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.message.text = text
    update.message.reply_text = AsyncMock()
    return update


def test_unrecognized_message_defaults_to_help_menu():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "anything random")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "trend" in reply and "status" in reply  # the command menu


def test_status_command_replies_with_research_state():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "status")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "VALIDATED" in reply.upper() and "trend" in reply


def test_trend_command_returns_book(monkeypatch):
    import ai_sema.tsmom as _tsmom
    monkeypatch.setattr(_tsmom, "todays_book", lambda *a, **k: {"SPY": 0.05, "TLT": -0.1})
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "trend")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "SPY" in reply and "TLT" in reply


def test_message_from_other_chat_is_dropped():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(999, "trend")
    asyncio.run(handler(update, MagicMock()))
    update.message.reply_text.assert_not_called()


def test_basket_command_allocates_budget(monkeypatch):
    import ai_sema.tsmom as _tsmom
    monkeypatch.setattr(_tsmom, "todays_book", lambda *a, **k: {"SPY": 0.3, "TLT": 0.2, "GLD": -0.5})
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket 10000")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "SPY" in reply and "$" in reply and "C$" not in reply and "GLD" not in reply  # short excluded


def test_basket_command_bad_input_shows_usage():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "Usage" in reply


def test_basket_fast_command_returns_rows(monkeypatch):
    import ai_sema.tsmom_fast as _tf
    monkeypatch.setattr(
        _tf, "fast_basket_rows",
        lambda *a, **k: [
            {"ticker": "SPY", "amount": 2500.0, "pct": 62.5, "cluster": "eq", "trail_ret": 0.08, "hold_days": 56},
            {"ticker": "TLT", "amount": 1500.0, "pct": 37.5, "cluster": "bond", "trail_ret": 0.03, "hold_days": 35},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-fast 4000")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "SPY" in reply and "$" in reply and "hold" in reply and "EXPERIMENTAL" in reply


def test_basket_fast_bad_input_shows_usage():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-fast")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "Usage" in reply and "basket-fast" in reply


def test_basket_fast_with_n_shows_concentration_note(monkeypatch):
    import ai_sema.tsmom_fast as _tf
    monkeypatch.setattr(
        _tf, "fast_basket_rows",
        lambda *a, **k: [
            {"ticker": "SPY", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.08, "hold_days": 56},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-fast 4000 2")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "limited to top 2" in reply


def test_basket_canada_with_n_shows_concentration_note(monkeypatch):
    import ai_sema.canada as _canada
    monkeypatch.setattr(
        _canada, "canada_basket_rows",
        lambda *a, **k: [
            {"ticker": "XIU", "symbol": "XIU.TO", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": None},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-canada 4000 1")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "limited to top 1" in reply


def test_basket_fast_canada_with_n_shows_concentration_note(monkeypatch):
    import ai_sema.canada as _canada
    monkeypatch.setattr(
        _canada, "canada_basket_rows",
        lambda *a, **k: [
            {"ticker": "XIU", "symbol": "XIU.TO", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": 56},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-fast-canada 4000 1")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "limited to top 1" in reply


def test_basket_canada_command_returns_rows(monkeypatch):
    import ai_sema.canada as _canada
    monkeypatch.setattr(
        _canada, "canada_basket_rows",
        lambda *a, **k: [
            {"ticker": "XIU", "symbol": "XIU.TO", "amount": 6000.0, "pct": 60.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": None},
            {"ticker": "XBB", "symbol": "XBB.TO", "amount": 4000.0, "pct": 40.0, "cluster": "bond", "trail_ret": 0.02, "hold_days": None},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-canada 10000")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "XIU" in reply and "$" in reply and "UNVALIDATED" in reply


def test_basket_fast_canada_command_returns_rows(monkeypatch):
    import ai_sema.canada as _canada
    monkeypatch.setattr(
        _canada, "canada_basket_rows",
        lambda *a, **k: [
            {"ticker": "XIU", "symbol": "XIU.TO", "amount": 4000.0, "pct": 100.0, "cluster": "eq", "trail_ret": 0.1, "hold_days": 56},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-fast-canada 4000")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "XIU" in reply and "hold" in reply and "UNVALIDATED" in reply


def test_basket_canada_bad_input_shows_usage():
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "basket-canada")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "Usage" in reply and "basket-canada" in reply


def test_basket_and_help_render_usd_not_cad():
    from telegram_bot.formatting import format_basket, format_help
    basket = format_basket({"SPY": 6000.0, "TLT": 4000.0}, 10000.0)
    help_text = format_help()
    assert "$" in basket
    assert "C$" not in basket
    assert "USD" in help_text
    assert "CAD" not in help_text
    assert "C$" not in help_text


def test_sell_command_renders_guidance(monkeypatch):
    import ai_sema.tsmom as _tsmom
    monkeypatch.setattr(
        _tsmom, "sell_advice",
        lambda holdings, *a, **k: [
            {"ticker": "SPY", "shares": 100, "ok": True, "sell_pct": 0.0, "shares_to_sell": 0, "trend": 0.25},
        ],
    )
    handler = make_message_handler(allowed_chat_id=123)
    update = _make_update(123, "sell 100 SPY")
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "SPY" in reply and "SELL" in reply


def test_parse_holdings():
    from telegram_bot.bot import _parse_holdings
    assert _parse_holdings("sell 100 SPY 50 TLT 200 aapl") == [(100, "SPY"), (50, "TLT"), (200, "AAPL")]
