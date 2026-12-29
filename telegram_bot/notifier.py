"""Thin outbound Telegram wrapper for the daily paper-summary push.

The bot itself is inbound-only (it replies to updates via reply_text); there is
no reusable outbound helper. This wraps python-telegram-bot's Bot.send_message
— the same library the bot uses — so the daily cycle can push one plain-text
message without a new/parallel network client.
"""
from __future__ import annotations


def send_telegram_message(text: str, token: str, chat_id: int) -> None:
    """Send one plain-text message via python-telegram-bot's Bot.send_message."""
    import asyncio

    from telegram import Bot

    async def _send() -> None:
        await Bot(token).send_message(chat_id=chat_id, text=text)

    asyncio.run(_send())
