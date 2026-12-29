import asyncio
import json
import os
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_sema import tracker
from telegram_bot import bot
from telegram_bot.formatting import format_track


@pytest.fixture
def ledger(tmp_path, monkeypatch):
    path = str(tmp_path / "baskets.jsonl")
    monkeypatch.setenv(tracker.LEDGER_ENV, path)
    return path


def _fake_series(prices_by_ticker):
    def fetch(ticker, start, end):
        return prices_by_ticker.get(ticker, [])
    return fetch


def test_record_list_remove_roundtrip(ledger):
    e1 = tracker.record_basket("basket", {"SPY": 3000.0, "TLT": 1000.0}, 4000.0, asof="2026-06-18")
    e2 = tracker.record_basket("basket-fast", {"BIL": 4000.0}, 4000.0, asof="2026-06-23")
    assert e1["id"] == 1 and e2["id"] == 2
    assert [e["id"] for e in tracker.list_baskets()] == [1, 2]
    assert tracker.remove_basket(1) is True
    assert [e["id"] for e in tracker.list_baskets()] == [2]
    assert tracker.remove_basket(99) is False
    # id remains stable: next record gets 3, not 1
    e3 = tracker.record_basket("basket", {"SPY": 100.0}, 100.0, asof="2026-07-01")
    assert e3["id"] == 3


def test_record_empty_alloc_is_skipped(ledger):
    assert tracker.record_basket("basket", {}, 4000.0) == {}
    assert tracker.list_baskets() == []


def test_mark_basket_math(ledger):
    entry = tracker.record_basket("basket", {"SPY": 1000.0, "TLT": 1000.0}, 2000.0, asof="2026-06-18")
    fetch = _fake_series({
        # entry close (first >= 2026-06-18) = 100; latest = 110 -> +10%
        "SPY": [("2026-06-17", 99.0), ("2026-06-18", 100.0), ("2026-07-01", 110.0)],
        # entry 50 -> 45: -10%
        "TLT": [("2026-06-18", 50.0), ("2026-07-01", 45.0)],
    })
    m = tracker.mark_basket(entry, asof="2026-07-02", fetch_series=fetch)
    assert m["total_cost"] == 2000.0
    assert m["pnl"] == pytest.approx(0.0)  # +100 -100
    by_tk = {r["ticker"]: r for r in m["rows"]}
    assert by_tk["SPY"]["ret"] == pytest.approx(0.10)
    assert by_tk["TLT"]["ret"] == pytest.approx(-0.10)
    assert m["days"] == 14
    assert m["missing"] == []


def test_mark_basket_missing_ticker_carried_at_cost(ledger):
    entry = tracker.record_basket("basket", {"SPY": 1000.0, "GONE": 500.0}, 1500.0, asof="2026-06-18")
    fetch = _fake_series({"SPY": [("2026-06-18", 100.0), ("2026-07-01", 101.0)]})
    m = tracker.mark_basket(entry, asof="2026-07-02", fetch_series=fetch)
    assert m["missing"] == ["GONE"]
    assert m["total_now"] == pytest.approx(1000.0 * 1.01 + 500.0)


def test_mark_all_orders_oldest_first(ledger):
    tracker.record_basket("basket", {"SPY": 100.0}, 100.0, asof="2026-06-18")
    tracker.record_basket("basket-fast", {"SPY": 100.0}, 100.0, asof="2026-06-23")
    fetch = _fake_series({"SPY": [("2026-06-18", 100.0), ("2026-07-01", 105.0)]})
    marks = tracker.mark_all(asof="2026-07-02", fetch_series=fetch)
    assert [m["id"] for m in marks] == [1, 2]


def test_format_track_renders_pnl_and_total():
    marks = [
        {"id": 1, "kind": "basket", "entry_date": "2026-06-18", "days": 14, "budget": 4000.0,
         "total_cost": 4000.0, "total_now": 3990.0, "pnl": -10.0, "pct": -0.0025,
         "rows": [{"ticker": "IYR", "amount": 100.0, "ret": 0.035, "pnl": 3.5},
                  {"ticker": "EEM", "amount": 100.0, "ret": -0.072, "pnl": -7.2}],
         "missing": [], "pending": False},
        {"id": 2, "kind": "basket-fast", "entry_date": "2026-06-23", "days": 9, "budget": 4000.0,
         "total_cost": 4000.0, "total_now": 4027.7, "pnl": 27.7, "pct": 0.0069,
         "rows": [{"ticker": "XLV", "amount": 87.0, "ret": 0.076, "pnl": 6.6}],
         "missing": [], "pending": False},
    ]
    out = format_track(marks)
    assert "#1 basket" in out and "#2 basket-fast" in out
    assert "-10.00" in out and "+27.70" in out
    assert "best IYR" in out and "worst EEM" in out
    assert "Total P&L: +17.70" in out
    assert "untrack" in out


def test_format_track_empty_and_pending():
    assert "No tracked baskets" in format_track([])
    pending = [{"id": 1, "kind": "basket", "entry_date": "2026-07-02", "days": 0, "budget": 100.0,
                "total_cost": 100.0, "total_now": 100.0, "pnl": 0.0, "pct": 0.0,
                "rows": [{"ticker": "SPY", "amount": 100.0, "ret": None, "pnl": 0.0}],
                "missing": ["SPY"], "pending": True}]
    assert "pending first close" in format_track(pending)


def _make_update(chat_id: int, text: str):
    update = MagicMock()
    update.effective_chat.id = chat_id
    update.message.text = text
    update.message.reply_text = AsyncMock()
    return update


def test_bot_track_command_empty_ledger(ledger):
    handler = bot.make_message_handler(allowed_chat_id=123)
    u = _make_update(123, "track")
    asyncio.run(handler(u, MagicMock()))
    assert "No tracked baskets" in u.message.reply_text.await_args.args[0]


def test_bot_untrack_usage_and_missing(ledger):
    handler = bot.make_message_handler(allowed_chat_id=123)
    u = _make_update(123, "untrack")
    asyncio.run(handler(u, MagicMock()))
    assert "Usage: untrack" in u.message.reply_text.await_args.args[0]
    u2 = _make_update(123, "untrack 7")
    asyncio.run(handler(u2, MagicMock()))
    assert "No tracked basket" in u2.message.reply_text.await_args.args[0]


def test_bot_basket_auto_records(ledger, monkeypatch):
    monkeypatch.setattr(bot.tsmom, "todays_book", lambda **k: {"SPY": 0.6, "TLT": 0.4})
    handler = bot.make_message_handler(allowed_chat_id=123)
    u = _make_update(123, "basket 1000")
    asyncio.run(handler(u, MagicMock()))
    entries = tracker.list_baskets()
    assert len(entries) == 1
    assert entries[0]["kind"] == "basket"
    assert entries[0]["budget"] == 1000.0
    assert set(entries[0]["alloc"]) == {"SPY", "TLT"}
    assert sum(entries[0]["alloc"].values()) == pytest.approx(1000.0)
