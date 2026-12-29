"""The stored trend book: one build per day, shared by trend and basket, never by sell."""
import asyncio
import datetime
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from ai_sema import trend_book_store as store
from ai_sema import tracker, tsmom, universe
from ai_sema.advice_line import NOT_ADVICE_LINE
from telegram_bot import bot

DAY = datetime.date(2026, 3, 10)
NEXT = datetime.date(2026, 3, 11)
MONTHS = [str(p) for p in pd.period_range("2023-10", "2026-03", freq="M")]


class Vendor:
    """Stands in for universe._fetch_table with synthetic prices, recording each table read."""

    def __init__(self):
        self.mode = "ok"
        self.tables = []

    def __call__(self, table, /, **params):
        self.tables.append(table)
        if self.mode == "raise":
            raise RuntimeError("vendor down")
        if self.mode == "empty":
            return pd.DataFrame()
        step = -0.5 if params["ticker"] == "TLT" else 0.5
        prices = [100.0 + step * i + (i % 2) for i in range(len(MONTHS))]
        return pd.DataFrame({"date": [f"{m}-05" for m in MONTHS], "closeadj": prices})


@pytest.fixture
def vendor(tmp_path, monkeypatch):
    fake = Vendor()
    monkeypatch.setattr(universe, "_fetch_table", fake)
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, "test-key")
    monkeypatch.setattr(store, "_today", lambda: DAY)
    monkeypatch.setenv(tracker.LEDGER_ENV, str(tmp_path / "baskets.jsonl"))
    return fake


def _reply(text):
    handler = bot.make_message_handler(allowed_chat_id=123)
    update = MagicMock()
    update.effective_chat.id = 123
    update.message.text = text
    update.message.reply_text = AsyncMock()
    asyncio.run(handler(update, MagicMock()))
    return "\n".join(call.args[0] for call in update.message.reply_text.call_args_list)


def _files():
    return sorted(p.name for p in store.DEFAULT_ROOT.glob("*"))


def test_record_holds_book_date_and_actual_source(vendor):
    record = store.current_book()
    data = json.loads((store.DEFAULT_ROOT / "2026-03-10.json").read_text(encoding="utf-8"))
    assert data == {"date": record.date.isoformat(), "source": record.source, "book": record.book}
    assert record.date == DAY
    assert {record.source} == set(vendor.tables)
    assert set(record.book) == set(tsmom.TSMOM_ETFS)
    assert _files() == ["2026-03-10.json"]


def test_second_request_same_day_makes_no_vendor_call(vendor):
    first = store.current_book()
    assert len(vendor.tables) == 17
    vendor.tables.clear()
    assert store.current_book() == first
    assert vendor.tables == []


@pytest.mark.parametrize("order", [("trend", "basket 1000"), ("basket 1000", "trend")])
def test_trend_and_basket_share_one_book(vendor, order):
    assert "2026-03-10" in _reply(order[0])
    assert len(vendor.tables) == 17
    vendor.tables.clear()
    assert "2026-03-10" in _reply(order[1])
    assert vendor.tables == []


def test_next_day_builds_and_stores_a_new_book(vendor, monkeypatch):
    store.current_book()
    vendor.tables.clear()
    monkeypatch.setattr(store, "_today", lambda: NEXT)
    record = store.current_book()
    assert record.date == NEXT
    assert record.stale is False
    assert len(vendor.tables) == 17
    assert _files() == ["2026-03-10.json", "2026-03-11.json"]


@pytest.mark.filterwarnings("ignore:tsmom")
@pytest.mark.parametrize("mode", ["raise", "empty"])
def test_failed_build_serves_newest_stored_book_with_its_date(vendor, monkeypatch, mode):
    store.current_book()
    monkeypatch.setattr(store, "_today", lambda: NEXT)
    vendor.mode = mode
    for command in ("trend", "basket 1000"):
        reply = _reply(command)
        assert "could not be built" in reply
        assert "2026-03-10" in reply
        assert "SPY" in reply
    assert _files() == ["2026-03-10.json"]
    vendor.mode = "ok"
    assert store.current_book().date == NEXT


@pytest.mark.filterwarnings("ignore:tsmom")
@pytest.mark.parametrize("mode", ["raise", "empty"])
def test_failed_build_with_empty_store_says_unavailable(vendor, mode):
    vendor.mode = mode
    assert _reply("trend") == bot.TREND_UNAVAILABLE
    assert _reply("basket 1000") == bot.TREND_UNAVAILABLE
    assert _files() == []
    assert tracker.list_baskets() == []


def test_non_finite_book_is_not_stored(vendor, monkeypatch):
    monkeypatch.setattr(tsmom, "todays_book", lambda **k: {"SPY": float("nan")})
    with pytest.raises(store.TrendBookUnavailable):
        store.current_book()
    assert _files() == []


def test_unreadable_and_future_records_are_skipped(vendor, monkeypatch):
    good = store.current_book()
    text = (store.DEFAULT_ROOT / "2026-03-10.json").read_text(encoding="utf-8")
    (store.DEFAULT_ROOT / "2026-03-11.json").write_text(text[: len(text) // 2], encoding="utf-8")
    future = {"date": "2026-03-20", "source": good.source, "book": {"SPY": 0.9}}
    (store.DEFAULT_ROOT / "2026-03-20.json").write_text(json.dumps(future), encoding="utf-8")
    monkeypatch.setattr(store, "_today", lambda: NEXT)
    record = store.newest_stored()
    assert record.date == DAY
    assert record.book == good.book
    assert record.stale is True


def test_build_timeout_serves_stored_book(vendor, monkeypatch):
    store.current_book()
    monkeypatch.setattr(store, "_today", lambda: NEXT)
    event = threading.Event()

    def slow_build(**k):
        event.wait(timeout=5)
        return {}

    monkeypatch.setattr(tsmom, "todays_book", slow_build)
    monkeypatch.setattr(bot, "HEAVY_TIMEOUT", 0.05)
    timer = threading.Timer(0.3, event.set)
    timer.start()
    try:
        reply = _reply("trend")
    finally:
        timer.join()
    assert "could not be built" in reply
    assert "2026-03-10" in reply


def test_concurrent_first_requests_build_once(vendor, monkeypatch):
    calls = []

    def build(**k):
        calls.append(k)
        time.sleep(0.1)
        return {"SPY": 0.5}

    monkeypatch.setattr(tsmom, "todays_book", build)
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(store.current_book) for _ in range(4)]
        records = [f.result() for f in futures]
    assert calls == [{"asof": DAY, "source": tsmom.BOOK_PRICE_SOURCE}]
    assert all(r == records[0] for r in records)


def test_sell_reply_unchanged_and_never_touches_the_store(vendor, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("sell must not touch the trend book store")

    for name in ("current_book", "newest_stored", "_read", "_save"):
        monkeypatch.setattr(store, name, forbidden)
    assert _reply("sell 100 SPY 50 TLT") == (
        "\U0001F4C9 Sell guidance — 12-month trend rule\n"
        "SPY (100 sh): SELL 36% (~36 sh) — uptrend +5%\n"
        "TLT (50 sh): SELL 66% (~33 sh) — downtrend -6%\n"
        "\n"
        "⚠️ Trend-following rule, NOT validated per-name alpha. 0% = hold, 100% = sell all.\n"
        + NOT_ADVICE_LINE
    )
    assert _files() == []
