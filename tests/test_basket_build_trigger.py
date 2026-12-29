"""The running bot builds the stock basket at start and once per later local day."""

import asyncio
import json
import logging
import socket
import threading
from datetime import date
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from telegram.ext import ExtBot, Updater

from ai_sema import basket_artifact, experiment_registry, snapshot_store
from telegram_bot import __main__ as entry
from telegram_bot import bot
from telegram_bot.formatting import format_status
from tests.test_basket_artifact import _registry
from tests.test_stock_momentum_basket import MONTH, _store

DAY = date(2007, 1, 15)
NEXT_DAY = date(2007, 1, 16)
CHAT = 123
TOKEN = "123:test"
WRITTEN = "build=stock-basket outcome=written"


@pytest.fixture
def held(tmp_path, monkeypatch, caplog):
    """Held data under tmp_path, a settable local day and the captured command-log lines."""
    clock = SimpleNamespace(
        day=DAY,
        path=tmp_path / "artifacts" / "stock-basket.json",
        registry=tmp_path / "experiments.jsonl",
        lines=lambda: [r.getMessage() for r in caplog.records if r.name == bot.command_log.name],
    )
    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", _store(tmp_path))
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", _registry(tmp_path))
    monkeypatch.setattr(basket_artifact, "DEFAULT_PATH", clock.path)
    monkeypatch.setattr(bot, "_today", lambda: clock.day)
    monkeypatch.setattr(bot, "BASKET_CHECK_SECONDS", 0.01)
    monkeypatch.setattr(ExtBot, "initialize", AsyncMock())
    caplog.set_level(logging.INFO, logger=bot.command_log.name)
    return clock


async def _until(condition) -> None:
    async with asyncio.timeout(20):
        while not condition():
            await asyncio.sleep(0.005)


async def _started():
    application = bot.build_application(TOKEN, CHAT)
    await application.initialize()
    await application.post_init(application)
    return application


async def _with_trigger(scenario) -> None:
    application = await _started()
    task = application.bot_data[bot.BASKET_TASK]  # kept here because shutdown pops it
    try:
        await scenario()
        assert not task.done()
    finally:
        await application.post_shutdown(application)
    assert task.cancelled()


def _count_builds(monkeypatch, error=None) -> list[date]:
    days = []

    def build(today):
        days.append(today)
        if error is not None:
            raise error

    monkeypatch.setattr(bot, "_write_stock_basket", build)
    return days


def test_real_start_up_writes_the_file_and_shuts_down(held, monkeypatch):
    async def start_polling(self, *args, **kwargs):
        await _until(held.lines)
        raise SystemExit

    monkeypatch.setattr(entry, "load_config", lambda: (TOKEN, CHAT))
    monkeypatch.setattr(entry, "start_logging", lambda: None)
    monkeypatch.setattr(ExtBot, "shutdown", AsyncMock())
    monkeypatch.setattr(Updater, "start_polling", start_polling)
    asyncio.set_event_loop(asyncio.new_event_loop())  # run_polling uses and closes it
    try:
        entry.main()
    finally:
        asyncio.set_event_loop(None)

    assert held.lines() == [WRITTEN]
    artifact = json.loads(held.path.read_text(encoding="utf-8"))
    assert artifact["date"] == DAY.isoformat()
    assert artifact["snapshot_month"] == MONTH


def test_build_uses_no_network_and_leaves_the_registry_unchanged(held, monkeypatch):
    before = held.registry.read_bytes()
    calls = []

    def refuse(*args, **kwargs):
        calls.append(args)
        raise OSError("no network in tests")

    async def scenario():
        # No await has yielded since post_init, so the build has not started yet.
        monkeypatch.setattr(socket.socket, "connect", refuse)
        monkeypatch.setattr(socket, "getaddrinfo", refuse)
        await _until(held.lines)

    asyncio.run(_with_trigger(scenario))
    assert held.lines() == [WRITTEN]
    assert calls == []
    assert held.registry.read_bytes() == before


def test_one_build_per_local_day(held, monkeypatch):
    days = _count_builds(monkeypatch)

    async def scenario():
        await _until(lambda: len(held.lines()) == 1)
        await asyncio.sleep(0.2)  # about 20 checks
        assert days == [DAY]
        held.day = NEXT_DAY
        await _until(lambda: len(held.lines()) == 2)
        await asyncio.sleep(0.2)
        assert days == [DAY, NEXT_DAY]

    asyncio.run(_with_trigger(scenario))


@pytest.mark.parametrize(
    ("error", "outcome"),
    [
        (
            basket_artifact.ArtifactRefused("old-month", "2006-10 is\ntoo old"),
            "refused reason=old-month: 2006-10 is too old",
        ),
        (ValueError("private detail"), "failed kind=ValueError cause=ValueError"),
    ],
    ids=["refused", "failed"],
)
def test_unsuccessful_build_is_logged_and_tried_again_next_day(held, monkeypatch, error, outcome):
    days = _count_builds(monkeypatch, error)
    line = f"build=stock-basket outcome={outcome}"

    async def scenario():
        await _until(lambda: len(held.lines()) == 1)
        await asyncio.sleep(0.2)  # no second attempt on the same day
        assert days == [DAY]
        assert held.lines() == [line]
        held.day = NEXT_DAY
        await _until(lambda: len(held.lines()) == 2)
        assert days == [DAY, NEXT_DAY]
        assert held.lines() == [line, line]

    asyncio.run(_with_trigger(scenario))


def test_reply_and_shutdown_do_not_wait_for_a_running_build(held, monkeypatch):
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def build(today):
        started.set()
        release.wait(20)
        finished.set()

    monkeypatch.setattr(bot, "_write_stock_basket", build)
    reply = AsyncMock()
    update = SimpleNamespace(
        effective_chat=SimpleNamespace(id=CHAT),
        message=SimpleNamespace(text="status", reply_text=reply),
    )

    async def run():
        try:
            application = await _started()
            await _until(started.is_set)
            await asyncio.wait_for(application.handlers[0][0].callback(update, None), 5)
            reply.assert_awaited_once_with(format_status())
            await asyncio.wait_for(application.post_shutdown(application), 5)
            assert not finished.is_set()
        finally:
            release.set()  # inside the loop, because asyncio.run joins the worker thread

    asyncio.run(run())


def test_shutdown_without_a_started_build_is_quiet(held):
    application = bot.build_application(TOKEN, CHAT)
    asyncio.run(application.post_shutdown(application))
