"""The trend book without a paid key: built from the keyless source, and the reply says so."""
import asyncio
import datetime
import json
import os
import socket
import subprocess
import sys
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import market_data, snapshot_store, tracker, tsmom, tsmom_backtest, universe
from ai_sema import trend_book_store as store
from ai_sema.advice_line import NOT_ADVICE_LINE
from ai_sema.cli import cli
from telegram_bot import bot, config

DAY = datetime.date(2026, 3, 10)
MONTHS = [str(p) for p in pd.period_range("2023-10", "2026-03", freq="M")]
MEASURED = "Figures: no performance figure is published in this repository."
KEY_ENVS = ("SHARADAR_API_KEY", "NASDAQ_DATA_LINK_API_KEY")


def _closes(ticker):
    step = -0.5 if ticker == "TLT" else 0.5
    return [100.0 + step * i + (i % 2) for i in range(len(MONTHS))]


class Prices:
    """Synthetic closes behind both provider boundaries, recording each ticker requested."""

    def __init__(self):
        self.empty = set()
        self.short = set()
        self.paid_down = False
        self.keyless_calls = []
        self.paid_calls = []

    def keyless(self, ticker, period):
        self.keyless_calls.append(ticker)
        if ticker in self.empty:
            return pd.DataFrame()
        bars = dict(zip([f"{m}-05" for m in MONTHS], _closes(ticker)))
        if ticker in self.short:
            del bars[f"{MONTHS[len(MONTHS) // 2]}-05"]
        bars[DAY.isoformat()] = 9999.0  # the build day's own bar, which must never be used
        index = pd.DatetimeIndex(list(bars)).tz_localize("America/New_York")
        return pd.DataFrame({"Close": list(bars.values())}, index=index)

    def paid(self, table, /, **params):
        self.paid_calls.append(params["ticker"])
        if self.paid_down:
            raise RuntimeError("vendor down")
        dates = [f"{m}-05" for m in MONTHS]
        return pd.DataFrame({"date": dates, "closeadj": _closes(params["ticker"])})


@pytest.fixture
def prices(tmp_path, monkeypatch):
    def no_network(*args, **kwargs):
        raise AssertionError("tests must not open a network connection")

    fake = Prices()
    monkeypatch.setattr(socket.socket, "connect", no_network)
    monkeypatch.setattr(market_data, "_download_history", fake.keyless)
    monkeypatch.setattr(universe, "_fetch_table", fake.paid)
    monkeypatch.setattr(store, "_today", lambda: DAY)
    monkeypatch.setattr(store, "DEFAULT_ROOT", tmp_path / "trend-books")
    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", tmp_path / "snapshots")
    monkeypatch.setenv(tracker.LEDGER_ENV, str(tmp_path / "baskets.jsonl"))
    for name in (*KEY_ENVS, tsmom_backtest.SNAPSHOT_PIN_ENV):
        monkeypatch.delenv(name, raising=False)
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


def test_no_key_builds_and_stores_the_keyless_book(prices):
    record = store.current_book()
    data = json.loads((store.DEFAULT_ROOT / "2026-03-10.json").read_text(encoding="utf-8"))
    assert data == {
        "date": "2026-03-10",
        "source": tsmom.KEYLESS_PRICE_SOURCE,
        "book": record.book,
    }
    assert prices.keyless_calls == list(tsmom.TSMOM_ETFS)
    assert prices.paid_calls == []
    # The paid closes have no DAY bar, so equal books also prove that bar was left out.
    assert record.book == tsmom.todays_book(asof=DAY)
    assert len(prices.paid_calls) == 17


@pytest.mark.parametrize("command", ["trend", "basket 1000"])
def test_keyless_reply_names_source_and_publishes_no_figure(prices, command):
    reply = _reply(command)
    assert reply.splitlines()[0] == "Trend book of 2026-03-10 (prices: Yahoo Finance)"
    assert MEASURED in reply
    for absent in ("Validated edge", "Validated trend basket", "Left out"):
        assert absent not in reply


@pytest.mark.parametrize("key_env", KEY_ENVS)
def test_paid_key_uses_only_the_paid_source(prices, monkeypatch, key_env):
    monkeypatch.setenv(key_env, "test-key")
    reply = _reply("trend")
    assert reply.splitlines()[0] == "Trend book of 2026-03-10 (prices: SHARADAR/SFP)"
    assert MEASURED in reply
    assert "Sharpe" not in reply
    assert prices.keyless_calls == []
    assert len(prices.paid_calls) == 17


def test_empty_key_counts_as_no_key(prices, monkeypatch):
    for name in KEY_ENVS:
        monkeypatch.setenv(name, "")
    assert store.current_book().source == tsmom.KEYLESS_PRICE_SOURCE
    assert prices.paid_calls == []


def test_paid_failure_never_falls_back_to_keyless(prices, monkeypatch):
    monkeypatch.setenv(KEY_ENVS[0], "test-key")
    prices.paid_down = True
    assert _reply("trend") == bot.TREND_UNAVAILABLE
    assert prices.paid_calls != []
    assert prices.keyless_calls == []


@pytest.mark.parametrize("key_at_build", [True, False])
def test_reply_names_the_source_recorded_at_build(prices, monkeypatch, key_at_build):
    if key_at_build:
        monkeypatch.setenv(KEY_ENVS[0], "test-key")
    built = store.current_book()
    assert built.source == (
        tsmom.BOOK_PRICE_SOURCE if key_at_build else tsmom.KEYLESS_PRICE_SOURCE
    )
    if key_at_build:
        monkeypatch.delenv(KEY_ENVS[0])
    else:
        monkeypatch.setenv(KEY_ENVS[0], "test-key")
    reply = _reply("trend")
    assert reply.splitlines()[0] == f"Trend book of 2026-03-10 (prices: {built.source})"
    assert MEASURED in reply


@pytest.mark.filterwarnings("ignore:tsmom")
def test_no_usable_keyless_prices_stores_nothing(prices):
    prices.empty = set(tsmom.TSMOM_ETFS)
    assert _reply("trend") == bot.TREND_UNAVAILABLE
    assert prices.keyless_calls == list(tsmom.TSMOM_ETFS)
    assert _files() == []


@pytest.mark.filterwarnings("ignore:tsmom")
def test_etfs_without_usable_keyless_prices_are_named(prices):
    prices.empty = {"DBA"}
    prices.short = {"SPY"}
    reply = _reply("trend")
    assert reply.splitlines()[1] == "Left out, no usable Yahoo Finance prices: SPY, DBA"
    data = json.loads((store.DEFAULT_ROOT / "2026-03-10.json").read_text(encoding="utf-8"))
    assert set(data["book"]) == set(tsmom.TSMOM_ETFS) - {"SPY", "DBA"}


def test_unknown_source_is_refused(prices):
    with pytest.raises(ValueError):
        tsmom.todays_book(asof=DAY, source="other")
    assert prices.keyless_calls == prices.paid_calls == []


@pytest.fixture
def settings_file(prices, tmp_path, monkeypatch):
    """A temporary .env behind the command's load_dotenv call; loaded values are undone."""
    path = tmp_path / ".env"
    path.write_text("", encoding="utf-8")
    for name in ("BOT_TOKEN", "ALLOWED_CHAT_ID", *KEY_ENVS):
        monkeypatch.setenv(name, "")  # registers the name, so monkeypatch also undoes a loaded value
        monkeypatch.delenv(name)
    load = config.load_dotenv
    monkeypatch.setattr(config, "load_dotenv", lambda: load(path))
    return path


def _command():
    result = CliRunner().invoke(cli, ["trend-book"])
    assert result.exit_code == 0
    assert result.stderr == ""
    return result.stdout


def test_command_prints_the_bots_trend_reply(settings_file):
    text = _command()
    assert text == _reply("trend") + "\n"
    lines = text.splitlines()
    assert lines[0] == "Trend book of 2026-03-10 (prices: Yahoo Finance)"
    assert MEASURED in text
    assert lines[-1] == NOT_ADVICE_LINE


def test_second_command_run_makes_no_price_call(prices, settings_file):
    first = _command()
    assert len(prices.keyless_calls) == 17
    prices.keyless_calls.clear()
    assert _command() == first
    assert prices.keyless_calls == prices.paid_calls == []


@pytest.mark.parametrize("key_env", KEY_ENVS)
def test_key_only_in_the_settings_file_selects_the_paid_source(prices, settings_file, key_env):
    settings_file.write_text(f"{key_env}=test-key\n", encoding="utf-8")
    assert key_env not in os.environ
    assert _command().splitlines()[0].endswith("(prices: SHARADAR/SFP)")
    assert prices.keyless_calls == []
    assert len(prices.paid_calls) == 17


@pytest.mark.filterwarnings("ignore:tsmom")
def test_command_shows_an_older_stored_book_as_the_bot_does(prices, settings_file, monkeypatch):
    _command()
    monkeypatch.setattr(store, "_today", lambda: DAY + datetime.timedelta(days=1))
    prices.empty = set(tsmom.TSMOM_ETFS)
    text = _command()
    assert "could not be built" in text.splitlines()[0]
    assert text == _reply("trend") + "\n"


def test_command_keeps_only_the_months_first_book(settings_file, monkeypatch):
    path = store.DEFAULT_ROOT.parent / store.LEDGER_NAME
    _command()
    recorded = path.read_bytes()
    assert [json.loads(line)["date"] for line in recorded.splitlines()] == ["2026-03-10"]
    monkeypatch.setattr(store, "_today", lambda: DAY + datetime.timedelta(days=1))
    assert _command().startswith("Trend book of 2026-03-11 ")
    assert path.read_bytes() == recorded


# Run in its own process: pytest's log handlers hide what a real run prints to stderr.
NO_BOOK_SCRIPT = """
import sys
from pathlib import Path

import pandas as pd

from ai_sema import market_data, trend_book_store
from ai_sema.__main__ import main
from telegram_bot import config

config.load_dotenv = lambda: False
market_data._download_history = lambda ticker, period: pd.DataFrame()
trend_book_store.DEFAULT_ROOT = Path(sys.argv[1])
main(["trend-book"])
"""


def test_no_book_prints_one_reason_and_exits_non_zero(settings_file):
    result = subprocess.run(
        [sys.executable, "-c", NO_BOOK_SCRIPT, str(store.DEFAULT_ROOT)],
        cwd=Path(__file__).resolve().parent.parent,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert result.stderr == "trend-book: no trend book could be built and none is stored\n"
    assert _files() == []
