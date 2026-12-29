"""The trend-send command, driven through the CLI with a fake clock, prices and Telegram.

The fake Telegram client sits behind the real notifier, and any real connection raises.
"""
import asyncio
import datetime
import json
import math
import socket
import zlib
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pandas as pd
import pytest
import telegram
from click.testing import CliRunner

from ai_sema import ledger, trend_book_record, trend_book_store, tsmom, universe
from ai_sema.advice_line import NOT_ADVICE_LINE
from ai_sema.cli import cli
from telegram_bot import config, formatting, monthly_trend

TOKEN = "synthetic-bot-token"
CHAT_ID = 123


def _close(ticker, day):
    """A positive, varying close that depends only on the ticker and the day."""
    phase = zlib.crc32(ticker.encode()) % 100
    n = day.toordinal()
    return 100 + 20 * math.sin(n / 90 + phase) + 3 * math.sin(n / 7 + phase)


@pytest.fixture
def env(monkeypatch):
    state_dir = trend_book_store.DEFAULT_ROOT.parent
    state = SimpleNamespace(
        today=datetime.date(2026, 3, 10),
        prices_down=False,
        send_down=False,
        attempts=[],
        delivered=[],
        ledger=state_dir / trend_book_store.LEDGER_NAME,
        sent=state_dir / monthly_trend.SENT_DIR_NAME,
    )

    def refuse_connection(*args, **kwargs):
        raise AssertionError("a test tried to open a network connection")

    def fetch_table(table, /, *, ticker, date):
        if state.prices_down:
            raise RuntimeError("vendor down")
        days = pd.bdate_range(date["gte"], date["lte"])
        rows = [(day.date().isoformat(), _close(ticker, day)) for day in days]
        return pd.DataFrame(rows, columns=["date", "closeadj"])

    class FakeBot:
        def __init__(self, token):
            self.token = token

        async def send_message(self, *, chat_id, text):
            state.attempts.append((chat_id, text))
            await asyncio.sleep(0.05)
            if state.send_down:
                raise RuntimeError(f"cannot reach https://api.telegram.org/bot{self.token}/sendMessage")
            state.delivered.append((chat_id, text))

    monkeypatch.setattr(socket.socket, "connect", refuse_connection)
    monkeypatch.setattr(config, "load_dotenv", lambda *args, **kwargs: False)
    monkeypatch.setenv("BOT_TOKEN", TOKEN)
    monkeypatch.setenv("ALLOWED_CHAT_ID", str(CHAT_ID))
    monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, "synthetic-key")
    monkeypatch.setattr(trend_book_store, "_today", lambda: state.today)
    monkeypatch.setattr(universe, "_fetch_table", fetch_table)
    monkeypatch.setattr(telegram, "Bot", FakeBot)
    return state


def _run(exit_code=0):
    result = CliRunner().invoke(cli, ["trend-send"])
    assert result.exit_code == exit_code, result.output
    assert TOKEN not in result.output
    return result.output


def _entries(env):
    if not env.ledger.exists():
        return []
    return [json.loads(line) for line in env.ledger.read_text(encoding="utf-8").splitlines()]


def _markers(env):
    return sorted(path.name for path in env.sent.glob("*.json"))


def test_one_message_and_one_entry_per_month(env):
    for day in (10, 10, 11, 31):
        env.today = datetime.date(2026, 3, day)
        _run()
    assert len(env.delivered) == 1
    assert [e["date"] for e in _entries(env)] == ["2026-03-10"]
    assert _markers(env) == ["2026-03.json"]

    env.today = datetime.date(2026, 4, 1)
    _run()
    _run()
    assert len(env.delivered) == 2
    assert [e["date"] for e in _entries(env)] == ["2026-03-10", "2026-04-01"]
    assert _markers(env) == ["2026-03.json", "2026-04.json"]
    assert [chat_id for chat_id, _ in env.attempts] == [CHAT_ID, CHAT_ID]


def test_message_holds_book_label_record_and_fixed_line(env):
    for month in (3, 4, 5):
        env.today = datetime.date(2026, month, 11)
        _run()
    assert len(env.delivered) == 3
    text = env.delivered[-1][1]
    lines = text.splitlines()
    assert "Trend book of 2026-05-11" in text

    entry = _entries(env)[-1]
    assert entry["date"] == "2026-05-11"
    book_lines = formatting.format_tsmom_book(entry["weights"], entry["source"]).splitlines()
    assert any(line.startswith("Figures: no performance figure") for line in book_lines)
    assert [line for line in book_lines if line not in lines] == []

    report = trend_book_record.report_lines(env.ledger, env.today)
    assert "months priced: 1" in report
    assert [line for line in report if line not in lines] == []

    assert text.count(NOT_ADVICE_LINE) == 1
    assert lines[-1] == NOT_ADVICE_LINE


def test_failed_send_is_retried_with_the_recorded_book(env):
    env.send_down = True
    _run(exit_code=2)
    assert len(env.attempts) == 1
    assert len(_entries(env)) == 1
    assert _markers(env) == []
    recorded = env.ledger.read_bytes()

    env.today = datetime.date(2026, 3, 12)
    env.prices_down = True
    env.send_down = False
    _run()
    _run()
    assert len(env.attempts) == 2
    assert len(env.delivered) == 1
    assert "Trend book of 2026-03-10" in env.delivered[0][1]
    assert env.ledger.read_bytes() == recorded
    assert _markers(env) == ["2026-03.json"]


@pytest.mark.parametrize("value", [None, "", " "])
@pytest.mark.parametrize("name", ["BOT_TOKEN", "ALLOWED_CHAT_ID"])
def test_missing_setting_is_named_and_nothing_happens(env, monkeypatch, name, value):
    if value is None:
        monkeypatch.delenv(name)
    else:
        monkeypatch.setenv(name, value)
    assert name in _run(exit_code=2)
    assert env.attempts == []
    assert _entries(env) == []
    assert _markers(env) == []


def test_more_than_one_chat_id_is_refused(env, monkeypatch):
    monkeypatch.setenv("ALLOWED_CHAT_ID", "123,456")
    _run(exit_code=2)
    assert env.attempts == []


@pytest.mark.filterwarnings("ignore:tsmom")
@pytest.mark.parametrize("earlier_run", [False, True])
def test_no_prices_sends_nothing_until_they_return(env, earlier_run):
    if earlier_run:
        env.today = datetime.date(2026, 2, 10)
        _run()
        env.today = datetime.date(2026, 3, 10)
    entries, attempts, markers = _entries(env), list(env.attempts), _markers(env)
    assert len(entries) == len(attempts) == len(markers) == int(earlier_run)

    env.prices_down = True
    assert "nothing sent" in _run(exit_code=2)
    assert _entries(env) == entries
    assert env.attempts == attempts
    assert _markers(env) == markers

    env.prices_down = False
    _run()
    assert len(env.delivered) == len(attempts) + 1
    assert [e["date"] for e in _entries(env)] == [e["date"] for e in entries] + ["2026-03-10"]


def test_damaged_ledger_is_refused_and_left_alone(env):
    damaged = b'{"date"'
    env.ledger.write_bytes(damaged)
    _run(exit_code=2)
    assert env.ledger.read_bytes() == damaged
    assert env.attempts == []


def test_unwritable_marker_is_reported_after_the_send(env, monkeypatch):
    original = ledger.append_records

    def append_records(records, path=None):
        if path is not None and monthly_trend.SENT_DIR_NAME in str(path):
            raise OSError("disk full")
        return original(records, path=path)

    monkeypatch.setattr(ledger, "append_records", append_records)
    assert "could not be marked" in _run(exit_code=2)
    assert len(env.delivered) == 1


def test_two_runs_at_once_send_one_message(env):
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(monthly_trend.send_month) for _ in range(2)]
        results = sorted(future.result() for future in futures)
    assert results == ["2026-03 already sent", "2026-03 sent"]
    assert len(env.attempts) == len(env.delivered) == 1
    assert len(_entries(env)) == 1


def test_long_record_is_shortened_to_one_message(env):
    weights = {etf: 0.05 for etf in tsmom.TSMOM_ETFS}
    seeded = [
        {"date": f"{year}-{month:02d}-10", "source": tsmom.BOOK_PRICE_SOURCE, "weights": weights}
        for year in range(2020, 2026)
        for month in range(1, 13)
    ]
    assert len(seeded) == 72
    env.ledger.write_text("".join(json.dumps(e) + "\n" for e in seeded), encoding="utf-8")
    _run()
    assert len(env.attempts) == len(env.delivered) == 1
    text = env.delivered[0][1]
    lines = text.splitlines()
    assert len(text.encode("utf-16-le")) // 2 <= monthly_trend.MESSAGE_LIMIT
    assert "start date: 2020-01-10" in lines
    report = trend_book_record.report_lines(env.ledger, env.today)
    (total,) = [line for line in report if line.startswith("total ")]
    assert total in lines
    assert monthly_trend.ROWS_LEFT_OUT in lines
    assert lines[-1] == NOT_ADVICE_LINE
