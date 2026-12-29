"""The trend-record command, driven through the CLI and the bot on synthetic prices.

Convention: a month runs from the first close AFTER its entry date to the first close AFTER the
next entry date. Cost is 0.0005 x turnover against the previous recorded book, the first book
bought from cash. Totals compound over the priced months.
"""
import asyncio
import datetime
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import market_data, snapshot_store, trend_book_store, tsmom, universe
from ai_sema.advice_line import NOT_ADVICE_LINE
from ai_sema.cli import cli
from ai_sema.experiment_registry import ExperimentRegistry
from telegram_bot import bot

PAID = tsmom.BOOK_PRICE_SOURCE
FREE = tsmom.KEYLESS_PRICE_SOURCE
TODAY = datetime.date(2026, 5, 20)
BOOKS = [
    ("2026-03-10", {"SPY": 0.5, "TLT": -0.4, "EEM": 0.0}),
    ("2026-04-08", {"SPY": 0.2, "GLD": 0.3}),
    ("2026-05-06", {"SPY": 1.0}),
]
# The closes on the entry days themselves (03-10, 04-08, 05-06) are decoys.
DATES = ["2026-03-10", "2026-03-11", "2026-04-08", "2026-04-09", "2026-05-06", "2026-05-07"]
CLOSES = {
    "SPY": [70, 100, 80, 110, 90, 99],
    "TLT": [70, 100, 80, 95, 90, 90],
    "GLD": [150, 190, 170, 200, 180, 220],
    "DBMF": [40, 50, 45, 51, 47, 48.45],
}
# Written out from the code before the book-only form was added; never regenerate it.
PRINTED_TEXT = """\
Trend book live forward record (not a backtest)
start date: 2026-03-10
months priced: 1
book return is after 0.05% cost on turnover; the first book is bought from cash
both columns use closes adjusted for distributions, from the first close after each entry

month    from        to                book        DBMF  source
2026-03  not priced: missing price for DBMF from SHARADAR/SFP (2026-03-11 to 2026-04-09)
2026-04  2026-04-09  2026-05-07     +0.950%     -5.000%  SHARADAR/SFP
total                               +0.950%     -5.000%  compounded over the priced months

2026-05: still open, left out of the rows, the count and the total
"""


@pytest.fixture
def env(monkeypatch):
    """Fake clock, ledger path and both provider boundaries; every price request is recorded."""
    for name in (
        universe.PRIMARY_API_KEY_ENV,
        universe.FALLBACK_API_KEY_ENV,
        "AI_SEMA_SNAPSHOT_PIN",
    ):
        monkeypatch.delenv(name, raising=False)
    state = SimpleNamespace(
        ledger=trend_book_store.DEFAULT_ROOT.parent / trend_book_store.LEDGER_NAME,
        today=TODAY,
        closes={ticker: dict(zip(DATES, values)) for ticker, values in CLOSES.items()},
        calls=[],
        paid_down=False,
    )

    def fetch_table(table, /, *, ticker, date):
        state.calls.append((table, ticker))
        if state.paid_down:
            raise RuntimeError("vendor down")
        rows = [(d, c) for d, c in state.closes[ticker].items() if date["gte"] <= d <= date["lte"]]
        return pd.DataFrame(rows, columns=["date", "closeadj"])

    def download_history(ticker, period):
        state.calls.append((FREE, ticker))
        first = (state.today - datetime.timedelta(days=int(period.removesuffix("d")) - 1)).isoformat()
        rows = {d: c for d, c in state.closes[ticker].items() if first <= d <= state.today.isoformat()}
        index = pd.DatetimeIndex(list(rows)).tz_localize("America/New_York")
        return pd.DataFrame({"Close": list(rows.values())}, index=index)

    monkeypatch.setattr(trend_book_store, "_today", lambda: state.today)
    monkeypatch.setattr(universe, "_fetch_table", fetch_table)
    monkeypatch.setattr(market_data, "_download_history", download_history)
    return state


def _write(env, books, sources):
    lines = [
        json.dumps({"date": date, "source": source, "weights": weights}) + "\n"
        for (date, weights), source in zip(books, sources, strict=True)
    ]
    env.ledger.write_text("".join(lines), encoding="utf-8")


def _run(exit_code=0):
    result = CliRunner().invoke(cli, ["trend-record"])
    assert result.exit_code == exit_code, result.output
    return result.output


def _row(output, label):
    """The words of the one table row that starts with label."""
    (row,) = [line.split() for line in output.splitlines() if line.startswith(f"{label} ")]
    return row


@pytest.mark.parametrize("source", [PAID, FREE])
def test_hand_computed_report(env, source):
    _write(env, BOOKS, [source] * 3)
    output = _run()
    assert "live forward record" in output
    assert "start date: 2026-03-10" in output
    assert "months priced: 2" in output
    assert _row(output, "2026-03")[1:5] == ["2026-03-11", "2026-04-09", "+6.955%", "+2.000%"]
    assert _row(output, "2026-04")[1:5] == ["2026-04-09", "2026-05-07", "+0.950%", "-5.000%"]
    assert _row(output, "total")[1:3] == ["+7.971%", "-3.100%"]
    assert "2026-05: still open" in output
    assert {called for called, _ in env.calls} == {source}
    assert "EEM" not in {ticker for _, ticker in env.calls}


def test_cost_is_charged_to_the_book_only(env, monkeypatch):
    _write(env, BOOKS, [PAID] * 3)
    assert _row(_run(), "2026-03")[3:5] == ["+6.955%", "+2.000%"]
    monkeypatch.setattr(tsmom, "DEFAULT_COST", 0.0)
    assert _row(_run(), "2026-03")[3:5] == ["+7.000%", "+2.000%"]


@pytest.mark.parametrize("key", [None, "synthetic-key"])
def test_each_month_uses_its_recorded_source(env, monkeypatch, key):
    if key:
        monkeypatch.setenv(universe.PRIMARY_API_KEY_ENV, key)
    _write(env, BOOKS, [FREE, PAID, FREE])
    assert "months priced: 2" in _run()
    assert sorted(env.calls) == sorted(
        [(FREE, "SPY"), (FREE, "TLT"), (FREE, "DBMF"), (PAID, "SPY"), (PAID, "GLD"), (PAID, "DBMF")]
    )


def test_printed_record_text_is_unchanged(env):
    del env.closes["DBMF"]["2026-03-11"]
    _write(env, BOOKS, [PAID] * 3)
    assert _run() == PRINTED_TEXT


@pytest.mark.parametrize("exists", [False, True])
def test_absent_or_empty_ledger_has_no_record_yet(env, exists):
    if exists:
        env.ledger.write_bytes(b"")
    assert "no record yet" in _run()
    assert env.calls == []


def test_single_entry_is_a_started_record(env):
    _write(env, BOOKS[:1], [PAID])
    output = _run()
    assert "start date: 2026-03-10" in output
    assert "months priced: 0" in output
    assert "no record yet" not in output
    assert env.calls == []


def test_month_without_its_end_close_yet_is_still_open(env):
    env.today = datetime.date(2026, 5, 7)
    _write(env, BOOKS, [PAID] * 3)
    output = _run()
    assert "months priced: 1" in output
    assert "2026-04: still open" in output
    assert "not priced" not in output


@pytest.mark.parametrize("ticker", ["TLT", "DBMF"])
def test_missing_price_leaves_the_month_out(env, ticker):
    del env.closes[ticker]["2026-03-11"]
    _write(env, BOOKS, [PAID] * 3)
    output = _run()
    assert f"2026-03  not priced: missing price for {ticker} from {PAID}" in output
    assert "0.000%" not in output
    assert "months priced: 1" in output
    assert _row(output, "total")[1:3] == ["+0.950%", "-5.000%"]


def test_failed_paid_fetch_never_falls_back(env):
    env.paid_down = True
    _write(env, BOOKS, [PAID] * 3)
    output = _run()
    assert output.count("not priced") == 2
    assert "months priced: 0" in output
    assert {called for called, _ in env.calls} == {PAID}


def test_skipped_month_is_named_and_the_row_runs_on(env):
    _write(env, [BOOKS[0], BOOKS[2]], [PAID] * 2)
    output = _run()
    assert "2026-04: no book recorded; the 2026-03 row runs on" in output
    assert _row(output, "2026-03")[1:3] == ["2026-03-11", "2026-05-07"]


def test_report_writes_nothing(env, monkeypatch, tmp_path):
    def refuse(self, data):
        raise AssertionError("the report must not write to the experiment registry")

    monkeypatch.setattr(ExperimentRegistry, "append", refuse)
    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", tmp_path / "snapshots")
    _write(env, BOOKS, [FREE, PAID, FREE])

    def files():
        return {p: p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}

    before = files()
    assert env.ledger in before
    assert "months priced: 2" in _run()
    assert files() == before


def test_partial_ledger_is_refused_and_left_alone(env):
    _write(env, BOOKS, [PAID] * 3)
    damaged = env.ledger.read_bytes().removesuffix(b"\n")
    env.ledger.write_bytes(damaged)
    assert "partial" in _run(exit_code=2)
    assert env.ledger.read_bytes() == damaged
    assert env.calls == []


def _reply(text="trend-record", handler=None):
    """The bot's whole reply to one message from the allowed chat."""
    update = MagicMock()
    update.effective_chat.id = 123
    update.message.text = text
    update.message.reply_text = AsyncMock()
    asyncio.run((handler or bot.make_message_handler(123))(update, MagicMock()))
    return "\n".join(call.args[0] for call in update.message.reply_text.call_args_list)


def test_bot_reply_is_the_printed_report_and_the_fixed_line(env):
    _write(env, BOOKS, [PAID] * 3)
    printed = _run()
    assert "months priced: 2" in printed
    assert _reply() == printed + NOT_ADVICE_LINE


def test_bot_reply_for_an_empty_ledger_says_no_record_yet(env):
    assert "no record yet" in _reply()
    assert env.calls == []


def test_bot_reply_for_a_damaged_ledger_is_a_plain_reason(env):
    env.ledger.write_bytes(b"{not json}\n")
    reply = _reply()
    assert reply == bot.TREND_RECORD_UNREADABLE
    assert "Traceback" not in reply
    assert env.ledger.read_bytes() == b"{not json}\n"
    assert env.calls == []


@pytest.mark.parametrize("first", ["trend", "trend-record"])
def test_bot_request_inside_the_cooldown_fetches_no_prices(env, monkeypatch, first):
    monkeypatch.setattr(tsmom, "todays_book", lambda **kwargs: {"SPY": 0.5})
    _write(env, BOOKS, [PAID] * 3)
    handler = bot.make_message_handler(123, bot.RateLimiter(100.0, clock=lambda: 0.0))
    _reply(first, handler)
    before = list(env.calls)
    assert _reply(handler=handler) == "⏳ One moment — still processing your last request."
    assert env.calls == before
