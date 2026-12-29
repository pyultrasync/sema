"""Every advice-shaped bot reply ends with the one fixed not-advice line, exactly once."""
import ast
import asyncio
import datetime
import socket
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_sema import (
    basket_artifact,
    basket_command,
    canada,
    predict,
    tracker,
    trend_book_store,
    tsmom,
    tsmom_fast,
)
from ai_sema.advice_line import NOT_ADVICE_LINE
from telegram_bot import bot
from tests.test_basket_command import BASELINE, GATED, _artifact

REPO = Path(bot.__file__).resolve().parent.parent

ADVICE = {
    "trend": ["trend"],
    "trend-record": ["trend-record"],
    "basket": ["basket 1000", "basket 1000 1"],
    "basket-fast": ["basket-fast 4000", "basket-fast 4000 2"],
    "basket-canada": ["basket-canada 4000", "basket-canada 4000 2"],
    "basket-fast-canada": ["basket-fast-canada 4000", "basket-fast-canada 4000 2"],
    "predict": ["predict SKILL", "predict NOSKILL"],
    "sell": ["sell 100 SPY", "sell 100 SPY 5 NONE"],
    basket_command.COMMAND: [basket_command.COMMAND],
}
NOT_ADVICE_SHAPED = {"track", "untrack", "status", "about"}


def _no_network(*args, **kwargs):
    raise AssertionError("network connection attempted")


def _rows(budget, n=None, fast=False):
    return [
        {"ticker": t, "symbol": f"{t}.TO", "amount": budget * share, "pct": share * 100.0,
         "cluster": "equity", "hold_days": 42}
        for t, share in (("AAA", 0.6), ("BBB", 0.4))
    ]


def _predict(ticker):
    row = {
        "label": "15-30d",
        "p_win": None if ticker == "NOVALUE" else 0.58,
        "auc": 0.6,
        "base_rate": 0.55,
        "has_skill": ticker == "SKILL",
    }
    return {
        "ticker": ticker, "market": "us", "rows": [row],
        "n_bars": 100 if ticker == "SHORT" else 2000,
    }


def _sell(holdings):
    return [
        {"ticker": ticker, "shares": shares, "ok": False}
        if ticker == "NONE"
        else {"ticker": ticker, "shares": shares, "ok": True, "sell_pct": 40.0,
              "shares_to_sell": round(shares * 0.4), "trend": 0.05}
        for shares, ticker in holdings
    ]


@pytest.fixture(autouse=True)
def _synthetic_backends(tmp_path, monkeypatch):
    today = datetime.date.today()
    record = trend_book_store.TrendBook(
        today, tsmom.BOOK_PRICE_SOURCE, {"SPY": 0.3, "TLT": 0.2, "GLD": -0.5}
    )
    path = tmp_path / "artifacts" / "stock-basket.json"
    basket_artifact.write_artifact(
        _artifact(today, gated_holdings=GATED, baseline_holdings=BASELINE), path
    )
    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setenv(tracker.LEDGER_ENV, str(tmp_path / "baskets.jsonl"))
    monkeypatch.setattr(trend_book_store, "current_book", lambda: record)
    monkeypatch.setattr(tsmom_fast, "fast_basket_rows", _rows)
    monkeypatch.setattr(canada, "canada_basket_rows", _rows)
    monkeypatch.setattr(predict, "predict_ticker", _predict)
    monkeypatch.setattr(tsmom, "sell_advice", _sell)
    monkeypatch.setattr(basket_artifact, "DEFAULT_PATH", path)


def _chunks(message):
    handler = bot.make_message_handler(allowed_chat_id=123)
    update = MagicMock()
    update.effective_chat.id = 123
    update.message.text = message
    update.message.reply_text = AsyncMock()
    asyncio.run(handler(update, MagicMock()))
    return [call.args[0] for call in update.message.reply_text.call_args_list]


def _check(text):
    """The single check of an advice-shaped reply."""
    *before, last = text.split("\n")
    assert text.count(NOT_ADVICE_LINE) == 1
    assert last == NOT_ADVICE_LINE
    assert "advice" not in "\n".join(before).lower()


@pytest.mark.parametrize("message", [m for messages in ADVICE.values() for m in messages])
def test_advice_reply_ends_with_the_line(message):
    _check("\n".join(_chunks(message)))


@pytest.mark.parametrize("complete", [True, False])
def test_stock_basket_baseline_ends_with_the_line(complete):
    artifact = _artifact(
        datetime.date.today(), gated_holdings=[], baseline_holdings=BASELINE,
        complete=complete, state="closed",
    )
    _check(basket_command.render_artifact(artifact))


def test_split_reply_ends_with_the_line():
    chunks = _chunks("sell " + " ".join(f"100 T{i:03d}" for i in range(200)))
    assert len(chunks) > 1
    _check("\n".join(chunks))
    assert chunks[-1].split("\n")[-1] == NOT_ADVICE_LINE


@pytest.mark.parametrize(
    "planted",
    [
        "SPY 60%",
        f"SPY 60%\n{NOT_ADVICE_LINE}\n{NOT_ADVICE_LINE}",
        f"{NOT_ADVICE_LINE}\nSPY 60%",
        f"SPY 60%. Not financial advice.\n{NOT_ADVICE_LINE}",
    ],
    ids=["missing", "twice", "not-last", "second-wording"],
)
def test_check_rejects_planted_reply(planted):
    with pytest.raises(AssertionError):
        _check(planted)


@pytest.mark.parametrize(
    "message",
    ["help", "status", "track", "untrack 9", "basket", "predict", "sell", "sell 5 NONE",
     "predict SHORT", "predict NOVALUE"],
)
def test_other_replies_do_not_carry_the_line(message):
    text = "\n".join(_chunks(message))
    assert text
    assert NOT_ADVICE_LINE not in text


def test_every_bot_command_is_classified():
    found = set()
    for node in ast.walk(ast.parse(Path(bot.__file__).read_text(encoding="utf-8"))):
        if not (isinstance(node, ast.Compare) and isinstance(node.left, ast.Name)
                and node.left.id == "cmd"):
            continue
        for comparator in node.comparators:
            for part in ast.walk(comparator):
                if isinstance(part, ast.List):
                    for element in part.elts:
                        if ast.unparse(element) == "basket_command.COMMAND":
                            found.add(basket_command.COMMAND)
                        else:
                            found.add(ast.literal_eval(element))
    assert found == set(ADVICE) | NOT_ADVICE_SHAPED


def test_line_wording_is_defined_in_one_file():
    for phrase in ("research output", "not investment advice", "nothing is traded for you"):
        assert phrase in NOT_ADVICE_LINE
    holders = [
        path.relative_to(REPO).as_posix()
        for package in ("ai_sema", "telegram_bot")
        for path in sorted((REPO / package).rglob("*.py"))
        if "not investment advice" in path.read_text(encoding="utf-8").lower()
    ]
    assert holders == ["ai_sema/advice_line.py"]
