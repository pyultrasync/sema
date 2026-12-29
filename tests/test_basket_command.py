"""Hermetic tests for ai_sema.basket_command: render the stored artifact and track it once."""

import asyncio
import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest

from ai_sema import basket_artifact, basket_command, tracker
from ai_sema import stock_momentum_basket as smb
from ai_sema.owner_value_contract import result_line
from telegram_bot.bot import make_message_handler

GATED = [
    {"ticker": "AAA", "sector": "Technology", "weight": 0.25},
    {"ticker": "BBB", "sector": "Healthcare", "weight": 0.25},
    {"ticker": "CCC", "sector": "Energy", "weight": 0.2},
]
BASELINE = [
    {"ticker": "DDD", "sector": "Technology", "weight": 0.2},
    {"ticker": "EEE", "sector": "Healthcare", "weight": 0.2},
    {"ticker": "FFF", "sector": "Energy", "weight": 0.2},
    {"ticker": "GGG", "sector": "Utilities", "weight": 0.2},
    {"ticker": "HHH", "sector": "Financials", "weight": 0.2},
]
BENCHMARK_LINES = [
    f"equal-weight benchmark compounded return 0.123456 over 24 months ({smb.LABEL})",
    f"excess vs equal weight 0.012345 ({smb.LABEL})",
]


@pytest.fixture(autouse=True)
def _ledger(tmp_path, monkeypatch):
    monkeypatch.setenv(tracker.LEDGER_ENV, str(tmp_path / "baskets.jsonl"))


def _artifact(date, *, gated_holdings, baseline_holdings, complete=True, state="open"):
    """A dict with the keys basket_artifact.build_artifact emits."""
    return {
        "format_version": basket_artifact.FORMAT_VERSION,
        "date": date.isoformat(),
        "snapshot_month": "2026-09",
        "panel_snapshot": "return-panel__2026-09-30",
        "label": smb.LABEL,
        "regime": {"state": state, "rule": "SPY vs its 12-month mean"},
        "gated": {
            "top_n": 10,
            "holdings": gated_holdings,
            "cash": 1.0 - sum(h["weight"] for h in gated_holdings),
        },
        "baseline": {
            "min_names": smb.MIN_BASELINE_NAMES,
            "holdings": baseline_holdings,
            "cash": 1.0 - sum(h["weight"] for h in baseline_holdings),
            "complete": complete,
            "reason": None if complete else "only 0 eligible names; at least 5 required",
        },
        "excluded": [],
        "experiment": {
            "status": "recorded",
            "label": smb.LABEL,
            "record_id": "rec-001",
            "verdict": "inconclusive",
            "data_snapshot_id": "snap-001",
            "metrics": {
                "net_return": 0.0456,
                "excess_vs_equal_weight": 0.012345,
                "excess_vs_sp500-proxy": 0.0101,
                "excess_vs_nasdaq100-proxy": -0.0202,
            },
        },
        "benchmark_lines": list(BENCHMARK_LINES),
    }


def _write(tmp_path, artifact):
    return basket_artifact.write_artifact(artifact, tmp_path / "artifacts" / "stock-basket.json")


def test_render_shows_label_names_weights_figures_and_risk(tmp_path):
    today = datetime.date(2026, 10, 14)
    path = _write(tmp_path, _artifact(today, gated_holdings=GATED, baseline_holdings=BASELINE))
    text = basket_command.reply(path=path, today=today)
    assert "EXPERIMENTAL" in text
    for h in GATED:
        assert h["ticker"] in text
        assert f"{h['weight'] * 100:.2f}%" in text
    assert "basket net return" in text
    for line in BENCHMARK_LINES:
        assert line in text
    assert "excess vs sp500-proxy" in text
    assert basket_command.RISK_LINE in text
    assert "Regime warning" not in text


def test_gate_holding_cash_shows_baseline_with_warning(tmp_path):
    today = datetime.date(2026, 10, 14)
    artifact = _artifact(today, gated_holdings=[], baseline_holdings=BASELINE, state="closed")
    text = basket_command.reply(path=_write(tmp_path, artifact), today=today)
    assert "Regime warning" in text
    for h in BASELINE:
        assert h["ticker"] in text


def test_render_records_one_tracker_entry(tmp_path):
    today = datetime.date(2026, 10, 14)
    path = _write(tmp_path, _artifact(today, gated_holdings=GATED, baseline_holdings=BASELINE))
    basket_command.reply(path=path, today=today)
    basket_command.reply(path=path, today=today)
    entries = tracker.list_baskets()
    assert len(entries) == 1
    entry = entries[0]
    assert entry["kind"] == basket_command.TRACK_KIND
    assert entry["entry_date"] == today.isoformat()
    assert set(entry["alloc"]) == {h["ticker"] for h in GATED}
    assert sum(entry["alloc"].values()) == pytest.approx(
        basket_command.NOTIONAL_BUDGET * sum(h["weight"] for h in GATED)
    )


def test_stale_artifact_shows_stale_message_and_records_nothing(tmp_path):
    today = datetime.date(2026, 10, 14)
    dated = today - datetime.timedelta(days=basket_command.MAX_AGE_DAYS + 1)
    path = _write(tmp_path, _artifact(dated, gated_holdings=GATED, baseline_holdings=BASELINE))
    text = basket_command.reply(path=path, today=today)
    assert text.startswith(basket_command.STALE_PREFIX)
    for h in GATED + BASELINE:
        assert h["ticker"] not in text
    assert tracker.list_baskets() == []


def test_missing_artifact_shows_stale_message_and_records_nothing(tmp_path):
    text = basket_command.reply(path=tmp_path / "missing.json", today=datetime.date(2026, 10, 14))
    assert text.startswith(basket_command.STALE_PREFIX)
    assert tracker.list_baskets() == []


def test_bot_command_dispatches_to_basket_command(tmp_path, monkeypatch):
    artifact = _artifact(datetime.date.today(), gated_holdings=GATED, baseline_holdings=BASELINE)
    monkeypatch.setattr(basket_artifact, "DEFAULT_PATH", _write(tmp_path, artifact))
    handler = make_message_handler(allowed_chat_id=123)
    update = MagicMock()
    update.effective_chat.id = 123
    update.message.text = "stock-basket"
    update.message.reply_text = AsyncMock()
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert "EXPERIMENTAL" in reply
    assert GATED[0]["ticker"] in reply
    assert len(tracker.list_baskets()) == 1


def _assert_plain(text, path):
    assert str(path) not in text
    assert "python" not in text
    assert "ai_sema" not in text
    for h in GATED + BASELINE:
        assert h["ticker"] not in text
    assert basket_command.RISK_LINE not in text
    assert tracker.list_baskets() == []


def test_missing_artifact_reply_is_plain_english(tmp_path):
    path = tmp_path / "missing.json"
    text = basket_command.reply(path=path, today=datetime.date(2026, 10, 14))
    assert text == f"{basket_command.STALE_PREFIX}\n{result_line(smb.HYPOTHESIS)}"
    _assert_plain(text, path)


def test_out_of_date_reply_names_prepared_date(tmp_path):
    dated = datetime.date(2026, 10, 10)
    path = _write(tmp_path, _artifact(dated, gated_holdings=GATED, baseline_holdings=BASELINE))
    text = basket_command.reply(path=path, today=datetime.date(2026, 10, 14))
    assert text == (
        f"{basket_command.STALE_PREFIX} The last basket was prepared on 2026-10-10.\n"
        f"{result_line(smb.HYPOTHESIS)}"
    )
    _assert_plain(text, path)


@pytest.mark.parametrize("bad_date", [None, "not-a-date", 20261010, "__absent__"])
def test_undated_artifact_reply_says_only_none_available(tmp_path, bad_date):
    artifact = _artifact(datetime.date(2026, 10, 10), gated_holdings=GATED, baseline_holdings=BASELINE)
    if bad_date == "__absent__":
        del artifact["date"]
    else:
        artifact["date"] = bad_date
    path = _write(tmp_path, artifact)
    text = basket_command.reply(path=path, today=datetime.date(2026, 10, 14))
    assert text == f"{basket_command.STALE_PREFIX}\n{result_line(smb.HYPOTHESIS)}"
    _assert_plain(text, path)


@pytest.mark.parametrize("raw", [b"{not json", b"\xff\xfe\x00", b"[1, 2]"])
def test_corrupt_artifact_reply_is_plain(tmp_path, raw):
    path = tmp_path / "artifacts" / "stock-basket.json"
    path.parent.mkdir()
    path.write_bytes(raw)
    text = basket_command.reply(path=path, today=datetime.date(2026, 10, 14))
    assert text == f"{basket_command.STALE_PREFIX}\n{result_line(smb.HYPOTHESIS)}"
    _assert_plain(text, path)


def test_bot_reply_for_missing_artifact_is_plain(tmp_path, monkeypatch):
    monkeypatch.setattr(basket_artifact, "DEFAULT_PATH", tmp_path / "missing.json")
    handler = make_message_handler(allowed_chat_id=123)
    update = MagicMock()
    update.effective_chat.id = 123
    update.message.text = "stock-basket"
    update.message.reply_text = AsyncMock()
    asyncio.run(handler(update, MagicMock()))
    reply = update.message.reply_text.await_args.args[0]
    assert reply == f"{basket_command.STALE_PREFIX}\n{result_line(smb.HYPOTHESIS)}"
    assert "python" not in reply and "ai_sema" not in reply and str(tmp_path) not in reply
    assert tracker.list_baskets() == []
