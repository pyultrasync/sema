"""The stock basket's no-result line is shown in every place, from one contract entry."""

import datetime
import os
from pathlib import Path
from unittest.mock import patch

import pytest

from ai_sema import basket_artifact, basket_command
from ai_sema import owner_value_contract as ovc
from ai_sema import stock_momentum_basket as smb
from telegram_bot.bot import split_message
from telegram_bot.formatting import format_status
from tests.test_basket_command import BASELINE, GATED, _artifact

ROOT = Path(__file__).resolve().parent.parent
BASKET = "stock-momentum-basket"
LINE = "experiment: no result is published"
TODAY = datetime.date(2026, 12, 14)
BOT_PLACES = ("status reply", "stock-basket reply", "stock-basket reply without a current basket")
PLACES = ("guide contract table", *BOT_PLACES)


def _text(place, tmp_path):
    if place == "guide contract table":
        return (ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")
    if place == "status reply":
        return format_status()
    path = tmp_path / "stock-basket.json"
    if place == "stock-basket reply":
        artifact = _artifact(TODAY, gated_holdings=GATED, baseline_holdings=BASELINE)
        basket_artifact.write_artifact(artifact, path)
    return basket_command.reply(path=path, today=TODAY, ledger_path=str(tmp_path / "baskets.jsonl"))


def _between(text, start, end):
    """The lines after the one starting with start, up to the next one starting with end."""
    lines = text.splitlines()
    first = next(i for i, line in enumerate(lines) if line.startswith(start)) + 1
    last = next(i for i in range(first, len(lines)) if lines[i].startswith(end))
    return lines[first:last]


def _check(place, text):
    """The single check of one place: the basket's own row or line carries the no-result line."""
    if place == "guide contract table":
        rows = _between(text, "## 8. Owner-value contract", "## ")
        found = any(r.startswith(f"| {BASKET} |") and f"| {LINE} |" in r for r in rows)
    elif place == "status reply":
        found = f"{ovc.EXPERIMENTAL}: {BASKET} — {LINE}" in text.splitlines()
    else:
        found = LINE in text.splitlines()
    assert found, f"{place}: no-result line missing"


def test_contract_carries_the_no_result_note():
    entry = next(e for e in ovc.owner_value_contract() if e["name"] == BASKET)
    assert entry["result_note"] == ovc.NO_RESULT_NOTE == LINE
    assert smb.HYPOTHESIS == BASKET
    assert ovc.result_line(BASKET) == LINE


@pytest.mark.parametrize("place", PLACES)
def test_place_shows_the_line(place, tmp_path):
    _check(place, _text(place, tmp_path))


@pytest.mark.parametrize("place", PLACES)
def test_planted_omission_is_reported(place, tmp_path):
    text = _text(place, tmp_path)
    planted = text.replace(LINE, "")
    assert planted != text
    with pytest.raises(AssertionError, match=f"{place}: no-result line missing"):
        _check(place, planted)


@pytest.mark.parametrize("place", BOT_PLACES)
def test_bot_reply_follows_the_contract_record(place, tmp_path, monkeypatch):
    entries = ovc.owner_value_contract()
    next(e for e in entries if e["name"] == BASKET)["result_note"] = "planted note"
    monkeypatch.setattr(ovc, "owner_value_contract", lambda: entries)
    text = _text(place, tmp_path)
    assert LINE not in text
    assert "planted note" in text


@pytest.mark.parametrize("place", BOT_PLACES)
def test_bot_reply_shows_the_line_with_no_setting_in_one_message(place, tmp_path):
    with patch.dict(os.environ, {}, clear=True):
        text = _text(place, tmp_path)
    _check(place, text)
    assert split_message(text) == [text]


def test_basket_label_is_existing_and_label_set_unchanged():
    labels = {v for k, v in vars(ovc).items() if isinstance(v, str) and k == v}
    assert labels == {"VALIDATED", "EXPERIMENTAL", "UNVALIDATED"}
    entry = next(e for e in ovc.owner_value_contract() if e["name"] == BASKET)
    assert entry["status"] in labels
    with pytest.raises(ValueError):
        ovc.render_label("FAILED")
