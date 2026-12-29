"""Both user-facing surfaces route the owner-value status through the contract renderers."""
import json

from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.owner_value_contract import format_owner_value_status
from telegram_bot.formatting import format_status


def _ledger(tmp_path):
    p = tmp_path / "ledger.jsonl"
    rows = [{"kind": "equity", "date": "2026-07-01", "equity": 100000.0, "cash": 100000.0}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return p


def _cli_output(tmp_path):
    result = CliRunner().invoke(
        cli, ["daily-summary"], env={"AI_SEMA_LEDGER_PATH": str(_ledger(tmp_path))}
    )
    assert result.exit_code == 0, result.output
    return result.output


def test_bot_surface_emits_contract_status_block():
    assert format_owner_value_status() in format_status()


def test_report_surface_emits_contract_status_block(tmp_path):
    assert format_owner_value_status() in _cli_output(tmp_path)


def test_both_surfaces_render_identical_contract_strings(tmp_path):
    block = format_owner_value_status()
    assert block in format_status()
    assert block in _cli_output(tmp_path)
