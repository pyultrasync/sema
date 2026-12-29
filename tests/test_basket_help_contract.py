"""The stock basket is listed in help and the contract as EXPERIMENTAL, never the edge."""

from ai_sema import basket_command
from ai_sema.composite import owner_value_contract
from ai_sema.owner_value_contract import EXPERIMENTAL, VALIDATED
from ai_sema.tsmom import VALIDATED_STATS
from telegram_bot.formatting import format_help
from tests import test_acceptance_owner_value as battery

BASKET_ENTRY = "stock-momentum-basket"


def test_help_lists_stock_basket_as_experimental():
    lines = [
        line
        for line in format_help().splitlines()
        if line.startswith(f"• {basket_command.COMMAND} ")
    ]
    assert len(lines) == 1
    assert "EXPERIMENTAL" in lines[0]


def test_contract_has_experimental_basket_entry():
    entries = [e for e in owner_value_contract() if e["name"] == BASKET_ENTRY]
    assert len(entries) == 1
    assert entries[0]["status"] == EXPERIMENTAL
    assert "stats" not in entries[0]


def test_acceptance_battery_runs_explicitly_and_basket_is_not_the_edge():
    battery.test_exactly_one_edge_is_validated()
    battery.test_every_other_signal_is_experimental_or_unvalidated()
    battery.test_each_model_reports_out_of_sample_skill()

    validated = [e for e in owner_value_contract() if e["status"] == VALIDATED]
    assert len(validated) == 1
    assert validated[0]["stats"] == VALIDATED_STATS
    assert validated[0]["name"] != BASKET_ENTRY
