"""Every command in the bot's help menu is in the owner-value contract and the setup guide."""
import re
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.owner_value_contract import (
    BOOKKEEPING_COMMANDS,
    EXPERIMENTAL,
    UNVALIDATED,
    VALIDATED,
    owner_value_contract,
)
from telegram_bot.formatting import format_help

GUIDE = (Path(__file__).parent.parent / "docs" / "SETUP.md").read_text(encoding="utf-8")
BOOKKEEPING_PREFIX = "Bookkeeping commands, which carry no validation label: "


def _menu_commands(help_text):
    """Command names the help menu offers, including ones embedded in another bullet."""
    commands = set()
    for line in help_text.splitlines():
        if not line.startswith("•"):
            continue
        match = re.match(r"• ([a-z][a-z-]*)(?= )", line)
        assert match, f"help menu bullet names no command: {line!r}"
        commands.add(match.group(1))
        commands.update(re.findall(r"(?<![\w-])([a-z][a-z-]*) <", line))
    assert commands, "no commands found in the help menu"
    return commands


def _section(text, heading):
    """Lines from the exact heading line up to the next '## ' heading."""
    lines = text.splitlines()
    start = lines.index(heading)
    end = start + 1
    while end < len(lines) and not lines[end].startswith("## "):
        end += 1
    return lines[start:end]


def _rows(text, heading):
    """Stripped cells of the body rows of the section's table."""
    table = [line for line in _section(text, heading) if line.startswith("|")]
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in table[2:]]
    assert rows, f"no table rows under {heading!r}"
    return rows


def _commands(cell):
    """First word of each backticked span."""
    return tuple(span.split()[0] for span in re.findall(r"`([^`]+)`", cell))


def _table_commands(guide):
    return {c for row in _rows(guide, "## 5. Bot commands") for c in _commands(row[0])}


def _contract_commands(entries):
    return {c for entry in entries for c in entry["commands"]} | set(BOOKKEEPING_COMMANDS)


def _check(help_text, entries, guide):
    menu = _menu_commands(help_text)
    problems = [
        f"{c} missing from the owner-value contract"
        for c in sorted(menu - _contract_commands(entries))
    ] + [
        f"{c} missing from the guide's command table"
        for c in sorted(menu - _table_commands(guide))
    ]
    assert not problems, "; ".join(problems)


def _failure(help_text, entries, guide):
    """First line of the message _check fails with (pytest may append lines)."""
    with pytest.raises(AssertionError) as excinfo:
        _check(help_text, entries, guide)
    return str(excinfo.value).splitlines()[0]


def test_every_menu_command_is_in_both_documents():
    _check(format_help(), owner_value_contract(), GUIDE)


def test_planted_omissions_are_reported_by_name():
    help_text = format_help() + "\n• planted <id> — a new command\n"
    entries = owner_value_contract()
    with_entry = entries + [
        {"name": "planted", "status": UNVALIDATED, "commands": ("planted",)}
    ]
    with_row = GUIDE.replace("| `track` |", "| `planted <id>` | A new command |\n| `track` |", 1)

    _check(help_text, with_entry, with_row)
    assert _failure(help_text, entries, with_row) == "planted missing from the owner-value contract"
    assert _failure(help_text, with_entry, GUIDE) == "planted missing from the guide's command table"


def test_track_is_not_hidden_by_untrack():
    assert GUIDE.count("| `track` |") == 1
    guide = GUIDE.replace("| `track` |", "| `untrack` |")
    message = _failure(format_help(), owner_value_contract(), guide)
    assert message == "track missing from the guide's command table"


def test_menu_extraction_reads_embedded_commands_and_refuses_an_empty_menu():
    assert _menu_commands("• track — P&L; untrack <id> removes one") == {"track", "untrack"}
    with pytest.raises(AssertionError, match="no commands found in the help menu"):
        _menu_commands("a menu with no bullets")
    with pytest.raises(AssertionError, match="help menu bullet names no command"):
        _menu_commands("• <id>")


def test_guide_contract_section_matches_the_contract():
    heading = "## 8. Owner-value contract: what the labels mean"
    documented = {row[0]: (row[1], _commands(row[2])) for row in _rows(GUIDE, heading)}
    assert documented == {e["name"]: (e["status"], e["commands"]) for e in owner_value_contract()}

    lines = [line for line in GUIDE.splitlines() if line.startswith(BOOKKEEPING_PREFIX)]
    assert len(lines) == 1
    assert _commands(lines[0]) == BOOKKEEPING_COMMANDS


def test_canada_baskets_are_unvalidated_and_bookkeeping_has_no_label():
    entries = owner_value_contract()
    for command in ("basket-canada", "basket-fast-canada"):
        assert [e["status"] for e in entries if command in e["commands"]] == [UNVALIDATED]

    assert BOOKKEEPING_COMMANDS == ("track", "untrack", "status", "help")
    labelled = {e["name"] for e in entries} | {c for e in entries for c in e["commands"]}
    assert labelled.isdisjoint(BOOKKEEPING_COMMANDS)
    assert {e["status"] for e in entries} == {VALIDATED, EXPERIMENTAL, UNVALIDATED}


def test_contract_command_prints_commands_and_bookkeeping_line():
    result = CliRunner().invoke(cli, ["contract"])
    assert result.exit_code == 0
    lines = result.output.splitlines()
    assert lines[lines.index("basket-canada [UNVALIDATED]") + 1] == "  commands: basket-canada"
    assert lines[-1] == (
        "bookkeeping commands (no validation label): track, untrack, status, help"
    )
