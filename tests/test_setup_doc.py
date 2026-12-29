"""Every setting, bot command and scheduled job has a row in docs/SETUP.md."""
from pathlib import Path

import pytest

from telegram_bot.formatting import format_help
from tests.test_command_coverage import _commands, _menu_commands, _rows, _section
from tests.test_mac_jobs import module as mac_jobs

ROOT = Path(__file__).resolve().parent.parent
DOC = (ROOT / "docs" / "SETUP.md").read_text(encoding="utf-8")


def _settings(template):
    """Names assigned in an env template, commented-out assignments included."""
    names = set()
    for line in template.splitlines():
        name, sep, _ = line.lstrip("# ").partition("=")
        if sep and name.isidentifier() and name.isupper():
            names.add(name)
    return names


EXPECTED = {
    "## 2. Settings": _settings((ROOT / ".env.example").read_text(encoding="utf-8")),
    "## 5. Bot commands": _menu_commands(format_help()),
    "## 6. Scheduled jobs": {
        job["Label"] for job in mac_jobs.render_jobs(Path("/checkout"), Path("/home"))
    },
}


def _missing(doc, expected):
    """Expected names with no row in their section's table."""
    missing = []
    for heading, names in expected.items():
        assert names, f"no names read for {heading}"
        documented = {n for row in _rows(doc, heading) for n in _commands(row[0])}
        missing.extend(sorted(names - documented))
    return missing


def _row(heading, name):
    """The one table line of the section whose first cell names the item."""
    rows = [
        line
        for line in _section(DOC, heading)
        if line.startswith("|") and name in _commands(line.split("|")[1])
    ]
    assert len(rows) == 1, f"{name} has {len(rows)} rows under {heading}"
    return rows[0]


each_kind = pytest.mark.parametrize(
    "heading", list(EXPECTED), ids=["setting", "command", "job"]
)


def test_setup_doc_names_every_setting_command_and_job():
    missing = _missing(DOC, EXPECTED)
    assert not missing, f"docs/SETUP.md leaves out: {', '.join(missing)}"


@each_kind
def test_omitted_entry_is_reported_by_name(heading):
    for name in sorted(EXPECTED[heading]):
        doc = DOC.replace(_row(heading, name) + "\n", "", 1)
        assert _missing(doc, EXPECTED) == [name]


@each_kind
def test_longer_name_does_not_cover_a_missing_one(heading):
    for name in sorted(EXPECTED[heading]):
        row = _row(heading, name)
        doc = DOC.replace(row, row.replace(name, f"x-{name}-x", 1), 1)
        assert _missing(doc, EXPECTED) == [name]


@each_kind
def test_empty_expected_set_fails(heading):
    with pytest.raises(AssertionError, match="no names read"):
        _missing(DOC, {**EXPECTED, heading: set()})


def test_settings_reader_keeps_commented_settings_and_skips_prose():
    template = "# Prose about A=b values\n#OPTIONAL_ONE=\n# OPTIONAL_TWO=5\nPLAIN=\n# no equals\n"
    assert _settings(template) == {"OPTIONAL_ONE", "OPTIONAL_TWO", "PLAIN"}
