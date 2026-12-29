"""Tests for the `contract` CLI subcommand."""
from __future__ import annotations

import json
from unittest.mock import patch

import pytest
from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.composite import owner_value_contract


@pytest.fixture()
def runner():
    return CliRunner()


def _live_entries():
    return owner_value_contract()


def test_contract_text_golden(runner):
    entries = _live_entries()
    result = runner.invoke(cli, ["contract"])
    assert result.exit_code == 0
    for entry in entries:
        assert entry["name"] in result.output


def test_contract_fast_tilt_figures_not_reproduced(runner):
    note = "not reproduced in this repository, so no performance or hold figure is shown"

    result = runner.invoke(cli, ["contract"])
    assert result.exit_code == 0
    lines = result.output.splitlines()
    start = lines.index("fast-trend-tilt [EXPERIMENTAL]")
    end = lines.index("win-probability [UNVALIDATED]")
    assert lines[start:end] == [
        "fast-trend-tilt [EXPERIMENTAL]",
        "  commands: basket-fast",
        f"  figures: {note}",
    ]

    result = runner.invoke(cli, ["contract", "--json"])
    assert result.exit_code == 0
    item = next(e for e in json.loads(result.output) if e["name"] == "fast-trend-tilt")
    assert item["status"] == "EXPERIMENTAL"
    assert item["stats"] == {"figures": note}


def test_contract_json_golden(runner):
    entries = _live_entries()
    result = runner.invoke(cli, ["contract", "--json"])
    assert result.exit_code == 0
    data = json.loads(result.output)
    assert isinstance(data, list)
    assert len(data) == len(entries)
    for item, entry in zip(data, entries):
        assert item["name"] == entry["name"]
        assert item["status"] == entry["status"]
        if "stats" in entry:
            assert item["stats"] == entry["stats"]
        elif "oos_skill" in entry:
            assert item["oos_skill"] == entry["oos_skill"]


def test_contract_degenerate_none(runner):
    with patch("ai_sema.cli.owner_value_contract", return_value=None):
        result = runner.invoke(cli, ["contract"])
    assert result.exit_code == 2
    assert result.output.strip() == "owner-value contract unavailable: None"


def test_contract_degenerate_empty(runner):
    with patch("ai_sema.cli.owner_value_contract", return_value=[]):
        result = runner.invoke(cli, ["contract"])
    assert result.exit_code == 2
    assert result.output.strip() == "owner-value contract unavailable: empty"
