"""Golden-fixture CLI tests for the track-report command."""
from __future__ import annotations

import hashlib
import json
import pathlib

from click.testing import CliRunner

from ai_sema.cli import cli

_FIXTURE_PATH = pathlib.Path(__file__).parent / "fixtures" / "pnl_golden.json"
_EXPECTED_DIGEST = "2ba748b23a7ce7f42ac8d5188acd9bb11eb5b0474181ad44cff92628eaf19f2a"

_FIXTURE_RECORDS = [
    {"kind": "equity", "date": "2026-01-01", "equity": 100.0, "cash": 0.0},
    {"kind": "orders", "date": "2026-01-01", "orders": []},
    {"kind": "equity", "date": "2026-01-02", "equity": 110.0, "cash": 0.0},
    {"kind": "orders", "date": "2026-01-02", "orders": []},
    {"kind": "equity", "date": "2026-01-03", "equity": 105.0, "cash": 0.0},
    {"kind": "orders", "date": "2026-01-03", "orders": []},
    {"kind": "equity", "date": "2026-01-04", "equity": 115.0, "cash": 0.0},
    {"kind": "orders", "date": "2026-01-04", "orders": []},
]


def _assert_fixture_digest() -> None:
    """Assert pnl_golden.json SHA-256 matches the pinned digest before any output comparison."""
    actual = hashlib.sha256(_FIXTURE_PATH.read_bytes()).hexdigest()
    assert actual == _EXPECTED_DIGEST, (
        f"Fixture drift detected — pnl_golden.json SHA-256 mismatch.\n"
        f"  expected: {_EXPECTED_DIGEST}\n"
        f"  actual:   {actual}\n"
        "Update _EXPECTED_DIGEST if the fixture was intentionally changed."
    )


def test_fixture_digest() -> None:
    _assert_fixture_digest()


def test_empty_ledger(tmp_path) -> None:
    _assert_fixture_digest()
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["track-report"],
        env={"AI_SEMA_LEDGER_PATH": str(tmp_path / "empty.jsonl")},
    )
    assert result.exit_code == 0, result.output
    assert "validation_status" in result.output
    assert "unvalidated" in result.output
    assert "No equity records" in result.output


def test_single_basket(tmp_path) -> None:
    _assert_fixture_digest()
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text(
        "\n".join(json.dumps(r) for r in _FIXTURE_RECORDS) + "\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["track-report"],
        env={"AI_SEMA_LEDGER_PATH": str(ledger_path)},
    )
    assert result.exit_code == 0, result.output
    assert "validation_status" in result.output
    assert "unvalidated" in result.output
    assert "100.00" in result.output
    assert "115.00" in result.output
    assert "+15.00" in result.output
