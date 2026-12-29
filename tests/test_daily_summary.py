import hashlib
import json
import pathlib

from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.daily_summary import build_daily_summary
from ai_sema.pnl import compute_pnl

_FIXTURE_PATH = pathlib.Path(__file__).parent / "fixtures" / "pnl_golden.json"
_EXPECTED_DIGEST = "2ba748b23a7ce7f42ac8d5188acd9bb11eb5b0474181ad44cff92628eaf19f2a"

_BASKET_RECORDS = [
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
    fixture_bytes = _FIXTURE_PATH.read_bytes()
    assert hashlib.sha256(fixture_bytes).hexdigest() == _EXPECTED_DIGEST, (
        "pnl_golden.json SHA-256 mismatch — fixture may have drifted.\n"
        f"  expected: {_EXPECTED_DIGEST}\n"
        f"  actual:   {hashlib.sha256(fixture_bytes).hexdigest()}"
    )


def _records(two_days: bool = True):
    recs = [
        {"kind": "signals", "date": "2026-07-01", "signals": ["AAPL"]},
        {"kind": "orders", "date": "2026-07-01", "orders": []},
        {"kind": "equity", "date": "2026-07-01", "equity": 100000.0, "cash": 100000.0},
    ]
    if two_days:
        recs += [
            {"kind": "signals", "date": "2026-07-02", "signals": ["AAPL"]},
            {"kind": "orders", "date": "2026-07-02", "orders": []},
            {"kind": "equity", "date": "2026-07-02", "equity": 101250.0, "cash": 25000.0},
        ]
    return recs


def test_build_daily_summary_two_days_exact():
    assert build_daily_summary(_records(two_days=True)) == (
        "\U0001F4CA Paper portfolio — 2026-07-02\n"
        "Equity: $101,250.00\n"
        "Day P&L: +1,250.00 (+1.25%)\n"
        "Cash: $25,000.00 | Invested: $76,250.00"
    )


def test_build_daily_summary_first_day_exact():
    assert build_daily_summary(_records(two_days=False)) == (
        "\U0001F4CA Paper portfolio — 2026-07-01\n"
        "Equity: $100,000.00\n"
        "Day P&L: n/a (first record)\n"
        "Cash: $100,000.00 | Invested: $0.00"
    )


def test_build_daily_summary_empty_exact():
    assert build_daily_summary([]) == (
        "\U0001F4CA Paper portfolio: no end-of-day equity recorded yet."
    )


def test_tracked_baskets_section_present():
    _assert_fixture_digest()
    output = build_daily_summary(
        _records(),
        baskets={"TestBasket": (_BASKET_RECORDS, "experimental")},
    )
    assert "Tracked Baskets" in output


def test_tracked_baskets_pnl_matches_golden():
    _assert_fixture_digest()
    expected = compute_pnl(_BASKET_RECORDS)
    output = build_daily_summary(
        _records(),
        baskets={"TestBasket": (_BASKET_RECORDS, "experimental")},
    )
    assert expected.pnl is not None
    assert f"{expected.pnl:+,.2f}" in output


def test_tracked_baskets_validation_status_labeled():
    _assert_fixture_digest()
    output = build_daily_summary(
        _records(),
        baskets={"TestBasket": (_BASKET_RECORDS, "experimental")},
    )
    assert "[experimental]" in output


def test_tracked_baskets_none_pnl_labeled():
    _assert_fixture_digest()
    output = build_daily_summary(
        _records(),
        baskets={"EmptyBasket": ([], "unvalidated")},
    )
    assert "Tracked Baskets" in output
    assert "[unvalidated]" in output


def test_daily_summary_cli(tmp_path) -> None:
    _assert_fixture_digest()
    ledger_path = tmp_path / "ledger.jsonl"
    ledger_path.write_text(
        "\n".join(json.dumps(r) for r in _records()) + "\n",
        encoding="utf-8",
    )
    runner = CliRunner()
    result = runner.invoke(
        cli,
        ["daily-summary"],
        env={"AI_SEMA_LEDGER_PATH": str(ledger_path)},
    )
    assert result.exit_code == 0, result.output
    assert "Tracked Baskets" in result.output
