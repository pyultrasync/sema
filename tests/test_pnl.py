"""Golden-fixture P&L tests pinned by SHA-256."""
import ast
import dataclasses
import hashlib
import json
import pathlib

from ai_sema.pnl import compute_pnl

_FIXTURE_PATH = pathlib.Path(__file__).parent / "fixtures" / "pnl_golden.json"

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


def test_ast_invariant():
    """The test module must embed a hardcoded SHA-256 digest inside test_pnl_golden."""
    src = pathlib.Path(__file__).read_text(encoding="utf-8")
    tree = ast.parse(src)

    golden_fn = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.FunctionDef) and node.name == "test_pnl_golden"
        ),
        None,
    )
    assert golden_fn is not None, "test_pnl_golden not found in this module"

    hex_digests = [
        node.value
        for node in ast.walk(golden_fn)
        if isinstance(node, ast.Constant)
        and isinstance(node.value, str)
        and len(node.value) == 64
        and all(c in "0123456789abcdef" for c in node.value)
    ]
    assert hex_digests, (
        "test_pnl_golden must contain a hardcoded 64-char lowercase hex SHA-256 digest "
        "so fixture tampering is caught before any field comparison runs"
    )


def test_pnl_golden():
    _EXPECTED_DIGEST = "2ba748b23a7ce7f42ac8d5188acd9bb11eb5b0474181ad44cff92628eaf19f2a"

    # SETUP: assert fixture SHA-256 before any field comparison
    fixture_bytes = _FIXTURE_PATH.read_bytes()
    assert hashlib.sha256(fixture_bytes).hexdigest() == _EXPECTED_DIGEST, (
        f"Fixture SHA-256 mismatch — fixture may have been tampered with or "
        f"regenerated without updating _EXPECTED_DIGEST in this test.\n"
        f"  expected: {_EXPECTED_DIGEST}\n"
        f"  actual:   {hashlib.sha256(fixture_bytes).hexdigest()}"
    )

    fixture = json.loads(fixture_bytes)

    # Empty-ledger case
    empty_result = compute_pnl([])
    assert dataclasses.asdict(empty_result) == fixture["empty_ledger"], (
        "compute_pnl([]) does not match fixture empty_ledger case"
    )
    assert empty_result.entry_price is None
    assert empty_result.latest_price is None
    assert empty_result.pnl is None
    assert empty_result.n_days == 0

    # Single-basket case: entry=100.0, latest=115.0, pnl=15.0
    basket_result = compute_pnl(_FIXTURE_RECORDS)
    assert dataclasses.asdict(basket_result) == fixture["single_basket"], (
        "compute_pnl(_FIXTURE_RECORDS) does not match fixture single_basket case"
    )
    assert basket_result.entry_price == 100.0
    assert basket_result.latest_price == 115.0
    assert basket_result.pnl == 15.0
    assert basket_result.n_days == fixture["single_basket"]["n_days"]
