"""Parity tests: setup guide's Owner-value contract table vs owner_value_contract()."""

import pathlib
import re
from unittest.mock import patch

import pytest

from ai_sema.contract_surface import normalize_label, parse_contract_table
from ai_sema.owner_value_contract import owner_value_contract

_GUIDE = pathlib.Path(__file__).parent.parent / "docs" / "SETUP.md"


def _check_parity(guide_text: str) -> None:
    contract = owner_value_contract()
    if not contract:
        raise AssertionError("owner-value contract unavailable")

    guide_table = parse_contract_table(guide_text)
    contract_by_name = {
        entry["name"]: normalize_label(entry["status"]) for entry in contract
    }

    guide_names = set(guide_table)
    contract_names = set(contract_by_name)
    missing_from_guide = sorted(contract_names - guide_names)
    absent_from_contract = sorted(guide_names - contract_names)

    if missing_from_guide or absent_from_contract:
        parts = []
        for name in missing_from_guide:
            parts.append(f"{name} missing from the guide")
        for name in absent_from_contract:
            parts.append(f"{name} absent from contract")
        raise AssertionError("; ".join(parts))

    drifts = [
        f"{name}: guide={guide_table[name]}, contract={contract_by_name[name]}"
        for name in sorted(contract_names)
        if guide_table[name] != contract_by_name[name]
    ]
    if drifts:
        raise AssertionError("; ".join(drifts))


def test_docs_parity_committed_guide_matches_live_contract() -> None:
    _check_parity(_GUIDE.read_text())


def test_docs_parity_label_drift_fast_trend_tilt() -> None:
    guide_text = _GUIDE.read_text()
    fixture = re.sub(
        r"(?m)^(\|[^|]*fast-trend-tilt[^|]*\|)\s*EXPERIMENTAL\s*(\|)",
        r"\1 VALIDATED \2",
        guide_text,
    )
    assert fixture != guide_text, "Fixture setup failed: fast-trend-tilt row not found"
    with pytest.raises(AssertionError) as exc_info:
        _check_parity(fixture)
    msg = str(exc_info.value)
    assert "fast-trend-tilt" in msg
    assert "VALIDATED" in msg
    assert "EXPERIMENTAL" in msg
    for entry in owner_value_contract():
        if entry["name"] != "fast-trend-tilt":
            assert entry["name"] not in msg


def test_docs_parity_name_set_drift_missing_and_extra() -> None:
    guide_text = _GUIDE.read_text()
    fixture = re.sub(
        r"(?m)^\|[^|]*win-probability[^|]*\|.*$",
        "| not-a-real-entry | UNVALIDATED | `none` |",
        guide_text,
    )
    assert fixture != guide_text, "Fixture setup failed: win-probability row not found"
    with pytest.raises(AssertionError) as exc_info:
        _check_parity(fixture)
    msg = str(exc_info.value)
    assert "win-probability" in msg
    assert "not-a-real-entry" in msg


def test_docs_parity_contract_returns_none() -> None:
    with (
        patch("tests.test_docs_parity.owner_value_contract", return_value=None),
        pytest.raises(AssertionError) as exc_info,
    ):
        _check_parity(_GUIDE.read_text())
    assert "owner-value contract unavailable" in str(exc_info.value)


def test_docs_parity_contract_returns_empty_list() -> None:
    with (
        patch("tests.test_docs_parity.owner_value_contract", return_value=[]),
        pytest.raises(AssertionError) as exc_info,
    ):
        _check_parity(_GUIDE.read_text())
    assert "owner-value contract unavailable" in str(exc_info.value)
