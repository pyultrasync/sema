"""Parity tests: README Owner-value contract table vs owner_value_contract()."""

import pathlib
import re
from unittest.mock import patch

import pytest

from ai_sema.contract_surface import normalize_label, parse_contract_table
from ai_sema.owner_value_contract import owner_value_contract

_README = pathlib.Path(__file__).parent.parent / "README.md"


def _check_parity(readme_text: str) -> None:
    contract = owner_value_contract()
    if not contract:
        raise AssertionError("owner-value contract unavailable")

    readme_table = parse_contract_table(readme_text)
    contract_by_name = {
        entry["name"]: normalize_label(entry["status"]) for entry in contract
    }

    readme_names = set(readme_table)
    contract_names = set(contract_by_name)
    missing_from_readme = sorted(contract_names - readme_names)
    absent_from_contract = sorted(readme_names - contract_names)

    if missing_from_readme or absent_from_contract:
        parts = []
        for name in missing_from_readme:
            parts.append(f"{name} missing from README")
        for name in absent_from_contract:
            parts.append(f"{name} absent from contract")
        raise AssertionError("; ".join(parts))

    drifts = [
        f"{name}: README={readme_table[name]}, contract={contract_by_name[name]}"
        for name in sorted(contract_names)
        if readme_table[name] != contract_by_name[name]
    ]
    if drifts:
        raise AssertionError("; ".join(drifts))


def test_docs_parity_committed_readme_matches_live_contract() -> None:
    _check_parity(_README.read_text())


def test_docs_parity_label_drift_fast_trend_tilt() -> None:
    readme_text = _README.read_text()
    fixture = re.sub(
        r"(?m)^(\|[^|]*fast-trend-tilt[^|]*\|)\s*EXPERIMENTAL\s*(\|)",
        r"\1 VALIDATED \2",
        readme_text,
    )
    assert fixture != readme_text, "Fixture setup failed: fast-trend-tilt row not found"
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
    readme_text = _README.read_text()
    fixture = re.sub(
        r"(?m)^\|[^|]*win-probability[^|]*\|.*$",
        "| not-a-real-entry | UNVALIDATED | `none` |",
        readme_text,
    )
    assert fixture != readme_text, "Fixture setup failed: win-probability row not found"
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
        _check_parity(_README.read_text())
    assert "owner-value contract unavailable" in str(exc_info.value)


def test_docs_parity_contract_returns_empty_list() -> None:
    with (
        patch("tests.test_docs_parity.owner_value_contract", return_value=[]),
        pytest.raises(AssertionError) as exc_info,
    ):
        _check_parity(_README.read_text())
    assert "owner-value contract unavailable" in str(exc_info.value)
