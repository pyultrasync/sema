"""Unit tests for the owner-value contract renderers (render_label/render_skill_line)."""

import pytest

from ai_sema.owner_value_contract import (
    EXPERIMENTAL,
    UNVALIDATED,
    VALIDATED,
    owner_value_contract,
    render_label,
    render_skill_line,
)


def test_render_label_maps_each_status_to_exact_string():
    assert render_label(VALIDATED) == "VALIDATED"
    assert render_label(EXPERIMENTAL) == "EXPERIMENTAL"
    assert render_label(UNVALIDATED) == "UNVALIDATED"


def test_render_label_rejects_unknown_status():
    with pytest.raises(ValueError):
        render_label("validated")


def test_render_skill_line_reports_measured_figure():
    assert (
        render_skill_line({"auc": 0.61, "n_oos": 1234})
        == "out-of-sample skill: AUC 0.61 (1234 OOS obs)"
    )


def test_render_skill_line_degenerate_missing_skill_never_fabricates():
    assert (
        render_skill_line({"auc": None, "n_oos": 0})
        == "out-of-sample skill: none measured (AUC n/a)"
    )


def test_render_skill_line_of_contract_model_entry_is_degenerate():
    entry = next(e for e in owner_value_contract() if "oos_skill" in e)
    assert (
        render_skill_line(entry["oos_skill"])
        == "out-of-sample skill: none measured (AUC n/a)"
    )
