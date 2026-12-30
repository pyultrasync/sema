"""Owner-value acceptance battery ("honesty over hype").

Executable acceptance scenarios encoding the three owner-value criteria from the
setup guide (docs/SETUP.md): (1) exactly one edge is surfaced as VALIDATED, (2) every
other signal/model is labeled EXPERIMENTAL or UNVALIDATED, (3) each model reports its
own out-of-sample skill rather than an in-sample number.

Doneness is machine-checkable: `pytest -m acceptance` must exit zero. These scenarios
land RED (assertion failures, not collection errors) because no single programmatic
owner-value contract surface exists yet -- the labels live in scattered bot strings and
per-edge STATS dicts. A future program slice builds `ai_sema.composite.owner_value_contract`
and the battery turns green. The battery is deselected from the default run via addopts
and runs in CI as its own blocking job.
"""

import pytest

# Imports resolve against real ai_sema modules -> `pytest -m acceptance --collect-only`
# collects with NO ImportError; the scenarios fail on ASSERTION, not at collection.
from ai_sema import composite
from ai_sema.tsmom import VALIDATED_STATS
from ai_sema.tsmom_fast import FAST_VALIDATED_STATS
from ai_sema.win_probability import WinProbReport

VALIDATED = "VALIDATED"
EXPERIMENTAL = "EXPERIMENTAL"
UNVALIDATED = "UNVALIDATED"


def _owner_value_contract():
    """The single machine-readable owner-value contract surface (not built yet).

    Expected shape: a sequence of entries, each a mapping with at least
    {"name": str, "status": one of VALIDATED/EXPERIMENTAL/UNVALIDATED}; edges carry
    their published "stats" and model entries carry an "oos_skill" mapping.
    """
    contract = getattr(composite, "owner_value_contract", None)
    return contract() if callable(contract) else contract


@pytest.mark.acceptance
def test_exactly_one_edge_is_validated():
    contract = _owner_value_contract()
    assert contract is not None, (
        "no programmatic owner-value contract surface "
        "(ai_sema.composite.owner_value_contract) exists yet"
    )
    validated = [e for e in contract if e["status"] == VALIDATED]
    assert len(validated) == 1, f"expected exactly one VALIDATED edge, got {len(validated)}"
    # The one validated edge is the cross-asset trend book pinned in tsmom.VALIDATED_STATS.
    assert validated[0].get("stats") == VALIDATED_STATS, (
        "the validated edge must publish tsmom.VALIDATED_STATS verbatim"
    )


@pytest.mark.acceptance
def test_every_other_signal_is_experimental_or_unvalidated():
    contract = _owner_value_contract()
    assert contract is not None, (
        "no programmatic owner-value contract surface "
        "(ai_sema.composite.owner_value_contract) exists yet"
    )
    others = [e for e in contract if e["status"] != VALIDATED]
    assert others, "contract surfaces no non-validated signals to label"
    assert all(e["status"] in (EXPERIMENTAL, UNVALIDATED) for e in others), (
        "every non-validated signal must be labeled EXPERIMENTAL or UNVALIDATED"
    )
    # basket-fast is EXPERIMENTAL (its FAST_VALIDATED_STATS are not reproduced in-repo).
    fast = [e for e in others if e.get("stats") == FAST_VALIDATED_STATS]
    assert fast and all(e["status"] == EXPERIMENTAL for e in fast), (
        "the fast trend tilt must be surfaced EXPERIMENTAL"
    )


@pytest.mark.acceptance
def test_each_model_reports_out_of_sample_skill():
    contract = _owner_value_contract()
    assert contract is not None, (
        "no programmatic owner-value contract surface "
        "(ai_sema.composite.owner_value_contract) exists yet"
    )
    models = [e for e in contract if "oos_skill" in e]
    assert models, "contract surfaces no model entries carrying out-of-sample skill"
    for m in models:
        skill = m["oos_skill"]
        assert skill is not None, f"{m['name']} reports no out-of-sample skill"
        # Each model's skill mirrors what WinProbReport already reports out-of-sample.
        assert "auc" in skill and "n_oos" in skill, (
            f"model OOS skill must expose auc & n_oos like {WinProbReport.__name__}, "
            "not an in-sample number"
        )
