"""Regression + termination tests for tsmom.cap_to_fixpoint.

Guards the water-fill fix: (1) numerically identical to the previous iterative loop
wherever that loop converged, so no book/stat re-validation is needed; (2) terminates on
distributions where the old loop oscillated forever.
"""
from __future__ import annotations

import math
import random

import pytest

from ai_sema import tsmom

CAP = 0.20


def _old_waterfill(raw: dict[str, float], weight_cap: float, max_iter: int = 100_000):
    """Reference copy of the ORIGINAL iterative water-fill, with a hard iteration cap.

    Returns the converged weights dict, or the sentinel "RUNAWAY" if it would have spun
    past ``max_iter`` (i.e. the oscillating case the fix exists to kill).
    """
    if not raw:
        return {}
    weights = dict(raw)
    gross = sum(abs(w) for w in weights.values())
    for k in weights:
        weights[k] /= gross
    it = 0
    while True:
        it += 1
        if it > max_iter:
            return "RUNAWAY"
        capped = {k: w for k, w in weights.items() if abs(w) > weight_cap + 1e-12}
        if not capped:
            break
        uncapped = {k: w for k, w in weights.items() if abs(w) <= weight_cap + 1e-12}
        excess = sum(abs(w) - weight_cap for w in capped.values())
        for k in capped:
            weights[k] = math.copysign(weight_cap, weights[k])
        uncapped_gross = sum(abs(w) for w in uncapped.values())
        if uncapped_gross == 0:
            break
        for k in uncapped:
            weights[k] += math.copysign(excess * abs(uncapped[k]) / uncapped_gross, uncapped[k])
    return weights


def _random_raw(rng: random.Random, n: int) -> dict[str, float]:
    """A signed inverse-vol-style raw weight dict: sign * (1/vol) over n names."""
    raw = {}
    for i in range(n):
        vol = rng.uniform(0.01, 0.6)          # annualized vol -> 1/vol magnitude
        sign = rng.choice([1.0, -1.0])
        raw[f"S{i}"] = sign * (1.0 / vol)
    return raw


def test_cap_to_fixpoint_matches_old_where_old_converges():
    """Across many random distributions, cap_to_fixpoint == the old loop wherever the old
    loop converged (to < 1e-9 per key). This is the no-behavior-change guarantee."""
    rng = random.Random(20260701)
    compared = 0
    for _ in range(3000):
        n = rng.randint(1, 45)
        raw = _random_raw(rng, n)
        old = _old_waterfill(raw, CAP)
        if old == "RUNAWAY":
            continue                          # old couldn't converge here; nothing to compare
        new = tsmom.cap_to_fixpoint(raw, CAP)
        assert set(new) == set(old)
        for k in old:
            assert new[k] == pytest.approx(old[k], abs=1e-9), f"mismatch {k}: {new[k]} vs {old[k]}"
        compared += 1
    assert compared > 100, f"too few converging cases compared ({compared})"


# A real inverse-vol (1/annual-vol) distribution pulled from the Sharadar 41-ETF daily
# panel that makes the ORIGINAL iterative loop oscillate forever: SHY's tiny vol gives it a
# dominating raw weight, and redistribution of its capped excess keeps toggling TIP across
# the cap boundary. Embedded as a literal so the test needs no data or search.
_KNOWN_HANG_RAW = {"SHY": 87.222657, "XLP": 9.805793, "XLU": 6.444581, "TIP": 23.750698}


def test_cap_to_fixpoint_terminates_on_known_hang():
    """The embedded distribution hangs the OLD loop but must resolve correctly under the fix."""
    # Guard: confirm this fixture really is a runaway for the original algorithm.
    assert _old_waterfill(_KNOWN_HANG_RAW, CAP, max_iter=20000) == "RUNAWAY"

    w = tsmom.cap_to_fixpoint(_KNOWN_HANG_RAW, CAP)      # must return, fast
    assert set(w) == set(_KNOWN_HANG_RAW)
    n = len(_KNOWN_HANG_RAW)
    assert all(abs(v) <= CAP + 1e-9 for v in w.values())
    # n=4 < 1/CAP=5, so every name pins at the cap -> gross is n*CAP, not 1.
    assert sum(abs(v) for v in w.values()) == pytest.approx(min(1.0, n * CAP), abs=1e-9)


def test_cap_to_fixpoint_properties():
    rng = random.Random(99)
    for _ in range(500):
        n = rng.randint(1, 40)
        raw = _random_raw(rng, n)
        w = tsmom.cap_to_fixpoint(raw, CAP)
        total = sum(abs(v) for v in w.values())
        # every weight is capped
        assert all(abs(v) <= CAP + 1e-9 for v in w.values())
        # gross is 1 when there is enough capacity (n*CAP >= 1, i.e. n >= 5); otherwise
        # every name pins at the cap so gross is exactly n*CAP (< 1).
        if n * CAP >= 1.0:
            assert total == pytest.approx(1.0, abs=1e-9)
        else:
            assert total == pytest.approx(n * CAP, abs=1e-9)
        # signs preserved from raw
        for k, v in w.items():
            if abs(v) > 0:
                assert math.copysign(1.0, v) == math.copysign(1.0, raw[k])


def test_cap_to_fixpoint_empty_and_degenerate():
    assert tsmom.cap_to_fixpoint({}, CAP) == {}
    # a single name has no one to share with, so it pins at the cap (matches the old loop);
    # downstream long_only_basket renormalizes to the budget, so the absolute value is moot.
    single = tsmom.cap_to_fixpoint({"A": 3.0}, CAP)
    assert set(single) == {"A"}
    assert single["A"] == pytest.approx(CAP, abs=1e-9)
