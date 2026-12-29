"""Multi-trial statistics: Bonferroni bar, deflated Sharpe and CSCV probability of backtest overfitting."""
from __future__ import annotations

import math
import statistics
from fractions import Fraction
from statistics import NormalDist

import numpy as np
import pandas as pd
import pytest

from ai_sema import multi_trial
from ai_sema.multi_trial import (
    MultiTrialRefused,
    bonferroni_bar,
    cscv_pbo,
    deflated_sharpe,
)


def test_bonferroni_bar_values():
    assert [round(bonferroni_bar(k), 2) for k in (1, 13, 37)] == [2.00, 2.92, 3.23]
    for bad in (0, -1, 1.5, True):
        with pytest.raises(MultiTrialRefused):
            bonferroni_bar(bad)


FIXTURE = {
    "a": [0.02, -0.01, 0.03, 0.01, -0.02, 0.04, 0.00, 0.01],
    "b": [0.01, 0.02, -0.03, 0.05, 0.00, -0.01, 0.02, 0.03],
    "c": [-0.01, 0.00, 0.02, -0.02, 0.03, 0.01, -0.04, 0.02],
}


def _expected_dsr(columns: dict[str, list[float]]) -> dict[str, float]:
    """Deflated Sharpe step by step with the standard library only."""
    norm = NormalDist()
    n = len(columns)
    sr = {k: statistics.mean(v) / statistics.stdev(v) for k, v in columns.items()}
    variance = statistics.variance(list(sr.values()))
    sr0 = math.sqrt(variance) * (
        (1 - multi_trial.EULER_GAMMA) * norm.inv_cdf(1 - 1 / n)
        + multi_trial.EULER_GAMMA * norm.inv_cdf(1 - 1 / (n * math.e))
    )
    out = {}
    for k, v in columns.items():
        t = len(v)
        mu = statistics.mean(v)
        m2 = sum((r - mu) ** 2 for r in v) / t
        m3 = sum((r - mu) ** 3 for r in v) / t
        m4 = sum((r - mu) ** 4 for r in v) / t
        skew, kurt = m3 / m2**1.5, m4 / m2**2
        denom = math.sqrt(1 - skew * sr[k] + (kurt - 1) / 4 * sr[k] ** 2)
        out[k] = norm.cdf((sr[k] - sr0) * math.sqrt(t - 1) / denom)
    return out


def test_deflated_sharpe_hand_computed():
    got = deflated_sharpe(pd.DataFrame(FIXTURE))
    expected = _expected_dsr(FIXTURE)
    assert list(got.index) == ["a", "b", "c"]
    for k, v in expected.items():
        assert abs(got[k] - v) <= 1e-12


def _with_sharpe(seed: int, target: float, months: int = 60) -> np.ndarray:
    """Seeded series rescaled to mean ``target`` and std 1, so its per-period Sharpe is exactly ``target``."""
    z = np.random.default_rng(seed).standard_normal(months)
    return (z - z.mean()) / z.std(ddof=1) + target


def test_deflated_sharpe_falls_with_more_trials():
    # Sharpes 0.2, 0.0, 0.4, -0.2: each added trial keeps or widens the Sharpe dispersion.
    trials = {"A": _with_sharpe(1, 0.2), "B": _with_sharpe(2, 0.0), "C": _with_sharpe(3, 0.4), "D": _with_sharpe(4, -0.2)}
    values = [
        float(deflated_sharpe(pd.DataFrame({k: trials[k] for k in names}))["A"])
        for names in (("A", "B"), ("A", "B", "C"), ("A", "B", "C", "D"))
    ]
    assert values[0] > values[1] > values[2]


def _noise(seed: int = 3) -> np.ndarray:
    # Over seeds 0..199 the mean PBO of this shape is about 0.49; the seed only fixes one draw.
    return 0.02 * np.random.default_rng(seed).standard_normal((120, 10))


def test_pbo_noise_mid():
    assert 0.3 <= cscv_pbo(pd.DataFrame(_noise()), blocks=8) <= 0.7


def test_pbo_planted_signal_low():
    x = _noise()
    x[:, 3] += 0.02
    assert cscv_pbo(pd.DataFrame(x), blocks=8) < 0.1


def test_pbo_hand_enumerated():
    # One month per block. Sharpe = mean / stdev of the two months in each half.
    #   IS rows | OOS rows | IS  A, B      | OOS A, B     | best | OOS rank | overfit
    #   (0, 1)  | (2, 3)   | 1.179, 1.414 | 1.414, 1.650 | B    | 2        | no
    #   (0, 2)  | (1, 3)   | 2.121, 2.828 | 3.536, 2.121 | B    | 1        | yes
    #   (0, 3)  | (1, 2)   | 0.990, 3.536 | 2.121, 1.061 | B    | 1        | yes
    #   (1, 2)  | (0, 3)   | 2.121, 1.061 | 0.990, 3.536 | A    | 1        | yes
    #   (1, 3)  | (0, 2)   | 3.536, 2.121 | 2.121, 2.828 | A    | 1        | yes
    #   (2, 3)  | (0, 1)   | 1.414, 1.650 | 1.179, 1.414 | B    | 2        | no
    # rank 1 of 2 gives w = 1/3 and lam < 0; rank 2 gives w = 2/3 and lam > 0.
    frame = pd.DataFrame({"A": [0.01, 0.04, 0.02, 0.06], "B": [0.03, 0.01, 0.05, 0.02]})
    assert cscv_pbo(frame, blocks=4) == float(Fraction(4, 6))


def test_pbo_drops_earliest_partial_block():
    frame = pd.DataFrame({"A": [9.0, 0.01, 0.04, 0.02, 0.06], "B": [-9.0, 0.03, 0.01, 0.05, 0.02]})
    assert cscv_pbo(frame, blocks=4) == float(Fraction(4, 6))


def test_pbo_bad_blocks_refused():
    frame = pd.DataFrame(_noise()[:6, :3])
    for bad in (3, 0, -2, 2.0, True):
        with pytest.raises(MultiTrialRefused):
            cscv_pbo(frame, blocks=bad)
    with pytest.raises(MultiTrialRefused):
        cscv_pbo(frame, blocks=8)


def test_bad_matrix_refused():
    one_column = pd.DataFrame({"a": [0.01, 0.02, 0.03]})
    non_finite = pd.DataFrame({"a": [0.01, math.nan, 0.03], "b": [0.02, 0.01, 0.00]})
    flat = pd.DataFrame({"a": [0.01, 0.01, 0.01, 0.01], "b": [0.02, 0.01, 0.00, 0.03]})
    for frame in (one_column, non_finite, flat):
        with pytest.raises(MultiTrialRefused):
            deflated_sharpe(frame)
        with pytest.raises(MultiTrialRefused):
            cscv_pbo(frame, blocks=2)
    with pytest.raises(MultiTrialRefused):
        deflated_sharpe(np.zeros((4, 2)))
