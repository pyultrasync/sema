"""Multi-trial statistics over an aligned (months x trials) return matrix.

Research only. Pure functions: no settings, no I/O, no network, no registry
read or write and no randomness.

Conventions:

- Rows are months in time order, columns are trials; every value must be finite.
- Sharpe is per period (not annualised): mean / std(ddof=1), column-wise.
- The Bonferroni bar is the z that a single trial must clear when K trials were
  tried, starting from the one-sided p of z=2 (BASE_ALPHA) and dividing by K.
- Deflated Sharpe (Bailey and Lopez de Prado): the benchmark sr0 is the
  expected maximum Sharpe of N trials under the null, from the cross-trial
  variance of Sharpe (ddof=1); skew and kurtosis (non-excess) use population
  central moments; T is the number of months.
- CSCV PBO (Bailey, Borwein, Lopez de Prado, Zhu): the earliest rows that do
  not fill a whole block are dropped; splits come from itertools.combinations
  in lexicographic order; the in-sample best is np.argmax (ties go to the
  lowest column); its out-of-sample rank uses pandas rank(method="average");
  a split counts as overfit when the logit lam <= 0.
"""
from __future__ import annotations

import itertools
import math
from statistics import NormalDist

import numpy as np
import pandas as pd

BASE_ALPHA = 0.0228  # one-sided p of z=2
EULER_GAMMA = 0.5772156649015329
DEFAULT_BLOCKS = 16


class MultiTrialRefused(ValueError):
    """Bad input to a multi-trial statistic."""


def bonferroni_bar(k: int) -> float:
    """The z a trial must clear after k trials: inv_cdf(1 - BASE_ALPHA / k)."""
    if type(k) is not int or k < 1:
        raise MultiTrialRefused(f"trial count must be an int >= 1, got {k!r}")
    return NormalDist().inv_cdf(1 - BASE_ALPHA / k)


def _matrix(returns) -> np.ndarray:
    if not isinstance(returns, pd.DataFrame):
        raise MultiTrialRefused(f"returns must be a pandas DataFrame, got {type(returns).__name__}")
    if returns.shape[1] < 2 or returns.shape[0] < 2:
        raise MultiTrialRefused(f"returns need >= 2 months and >= 2 trials, got shape {returns.shape}")
    x = returns.to_numpy(dtype="float64")
    if not np.isfinite(x).all():
        raise MultiTrialRefused("returns hold a non-finite value")
    return x


def _sharpe(x: np.ndarray) -> np.ndarray:
    std = x.std(axis=0, ddof=1)
    if not np.isfinite(std).all() or (std == 0).any():
        raise MultiTrialRefused("a trial has zero or non-finite return standard deviation")
    return x.mean(axis=0) / std


def deflated_sharpe(returns: pd.DataFrame) -> pd.Series:
    """Probability each trial's Sharpe beats the expected maximum Sharpe of N null trials."""
    x = _matrix(returns)
    t, n = x.shape
    sr = _sharpe(x)
    variance = float(np.var(sr, ddof=1))
    norm = NormalDist()
    sr0 = math.sqrt(variance) * (
        (1 - EULER_GAMMA) * norm.inv_cdf(1 - 1 / n) + EULER_GAMMA * norm.inv_cdf(1 - 1 / (n * math.e))
    )
    dev = x - x.mean(axis=0)
    m2 = (dev**2).mean(axis=0)
    skew = (dev**3).mean(axis=0) / m2**1.5
    kurt = (dev**4).mean(axis=0) / m2**2
    dsr = [
        norm.cdf((sr[j] - sr0) * math.sqrt(t - 1) / math.sqrt(1 - skew[j] * sr[j] + (kurt[j] - 1) / 4 * sr[j] ** 2))
        for j in range(n)
    ]
    return pd.Series(dsr, index=returns.columns, dtype="float64")


def cscv_pbo(returns: pd.DataFrame, blocks: int = DEFAULT_BLOCKS) -> float:
    """Share of the C(blocks, blocks/2) splits where the in-sample best trial ranks in the out-of-sample lower half."""
    if type(blocks) is not int or blocks < 2 or blocks % 2 != 0:
        raise MultiTrialRefused(f"blocks must be an even int >= 2, got {blocks!r}")
    x = _matrix(returns)
    t, n = x.shape
    size = t // blocks
    if size < 1:
        raise MultiTrialRefused(f"{t} months cannot fill {blocks} blocks")
    x = x[t - size * blocks :]
    parts = [x[b * size : (b + 1) * size] for b in range(blocks)]
    overfit = total = 0
    for combo in itertools.combinations(range(blocks), blocks // 2):
        inside = set(combo)
        sr_is = _sharpe(np.vstack([parts[b] for b in combo]))
        sr_oos = _sharpe(np.vstack([parts[b] for b in range(blocks) if b not in inside]))
        best = int(np.argmax(sr_is))
        rank = float(pd.Series(sr_oos).rank(method="average")[best])
        w = rank / (n + 1)
        if math.log(w / (1 - w)) <= 0:
            overfit += 1
        total += 1
    return overfit / total
