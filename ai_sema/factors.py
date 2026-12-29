"""Cross-sectional value+quality factor scoring (pure, network-free).

Produces standardized cross-sectional z-scores per ticker and a composite that can
blend in a caller-supplied momentum z. No I/O, no universe import, no live data: the
caller passes in the per-ticker fundamentals dict (e.g. from
universe.fetch_fundamentals) and an optional momentum z mapping. Missing metrics are
treated neutrally (0.0); z-scores are winsorized at a fixed sigma.
"""
from __future__ import annotations

import statistics

# Fixed winsorization cap (in sigma) applied to every cross-sectional z-score.
WINSORIZE_SIGMA = 3.0

# Value metrics: lower is cheaper => better (negative sign); divyield higher => better.
VALUE_LOWER_BETTER = ("pe", "pb", "ps", "evebitda")
VALUE_HIGHER_BETTER = ("divyield",)

# Quality metrics: higher margins/returns => better; lower leverage (de) => better.
QUALITY_HIGHER_BETTER = ("roe", "roic", "grossmargin", "netmargin")
QUALITY_LOWER_BETTER = ("de",)

# Default composite blend weights (equal-weight value, quality, momentum).
DEFAULT_WEIGHTS = {"value": 1.0, "quality": 1.0, "momentum": 1.0}


def zscore_cross_section(values):
    """Standardize a sequence cross-sectionally; None entries are neutral 0.0.

    Returns a list the same length as ``values``. Mean/stdev are computed over the
    present (non-None) entries only. If fewer than 2 present entries, or zero
    dispersion, every output is 0.0. Each z is winsorized to +/-WINSORIZE_SIGMA.
    """
    out = [0.0] * len(values)
    present = [(i, float(v)) for i, v in enumerate(values) if v is not None]
    if len(present) < 2:
        return out
    nums = [v for _, v in present]
    mu = statistics.fmean(nums)
    sigma = statistics.pstdev(nums)
    if sigma == 0.0:
        return out
    for i, v in present:
        z = (v - mu) / sigma
        if z > WINSORIZE_SIGMA:
            z = WINSORIZE_SIGMA
        elif z < -WINSORIZE_SIGMA:
            z = -WINSORIZE_SIGMA
        out[i] = z
    return out


def _factor_score(funds, higher_better, lower_better):
    """Mean of signed cross-sectional z-scores across the given metrics.

    higher_better metrics contribute +z, lower_better contribute -z. A ticker
    missing a metric is neutral (0.0) for that metric via zscore_cross_section.
    """
    tickers = list(funds)
    metrics = list(higher_better) + list(lower_better)
    totals = {t: 0.0 for t in tickers}
    if not metrics:
        return totals
    for metric in metrics:
        col = [funds[t].get(metric) for t in tickers]
        z = zscore_cross_section(col)
        sign = 1.0 if metric in higher_better else -1.0
        for t, zi in zip(tickers, z):
            totals[t] += sign * zi
    n = len(metrics)
    return {t: totals[t] / n for t in tickers}


def value_score(funds):
    """Per-ticker cross-sectional value score (cheaper/higher-yield => higher)."""
    return _factor_score(funds, VALUE_HIGHER_BETTER, VALUE_LOWER_BETTER)


def quality_score(funds):
    """Per-ticker cross-sectional quality score (higher margins/returns => higher)."""
    return _factor_score(funds, QUALITY_HIGHER_BETTER, QUALITY_LOWER_BETTER)


def composite_score(funds, momentum_z=None, weights=None):
    """Blend value, quality, and optional caller-supplied momentum z per ticker.

    ``momentum_z`` maps ticker -> z (missing => neutral 0.0). ``weights`` overrides
    any of DEFAULT_WEIGHTS keys ('value', 'quality', 'momentum').
    """
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    value = value_score(funds)
    quality = quality_score(funds)
    mom = momentum_z or {}
    out = {}
    for t in funds:
        out[t] = (
            w["value"] * value[t]
            + w["quality"] * quality[t]
            + w["momentum"] * float(mom.get(t, 0.0))
        )
    return out
