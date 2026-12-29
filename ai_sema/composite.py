"""Pure, network-free composite signal combiner.

Operates only on passed-in dicts; performs no I/O and imports no signal-fetching modules.
"""

from ai_sema.factors import zscore_cross_section, WINSORIZE_SIGMA  # noqa: F401
from ai_sema.owner_value_contract import owner_value_contract  # noqa: F401


def combine_signals(signal_scores, weights=None):
    """Combine per-signal score dicts into a single composite score dict.

    Args:
        signal_scores: dict[str, dict[str, float]] mapping signal name -> {ticker: score}.
        weights: optional dict[str, float] mapping signal name -> weight.
            Omitted signals get weight 0.0. Defaults to equal weight 1.0 per signal.

    Returns:
        dict[str, float] mapping ticker -> weighted sum of cross-sectionally z-scored signals.
    """
    if not signal_scores:
        return {}

    universe = sorted(set().union(*[set(s) for s in signal_scores.values()]))
    if not universe:
        return {}

    if weights is None:
        w = {sig: 1.0 for sig in signal_scores}
    else:
        w = {sig: weights.get(sig, 0.0) for sig in signal_scores}

    composite = {t: 0.0 for t in universe}

    for sig, scores in signal_scores.items():
        col = [scores.get(t) for t in universe]
        z = zscore_cross_section(col)
        for idx, t in enumerate(universe):
            composite[t] += w[sig] * z[idx]

    return composite
