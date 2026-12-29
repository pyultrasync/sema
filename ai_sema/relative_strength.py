"""Cross-sectional Relative Strength (RS) factor.

Reframes the signal engine away from absolute timing toward cross-sectional
ranking: each ticker is scored by its price-only performance versus the SPY and
QQQ benchmarks over several lookback windows, then squashed into a bounded
continuous score in [-1, 1] via math.tanh. Positive => outperforming the market,
negative => underperforming, ~0 => in line.

This module is fully additive and price-only. All close series are passed in by
the caller; there is no network access or live data fetching here.
"""
import math
from typing import List, Mapping, Sequence

# Lookback windows (in bars) over which excess return is measured.
DEFAULT_WINDOWS = (21, 63, 126)

# Fixed scale constant applied to mean excess return before math.tanh.
# Chosen so realistic excess returns produce a meaningful spread inside [-1, 1]
# without saturating: e.g. +10% mean excess -> tanh(0.5) ~= 0.46,
# +20% -> tanh(1.0) ~= 0.76. Larger excursions approach but never reach +/-1.
DEFAULT_SCALE = 5.0


def window_return(closes: Sequence[float], window: int) -> float:
    """Simple return over `window` bars: closes[-1] / closes[-1-window] - 1.

    Returns 0.0 when window <= 0 or fewer than window + 1 bars are present.
    """
    if window <= 0 or len(closes) < window + 1:
        return 0.0
    last = closes[-1]
    base = closes[-1 - window]
    if last is None or base is None or last <= 0 or base <= 0:
        return 0.0
    return last / base - 1


def relative_strength(
    ticker_closes: Sequence[float],
    benchmark_closes: Sequence[float],
    windows: Sequence[int] = DEFAULT_WINDOWS,
    scale: float = DEFAULT_SCALE,
) -> float:
    """Bounded RS score of a ticker versus a single benchmark, in [-1, 1].

    Computes the mean (over `windows`) of (ticker window_return - benchmark
    window_return), then squashes via math.tanh(scale * mean_excess). With no
    windows, returns 0.0.
    """
    if not windows:
        return 0.0
    excesses = [
        window_return(ticker_closes, w) - window_return(benchmark_closes, w)
        for w in windows
    ]
    mean_excess = sum(excesses) / len(excesses)
    return math.tanh(scale * mean_excess)


def rs_vs_benchmarks(
    ticker_closes: Sequence[float],
    spy_closes: Sequence[float],
    qqq_closes: Sequence[float],
    windows: Sequence[int] = DEFAULT_WINDOWS,
    scale: float = DEFAULT_SCALE,
) -> float:
    """Mean of relative_strength vs SPY and vs QQQ. Always in [-1, 1]."""
    rs_spy = relative_strength(ticker_closes, spy_closes, windows, scale)
    rs_qqq = relative_strength(ticker_closes, qqq_closes, windows, scale)
    return (rs_spy + rs_qqq) / 2.0


def rank_universe(
    universe: Mapping[str, Sequence[float]],
    spy_closes: Sequence[float],
    qqq_closes: Sequence[float],
    windows: Sequence[int] = DEFAULT_WINDOWS,
    scale: float = DEFAULT_SCALE,
) -> List[dict]:
    """Rank a ticker universe strongest-first by RS vs benchmarks.

    Returns a list of {\"ticker\", \"rs\"} dicts sorted by rs descending. Tickers
    with insufficient data (fewer than min(windows) + 1 bars) receive rs 0.0 and
    sort last among equals. Sort is deterministic: key is
    (-rs, insufficient_flag, ticker).
    """
    min_bars = min(windows) + 1 if windows else 1
    rows = []
    for ticker, closes in universe.items():
        insufficient = len(closes) < min_bars
        if insufficient:
            rs = 0.0
        else:
            rs = rs_vs_benchmarks(closes, spy_closes, qqq_closes, windows, scale)
        rows.append((ticker, rs, 1 if insufficient else 0))
    rows.sort(key=lambda r: (-r[1], r[2], r[0]))
    return [{"ticker": t, "rs": rs} for t, rs, _ in rows]
