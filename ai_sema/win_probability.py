"""Calibrated win-probability for a single ticker over a fixed horizon.

The honest answer to "what's the probability this position wins?" — NOT the old
variant-agreement 'confidence'. For a horizon h (trading days), it trains a
walk-forward classifier on point-in-time price features to predict P(forward
return over h > target), calibrates it (Platt/isotonic), and — critically —
reports its OWN out-of-sample discrimination (AUC) and calibration (Brier,
reliability bins) so a within-noise signal is visible as within-noise instead of
dressed up as a confident number. A horizon is labelled a measured edge only when
its out-of-sample forecasts were right more often than the up-rate known at the time,
by more than chance would explain.

Design guarantees:
- No look-ahead: features at bar i use only closes[:i+1]; labels use closes[i+h].
- Purge/embargo: when training for a fold, bars whose label window would overlap
  the test window are dropped, so train labels never peek past the split.
- Deterministic: fixed random_state; pure given the input close series.

Horizons: SHORT_HORIZON≈21 td (~1 month) and LONG_HORIZON≈42 td (~2 months).
"""
from __future__ import annotations

import statistics
from dataclasses import dataclass
from typing import Sequence

import numpy as np

SHORT_HORIZON = 21
LONG_HORIZON = 42

_MIN_FEATURE_HISTORY = 60  # bars required before the first feature row is defined
_RETURN_WINDOWS = (5, 10, 20, 60)
_VOL_WINDOW = 20
_MA_WINDOW = 20
_HIGH_WINDOW = 252

_WINDOWS_PER_GROUP = 2  # each group spans two horizons, so neighbouring groups barely overlap
# One-sided 5% Student-t critical value by group count; fewer than 4 groups is too few to judge.
_T_CRITICAL = {4: 2.354, 5: 2.132, 6: 2.016, 7: 1.944, 8: 1.895, 9: 1.860, 10: 1.834}


def _rsi(closes: np.ndarray, window: int = 14) -> float:
    if len(closes) < window + 1:
        return 50.0
    diffs = np.diff(closes[-(window + 1):])
    gains = diffs[diffs > 0].sum()
    losses = -diffs[diffs < 0].sum()
    if losses == 0:
        return 100.0 if gains > 0 else 50.0
    rs = (gains / window) / (losses / window)
    return 100.0 - 100.0 / (1.0 + rs)


def features_at(closes: Sequence[float], i: int) -> list[float] | None:
    """PIT feature row for bar ``i`` using only ``closes[:i+1]``. None if too early
    or a non-positive price makes a ratio undefined."""
    if i < _MIN_FEATURE_HISTORY:
        return None
    c = np.asarray(closes[: i + 1], dtype=float)
    if np.any(c <= 0):
        return None
    px = c[-1]
    feats: list[float] = []
    for w in _RETURN_WINDOWS:
        feats.append(px / c[-1 - w] - 1.0)
    rets = np.diff(c[-(_VOL_WINDOW + 1):]) / c[-(_VOL_WINDOW + 1):-1]
    feats.append(float(np.std(rets)) if len(rets) else 0.0)
    feats.append(px / float(np.mean(c[-_MA_WINDOW:])) - 1.0)
    hw = min(_HIGH_WINDOW, len(c))
    feats.append(px / float(np.max(c[-hw:])) - 1.0)  # distance below trailing high (<= 0)
    feats.append(_rsi(c) / 100.0)
    return feats


def horizon_win(closes: Sequence[float], i: int, horizon: int, target: float) -> int | None:
    """1 if the forward ``horizon``-bar return from bar ``i`` exceeds ``target``, else 0.
    None when the horizon runs past the series or the base price is non-positive."""
    j = i + horizon
    if j >= len(closes):
        return None
    base = closes[i]
    if base <= 0:
        return None
    return 1 if (closes[j] / base - 1.0) > target else 0


def _make_calibrated_classifier(random_state: int = 42):
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    base = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, C=1.0, random_state=random_state),
    )
    # Platt scaling on top; 3-fold internal CV on the training slice only.
    return CalibratedClassifierCV(base, method="sigmoid", cv=3)


def _reliability_bins(probs: list[float], actuals: list[int], n_bins: int = 5) -> list[dict]:
    bins: list[dict] = []
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [k for k, p in enumerate(probs) if (p >= lo and (p < hi or (b == n_bins - 1 and p <= hi)))]
        if not idx:
            continue
        pred = statistics.fmean([probs[k] for k in idx])
        obs = statistics.fmean([actuals[k] for k in idx])
        bins.append({"bin": f"{lo:.1f}-{hi:.1f}", "n": len(idx), "pred": pred, "obs": obs})
    return bins


@dataclass
class WinProbReport:
    horizon: int
    target: float
    n_oos: int
    base_rate: float
    auc: float | None
    brier: float | None
    reliability: list[dict]
    has_skill: bool


def _known_up_rates(
    closes: Sequence[float], bars: Sequence[int], horizon: int, target: float
) -> list[float]:
    """Share of wins among the outcomes already closed at each (ascending) forecast bar."""
    wins = closed = 0
    rates: list[float] = []
    for i in bars:
        while closed + horizon <= i:
            wins += horizon_win(closes, closed, horizon, target)
            closed += 1
        rates.append(wins / closed)
    return rates


def _beats_up_rate(
    closes: Sequence[float],
    bars: Sequence[int],
    probs: Sequence[float],
    actuals: Sequence[int],
    horizon: int,
    target: float,
) -> bool:
    """True when the forecasts' direction was right more often than the known up-rate's.

    One-sided 5% t-test on the mean advantage of consecutive forecast groups, each at
    least two horizons long, so overlapping windows do not count as separate evidence.
    """
    windows, last = 0, None
    for i in bars:
        if last is None or i >= last + horizon:
            windows, last = windows + 1, i
    groups = min(windows // _WINDOWS_PER_GROUP, max(_T_CRITICAL))
    if groups not in _T_CRITICAL:
        return False
    won = np.asarray(actuals) == 1
    model_right = (np.asarray(probs) >= 0.5) == won
    rate_right = (np.asarray(_known_up_rates(closes, bars, horizon, target)) >= 0.5) == won
    advantage = model_right.astype(float) - rate_right.astype(float)
    means = [float(g.mean()) for g in np.array_split(advantage, groups)]
    spread = statistics.stdev(means)
    if spread < 1e-9:  # no variation between groups: nothing to test against
        return False
    return statistics.fmean(means) / (spread / groups**0.5) > _T_CRITICAL[groups]


def walk_forward_win_prob(
    closes: Sequence[float],
    horizon: int,
    target: float = 0.0,
    train: int = 504,
    test: int = 63,
    step: int = 63,
    random_state: int = 42,
) -> WinProbReport:
    """Pooled out-of-sample evaluation of the calibrated win-probability model.

    For each fold: train on bars whose label window ends at or before the split
    (purge/embargo of the trailing ``horizon`` bars), predict the test bars, and
    pool (prob, actual). Reports AUC (discrimination) and Brier (calibration) on
    the pooled OOS set. ``has_skill`` is True only when the forecasts beat the up-rate
    known at the time by more than chance (``_beats_up_rate``); AUC plays no part in it.
    """
    from sklearn.metrics import brier_score_loss, roc_auc_score

    n = len(closes)
    probs: list[float] = []
    actuals: list[int] = []
    bars: list[int] = []
    start = 0
    while start + train + test <= n:
        split = start + train
        # training rows: features known by `i`, label window i+horizon strictly before split
        Xtr, ytr = [], []
        for i in range(start, split - horizon):
            f = features_at(closes, i)
            y = horizon_win(closes, i, horizon, target)
            if f is not None and y is not None:
                Xtr.append(f)
                ytr.append(y)
        # test rows in [split, split+test)
        Xte, yte, ite = [], [], []
        for i in range(split, min(split + test, n)):
            f = features_at(closes, i)
            y = horizon_win(closes, i, horizon, target)
            if f is not None and y is not None:
                Xte.append(f)
                yte.append(y)
                ite.append(i)
        start += step
        if len(set(ytr)) < 2 or not Xte:
            continue
        clf = _make_calibrated_classifier(random_state)
        clf.fit(np.asarray(Xtr), np.asarray(ytr))
        p = clf.predict_proba(np.asarray(Xte))[:, 1]
        probs.extend(float(x) for x in p)
        bars.extend(ite)
        actuals.extend(int(y) for y in yte)

    n_oos = len(actuals)
    if n_oos == 0:
        return WinProbReport(horizon, target, 0, 0.0, None, None, [], False)
    base_rate = statistics.fmean(actuals)
    auc = None
    brier = None
    if len(set(actuals)) == 2:
        auc = float(roc_auc_score(actuals, probs))
        brier = float(brier_score_loss(actuals, probs))
    reliability = _reliability_bins(probs, actuals)
    has_skill = _beats_up_rate(closes, bars, probs, actuals, horizon, target)
    return WinProbReport(horizon, target, n_oos, base_rate, auc, brier, reliability, has_skill)


def predict_win_prob(
    closes: Sequence[float],
    horizon: int,
    target: float = 0.0,
    random_state: int = 42,
) -> float | None:
    """Calibrated P(win over ``horizon``) for the LATEST bar. Trains on every bar whose
    label window closes before the final ``horizon`` bars (embargo), so no look-ahead.
    None when there is not enough labeled history or only one class is present.
    """
    n = len(closes)
    if n <= _MIN_FEATURE_HISTORY + horizon + 30:
        return None
    X, y = [], []
    for i in range(0, n - horizon):
        f = features_at(closes, i)
        w = horizon_win(closes, i, horizon, target)
        if f is not None and w is not None:
            X.append(f)
            y.append(w)
    if len(set(y)) < 2:
        return None
    latest = features_at(closes, n - 1)
    if latest is None:
        return None
    clf = _make_calibrated_classifier(random_state)
    clf.fit(np.asarray(X), np.asarray(y))
    return float(clf.predict_proba(np.asarray([latest]))[0, 1])
