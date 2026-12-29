import numpy as np
import pytest

from ai_sema import win_probability as wp


def _predictable_series(n=1400):
    """Regime-persistent series: long up/down runs so trailing momentum genuinely
    predicts the forward move. Deterministic (seeded)."""
    rng = np.random.default_rng(0)
    rets = []
    block = 80
    up = True
    while len(rets) < n:
        drift = 0.004 if up else -0.003
        rets.extend(drift + rng.normal(0, 0.004, block))
        up = not up
    rets = np.array(rets[:n])
    return list(100.0 * np.cumprod(1.0 + rets))


def _random_walk(n=1400):
    rng = np.random.default_rng(7)
    return list(100.0 * np.cumprod(1.0 + rng.normal(0, 0.01, n)))


def test_features_at_has_no_look_ahead():
    closes = _predictable_series(400)
    i = 200
    f1 = wp.features_at(closes, i)
    mutated = list(closes)
    mutated[i + 1] = mutated[i + 1] * 1.5  # change a FUTURE bar
    mutated[-1] = mutated[-1] * 0.5
    f2 = wp.features_at(mutated, i)
    assert f1 == f2  # features at i must not depend on bars after i


def test_features_and_labels_basic():
    closes = _predictable_series(300)
    assert wp.features_at(closes, 10) is None  # too early
    f = wp.features_at(closes, 200)
    assert f is not None and len(f) == len(wp._RETURN_WINDOWS) + 4  # vol, ma_gap, high_dist, rsi
    assert wp.horizon_win([1.0, 1.1], 0, 5, 0.0) is None  # horizon past end
    assert wp.horizon_win([1.0, 1.0, 1.2], 0, 2, 0.0) == 1
    assert wp.horizon_win([1.0, 1.0, 0.8], 0, 2, 0.0) == 0


def test_walk_forward_reports_valid_metrics_and_skill_when_present():
    closes = _predictable_series(1400)
    rep = wp.walk_forward_win_prob(closes, horizon=21, train=300, test=60, step=120)
    assert rep.n_oos > 0
    assert rep.auc is not None and 0.0 <= rep.auc <= 1.0
    assert rep.brier is not None and 0.0 <= rep.brier <= 1.0
    assert 0.0 <= rep.base_rate <= 1.0
    assert rep.auc > 0.5  # predictable series -> genuine discrimination
    assert rep.has_skill is True
    assert rep.reliability and all(0.0 <= b["obs"] <= 1.0 for b in rep.reliability)


def test_walk_forward_on_random_walk_is_honest():
    closes = _random_walk(1400)
    rep = wp.walk_forward_win_prob(closes, horizon=21, train=300, test=60, step=120)
    # metrics still well-formed; we do NOT assert an edge on noise
    assert rep.n_oos > 0
    assert rep.auc is None or (0.0 <= rep.auc <= 1.0)


def test_predict_win_prob_range_and_degenerate():
    closes = _predictable_series(1000)
    p = wp.predict_win_prob(closes, horizon=21)
    assert p is not None and 0.0 <= p <= 1.0
    assert wp.predict_win_prob([100.0] * 50, horizon=21) is None  # too short


class _ScriptedModel:
    """Stands in for the classifier: hands out the given probabilities in order."""

    def __init__(self, probs):
        self._probs = iter(probs)

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = np.array([next(self._probs) for _ in range(len(X))])
        return np.column_stack([1.0 - p, p])


@pytest.mark.parametrize(
    "p_loss, n, horizon, labelled",
    [(0.1, 1790, 21, True), (0.6, 1790, 21, False), (0.1, 1300, 42, False)],
    ids=["beats_up_rate", "ranks_well_only", "too_few_windows"],
)
def test_label_needs_accuracy_beyond_the_up_rate(monkeypatch, p_loss, n, horizon, labelled):
    closes = list(100.0 * np.cumprod(1.0 + np.random.default_rng(3).normal(0.0005, 0.01, n)))
    bars = range(1008, n - horizon)
    wins = [wp.horizon_win(closes, i, horizon, 0.0) for i in bars]
    model = _ScriptedModel([0.9 if w else p_loss for w in wins])
    monkeypatch.setattr(wp, "_make_calibrated_classifier", lambda random_state=42: model)
    rep = wp.walk_forward_win_prob(closes, horizon, train=1008, test=252, step=252)
    # the known up-rate always says "up", so only the model can call a loss
    assert min(wp._known_up_rates(closes, bars, horizon, 0.0)) >= 0.5
    assert rep.auc >= 0.55
    assert rep.has_skill is labelled


def test_no_variation_in_the_advantage_earns_no_label():
    closes = [100.0 + i for i in range(1000)] + [1100.0 - i for i in range(400)]
    bars = range(1000, 1300)
    for q in (0.1, 0.9):  # always right / always wrong while the up-rate is always wrong
        assert wp._beats_up_rate(closes, bars, [q] * 300, [0] * 300, 21, 0.0) is False


def test_known_up_rate_ignores_outcomes_not_yet_closed():
    closes = _random_walk(400)
    rate = wp._known_up_rates(closes, [300], 21, 0.0)
    mutated = closes[:301] + [c * 5.0 for c in closes[301:]]
    assert wp._known_up_rates(mutated, [300], 21, 0.0) == rate
    assert rate == [np.mean([closes[k + 21] > closes[k] for k in range(280)])]
