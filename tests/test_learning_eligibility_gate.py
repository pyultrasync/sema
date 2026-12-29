"""Learning-track eligibility gate: one shared thirteen-month rule, off by default, recorded on saved results."""
from __future__ import annotations

import datetime
import hashlib

import numpy as np
import pandas as pd
import pytest

from ai_sema import (
    feature_panel,
    month_end_returns,
    month_end_universe,
    score_trainer,
    snapshot_store,
    stock_momentum_basket,
)
from ai_sema.experiment_registry import ExperimentRegistry

PANEL_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("1999-01", "2003-01", freq="M")]
MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2000-01", "2002-12", freq="M")]
SHORT_MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2001-06", "2002-05", freq="M")]
FULL = ("A", "B", "C", "D", "E")
SHORT = "SHORT"
TICKERS = (*FULL, SHORT)
MIN_TRAIN = 12
INPUT_AS_OF = datetime.date(2003, 1, 31)
PULLED_ON = datetime.date(2026, 10, 15)
# Captured by running the exact calls of test_off_path_identical_to_head on the code before this gate existed.
PANEL_DIGEST = "cdb87ce79746ab93cd327f73afa931ac5dfa3073a2dab5a0c964c26d3360592a"
SCORES_DIGEST = "e17e01e9e8b764ec0fe2566fb8a14c5a42d7ad861e11fefc53ac6b6e7c930818"


def _inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    """(universe, return panel): A-E have full history; SHORT has twelve months only."""
    rng = np.random.default_rng(0)
    role = month_end_returns.STOCK_ROLE
    rets = pd.DataFrame(rng.normal(0.01, 0.05, (len(PANEL_MONTHS), len(TICKERS))), index=PANEL_MONTHS, columns=list(TICKERS))
    closes = 100 * (1 + rets).cumprod()
    outside = ~rets.index.isin(SHORT_MONTHS)
    rets.loc[outside, SHORT] = float("nan")
    closes.loc[outside, SHORT] = float("nan")
    delisted = pd.DataFrame(False, index=PANEL_MONTHS, columns=list(TICKERS))
    frames = []
    for frame in (closes, rets, delisted):
        frame = frame.copy()
        frame.columns = pd.MultiIndex.from_tuples([(role, t) for t in TICKERS])
        frames.append(frame)
    panel = pd.concat(dict(zip(month_end_returns.FIELDS, frames)), axis=1)
    rows = [
        (month, ticker, float(rng.uniform(5, 100)), float(rng.uniform(1e5, 1e7)), "Tech" if ticker in ("A", "B", SHORT) else "Energy")
        for month in MONTHS
        for ticker in TICKERS
        if ticker != SHORT or month in SHORT_MONTHS
    ]
    universe = pd.DataFrame(rows, columns=["month", "ticker", "close_unadj", "dollar_volume", "sector"])
    return universe, panel


def _digest(frame: pd.DataFrame) -> str:
    return hashlib.sha256(frame.to_csv().encode()).hexdigest()


def _tickers(frame: pd.DataFrame) -> set[str]:
    return set(frame.index.get_level_values(1))


def test_full_history_matches_basket_exclusions():
    universe, panel = _inputs()
    month = "2002-03"
    names = set(universe.loc[universe["month"] == month, "ticker"])
    result = stock_momentum_basket.build_basket(universe, panel, month, stock_momentum_basket.BasketConfig())
    dropped = sorted(names - stock_momentum_basket.full_history(panel, month, names))
    assert dropped == [t for t, reason in result.excluded if reason == "insufficient-history"] == [SHORT]


def test_setting_default_off(monkeypatch):
    monkeypatch.delenv(feature_panel.ELIGIBILITY_ENV, raising=False)
    assert feature_panel.eligibility_setting() == feature_panel.UNIVERSE_RULE
    for value in ("1", "true", "ON"):
        monkeypatch.setenv(feature_panel.ELIGIBILITY_ENV, value)
        assert feature_panel.eligibility_setting() == feature_panel.BASKET_RULE
    for value in ("0", ""):
        monkeypatch.setenv(feature_panel.ELIGIBILITY_ENV, value)
        assert feature_panel.eligibility_setting() == feature_panel.UNIVERSE_RULE


def test_on_drops_short_name_from_training_and_scored_rows(monkeypatch):
    universe, panel = _inputs()
    gated = feature_panel.build_panel(universe, panel, MONTHS, eligibility=feature_panel.BASKET_RULE)
    assert SHORT not in _tickers(gated)
    assert _tickers(gated) == set(FULL)
    features = feature_panel.build_panel(universe, panel, MONTHS)
    assert SHORT in _tickers(features)
    seen = []
    original = score_trainer.labels

    def spy(frame, returns):
        seen.append(frame.index)
        return original(frame, returns)

    monkeypatch.setattr(score_trainer, "labels", spy)
    scores = score_trainer.build_scores(
        features,
        panel,
        min_train=MIN_TRAIN,
        config=score_trainer.training_config("ridge"),
        eligibility=feature_panel.BASKET_RULE,
    )
    assert len(seen) == 1
    assert SHORT not in set(seen[0].get_level_values(1))
    assert SHORT not in _tickers(scores)
    assert feature_panel.eligibility_rule(scores) == feature_panel.BASKET_RULE


def test_off_path_identical_to_head(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("the thirteen-month rule must not run while the setting is off")

    monkeypatch.setattr(stock_momentum_basket, "full_history", forbidden)
    universe, panel = _inputs()
    features = feature_panel.build_panel(universe, panel, MONTHS)
    assert _digest(features) == PANEL_DIGEST
    scores = score_trainer.build_scores(
        features, panel, min_train=MIN_TRAIN, config=score_trainer.training_config("ridge")
    )
    assert _digest(scores.round(6)) == SCORES_DIGEST


@pytest.mark.parametrize(("value", "rule_name"), [(None, "UNIVERSE_RULE"), ("1", "BASKET_RULE")])
def test_saved_artefacts_record_rule(tmp_path, monkeypatch, value, rule_name):
    expected = getattr(feature_panel, rule_name)
    if value is None:
        monkeypatch.delenv(feature_panel.ELIGIBILITY_ENV, raising=False)
    else:
        monkeypatch.setenv(feature_panel.ELIGIBILITY_ENV, value)
    universe, panel = _inputs()
    for frame, source in (
        (universe, month_end_universe.SNAPSHOT_SOURCE),
        (panel, month_end_returns.SNAPSHOT_SOURCE),
    ):
        snapshot_store.save_snapshot(frame, source=source, as_of=INPUT_AS_OF, pulled_on=PULLED_ON, root=tmp_path)
    features_name = feature_panel.build_and_save(
        end_month="2002-12", root=tmp_path, registry=ExperimentRegistry(str(tmp_path / "r.jsonl"))
    )
    scores_name = score_trainer.build_and_save(end_month="2002-12", root=tmp_path, min_train=MIN_TRAIN)
    for name in (features_name, scores_name):
        saved = snapshot_store.load_snapshot(name, tmp_path)
        assert feature_panel.eligibility_rule(saved) == expected
        assert (SHORT in _tickers(saved)) == (expected == feature_panel.UNIVERSE_RULE)


def test_pre_change_artefacts_read_as_old_rule(tmp_path):
    index = pd.MultiIndex.from_product([MONTHS[:2], FULL], names=list(feature_panel.INDEX_NAMES))
    old = {
        feature_panel.SNAPSHOT_SOURCE: pd.DataFrame(0.5, index=index, columns=list(feature_panel.FEATURES)),
        score_trainer.SNAPSHOT_SOURCE: pd.DataFrame(0.5, index=index, columns=list(score_trainer.FAMILIES)),
    }
    for source, frame in old.items():
        assert frame.attrs == {}
        name = snapshot_store.save_snapshot(frame, source=source, as_of=INPUT_AS_OF, pulled_on=PULLED_ON, root=tmp_path)
        loaded = snapshot_store.load_snapshot(name, tmp_path)
        assert loaded.attrs == {}
        assert feature_panel.eligibility_rule(loaded) == feature_panel.UNIVERSE_RULE
    bogus = old[feature_panel.SNAPSHOT_SOURCE].copy()
    bogus.attrs[feature_panel.ELIGIBILITY_ATTR] = "bogus"
    with pytest.raises(ValueError, match="unknown eligibility rule"):
        feature_panel.eligibility_rule(bogus)
