"""The learned-ranker second search block: off by default, separate from the first, sealed and capped under any setting."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from ai_sema import (
    experiment_registry,
    month_end_returns,
    score_evaluator,
    score_trainer,
    search_loop,
)

TICKERS = ["A", "B", "C", "D"]
LR = score_trainer.LEARNED_RANKER_HYPOTHESIS
SEARCH = search_loop.SEARCH_HYPOTHESIS
ENV = score_trainer.SECOND_BLOCK_ENV
SCORE_ROW = [4.0, 3.0, 2.0, 1.0]
RETURN_ROW = [0.04, 0.02, 0.01, -0.02]


@pytest.fixture(autouse=True)
def _setting_absent(monkeypatch):
    monkeypatch.delenv(ENV, raising=False)


def _scores(rows: dict[str, list[float]], tickers=TICKERS) -> pd.Series:
    index = pd.MultiIndex.from_tuples([(m, t) for m in rows for t in tickers], names=["month", "ticker"])
    return pd.Series([v for m in rows for v in rows[m]], index=index, dtype="float64")


def _panel(returns: dict[str, list[float]], tickers=TICKERS) -> pd.DataFrame:
    """('return'|'delisted', 'stock', ticker) columns over realised months, as in test_score_evaluator._panel."""
    months = list(returns)
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in tickers])
    rets = pd.DataFrame([returns[m] for m in months], index=months, columns=cols, dtype="float64")
    flags = pd.DataFrame(False, index=months, columns=cols)
    return pd.concat({"return": rets, "delisted": flags}, axis=1)


def _months(first: str, last: str) -> list[str]:
    return [p.strftime("%Y-%m") for p in pd.period_range(first, last, freq="M")]


def _features(months) -> pd.DataFrame:
    return _scores({m: SCORE_ROW for m in months}).to_frame("momentum")


def _set(monkeypatch, value) -> None:
    if value is not None:
        monkeypatch.setenv(ENV, value)


def _cap_refused(months, hypothesis) -> None:
    with pytest.raises(score_trainer.ScoreTrainerRefused) as exc:
        score_trainer.check_cap(months, hypothesis=hypothesis)
    assert exc.value.reason == "cap-crossing"


def _window_refused(hypothesis, **months) -> str:
    with pytest.raises(search_loop.SearchWindowRefused) as exc:
        search_loop.check_window(hypothesis=hypothesis, **months)
    assert exc.value.reason == "window-crossing"
    return str(exc.value)


def test_absent_setting_keeps_todays_refusals(monkeypatch):
    for value in (None, ""):
        _set(monkeypatch, value)
        for h in (None, SEARCH, LR):
            _cap_refused(["2017-12"], h)
        for h in (SEARCH, LR):
            _window_refused(h, return_months=["2013-01"])
            _window_refused(h, formation_months=["2012-12"])
            assert search_loop.search_window(h) == search_loop.FIRST_BLOCK
        assert score_trainer.second_block_open(LR) is False


def test_setting_opens_separate_second_block(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    assert search_loop.search_window(LR) == search_loop.SECOND_BLOCK == ("2018-01", "2026-09", "2018-01", "2026-10")
    search_loop.check_window(["2018-01", "2026-09"], ["2018-01", "2026-10"], hypothesis=LR)
    score_trainer.check_cap(["2018-01", "2026-09"], hypothesis=LR)
    _window_refused(LR, formation_months=["2004-01"])
    _window_refused(LR, formation_months=["2012-11"])
    _window_refused(LR, return_months=["2012-12"])
    every = _months("2002-01", "2027-06")
    features, panel = search_loop.window_inputs(
        _features(every), _panel({m: RETURN_ROW for m in every}), hypothesis=LR
    )
    assert sorted(set(features.index.get_level_values(0))) == _months("2018-01", "2026-09")
    assert list(panel.index) == _months("2018-01", "2026-10")
    result = score_evaluator.evaluate(
        _scores({"2026-09": SCORE_ROW}), _panel({"2026-10": RETURN_ROW}), top_n=2, hypothesis=LR
    )
    assert list(result.rank_correlation.index) == ["2026-09"]
    assert np.isfinite(result.rank_correlation_mean)


@pytest.mark.parametrize("value", [None, "1"])
@pytest.mark.parametrize("hypothesis", [SEARCH, LR])
def test_seal_refused_under_both_states(monkeypatch, value, hypothesis):
    _set(monkeypatch, value)
    for m in ("2013-01", "2015-06", "2017-12"):
        assert "sealed" in _window_refused(hypothesis, formation_months=[m])
        assert "sealed" in _window_refused(hypothesis, return_months=[m])
    if value == "1":
        _cap_refused(["2017-11"], LR)


@pytest.mark.parametrize("value", [None, "1"])
def test_ceiling_refused_under_both_states(monkeypatch, value):
    _set(monkeypatch, value)
    for m in ("2026-11", "2027-10"):
        for h in (SEARCH, LR):
            _window_refused(h, formation_months=[m])
            _window_refused(h, return_months=[m])
    for h in (None, SEARCH, LR):
        _cap_refused(["2026-10"], h)
    with pytest.raises(score_evaluator.EvaluationRefused) as exc:
        score_evaluator.evaluate(
            _scores({"2026-10": SCORE_ROW}), _panel({"2026-11": RETURN_ROW}), top_n=2, hypothesis=LR
        )
    assert exc.value.reason == "cap-crossing"


def test_other_hypotheses_refused_second_block(monkeypatch):
    monkeypatch.setenv(ENV, "1")
    for h in (None, SEARCH, "stock-momentum-basket", "tsmom-backtest"):
        assert score_trainer.second_block_open(h) is False
        _cap_refused(["2018-01"], h)
        if h is not None:
            _window_refused(h, formation_months=["2018-01"])


@pytest.mark.parametrize("value", ["2", "maybe", "onn", "enable"])
def test_malformed_setting_refused(monkeypatch, value):
    monkeypatch.setenv(ENV, value)
    with pytest.raises(score_trainer.ScoreTrainerRefused) as trainer:
        score_trainer.second_block_open(LR)
    assert trainer.value.reason == "setting-invalid"
    with pytest.raises(search_loop.SearchRefused) as search:
        search_loop.check_window(formation_months=["2004-01"])
    assert search.value.reason == "setting-invalid"
    with pytest.raises(score_evaluator.EvaluationRefused) as evaluation:
        score_evaluator.evaluate(
            _scores({"2026-09": SCORE_ROW}), _panel({"2026-10": RETURN_ROW}), top_n=2, hypothesis=LR
        )
    assert evaluation.value.reason == "setting-invalid"
    score_trainer.check_cap(["2017-11"])
    for on in ("1", "true", " YES ", "on"):
        monkeypatch.setenv(ENV, on)
        assert score_trainer.second_block_open(LR) is True
    for off in ("0", "false", "no", "off", ""):
        monkeypatch.setenv(ENV, off)
        assert score_trainer.second_block_open(LR) is False


def test_run_search_threads_hypothesis(tmp_path, monkeypatch):
    monkeypatch.setenv(search_loop.SEARCH_ENV, "1")
    monkeypatch.setenv(ENV, "1")
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(tmp_path / "default.jsonl"))
    seen = []

    def stub(*args, **kwargs):
        seen.append(kwargs["hypothesis"])
        raise RuntimeError("sentinel")

    monkeypatch.setattr(score_trainer, "build_scores", stub)
    registry_path = tmp_path / "t.jsonl"
    with pytest.raises(RuntimeError, match="sentinel"):
        search_loop.run_search(
            _features(_months("2018-01", "2018-03")),
            _panel({m: RETURN_ROW for m in _months("2018-01", "2018-04")}),
            experiment_registry.ExperimentRegistry(str(registry_path)),
            [score_trainer.training_config("ridge", features=("momentum",))],
            data_snapshot_id="x",
            repository_commit="y",
            hypothesis=LR,
        )
    assert seen == [LR]
    assert not registry_path.exists()
