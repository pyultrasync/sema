"""The composite-shadow stage: an unfitted equal-weight composite vs the momentum input, read-only."""

from __future__ import annotations

import ast
import datetime
import os
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import (
    composite_shadow,
    experiment_registry,
    feature_panel,
    month_end_returns,
    score_trainer,
    search_loop,
    snapshot_store,
    stock_momentum_basket,
    trial_count,
)
from ai_sema.cli import cli
from ai_sema.stock_momentum_basket import BasketConfig

TICKERS = ["A", "B", "C", "D", "E", "F"]
FORMATION = ["2018-01", "2018-02", "2018-03"]
REALISED = ["2018-02", "2018-03", "2018-04"]
RETURN_ROW = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]  # next-month return rises A..F
UP = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]  # ranks in the same order as RETURN_ROW
DOWN = list(reversed(UP))
REPO = Path(__file__).resolve().parents[1]


def _scores(rows: dict[str, list[float]], tickers=TICKERS) -> pd.Series:
    index = pd.MultiIndex.from_tuples([(m, t) for m in rows for t in tickers], names=["month", "ticker"])
    return pd.Series([v for m in rows for v in rows[m]], index=index, dtype="float64")


def _panel(returns: dict[str, list[float]], tickers=TICKERS) -> pd.DataFrame:
    """('return'|'delisted', 'stock', ticker) columns over realised months, as in test_learned_ranker_second_block._panel."""
    months = list(returns)
    cols = pd.MultiIndex.from_tuples([(month_end_returns.STOCK_ROLE, t) for t in tickers])
    rets = pd.DataFrame([returns[m] for m in months], index=months, columns=cols, dtype="float64")
    flags = pd.DataFrame(False, index=months, columns=cols)
    return pd.concat({"return": rets, "delisted": flags}, axis=1)


def _features(columns: dict[str, list[float]]) -> pd.DataFrame:
    """A (month, ticker) frame with every FEATURES column, the same row each formation month."""
    return pd.DataFrame(
        {name: _scores({m: columns[name] for m in FORMATION}) for name in feature_panel.FEATURES}
    )


def _below() -> pd.DataFrame:
    """Momentum orders returns exactly; every other signed input points the other way."""
    return _features({
        "momentum": UP, "reversal": UP, "volatility": UP, "drawdown": UP, "size_proxy": UP, "liquidity_proxy": UP,
    })


def _above() -> pd.DataFrame:
    """Momentum orders returns backwards; every other signed input points the right way."""
    return _features({
        "momentum": DOWN, "reversal": DOWN, "volatility": DOWN, "drawdown": UP, "size_proxy": DOWN,
        "liquidity_proxy": DOWN,
    })


def _returns() -> pd.DataFrame:
    return _panel({m: RETURN_ROW for m in REALISED})


def _save_store(root: Path) -> None:
    day = datetime.date(2018, 5, 1)
    snapshot_store.save_snapshot(_above(), source=feature_panel.SNAPSHOT_SOURCE, as_of=day, pulled_on=day, root=root)
    snapshot_store.save_snapshot(_returns(), source=month_end_returns.SNAPSHOT_SOURCE, as_of=day, pulled_on=day, root=root)


def _unset_settings(monkeypatch) -> None:
    for key in [k for k in os.environ if k.startswith("AI_SEMA_")]:
        monkeypatch.delenv(key)


def _check_output(output: str) -> None:
    for name, direction in composite_shadow.DIRECTIONS.items():
        assert f"input {name} direction {direction:+d}" in output
    assert "block: formation 2018-01..2026-09, returns to 2026-10" in output
    assert "composite mean rank correlation:" in output
    assert "momentum mean rank correlation:" in output
    assert f"stop rule: {composite_shadow.STOP_RULE}" in output
    assert f"scope: {composite_shadow.SCOPE}" in output
    verdicts = [line[len("verdict: "):] for line in output.splitlines() if line.startswith("verdict: ")]
    assert len(verdicts) == 1 and verdicts[0] in composite_shadow.VERDICTS


def test_command_runs_with_every_setting_unset(tmp_path, monkeypatch):
    _unset_settings(monkeypatch)
    _save_store(tmp_path)
    result = CliRunner().invoke(cli, ["composite-shadow", "--store-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    _check_output(result.output)


def test_directions_fixed():
    assert composite_shadow.DIRECTIONS == {
        "momentum": 1, "reversal": -1, "volatility": -1, "drawdown": 1, "size_proxy": -1, "liquidity_proxy": -1,
    }
    assert set(composite_shadow.DIRECTIONS) == set(feature_panel.FEATURES)
    assert len(composite_shadow.DIRECTIONS) == 6
    assert all(v in {1, -1} for v in composite_shadow.DIRECTIONS.values())


def test_block_reuses_second_block():
    assert composite_shadow.BLOCK is search_loop.SECOND_BLOCK
    assert composite_shadow.BLOCK == ("2018-01", "2026-09", "2018-01", "2026-10")


def test_reduced_composite_orders_as_frozen_rule():
    month = "2018-03"
    labels = [p.strftime("%Y-%m") for p in pd.period_range("2017-01", month, freq="M")]  # 15 months
    drift = {"A": 0.004, "B": -0.006, "C": 0.012, "D": 0.0, "E": 0.02, "F": -0.015}  # distinct 12-1 momenta
    data = {}
    for t in TICKERS:
        rets = [0.0] + [drift[t] + (0.01 if i % 2 else -0.01) for i in range(1, len(labels))]  # non-zero volatility
        closes, level = [], 100.0
        for r in rets:
            level *= 1 + r
            closes.append(level)
        data[("adj_close", month_end_returns.STOCK_ROLE, t)] = closes
        data[("return", month_end_returns.STOCK_ROLE, t)] = rets
        data[("delisted", month_end_returns.STOCK_ROLE, t)] = [False] * len(labels)
    panel = pd.DataFrame(data, index=labels)
    panel.columns = pd.MultiIndex.from_tuples(panel.columns)
    universe = pd.DataFrame([
        {"month": month, "ticker": t, "sector": f"S{i}", "close_unadj": 10.0 + i, "dollar_volume": 1e6 * (i + 1)}
        for i, t in enumerate(TICKERS)
    ])
    features = feature_panel.build_panel(universe, panel, [month])
    s = composite_shadow.composite(features, {"momentum": 1}).xs(month)
    ordered = sorted(s.index, key=lambda t: (-s[t], t))
    basket = stock_momentum_basket.build_basket(
        universe, panel, month, BasketConfig(top_n=6, name_cap=1.0, sector_cap=1.0), regime_gate=False
    )
    frozen = [t for t, _, _ in basket.baseline.holdings]
    assert len(frozen) == 6
    assert ordered == frozen


def test_verdict_rule():
    assert composite_shadow.verdict(0.1, 0.1) == "stop"
    assert composite_shadow.verdict(0.05, 0.1) == "stop"
    assert composite_shadow.verdict(float("nan"), 0.1) == "stop"
    assert composite_shadow.verdict(0.2, 0.1) == "continue"


def _assert_report(result) -> None:
    report = composite_shadow.render_report(result)
    assert f"stop rule: {composite_shadow.STOP_RULE}" in report
    assert f"scope: {composite_shadow.SCOPE}" in report


def test_fixture_below_gives_stop():
    result = composite_shadow.run_shadow(_below(), _returns())
    assert result.months == tuple(FORMATION)
    assert not result.composite_mean > result.momentum_mean
    assert result.verdict == "stop"
    _assert_report(result)


def test_fixture_above_gives_continue():
    result = composite_shadow.run_shadow(_above(), _returns())
    assert result.months == tuple(FORMATION)
    assert result.composite_mean > result.momentum_mean
    assert result.verdict == "continue"
    _assert_report(result)


def _no_score(*args, **kwargs):
    raise AssertionError("no score may be computed for a refused month")


@pytest.mark.parametrize("month", ["2012-12", "2013-01", "2015-06", "2017-12", "2026-10", "2027-01"])
def test_refuses_months_outside_block(month, tmp_path, monkeypatch):
    monkeypatch.setattr(composite_shadow, "composite", _no_score)
    monkeypatch.setattr(score_trainer, "holding_returns", _no_score)
    with pytest.raises(composite_shadow.ShadowRefused) as exc:
        composite_shadow.run_shadow(_above(), _returns(), months=[month])
    assert exc.value.reason == "window-crossing"
    if search_loop.SEALED_FIRST <= month <= search_loop.SEALED_LAST:
        assert "sealed" in str(exc.value)
    with pytest.raises(composite_shadow.ShadowRefused) as exc:
        composite_shadow.run_from_store(tmp_path / "empty", [month])
    assert exc.value.reason == "window-crossing"
    with pytest.raises(composite_shadow.ShadowRefused) as exc:
        composite_shadow.run_shadow(_above(), _returns(), months=["2018-1"])
    assert exc.value.reason == "month-malformed"


def test_registry_untouched(tmp_path, monkeypatch):
    source = REPO / "tests" / "fixtures" / "experiment_registry.jsonl"
    path = tmp_path / "registry.jsonl"
    path.write_bytes(source.read_bytes())
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(path))
    before_bytes = path.read_bytes()
    before = trial_count.count_trials([path]).totals
    _unset_settings(monkeypatch)
    store = tmp_path / "store"
    _save_store(store)
    result = CliRunner().invoke(cli, ["composite-shadow", "--store-root", str(store)])
    assert result.exit_code == 0, result.output
    _check_output(result.output)
    assert path.read_bytes() == before_bytes
    assert trial_count.count_trials([path]).totals == before


def test_module_reaches_no_writer():
    source = (REPO / "ai_sema" / "composite_shadow.py").read_text(encoding="utf-8")
    imported = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.ImportFrom) and node.module == "ai_sema":
            imported |= {alias.name for alias in node.names}
        elif isinstance(node, ast.ImportFrom) and (node.module or "").startswith("ai_sema."):
            imported.add(node.module.split(".")[1])
        elif isinstance(node, ast.Import):
            imported |= {a.name.split(".")[1] for a in node.names if a.name.startswith("ai_sema.")}
    assert imported <= {"feature_panel", "score_evaluator", "score_trainer", "search_loop"}
    for banned in ("append_trial", "ExperimentRegistry", "trial_count", "ledger", "tracker", "telegram_bot",
                   "os.environ", "getenv"):
        assert banned not in source, banned
