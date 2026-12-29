"""Month-end feature panel: offline, hand-computed ranks, no leakage, canonical bytes, holdout gate, purge, CLI."""
from __future__ import annotations

import datetime
import os
import socket
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import (
    basket_trial,
    feature_panel,
    month_end_returns,
    month_end_universe,
    snapshot_store,
    tsmom_backtest,
)
from ai_sema.cli import cli
from ai_sema.experiment_registry import ExperimentRegistry
from ai_sema.feature_panel import FeaturePanelRefused, build_and_save, build_panel

REPO_ROOT = Path(__file__).resolve().parent.parent
MONTHS = [p.strftime("%Y-%m") for p in pd.period_range("2016-11", "2018-02", freq="M")]
TICKERS = ("AAA", "BBB", "CCC", "DDD", "EEE")
DELISTED, DELIST_MONTH = "EEE", "2017-06"
PULLED_ON = datetime.date(2026, 10, 15)
INPUT_AS_OF = datetime.date(2018, 2, 28)
CUT = "2017-09"


def _universe() -> pd.DataFrame:
    rows = []
    for i, month in enumerate(MONTHS):
        for j, ticker in enumerate(TICKERS):
            if ticker == DELISTED and month > DELIST_MONTH:
                continue
            last = "2017-06-20" if ticker == DELISTED else ""
            rows.append((month, ticker, "Tech", 10.0 + (i * 3 + j * 5) % 13, 1e6 * (1 + (i + 2 * j) % 7), last))
    return pd.DataFrame(rows, columns=list(month_end_universe.COLUMNS))


def _panel() -> pd.DataFrame:
    cols = [(month_end_returns.STOCK_ROLE, t) for t in TICKERS] + list(month_end_returns.PROXY_ROLES)
    rets = pd.DataFrame(
        [[((i * 7 + j * 3) % 11 - 5) / 100 for j in range(len(cols))] for i in range(len(MONTHS))],
        index=MONTHS,
        columns=pd.MultiIndex.from_tuples(cols),
    )
    rets.iloc[0] = float("nan")
    closes = 100 * (1 + rets.fillna(0)).cumprod()
    delisted = pd.DataFrame(False, index=MONTHS, columns=rets.columns)
    stock = (month_end_returns.STOCK_ROLE, DELISTED)
    for frame in (rets, closes):
        frame.loc[frame.index > DELIST_MONTH, stock] = float("nan")
    delisted.loc[DELIST_MONTH, stock] = True
    return pd.concat(dict(zip(month_end_returns.FIELDS, (closes, rets, delisted))), axis=1)


def _save_inputs(root: Path, universe=None, panel=None) -> None:
    for frame, source in (
        (_universe() if universe is None else universe, month_end_universe.SNAPSHOT_SOURCE),
        (_panel() if panel is None else panel, month_end_returns.SNAPSHOT_SOURCE),
    ):
        snapshot_store.save_snapshot(frame, source=source, as_of=INPUT_AS_OF, pulled_on=PULLED_ON, root=root)


@pytest.fixture
def store(tmp_path):
    root = tmp_path / "snapshots"
    _save_inputs(root)
    return root, ExperimentRegistry(str(tmp_path / "reg.jsonl"))


def _held(root: Path) -> list[Path]:
    return sorted(root.glob(f"{feature_panel.SNAPSHOT_SOURCE}__*{snapshot_store.SNAPSHOT_SUFFIX}"))


def _upto(frame: pd.DataFrame, month: str) -> pd.DataFrame:
    return frame[frame.index.get_level_values("month") <= month]


def _record(hypothesis: str) -> dict:
    return {
        "hypothesis_id": hypothesis,
        "config_digest": "c" * 64,
        "data_snapshot_id": "snap",
        "repository_commit": "abc123",
        "metrics": {},
        "verdict": "fail",
        "format_version": 1,
    }


def test_build_offline_network_raises(store, monkeypatch):
    def refuse(*args, **kwargs):
        raise OSError("network disabled in test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    root, reg = store
    name = build_and_save(end_month="2017-12", root=root, registry=reg, pulled_on=PULLED_ON)
    assert name == f"{feature_panel.SNAPSHOT_SOURCE}__2017-12-31__{PULLED_ON.isoformat()}"
    frame = snapshot_store.load_snapshot(name, root)
    assert list(frame.columns) == list(feature_panel.FEATURES)
    assert list(frame.index.names) == list(feature_panel.INDEX_NAMES)
    assert frame.index.get_level_values("month").max() == "2017-12"


def test_ranks_hand_computed():
    window = [p.strftime("%Y-%m") for p in pd.period_range("2017-01", "2017-12", freq="M")]
    stock = month_end_returns.STOCK_ROLE
    rets = pd.DataFrame({"A": [0.01] * 12, "B": [0.02] * 11 + [0.01], "C": [0.0] * 12}, index=window)
    rets.loc["2017-03", "C"] = float("nan")
    rets.loc["2017-12", "C"] = 0.05
    closes = pd.DataFrame(
        {"A": [float(10 + k) for k in range(12)], "B": [20.0] * 11 + [15.0], "C": [30.0] * 12}, index=window
    )
    panel = pd.concat(
        {"adj_close": pd.concat({stock: closes}, axis=1), "return": pd.concat({stock: rets}, axis=1)}, axis=1
    )
    universe = pd.DataFrame(
        {"month": "2017-12", "ticker": ["C", "A", "B"], "close_unadj": [20.0, 10.0, 30.0],
         "dollar_volume": [1e6, 5e6, 5e6]}
    )
    frame = build_panel(universe, panel, ["2017-12"])
    nan = float("nan")
    expected = {
        "A": [0.5, 0.5, 0.5, 2.5 / 3, 1 / 3, 2.5 / 3],
        "B": [1.0, 0.5, 1.0, 1 / 3, 1.0, 2.5 / 3],
        "C": [nan, 1.0, nan, 2.5 / 3, 2 / 3, 1 / 3],
    }
    assert list(frame.index) == [("2017-12", t) for t in ("A", "B", "C")]
    for ticker, values in expected.items():
        assert frame.loc[("2017-12", ticker)].tolist() == pytest.approx(values, nan_ok=True)


def test_future_universe_change_no_effect():
    universe, panel = _universe(), _panel()
    later = universe["month"] > CUT
    altered = universe.copy()
    altered.loc[later, "close_unadj"] *= 7
    altered.loc[later, "dollar_volume"] = 1.0
    altered = pd.concat([altered[~(later & (altered["ticker"] == "AAA"))],
                         pd.DataFrame([("2017-11", "ZZZ", "Tech", 9.0, 2e6, "")], columns=universe.columns)])
    base = build_panel(universe, panel, MONTHS)
    changed = build_panel(altered, panel, MONTHS)
    pd.testing.assert_frame_equal(_upto(base, CUT), _upto(changed, CUT))
    assert not base.equals(changed)


def test_future_return_change_no_effect():
    universe, panel = _universe(), _panel()
    altered = panel.copy()
    later = altered.index > CUT
    for field in ("adj_close", "return"):
        altered.loc[later, field] = altered.loc[later, field].to_numpy() * -3 + 0.5
    altered.loc[later, "delisted"] = True
    base = build_panel(universe, panel, MONTHS)
    changed = build_panel(universe, altered, MONTHS)
    pd.testing.assert_frame_equal(_upto(base, CUT), _upto(changed, CUT))
    assert not base.equals(changed)


def test_delisting_change_no_effect():
    universe, panel = _universe(), _panel()
    moved = universe.assign(last_price_date="2016-12-01")
    flipped = panel.copy()
    flipped["delisted"] = ~flipped["delisted"].astype(bool)
    pd.testing.assert_frame_equal(build_panel(universe, panel, MONTHS), build_panel(moved, flipped, MONTHS))


_BUILD = (
    "import datetime, sys\n"
    "from pathlib import Path\n"
    "from ai_sema.experiment_registry import ExperimentRegistry\n"
    "from ai_sema.feature_panel import build_and_save\n"
    "root = Path(sys.argv[1])\n"
    "print(build_and_save(end_month='2017-12', root=root, registry=ExperimentRegistry(str(root / 'reg.jsonl')),"
    " pulled_on=datetime.date(2026, 10, 15)))\n"
)


def test_shuffled_rebuild_bytes_identical(tmp_path):
    universe, panel = _universe(), _panel()
    shuffled_panel = panel.sample(frac=1, random_state=11)
    shuffled_panel = shuffled_panel[list(shuffled_panel.columns[::-1])]
    inputs = {
        "plain": (universe, panel, "0"),
        "shuffled": (universe.sample(frac=1, random_state=5), shuffled_panel, "4242"),
    }
    held = {}
    for label, (u, p, seed) in inputs.items():
        root = tmp_path / label
        _save_inputs(root, u, p)
        env = {**os.environ, "PYTHONHASHSEED": seed}
        run = subprocess.run(
            [sys.executable, "-c", _BUILD, str(root)], cwd=REPO_ROOT, env=env, check=True,
            capture_output=True, text=True,
        )
        held[label] = (root / f"{run.stdout.strip()}{snapshot_store.SNAPSHOT_SUFFIX}").read_bytes()
    assert held["plain"] == held["shuffled"]


@pytest.mark.parametrize("entries", ["empty", "basket-not-final", "trend-final"])
def test_gate_refuses_without_basket_final(store, monkeypatch, entries):
    root, reg = store
    if entries == "basket-not-final":
        reg.append(_record(basket_trial.KIND))
    elif entries == "trend-final":
        rid = reg.append(_record(tsmom_backtest.TREND_HYPOTHESIS))
        reg.record_final_evaluation(rid, "forward", {}, "fail", recorded_at="2026-10-15T00:00:00+00:00")

    def no_listing(*args, **kwargs):
        raise AssertionError("snapshot store touched before the gate")

    monkeypatch.setattr(snapshot_store, "list_snapshots", no_listing)
    monkeypatch.setattr(snapshot_store, "load_snapshot", no_listing)
    with pytest.raises(FeaturePanelRefused) as exc:
        build_and_save(end_month="2018-01", root=root, registry=reg, pulled_on=PULLED_ON)
    assert exc.value.reason == "holdout-locked"
    assert _held(root) == []


def test_gate_unlocked_by_basket_final(store):
    root, reg = store
    assert build_and_save(end_month="2017-12", root=root, registry=reg, pulled_on=PULLED_ON)
    rid = reg.append(_record(basket_trial.KIND))
    reg.record_final_evaluation(rid, "stock-momentum-basket-final", {}, "fail", recorded_at="2026-10-15T00:00:00+00:00")
    name = build_and_save(end_month="2018-02", root=root, registry=reg, pulled_on=PULLED_ON)
    assert snapshot_store.load_snapshot(name, root).index.get_level_values("month").max() == "2018-02"


def test_unknown_refusal_reason_rejected():
    with pytest.raises(ValueError):
        FeaturePanelRefused("other", "x")


def test_purge_removes_feature_panel(store):
    root, reg = store
    name = build_and_save(end_month="2017-12", root=root, registry=reg, pulled_on=PULLED_ON)
    path = root / f"{name}{snapshot_store.SNAPSHOT_SUFFIX}"
    assert path.exists()
    run = CliRunner().invoke(cli, ["snapshot-purge", "--provider", "sharadar", "--store-root", str(root)])
    assert run.exit_code == 0, run.output
    assert not path.exists()


def test_cli_feature_panel(store):
    root, reg = store
    base = ["feature-panel", "--store-root", str(root), "--registry", reg.path]
    run = CliRunner().invoke(cli, base + ["--end-month", "2017-12"])
    assert run.exit_code == 0, run.output
    assert run.output.startswith(f"saved {feature_panel.SNAPSHOT_SOURCE}__")
    run = CliRunner().invoke(cli, base)
    assert run.exit_code == 2
    assert "month-malformed" in run.output
