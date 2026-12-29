"""Daily price panel: off by default, holdout gate before any provider call, survivorship-free rows, purge, CLI."""
from __future__ import annotations

import datetime
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import (
    basket_trial,
    daily_panel,
    feature_panel,
    month_end_returns,
    month_end_universe,
    sharadar_export,
    snapshot_purge,
    snapshot_store,
    tsmom_backtest,
    universe,
)
from ai_sema.cli import cli
from ai_sema.daily_panel import DailyPanelRefused, build_and_save, build_panel
from ai_sema.experiment_registry import ExperimentRegistry

PULLED_ON = datetime.date(2026, 10, 19)
DEAD_LAST = "2017-06-15"
SPLIT_DAY = pd.Timestamp("2017-03-01")
RECORDED_AT = "2026-10-15T00:00:00+00:00"


def _sep() -> pd.DataFrame:
    rows = []
    for day in pd.bdate_range("2017-01-02", "2018-01-31"):
        for i, ticker in enumerate(("KEEP", "DEAD", "SPLT")):
            if ticker == "DEAD" and day > pd.Timestamp(DEAD_LAST):
                continue
            unadj, adj = 10.0 + i, 10.0 + i
            if ticker == "SPLT":
                unadj, adj = (100.0, 50.0) if day < SPLIT_DAY else (50.5, 50.5)
            rows.append((ticker, day, unadj, unadj + 1, unadj - 1, unadj, unadj, 1000.0 + i, adj))
    return pd.DataFrame(rows, columns=["ticker", "date", *daily_panel.PRICE_COLUMNS])


def _tickers() -> pd.DataFrame:
    return pd.DataFrame(
        [("DEAD", "Y", DEAD_LAST), ("KEEP", "N", "2026-10-16"), ("SPLT", "N", None)],
        columns=list(daily_panel.META_COLUMNS),
    )


@pytest.fixture
def store(tmp_path, monkeypatch):
    monkeypatch.setenv(daily_panel.DAILY_PANEL_ENV, "1")
    monkeypatch.delenv("AI_SEMA_SNAPSHOT_PIN", raising=False)
    sep, calls = _sep(), {"window": [], "table": []}

    def fake_window(first, last):
        calls["window"].append((first, last))
        dates = sep["date"]
        return sep.loc[(dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))].reset_index(drop=True)

    def fake_table(table, /, **params):
        calls["table"].append((table, params))
        return _tickers()

    monkeypatch.setattr(sharadar_export, "fetch_window", fake_window)
    monkeypatch.setattr(universe, "_fetch_table", fake_table)
    return tmp_path / "snapshots", ExperimentRegistry(str(tmp_path / "reg.jsonl")), calls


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


def _build(store, start="2017-01-01", end="2017-12-31") -> pd.DataFrame:
    root, reg, _ = store
    name = build_and_save(start=start, end=end, root=root, registry=reg, pulled_on=PULLED_ON)
    return snapshot_store.load_snapshot(name, root)


def _refused(store, start, end) -> DailyPanelRefused:
    root, reg, _ = store
    with pytest.raises(DailyPanelRefused) as exc:
        build_and_save(start=start, end=end, root=root, registry=reg, pulled_on=PULLED_ON)
    return exc.value


def _no_calls(store) -> None:
    root, _, calls = store
    assert calls == {"window": [], "table": []}
    assert not root.exists() or not any(root.iterdir())


@pytest.mark.parametrize("value", [None, "", "  ", "0"])
def test_off_by_default_zero_calls(store, monkeypatch, value):
    if value is None:
        monkeypatch.delenv(daily_panel.DAILY_PANEL_ENV, raising=False)
    else:
        monkeypatch.setenv(daily_panel.DAILY_PANEL_ENV, value)
    assert _refused(store, "2017-01-01", "2017-12-31").reason == "panel-off"
    _no_calls(store)


@pytest.mark.parametrize("start,end", [("2017-1-01", "2017-12-31"), ("2017-12-31", "2017-01-01")])
def test_malformed_dates_refused(store, start, end):
    assert _refused(store, start, end).reason == "date-malformed"
    _no_calls(store)


@pytest.mark.parametrize("seed", ["empty", "basket-not-final", "other-final"])
def test_gate_refuses_without_basket_final(store, seed):
    _, reg, _ = store
    if seed == "basket-not-final":
        reg.append(_record(basket_trial.KIND))
    elif seed == "other-final":
        rid = reg.append(_record(tsmom_backtest.TREND_HYPOTHESIS))
        reg.record_final_evaluation(rid, "forward", {}, "fail", recorded_at=RECORDED_AT)
    exc = _refused(store, "2017-01-01", "2018-01-31")
    assert exc.reason == "holdout-locked"
    assert "2018-01-01" in exc.detail
    _no_calls(store)


def test_gate_lifted_by_basket_final(store):
    _, reg, calls = store
    rid = reg.append(_record(basket_trial.KIND))
    reg.record_final_evaluation(rid, "stock-momentum-basket-final", {}, "fail", recorded_at=RECORDED_AT)
    frame = _build(store, "2017-12-01", "2018-01-31")
    assert calls["window"] == [
        (datetime.date(2017, 12, 1), datetime.date(2017, 12, 31)),
        (datetime.date(2018, 1, 1), datetime.date(2018, 1, 31)),
    ]
    assert calls["table"] == [(daily_panel.TICKERS_TABLE, {"table": "SEP"})]
    assert frame.index.get_level_values("date").max() == pd.Timestamp("2018-01-31")


def test_end_2017_12_31_builds_without_final(store):
    frame = _build(store)
    assert frame.index.get_level_values("date").max() == pd.Timestamp("2017-12-29")
    assert frame.index.get_level_values("date").min() == pd.Timestamp("2017-01-02")


def test_delisted_name_kept_with_date(store):
    frame = _build(store)
    dead = frame.xs("DEAD", level="ticker")
    assert dead.index.max() == pd.Timestamp(DEAD_LAST)
    assert len(dead) == len(pd.bdate_range("2017-01-02", DEAD_LAST))
    assert (dead[daily_panel.DELISTING_COLUMN] == pd.Timestamp(DEAD_LAST)).all()
    assert frame.xs("KEEP", level="ticker")[daily_panel.DELISTING_COLUMN].isna().all()
    assert frame.xs("SPLT", level="ticker")[daily_panel.DELISTING_COLUMN].isna().all()


def test_split_adjusted_close_continuous(store):
    frame = _build(store)
    splt = frame.xs("SPLT", level="ticker")
    assert splt["closeunadj"].pct_change().loc[SPLIT_DAY] == pytest.approx(-0.495)
    assert splt["closeadj"].pct_change().loc[SPLIT_DAY] == pytest.approx(0.01, abs=1e-9)
    planted = _sep().query("ticker == 'SPLT' and date <= '2017-12-31'").set_index("date")["closeadj"]
    assert splt["closeadj"].tolist() == planted.tolist()


def test_columns_and_missing_column_refused(store):
    frame = _build(store)
    assert list(frame.columns) == [*daily_panel.PRICE_COLUMNS, daily_panel.DELISTING_COLUMN]
    assert tuple(frame.index.names) == daily_panel.INDEX_NAMES
    assert frame.index.is_monotonic_increasing
    start, end = datetime.date(2017, 1, 1), datetime.date(2017, 12, 31)
    with pytest.raises(DailyPanelRefused) as exc:
        build_panel(_sep().drop(columns=["open"]), _tickers(), start, end)
    assert exc.value.reason == "export-lacks-data"
    with pytest.raises(DailyPanelRefused) as exc:
        build_panel(_sep(), _tickers().drop(columns=["lastpricedate"]), start, end)
    assert exc.value.reason == "metadata-lacks-data"
    with pytest.raises(DailyPanelRefused) as exc:
        build_panel(_sep(), _tickers(), datetime.date(2019, 1, 1), datetime.date(2019, 12, 31))
    assert exc.value.reason == "no-data"


def test_saved_under_own_label_and_purged(store):
    root, reg, _ = store
    name = build_and_save(start="2017-01-01", end="2017-12-31", root=root, registry=reg, pulled_on=PULLED_ON)
    assert name.split(snapshot_store.NAME_SEPARATOR)[0] == daily_panel.SNAPSHOT_SOURCE == "us-daily-price-panel"
    assert snapshot_purge.PROVIDER_BY_SOURCE["us-daily-price-panel"] == snapshot_purge.SHARADAR
    result = CliRunner().invoke(cli, ["snapshot-purge", "--provider", "sharadar", "--store-root", str(root)])
    assert result.exit_code == 0, result.output
    assert snapshot_store.list_snapshots(root) == []


def test_month_end_builders_do_not_read_label(store):
    root, _, _ = store
    assert daily_panel.SNAPSHOT_SOURCE not in {
        month_end_universe.SNAPSHOT_SOURCE,
        month_end_returns.SNAPSHOT_SOURCE,
        feature_panel.SNAPSHOT_SOURCE,
    }
    _build(store)
    assert month_end_returns._newest(month_end_returns.SNAPSHOT_SOURCE, root) is None
    assert month_end_returns._newest(month_end_universe.SNAPSHOT_SOURCE, root) is None


def test_unknown_refusal_reason_rejected():
    with pytest.raises(ValueError):
        DailyPanelRefused("bogus", "detail")


def test_second_build_snapshot_exists(store):
    _build(store)
    assert _refused(store, "2017-01-01", "2017-12-31").reason == "snapshot-exists"


def test_cli_daily_panel(store, tmp_path: Path):
    root, reg, _ = store
    base = ["daily-panel", "--store-root", str(root), "--registry", reg.path]
    ok = CliRunner().invoke(cli, [*base, "--start", "2017-01-01", "--end", "2017-12-31"])
    assert ok.exit_code == 0, ok.output
    assert ok.output.startswith("saved ")
    refused = CliRunner().invoke(cli, [*base, "--start", "2017-01-01", "--end", "2018-01-31"])
    assert refused.exit_code == 2
    assert "daily-panel: holdout-locked" in refused.output
