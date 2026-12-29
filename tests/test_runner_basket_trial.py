"""Hermetic tests for the stock-momentum-basket development trial through the experiment runner."""

import dataclasses
import datetime
import json
import math
import random
import socket

import pandas as pd
import pytest

from ai_sema import (
    basket_trial,
    experiment_runner,
    holdout,
    market_data,
    month_end_returns,
    month_end_universe,
    snapshot_store,
    tsmom,
    tsmom_backtest,
    universe,
)
from ai_sema import stock_momentum_basket as smb
from ai_sema.experiment_registry import (
    ExperimentRecord,
    ExperimentRegistry,
    canonical_digest,
)

RequestRefused = experiment_runner.RequestRefused
LABELS = list(pd.period_range("2004-01", "2007-12", freq="M").strftime("%Y-%m"))
SECTORS = {
    "AAA": "Tech", "BBB": "Tech", "CCC": "Tech", "DDD": "Tech",
    "EEE": "Energy", "FFF": "Energy", "GGG": "Energy",
    "HHH": "Health", "III": "Health", "JJJ": "Health",
}
CONFIG = {"top_n": 5, "name_cap": 0.3, "sector_cap": 0.6, "cost_bps": 10, "delisting_haircut": -0.3}


def _forbidden(name):
    def _raise(*args, **kwargs):
        raise AssertionError(f"{name} must not be called")

    return _raise


@pytest.fixture(autouse=True)
def sealed(monkeypatch):
    monkeypatch.setattr(universe, "_fetch_table", _forbidden("universe._fetch_table"))
    monkeypatch.setattr(market_data, "_download_history", _forbidden("market_data._download_history"))
    monkeypatch.setattr(market_data, "_sharadar_fetch", _forbidden("market_data._sharadar_fetch"))
    monkeypatch.setattr(socket.socket, "connect", _forbidden("socket.socket.connect"))


def _prices() -> dict[str, list[float]]:
    return {
        t: [100.0 * math.exp(0.005 * (i + 1) * k + (0.01 + 0.004 * i) * math.sin(k + i)) for k in range(len(LABELS))]
        for i, t in enumerate(sorted(SECTORS))
    }


def _panel(prices=None) -> pd.DataFrame:
    prices = _prices() if prices is None else prices
    columns = pd.MultiIndex.from_tuples(
        [(month_end_returns.STOCK_ROLE, t) for t in sorted(prices)] + list(month_end_returns.PROXY_ROLES)
    )
    adj = pd.DataFrame(index=LABELS, columns=columns, dtype=float)
    for t, values in prices.items():
        adj[(month_end_returns.STOCK_ROLE, t)] = values
    rising = [200.0 + k for k in range(len(LABELS))]
    for role in month_end_returns.PROXY_ROLES:
        adj[role] = rising
    returns = adj / adj.shift(1) - 1
    delisted = pd.DataFrame(False, index=LABELS, columns=columns)
    return pd.concat(dict(zip(month_end_returns.FIELDS, (adj, returns, delisted))), axis=1)


def _universe(members=None) -> pd.DataFrame:
    members = members or {m: sorted(SECTORS) for m in LABELS}
    rows = [
        {"month": m, "ticker": t, "sector": SECTORS[t], "close_unadj": 50.0, "dollar_volume": 5e6, "last_price_date": ""}
        for m in sorted(members) for t in members[m]
    ]
    return pd.DataFrame(rows, columns=list(month_end_universe.COLUMNS))


def _save(root, universe_frame=None, panel=None):
    day = datetime.date(2008, 1, 15)
    as_of = datetime.date(2007, 12, 31)
    u = snapshot_store.save_snapshot(
        _universe() if universe_frame is None else universe_frame,
        source=month_end_universe.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=day, root=root,
    )
    p = snapshot_store.save_snapshot(
        _panel() if panel is None else panel,
        source=month_end_returns.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=day, root=root,
    )
    return u, p


def _request(tmp_path, names, **over):
    body = {
        "kind": smb.HYPOTHESIS, "universe_snapshot": names[0], "panel_snapshot": names[1],
        "start": "2006-01-01", "end": "2007-06-30", "config": dict(CONFIG), "trials": 3,
    }
    body.update(over)
    path = tmp_path / "request.json"
    path.write_text(json.dumps(body))
    return path


def _registry(tmp_path):
    return ExperimentRegistry(str(tmp_path / "reg.jsonl"))


def _run(tmp_path, req):
    return experiment_runner.run_request(
        req,
        snapshot_root=tmp_path / "snaps",
        registry=_registry(tmp_path),
        holdout_policy_path=holdout.DEFAULT_POLICY_PATH,
        commit_reader=lambda: "abc123",
    )


def _refusal(tmp_path, req):
    with pytest.raises(RequestRefused) as info:
        _run(tmp_path, req)
    assert not (tmp_path / "reg.jsonl").exists()
    return info.value


def _config(**over):
    return basket_trial.parse_config({**CONFIG, **over})


def test_basket_trial_through_runner_writes_one_record(tmp_path):
    names = _save(tmp_path / "snaps")
    record_id = _run(tmp_path, _request(tmp_path, names))
    records = _registry(tmp_path).records()
    assert len(records) == 1
    rec = records[0]
    assert rec.record_id == record_id
    assert rec.hypothesis_id == smb.HYPOTHESIS
    assert rec.data_snapshot_id == f"{names[0]}+{names[1]}"
    for key in ("net_return", "turnover", "net_returns", "benchmark_returns", "months"):
        assert key in rec.metrics
    assert rec.metrics["trials"] == 3
    assert len(rec.metrics["months"]) == len(basket_trial.realised_months("2006-01-01", "2007-06-30")) == 18
    assert any(w != 0 for w in rec.metrics["turnover"])


def test_delisted_holding_returns_haircut():
    panel = _panel()
    config = _config(top_n=1, name_cap=1.0, sector_cap=1.0, delisting_haircut=-0.4)
    month = "2007-03"
    [before] = basket_trial.walk_forward(_universe(), panel, [month], config)
    [(ticker, _)] = before.weights
    panel[("delisted", month_end_returns.STOCK_ROLE, ticker)] = False
    panel.loc[month, ("delisted", month_end_returns.STOCK_ROLE, ticker)] = True
    [step] = basket_trial.walk_forward(_universe(), panel, [month], config)
    assert step.weights == ((ticker, pytest.approx(1.0)),)
    assert step.gross_return == pytest.approx(-0.4)


def test_higher_cost_never_raises_net_return(tmp_path):
    names = _save(tmp_path / "snaps")
    _run(tmp_path, _request(tmp_path, names, config={**CONFIG, "cost_bps": 0}))
    _run(tmp_path, _request(tmp_path, names, config={**CONFIG, "cost_bps": 50}))
    free, costly = _registry(tmp_path).records()
    assert costly.metrics["net_return"] <= free.metrics["net_return"]


def test_benchmark_matches_eligible_universe():
    members = {m: sorted(SECTORS)[k % 3:] for k, m in enumerate(LABELS)}
    universe_frame = _universe(members)
    months = basket_trial.realised_months("2006-01-01", "2006-06-30")
    steps = basket_trial.walk_forward(universe_frame, _panel(), months, _config())
    assert len({s.benchmark_names for s in steps}) > 1
    for step in steps:
        expected = universe_frame.loc[universe_frame["month"] == step.formation, "ticker"]
        assert step.benchmark_names == tuple(sorted(expected))


def test_no_look_ahead():
    month = "2006-09"
    base = basket_trial.walk_forward(_universe(), _panel(), [month], _config())
    altered = _panel()
    for t in SECTORS:
        altered.loc[month, ("adj_close", month_end_returns.STOCK_ROLE, t)] *= 3.0
        altered.loc[month, ("return", month_end_returns.STOCK_ROLE, t)] = -0.9
    later = basket_trial.walk_forward(_universe(), altered, [month], _config())
    assert later[0].weights == base[0].weights
    assert later[0].gross_return != base[0].gross_return


@pytest.mark.parametrize(
    "window,forward",
    [(("2017-06-01", "2018-01-31"), False), (("2026-11-01", "2026-11-30"), True)],
)
def test_basket_holdout_crossing_refused(tmp_path, monkeypatch, window, forward):
    req = _request(tmp_path, ("x", "y"), start=window[0], end=window[1])
    monkeypatch.setattr(snapshot_store, "list_snapshots", _forbidden("snapshot_store.list_snapshots"))
    monkeypatch.setattr(snapshot_store, "load_snapshot", _forbidden("snapshot_store.load_snapshot"))
    monkeypatch.setattr(basket_trial, "walk_forward", _forbidden("basket_trial.walk_forward"))
    exc = _refusal(tmp_path, req)
    assert exc.reason == "holdout-crossing"
    if forward:
        assert "forward" in exc.detail


def _drop_trials(path):
    body = json.loads(path.read_text())
    del body["trials"]
    path.write_text(json.dumps(body))
    return path


MALFORMED = {
    "extra-config-key": lambda t: _request(t, ("x", "y"), config={**CONFIG, "budget": 1.0}),
    "top-n-bool": lambda t: _request(t, ("x", "y"), config={**CONFIG, "top_n": True}),
    "haircut-positive": lambda t: _request(t, ("x", "y"), config={**CONFIG, "delisting_haircut": 0.5}),
    "cost-negative": lambda t: _request(t, ("x", "y"), config={**CONFIG, "cost_bps": -1}),
    "trials-zero": lambda t: _request(t, ("x", "y"), trials=0),
    "trials-missing": lambda t: _drop_trials(_request(t, ("x", "y"))),
}


@pytest.mark.parametrize("case", sorted(MALFORMED))
def test_basket_request_malformed(tmp_path, case):
    assert _refusal(tmp_path, MALFORMED[case](tmp_path)).reason == "request-malformed"


def test_basket_wrong_source_snapshot_refused(tmp_path):
    u, p = _save(tmp_path / "snaps")
    assert _refusal(tmp_path, _request(tmp_path, (p, u))).reason == "snapshot-missing"


def test_basket_snapshot_lacking_month_refused(tmp_path):
    names = _save(tmp_path / "snaps", panel=_panel().drop(index="2006-04"))
    assert _refusal(tmp_path, _request(tmp_path, names)).reason == "snapshot-lacks-data"


def test_trend_record_shape_unchanged(tmp_path):
    index = [f"{2010 + i // 12}-{i % 12 + 1:02d}" for i in range(36)]
    frame = pd.DataFrame(
        {etf: [100 * (1 + 0.01 * i * (j + 1)) for i in range(36)] for j, etf in enumerate(tsmom.TSMOM_ETFS)},
        index=index,
    )
    name = snapshot_store.save_snapshot(
        frame, source="tsmom-panel", as_of=datetime.date(2012, 12, 31),
        pulled_on=datetime.date(2013, 1, 1), root=tmp_path / "snaps",
    )
    path = tmp_path / "request.json"
    body = {"kind": experiment_runner.TREND_KIND, "snapshot": name, "start": "2010-01-01", "end": "2012-12-31"}
    path.write_text(json.dumps(body))
    _run(tmp_path, path)
    [rec] = _registry(tmp_path).records()
    assert set(rec.to_dict()) == {f.name for f in dataclasses.fields(ExperimentRecord)}
    assert len(rec.to_dict()) == 7
    assert rec.hypothesis_id == experiment_runner.TREND_KIND
    assert rec.config_digest == canonical_digest(
        {"kind": experiment_runner.TREND_KIND, "start": "2010-01-01", "end": "2012-12-31", "etfs": list(tsmom.TSMOM_ETFS)}
    )
    panel = {etf: [float(v) for v in frame[etf]] for etf in tsmom.TSMOM_ETFS}
    assert set(rec.metrics) == set(tsmom_backtest.backtest_stats(panel))


EVIDENCE_KEYS = ("sharpe", "max_drawdown", "excess_vs_equal_weight", "deflated_p_value") + tuple(
    f"excess_vs_{r}" for r, _ in month_end_returns.PROXY_ROLES
)
SHUFFLE_SEED = 0
SHUFFLE_EXCESS_TOLERANCE = 0.15


def test_sharpe_hand_computed():
    # mean 0.01, sample sd sqrt(0.001/3), *sqrt(12)
    assert basket_trial.annualised_sharpe([0.02, -0.01, 0.03, 0.00]) == pytest.approx(1.8973666, rel=1e-6)


def test_max_drawdown_hand_computed():
    # peak 1.1, trough 0.8316
    assert basket_trial.max_drawdown([0.10, -0.20, 0.05, -0.10, 0.30]) == pytest.approx(0.244)


def test_metric_degenerate_cases():
    assert basket_trial.annualised_sharpe([0.01] * 6) == 0.0
    assert basket_trial.annualised_sharpe([0.02]) == 0.0
    assert basket_trial.max_drawdown([0.01, 0.02, 0.03]) == 0.0
    assert basket_trial.deflated_p_value([0.01] * 6, 1) == pytest.approx(0.5)
    assert basket_trial.deflated_p_value([0.01] * 6, 5) == pytest.approx(0.96875)
    with pytest.raises(ValueError):
        basket_trial.deflated_p_value([0.01] * 6, 0)


def test_record_carries_evidence_metrics(tmp_path):
    names = _save(tmp_path / "snaps")
    _run(tmp_path, _request(tmp_path, names))
    [rec] = _registry(tmp_path).records()
    m = rec.metrics
    for key in EVIDENCE_KEYS:
        assert type(m[key]) is float
        assert math.isfinite(m[key])
    assert m["excess_vs_equal_weight"] == pytest.approx(
        basket_trial.compounded_return(m["net_returns"]) - basket_trial.compounded_return(m["benchmark_returns"])
    )


def test_deflated_significance_monotone_in_trials(tmp_path):
    names = _save(tmp_path / "snaps")
    for trials in (1, 3, 10, 100):
        _run(tmp_path, _request(tmp_path, names, trials=trials))
    records = _registry(tmp_path).records()
    assert len(records) == 4
    assert all(r.metrics["net_returns"] == records[0].metrics["net_returns"] for r in records)
    p = [r.metrics["deflated_p_value"] for r in records]
    assert all(p[i] <= p[i + 1] for i in range(len(p) - 1))


def test_missing_proxy_return_refused(tmp_path):
    panel = _panel()
    panel.loc["2006-03", ("return",) + month_end_returns.PROXY_ROLES[0]] = float("nan")
    names = _save(tmp_path / "snaps", panel=panel)
    assert _refusal(tmp_path, _request(tmp_path, names)).reason == "snapshot-lacks-data"


def test_shuffled_returns_excess_near_zero(tmp_path):
    names = [f"N{i:02d}" for i in range(60)]
    sectors = {n: f"S{i % 6}" for i, n in enumerate(names)}
    rng = random.Random(SHUFFLE_SEED)
    base = [rng.gauss(0.01, 0.03) for _ in names]
    monthly = [[0.0] * len(names)] + [rng.sample(base, len(base)) for _ in LABELS[1:]]
    prices = {}
    for j, n in enumerate(names):
        level, series = 100.0, []
        for row in monthly:
            level *= 1 + row[j]
            series.append(level)
        prices[n] = series
    rows = [
        {"month": m, "ticker": n, "sector": sectors[n], "close_unadj": 50.0, "dollar_volume": 5e6, "last_price_date": ""}
        for m in LABELS for n in names
    ]
    universe_frame = pd.DataFrame(rows, columns=list(month_end_universe.COLUMNS))
    names_saved = _save(tmp_path / "snaps", universe_frame=universe_frame, panel=_panel(prices))
    config = {"top_n": 20, "name_cap": 0.1, "sector_cap": 0.5, "cost_bps": 0, "delisting_haircut": -0.3}
    _run(tmp_path, _request(tmp_path, names_saved, start="2006-01-01", end="2007-12-31", config=config))
    [rec] = _registry(tmp_path).records()
    assert abs(rec.metrics["excess_vs_equal_weight"]) <= SHUFFLE_EXCESS_TOLERANCE


PIN_STEPS = (0.03, -0.02, 0.05, -0.04, 0.01, 0.02, -0.01, 0.04)
PIN_CONFIG_DIGEST = "d94da91a80a65e364932663c2013705a6900a5828ff65cf9dee2c41182ad2870"
PIN_METRICS_DIGEST = "75440a86fb9779ed09aea578319db2909e68bfb9ba0b5c8df73ef860f63196cf"
PIN_DEFLATED_P = 1.060060327094811e-12


def _exact_prices() -> dict[str, list[float]]:
    prices = {}
    for i, t in enumerate(sorted(SECTORS)):
        level, series = 100.0, []
        for k in range(len(LABELS)):
            level *= 1 + PIN_STEPS[(3 * i + k) % 8] + 0.001 * i
            series.append(level)
        prices[t] = series
    return prices


def test_request_without_new_settings_matches_pin(tmp_path):
    names = _save(tmp_path / "snaps", panel=_panel(_exact_prices()))
    _run(tmp_path, _request(tmp_path, names))
    [rec] = _registry(tmp_path).records()
    assert rec.config_digest == PIN_CONFIG_DIGEST
    rest = {k: v for k, v in rec.metrics.items() if k != "deflated_p_value"}
    assert canonical_digest(rest) == PIN_METRICS_DIGEST
    assert rec.metrics["deflated_p_value"] == pytest.approx(PIN_DEFLATED_P, rel=1e-9)


def test_explicit_gate_on_digests_as_omitted(tmp_path):
    records = []
    for sub, config in (("omitted", CONFIG), ("explicit", {**CONFIG, "regime_gate": True})):
        root = tmp_path / sub
        names = _save(root / "snaps")
        _run(root, _request(root, names, config=config))
        [rec] = _registry(root).records()
        records.append(rec)
    assert records[0].config_digest == records[1].config_digest
    assert records[0].metrics == records[1].metrics


def test_floor_excludes_low_volume_names_from_basket_and_benchmark():
    assert basket_trial.DOLLAR_VOLUME_COLUMN in month_end_universe.COLUMNS
    liquid = ("AAA", "BBB", "CCC", "DDD", "EEE")
    frame = _universe()
    frame["dollar_volume"] = [2e7 if t in liquid else 3e6 for t in frame["ticker"]]
    months = basket_trial.realised_months("2006-01-01", "2006-06-30")
    base = dict(top_n=10, name_cap=1.0, sector_cap=1.0)
    unfloored = basket_trial.walk_forward(frame, _panel(), months, _config(**base))
    assert any(t not in liquid for s in unfloored for t, _ in s.weights)
    floored = basket_trial.walk_forward(frame, _panel(), months, _config(**base, min_dollar_volume=5e6))
    for step in floored:
        assert {t for t, _ in step.weights} <= set(liquid)
        assert step.benchmark_names == liquid


def test_gate_off_holds_basket_in_closed_months():
    panel = _panel()
    panel.loc[panel.index >= "2006-06", smb.INDEX_COLUMN] = 150.0
    months = basket_trial.realised_months("2006-01-01", "2007-06-30")
    on = basket_trial.walk_forward(_universe(), panel, months, _config())
    off = basket_trial.walk_forward(_universe(), panel, months, _config(regime_gate=False))
    closed = [i for i, s in enumerate(on) if s.weights == ()]
    assert closed
    for i in closed:
        assert off[i].weights != ()
    for a, b in zip(on, off):
        if a.weights != ():
            assert a.weights == b.weights


def test_floor_without_dollar_volume_refused(tmp_path):
    frame = _universe().drop(columns=["dollar_volume"])
    names = _save(tmp_path / "snaps", universe_frame=frame)
    req = _request(tmp_path, names, config={**CONFIG, "min_dollar_volume": 5e6})
    assert _refusal(tmp_path, req).reason == "snapshot-lacks-data"
    _run(tmp_path, _request(tmp_path, names))
    assert len(_registry(tmp_path).records()) == 1


@pytest.mark.parametrize("floor", [month_end_universe.MIN_DOLLAR_VOLUME, 5e5])
def test_floor_at_or_below_universe_floor_refused(tmp_path, floor):
    names = _save(tmp_path / "snaps")
    req = _request(tmp_path, names, config={**CONFIG, "min_dollar_volume": floor})
    assert _refusal(tmp_path, req).reason == "request-malformed"


@pytest.mark.parametrize("over", [{"regime_gate": 1}, {"min_dollar_volume": "5e6"}])
def test_new_setting_types_refused(tmp_path, over):
    names = _save(tmp_path / "snaps")
    assert _refusal(tmp_path, _request(tmp_path, names, config={**CONFIG, **over})).reason == "request-malformed"
