import datetime
import math
import os
import random
import socket

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import __main__ as ai_sema_main
from ai_sema import month_end_returns, month_end_universe, snapshot_store
from ai_sema import stock_momentum_basket as smb
from ai_sema.cli import cli

MONTH = "2006-12"
LABELS = list(pd.period_range("2005-01", "2006-12", freq="M").strftime("%Y-%m"))
SECTORS = {
    "AAA": "Tech", "BBB": "Tech", "CCC": "Tech", "DDD": "Tech",
    "EEE": "Energy", "FFF": "Energy", "GGG": "Energy",
    "HHH": "Health", "III": "Health", "JJJ": "Health",
}


def _series(growth: float, wiggle: float, phase: float, labels=LABELS) -> list[float]:
    return [100.0 * math.exp(growth * k + wiggle * math.sin(k + phase)) for k in range(len(labels))]


def _default_prices() -> dict[str, list[float]]:
    return {
        t: _series(0.005 * (i + 1), 0.01 + 0.004 * i, float(i))
        for i, t in enumerate(sorted(SECTORS))
    }


def _index(rising: bool, labels=LABELS) -> list[float]:
    step = 1.0 if rising else -1.0
    return [200.0 + step * k for k in range(len(labels))]


def _panel(prices: dict[str, list[float]], index: list[float], labels=LABELS) -> pd.DataFrame:
    stock_cols = [(month_end_returns.STOCK_ROLE, t) for t in prices]
    columns = pd.MultiIndex.from_tuples(stock_cols + list(month_end_returns.PROXY_ROLES))
    adj = pd.DataFrame(index=labels, columns=columns, dtype=float)
    for t, values in prices.items():
        adj[(month_end_returns.STOCK_ROLE, t)] = values
    adj[month_end_returns.PROXY_ROLES[0]] = index
    adj[month_end_returns.PROXY_ROLES[1]] = index
    returns = adj / adj.shift(1) - 1
    delisted = pd.DataFrame(False, index=labels, columns=columns)
    return pd.concat(dict(zip(month_end_returns.FIELDS, (adj, returns, delisted))), axis=1)


def _universe(sectors: dict[str, str], months=(MONTH,)) -> pd.DataFrame:
    rows = [
        {
            "month": m, "ticker": t, "sector": s, "close_unadj": 50.0,
            "dollar_volume": 5e6, "last_price_date": "",
        }
        for m in months for t, s in sorted(sectors.items())
    ]
    return pd.DataFrame(rows, columns=list(month_end_universe.COLUMNS))


def _store(tmp_path, *, sectors=SECTORS, prices=None, rising=True, universe=None, panel=None):
    root = tmp_path / "store"
    prices = _default_prices() if prices is None else prices
    universe = _universe(sectors) if universe is None else universe
    panel = _panel(prices, _index(rising)) if panel is None else panel
    day = datetime.date(2007, 1, 15)
    as_of = datetime.date(2006, 12, 31)
    snapshot_store.save_snapshot(universe, source=month_end_universe.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=day, root=root)
    snapshot_store.save_snapshot(panel, source=month_end_returns.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=day, root=root)
    return root


def _baskets(result):
    return (result.gated, result.baseline)


def _err_line(capsys) -> str:
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "Traceback" not in captured.err
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    return lines[0]


def test_command_output_labelled_and_caps_hold(tmp_path):
    root = _store(tmp_path)
    run = CliRunner().invoke(cli, ["stock-basket", "--month", MONTH, "--store-root", str(root)])
    assert run.exit_code == 0, run.output
    for word in ("EXPERIMENTAL", "UNVALIDATED", "HIGH RISK"):
        assert word in run.output
    config = smb.BasketConfig()
    result = smb.load_and_build(MONTH, config, root=root)
    assert result.gate_state == "open"
    for basket in _baskets(result):
        assert basket.holdings
        for _, _, w in basket.holdings:
            assert w <= config.name_cap * config.budget + 1e-12
        for _, total in basket.sector_totals:
            assert total <= config.sector_cap * config.budget + 1e-12


@pytest.mark.parametrize("budget", [1.0, 1000.0])
def test_weights_plus_cash_equal_budget(tmp_path, budget):
    root = _store(tmp_path)
    result = smb.load_and_build(MONTH, smb.BasketConfig(budget=budget), root=root)
    for basket in _baskets(result):
        assert abs(sum(w for _, _, w in basket.holdings) + basket.cash - budget) <= 1e-9


def test_gate_closed_all_cash_baseline_five_names(tmp_path):
    root = _store(tmp_path, rising=False)
    config = smb.BasketConfig(top_n=3)
    result = smb.load_and_build(MONTH, config, root=root)
    assert result.gate_state == "closed"
    assert result.gated.holdings == ()
    assert result.gated.cash == config.budget
    assert len(result.baseline.holdings) >= 5
    assert all(w > 0 for _, _, w in result.baseline.holdings)
    run = CliRunner().invoke(cli, ["stock-basket", "--month", MONTH, "--top-n", "3", "--store-root", str(root)])
    assert run.exit_code == 0
    assert "(all cash)" in run.output


def test_ties_broken_by_ticker_shuffle_invariant(tmp_path):
    same = _series(0.01, 0.02, 0.0)
    prices = {t: list(same) for t in SECTORS}
    universe = _universe(SECTORS)
    panel = _panel(prices, _index(True))
    first = _store(tmp_path / "a", prices=prices, universe=universe, panel=panel)
    rng = random.Random(7)
    rows = list(universe.index)
    rng.shuffle(rows)
    cols = list(panel.columns)
    rng.shuffle(cols)
    second = _store(tmp_path / "b", universe=universe.loc[rows].reset_index(drop=True), panel=panel[cols])
    config = smb.BasketConfig(top_n=4, name_cap=0.5, sector_cap=1.0)
    a = smb.load_and_build(MONTH, config, root=first)
    b = smb.load_and_build(MONTH, config, root=second)
    assert [t for t, _, _ in a.gated.holdings] == ["AAA", "BBB", "CCC", "DDD"]
    assert a == b
    args = ["stock-basket", "--month", MONTH, "--top-n", "4", "--name-cap", "0.5", "--sector-cap", "1.0"]
    out_a = CliRunner().invoke(cli, args + ["--store-root", str(first)]).output
    out_b = CliRunner().invoke(cli, args + ["--store-root", str(second)]).output
    assert out_a == out_b


def test_non_default_top_n(tmp_path):
    prices = _default_prices()
    root = _store(tmp_path, prices=prices)
    result = smb.load_and_build(MONTH, smb.BasketConfig(top_n=4), root=root)
    idx = LABELS.index(MONTH)
    momentum = {t: p[idx - 1] / p[idx - 12] - 1 for t, p in prices.items()}
    expected = sorted(momentum, key=lambda t: (-momentum[t], t))[:4]
    assert [t for t, _, _ in result.gated.holdings] == expected


def test_caps_bind_remainder_is_cash(tmp_path):
    sectors = {"AAA": "Tech", "BBB": "Tech", "CCC": "Tech"}
    prices = {t: p for t, p in _default_prices().items() if t in sectors}
    root = _store(tmp_path, sectors=sectors, prices=prices)
    result = smb.load_and_build(MONTH, smb.BasketConfig(name_cap=0.2, sector_cap=0.3), root=root)
    for basket in _baskets(result):
        assert abs(sum(w for _, _, w in basket.holdings) - 0.3) <= 1e-12
        assert abs(basket.cash - 0.7) <= 1e-12
    weights = smb.water_fill(
        {"A": 1.0, "B": 2.0, "C": 3.0}, {"A": "x", "B": "y", "C": "z"}, 100.0, 0.2, 1.0
    )
    assert weights == pytest.approx({"A": 20.0, "B": 20.0, "C": 20.0}, abs=1e-12)
    assert 100.0 - sum(weights.values()) == pytest.approx(40.0)


def test_water_fill_redistributes_to_fixed_point():
    raw = {"A": 3.0, "B": 1.0, "C": 1.0, "D": 1.0}
    sectors = {t: f"s{t}" for t in raw}
    weights = smb.water_fill(raw, sectors, 1.0, 0.4, 1.0)
    assert abs(weights["A"] - 0.4) <= 1e-12
    for t in "BCD":
        assert abs(weights[t] - 0.2) <= 1e-12


def test_short_history_and_zero_vol_reported(tmp_path):
    sectors = dict(SECTORS, X="Tech", Z="Energy")
    prices = _default_prices()
    prices["X"] = [float("nan")] * 18 + _series(0.01, 0.02, 0.0)[:6]
    prices["Z"] = [50.0] * len(LABELS)
    root = _store(tmp_path, sectors=sectors, prices=prices)
    result = smb.load_and_build(MONTH, smb.BasketConfig(), root=root)
    assert ("X", "insufficient-history") in result.excluded
    assert ("Z", "zero-volatility") in result.excluded
    run = CliRunner().invoke(cli, ["stock-basket", "--month", MONTH, "--store-root", str(root)])
    assert "excluded: X insufficient-history" in run.output
    assert "excluded: Z zero-volatility" in run.output


def test_later_rows_do_not_change_result():
    prices = _default_prices()
    universe = _universe(SECTORS)
    base = smb.build_basket(universe, _panel(prices, _index(True)), MONTH, smb.BasketConfig())
    longer = list(pd.period_range("2005-01", "2007-06", freq="M").strftime("%Y-%m"))
    extended = {t: p + [1.0, 1e6, 3.0, 0.5, 7.0, 2.0] for t, p in prices.items()}
    panel = _panel(extended, [200.0 + k for k in range(24)] + [1.0] * 6, labels=longer)
    assert smb.build_basket(universe, panel, MONTH, smb.BasketConfig()) == base


def _forbidden(*args, **kwargs):
    raise AssertionError("snapshot read before the holdout check")


def test_holdout_month_refused_before_snapshot_read(monkeypatch, capsys):
    monkeypatch.setattr(snapshot_store, "load_snapshot", _forbidden)
    monkeypatch.setattr(snapshot_store, "list_snapshots", _forbidden)
    with pytest.raises(SystemExit) as excinfo:
        ai_sema_main.main(["stock-basket", "--month", "2018-01"])
    assert excinfo.value.code not in (0, None)
    assert _err_line(capsys).startswith("stock-basket: holdout-crossing:")


def test_no_network(tmp_path, monkeypatch):
    def _no_connect(*args, **kwargs):
        raise AssertionError("network call attempted")

    monkeypatch.setattr(socket.socket, "connect", _no_connect)
    root = _store(tmp_path)
    run = CliRunner().invoke(cli, ["stock-basket", "--month", MONTH, "--store-root", str(root)])
    assert run.exit_code == 0, run.output


def test_bare_command_one_line_no_traceback(monkeypatch, capsys):
    for key in list(os.environ):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        ai_sema_main.main(["stock-basket"])
    assert excinfo.value.code not in (0, None)
    line = _err_line(capsys)
    assert line.startswith("stock-basket: missing-month:")
    assert month_end_universe.SNAPSHOT_SOURCE in line
    assert month_end_returns.SNAPSHOT_SOURCE in line


def test_missing_snapshots_one_line(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        ai_sema_main.main(["stock-basket", "--month", MONTH, "--store-root", str(tmp_path / "empty")])
    assert excinfo.value.code not in (0, None)
    assert _err_line(capsys).startswith("stock-basket: no-universe:")


def test_bad_config_refused(tmp_path, capsys):
    with pytest.raises(SystemExit) as excinfo:
        ai_sema_main.main(["stock-basket", "--month", MONTH, "--name-cap", "0", "--store-root", str(tmp_path)])
    assert excinfo.value.code not in (0, None)
    assert _err_line(capsys).startswith("stock-basket: bad-config:")
