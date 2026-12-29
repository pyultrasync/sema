"""Bare-start locks for the research scripts (ai_sema.rank, ai_sema.tsmom_backtest).

Fakes stay local to this file; no conftest fixtures are added.
"""

import importlib
import os
import socket
import sys
import time

import pandas as pd
import pytest

from ai_sema import market_data, rank, tsmom, tsmom_backtest, universe

MODULES = ["ai_sema.rank", "ai_sema.tsmom_backtest"]


@pytest.fixture
def bare_env(monkeypatch):
    for k in list(os.environ):
        monkeypatch.delenv(k)
    monkeypatch.setattr(sys, "argv", ["prog"])
    calls = []

    def _recorder(name):
        def fake(*args, **kwargs):
            calls.append((name, args))
            return pd.DataFrame()

        return fake

    monkeypatch.setattr(market_data, "_download_history", _recorder("_download_history"))
    monkeypatch.setattr(market_data, "_sharadar_fetch", _recorder("_sharadar_fetch"))
    monkeypatch.setattr(universe, "_fetch_table", _recorder("_fetch_table"))

    def fake_connect(self, *args, **kwargs):
        calls.append(("socket", args))
        raise OSError("network disabled in bare_env")

    monkeypatch.setattr(socket.socket, "connect", fake_connect)
    return calls


@pytest.mark.parametrize("name", MODULES)
def test_import_is_side_effect_free(bare_env, name):
    mod = importlib.import_module(name)
    importlib.reload(mod)
    assert bare_env == []


def _assert_one_line_exit(exc, bare_env):
    msg = exc.value.code
    assert isinstance(msg, str)
    assert msg.strip()
    assert "\n" not in msg
    assert "--live" in msg
    assert bare_env == []


@pytest.mark.parametrize("name", MODULES)
def test_bare_main_exits_with_one_line(bare_env, name, capsys):
    mod = importlib.import_module(name)
    t0 = time.monotonic()
    with pytest.raises(SystemExit) as exc:
        mod.main()
    assert time.monotonic() - t0 < 5
    _assert_one_line_exit(exc, bare_env)


@pytest.mark.parametrize("name", MODULES)
def test_bare_main_with_empty_argv_exits_with_one_line(bare_env, name, capsys):
    mod = importlib.import_module(name)
    t0 = time.monotonic()
    with pytest.raises(SystemExit) as exc:
        mod.main([])
    assert time.monotonic() - t0 < 5
    _assert_one_line_exit(exc, bare_env)


def test_rank_live_opt_in_reaches_provider(monkeypatch, capsys):
    monkeypatch.setattr(market_data, "get_tracked_tickers", lambda: ["A", "B", "SPY", "QQQ"])
    calls = []

    def fake_fetch_index_history(ticker, lookback_days=30):
        calls.append((ticker, lookback_days))
        idx = pd.date_range("2024-01-01", periods=120, freq="B")
        return pd.Series([100.0 + i for i in range(120)], index=idx, name=ticker)

    monkeypatch.setattr(market_data, "fetch_index_history", fake_fetch_index_history)
    rank.main(["--live", "--train", "60", "--test", "20", "--step", "20", "--top-n", "2"])
    assert len(calls) == 4
    assert "pooled_ret" in capsys.readouterr().out


def test_tsmom_live_opt_in_reaches_provider(monkeypatch, capsys):
    calls = []

    def fake_fetch_table(table, **params):
        calls.append((table, params))
        return pd.DataFrame()

    monkeypatch.setattr(universe, "_fetch_table", fake_fetch_table)
    tsmom_backtest.main(["--live"])
    assert len(calls) == len(tsmom.TSMOM_ETFS)
    assert "Coverage: 0/" in capsys.readouterr().out
