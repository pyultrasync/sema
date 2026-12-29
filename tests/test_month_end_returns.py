"""Hermetic tests for the month-end return panel and the return-panel command."""
import os
from datetime import date

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import __main__ as ai_sema_main
from ai_sema import month_end_returns, month_end_universe, snapshot_store
from ai_sema.cli import cli
from ai_sema.month_end_returns import NASDAQ100_PROXY, PRICE_COLUMNS, SP500_PROXY

PANEL_PREFIX = month_end_returns.SNAPSHOT_SOURCE + snapshot_store.NAME_SEPARATOR


def _universe(tmp_path, rows):
    """Save a universe snapshot; rows are (month, ticker, last_price_date)."""
    frame = pd.DataFrame(
        [(month, ticker, "Technology", 50.0, 2_000_000.0, lpd) for month, ticker, lpd in rows],
        columns=list(month_end_universe.COLUMNS),
    )
    snapshot_store.save_snapshot(
        frame,
        source=month_end_universe.SNAPSHOT_SOURCE,
        as_of=date(2010, 12, 31),
        pulled_on=date(2011, 1, 3),
        root=tmp_path,
    )


class FakeProvider:
    def __init__(self, stock_rows, proxy_rows):
        self._stock = pd.DataFrame(stock_rows, columns=list(PRICE_COLUMNS))
        self._proxy = pd.DataFrame(proxy_rows, columns=list(PRICE_COLUMNS))
        self.calls = []

    def _within(self, frame, first, last):
        dates = pd.to_datetime(frame["date"])
        keep = (dates >= pd.Timestamp(first)) & (dates <= pd.Timestamp(last))
        return frame[keep].reset_index(drop=True)

    def month_prices(self, first, last):
        self.calls.append(("month_prices", first, last))
        return self._within(self._stock, first, last)

    def proxy_prices(self, first, last):
        self.calls.append(("proxy_prices", first, last))
        return self._within(self._proxy, first, last)


def _proxies(days):
    rows = []
    for i, day in enumerate(days):
        rows.append((SP500_PROXY, day, 100.0 + i))
        rows.append((NASDAQ100_PROXY, day, 200.0 + i))
    return rows


def _panels(tmp_path):
    return [n for n in snapshot_store.list_snapshots(tmp_path) if n.startswith(PANEL_PREFIX)]


def _run(monkeypatch, tmp_path, fake, today):
    monkeypatch.setattr(month_end_returns, "SharadarReturnProvider", lambda: fake)
    monkeypatch.setattr(month_end_returns, "_today", lambda: today)
    result = CliRunner().invoke(cli, ["return-panel", "--store-root", str(tmp_path)])
    assert result.exit_code == 0, result.output
    return snapshot_store.load_snapshot(_panels(tmp_path)[-1], tmp_path)


def test_month_index_is_union_of_series_months(monkeypatch, tmp_path):
    _universe(tmp_path, [("2010-01", "AAA", ""), ("2010-03", "BBB", "")])
    fake = FakeProvider(
        [
            ("AAA", "2010-01-15", 9.0), ("AAA", "2010-01-29", 10.0), ("AAA", "2010-02-26", 11.0),
            ("BBB", "2010-03-15", 19.0), ("BBB", "2010-03-31", 20.0), ("BBB", "2010-04-30", 21.0),
        ],
        _proxies(["2010-02-26", "2010-03-31"]),
    )
    panel = _run(monkeypatch, tmp_path, fake, date(2010, 5, 15))
    assert list(panel.index) == ["2010-01", "2010-02", "2010-03", "2010-04"]
    assert panel.loc["2010-01", ("adj_close", "stock", "AAA")] == 10.0
    assert panel.loc["2010-03", ("adj_close", "stock", "BBB")] == 20.0


def test_missing_month_stays_empty(monkeypatch, tmp_path):
    _universe(tmp_path, [("2010-01", "AAA", "")])
    fake = FakeProvider(
        [("AAA", "2010-01-29", 10.0), ("AAA", "2010-03-31", 12.0)],
        _proxies(["2010-01-29", "2010-02-26", "2010-03-31"]),
    )
    panel = _run(monkeypatch, tmp_path, fake, date(2010, 4, 15))
    adj = panel[("adj_close", "stock", "AAA")]
    ret = panel[("return", "stock", "AAA")]
    assert pd.isna(adj["2010-02"])
    assert adj["2010-02"] != adj["2010-01"]
    assert pd.isna(ret["2010-02"])
    assert pd.isna(ret["2010-03"])


def test_return_from_provider_adjusted_closes(monkeypatch, tmp_path):
    _universe(tmp_path, [("2010-01", "AAA", "")])
    fake = FakeProvider(
        [("AAA", "2010-01-29", 10.0), ("AAA", "2010-02-26", 12.5)],
        _proxies(["2010-01-29", "2010-02-26"]),
    )
    panel = _run(monkeypatch, tmp_path, fake, date(2010, 3, 15))
    assert panel.loc["2010-02", ("return", "stock", "AAA")] == pytest.approx(12.5 / 10.0 - 1)


def test_delisting_flag_only_on_last_month(monkeypatch, tmp_path):
    _universe(tmp_path, [("2010-01", "DEAD", "2010-02-12"), ("2010-01", "LIVE", "")])
    fake = FakeProvider(
        [
            ("DEAD", "2010-01-29", 5.0), ("DEAD", "2010-02-12", 4.0),
            ("LIVE", "2010-01-29", 7.0), ("LIVE", "2010-02-26", 8.0), ("LIVE", "2010-03-31", 9.0),
        ],
        _proxies(["2010-01-29", "2010-02-26", "2010-03-31"]),
    )
    panel = _run(monkeypatch, tmp_path, fake, date(2010, 4, 15))
    flags = panel["delisted"]
    assert flags.values.sum() == 1
    assert bool(flags.loc["2010-02", ("stock", "DEAD")]) is True


def test_both_index_proxies_present(monkeypatch, tmp_path):
    assert SP500_PROXY == "SPY"
    assert NASDAQ100_PROXY == "QQQ"
    _universe(tmp_path, [("2010-01", "AAA", "")])
    fake = FakeProvider([("AAA", "2010-01-29", 10.0)], _proxies(["2010-01-29", "2010-02-26"]))
    panel = _run(monkeypatch, tmp_path, fake, date(2010, 3, 15))
    sp = panel["adj_close"]["sp500-proxy"]
    nq = panel["adj_close"]["nasdaq100-proxy"]
    assert list(sp.columns) == [SP500_PROXY]
    assert list(nq.columns) == [NASDAQ100_PROXY]
    assert sp.notna().all().all()
    assert nq.notna().all().all()


def test_second_run_fetches_only_new_months_and_appends(monkeypatch, tmp_path):
    _universe(tmp_path, [("2010-01", "AAA", "")])
    days = ["2010-01-29", "2010-02-26", "2010-03-31", "2010-04-30", "2010-05-28", "2010-06-30"]
    fake = FakeProvider([("AAA", d, 10.0 + i) for i, d in enumerate(days)], _proxies(days))
    old = _run(monkeypatch, tmp_path, fake, date(2010, 4, 15))
    assert old.index[-1] == "2010-03"
    fake.calls.clear()
    new = _run(monkeypatch, tmp_path, fake, date(2010, 7, 15))
    assert all(first >= date(2010, 4, 1) for _, first, _ in fake.calls)
    assert {first for _, first, _ in fake.calls} == {
        date(2010, 4, 1), date(2010, 5, 1), date(2010, 6, 1)
    }
    assert new.loc[old.index, old.columns].equals(old)
    assert list(new.index[len(old):]) == ["2010-04", "2010-05", "2010-06"]
    assert new.loc["2010-04", ("return", "stock", "AAA")] == pytest.approx(13.0 / 12.0 - 1)
    assert len(_panels(tmp_path)) == 2


def test_no_universe_refused_before_fetch(monkeypatch, tmp_path):
    fake = FakeProvider([("AAA", "2010-01-29", 10.0)], [])
    monkeypatch.setattr(month_end_returns, "SharadarReturnProvider", lambda: fake)
    result = CliRunner().invoke(cli, ["return-panel", "--store-root", str(tmp_path)])
    assert result.exit_code != 0
    assert fake.calls == []
    assert "no-universe" in result.output


def test_bare_command_one_stderr_line_no_traceback(monkeypatch, capsys):
    for key in list(os.environ):
        monkeypatch.delenv(key, raising=False)
    with pytest.raises(SystemExit) as excinfo:
        ai_sema_main.main(["return-panel"])
    assert excinfo.value.code not in (0, None)
    captured = capsys.readouterr()
    assert captured.out == ""
    lines = captured.err.strip().splitlines()
    assert len(lines) == 1
    assert lines[0].startswith("return-panel: no-universe:")
    assert "Traceback" not in captured.err
