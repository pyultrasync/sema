"""The trend-settings-check command: the pick sees the first half only, and the run is read-only."""

from __future__ import annotations

import datetime
import json
import math
import random
from pathlib import Path

import pandas as pd
import pytest
from click.testing import CliRunner

from ai_sema import experiment_registry, snapshot_store, tsmom, tsmom_backtest, universe
from ai_sema import trend_settings_check as check
from ai_sema.cli import cli

ETFS = tsmom.TSMOM_ETFS[:6]
MONTHS = list(pd.period_range("2010-01", periods=56, freq="M").strftime("%Y-%m"))
AS_OF = datetime.date(2026, 12, 1)
FIRST_HALF = 18
SECOND_HALF = 19


@pytest.fixture(autouse=True)
def _small_offline_book(monkeypatch):
    """Six ETFs keep the runs fast; any provider call fails the test."""

    def no_fetch(*args, **kwargs):
        raise AssertionError("the check must not fetch")

    monkeypatch.setattr(tsmom, "TSMOM_ETFS", ETFS)
    monkeypatch.setattr(universe, "_fetch_table", no_fetch)


def _prices(seed, drift, sigma) -> pd.DataFrame:
    rng = random.Random(seed)
    panel = {}
    for j, etf in enumerate(ETFS):
        path = [100.0]
        for t in range(1, len(MONTHS)):
            path.append(path[-1] * (1 + drift(j, t) + rng.gauss(0, sigma * (1 + j / 3))))
        panel[etf] = path
    return pd.DataFrame(panel, index=MONTHS)


def _switching(period):
    """A drift that changes sign every ``period`` months, staggered across the ETFs."""
    return lambda j, t: 0.03 if ((t + 3 * j) // period) % 2 == 0 else -0.03


def _current_wins() -> pd.DataFrame:
    return _prices(
        6, lambda j, t: (0.01 if j % 2 == 0 else -0.01) + 0.02 * math.sin(math.pi * (t + 2 * j) / 6), 0.01
    )


def _challenger_fades() -> pd.DataFrame:
    return _prices(37, _switching(16), 0.02)


def _challenger_holds() -> pd.DataFrame:
    return _prices(22, _switching(9), 0.02)


def _save(frame, root, as_of=AS_OF) -> str:
    return snapshot_store.save_snapshot(
        frame, source=tsmom_backtest.SNAPSHOT_SOURCE, as_of=as_of, pulled_on=AS_OF, root=root
    )


def _run(root, start=MONTHS[0], end=MONTHS[-1]):
    return CliRunner().invoke(
        cli, [check.NAME, "--store-root", str(root), "--start", start, "--end", end]
    )


def _assert_refused(result, message) -> None:
    assert result.exit_code == 2, result.output
    assert message in result.output
    assert "verdict:" not in result.output


def _tree(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()}


def _defaults() -> tuple:
    return (tsmom.DEFAULT_LOOKBACK, tsmom.DEFAULT_VOL_WINDOW, tsmom.DEFAULT_WEIGHT_CAP)


def test_grid_holds_the_current_settings_once():
    assert check.CURRENT == _defaults()
    assert check.GRID.count(check.CURRENT) == 1
    assert len(check.GRID) == len(set(check.GRID)) == 27


def test_current_settings_picked_are_kept():
    prices = _current_wins()
    result = check.run_check(prices)

    assert result.pick == check.CURRENT
    assert (result.gap_mean, result.gap_se, result.verdict) == (0.0, 0.0, "keep")
    # The current variant is the trend book itself, run with its own defaults.
    book = tsmom.backtest({etf: prices[etf].tolist() for etf in ETFS})[check.WARMUP:]
    assert result.first[check.CURRENT] + result.second[check.CURRENT] == book
    assert (len(result.first_months), len(result.second_months)) == (FIRST_HALF, SECOND_HALF)
    assert result.first_months + result.second_months == MONTHS[check.WARMUP + 1:]


def test_challenger_that_fades_is_not_adopted():
    result = check.run_check(_challenger_fades())

    assert result.pick == (12, 6, 0.30)
    assert result.pick != check.CURRENT
    assert result.gap_se > 0
    assert result.gap_mean < 0
    assert result.gap_mean <= result.gap_se
    assert result.verdict == "keep"


def test_pick_ignores_the_second_half():
    prices = _challenger_holds()
    cut = check.WARMUP + 1 + FIRST_HALF
    changed = prices.copy()
    changed.iloc[cut:] = prices.iloc[cut:].to_numpy()[::-1]

    before, after = check.run_check(prices), check.run_check(changed)

    assert after.pick == before.pick
    assert after.first == before.first
    assert after.second != before.second


@pytest.mark.parametrize(
    ("gap", "verdict"),
    [
        ([0.01] * 4, "keep"),  # no spread, so no standard error to clear
        ([0.0] * 4, "keep"),
        ([0.0, 2.0], "keep"),  # the mean equals the standard error
        ([0.01, 0.02, 0.03], "challenger"),
    ],
)
def test_decide(gap, verdict):
    assert check.decide(gap)[2] == verdict


def test_tie_goes_to_the_current_settings(monkeypatch):
    monkeypatch.setattr(check, "_sharpe", lambda returns: 1.0)
    assert check.run_check(_challenger_holds()).pick == check.CURRENT


def test_command_reports_and_changes_nothing(tmp_path, monkeypatch):
    registry = tmp_path / "experiments.jsonl"
    registry.write_text("", encoding="utf-8")
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(registry))
    monkeypatch.chdir(tmp_path)
    name = _save(_challenger_holds(), tmp_path / "store")
    files, defaults = _tree(tmp_path), _defaults()

    first, second = _run(tmp_path / "store"), _run(tmp_path / "store")

    assert first.exit_code == second.exit_code == 0, first.output
    assert first.output == second.output
    assert _tree(tmp_path) == files
    assert _defaults() == defaults

    lines = first.output.splitlines()
    assert "read-only evidence; no setting changes whatever the verdict" in lines[0]
    assert f"snapshot: {name}" in lines
    assert f"rule: {check.RULE}" in lines
    assert lines[-1] == "verdict: challenger"

    for variant in check.GRID:
        label = check._label(variant)
        rows = [i for i, line in enumerate(lines) if line.split(" [")[0] == label]
        assert len(rows) == 1, label
        at = rows[0]
        assert ("[current]" in lines[at]) == (variant == check.CURRENT)
        assert ("[picked]" in lines[at]) == (variant == (6, 6, 0.30))
        assert lines[at + 1].startswith("  first half:  sharpe ")
        assert " deflated-sharpe " in lines[at + 1]
        assert lines[at + 2].startswith("  second half: sharpe ")
    assert first.output.count("[current]") == 1
    assert first.output.count("[picked]") == 1

    assert "trial count 27" in first.output
    assert "bonferroni bar " in first.output
    assert "probability of backtest overfitting " in first.output
    figures = dict(line.rsplit(": ", 1) for line in lines if line.startswith("second-half "))
    assert float(figures["second-half mean monthly gap (picked minus current)"]) == pytest.approx(0.049, abs=0.001)
    assert float(figures["second-half standard error of the gap"]) == pytest.approx(0.007, abs=0.001)


@pytest.mark.parametrize(
    ("start", "end"), [("2010-01", "2026-11"), ("2027-10", "2027-12"), ("2026-10", "2027-11")]
)
def test_reserved_window_refused_before_any_read(tmp_path, monkeypatch, start, end):
    def forbidden(*args, **kwargs):
        raise AssertionError("a reserved window must be refused before this call")

    _save(_challenger_holds(), tmp_path / "store")
    monkeypatch.setattr(tsmom, "backtest", forbidden)
    monkeypatch.setattr(snapshot_store, "load_snapshot", forbidden)
    monkeypatch.setattr(snapshot_store, "list_snapshots", forbidden)

    _assert_refused(
        _run(tmp_path / "store", start, end), "overlaps reserved period forward 2026-11-01..2027-10-31"
    )


def test_rows_outside_the_window_are_dropped(tmp_path):
    prices = _challenger_holds()
    prices.loc["2026-11"] = 1.0
    name = _save(prices, tmp_path / "store")

    loaded_name, loaded = check.load_window(MONTHS[0], MONTHS[-1], tmp_path / "store")

    assert loaded_name == name
    assert list(loaded.index) == MONTHS


def test_no_snapshot_refused(tmp_path):
    _assert_refused(_run(tmp_path / "store"), "no saved tsmom-panel snapshot under")


def test_damaged_snapshot_refused(tmp_path):
    root = tmp_path / "store"
    name = _save(_challenger_holds(), root)
    (root / f"{name}{snapshot_store.SNAPSHOT_SUFFIX}").write_bytes(b"garbage")
    _assert_refused(_run(root), f"cannot read snapshot {name}: ")


def _nan_price(prices):
    prices.iloc[5, 1] = float("nan")
    return prices


@pytest.mark.parametrize(
    ("damage", "message"),
    [
        (lambda p: p.drop(columns=ETFS[2]), "is not a trend panel holding every trend book ETF"),
        (lambda p: p.drop(index=MONTHS[7]), "does not hold every month of 2010-01..2014-08"),
        (_nan_price, "has a missing or non-positive price in 2010-01..2014-08"),
    ],
    ids=["missing-etf", "missing-month", "nan-price"],
)
def test_incomplete_panel_refused(tmp_path, damage, message):
    _save(damage(_challenger_holds()), tmp_path / "store")
    _assert_refused(_run(tmp_path / "store"), message)


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("2010-1", MONTHS[-1], "month '2010-1' is not YYYY-MM"),
        (MONTHS[-1], MONTHS[0], "start 2014-08 is after end 2010-01"),
        ("2010-01", "2012-01", "6 months after warm-up; need at least 24"),
    ],
    ids=["malformed", "inverted", "too-short"],
)
def test_bad_window_refused(tmp_path, start, end, message):
    _save(_challenger_holds(), tmp_path / "store")
    _assert_refused(_run(tmp_path / "store", start, end), message)


def test_unfinished_last_month_refused(tmp_path):
    _save(_challenger_holds(), tmp_path / "store", as_of=datetime.date(2014, 8, 14))
    _assert_refused(_run(tmp_path / "store"), "before month 2014-08 is complete")
