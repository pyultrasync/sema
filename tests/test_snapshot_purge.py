"""Provider purge: every written source declared, deletion scope, refusal, dry-run, usage."""
from __future__ import annotations

import ast
import datetime
from pathlib import Path

import pandas as pd
from click.testing import CliRunner

import ai_sema
from ai_sema import (
    canada,
    daily_panel,
    delisting,
    feature_panel,
    market_data,
    month_end_returns,
    month_end_universe,
    score_trainer,
    snapshot_purge,
    snapshot_store,
    tsmom_backtest,
)
from ai_sema.cli import cli

WRITTEN = (
    tsmom_backtest.SNAPSHOT_SOURCE,
    market_data.US_BATCHED_SNAPSHOT_SOURCE,
    market_data.US_FREE_SNAPSHOT_SOURCE,
    delisting.SNAPSHOT_SOURCE,
    "downcap-tickers",  # writer removed; held snapshots must still purge
    f"{canada.SNAPSHOT_SOURCE_PREFIX}-{canada.MONTHLY_PARAMS[4]}",
    f"{canada.SNAPSHOT_SOURCE_PREFIX}-{canada.FAST_PARAMS[4]}",
    month_end_universe.SNAPSHOT_SOURCE,
    month_end_universe.LISTING_SOURCE,
    month_end_returns.SNAPSHOT_SOURCE,
    feature_panel.SNAPSHOT_SOURCE,
    daily_panel.SNAPSHOT_SOURCE,
    score_trainer.SNAPSHOT_SOURCE,
)
WRITER_MODULES = frozenset(
    {
        "canada",
        "daily_panel",
        "delisting",
        "feature_panel",
        "market_data",
        "month_end_returns",
        "month_end_universe",
        "score_trainer",
        "snapshot_refresh",
        "tsmom_backtest",
    }
)
WRITE_CALLS = frozenset({"save_snapshot", "stored_lookup", "_store_frame"})

AS_OF = datetime.date(2026, 9, 30)
PULLED_ON = datetime.date(2026, 10, 1)
SHARADAR_SOURCES = ("us-month-end-return-panel", "us-month-end-universe")
KEPT_SOURCES = ("eodhd-canada-m", "us-free")


def _undeclared(labels) -> list[str]:
    return [l for l in labels if l not in snapshot_purge.PROVIDER_BY_SOURCE]


def _writer_modules() -> set[str]:
    found = set()
    for path in sorted(Path(ai_sema.__file__).parent.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if (isinstance(func, ast.Name) and func.id in WRITE_CALLS) or (
                isinstance(func, ast.Attribute) and func.attr in WRITE_CALLS
            ):
                found.add(path.stem)
    return found


def _save(root: Path, source: str) -> Path:
    name = snapshot_store.save_snapshot(
        pd.DataFrame({"x": [1.0]}), source=source, as_of=AS_OF, pulled_on=PULLED_ON, root=root
    )
    return root / f"{name}{snapshot_store.SNAPSHOT_SUFFIX}"


def _store(root: Path) -> dict[str, Path]:
    return {source: _save(root, source) for source in SHARADAR_SOURCES + KEPT_SOURCES}


def _bytes(root: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(root.iterdir())}


def test_every_written_source_declared():
    assert _undeclared(WRITTEN) == []
    assert set(snapshot_purge.PROVIDER_BY_SOURCE) == set(WRITTEN)


def test_undeclared_label_fails_check():
    assert _undeclared(WRITTEN + ("new-feed",)) == ["new-feed"]


def test_writer_census_matches():
    assert _writer_modules() == WRITER_MODULES


def test_purge_removes_only_named_provider(tmp_path):
    root = tmp_path / "snapshots"
    paths = _store(root)
    kept = {paths[s].name: paths[s].read_bytes() for s in KEPT_SOURCES}
    run = CliRunner().invoke(
        cli, ["snapshot-purge", "--provider", "sharadar", "--store-root", str(root)]
    )
    assert run.exit_code == 0, run.output
    for source in SHARADAR_SOURCES:
        assert not paths[source].exists()
    assert _bytes(root) == kept


def test_undeclared_source_refuses(tmp_path):
    root = tmp_path / "snapshots"
    _store(root)
    mystery = _save(root, "mystery-feed")
    before = _bytes(root)
    run = CliRunner().invoke(
        cli, ["snapshot-purge", "--provider", "sharadar", "--store-root", str(root)]
    )
    assert run.exit_code != 0
    assert "mystery-feed" in run.output
    assert str(mystery) in run.output
    assert _bytes(root) == before


def test_dry_run_lists_and_keeps(tmp_path):
    root = tmp_path / "snapshots"
    paths = _store(root)
    before = _bytes(root)
    run = CliRunner().invoke(
        cli,
        ["snapshot-purge", "--provider", "sharadar", "--dry-run", "--store-root", str(root)],
    )
    assert run.exit_code == 0, run.output
    lines = run.output.splitlines()
    for source in SHARADAR_SOURCES:
        assert f"would delete {paths[source]}" in lines
    assert _bytes(root) == before


def test_no_arguments_one_usage_line(tmp_path, monkeypatch):
    root = tmp_path / "snapshots"
    monkeypatch.setattr(snapshot_store, "DEFAULT_ROOT", root)
    _store(root)
    before = _bytes(root)
    run = CliRunner().invoke(cli, ["snapshot-purge"])
    assert run.exit_code != 0
    assert len(run.output.splitlines()) == 1
    assert "usage" in run.output
    assert _bytes(root) == before
