"""Hermetic tests for ai_sema.snapshot_store (writes only under tmp_path)."""
import datetime
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from ai_sema.snapshot_store import (
    DEFAULT_ROOT,
    GITIGNORE_ENTRY,
    SnapshotExistsError,
    SnapshotNotFoundError,
    list_snapshots,
    load_snapshot,
    save_snapshot,
    snapshot_name,
)

ROOT = Path(__file__).resolve().parent.parent
AS_OF = datetime.date(2026, 10, 9)
PULLED = datetime.date(2026, 10, 10)


def _yfinance_frame() -> pd.DataFrame:
    """5-row frame shaped like market_data._download_history output."""
    index = pd.date_range(
        "2026-10-05", periods=5, freq="D", tz="America/New_York", name="Date"
    )
    return pd.DataFrame(
        {
            "Open": [100.0, 101.0, 102.0, 103.0, 104.0],
            "High": [101.0, 102.0, 103.0, 104.0, 105.0],
            "Low": [99.0, 100.0, 101.0, 102.0, 103.0],
            "Close": [100.5, 101.5, 102.5, 103.5, 104.5],
            "Dividends": [0.0, 0.0, 0.25, 0.0, 0.0],
            "Volume": pd.array([1000, 2000, 3000, 4000, 5000], dtype="int64"),
        },
        index=index,
    )


def _sharadar_series() -> pd.Series:
    """float64 Series named 'SPY' on a naive DatetimeIndex (fetch_histories value shape)."""
    index = pd.date_range("2026-10-05", periods=5, freq="D")
    return pd.Series([400.0, 401.0, 402.0, 403.0, 404.0], index=index, name="SPY")


def test_round_trip_frame_is_identical(tmp_path):
    frame = _yfinance_frame()
    name = save_snapshot(
        frame, source="yfinance", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    loaded = load_snapshot(name, root=tmp_path)
    pd.testing.assert_frame_equal(loaded, frame, check_exact=True, check_freq=True)
    assert loaded.index.tz is not None and str(loaded.index.tz) == "America/New_York"
    assert loaded.dtypes.equals(frame.dtypes)
    assert loaded.index.name == "Date"


def test_round_trip_series_is_identical(tmp_path):
    series = _sharadar_series()
    name = save_snapshot(
        series, source="sharadar-sep", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    loaded = load_snapshot(name, root=tmp_path)
    pd.testing.assert_series_equal(loaded, series, check_exact=True)
    assert loaded.name == "SPY"


def test_load_missing_name_raises_named_error(tmp_path):
    with pytest.raises(SnapshotNotFoundError):
        load_snapshot("nope__2026-10-09__2026-10-10", root=tmp_path / "absent")
    save_snapshot(
        _yfinance_frame(), source="yfinance", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    with pytest.raises(SnapshotNotFoundError):
        load_snapshot("other__2026-10-09__2026-10-10", root=tmp_path)


def test_save_refuses_overwrite_by_default(tmp_path):
    original = _yfinance_frame()
    modified = original.copy()
    modified["Close"] = modified["Close"] * 2
    name = save_snapshot(
        original, source="yfinance", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    with pytest.raises(SnapshotExistsError):
        save_snapshot(
            modified, source="yfinance", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
        )
    pd.testing.assert_frame_equal(
        load_snapshot(name, root=tmp_path), original, check_exact=True
    )
    assert (
        save_snapshot(
            modified,
            source="yfinance",
            as_of=AS_OF,
            pulled_on=PULLED,
            root=tmp_path,
            overwrite=True,
        )
        == name
    )
    pd.testing.assert_frame_equal(
        load_snapshot(name, root=tmp_path), modified, check_exact=True
    )


def test_list_snapshots_sorted_names(tmp_path):
    assert list_snapshots(tmp_path / "absent") == []
    save_snapshot(
        _sharadar_series(), source="b-src", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    name = save_snapshot(
        _sharadar_series(), source="a-src", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
    )
    assert list_snapshots(tmp_path) == sorted(
        [snapshot_name("a-src", AS_OF, PULLED), snapshot_name("b-src", AS_OF, PULLED)]
    )
    assert name == snapshot_name("a-src", AS_OF, PULLED)
    assert name == "a-src__2026-10-09__2026-10-10"


def test_snapshot_name_rejects_bad_inputs():
    with pytest.raises(ValueError):
        snapshot_name("", AS_OF, PULLED)
    with pytest.raises(ValueError):
        snapshot_name("Bad/Src", AS_OF, PULLED)
    with pytest.raises(TypeError):
        snapshot_name("yfinance", datetime.datetime(2026, 10, 9), PULLED)
    with pytest.raises(TypeError):
        snapshot_name("yfinance", "2026-10-09", PULLED)


def test_save_rejects_non_pandas(tmp_path):
    with pytest.raises(TypeError):
        save_snapshot(
            {"a": 1}, source="yfinance", as_of=AS_OF, pulled_on=PULLED, root=tmp_path
        )
    assert list_snapshots(tmp_path) == []


def test_guard_fails_a_save_outside_the_temporary_store(tmp_path_factory):
    outside = tmp_path_factory.mktemp("outside")
    with pytest.raises(pytest.fail.Exception, match="temporary store"):
        save_snapshot(
            _sharadar_series(), source="a-src", as_of=AS_OF, pulled_on=PULLED, root=outside
        )
    assert list_snapshots(outside) == []


def test_default_root_is_gitignored():
    relative = DEFAULT_ROOT.relative_to(ROOT)
    assert relative.parts[0] + "/" == GITIGNORE_ENTRY
    assert GITIGNORE_ENTRY in (ROOT / ".gitignore").read_text().splitlines()
    result = subprocess.run(
        ["git", "check-ignore", "-q", str(relative / "x__2026-10-09__2026-10-10.pkl")],
        cwd=ROOT,
        capture_output=True,
    )
    assert result.returncode == 0
