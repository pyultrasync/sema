from __future__ import annotations

import pytest

from ai_sema import ledger


def test_append_reload_roundtrip_preserves_order(tmp_path):
    path = str(tmp_path / "ledger.jsonl")
    first = ledger.build_daily_records(
        as_of="2026-07-01",
        signals=["A", "B", "C"],
        orders=[{"action": "BUY", "ticker": "A", "shares": 1.0, "price": 100.0, "notional": 100.0}],
        equity=100_000.0,
        cash=50_000.0,
    )
    ledger.append_records(first, path=path)

    # Fresh reader simulating a process restart.
    reloaded = ledger.read_records(path=path)
    assert reloaded == first
    assert [r["kind"] for r in reloaded] == ["signals", "orders", "equity"]

    # Appending again preserves prior rows in order.
    second = ledger.build_daily_records(
        as_of="2026-07-02",
        signals=["B", "A"],
        orders=[],
        equity=101_000.0,
        cash=51_000.0,
    )
    ledger.append_records(second, path=path)
    after = ledger.read_records(path=path)
    assert after == first + second


def test_read_missing_file_returns_empty(tmp_path):
    assert ledger.read_records(path=str(tmp_path / "nope.jsonl")) == []


def test_path_is_env_overridable_with_default(monkeypatch, tmp_path):
    monkeypatch.delenv(ledger.LEDGER_PATH_ENV, raising=False)
    assert ledger.resolve_ledger_path() == ledger.DEFAULT_LEDGER_PATH

    override = str(tmp_path / "custom.jsonl")
    monkeypatch.setenv(ledger.LEDGER_PATH_ENV, override)
    assert ledger.resolve_ledger_path() == override
    # Explicit path argument wins over the env var.
    assert ledger.resolve_ledger_path("/explicit.jsonl") == "/explicit.jsonl"


def test_append_creates_parent_directory(tmp_path):
    nested = str(tmp_path / "deep" / "dir" / "ledger.jsonl")
    ledger.append_records(
        ledger.build_daily_records("2026-07-03", ["A"], [], 1.0, 1.0), path=nested
    )
    assert ledger.read_records(path=nested) != []


def test_atomic_write_recovery(monkeypatch, tmp_path):
    path = str(tmp_path / "ledger.jsonl")

    # Populate the ledger with known content and snapshot its bytes.
    records = ledger.build_daily_records("2026-07-01", ["A"], [], 100_000.0, 50_000.0)
    ledger.append_records(records, path=path)
    with open(path, "rb") as f:
        original_bytes = f.read()

    # Patch the write seam to write partial bytes then raise OSError, simulating
    # a crash mid-write before os.replace can run.
    def bad_write(p: str, data: bytes) -> None:
        with open(p, "wb") as f:
            f.write(data[: len(data) // 2])
        raise OSError("simulated mid-write crash")

    monkeypatch.setattr(ledger, "_write_bytes", bad_write)

    new_records = ledger.build_daily_records("2026-07-02", ["B"], [], 101_000.0, 51_000.0)
    with pytest.raises(OSError):
        ledger.append_records(new_records, path=path)

    # The real ledger file must be byte-identical to the pre-write snapshot.
    with open(path, "rb") as f:
        after_bytes = f.read()
    assert after_bytes == original_bytes


def test_corrupt_file_recovery(tmp_path):
    path = tmp_path / "ledger.jsonl"
    invalid_bytes = b"this is not valid json\n{also bad"
    path.write_bytes(invalid_bytes)

    # Must not raise.
    result = ledger.read_records(path=str(path))

    # Returns a fresh empty ledger.
    assert result == []

    # The original corrupt content was renamed aside with a timestamp suffix.
    matches = list(tmp_path.glob("ledger.jsonl.corrupt.*"))
    assert len(matches) == 1
    assert matches[0].read_bytes() == invalid_bytes

    # The original path is gone (renamed); reads return empty cleanly.
    assert not path.exists()
    assert ledger.read_records(path=str(path)) == []
