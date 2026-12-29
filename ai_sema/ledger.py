"""Durable append-only paper track-record ledger.

Records three kinds of daily-run rows -- 'signals', 'orders', 'equity' -- as
one JSON object per line (JSONL) under an env-overridable on-disk path. Each
write atomically replaces the ledger file (write to temp, fsync, os.replace)
so a mid-write crash cannot corrupt the on-disk state. Reading recovers from
corruption automatically (rename aside with a timestamp suffix, start fresh).
"""
from __future__ import annotations

import datetime
import json
import os
import tempfile
from collections.abc import Mapping, Sequence

LEDGER_PATH_ENV = "AI_SEMA_LEDGER_PATH"
DEFAULT_LEDGER_PATH = os.path.join(
    os.path.expanduser("~"), ".ai_sema", "paper_ledger.jsonl"
)


def resolve_ledger_path(path: str | None = None) -> str:
    """Return the explicit path, else the env override, else the default.

    Resolved at call time (not import time) so the env override and per-test
    isolation take effect at runtime.
    """
    if path is not None:
        return path
    value = os.environ.get(LEDGER_PATH_ENV, "")
    return value if value.strip() else DEFAULT_LEDGER_PATH


def build_daily_records(
    as_of: str,
    signals: Sequence[str],
    orders: Sequence[Mapping],
    equity: float,
    cash: float,
) -> list[dict]:
    """Build the three dated records for one daily run (capture, not recompute)."""
    return [
        {"kind": "signals", "date": as_of, "signals": list(signals)},
        {"kind": "orders", "date": as_of, "orders": [dict(o) for o in orders]},
        {"kind": "equity", "date": as_of, "equity": float(equity), "cash": float(cash)},
    ]


def _write_bytes(path: str, data: bytes) -> None:
    """Write *data* to *path*, flushing and fsyncing before close.

    Single call site for temp-file writes — monkeypatch this seam in tests to
    inject mid-write failures without touching the real ledger path.
    """
    with open(path, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())


def append_records(records: Sequence[Mapping], path: str | None = None) -> str:
    """Atomically append records as JSONL. Returns the ledger path.

    Writes new content to a temp file in the same directory (guaranteeing a
    single-filesystem os.replace), then atomically swaps it into place.  A
    crash during the temp-file write leaves the original ledger untouched.
    """
    target = resolve_ledger_path(path)
    parent = os.path.dirname(target) or "."
    os.makedirs(parent, exist_ok=True)

    new_lines = "".join(json.dumps(rec, sort_keys=True) + "\n" for rec in records)

    if os.path.exists(target):
        with open(target, "rb") as f:
            existing = f.read()
    else:
        existing = b""

    combined = existing + new_lines.encode("utf-8")

    fd, tmp_path = tempfile.mkstemp(dir=parent)
    os.close(fd)
    try:
        _write_bytes(tmp_path, combined)
        os.replace(tmp_path, target)
    except Exception:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise

    return target


def read_records(path: str | None = None) -> list[dict]:
    """Re-read all records in file order; empty list if no file yet.

    On any JSON parse failure the corrupt file is renamed aside to
    ``<path>.corrupt.<utc-timestamp>`` and an empty list is returned — no
    exception propagates to the caller.
    """
    target = resolve_ledger_path(path)
    if not os.path.exists(target):
        return []
    try:
        out: list[dict] = []
        with open(target, "r", encoding="utf-8") as f:
            for line in f:
                stripped = line.strip()
                if stripped:
                    out.append(json.loads(stripped))
        return out
    except (json.JSONDecodeError, ValueError):
        ts = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%S%f")
        corrupt_path = f"{target}.corrupt.{ts}"
        try:
            os.rename(target, corrupt_path)
        except OSError:
            pass
        return []
