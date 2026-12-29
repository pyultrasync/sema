"""List every held snapshot with source, as-of, pull date, first/last month, row count and SHA-256 of the raw file bytes; report universe tickers absent from a return panel; write nothing."""

from __future__ import annotations

import dataclasses
import datetime
import hashlib
import pickle
from pathlib import Path

import pandas as pd

from ai_sema import month_end_returns, month_end_universe, snapshot_store

BAD_NAME = "bad-name"
UNREADABLE = "unreadable"
NOT_A_FRAME = "not-a-frame"
READ_ERRORS = (BAD_NAME, UNREADABLE, NOT_A_FRAME)

REFUSAL_REASONS = ("usage", "snapshot-missing", "snapshot-lacks-data")

USAGE = "usage: python -m ai_sema snapshot-fingerprint [--store-root DIR] [--universe NAME --panel NAME]"

# An empty file raises EOFError; truncated or garbage bytes raise UnpicklingError.
_LOAD_ERRORS = (EOFError, OSError, ValueError, pickle.UnpicklingError)


class FingerprintRefused(Exception):
    """A fingerprint request was refused; ``reason`` is always one of REFUSAL_REASONS."""

    def __init__(self, reason: str, detail: str) -> None:
        if reason not in REFUSAL_REASONS:
            raise ValueError(f"unknown refusal reason: {reason!r}")
        super().__init__(f"{reason}: {detail}")
        self.reason = reason
        self.detail = detail


@dataclasses.dataclass(frozen=True)
class Fingerprint:
    name: str
    source: str
    as_of: str
    pulled_on: str
    first_month: str
    last_month: str
    rows: int | None
    sha256: str
    error: str  # "" when readable, else one of READ_ERRORS.


def _digest(path: Path) -> str:
    # Raw bytes of the single <name>.pkl file; the store keeps one file per snapshot.
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _name_parts(name: str) -> tuple[str, str, str] | None:
    parts = name.split(snapshot_store.NAME_SEPARATOR)
    if len(parts) != 3:
        return None
    try:
        datetime.date.fromisoformat(parts[1])
        datetime.date.fromisoformat(parts[2])
    except ValueError:
        return None
    return tuple(parts)


def _month_label(value) -> str | None:
    if isinstance(value, (datetime.date, pd.Timestamp)):
        return value.strftime("%Y-%m")
    if isinstance(value, str):
        try:
            datetime.datetime.strptime(value, "%Y-%m")
        except ValueError:
            return None
        return value
    return None


def _month_span(data) -> tuple[str, str]:
    if isinstance(data, pd.DataFrame) and "month" in data.columns:
        labels = data["month"]
    else:
        labels = data.index
    mapped = [_month_label(v) for v in labels]
    if not mapped or None in mapped:
        return ("", "")
    return (min(mapped), max(mapped))


def fingerprint(name: str, root: Path = snapshot_store.DEFAULT_ROOT) -> Fingerprint:
    """Fingerprint one held snapshot; an unreadable file is reported, not raised."""
    path = root / f"{name}{snapshot_store.SNAPSHOT_SUFFIX}"
    sha = _digest(path)
    parts = _name_parts(name)
    source, as_of, pulled_on = parts or ("", "", "")
    try:
        data = snapshot_store.load_snapshot(name, root)
    except _LOAD_ERRORS:
        error = BAD_NAME if parts is None else UNREADABLE
        return Fingerprint(name, source, as_of, pulled_on, "", "", None, sha, error)
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        error = BAD_NAME if parts is None else NOT_A_FRAME
        return Fingerprint(name, source, as_of, pulled_on, "", "", None, sha, error)
    first, last = _month_span(data)
    error = BAD_NAME if parts is None else ""
    return Fingerprint(name, source, as_of, pulled_on, first, last, len(data), sha, error)


def fingerprints(root: Path = snapshot_store.DEFAULT_ROOT) -> list[Fingerprint]:
    """Fingerprint every held snapshot, in list_snapshots order."""
    return [fingerprint(n, root) for n in snapshot_store.list_snapshots(root)]


def _held(name: str, source: str, root: Path):
    if (
        name not in snapshot_store.list_snapshots(root)
        or name.split(snapshot_store.NAME_SEPARATOR)[0] != source
    ):
        raise FingerprintRefused("snapshot-missing", f"no {source} snapshot named {name!r} under {root}")
    return snapshot_store.load_snapshot(name, root)


def missing_tickers(
    universe_name: str, panel_name: str, root: Path = snapshot_store.DEFAULT_ROOT
) -> list[str]:
    """Return the sorted universe tickers that have no stock-role column in the panel."""
    universe = _held(universe_name, month_end_universe.SNAPSHOT_SOURCE, root)
    panel = _held(panel_name, month_end_returns.SNAPSHOT_SOURCE, root)
    if not isinstance(universe, pd.DataFrame) or "ticker" not in universe.columns:
        raise FingerprintRefused("snapshot-lacks-data", f"snapshot {universe_name} is not a month-end universe")
    if not isinstance(panel, pd.DataFrame) or panel.columns.nlevels != 3:
        raise FingerprintRefused("snapshot-lacks-data", f"snapshot {panel_name} is not a month-end return panel")
    held = {ticker for _field, role, ticker in panel.columns if role == month_end_returns.STOCK_ROLE}
    return sorted(set(universe["ticker"]) - held)


def render(rows: list[Fingerprint], root: Path) -> list[str]:
    """One line per fingerprint, or a single line saying the store is empty."""
    if not rows:
        return [f"no snapshots under {root}"]
    return [
        f"{r.name}  source={r.source or '-'}  as_of={r.as_of or '-'}  pulled_on={r.pulled_on or '-'}"
        f"  first_month={r.first_month or '-'}  last_month={r.last_month or '-'}"
        f"  rows={'-' if r.rows is None else r.rows}  sha256={r.sha256}"
        + (f"  error={r.error}" if r.error else "")
        for r in rows
    ]


def render_missing(universe_name: str, panel_name: str, missing: list[str]) -> list[str]:
    """A header line with the count, then one line per missing ticker."""
    header = f"universe {universe_name} vs panel {panel_name}: {len(missing)} missing"
    return [header] + [f"missing {t}" for t in missing]
