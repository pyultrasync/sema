"""Local dated snapshot store for provider pulls.

Saves a pandas DataFrame or Series under a name built from a source label, an
as-of date and a pull date; lists held snapshot names; loads one back exactly.
Files are pandas pickles written atomically (temp file + os.replace). The
default root sits under the git-ignored ``state/`` folder. Nothing calls this
module yet.
"""
from __future__ import annotations

import datetime
import os
import string
from pathlib import Path

import pandas as pd

DEFAULT_ROOT = Path(__file__).resolve().parent.parent / "state" / "snapshots"
GITIGNORE_ENTRY = "state/"
SNAPSHOT_SUFFIX = ".pkl"
NAME_SEPARATOR = "__"
_SOURCE_CHARS = frozenset(string.ascii_lowercase + string.digits + "-")


class SnapshotNotFoundError(LookupError):
    """Raised when a requested snapshot name is not held by the store."""


class SnapshotExistsError(FileExistsError):
    """Raised when saving onto an existing snapshot name without overwrite=True."""


def _require_date(label: str, value) -> None:
    if type(value) is not datetime.date:
        raise TypeError(f"{label} must be a datetime.date, got {type(value).__name__}")


def snapshot_name(source: str, as_of: datetime.date, pulled_on: datetime.date) -> str:
    """Return the single snapshot name '<source>__<as_of ISO>__<pulled_on ISO>'."""
    if not source or not set(source) <= _SOURCE_CHARS:
        raise ValueError(
            f"source must be non-empty lowercase letters, digits or '-': {source!r}"
        )
    _require_date("as_of", as_of)
    _require_date("pulled_on", pulled_on)
    return NAME_SEPARATOR.join((source, as_of.isoformat(), pulled_on.isoformat()))


def list_snapshots(root: Path = DEFAULT_ROOT) -> list[str]:
    """Return the sorted names of every snapshot under ``root`` ([] if absent)."""
    if not root.is_dir():
        return []
    return sorted(
        p.stem for p in root.iterdir() if p.is_file() and p.suffix == SNAPSHOT_SUFFIX
    )


def save_snapshot(
    data,
    *,
    source: str,
    as_of: datetime.date,
    pulled_on: datetime.date,
    root: Path = DEFAULT_ROOT,
    overwrite: bool = False,
    keep_existing: bool = False,
) -> str:
    """Save ``data`` and return its snapshot name; refuse to replace unless overwrite=True.

    With keep_existing=True a name already held is returned and its file is left untouched.
    """
    if not isinstance(data, (pd.DataFrame, pd.Series)):
        raise TypeError(
            f"data must be a pandas DataFrame or Series, got {type(data).__name__}"
        )
    name = snapshot_name(source, as_of, pulled_on)
    path = root / f"{name}{SNAPSHOT_SUFFIX}"
    if keep_existing and path.exists():
        return name
    if path.exists() and not overwrite:
        raise SnapshotExistsError(
            f"snapshot {name!r} already exists under {root}; pass overwrite=True to replace it"
        )
    root.mkdir(parents=True, exist_ok=True)
    tmp = root / f"{name}{SNAPSHOT_SUFFIX}.tmp"
    pd.to_pickle(data, tmp)
    os.replace(tmp, path)
    return name


def load_snapshot(name: str, root: Path = DEFAULT_ROOT):
    """Load the snapshot called ``name``; raise SnapshotNotFoundError if not held."""
    if name not in list_snapshots(root):
        raise SnapshotNotFoundError(f"no snapshot named {name!r} under {root}")
    return pd.read_pickle(root / f"{name}{SNAPSHOT_SUFFIX}")
