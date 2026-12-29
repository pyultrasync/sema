"""Read-only trial count per hypothesis across explicitly handed registry files. Never writes, locks, moves or rewrites a record; never globs or scans a default directory."""
from __future__ import annotations

import os
from collections import Counter
from dataclasses import dataclass

from ai_sema.experiment_registry import ExperimentRegistry, RecordError

DUPLICATE_PATH_REASON = "path handed more than once"
REFUSED_ERRORS = (OSError, UnicodeDecodeError, RecordError, TypeError)


@dataclass(frozen=True)
class TrialCount:
    per_file: dict[str, dict[str, int]]   # path as handed -> {hypothesis_id: trials}, hypotheses sorted
    totals: dict[str, int]                # hypothesis_id -> trials summed over readable files, sorted
    refused: tuple[tuple[str, str], ...]  # (path as handed, reason) in hand order


def _file_counts(path: str) -> dict[str, int]:
    os.stat(path)  # ExperimentRegistry.records() returns [] for a missing path; stat makes absence a refusal
    counts = Counter(record.hypothesis_id for record in ExperimentRegistry(path).records())
    return dict(sorted(counts.items()))


def count_trials(paths) -> TrialCount:
    if isinstance(paths, str):
        raise TypeError("paths must be a list of registry file paths, not one string")
    per_file: dict[str, dict[str, int]] = {}
    refused: list[tuple[str, str]] = []
    seen: set[str] = set()
    for path in paths:
        key = os.path.abspath(path)
        if key in seen:
            refused.append((path, DUPLICATE_PATH_REASON))
            continue
        seen.add(key)
        try:
            per_file[path] = _file_counts(path)
        except REFUSED_ERRORS as exc:
            refused.append((path, f"{type(exc).__name__}: {exc}"))
    totals: Counter = Counter()
    for counts in per_file.values():
        totals.update(counts)
    return TrialCount(per_file=per_file, totals=dict(sorted(totals.items())), refused=tuple(refused))
