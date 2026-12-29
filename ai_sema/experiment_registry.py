"""Typed experiment record and local file-backed JSONL registry.

Only format version 1 is supported; any other version is refused.
"""

from __future__ import annotations

import contextlib
import datetime
import fcntl
import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass, fields

from ai_sema.ledger import append_records

FORMAT_VERSION = 1

DEFAULT_REGISTRY_PATH = os.path.join(os.path.expanduser("~"), ".ai_sema", "experiments.jsonl")


class RecordError(ValueError):
    """A record was refused; the message states the reason."""


class DefaultRegistryRefused(RecordError):
    """A trial write to the default registry was refused; no final evaluation of its hypothesis is recorded there."""


def canonical_digest(obj) -> str:
    """The configuration digest; key order does not matter."""
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True)
class ExperimentRecord:
    hypothesis_id: str
    config_digest: str
    data_snapshot_id: str
    repository_commit: str
    metrics: dict
    verdict: str
    format_version: int

    def __post_init__(self) -> None:
        if type(self.format_version) is not int or self.format_version != FORMAT_VERSION:
            raise RecordError(
                f"unsupported format_version: {self.format_version!r}; supported: {FORMAT_VERSION}"
            )
        for name in ("hypothesis_id", "config_digest", "data_snapshot_id", "repository_commit", "verdict"):
            v = getattr(self, name)
            if not isinstance(v, str) or v == "":
                raise RecordError(f"field {name} must be a non-empty string")
        if not isinstance(self.metrics, dict):
            raise RecordError("field metrics must be a mapping")

    @classmethod
    def from_dict(cls, data: Mapping) -> ExperimentRecord:
        names = [f.name for f in fields(cls)]
        for name in names:
            if name not in data:
                raise RecordError(f"missing required field: {name}")
        for key in sorted(data):
            if key not in names:
                raise RecordError(f"unknown field: {key}")
        return cls(**{n: data[n] for n in names})

    def to_dict(self) -> dict:
        out = {f.name: getattr(self, f.name) for f in fields(self)}
        out["metrics"] = dict(self.metrics)
        return out

    @property
    def record_id(self) -> str:
        return canonical_digest(self.to_dict())[:12]


class ExperimentRegistry:
    FINAL_EVALUATION_KIND = "final_evaluation"

    def __init__(self, path: str | None = None):
        self.path = DEFAULT_REGISTRY_PATH if path is None else path

    def records(self) -> list[ExperimentRecord]:
        if not os.path.exists(self.path):
            return []
        out: list[ExperimentRecord] = []
        with open(self.path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    raise RecordError(f"{self.path}:{lineno}: invalid JSON") from None
                if isinstance(data, dict) and data.get("kind") == self.FINAL_EVALUATION_KIND:
                    continue
                out.append(ExperimentRecord.from_dict(data))
        return out

    def get(self, record_id: str) -> ExperimentRecord:
        for record in self.records():
            if record.record_id == record_id:
                return record
        raise RecordError(f"no record with id {record_id}")

    def append(self, data: Mapping) -> str:
        record = ExperimentRecord.from_dict(data)
        with self._lock():
            if any(record.record_id == existing.record_id for existing in self.records()):
                raise RecordError(f"record {record.record_id} already in registry")
            append_records([record.to_dict()], path=self.path)
        return record.record_id

    def append_trial(self, data: Mapping) -> str:
        """Append one search-trial record; the default registry is refused until its hypothesis has a final evaluation."""
        record = ExperimentRecord.from_dict(data)
        if os.path.abspath(self.path) == os.path.abspath(DEFAULT_REGISTRY_PATH):
            hypotheses = {r.record_id: r.hypothesis_id for r in self.records()}
            if not any(hypotheses.get(e["experiment_id"]) == record.hypothesis_id for e in self.final_evaluations()):
                raise DefaultRegistryRefused(
                    f"refusing trial write to default registry {self.path}: "
                    f"no final evaluation recorded for hypothesis {record.hypothesis_id}"
                )
        return self.append(record.to_dict())

    @contextlib.contextmanager
    def _lock(self):
        """Exclusive cross-process lock on a sidecar <path>.lock file (holds no data)."""
        os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
        with open(self.path + ".lock", "a") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def final_evaluations(self) -> list[dict]:
        if not os.path.exists(self.path):
            return []
        out: list[dict] = []
        with open(self.path, encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    raise RecordError(f"{self.path}:{lineno}: invalid JSON") from None
                if not isinstance(data, dict) or data.get("kind") != self.FINAL_EVALUATION_KIND:
                    continue
                version = data.get("format_version")
                if type(version) is not int or version != FORMAT_VERSION:
                    raise RecordError(f"unsupported format_version: {version!r}; supported: {FORMAT_VERSION}")
                out.append(data)
        return out

    def record_final_evaluation(
        self,
        experiment_id: str,
        holdout_id: str,
        metrics: dict,
        verdict: str,
        recorded_at: str | None = None,
    ) -> dict:
        """Record the one final holdout evaluation of an experiment; a second is refused."""
        if recorded_at is None:
            recorded_at = datetime.datetime.now(datetime.timezone.utc).isoformat()
        for name, v in (("holdout_id", holdout_id), ("verdict", verdict), ("recorded_at", recorded_at)):
            if not isinstance(v, str) or v == "":
                raise RecordError(f"field {name} must be a non-empty string")
        if not isinstance(metrics, dict):
            raise RecordError("field metrics must be a mapping")
        entry = {
            "kind": self.FINAL_EVALUATION_KIND,
            "experiment_id": experiment_id,
            "holdout_id": holdout_id,
            "metrics": dict(metrics),
            "verdict": verdict,
            "recorded_at": recorded_at,
            "format_version": FORMAT_VERSION,
        }
        with self._lock():
            self.get(experiment_id)
            for existing in self.final_evaluations():
                if existing["experiment_id"] == experiment_id:
                    raise RecordError(
                        f"final evaluation for {experiment_id} already recorded at "
                        f"{existing['recorded_at']} against holdout {existing['holdout_id']}"
                    )
            append_records([entry], path=self.path)
        return entry
