"""Hermetic tests for recording the one final holdout evaluation of an experiment."""

import subprocess
import sys
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.experiment_registry import (
    ExperimentRecord,
    ExperimentRegistry,
    RecordError,
    canonical_digest,
)

ROOT = Path(__file__).resolve().parent.parent

VALID = {
    "hypothesis_id": "H-1",
    "config_digest": canonical_digest({"a": 1}),
    "data_snapshot_id": "snap-1",
    "repository_commit": "abc1234",
    "metrics": {"sharpe": 0.7},
    "verdict": "rejected",
    "format_version": 1,
}

AT = "2026-10-13T00:00:00+00:00"

WORKER = (
    "import sys\n"
    "from ai_sema.experiment_registry import ExperimentRegistry, RecordError\n"
    "try:\n"
    "    ExperimentRegistry(sys.argv[1]).record_final_evaluation("
    "sys.argv[2], 'holdout-1', {}, 'accepted')\n"
    "except RecordError:\n"
    "    sys.exit(3)\n"
)


def test_first_final_evaluation_persists_exactly_one(tmp_path):
    p = tmp_path / "experiments.jsonl"
    reg = ExperimentRegistry(str(p))
    rid = reg.append(VALID)
    entry = reg.record_final_evaluation(
        rid, "holdout-2024", {"sharpe": 0.4}, "accepted", recorded_at=AT
    )
    assert entry == {
        "kind": "final_evaluation",
        "experiment_id": rid,
        "holdout_id": "holdout-2024",
        "metrics": {"sharpe": 0.4},
        "verdict": "accepted",
        "recorded_at": AT,
        "format_version": 1,
    }
    fresh = ExperimentRegistry(str(p))
    assert fresh.final_evaluations() == [entry]
    assert fresh.records() == [ExperimentRecord.from_dict(VALID)]


def test_second_final_evaluation_refused_with_reason(tmp_path):
    p = tmp_path / "experiments.jsonl"
    reg = ExperimentRegistry(str(p))
    rid = reg.append(VALID)
    reg.record_final_evaluation(rid, "holdout-2024", {}, "accepted", recorded_at=AT)
    fresh = ExperimentRegistry(str(p))
    with pytest.raises(RecordError, match="already recorded") as exc:
        fresh.record_final_evaluation(rid, "holdout-2025", {}, "rejected")
    assert AT in str(exc.value)
    assert "holdout-2024" in str(exc.value)
    assert len(ExperimentRegistry(str(p)).final_evaluations()) == 1


def test_unknown_experiment_refused(tmp_path):
    p = tmp_path / "experiments.jsonl"
    reg = ExperimentRegistry(str(p))
    reg.append(VALID)
    with pytest.raises(RecordError, match="no record with id nonexistent0"):
        reg.record_final_evaluation("nonexistent0", "h", {}, "accepted")
    assert ExperimentRegistry(str(p)).final_evaluations() == []


@pytest.mark.parametrize(
    "kwargs",
    [
        {"holdout_id": ""},
        {"verdict": ""},
        {"metrics": []},
    ],
)
def test_invalid_fields_refused(tmp_path, kwargs):
    p = tmp_path / "experiments.jsonl"
    reg = ExperimentRegistry(str(p))
    rid = reg.append(VALID)
    args = {"holdout_id": "h", "metrics": {}, "verdict": "accepted"}
    args.update(kwargs)
    with pytest.raises(RecordError):
        reg.record_final_evaluation(rid, recorded_at=AT, **args)
    assert ExperimentRegistry(str(p)).final_evaluations() == []


def test_concurrent_processes_record_once(tmp_path):
    p = tmp_path / "experiments.jsonl"
    rid = ExperimentRegistry(str(p)).append(VALID)
    procs = [
        subprocess.Popen([sys.executable, "-c", WORKER, str(p), rid], cwd=ROOT)
        for _ in range(4)
    ]
    assert sorted(proc.wait(timeout=60) for proc in procs) == [0, 3, 3, 3]
    assert len(ExperimentRegistry(str(p)).final_evaluations()) == 1


def test_cli_list_skips_final_evaluation_lines(tmp_path):
    p = tmp_path / "experiments.jsonl"
    reg = ExperimentRegistry(str(p))
    rid = reg.append(VALID)
    reg.record_final_evaluation(rid, "holdout-2024", {}, "accepted", recorded_at=AT)
    result = CliRunner().invoke(cli, ["experiments", "list", "--registry", str(p)])
    assert result.exit_code == 0, result.output
    assert rid in result.output
