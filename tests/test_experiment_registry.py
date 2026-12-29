"""Hermetic tests for the experiment record registry and its CLI."""

import json
from dataclasses import fields
from pathlib import Path

import pytest
from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.experiment_registry import (
    DEFAULT_REGISTRY_PATH,
    ExperimentRecord,
    ExperimentRegistry,
    RecordError,
    canonical_digest,
)

FIXTURE = Path(__file__).parent / "fixtures" / "experiment_registry.jsonl"
ROOT = Path(__file__).resolve().parent.parent

FIELD_NAMES = [
    "hypothesis_id",
    "config_digest",
    "data_snapshot_id",
    "repository_commit",
    "metrics",
    "verdict",
    "format_version",
]

VALID = {
    "hypothesis_id": "H-1",
    "config_digest": canonical_digest({"a": 1}),
    "data_snapshot_id": "snap-1",
    "repository_commit": "abc1234",
    "metrics": {"sharpe": 0.7},
    "verdict": "rejected",
    "format_version": 1,
}


def test_record_fields_are_exactly_required():
    assert [f.name for f in fields(ExperimentRecord)] == FIELD_NAMES


def test_round_trip(tmp_path):
    p = tmp_path / "experiments.jsonl"
    rid = ExperimentRegistry(str(p)).append(VALID)
    assert rid
    assert ExperimentRegistry(str(p)).records() == [ExperimentRecord.from_dict(VALID)]
    assert ExperimentRegistry(str(p)).get(rid) == ExperimentRecord.from_dict(VALID)


@pytest.mark.parametrize("name", FIELD_NAMES)
def test_missing_field_refused_nothing_written(tmp_path, name):
    p = tmp_path / "experiments.jsonl"
    data = {k: v for k, v in VALID.items() if k != name}
    with pytest.raises(RecordError, match=f"missing required field: {name}"):
        ExperimentRegistry(str(p)).append(data)
    assert not p.exists()


@pytest.mark.parametrize("version", [2, 0, "1", True, None])
def test_unsupported_format_version_refused(tmp_path, version):
    p = tmp_path / "experiments.jsonl"
    with pytest.raises(RecordError, match="unsupported format_version"):
        ExperimentRegistry(str(p)).append({**VALID, "format_version": version})
    assert not p.exists()


def test_unsupported_version_on_disk_refused(tmp_path):
    p = tmp_path / "experiments.jsonl"
    p.write_text(json.dumps({**VALID, "format_version": 2}) + "\n", encoding="utf-8")
    with pytest.raises(RecordError, match="unsupported format_version"):
        ExperimentRegistry(str(p)).records()


def test_unknown_field_refused(tmp_path):
    p = tmp_path / "experiments.jsonl"
    with pytest.raises(RecordError, match="unknown field: extra"):
        ExperimentRegistry(str(p)).append({**VALID, "extra": 1})
    assert not p.exists()


def test_duplicate_record_refused(tmp_path):
    p = tmp_path / "experiments.jsonl"
    registry = ExperimentRegistry(str(p))
    registry.append(VALID)
    with pytest.raises(RecordError, match="already in registry"):
        registry.append(VALID)
    assert len(registry.records()) == 1


def test_config_digest_key_order_invariant():
    assert canonical_digest({"a": 1, "b": {"x": 2, "y": 3}}) == canonical_digest(
        {"b": {"y": 3, "x": 2}, "a": 1}
    )


def test_config_digest_differs_for_different_configs():
    assert canonical_digest({"a": 1}) != canonical_digest({"a": 2})
    assert canonical_digest({"a": 1}) != canonical_digest({"b": 1})


def test_fixture_digests_pinned():
    records = ExperimentRegistry(str(FIXTURE)).records()
    assert [r.config_digest for r in records] == [
        canonical_digest({"lookback_months": 12}),
        canonical_digest({"lookback_months": 6}),
    ]


def test_default_registry_path_outside_repo():
    assert ROOT not in Path(DEFAULT_REGISTRY_PATH).resolve().parents


def test_cli_list_names_every_fixture_record():
    result = CliRunner().invoke(cli, ["experiments", "list", "--registry", str(FIXTURE)])
    assert result.exit_code == 0, result.output
    records = ExperimentRegistry(str(FIXTURE)).records()
    assert len(records) == 2
    for record in records:
        assert record.record_id in result.output
        assert record.hypothesis_id in result.output


def test_cli_show_prints_fields():
    rid = ExperimentRegistry(str(FIXTURE)).records()[1].record_id
    result = CliRunner().invoke(cli, ["experiments", "show", rid, "--registry", str(FIXTURE)])
    assert result.exit_code == 0, result.output
    for name in FIELD_NAMES:
        assert f"{name}: " in result.output
    assert "H-fixture-002" in result.output
    assert "snapshot-fixture-b" in result.output
    assert f"record_id: {rid}" in result.output


def test_cli_show_unknown_id_exits_nonzero():
    result = CliRunner().invoke(
        cli, ["experiments", "show", "nonexistent0", "--registry", str(FIXTURE)]
    )
    assert result.exit_code == 2
    assert "no record with id nonexistent0" in result.output


def test_cli_list_refuses_bad_registry(tmp_path):
    p = tmp_path / "experiments.jsonl"
    p.write_text(json.dumps({**VALID, "format_version": 2}) + "\n", encoding="utf-8")
    result = CliRunner().invoke(cli, ["experiments", "list", "--registry", str(p)])
    assert result.exit_code == 2
    assert "unsupported format_version" in result.output
