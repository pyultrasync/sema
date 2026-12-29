import json
import os

import pytest
from click.testing import CliRunner

from ai_sema.cli import cli
from ai_sema.experiment_registry import FORMAT_VERSION
from ai_sema.trial_count import DUPLICATE_PATH_REASON, TrialCount, count_trials


def _record(hypothesis, n):
    return dict(
        config_digest=f"digest-{n}",
        data_snapshot_id="snap",
        repository_commit="abc1234",
        metrics={},
        verdict="rejected",
        format_version=FORMAT_VERSION,
        hypothesis_id=hypothesis,
    )


def _write(path, rows):
    lines = [json.dumps(row, sort_keys=True) if isinstance(row, dict) else row for row in rows]
    path.write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    return path


def _file_a(tmp_path):
    return _write(tmp_path / "a.jsonl", [_record("H-a", 1), _record("H-a", 2), _record("H-b", 3)])


def _file_b(tmp_path):
    return _write(tmp_path / "b.jsonl", [_record("H-b", 4), _record("H-b", 5), _record("H-c", 6)])


def _missing_reason(missing):
    with pytest.raises(FileNotFoundError) as e:
        os.stat(missing)
    return f"FileNotFoundError: {e.value}"


def test_counts_per_file_and_totals(tmp_path):
    a = _file_a(tmp_path)
    b = _file_b(tmp_path)
    result = count_trials([str(a), str(b)])
    assert isinstance(result, TrialCount)
    assert result.per_file == {str(a): {"H-a": 2, "H-b": 1}, str(b): {"H-b": 2, "H-c": 1}}
    assert result.totals == {"H-a": 2, "H-b": 3, "H-c": 1}
    assert result.refused == ()


def test_missing_path_refused_readable_still_counted(tmp_path):
    a = _file_a(tmp_path)
    missing = tmp_path / "absent.jsonl"
    expected = _missing_reason(missing)
    result = count_trials([str(a), str(missing)])
    assert result.refused == ((str(missing), expected),)
    assert result.per_file == {str(a): {"H-a": 2, "H-b": 1}}
    assert result.totals == {"H-a": 2, "H-b": 1}


def test_invalid_json_refused(tmp_path):
    a = _file_a(tmp_path)
    bad = _write(tmp_path / "bad.jsonl", [_record("H-z", 9), "{not json"])
    result = count_trials([str(a), str(bad)])
    assert result.refused == ((str(bad), f"RecordError: {bad}:2: invalid JSON"),)
    assert result.per_file == {str(a): {"H-a": 2, "H-b": 1}}


def test_undecodable_file_refused(tmp_path):
    p = tmp_path / "undecodable.jsonl"
    p.write_bytes(b"\xff\xfe\x00")
    result = count_trials([str(p)])
    assert len(result.refused) == 1
    assert result.refused[0][0] == str(p)
    assert result.refused[0][1].startswith("UnicodeDecodeError: ")


def test_non_object_line_refused(tmp_path):
    p = _write(tmp_path / "scalar.jsonl", ["5"])
    result = count_trials([str(p)])
    assert result.refused[0][0] == str(p)
    assert result.refused[0][1].startswith("TypeError: ")


def test_missing_hypothesis_refuses_file(tmp_path):
    row = _record("H-a", 1)
    del row["hypothesis_id"]
    p = _write(tmp_path / "nohyp.jsonl", [row])
    result = count_trials([str(p)])
    assert result.refused == ((str(p), "RecordError: missing required field: hypothesis_id"),)
    assert str(p) not in result.per_file


def test_empty_hypothesis_refuses_file(tmp_path):
    p = _write(tmp_path / "emptyhyp.jsonl", [_record("", 1)])
    result = count_trials([str(p)])
    assert result.refused == ((str(p), "RecordError: field hypothesis_id must be a non-empty string"),)


def test_final_evaluation_lines_not_counted(tmp_path):
    final = {
        "kind": "final_evaluation",
        "format_version": 1,
        "experiment_id": "exp-1",
        "metrics": {},
    }
    p = _write(tmp_path / "final.jsonl", [_record("H-a", 1), json.dumps(final, sort_keys=True)])
    result = count_trials([str(p)])
    assert result.per_file == {str(p): {"H-a": 1}}


def test_duplicate_records_counted_as_recorded(tmp_path):
    row = _record("H-a", 1)
    a = _write(tmp_path / "a.jsonl", [row])
    b = _write(tmp_path / "b.jsonl", [row])
    result = count_trials([str(a), str(b)])
    assert result.totals == {"H-a": 2}


def test_duplicate_path_refused_once_counted(tmp_path):
    a = _file_a(tmp_path)
    result = count_trials([str(a), str(a)])
    assert result.per_file == {str(a): {"H-a": 2, "H-b": 1}}
    assert result.refused == ((str(a), DUPLICATE_PATH_REASON),)
    assert result.totals == {"H-a": 2, "H-b": 1}


def test_single_string_rejected(tmp_path):
    a = _file_a(tmp_path)
    with pytest.raises(TypeError):
        count_trials(str(a))


def test_count_changes_no_record(tmp_path):
    a = _file_a(tmp_path)
    b = _file_b(tmp_path)
    bad = _write(tmp_path / "bad.jsonl", [_record("H-z", 9), "{not json"])

    def snapshot():
        return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in (a, b, bad)}

    before = snapshot()
    listing_before = sorted(os.listdir(tmp_path))
    count_trials([str(a), str(b), str(bad)])
    assert snapshot() == before
    assert sorted(os.listdir(tmp_path)) == listing_before


def test_cli_count_output(tmp_path):
    a = _file_a(tmp_path)
    b = _file_b(tmp_path)
    result = CliRunner().invoke(cli, ["experiments", "count", str(a), str(b)])
    assert result.exit_code == 0
    assert result.output.splitlines() == [
        f"{a}  H-a  2",
        f"{a}  H-b  1",
        f"{b}  H-b  2",
        f"{b}  H-c  1",
        "total  H-a  2",
        "total  H-b  3",
        "total  H-c  1",
    ]


def test_cli_count_refusal_exits_2(tmp_path):
    a = _file_a(tmp_path)
    missing = tmp_path / "absent.jsonl"
    expected = _missing_reason(missing)
    result = CliRunner().invoke(cli, ["experiments", "count", str(a), str(missing)])
    assert result.exit_code == 2
    assert result.output.splitlines()[-1] == f"refused  {missing}  {expected}"
