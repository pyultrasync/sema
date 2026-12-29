import pytest

from ai_sema import experiment_registry
from ai_sema.experiment_registry import DefaultRegistryRefused, ExperimentRegistry, RecordError, canonical_digest


def _trial(i, hypothesis="H-search"):
    return {
        "hypothesis_id": hypothesis,
        "config_digest": canonical_digest({"trial": i}),
        "data_snapshot_id": "snap-1",
        "repository_commit": "abc1234",
        "metrics": {"sharpe": 0.1},
        "verdict": "rejected",
        "format_version": 1,
    }


@pytest.fixture(autouse=True)
def _patched_default(monkeypatch, tmp_path):
    # No test may touch the real default registry under the home directory.
    monkeypatch.setattr(experiment_registry, "DEFAULT_REGISTRY_PATH", str(tmp_path / "default" / "experiments.jsonl"))


def _line_count(path):
    with open(path, encoding="utf-8") as f:
        return sum(1 for line in f if line.strip())


def test_three_trials_three_records(tmp_path):
    reg = ExperimentRegistry(str(tmp_path / "trials.jsonl"))
    ids = [reg.append_trial(_trial(i)) for i in range(3)]
    assert len(reg.records()) == 3
    assert ids == [r.record_id for r in reg.records()]


def test_each_call_appends_exactly_one_line(tmp_path):
    path = tmp_path / "trials.jsonl"
    reg = ExperimentRegistry(str(path))
    for i in range(3):
        before = _line_count(path) if path.exists() else 0
        reg.append_trial(_trial(i))
        assert _line_count(path) == before + 1


def test_default_registry_refused_without_final():
    reg = ExperimentRegistry()
    with pytest.raises(DefaultRegistryRefused):
        reg.append_trial(_trial(0))
    assert reg.records() == []
    assert issubclass(DefaultRegistryRefused, RecordError)


def test_refusal_lifts_after_final_evaluation():
    reg = ExperimentRegistry()
    rid = reg.append(_trial(0))
    reg.record_final_evaluation(rid, "holdout-x", {"t": 1.0}, "pass")
    reg.append_trial(_trial(1))
    assert len(reg.records()) == 2


def test_final_for_other_hypothesis_does_not_lift():
    reg = ExperimentRegistry()
    rid = reg.append(_trial(0, "H-other"))
    reg.record_final_evaluation(rid, "holdout-x", {"t": 1.0}, "pass")
    with pytest.raises(DefaultRegistryRefused):
        reg.append_trial(_trial(1, "H-search"))


def test_explicit_path_needs_no_final(tmp_path):
    reg = ExperimentRegistry(str(tmp_path / "explicit" / "trials.jsonl"))
    rid = reg.append_trial(_trial(0))
    assert [r.record_id for r in reg.records()] == [rid]
    assert reg.final_evaluations() == []
