"""Every CI job declares a job-level `timeout-minutes`.

Without it a hung job falls back to GitHub's 6-hour default. The check is a
line-based parse with no YAML dependency, and it reads only the `jobs:` block
(never the `on:` key).
It also checks that the owner-value battery job runs the battery and that its
failure is never ignored.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
CI_WORKFLOW = WORKFLOWS / "ci.yml"
JOB_INDENT = "  "
KEY_INDENT = "    "
TIMEOUT_KEY = "timeout-minutes:"
BATTERY_JOB = "  owner-value-battery:\n"
BATTERY_RUN = (
    'run: uv run pytest --override-ini="addopts=" -m acceptance'
    " tests/test_acceptance_owner_value.py"
)


def _workflow_files(directory: Path) -> list[Path]:
    return sorted(directory.glob("*.yml")) + sorted(directory.glob("*.yaml"))


def _indent_is(line: str, indent: str) -> bool:
    return line.startswith(indent) and not line.startswith(indent + " ")


def _job_timeouts(text: str) -> dict[str, str | None]:
    jobs: dict[str, str | None] = {}
    in_jobs = False
    current: str | None = None
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            in_jobs = line.rstrip() == "jobs:"
            current = None
            continue
        if not in_jobs:
            continue
        if _indent_is(line, JOB_INDENT) and line.rstrip().endswith(":"):
            current = line.strip()[:-1]
            jobs[current] = None
            continue
        s = line.strip()
        if current is not None and _indent_is(line, KEY_INDENT) and s.startswith(TIMEOUT_KEY):
            jobs[current] = s[len(TIMEOUT_KEY):].split("#")[0].strip()
    return jobs


def _missing(jobs: dict[str, str | None]) -> list[str]:
    return sorted(
        name
        for name, value in jobs.items()
        if value is None or not value.isdigit() or int(value) <= 0
    )


SAMPLE = """\
name: CI
on:
  pull_request:
jobs:
  a:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - run: uv run pytest
  b:
    runs-on: ubuntu-latest
    timeout-minutes: 45
    steps:
      - run: uv run pytest -m slow
  c:
    runs-on: ubuntu-latest
    timeout-minutes: 15
    steps:
      - run: uv run pytest -m acceptance
"""


def test_workflow_files_exist():
    files = _workflow_files(WORKFLOWS)
    assert files
    assert CI_WORKFLOW in files


def test_every_job_has_a_job_level_timeout():
    for path in _workflow_files(WORKFLOWS):
        jobs = _job_timeouts(path.read_text())
        assert jobs, f"{path.name}: no jobs found"
        assert _missing(jobs) == [], (
            f"{path.name}: jobs without a job-level integer timeout-minutes > 0: {_missing(jobs)}"
        )


def test_ci_job_limits():
    assert _job_timeouts(CI_WORKFLOW.read_text()) == {
        "tests": "15",
        "slow-tier": "45",
        "owner-value-battery": "15",
    }


def test_sample_passes():
    jobs = _job_timeouts(SAMPLE)
    assert _missing(jobs) == []
    assert set(jobs) == {"a", "b", "c"}


@pytest.mark.parametrize("job", ["a", "b", "c"])
def test_removing_a_timeout_is_caught(job):
    kept = []
    in_target = False
    for line in SAMPLE.splitlines():
        if _indent_is(line, JOB_INDENT):
            in_target = line.rstrip() == f"  {job}:"
        elif in_target and _indent_is(line, KEY_INDENT) and line.strip().startswith(TIMEOUT_KEY):
            continue
        kept.append(line)
    mutated = "\n".join(kept) + "\n"
    assert _missing(_job_timeouts(mutated)) == [job]


def test_step_level_timeout_does_not_count():
    text = (
        "on:\n"
        "  push:\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        "    steps:\n"
        "      - run: uv run pytest\n"
        "        timeout-minutes: 10\n"
    )
    assert _missing(_job_timeouts(text)) == ["build"]


@pytest.mark.parametrize("value", ["0", "-5", "abc", ""])
def test_non_positive_or_non_integer_is_caught(value):
    text = (
        "on:\n"
        "  push:\n"
        "jobs:\n"
        "  build:\n"
        "    runs-on: ubuntu-latest\n"
        f"    timeout-minutes: {value}\n"
        "    steps:\n"
        "      - run: uv run pytest\n"
    )
    assert _missing(_job_timeouts(text)) == ["build"]


def test_no_jobs_block_parses_empty():
    assert _job_timeouts("name: CI\non:\n  push:\n") == {}


def _job_lines(text: str, header: str) -> list[str]:
    lines = []
    in_jobs = in_job = False
    for line in text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        if not line.startswith(" "):
            in_jobs, in_job = line.rstrip() == "jobs:", False
        elif in_jobs and _indent_is(line, JOB_INDENT):
            in_job = line.rstrip() == header.rstrip()
        elif in_job:
            lines.append(line.strip().removeprefix("- ").lstrip())
    return lines


def _battery_problems(text: str) -> list[str]:
    lines = _job_lines(text, BATTERY_JOB)
    problems = [] if BATTERY_RUN in lines else ["no job step runs exactly the battery command"]
    for line in lines:
        ignored = "continue-on-error" in line and line != "continue-on-error: false"
        if ignored or line.startswith("if:"):
            problems.append(f"a battery failure can be ignored or skipped: {line}")
    return problems


def test_owner_value_battery_job_is_blocking():
    assert _battery_problems(CI_WORKFLOW.read_text()) == []


@pytest.mark.parametrize(
    ("old", "new"),
    [
        (BATTERY_JOB, "  renamed:\n"),
        (BATTERY_JOB, BATTERY_JOB + "    continue-on-error: true\n"),
        (BATTERY_JOB, BATTERY_JOB + "    continue-on-error: ${{ always() }}\n"),
        (BATTERY_JOB, BATTERY_JOB + "    if: false\n"),
        (BATTERY_RUN, "run: uv run pytest"),
        (BATTERY_RUN, BATTERY_RUN + " || true"),
        (BATTERY_RUN, BATTERY_RUN + "\n        continue-on-error: true"),
    ],
)
def test_non_blocking_battery_is_caught(old, new):
    text = CI_WORKFLOW.read_text()
    assert text.count(old) == 1
    assert len(_battery_problems(text.replace(old, new))) == 1


def test_explicit_false_and_other_jobs_are_accepted():
    text = CI_WORKFLOW.read_text()
    text = text.replace(BATTERY_JOB, BATTERY_JOB + "    continue-on-error: false\n")
    text = text.replace("  tests:\n", "  tests:\n    continue-on-error: true\n")
    assert text.count("continue-on-error") == 2
    assert _battery_problems(text) == []
