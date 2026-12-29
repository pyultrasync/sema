"""Lock every CI dependency install step to `uv sync --locked`.

This complements tests/test_lockfile_parity.py: that test checks that uv.lock
matches pyproject.toml, while this one checks that CI installs only from uv.lock.

A project install step is a `run:` command segment whose leading tokens equal
an entry in INSTALL_PREFIXES. `uv run`, `uv tool` and `uvx` are not project
installs.
It also checks that every install command in a fenced block of README.md is the same locked uv sync.
"""

from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
WORKFLOWS = ROOT / ".github" / "workflows"
INSTALL_PREFIXES = (
    ("uv", "sync"),
    ("uv", "pip", "install"),
    ("uv", "pip", "sync"),
    ("uv", "lock"),
    ("uv", "add"),
    ("pip", "install"),
    ("pip3", "install"),
    ("python", "-m", "pip", "install"),
    ("python3", "-m", "pip", "install"),
)
LOCKED_PREFIX = ("uv", "sync")
LOCKED_FLAG = "--locked"
UNLOCKING_FLAGS = frozenset(
    {"--frozen", "--upgrade", "-U", "--upgrade-package", "-P", "--no-install-project"}
)
BLOCK_SCALARS = frozenset({"|", "|-", "|+", ">", ">-", ">+"})


def _workflow_files(directory):
    return sorted(directory.glob("*.yml")) + sorted(directory.glob("*.yaml"))


def _run_values(text) -> list[str]:
    values = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("- "):
            s = s[2:].lstrip()
        if s.startswith("run:"):
            values.append(s[4:].strip())
    return values


def _segments(value) -> list[tuple[str, ...]]:
    segments = []
    for chunk in value.split("&&"):
        for part in chunk.split(";"):
            tokens = tuple(part.split())
            if tokens:
                segments.append(tokens)
    return segments


def _is_install(tokens):
    return any(tokens[: len(p)] == p for p in INSTALL_PREFIXES)


def _is_locked(tokens):
    return (
        tokens[:2] == LOCKED_PREFIX
        and LOCKED_FLAG in tokens
        and not (UNLOCKING_FLAGS & set(tokens))
    )


def _audit(paths) -> tuple[int, list[str]]:
    count = 0
    problems = []
    for path in paths:
        for value in _run_values(path.read_text()):
            if value in BLOCK_SCALARS:
                problems.append(
                    f"{path.name}: block-scalar run: not scanned: extend this test"
                )
                continue
            for tokens in _segments(value):
                if not _is_install(tokens):
                    continue
                count += 1
                if not _is_locked(tokens):
                    problems.append(
                        f"{path.name}: install step not locked: {' '.join(tokens)}"
                    )
    return count, problems


def _problems(paths) -> list[str]:
    count, problems = _audit(paths)
    if count == 0:
        return ["no dependency install step found"] + problems
    return problems


README = ROOT / "README.md"
FENCE = "```"


def _fenced_lines(text) -> list[str]:
    lines = []
    inside = False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith(FENCE):
            inside = not inside
            continue
        if inside and s and not s.startswith("#"):
            lines.append(s)
    return lines


def _readme_problems(text) -> list[str]:
    count = 0
    problems = []
    for line in _fenced_lines(text):
        for tokens in _segments(line):
            if not _is_install(tokens):
                continue
            count += 1
            if not _is_locked(tokens):
                problems.append(f"README.md: install step not locked: {' '.join(tokens)}")
    if count == 0:
        return ["README.md: no install instruction found"] + problems
    return problems


def _write_workflow(tmp_path, cmd):
    """Write w.yml shaped like ci.yml; cmd None omits the install step."""
    lines = [
        "name: CI",
        "on:",
        "  pull_request:",
        "jobs:",
        "  tests:",
        "    runs-on: ubuntu-latest",
        "    steps:",
        "      - uses: actions/checkout@v4",
        "      - uses: astral-sh/setup-uv@v5",
    ]
    if cmd is not None:
        lines.append(f"      - run: {cmd}")
    lines.append("      - run: uv run pytest")
    path = tmp_path / "w.yml"
    path.write_text("\n".join(lines) + "\n")
    return [path]


def test_workflows_discovered():
    assert _workflow_files(WORKFLOWS) != []


def test_every_ci_install_step_is_locked():
    assert _problems(_workflow_files(WORKFLOWS)) == []


def test_locked_sync_accepted(tmp_path):
    assert _problems(_write_workflow(tmp_path, "uv sync --locked")) == []


def test_bare_sync_flagged(tmp_path):
    assert _problems(_write_workflow(tmp_path, "uv sync")) == [
        "w.yml: install step not locked: uv sync"
    ]


def test_frozen_sync_flagged(tmp_path):
    assert len(_problems(_write_workflow(tmp_path, "uv sync --frozen"))) == 1


def test_locked_with_upgrade_flagged(tmp_path):
    assert len(_problems(_write_workflow(tmp_path, "uv sync --locked --upgrade"))) == 1


@pytest.mark.parametrize(
    "cmd",
    [
        "pip install -e .",
        "uv pip install -r requirements.txt",
        "python -m pip install .",
        "uv lock",
    ],
)
def test_pip_install_flagged(tmp_path, cmd):
    problems = _problems(_write_workflow(tmp_path, cmd))
    assert len(problems) == 1
    assert problems[0].startswith("w.yml: install step not locked: ")


def test_chained_command_scanned(tmp_path):
    problems = _problems(_write_workflow(tmp_path, "uv sync --locked && pip install foo"))
    assert len(problems) == 1


def test_zero_install_steps_fails(tmp_path):
    assert _problems(_write_workflow(tmp_path, None)) == [
        "no dependency install step found"
    ]


def test_block_scalar_fails_loud(tmp_path):
    problems = _problems(_write_workflow(tmp_path, "|\n        uv sync"))
    assert "w.yml: block-scalar run: not scanned: extend this test" in problems


def test_readme_install_instruction_is_locked():
    assert _readme_problems(README.read_text()) == []


def test_readme_editable_install_flagged():
    assert _readme_problems("```bash\nuv pip install -e .\npython -m telegram_bot\n```\n") == [
        "README.md: install step not locked: uv pip install -e ."
    ]


def test_readme_locked_sync_accepted():
    assert _readme_problems("```bash\nuv sync --locked\n```\n") == []


def test_readme_install_outside_fence_ignored_and_missing_fails():
    assert _readme_problems("uv sync --locked\n```bash\npython -m telegram_bot\n```\n") == [
        "README.md: no install instruction found"
    ]
