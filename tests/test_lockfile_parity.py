"""Lock the committed uv.lock to pyproject.toml. Network-free: parses both files with tomllib, never runs a resolver."""

import shutil
import subprocess
import tomllib
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
LOCKFILE = ROOT / "uv.lock"
NAME_CHARS = frozenset("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789._-")


def _canonical(name: str) -> str:
    s = name.lower().replace("_", "-").replace(".", "-")
    while "--" in s:
        s = s.replace("--", "-")
    return s


def _specifier(text: str) -> str:
    return ",".join(sorted(p.replace(" ", "") for p in text.split(",") if p.strip()))


def _marker(text) -> str | None:
    if not text:
        return None
    return text.strip().replace('"', "'")


def _parse_requirement(text: str) -> tuple:
    head, _, marker = text.partition(";")
    head = head.strip()
    end = 0
    while end < len(head) and head[end] in NAME_CHARS:
        end += 1
    name = head[:end]
    rest = head[len(name):].strip()
    extras = ()
    if rest.startswith("["):
        inner, _, after = rest[1:].partition("]")
        extras = tuple(sorted(_canonical(e.strip()) for e in inner.split(",") if e.strip()))
        rest = after.strip()
    if rest.startswith("@"):
        raise ValueError(f"direct URL requirement not supported: {text}")
    if rest.startswith("(") and rest.endswith(")"):
        rest = rest[1:-1]
    return (_canonical(name), extras, _specifier(rest), _marker(marker))


def _locked_requirement(entry: dict) -> tuple:
    return (
        _canonical(entry["name"]),
        tuple(sorted(_canonical(e) for e in entry.get("extras", []))),
        _specifier(entry.get("specifier", "")),
        _marker(entry.get("marker")),
    )


def _mismatches(pyproject_path: Path, lock_path: Path) -> list[str]:
    if not lock_path.is_file():
        return [f"{lock_path.name} is missing: run `uv lock`"]
    data = tomllib.loads(pyproject_path.read_text())
    lock = tomllib.loads(lock_path.read_text())
    project = data["project"]
    out = []
    if "optional-dependencies" in project:
        out.append("optional-dependencies declared but not compared: extend this test")
    declared = {"dependencies": frozenset(map(_parse_requirement, project.get("dependencies", [])))}
    for g, entries in data.get("dependency-groups", {}).items():
        if not all(isinstance(e, str) for e in entries):
            out.append(f"group {g}: non-string entry not compared: extend this test")
            continue
        declared[f"group:{g}"] = frozenset(map(_parse_requirement, entries))
    name = _canonical(project["name"])
    roots = [p for p in lock["package"] if p["name"] == name]
    if len(roots) != 1:
        out.append(f"uv.lock has {len(roots)} root packages named {name}")
        return out
    metadata = roots[0].get("metadata", {})
    locked = {"dependencies": frozenset(map(_locked_requirement, metadata.get("requires-dist", [])))}
    for g, entries in metadata.get("requires-dev", {}).items():
        locked[f"group:{g}"] = frozenset(map(_locked_requirement, entries))
    for k in sorted(declared.keys() | locked.keys()):
        want = declared.get(k, frozenset())
        have = locked.get(k, frozenset())
        for r in sorted(want - have):
            out.append(f"{k}: {r} declared in pyproject.toml but not in uv.lock")
        for r in sorted(have - want):
            out.append(f"{k}: {r} in uv.lock but not declared in pyproject.toml")
    if _specifier(lock.get("requires-python", "")) != _specifier(project.get("requires-python", "")):
        out.append("requires-python differs between pyproject.toml and uv.lock")
    return out


def test_committed_lockfile_matches_pyproject():
    assert _mismatches(PYPROJECT, LOCKFILE) == []


def test_lockfile_not_gitignored():
    if shutil.which("git") is None or not (ROOT / ".git").exists():
        pytest.skip("git or the repository checkout is unavailable")
    result = subprocess.run(["git", "check-ignore", "--no-index", "-q", "uv.lock"], cwd=ROOT)
    assert result.returncode == 1


FIXTURE_PYPROJECT = """\
[project]
name = "Demo_Pkg"
requires-python = ">=3.11"
dependencies = ["Foo_Bar >=1.0, <2", "baz", "qux[Extra_One]>=3"]

[dependency-groups]
dev = ["pytest>=9.1.1"]
"""

FIXTURE_LOCK = """\
version = 1
requires-python = ">=3.11"

[[package]]
name = "demo-pkg"

[package.metadata]
requires-dist = [{name="foo-bar", specifier="<2,>=1.0"}, {name="baz"}, {name="qux", extras=["extra-one"], specifier=">=3"}]

[package.metadata.requires-dev]
dev = [{name="pytest", specifier=">=9.1.1"}]
"""


def _write(tmp_path, pyproject_text, lock_text) -> tuple[Path, Path]:
    pyproject_path = tmp_path / "pyproject.toml"
    lock_path = tmp_path / "uv.lock"
    pyproject_path.write_text(pyproject_text)
    if lock_text is not None:
        lock_path.write_text(lock_text)
    return pyproject_path, lock_path


def test_fixture_matches_with_normalisation(tmp_path):
    assert _mismatches(*_write(tmp_path, FIXTURE_PYPROJECT, FIXTURE_LOCK)) == []


def test_missing_lockfile_reported(tmp_path):
    assert _mismatches(*_write(tmp_path, FIXTURE_PYPROJECT, None)) == ["uv.lock is missing: run `uv lock`"]


def test_dependency_missing_from_lock_reported(tmp_path):
    lock = FIXTURE_LOCK.replace('{name="baz"}, ', "")
    assert lock != FIXTURE_LOCK
    result = _mismatches(*_write(tmp_path, FIXTURE_PYPROJECT, lock))
    assert len(result) == 1
    assert result[0].startswith("dependencies: ('baz'")
    assert "declared in pyproject.toml but not in uv.lock" in result[0]


def test_specifier_drift_reported(tmp_path):
    lock = FIXTURE_LOCK.replace('"<2,>=1.0"', '">=1.0"')
    assert lock != FIXTURE_LOCK
    result = _mismatches(*_write(tmp_path, FIXTURE_PYPROJECT, lock))
    assert len(result) == 2
    assert result[0].endswith("declared in pyproject.toml but not in uv.lock")
    assert result[1].endswith("in uv.lock but not declared in pyproject.toml")


def test_dev_group_drift_reported(tmp_path):
    lock = FIXTURE_LOCK.replace('{name="pytest", specifier=">=9.1.1"}', '{name="pytest", specifier=">=8"}')
    assert lock != FIXTURE_LOCK
    result = _mismatches(*_write(tmp_path, FIXTURE_PYPROJECT, lock))
    assert result != []
    assert all(m.startswith("group:dev:") for m in result)


def test_requires_python_drift_reported(tmp_path):
    lock = FIXTURE_LOCK.replace('requires-python = ">=3.11"', 'requires-python = ">=3.12"')
    assert lock != FIXTURE_LOCK
    result = _mismatches(*_write(tmp_path, FIXTURE_PYPROJECT, lock))
    assert "requires-python differs between pyproject.toml and uv.lock" in result


def test_optional_dependencies_fail_loud(tmp_path):
    pyproject = FIXTURE_PYPROJECT.replace(
        "[dependency-groups]", '[project.optional-dependencies]\nx = ["baz"]\n\n[dependency-groups]'
    )
    assert pyproject != FIXTURE_PYPROJECT
    result = _mismatches(*_write(tmp_path, pyproject, FIXTURE_LOCK))
    assert "optional-dependencies declared but not compared: extend this test" in result
