"""Every tracked data file is declared in tracked_data_origins.toml with a permitted origin.

Data is whatever is not recognised as code, documentation or a named configuration file, so an
unknown extension counts as data. Only the declaration is checked, never the file's contents.
"""

import os
import subprocess
import tomllib
from pathlib import Path

import pytest

from tests.conftest import NO_CHECKOUT

ROOT = Path(__file__).resolve().parent.parent
LIST_NAME = "tracked_data_origins.toml"
ACCEPTED = ("seed-generated", "hand-typed", "public-symbols", "vendor-summary")
VENDOR_PRICES = "vendor-prices"
EXEMPT_SUFFIXES = frozenset({".py", ".md"})
CONFIG_FILES = frozenset({
    ".env.example",
    ".github/workflows/ci.yml",
    ".gitignore",
    "LICENSE",
    "holdout_policy.json",
    "pyproject.toml",
    "scripts/mac_jobs.plist",
    LIST_NAME,
    "uv.lock",
})


def _git(root: Path, *args: str) -> bytes:
    """Run git on root alone: an inherited GIT_DIR or GIT_INDEX_FILE would name another repository."""
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return subprocess.run(["git", *args], cwd=root, env=env, capture_output=True, check=True).stdout


def _problems(root: Path, origins: dict) -> list[str]:
    """One line per fault. Skips only without a .git entry (a file in a linked worktree); a git error raises."""
    if not (root / ".git").exists():
        pytest.skip(NO_CHECKOUT)
    tracked = {os.fsdecode(path) for path in _git(root, "ls-files", "-z").split(b"\0") if path}
    problems = [
        f"{path}: tracked data file not declared in {LIST_NAME}"
        for path in sorted(tracked - origins.keys() - CONFIG_FILES)
        if Path(path).suffix not in EXEMPT_SUFFIXES
    ]
    for path, origin in sorted(origins.items()):
        if path not in tracked:
            problems.append(f"{path}: declared in {LIST_NAME} but not tracked")
        elif origin == VENDOR_PRICES:
            problems.append(f"{path}: holds vendor prices, which may not be committed")
        elif origin not in ACCEPTED:
            problems.append(f"{path}: origin {origin!r} is not one of {', '.join(ACCEPTED)}")
    return problems


def test_every_tracked_data_file_has_a_permitted_origin():
    assert _problems(ROOT, tomllib.loads((ROOT / LIST_NAME).read_text(encoding="utf-8"))) == []


@pytest.fixture
def track(tmp_path, monkeypatch):
    """Return add(*paths): write and stage each path in a new repository, and return its root."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path))
    root = tmp_path / "repo"
    root.mkdir()
    _git(root, "init", "-q")

    def add(*paths: str) -> Path:
        for path in paths:
            (root / path).parent.mkdir(parents=True, exist_ok=True)
            (root / path).write_text("x\n", encoding="utf-8")
        _git(root, "add", "--", *paths)
        return root

    return add


def test_code_docs_config_and_accepted_origins_pass(track):
    root = track("a.py", "docs/b.md", *CONFIG_FILES, *ACCEPTED)
    assert _problems(root, {name: name for name in ACCEPTED}) == []


@pytest.mark.parametrize(
    "path", ["prices.csv", "prices.vendorpanel", "PRICES", "data/prix d'été.json", "data/holdout_policy.json"]
)
def test_an_unlisted_file_fails(track, path):
    assert _problems(track("a.py", path), {}) == [f"{path}: tracked data file not declared in {LIST_NAME}"]


def test_vendor_prices_fail(track):
    assert _problems(track("prices.csv"), {"prices.csv": VENDOR_PRICES}) == [
        "prices.csv: holds vendor prices, which may not be committed"
    ]


@pytest.mark.parametrize("origin", ["", "downloaded"])
def test_a_missing_or_unknown_origin_fails(track, origin):
    problems = _problems(track("prices.csv"), {"prices.csv": origin})
    assert len(problems) == 1
    assert problems[0].startswith(f"prices.csv: origin {origin!r} is not one of ")


def test_an_entry_no_longer_tracked_fails(track):
    root = track("prices.csv")
    _git(root, "rm", "-q", "--cached", "prices.csv")
    assert _problems(root, {"prices.csv": "hand-typed"}) == [
        f"prices.csv: declared in {LIST_NAME} but not tracked"
    ]


def test_a_linked_worktree_is_checked(track, tmp_path):
    root = track("prices.csv")
    _git(root, "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q", "-m", "x")
    linked = tmp_path / "linked"
    _git(root, "worktree", "add", "-q", "--detach", str(linked))
    assert (linked / ".git").is_file()
    assert _problems(linked, {}) == [f"prices.csv: tracked data file not declared in {LIST_NAME}"]


def test_no_version_control_skips_with_a_reason(tmp_path):
    with pytest.raises(pytest.skip.Exception, match=NO_CHECKOUT):
        _problems(tmp_path, {})


def test_a_git_failure_is_not_a_skip(tmp_path):
    (tmp_path / ".git").write_text("gitdir: missing\n", encoding="utf-8")
    with pytest.raises(subprocess.CalledProcessError):
        _problems(tmp_path, {})
