"""Lock the slow test tier and the missing-checkout skips assigned in tests/conftest.py."""

import os
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests.conftest import SLOW_FILES, SLOW_TESTS, _is_slow, _kept

ROOT = Path(__file__).resolve().parent.parent
SLOW_NODE = "tests/test_feature_panel.py::test_shuffled_rebuild_bytes_identical"


def test_explicit_slow_node_is_collected():
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", SLOW_NODE],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert SLOW_NODE in result.stdout.splitlines()
    assert "deselected" not in result.stdout


def test_default_args_deselect_slow():
    assert _kept(SLOW_NODE, frozenset({"tests"}), "not acceptance") is False


def test_marker_selection_keeps_slow():
    assert _kept(SLOW_NODE, frozenset({"tests"}), "slow") is True


@pytest.mark.parametrize(
    ("nodeid", "explicit"),
    [
        (SLOW_NODE, frozenset({"tests/test_feature_panel.py"})),
        (
            "tests/test_snapshot_refresh.py::test_refresh_adds_one_month_through_command[x]",
            frozenset({"tests/test_snapshot_refresh.py::test_refresh_adds_one_month_through_command"}),
        ),
    ],
    ids=["explicit_file", "explicit_param_base"],
)
def test_explicit_file_or_param_base_keeps_slow(nodeid, explicit):
    assert _kept(nodeid, explicit, "not acceptance") is True


def test_is_slow_membership():
    assert _is_slow("tests/test_score_trainer.py::test_ranker_purge") is True
    assert _is_slow(SLOW_NODE) is True
    assert _is_slow("tests/test_snapshot_refresh.py::test_refresh_adds_one_month_through_command[x]") is True
    assert _is_slow("tests/test_slow_tier.py::test_is_slow_membership") is False


def test_tier_entries_name_existing_files():
    paths = set(SLOW_FILES) | {e.split("::")[0] for e in SLOW_TESTS}
    for p in sorted(paths):
        assert (ROOT / p).is_file(), p


@pytest.mark.parametrize("broken_worktree", [False, True], ids=["no_checkout", "broken_worktree"])
def test_git_tests_skip_only_without_checkout(tmp_path, broken_worktree):
    git_tests = {
        "tests.test_rebuild_resume::test_download_root_gitignored",
        "tests.test_settings_template::test_template_is_tracked",
        "tests.test_snapshot_store::test_default_root_is_gitignored",
    }
    source = tmp_path / "source"
    for name in ("ai_sema", "telegram_bot", "tests"):
        shutil.copytree(ROOT / name, source / name, ignore=shutil.ignore_patterns("__pycache__"))
    for name in ("pyproject.toml", ".gitignore", ".env.example"):
        shutil.copy(ROOT / name, source / name)
    if broken_worktree:
        (source / ".git").write_text(f"gitdir: {tmp_path / 'missing'}\n")
    report = tmp_path / "report.xml"
    result = subprocess.run(
        [
            sys.executable, "-m", "pytest", "-q", "-o", "addopts=", f"--junitxml={report}",
            "tests/test_rebuild_resume.py::test_download_root_gitignored",
            "tests/test_settings_template.py",
            "tests/test_snapshot_store.py",
        ],
        cwd=source,
        env={k: v for k, v in os.environ.items() if not k.startswith("GIT_")},
        capture_output=True,
        text=True,
    )
    assert result.returncode == int(broken_worktree), result.stdout + result.stderr
    cases = {f"{c.get('classname')}::{c.get('name')}": c for c in ET.parse(report).iter("testcase")}
    skipped = {n: c.find("skipped").get("message") for n, c in cases.items() if c.find("skipped") is not None}
    failed = {n for n, c in cases.items() if c.find("failure") is not None}
    assert skipped == ({} if broken_worktree else dict.fromkeys(git_tests, "the source is not a git checkout"))
    assert failed == (git_tests if broken_worktree else set())
    assert "tests.test_settings_template::test_census_matches_pinned_set" in cases
