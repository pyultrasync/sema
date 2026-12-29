"""Pin the default run's bounded parallel runner (pytest-xdist)."""

import importlib.util
import shlex
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYPROJECT = ROOT / "pyproject.toml"
WORKERS = "4"
DIST = "loadfile"
ACCEPTANCE_EXPR = "not acceptance"


def _data():
    return tomllib.loads(PYPROJECT.read_text())


def _addopts():
    return shlex.split(_data()["tool"]["pytest"]["ini_options"]["addopts"])


def _option(opts, flag):
    return opts[opts.index(flag) + 1]


def _leading_name(entry):
    name = ""
    for char in entry:
        if not (char.isalnum() or char in "-_."):
            break
        name += char
    return name.lower()


def _names(entries):
    return [_leading_name(entry) for entry in entries]


def test_addopts_runs_bounded_loadfile_workers():
    opts = _addopts()
    assert _option(opts, "-n") == WORKERS
    assert _option(opts, "--dist") == DIST


def test_addopts_keeps_acceptance_deselection():
    opts = _addopts()
    assert _option(opts, "-m") == ACCEPTANCE_EXPR
    assert opts.count("-m") == 1


def test_xdist_declared_in_dev_group():
    data = _data()
    assert "pytest-xdist" in _names(data["dependency-groups"]["dev"])
    assert "pytest-xdist" not in _names(data["project"]["dependencies"])


def test_xdist_plugin_loaded(pytestconfig):
    assert importlib.util.find_spec("xdist") is not None
    assert pytestconfig.pluginmanager.hasplugin("xdist")
