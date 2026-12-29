"""Keep removed modules removed: none resolves and no Python source in the repository imports one."""

import ast
from importlib.machinery import PathFinder
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REMOVED = (
    "ai_sema.backtester",
    "ai_sema.daily_runner",
    "ai_sema.downcap",
    "ai_sema.explain",
    "ai_sema.features",
    "ai_sema.indicators",
    "ai_sema.liquid_universe",
    "ai_sema.meta_label",
    "ai_sema.ml_rank",
    "ai_sema.neutralize",
    "ai_sema.overlay",
    "ai_sema.paper_report",
    "ai_sema.portfolio",
    "ai_sema.portfolio_backtest",
    "ai_sema.portfolio_tuner",
    "ai_sema.regime",
    "ai_sema.signals_insider",
    "ai_sema.signals_pead",
    "ai_sema.signals_reversal",
    "ai_sema.sizing",
    "ai_sema.walkforward",
    "signals",
    "telegram_bot.signal_provider",
)
UNTRACKED = "state"  # git-ignored run output, never repository source


def _resolves(name: str) -> bool:
    """Look only in this checkout: an editable install can point ai_sema at another one."""
    *parents, _ = name.split(".")
    return PathFinder.find_spec(name, [str(ROOT.joinpath(*parents))]) is not None


def _sources() -> list[Path]:
    tops = [top for top in ROOT.iterdir() if not top.name.startswith(".") and top.name != UNTRACKED]
    return [path for top in tops for path in ([top] if top.suffix == ".py" else top.rglob("*.py"))]


def _removed_imports(source: str, package: str) -> list[str]:
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = resolve_name("." * node.level + (node.module or ""), package)
            names.add(base)
            names.update(f"{base}.{alias.name}" for alias in node.names)
    return sorted(names.intersection(REMOVED))


@pytest.mark.parametrize("name", REMOVED)
def test_removed_module_does_not_resolve(name):
    assert not _resolves(name)


def test_kept_module_resolves():
    assert _resolves("ai_sema.news_archive")
    assert _resolves("telegram_bot.notifier")
    assert _resolves("ai_sema.contract_surface")


def test_no_source_imports_a_removed_module():
    found = {}
    for path in _sources():
        relative = path.relative_to(ROOT)
        hits = _removed_imports(path.read_text(encoding="utf-8"), ".".join(relative.parent.parts))
        if hits:
            found[relative.as_posix()] = hits
    assert found == {}


@pytest.mark.parametrize(
    "source",
    [
        "import ai_sema.portfolio\n",
        "from ai_sema.portfolio import equity\n",
        "from ai_sema import portfolio\n",
        "from . import portfolio\n",
        "from .portfolio import equity\n",
        "def late():\n    from ai_sema import portfolio as p\n    return p\n",
    ],
)
def test_import_of_a_removed_module_is_detected(source):
    assert _removed_imports(source, "ai_sema") == ["ai_sema.portfolio"]


@pytest.mark.parametrize("name", REMOVED)
def test_import_of_every_removed_module_is_detected(name):
    package, _, module = name.rpartition(".")
    source = f"from {package} import {module}\n" if package else f"import {module}\n"
    assert _removed_imports(source, "tests") == [name]


def test_similar_names_are_not_flagged():
    source = "from ai_sema import portfolio_report, signals\nfrom telegram_bot import notifier\n"
    assert _removed_imports(source, "ai_sema") == []
