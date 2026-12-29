"""Keep .env.example complete: an AST census of every setting the code reads.

Reads source text only and executes no repo code. No regex.
"""

import ast
import subprocess
from pathlib import Path

import pytest
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / ".env.example"
SOURCES = ("ai_sema", "telegram_bot")
EXCLUDED_PARTS = frozenset({"__pycache__", ".venv"})
READ_CALLS = frozenset({"os.environ.get", "os.getenv"})
ENVIRON = "os.environ"
EXPECTED_SETTINGS = frozenset(
    {
        "AI_SEMA_DAILY_PANEL",
        "AI_SEMA_INDEX_TICKERS",
        "AI_SEMA_LEARNED_RANKER_SECOND_BLOCK",
        "AI_SEMA_LEARNING_BASKET_ELIGIBILITY",
        "AI_SEMA_LEDGER_PATH",
        "AI_SEMA_SCORE_COSTED_BENCHMARK",
        "AI_SEMA_SEARCH_LOOP",
        "AI_SEMA_SNAPSHOT_PIN",
        "AI_SEMA_SHARADAR_EXPORT",
        "ALLOWED_CHAT_ID",
        "AWS_REGION",
        "BOT_TOKEN",
        "EODHD_API_KEY",
        "NASDAQ_DATA_LINK_API_KEY",
        "NEWS_ARCHIVE_PATH",
        "NEWS_FEEDS",
        "PUBLIC_TREND_CHAT_ID",
        "PUBLIC_TREND_DATA_CREDIT",
        "PUBLIC_TREND_DISCLOSURE",
        "SEMA_BEDROCK_MODEL_ID",
        "SEMA_BEDROCK_REGION",
        "SEMA_LLM_BACKEND",
        "SEMA_LLM_CLI_BIN",
        "SEMA_LLM_CLI_TIMEOUT",
        "SEMA_TRACK_LEDGER",
        "SHARADAR_API_KEY",
    }
)


def _dotted(node):
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        prefix = _dotted(node.value)
        if prefix is not None:
            return prefix + "." + node.attr
    return None


def _module_constants(tree):
    constants = {}
    for stmt in tree.body:
        if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
            continue
        target = stmt.targets[0]
        value = stmt.value
        if (
            isinstance(target, ast.Name)
            and isinstance(value, ast.Constant)
            and isinstance(value.value, str)
        ):
            constants[target.id] = value.value
    return constants


def _key(arg, constants, where):
    if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
        return arg.value
    if isinstance(arg, ast.Name) and arg.id in constants:
        return constants[arg.id]
    raise AssertionError(f"unresolved setting name at {where}")


def _census_source(source, where):
    tree = ast.parse(source)
    constants = _module_constants(tree)
    found = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _dotted(node.func) in READ_CALLS and node.args:
            found.add(_key(node.args[0], constants, where))
        elif isinstance(node, ast.Subscript) and _dotted(node.value) == ENVIRON:
            found.add(_key(node.slice, constants, where))
    return found


def _repo_sources():
    for entry in SOURCES:
        path = ROOT / entry
        if path.is_file():
            yield path
            continue
        for file in sorted(path.rglob("*.py")):
            if not EXCLUDED_PARTS.intersection(file.relative_to(path).parts):
                yield file


def _census():
    found = set()
    for path in _repo_sources():
        found |= _census_source(path.read_text(), str(path.relative_to(ROOT)))
    return found


def _valid_line(line):
    if line == "" or line.startswith("#"):
        return True
    return line.count("=") == 1 and line.endswith("=") and line[:-1].isidentifier()


def test_template_is_tracked():
    result = subprocess.run(
        ["git", "ls-files", "--error-unmatch", ".env.example"],
        cwd=ROOT,
        capture_output=True,
    )
    assert result.returncode == 0


def test_template_lines_are_blank_comment_or_empty_key():
    bad = [line for line in TEMPLATE.read_text().splitlines() if not _valid_line(line)]
    assert bad == []


def test_census_matches_pinned_set():
    found = _census()
    assert found == EXPECTED_SETTINGS, (
        f"read but not pinned: {sorted(found - EXPECTED_SETTINGS)}; "
        f"pinned but not read: {sorted(EXPECTED_SETTINGS - found)}"
    )


def test_every_read_setting_is_a_template_key():
    keys = set(dotenv_values(TEMPLATE))
    assert _census() <= keys
    assert keys == EXPECTED_SETTINGS


def test_template_values_are_empty():
    assert all(value in (None, "") for value in dotenv_values(TEMPLATE).values())


def test_census_resolves_all_read_forms():
    source = "\n".join(
        [
            "import os",
            'NAME = "B"',
            'os.environ.get("A")',
            "os.getenv(NAME)",
            'os.environ["C"]',
        ]
    )
    assert _census_source(source, "synthetic") == {"A", "B", "C"}


def test_census_fails_loud_on_unresolved_name():
    with pytest.raises(AssertionError):
        _census_source("import os\nos.getenv(x)\n", "t")
