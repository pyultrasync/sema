import subprocess
from types import SimpleNamespace

import pytest

from ai_sema import llm

BLANKS = ["", " ", "\t", "  \n "]


@pytest.fixture
def launches(monkeypatch):
    calls = []

    def fake(argv, **kw):
        calls.append((argv, kw))
        return SimpleNamespace(stdout="0.5")

    monkeypatch.setattr(subprocess, "run", fake)
    monkeypatch.setenv("SEMA_LLM_BACKEND", "cli")
    return calls


@pytest.mark.parametrize("value", BLANKS)
def test_blank_program_uses_default(monkeypatch, launches, value):
    monkeypatch.setenv("SEMA_LLM_CLI_BIN", value)
    monkeypatch.delenv("SEMA_LLM_CLI_TIMEOUT", raising=False)
    assert llm.score_text("t") == 0.5
    assert launches[0][0][0] == llm.DEFAULT_CLI_BIN
    assert launches[0][1]["timeout"] == llm.DEFAULT_CLI_TIMEOUT


@pytest.mark.parametrize("value", BLANKS)
def test_blank_timeout_uses_default(monkeypatch, launches, value):
    monkeypatch.setenv("SEMA_LLM_CLI_TIMEOUT", value)
    monkeypatch.delenv("SEMA_LLM_CLI_BIN", raising=False)
    assert llm.score_text("t") == 0.5
    assert launches[0][0][0] == llm.DEFAULT_CLI_BIN
    assert launches[0][1]["timeout"] == llm.DEFAULT_CLI_TIMEOUT


def test_non_blank_program_and_timeout_override(monkeypatch, launches):
    monkeypatch.setenv("SEMA_LLM_CLI_BIN", "my-llm")
    monkeypatch.setenv("SEMA_LLM_CLI_TIMEOUT", "7")
    assert llm.score_text("t") == 0.5
    assert launches[0][0][0] == "my-llm"
    assert launches[0][1]["timeout"] == 7
