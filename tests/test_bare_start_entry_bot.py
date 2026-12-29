"""Regression lock: bare `python -m ai_sema` / `python -m telegram_bot` starts.

Importing either entry module must be inert (no output, no exit), and a bare
start with no command / no config must fail fast with a single-line
SystemExit message without dispatching to the click group, building the bot
application, or touching market data.
"""

import importlib
import os
import sys
import time

import pytest

import ai_sema.market_data
import telegram_bot.config


@pytest.fixture
def empty_env(monkeypatch):
    for k in list(os.environ):
        monkeypatch.delenv(k)
    monkeypatch.setattr(sys, "argv", ["ai_sema"])


def _fresh_import(monkeypatch, name):
    monkeypatch.delitem(sys.modules, name, raising=False)
    return importlib.import_module(name)


class _Recorder:
    def __init__(self):
        self.calls: list = []

    def __call__(self, *a, **k):
        self.calls.append((a, k))


def test_import_ai_sema_main_is_inert(empty_env, monkeypatch, capsys):
    _fresh_import(monkeypatch, "ai_sema.__main__")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_import_telegram_main_is_inert(empty_env, monkeypatch, capsys):
    _fresh_import(monkeypatch, "telegram_bot.__main__")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == ""


def test_ai_sema_main_bare_exit(empty_env, monkeypatch):
    mod = _fresh_import(monkeypatch, "ai_sema.__main__")
    rec_cli = _Recorder()
    monkeypatch.setattr(mod.cli, "main", rec_cli)
    rec_fetch = _Recorder()
    monkeypatch.setattr(ai_sema.market_data, "fetch_histories", rec_fetch)

    t0 = time.monotonic()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert time.monotonic() - t0 < 5

    msg = ei.value.code
    assert isinstance(msg, str)
    assert msg.strip()
    assert "\n" not in msg
    assert rec_cli.calls == []
    assert rec_fetch.calls == []


def test_ai_sema_main_forwards_args(empty_env, monkeypatch):
    mod = _fresh_import(monkeypatch, "ai_sema.__main__")
    rec = _Recorder()
    monkeypatch.setattr(mod.cli, "main", rec)

    mod.main(["--help"])

    assert len(rec.calls) == 1
    assert rec.calls[0][1]["args"] == ["--help"]


def test_telegram_main_bare_exit(empty_env, monkeypatch):
    mod = _fresh_import(monkeypatch, "telegram_bot.__main__")
    monkeypatch.setattr(telegram_bot.config, "load_dotenv", lambda *a, **k: False)
    rec_build = _Recorder()
    monkeypatch.setattr(mod, "build_application", rec_build)
    rec_fetch = _Recorder()
    monkeypatch.setattr(ai_sema.market_data, "fetch_histories", rec_fetch)

    t0 = time.monotonic()
    with pytest.raises(SystemExit) as ei:
        mod.main()
    assert time.monotonic() - t0 < 5

    msg = ei.value.code
    assert isinstance(msg, str)
    assert msg.strip()
    assert "\n" not in msg
    assert "BOT_TOKEN" in msg
    assert rec_build.calls == []
    assert rec_fetch.calls == []
