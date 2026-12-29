"""Tests for scripts/bot_restart_health.py with a fake runner, sleep and clock."""

from __future__ import annotations

import ast
import importlib.util
import io
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "bot_restart_health.py"
spec = importlib.util.spec_from_file_location("bot_restart_health", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

LABEL = "com.pyultrasema.bot"
TARGET = f"gui/501/{LABEL}"

PS_ONE = (
    "45314 S    /Users/x/pyultrasema/.venv/bin/python -m telegram_bot\n"
    "  900 S    /usr/bin/python3 scripts/bot_restart_health.py\n"
    "  901 S    /usr/bin/python3 -m telegram_bot.notifier\n"
)
LSOF_EST = (
    "COMMAND     PID USER   FD   TYPE DEVICE SIZE/OFF NODE NAME\n"
    "python3.1 45314 u   10u  IPv6 0xccf9fb542845ad7      0t0  TCP "
    "[2607:fa49::842e]:54126->[2001:67c:4e8:f004::9]:443 (ESTABLISHED)\n"
)
MISSING_STDERR = (
    "Bad request.\n"
    'Could not find service "com.pyultrasema.bot" in domain for user gui: 501\n'
)
EST_NAME = "[2607:fa49::842e]:54126->[2001:67c:4e8:f004::9]:443 (ESTABLISHED)"

OK = (0, "", "")


class FakeRunner:
    def __init__(self, answers):
        self.answers = {key: list(queue) for key, queue in answers.items()}
        self.calls = []

    def __call__(self, args):
        self.calls.append(list(args))
        if args[0] not in {module.LAUNCHCTL, module.PS, module.LSOF}:
            raise AssertionError(f"unexpected executable: {args[0]}")
        key = (args[0], args[1]) if args[0] == module.LAUNCHCTL else args[0]
        queue = self.answers[key]
        rc, stdout, stderr = queue.pop(0) if len(queue) > 1 else queue[0]
        return subprocess.CompletedProcess(args, rc, stdout, stderr)


class FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

    def clock(self):
        return self.now


def healthy_answers(ps=PS_ONE, lsof=(0, LSOF_EST, "")):
    return {
        (module.LAUNCHCTL, "print"): [OK],
        (module.LAUNCHCTL, "kickstart"): [OK],
        module.PS: ps if isinstance(ps, list) else [(0, ps, "")],
        module.LSOF: [lsof],
    }


def run(runner, clock, label=LABEL):
    out = io.StringIO()
    rc = module.restart_and_report(label, 501, runner, clock.sleep, clock.clock, out)
    return rc, out.getvalue()


def test_restart_reports_one_process():
    runner, clock = FakeRunner(healthy_answers()), FakeClock()
    rc, text = run(runner, clock)
    assert rc == module.EXIT_OK
    assert "bot processes: 1" in text
    assert "pid 45314 state S" in text
    assert EST_NAME in text
    assert "OK" in text
    assert "900" not in text
    assert "901" not in text
    assert runner.calls == [
        [module.LAUNCHCTL, "print", TARGET],
        [module.LAUNCHCTL, "kickstart", "-k", TARGET],
        [module.PS, "-axo", "pid=,stat=,command="],
        [module.LSOF, "-nP", "-a", "-p", "45314", "-iTCP", "-sTCP:ESTABLISHED"],
    ]


def test_refuses_when_agent_missing():
    runner = FakeRunner({(module.LAUNCHCTL, "print"): [(113, "", MISSING_STDERR)]})
    clock = FakeClock()
    rc, text = run(runner, clock)
    assert rc == module.EXIT_REFUSED
    assert "refused" in text
    assert "com.pyultrasema.bot" in text
    assert runner.calls == [[module.LAUNCHCTL, "print", TARGET]]
    assert clock.sleeps == []


def test_two_bot_processes_fail_loud():
    ps_two = (
        "45314 S    /x/.venv/bin/python -m telegram_bot\n"
        "45999 S    /x/.venv/bin/python -m telegram_bot\n"
    )
    runner, clock = FakeRunner(healthy_answers(ps=ps_two)), FakeClock()
    rc, text = run(runner, clock)
    assert rc == module.EXIT_UNHEALTHY
    assert "bot processes: 2" in text
    assert "second poller" in text
    lsof_pids = [call[4] for call in runner.calls if call[0] == module.LSOF]
    assert lsof_pids == ["45314", "45999"]


def test_no_process_waits_bounded_then_fails():
    runner, clock = FakeRunner(healthy_answers(ps="")), FakeClock()
    rc, text = run(runner, clock)
    assert rc == module.EXIT_UNHEALTHY
    assert "no bot process" in text
    assert sum(clock.sleeps) <= module.SETTLE_SECONDS + module.POLL_SECONDS
    assert len(clock.sleeps) <= 21
    assert not any(call[0] == module.LSOF for call in runner.calls)


def test_process_appears_after_poll():
    answers = healthy_answers(ps=[(0, "", ""), (0, PS_ONE, "")])
    runner, clock = FakeRunner(answers), FakeClock()
    rc, _ = run(runner, clock)
    assert rc == module.EXIT_OK
    assert clock.sleeps == [module.POLL_SECONDS]


def test_lsof_none_and_denied():
    runner = FakeRunner(healthy_answers(lsof=(1, "", "")))
    rc, text = run(runner, FakeClock())
    assert rc == module.EXIT_OK
    assert "established: none" in text

    denied = (1, "", "lsof: WARNING: can't stat()")
    runner = FakeRunner(healthy_answers(lsof=denied))
    _, text = run(runner, FakeClock())
    assert "unavailable (lsof exit 1" in text
    assert "established: none" not in text


def test_kickstart_failure_nonzero():
    answers = healthy_answers()
    answers[(module.LAUNCHCTL, "kickstart")] = [(1, "", "boom")]
    runner, clock = FakeRunner(answers), FakeClock()
    rc, text = run(runner, clock)
    assert rc == module.EXIT_RESTART_FAILED
    assert "kickstart -k" in text
    assert not any(call[0] == module.PS for call in runner.calls)


def test_label_override(monkeypatch):
    runner = FakeRunner({(module.LAUNCHCTL, "print"): [(113, "", MISSING_STDERR)]})
    run(runner, FakeClock(), label="com.example.other")
    assert runner.calls[0] == [module.LAUNCHCTL, "print", "gui/501/com.example.other"]

    captured = []

    def fake_restart(label, uid, runner, sleep, clock, out):
        captured.append(label)
        return module.EXIT_OK

    monkeypatch.setattr(module, "restart_and_report", fake_restart)
    assert module.main(["--label", "com.example.other"]) == module.EXIT_OK
    assert module.main([]) == module.EXIT_OK
    assert captured == ["com.example.other", module.DEFAULT_LABEL]


def test_no_network_or_telegram_reference():
    source = SCRIPT.read_text()
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            names.add(node.module.split(".")[0])
    assert names <= {"argparse", "os", "subprocess", "sys", "time", "__future__"}
    for banned in (
        "api.telegram.org",
        "BOT_TOKEN",
        "getUpdates",
        "getMe",
        "dotenv",
        "urllib",
        "http",
        "socket",
        "requests",
    ):
        assert banned not in source
