"""Tests for scripts/mac_jobs.py with a fake launchd, sleep and clock."""

from __future__ import annotations

import importlib.util
import io
import plistlib
import shlex
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "mac_jobs.py"
spec = importlib.util.spec_from_file_location("mac_jobs", SCRIPT)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)

UID = 501
BOT = "com.pyultrasema.bot"
TREND = "com.pyultrasema.trend-send"
BASKET = "com.pyultrasema.stock-basket"
REFRESH = "com.pyultrasema.snapshot-refresh"
LABELS = [BOT, TREND, BASKET, REFRESH]


class FakeLaunchd:
    """Stands in for launchctl: remembers what is loaded and records each call."""

    def __init__(
        self, loaded=(), print_exit=None, bootout_exit=0, bootstrap_exit=0, linger=0
    ):
        self.loaded = set(loaded)
        self.print_exit = print_exit
        self.bootout_exit = bootout_exit
        self.bootstrap_exit = bootstrap_exit
        self.linger = linger  # prints after bootout that still report the job loaded
        self.leaving = {}
        self.calls = []  # (verb, label)

    def __call__(self, args):
        if len(args) == 3 and args[:2] == ["/bin/launchctl", "print"]:
            return self._print(args, args[2].rpartition("/")[2])
        if len(args) == 3 and args[:2] == ["/bin/launchctl", "bootout"]:
            return self._bootout(args, args[2].rpartition("/")[2])
        if len(args) == 4 and args[:2] == ["/bin/launchctl", "bootstrap"]:
            return self._bootstrap(args)
        raise AssertionError(f"unexpected command: {args}")

    def _print(self, args, label):
        self.calls.append(("print", label))
        if self.print_exit is not None:
            return self._done(args, self.print_exit)
        if label in self.leaving:
            if self.leaving[label] == 0:
                del self.leaving[label]
                self.loaded.discard(label)
            else:
                self.leaving[label] -= 1
        return self._done(args, 0 if label in self.loaded else 113)

    def _bootout(self, args, label):
        self.calls.append(("bootout", label))
        if self.bootout_exit == 0:
            self.leaving[label] = self.linger
        return self._done(args, self.bootout_exit)

    def _bootstrap(self, args):
        label = plistlib.loads(Path(args[3]).read_bytes())["Label"]
        self.calls.append(("bootstrap", label))
        assert label not in self.loaded, f"{label} started while still loaded"
        if self.bootstrap_exit == 0:
            self.loaded.add(label)
        return self._done(args, self.bootstrap_exit)

    @staticmethod
    def _done(args, code):
        return subprocess.CompletedProcess(args, code, "", "reason" if code else "")

    def verbs(self, label=None):
        return [verb for verb, seen in self.calls if label in (None, seen)]


class FakeClock:
    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds

    def clock(self):
        return self.now


@pytest.fixture
def root(tmp_path):
    folder = tmp_path / "check out & <co>"
    (folder / ".venv" / "bin").mkdir(parents=True)
    (folder / ".venv" / "bin" / "python").touch()
    (folder / ".env").touch()
    return folder


@pytest.fixture
def jobs(root, tmp_path):
    return module.render_jobs(root, tmp_path)


@pytest.fixture
def agents(tmp_path):
    return tmp_path / "Library" / "LaunchAgents"


def run_install(jobs, root, agents, launchd, clock=None):
    clock = clock or FakeClock()
    out = io.StringIO()
    module.install(jobs, root, agents, UID, launchd, clock.sleep, clock.clock, out)
    return out.getvalue()


def expected_commands(root):
    python = f"{root}/.venv/bin/python"
    return {
        BOT: [python, "-m", "telegram_bot"],
        TREND: [python, "-m", "ai_sema", "trend-send"],
        BASKET: [python, "-m", "ai_sema.basket_artifact"],
        REFRESH: [
            python, "-m", "dotenv", "-f", f"{root}/.env", "run", "--no-override",
            python, "-m", "ai_sema", "snapshot-refresh",
        ],
    }


def existing_bot_file(agents):
    agents.mkdir(parents=True)
    path = agents / f"{BOT}.plist"
    path.write_bytes(b"earlier")
    return path


def test_rendered_jobs_are_valid_and_filled(jobs, root, tmp_path):
    assert len(jobs) == 4
    for job in jobs:
        path = tmp_path / "job.plist"
        path.write_bytes(plistlib.dumps(job))
        text = path.read_text()
        assert "__ROOT__" not in text
        assert "__HOME__" not in text
        assert plistlib.loads(path.read_bytes())["WorkingDirectory"] == str(root)


def test_labels_and_commands(jobs, root):
    commands = [(job["Label"], job["ProgramArguments"]) for job in jobs]
    assert commands == list(expected_commands(root).items())


def test_entry_points_exist():
    import ai_sema.basket_artifact
    import ai_sema.cli

    for name in ("telegram_bot.__main__", "ai_sema.__main__", "dotenv.__main__"):
        assert importlib.util.find_spec(name) is not None, name
    assert callable(ai_sema.basket_artifact.main)
    assert "trend-send" in ai_sema.cli.cli.commands
    assert "snapshot-refresh" in ai_sema.cli.cli.commands


def test_schedules(jobs):
    by_label = {job["Label"]: job for job in jobs}
    bot = by_label.pop(BOT)
    assert bot["KeepAlive"] is True
    assert bot["RunAtLoad"] is True
    assert "StartCalendarInterval" not in bot
    assert {label: job["StartCalendarInterval"] for label, job in by_label.items()} == {
        TREND: {"Hour": 8, "Minute": 0},
        BASKET: {"Hour": 7, "Minute": 0},
        REFRESH: {"Day": 2, "Hour": 6, "Minute": 0},
    }
    for job in by_label.values():
        assert "RunAtLoad" not in job
        assert "KeepAlive" not in job


def test_no_environment_block(jobs):
    assert len(jobs) == 4
    assert all("EnvironmentVariables" not in job for job in jobs)


def test_list_and_dry_run_change_nothing(jobs, root, tmp_path, monkeypatch, capsys):
    def refuse(*args, **kwargs):
        raise AssertionError("a command was run")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "run_command", refuse)
    monkeypatch.setattr(module.subprocess, "run", refuse)

    assert module.main([]) == 0
    lines = capsys.readouterr().out.splitlines()
    schedules = [
        "long-running, kept alive",
        "daily at 08:00 local time",
        "daily at 07:00 local time",
        "monthly on day 2 at 06:00 local time",
    ]
    assert len(lines) == 16
    for index, (label, command) in enumerate(expected_commands(root).items()):
        block = lines[index * 4 : index * 4 + 4]
        assert block[0] == label
        assert schedules[index] in block[1]
        assert shlex.join(command) in block[2]
        assert str(root) in block[3]

    assert module.main(["--dry-run"]) == 0
    text = capsys.readouterr().out
    for job in jobs:
        assert plistlib.dumps(job, sort_keys=False).decode() in text
    assert not (tmp_path / "Library").exists()


@pytest.mark.parametrize("linger", [0, 1])
def test_loaded_bot_is_gone_before_the_new_one_starts(jobs, root, agents, linger):
    launchd = FakeLaunchd(loaded=[BOT], linger=linger)
    run_install(jobs, root, agents, launchd)
    prints = ["print"] * (1 + linger)
    assert launchd.verbs(BOT) == ["print", "bootout", *prints, "bootstrap"]
    assert launchd.loaded == set(LABELS)


def test_bootout_failure_stops(jobs, root, agents):
    path = existing_bot_file(agents)
    launchd = FakeLaunchd(loaded=[BOT], bootout_exit=5)
    with pytest.raises(module.InstallFailed) as failure:
        run_install(jobs, root, agents, launchd)
    assert "exit 5: reason" in str(failure.value)
    assert launchd.calls == [("print", BOT), ("bootout", BOT)]
    assert path.read_bytes() == b"earlier"


def test_bot_that_never_unloads_stops(jobs, root, agents):
    path = existing_bot_file(agents)
    launchd = FakeLaunchd(loaded=[BOT], linger=10_000)
    clock = FakeClock()
    with pytest.raises(module.InstallFailed) as failure:
        run_install(jobs, root, agents, launchd, clock)
    assert "still loaded" in str(failure.value)
    assert clock.now >= module.UNLOAD_SECONDS
    assert "bootstrap" not in launchd.verbs()
    assert path.read_bytes() == b"earlier"


def test_unknown_print_exit_stops(jobs, root, agents):
    launchd = FakeLaunchd(loaded=[BOT], print_exit=1)
    with pytest.raises(module.InstallFailed) as failure:
        run_install(jobs, root, agents, launchd)
    assert "exit 1" in str(failure.value)
    assert launchd.calls == [("print", BOT)]


def patch_main(monkeypatch, tmp_path, root, launchd):
    def no_sleep(seconds):
        raise AssertionError("nothing was loaded, so nothing to wait for")

    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setattr(module, "ROOT", root)
    monkeypatch.setattr(module, "run_command", launchd)
    monkeypatch.setattr(module.time, "sleep", no_sleep)


def test_main_installs_all_when_nothing_is_loaded(
    jobs, root, agents, tmp_path, monkeypatch
):
    launchd = FakeLaunchd()
    patch_main(monkeypatch, tmp_path, root, launchd)
    assert module.main(["--install"]) == 0
    assert launchd.calls == [
        (verb, label) for label in LABELS for verb in ("print", "bootstrap")
    ]
    written = {path.name: plistlib.loads(path.read_bytes()) for path in agents.iterdir()}
    assert written == {f"{job['Label']}.plist": job for job in jobs}


def test_changed_file_is_kept_as_numbered_backup(jobs, root, agents):
    path = existing_bot_file(agents)
    first, second = agents / f"{BOT}.plist.bak-1", agents / f"{BOT}.plist.bak-2"

    assert first.name in run_install(jobs, root, agents, FakeLaunchd())
    assert first.read_bytes() == b"earlier"

    run_install(jobs, root, agents, FakeLaunchd())  # identical files: no backup
    assert len(list(agents.iterdir())) == 5

    path.write_bytes(b"later")
    assert second.name in run_install(jobs, root, agents, FakeLaunchd())
    assert first.read_bytes() == b"earlier"
    assert second.read_bytes() == b"later"
    assert len(list(agents.iterdir())) == 6


@pytest.mark.parametrize("missing", [".venv/bin/python", ".env"])
def test_incomplete_checkout_is_refused(jobs, root, agents, missing):
    (root / missing).unlink()
    launchd = FakeLaunchd()
    with pytest.raises(module.InstallFailed) as failure:
        run_install(jobs, root, agents, launchd)
    assert str(root / missing) in str(failure.value)
    assert launchd.calls == []
    assert not agents.exists()


def test_bootstrap_failure_through_main(root, tmp_path, monkeypatch, capsys):
    launchd = FakeLaunchd(bootstrap_exit=5)
    patch_main(monkeypatch, tmp_path, root, launchd)
    assert module.main(["--install"]) == 1
    err = capsys.readouterr().err
    assert err.startswith("FAIL: ")
    assert BOT in err
    assert launchd.calls == [("print", BOT), ("bootstrap", BOT)]
