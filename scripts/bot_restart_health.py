"""Restart the bot's launch agent and report its health.

Restarts the launch agent with launchctl kickstart -k, reports the bot
processes and their established TCP connections, and never contacts Telegram.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time

DEFAULT_LABEL = "com.pyultrasema.bot"
LAUNCHCTL = "/bin/launchctl"
PS = "/bin/ps"
LSOF = "/usr/sbin/lsof"
BOT_ARGV_TAIL = ("-m", "telegram_bot")
SETTLE_SECONDS = 10.0
POLL_SECONDS = 0.5
EXIT_OK = 0
EXIT_UNHEALTHY = 1
EXIT_REFUSED = 2
EXIT_RESTART_FAILED = 3


def run_command(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, check=False)


def bot_processes(runner) -> list[tuple[str, str]]:
    res = runner([PS, "-axo", "pid=,stat=,command="])
    procs = []
    for line in res.stdout.splitlines():
        if not line.strip() or len(line.split(None, 2)) < 3:
            continue
        pid, stat, command = line.split(None, 2)
        if tuple(command.split()[-2:]) == BOT_ARGV_TAIL:
            procs.append((pid, stat))
    return procs


def connections(runner, pid: str) -> list[str] | str:
    res = runner([LSOF, "-nP", "-a", "-p", pid, "-iTCP", "-sTCP:ESTABLISHED"])
    rc = res.returncode
    stderr = res.stderr.strip()
    if rc == 0:
        return [
            row.split(None, 8)[8] for row in res.stdout.splitlines()[1:] if row.strip()
        ]
    if rc == 1 and stderr == "":
        return []
    first = stderr.splitlines()[0] if stderr else "no output"
    return f"unavailable (lsof exit {rc}: {first})"


def wait_for_bot(
    runner, sleep, clock, settle=SETTLE_SECONDS, poll=POLL_SECONDS
) -> list:
    deadline = clock() + settle
    while True:
        procs = bot_processes(runner)
        if procs or clock() >= deadline:
            return procs
        sleep(poll)


def report(runner, procs, out) -> int:
    print(f"bot processes: {len(procs)}", file=out)
    for pid, stat in procs:
        print(f"pid {pid} state {stat}", file=out)
        conns = connections(runner, pid)
        if isinstance(conns, str):
            print(f"  {conns}", file=out)
        elif not conns:
            print("  established: none", file=out)
        else:
            for name in conns:
                print(f"  established {name}", file=out)
    if len(procs) == 0:
        print("FAIL: no bot process running after restart", file=out)
        return EXIT_UNHEALTHY
    if len(procs) > 1:
        print(
            f"FAIL: {len(procs)} bot processes running; a second poller breaks the bot",
            file=out,
        )
        return EXIT_UNHEALTHY
    print("OK: one bot process running", file=out)
    return EXIT_OK


def restart_and_report(label, uid, runner, sleep, clock, out) -> int:
    target = f"gui/{uid}/{label}"
    res = runner([LAUNCHCTL, "print", target])
    if res.returncode != 0:
        print(
            f"refused: launch agent {label} is not installed or loaded in gui/{uid} "
            f"(launchctl print exit {res.returncode}); no restart, no report",
            file=out,
        )
        return EXIT_REFUSED
    res = runner([LAUNCHCTL, "kickstart", "-k", target])
    if res.returncode != 0:
        print(
            f"FAIL: launchctl kickstart -k {target} exit {res.returncode}: {res.stderr.strip()}",
            file=out,
        )
        return EXIT_RESTART_FAILED
    return report(runner, wait_for_bot(runner, sleep, clock), out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="Restart the bot launch agent and report its health."
    )
    parser.add_argument("--label", default=DEFAULT_LABEL)
    args = parser.parse_args(argv)
    return restart_and_report(
        args.label, os.getuid(), run_command, time.sleep, time.monotonic, sys.stdout
    )


if __name__ == "__main__":
    sys.exit(main())
