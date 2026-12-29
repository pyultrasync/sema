"""List, preview or install the scheduled jobs on a Mac.

Usage, from the checkout that holds .venv and .env:

    python scripts/mac_jobs.py            list the jobs
    python scripts/mac_jobs.py --dry-run  print the rendered definitions
    python scripts/mac_jobs.py --install  replace the definitions and load them

Only --install writes files or contacts launchd. The jobs are defined in
mac_jobs.plist beside this script. All times are the Mac's local time.
"""

from __future__ import annotations

import argparse
import os
import plistlib
import shlex
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = Path(__file__).resolve().with_name("mac_jobs.plist")
LAUNCHCTL = "/bin/launchctl"
NOT_LOADED = 113  # launchctl print exit code for a job that is not loaded
UNLOAD_SECONDS = 30.0
POLL_SECONDS = 0.5


class InstallFailed(Exception):
    """The install stopped; the message says why."""


def run_command(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(args, capture_output=True, text=True, check=False)


def _fill(value, root: str, home: str):
    if isinstance(value, dict):
        return {key: _fill(item, root, home) for key, item in value.items()}
    if isinstance(value, list):
        return [_fill(item, root, home) for item in value]
    if isinstance(value, str):
        return value.replace("__ROOT__", root).replace("__HOME__", home)
    return value


def render_jobs(root, home) -> list[dict]:
    return _fill(plistlib.loads(TEMPLATE.read_bytes()), str(root), str(home))


def schedule_text(job: dict) -> str:
    if job.get("KeepAlive"):
        return "long-running, kept alive"
    when = job["StartCalendarInterval"]
    at = f"{when['Hour']:02d}:{when['Minute']:02d} local time"
    if "Day" in when:
        return f"monthly on day {when['Day']} at {at}"
    return f"daily at {at}"


def list_jobs(jobs, out) -> None:
    for job in jobs:
        print(job["Label"], file=out)
        print(f"  schedule: {schedule_text(job)}", file=out)
        print(f"  command: {shlex.join(job['ProgramArguments'])}", file=out)
        print(f"  folder: {job['WorkingDirectory']}", file=out)


def dry_run(jobs, agents_dir: Path, out) -> None:
    for job in jobs:
        print(agents_dir / f"{job['Label']}.plist", file=out)
        print(plistlib.dumps(job, sort_keys=False).decode(), file=out)


def _loaded(runner, target: str) -> bool:
    code = runner([LAUNCHCTL, "print", target]).returncode
    if code == 0:
        return True
    if code == NOT_LOADED:
        return False
    raise InstallFailed(
        f"cannot tell whether {target} is loaded (launchctl print exit {code})"
    )


def _unload(runner, sleep, clock, target: str) -> None:
    """Unload the job and return only once launchd confirms it is gone."""
    if not _loaded(runner, target):
        return
    res = runner([LAUNCHCTL, "bootout", target])
    if res.returncode != 0:
        raise InstallFailed(
            f"launchctl bootout {target} exit {res.returncode}: {res.stderr.strip()}"
        )
    deadline = clock() + UNLOAD_SECONDS
    while _loaded(runner, target):
        if clock() >= deadline:
            raise InstallFailed(
                f"{target} is still loaded {UNLOAD_SECONDS:g} seconds after bootout"
            )
        sleep(POLL_SECONDS)


def _write_job(agents_dir: Path, job: dict, out) -> Path:
    """Write the job's definition, keeping a different earlier file as a backup."""
    path = agents_dir / f"{job['Label']}.plist"
    data = plistlib.dumps(job, sort_keys=False)
    if path.exists():
        earlier = path.read_bytes()
        if earlier != data:
            number = 1
            while (backup := agents_dir / f"{path.name}.bak-{number}").exists():
                number += 1
            backup.write_bytes(earlier)
            print(f"kept the earlier file as {backup.name}", file=out)
    path.write_bytes(data)
    return path


def install(jobs, root: Path, agents_dir: Path, uid, runner, sleep, clock, out) -> None:
    for needed in (root / ".venv" / "bin" / "python", root / ".env"):
        if not needed.is_file():
            raise InstallFailed(f"{needed} is missing; nothing was changed")
    agents_dir.mkdir(parents=True, exist_ok=True)
    domain = f"gui/{uid}"
    for job in jobs:
        label = job["Label"]
        _unload(runner, sleep, clock, f"{domain}/{label}")
        path = _write_job(agents_dir, job, out)
        res = runner([LAUNCHCTL, "bootstrap", domain, str(path)])
        if res.returncode != 0:
            raise InstallFailed(
                f"launchctl bootstrap {label} exit {res.returncode}: "
                f"{res.stderr.strip()}; this job is not loaded, "
                "and the command can be run again"
            )
        print(f"installed {label}", file=out)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description="List, preview or install the scheduled jobs on a Mac. "
        "With no option, list them. Times are the Mac's local time."
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--dry-run",
        action="store_true",
        help="print the rendered definitions and change nothing",
    )
    group.add_argument(
        "--install",
        action="store_true",
        help="replace the definitions and load the jobs",
    )
    args = parser.parse_args(argv)
    home = Path.home()
    agents_dir = home / "Library" / "LaunchAgents"
    jobs = render_jobs(ROOT, home)
    if args.dry_run:
        dry_run(jobs, agents_dir, sys.stdout)
    elif args.install:
        try:
            install(
                jobs,
                ROOT,
                agents_dir,
                os.getuid(),
                run_command,
                time.sleep,
                time.monotonic,
                sys.stdout,
            )
        except InstallFailed as exc:
            print(f"FAIL: {exc}", file=sys.stderr)
            return 1
    else:
        list_jobs(jobs, sys.stdout)
    return 0


if __name__ == "__main__":
    sys.exit(main())
