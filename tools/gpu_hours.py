#!/usr/bin/env python3
"""Add up the GPU hours of the current week from the ``run.meta.json`` files.

The study can use at most 60 hours of GPU time in each calendar week. See
LPC.AUTH.3 (development compute and its expenditure) in
docs/agent/governance/authorizations.md. Each study run writes a small
file ``run.meta.json`` with its device, start time and end time. This tool
adds up the GPU time in those files for the current week. It refuses a new
run that could go past the cap. ``tools/run_preset.sh`` calls it before each
preset run. No module in ``lpcstudy/`` imports it.

Usage::

    python3 -I tools/gpu_hours.py [--root DIR]...
        [--now YYYY-MM-DDTHH:MM:SSZ] sum
    python3 -I tools/gpu_hours.py [--root DIR]... [--now ...] check --hours H

Where it looks (the roots). By default, it scans ``<worktree>/runs`` for
each worktree in ``git worktree list --porcelain``, plus
``<this repository>/runs``. A *worktree* is one checked-out copy of the
repository. All worktrees share one tally. If git fails, the tool scans
only ``<this repository>/runs`` and prints a note on stderr. The option
``--root`` (repeatable) replaces the default. The tool reads each
``**/run.meta.json`` once, by its resolved path. It does not follow
symlinks, and it reads no ``*.tmp`` file.

Which week. The current ISO week in UTC, from Monday 00:00Z up to, but not
including, the next Monday 00:00Z. Only the runs with ``device == "gpu"``
count.

What a run adds. The whole seconds of overlap between its ``[start, end)``
interval and the week. Thus the tool splits a run that crosses a week
boundary. An *open* run has an ``end_utc`` that is null or missing: it is
still running, or it was killed, or the machine was rebooted. The tool
counts it with ``end = min(now, start + 12 h)``. The 12 h is the timeout of
the wrapper, and it is the conservative choice.

The tool counts these cases as unreadable and names each one on stderr,
so that it skips none silently:

* A directory that it cannot list.
* A file that it cannot read, or that has another schema or a malformed
  field.
* A run that ends before it starts.
* An open run that starts after ``now``.

``sum`` reports them. ``check`` refuses with exit 65.

Output (stdout, one line)::

    week=2026-W42 gpu_hours=23.5000 gpu_seconds=84600 runs=4 open=2
    cpu_excluded=1 unreadable=0

``runs`` counts the GPU runs that overlap the week, ``open`` counts those among
them without an end, and ``cpu_excluded`` counts the non-GPU runs that overlap
the week.

Exit codes of ``check --hours H``, with H from 0 to 12:

* 65 if ``used + H * 3600 s > 60 h`` (exactly 60 h passes), or if a file
  or directory is unreadable.
* 64 on bad usage.
* 0 otherwise.

``sum`` exits 0, or 64 on bad usage. H = 12 reserves a whole run. The
``timeout 12h`` of the wrapper limits each run, so the weekly cap cannot be
passed. The rule is to refer to the owner before the cap.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

# Schema id of a meta file.
SCHEMA = "lpcstudy.run-meta/1"
# File name of a meta file.
META_NAME = "run.meta.json"
# Weekly GPU cap (s).
CAP_SECONDS = 60 * 3600
# Longest run, the timeout of the wrapper (s).
RUN_LIMIT_SECONDS = 12 * 3600
# Largest value of --hours (h).
MAX_HOURS = Decimal(12)
# strptime format of a UTC time stamp.
FORMAT = "%Y-%m-%dT%H:%M:%SZ"
# Pattern of a UTC time stamp, YYYY-MM-DDTHH:MM:SSZ.
STAMP = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")
# Exit code for bad usage.
EXIT_USAGE = 64
# Exit code for a refused start: the cap, or an unreadable file.
EXIT_CAP = 65


class BadMeta(Exception):
    """Signal a ``run.meta.json`` file or time string that is not usable.

    The message is the reason. The tool prints it next to the file name.
    """


@dataclass(frozen=True)
class Run:
    """Hold one run from a meta file.

    Attributes
    ----------
    device : str
        ``"cpu"`` or ``"gpu"``.
    start, end : int
        Start and end time, in epoch seconds (s since 1970-01-01 00:00 UTC).
        ``end`` is None while the run is open.
    """

    device: str
    start: int
    end: int | None


@dataclass
class Tally:
    """Hold the weekly tally and the counts that the report gives with it.

    Attributes
    ----------
    week : str
        ISO week id, for example ``"2026-W42"``.
    seconds : int
        GPU time in the week (s).
    runs, open_runs : int
        GPU runs that overlap the week, and the open runs among them.
    cpu_excluded : int
        Runs on another device that overlap the week.
    unreadable : list of (Path, str)
        One ``(path, reason)`` pair for each file or directory that the tool
        could not use, so that it skips none silently.
    """

    week: str
    seconds: int
    runs: int
    open_runs: int
    cpu_excluded: int
    unreadable: list[tuple[Path, str]]

    def line(self) -> str:
        """Return the one-line report that ``sum`` and ``check`` print."""
        return (
            f"week={self.week} gpu_hours={self.seconds / 3600:.4f} "
            f"gpu_seconds={self.seconds} runs={self.runs} "
            f"open={self.open_runs} cpu_excluded={self.cpu_excluded} "
            f"unreadable={len(self.unreadable)}"
        )


class Parser(argparse.ArgumentParser):
    """Parse arguments, and exit 64 on a usage error, not 2 as argparse does.

    Exit 64 is the code of this tool for bad usage. With it, the wrapper can
    tell a bad command line from a refused start (exit 65).
    """

    def error(self, message: str) -> None:  # type: ignore[override]
        """Print the error on one line and exit with status 64."""
        print(f"gpu_hours.py: {message}", file=sys.stderr)
        sys.exit(EXIT_USAGE)


def parse_stamp(text: object) -> int:
    """Return the epoch seconds of a ``YYYY-MM-DDTHH:MM:SSZ`` string.

    Raises
    ------
    BadMeta
        If ``text`` is not a string of exactly that form, or is not a real
        calendar time (for example month 13).
    """
    if not isinstance(text, str) or not STAMP.match(text):
        raise BadMeta(f"time {text!r} is not YYYY-MM-DDTHH:MM:SSZ")
    try:
        return int(
            dt.datetime.strptime(text, FORMAT)
            .replace(tzinfo=dt.timezone.utc)
            .timestamp()
        )
    except ValueError as error:
        raise BadMeta(f"time {text!r} is not a calendar time") from error


def week_bounds(now: int) -> tuple[str, int, int]:
    """Return the ISO week id and the epoch bounds of the week.

    The week is from Monday 00:00Z up to, but not including, the next
    Monday 00:00Z.

    Parameters
    ----------
    now : int
        Epoch time of a moment in the week (s).

    Returns
    -------
    tuple
        ``(week id, start, end)``, for example ``("2026-W42", start, end)``,
        with the bounds in epoch seconds.
    """
    moment = dt.datetime.fromtimestamp(now, dt.timezone.utc)
    year, week, weekday = moment.isocalendar()
    monday = (moment - dt.timedelta(days=weekday - 1)).replace(
        hour=0, minute=0, second=0, microsecond=0
    )
    start = int(monday.timestamp())
    return f"{year}-W{week:02d}", start, start + 7 * 86400


def load_run(path: Path) -> Run:
    """Read one meta file, make sure that it is usable, and return its run.

    Raises
    ------
    BadMeta
        With the reason, if the file is a symlink, cannot be read, is not
        JSON, is not an object of schema ``lpcstudy.run-meta/1``, has a device
        other than ``cpu`` or ``gpu``, has a malformed time, or ends before it
        starts.
    """
    if path.is_symlink():
        raise BadMeta("is a symlink (not followed)")
    try:
        data = json.loads(path.read_text())
    except (OSError, ValueError) as error:
        raise BadMeta(f"unreadable ({type(error).__name__})") from error
    if not isinstance(data, dict) or data.get("schema") != SCHEMA:
        raise BadMeta(f"schema is not {SCHEMA}")
    device = data.get("device")
    if device not in ("cpu", "gpu"):
        raise BadMeta(f"device {device!r} is not cpu or gpu")
    start = parse_stamp(data.get("start_utc"))
    end = None if data.get("end_utc") is None else parse_stamp(data["end_utc"])
    if end is not None and end < start:
        raise BadMeta("end_utc is before start_utc")
    return Run(device, start, end)


def find_meta_files(
    roots: list[Path],
) -> tuple[list[Path], list[tuple[Path, str]]]:
    """Return every ``run.meta.json`` under the roots, once each.

    The function does not follow a symlinked directory.

    Returns
    -------
    tuple
        The meta files, and the directories that it could not list, as
        ``(path, reason)`` pairs. The caller counts these directories as
        unreadable, so that it skips none silently.
    """
    seen: dict[Path, Path] = {}
    errors: dict[Path, str] = {}

    def on_error(error: OSError) -> None:
        """Record the first error of a directory that os.walk cannot list."""
        errors.setdefault(
            Path(error.filename or "?"),
            f"directory not readable ({type(error).__name__})",
        )

    for root in roots:
        for directory, _, names in os.walk(
            root, followlinks=False, onerror=on_error
        ):
            if META_NAME in names:
                path = Path(directory) / META_NAME
                seen.setdefault(path.resolve(), path)
    return sorted(seen.values()), sorted(errors.items())


def tally_week(
    files: list[Path], now: int, walk_errors: list[tuple[Path, str]]
) -> Tally:
    """Sum the GPU seconds of the ISO week of ``now`` over the meta files.

    Parameters
    ----------
    files : list of Path
        Meta files, each one time.
    now : int
        Epoch time (s). It selects the week and limits the open runs.
    walk_errors : list
        Directories that could not be listed. They are the first entries of
        the ``unreadable`` list.
    """
    week, week_start, week_end = week_bounds(now)
    total = runs = open_runs = cpu_excluded = 0
    unreadable: list[tuple[Path, str]] = list(walk_errors)
    for path in files:
        try:
            run = load_run(path)
            if run.end is None and run.start > now:
                raise BadMeta("open run starts after now")
        except BadMeta as error:
            unreadable.append((path, str(error)))
            continue
        end = (
            run.end
            if run.end is not None
            else min(now, run.start + RUN_LIMIT_SECONDS)
        )
        overlap = max(0, min(end, week_end) - max(run.start, week_start))
        if run.device != "gpu":
            cpu_excluded += overlap > 0
            continue
        if overlap > 0:
            runs += 1
            open_runs += run.end is None
            total += overlap
    return Tally(week, total, runs, open_runs, cpu_excluded, unreadable)


def default_roots(repo: Path) -> list[Path]:
    """Return ``<worktree>/runs`` for every git worktree, plus ``<repo>/runs``.

    If git fails, return only ``<repo>/runs`` and print a note on stderr.
    """
    roots = [repo / "runs"]
    try:
        done = subprocess.run(
            ["git", "-C", str(repo), "worktree", "list", "--porcelain"],
            capture_output=True,
            text=True,
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        done = None
    if done is None or done.returncode != 0:
        print(
            f"note: git worktree list failed; scanning only {repo / 'runs'}",
            file=sys.stderr,
        )
        return roots
    for line in done.stdout.splitlines():
        if line.startswith("worktree "):
            roots.append(Path(line[len("worktree ") :]) / "runs")
    return roots


def existing_roots(roots: list[Path]) -> list[Path]:
    """Return the roots that are directories.

    A missing ``runs/`` (a worktree with no run yet) holds no meta file, so
    no run is lost. ``main`` refuses an explicit ``--root`` that is missing.
    A root that occurs twice does no harm, because ``find_meta_files``
    counts each file once.
    """
    return [root for root in roots if root.is_dir()]


def parse_hours(text: str) -> Decimal:
    """Return the hours to reserve as an exact decimal in [0, 12].

    A Decimal, not a float, keeps the comparison with the cap exact.

    Raises
    ------
    ValueError
        If ``text`` is not a finite number in that range.
    """
    try:
        value = Decimal(text)
    except InvalidOperation as error:
        raise ValueError(f"--hours {text!r} is not a number") from error
    if not value.is_finite() or value < 0 or value > MAX_HOURS:
        raise ValueError(f"--hours {text!r} must be in [0, 12]")
    return value


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = Parser(
        description=(
            "Weekly GPU-hour tally from ``run.meta.json`` files "
            "(WU-0012.3, LPC.AUTH.3, DEVELOPMENT_WORKFLOW 4.5)."
        )
    )
    parser.add_argument(
        "--root",
        action="append",
        default=None,
        type=Path,
        metavar="DIR",
        help="directory to scan (repeatable); default: runs/ of every worktree",
    )
    parser.add_argument(
        "--now",
        default=None,
        metavar="ISO",
        help=(
            "current time YYYY-MM-DDTHH:MM:SSZ "
            "(tests only; the wrapper never passes it)"
        ),
    )
    sub = parser.add_subparsers(
        dest="command", required=True, parser_class=Parser
    )
    sub.add_parser("sum", help="report this week's GPU hours")
    check = sub.add_parser(
        "check", help="exit 65 if a start of H hours would pass 60 h"
    )
    check.add_argument(
        "--hours", required=True, help="hours to reserve, 0 to 12"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Run the tool and return the exit code.

    The codes are 0 (no problem), 64 (bad usage) and 65 (a refused start).
    The tool refuses a start if the cap would be passed, or if a file could
    not be read, because then the tally is not trustworthy.
    """
    args = build_parser().parse_args(argv)
    try:
        now = (
            int(dt.datetime.now(dt.timezone.utc).timestamp())
            if args.now is None
            else parse_stamp(args.now)
        )
        hours = (
            parse_hours(args.hours) if args.command == "check" else Decimal(0)
        )
    except (BadMeta, ValueError) as error:
        print(f"gpu_hours.py: {error}", file=sys.stderr)
        return EXIT_USAGE
    if args.root:
        missing = [str(r) for r in args.root if not r.is_dir()]
        if missing:
            print(
                "gpu_hours.py: --root is not a directory: "
                f"{', '.join(missing)}",
                file=sys.stderr,
            )
            return EXIT_USAGE
        roots = existing_roots(args.root)
    else:
        repo = Path(__file__).resolve().parents[1]
        roots = existing_roots(default_roots(repo))
    files, walk_errors = find_meta_files(roots)
    result = tally_week(files, now, walk_errors)
    print(result.line())
    for path, reason in result.unreadable:
        print(f"unreadable: {path}: {reason}", file=sys.stderr)
    if args.command == "sum":
        return 0
    if result.unreadable:
        print(
            f"refused: {len(result.unreadable)} unreadable file(s) or "
            "directory(ies), named above: "
            "the tally is not trustworthy (fail closed)",
            file=sys.stderr,
        )
        return EXIT_CAP
    needed = Decimal(result.seconds) + hours * 3600
    if needed > CAP_SECONDS:
        print(
            f"refused: {result.seconds / 3600:.2f} h used this week "
            f"({result.week}) + {hours} h "
            "reserved > 60 h weekly GPU cap (LPC.AUTH.3): refer before the cap",
            file=sys.stderr,
        )
        return EXIT_CAP
    return 0


if __name__ == "__main__":
    sys.exit(main())
