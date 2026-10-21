"""Make one ledger entry with one command (WU-0030).

Usage (from anywhere; ``tools/enter.sh`` is a one-line wrapper around this file)::

    tools/enter.sh ruling "S6 is in scope" --decision DEC-0039 --quote "owner's words"

What it does, in order, and stops with a one-line message at the first problem:

1. finds the repository it lives in, and refuses unless that is the ``develop``
   worktree (the only place ledger entries are made; ``main`` must not receive
   code or sequence numbers that collide);
2. refuses if the ledger file has uncommitted edits (the commit would carry them);
3. runs ``ledger.py verify``;
4. runs ``ledger.py append`` with the arguments it built (``--dry-run`` stops here
   and prints them);
5. runs ``ledger.py verify`` again;
6. commits the ledger file only, with the message ``Ledger: <type> <text>``;
7. prints the reminder for ``decisions.md`` and the command that syncs ``main``.

The tool holds no authority (GOV.38). It writes the actor and role it is given
(default: the git user name, role "human owner", because the owner runs it); it
does not decide who may make which entry. Running it is the owner's act.
It never touches ``main``, never rewrites history and never edits an old entry.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import importlib.util
import re
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LEDGER_REL = "docs/agent/governance/ledger.jsonl"
LEDGER_PY = ROOT / "tools" / "ledger.py"
# Types whose entries record the owner's own words (PRIME.1, GOV.50).
QUOTED_TYPES = ("authorization", "waiver", "ruling", "promotion", "commitment")
DEFAULT_AUTHORITY = "PRIME.1"
SELF_KEYS = ("quote", "source", "ruled_on", "act_date", "entered_on", "entered_after_run")


def sync_hint(files: list[str] | None = None) -> str:
    """Return the command that copies this entry to main: the ledger, plus the
    governed files the entry hashes (and nothing else)."""
    names = " ".join([LEDGER_REL, *(files or [])])
    return (
        "To bring this entry to main (run in the main worktree, when needed):\n"
        f"  git checkout develop -- {names}\n"
        "  git commit -m 'Sync ledger from develop'"
    )


def ledger_types() -> tuple[str, ...]:
    """Read the type list from ledger.py without running it."""
    spec = importlib.util.spec_from_file_location("ledger_types", LEDGER_PY)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return tuple(module.TYPES)


def fail(message: str) -> None:
    """Print one error line to stderr and exit with status 1."""
    sys.exit(f"enter: {message}")


def run(command: list[str], check: bool = True) -> subprocess.CompletedProcess:
    """Run a command in the repository root, capturing text output."""
    done = subprocess.run(
        command, cwd=ROOT, capture_output=True, text=True, check=False
    )
    if check and done.returncode != 0:
        detail = (done.stdout + done.stderr).strip()
        fail(f"`{' '.join(command[:3])}` failed:\n  " + detail.replace("\n", "\n  "))
    return done


def verify_ledger(when: str) -> None:
    """Run ``ledger.py verify``; stop with advice if the chain is broken."""
    done = run([sys.executable, "-I", str(LEDGER_PY), "verify"], check=False)
    if done.returncode != 0:
        fail(
            f"ledger verify failed {when}:\n  "
            + done.stdout.strip().replace("\n", "\n  ")
            + "\n  Do not edit the ledger. Stop and tell the agent; see README, "
            "'if verify fails'."
        )


def parse_date(text: str, label: str) -> str:
    """Return ``text`` if it is a real calendar date not after today."""
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", text):
        fail(f"{label} must look like 2026-10-21, got {text!r}")
    try:
        day = dt.date.fromisoformat(text)
    except ValueError:
        fail(f"{label} {text!r} is not a real date")
    if day > dt.date.today():
        fail(f"{label} {text} is in the future")
    return text


def git_value(*args: str) -> str:
    """Return the stripped output of a git command in the repository."""
    return run(["git", *args], check=False).stdout.strip()


def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser."""
    parser = argparse.ArgumentParser(
        description="Make one ledger entry (develop worktree only).",
        epilog=sync_hint(),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("type", help="ledger type, e.g. ruling, authorization, waiver")
    parser.add_argument("text", help="one-line summary of the act")
    parser.add_argument("--decision", help="decision id, e.g. DEC-0039")
    parser.add_argument("--quote", help="the owner's exact words")
    parser.add_argument("--date", help="date of the act, YYYY-MM-DD (default today)")
    parser.add_argument(
        "--retroactive",
        action="store_true",
        help="entry made after the act; requires --date (sets entered_after_run)",
    )
    parser.add_argument("--authority", help=f"default {DEFAULT_AUTHORITY}[; decision]")
    parser.add_argument("--files", nargs="*", help="governed files to hash (amendment)")
    parser.add_argument("--data", help="extra JSON object merged into the data field")
    parser.add_argument("--actor", help="default (terminal only): git user.name")
    parser.add_argument("--role", help="default (terminal only): human owner")
    parser.add_argument("--no-commit", action="store_true", help="append, do not commit")
    parser.add_argument("--dry-run", action="store_true", help="show, write nothing")
    return parser


def build_command(args: argparse.Namespace, actor: str) -> list[str]:
    """Build the ``ledger.py append`` command line from the options."""
    data: dict = {}
    if args.data:
        try:
            extra = json.loads(args.data)
        except json.JSONDecodeError as exc:
            fail(f"--data is not valid JSON: {exc}")
        if not isinstance(extra, dict):
            fail("--data must be a JSON object")
        clash = [key for key in SELF_KEYS if key in extra]
        if clash:
            fail(
                f"--data holds key(s) the tool sets itself: {', '.join(clash)}; "
                "use --quote, --decision, --date or --retroactive instead"
            )
        data.update(extra)
    if args.quote:
        data["quote"] = args.quote
    if args.decision:
        data["source"] = f"decisions.md {args.decision}"
    if args.retroactive:
        data["entered_after_run"] = True
        data["act_date"] = args.date
        data["entered_on"] = dt.date.today().isoformat()
    elif args.date:
        data["ruled_on"] = args.date
    else:
        data["ruled_on"] = dt.date.today().isoformat()
    authority = args.authority or DEFAULT_AUTHORITY
    if args.decision and args.decision not in authority:
        authority += f"; {args.decision}"
    summary = args.text + (
        " (recorded after the act; not entered at the time)" if args.retroactive else ""
    )
    command = [
        sys.executable, "-I", str(LEDGER_PY), "append",
        "--type", args.type, "--actor", actor, "--role", args.role,
        "--authority", authority, "--summary", summary,
        "--data", json.dumps(data, ensure_ascii=False, sort_keys=True),
    ]
    if args.files:
        command += ["--files", *args.files]
    return command


def main(argv: list[str] | None = None) -> None:
    """Check, append, verify, commit and print the reminders."""
    args = build_parser().parse_args(argv)
    if args.retroactive and not args.date:
        fail("--retroactive needs --date YYYY-MM-DD, the date of the act")
    interactive = sys.stdin.isatty()
    if not interactive and not (args.actor and args.role):
        fail(
            "stdin is not a terminal: pass --actor and --role explicitly "
            "(nothing is attributed to the owner by default)"
        )
    if args.type not in ledger_types():
        fail(f"unknown type {args.type!r}; one of: {', '.join(ledger_types())}")
    for name in args.files or []:
        if not (ROOT / name).is_file():
            fail(f"governed file not found: {name}")
    if args.date:
        parse_date(args.date, "--date")
    if not args.text.strip() or "\n" in args.text:
        fail("the text must be one non-empty line")
    branch = git_value("rev-parse", "--abbrev-ref", "HEAD")
    if branch != "develop":
        fail(
            f"this tree is on branch {branch!r}; ledger entries are made only in "
            "the develop worktree (never main, never a work-unit branch). "
            "Run the tools/enter.sh of the develop worktree instead."
        )
    if run(["git", "status", "--porcelain", "--", LEDGER_REL]).stdout.strip():
        fail(f"{LEDGER_REL} has uncommitted changes; commit or ask the agent first")
    actor = args.actor or git_value("config", "user.name")
    args.role = args.role or "human owner"
    if not actor:
        fail("no actor: set git user.name or pass --actor")
    if args.type in QUOTED_TYPES and not args.quote:
        if interactive and not args.dry_run:
            args.quote = input("Owner's exact words (empty to skip): ").strip() or None
        if not args.quote:
            if not interactive:
                fail(f"a {args.type} needs --quote (the owner's exact words)")
            print(f"enter: note: no --quote for a {args.type}; the ledger will not "
                  "hold the owner's words", file=sys.stderr)
    verify_ledger("before")
    command = build_command(args, actor)
    if args.dry_run:
        print("DRY RUN: nothing written. Would run:")
        print("  " + shlex.join(command))
        print(f"Commit message: Ledger: {args.type} {args.text}")
        return
    done = run(command)
    print(done.stdout.strip())
    verify_ledger("after")
    if args.no_commit:
        print(f"Not committed (--no-commit). Commit {LEDGER_REL} yourself.")
    else:
        message = f"Ledger: {args.type} {args.text}"
        added = run(["git", "add", "--", LEDGER_REL], check=False)
        made = (
            added
            if added.returncode
            else run(["git", "commit", "-m", message, "--", LEDGER_REL], check=False)
        )
        if made.returncode:
            sys.exit(
                f"enter: entry appended and verified, but NOT committed. Commit "
                f"{LEDGER_REL} yourself (message: {message!r}) and do NOT re-run.\n  "
                + (made.stdout + made.stderr).strip().replace("\n", "\n  ")
            )
        print(f"committed: {message}")
    print(f"Reminder: ask the agent to record the matching line in decisions.md"
          f"{' (' + args.decision + ')' if args.decision else ''}; records are "
          "written by the agent from your words.")
    print(sync_hint(args.files))


if __name__ == "__main__":
    main()
