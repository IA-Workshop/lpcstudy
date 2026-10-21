"""Tests of ``tools/enter.py`` / ``enter.sh``, the one-command ledger entry (WU-0030).

The tool wraps ``ledger.py append`` with checks (develop worktree only, verify
before and after, clean ledger file) and a commit of the ledger file only. A
mistake could put an entry on the wrong branch or commit unrelated files, so
each promise is tested.

Reference for every test: the promises in the WU-0030 plan, applied by hand.
Each test builds a throwaway git repository in ``tmp_path`` holding copies of
``tools/ledger.py`` and ``tools/enter.py`` and a small ledger built with
``ledger.py`` itself; the real ledger is never read or written. Expected values
are written literally (exit codes, branch names, the entry fields, the commit
subject); nothing is taken from the tool's own output as a reference, except
that the ledger's own ``verify`` must report an intact chain.

Tolerance: none. Every outcome is a string, a boolean or an exit code compared
for exact equality; the only date arithmetic is whole calendar days.
"""

from __future__ import annotations

import datetime as dt
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

REAL_TOOLS = Path(__file__).resolve().parents[2] / "tools"
LEDGER_REL = "docs/agent/governance/ledger.jsonl"


def git(root: Path, *args: str) -> str:
    """Run git in ``root`` and return stripped stdout."""
    done = subprocess.run(
        ["git", *args], cwd=root, capture_output=True, text=True, check=True
    )
    return done.stdout.strip()


def make_repo(tmp_path: Path, branch: str = "develop") -> Path:
    """Build a throwaway repository with the two tools and a one-entry ledger."""
    root = tmp_path / "repo"
    (root / "tools").mkdir(parents=True)
    (root / "docs/agent/governance").mkdir(parents=True)
    for name in ("ledger.py", "enter.py", "enter.sh"):
        shutil.copy(REAL_TOOLS / name, root / "tools" / name)
    git(root, "init", "-q", "-b", branch)
    git(root, "config", "user.name", "Test Owner")
    git(root, "config", "user.email", "t@example.org")
    subprocess.run(
        [sys.executable, str(root / "tools/ledger.py"), "append", "--type", "note",
         "--actor", "t", "--role", "agent", "--summary", "seed entry"],
        check=True, capture_output=True,
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    return root


def enter(root: Path, *args: str) -> subprocess.CompletedProcess:
    """Run the shell wrapper from an unrelated cwd (tests promise (a))."""
    # Not a terminal: the tool demands an explicit actor and role (R2b).
    extra = []
    if "--actor" not in args:
        extra += ["--actor", "Test Owner"]
    if "--role" not in args:
        extra += ["--role", "human owner"]
    return subprocess.run(
        [str(root / "tools/enter.sh"), *args, *extra],
        cwd=root.parent, capture_output=True, text=True, check=False,
        stdin=subprocess.DEVNULL,
    )


def entries(root: Path) -> list[dict]:
    """Return the parsed ledger entries."""
    text = (root / LEDGER_REL).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def chain_intact(root: Path) -> bool:
    """Ask the repository's own ``ledger.py verify`` (independent of enter.py)."""
    done = subprocess.run(
        [sys.executable, str(root / "tools/ledger.py"), "verify"],
        capture_output=True, text=True,
    )
    return done.returncode == 0


def test_dry_run_writes_nothing_and_shows_command(tmp_path: Path) -> None:
    """Dry run exits 0, prints the command and message, leaves ledger and git alone."""
    root = make_repo(tmp_path)
    before = (root / LEDGER_REL).read_bytes()
    head = git(root, "rev-parse", "HEAD")
    done = enter(root, "ruling", "S6 in scope", "--decision", "DEC-0039",
                 "--quote", "owner words", "--dry-run")
    assert done.returncode == 0, done.stderr
    assert "DRY RUN" in done.stdout and "--type ruling" in done.stdout
    assert "Ledger: ruling S6 in scope" in done.stdout
    assert (root / LEDGER_REL).read_bytes() == before
    assert git(root, "rev-parse", "HEAD") == head


def test_ruling_appends_commits_ledger_only_and_keeps_chain(tmp_path: Path) -> None:
    """A real entry has the literal fields, the chain verifies, and only the ledger is committed."""
    root = make_repo(tmp_path)
    (root / "other.txt").write_text("unrelated", encoding="utf-8")
    git(root, "add", "other.txt")  # staged by someone else: must not be committed
    done = enter(root, "ruling", "S6 in scope", "--decision", "DEC-0039",
                 "--quote", "owner words", "--date", "2026-10-21")
    assert done.returncode == 0, done.stderr
    entry = entries(root)[-1]
    assert entry["seq"] == 2 and entry["type"] == "ruling"
    assert entry["actor"] == "Test Owner" and entry["role"] == "human owner"
    assert entry["authority"] == "PRIME.1; DEC-0039"
    assert entry["summary"] == "S6 in scope"
    assert entry["data"] == {
        "quote": "owner words", "ruled_on": "2026-10-21",
        "source": "decisions.md DEC-0039",
    }
    assert chain_intact(root)
    assert git(root, "log", "-1", "--format=%s") == "Ledger: ruling S6 in scope"
    assert git(root, "show", "--name-only", "--format=", "HEAD") == LEDGER_REL
    assert "other.txt" in git(root, "diff", "--cached", "--name-only")
    assert f"git checkout develop -- {LEDGER_REL}\n" in done.stdout  # R6: ledger alone


@pytest.mark.parametrize("branch", ["main", "wu/some-unit"])
def test_refuses_outside_develop(tmp_path: Path, branch: str) -> None:
    """On any branch but develop: exit 1, message names the rule, ledger unchanged."""
    root = make_repo(tmp_path, branch=branch)
    before = (root / LEDGER_REL).read_bytes()
    done = enter(root, "note", "x")
    assert done.returncode == 1
    assert "only in the develop worktree" in done.stderr
    assert (root / LEDGER_REL).read_bytes() == before


def test_retroactive_requires_date_and_sets_marker(tmp_path: Path) -> None:
    """--retroactive without --date is refused; with it, entered_after_run is true (as seq 15)."""
    root = make_repo(tmp_path)
    bad = enter(root, "waiver", "late", "--retroactive", "--quote", "q")
    assert bad.returncode == 1 and "--date" in bad.stderr
    assert len(entries(root)) == 1
    ok = enter(root, "waiver", "late", "--retroactive", "--date", "2026-10-19", "--quote", "q")
    assert ok.returncode == 0, ok.stderr
    entry = entries(root)[-1]
    assert entry["data"]["entered_after_run"] is True
    assert entry["data"]["act_date"] == "2026-10-19"
    assert entry["data"]["entered_on"] == dt.date.today().isoformat()
    assert "recorded after the act" in entry["summary"]


def test_future_and_malformed_dates_refused(tmp_path: Path) -> None:
    """A date after today, or not a calendar date, is an error and nothing is written."""
    root = make_repo(tmp_path)
    future = (dt.date.today() + dt.timedelta(days=1)).isoformat()
    for bad in (future, "2026-13-40", "21/10/2026"):
        done = enter(root, "note", "x", "--date", bad)
        assert done.returncode == 1, bad
        fragment = {future: "in the future", "2026-13-40": "not a real date"}.get(
            bad, "must look like"
        )
        assert fragment in done.stderr, bad
    assert len(entries(root)) == 1


def test_broken_chain_refused_before_append(tmp_path: Path) -> None:
    """If verify fails before, exit 1, no entry added, no commit."""
    root = make_repo(tmp_path)
    ledger = root / LEDGER_REL
    line = ledger.read_text(encoding="utf-8").splitlines()[0]
    ledger.write_text(line.replace('"seq": 1', '"seq": 5') + "\n", encoding="utf-8")
    git(root, "commit", "-q", "-am", "break")  # committed, so the dirty-file check passes
    head = git(root, "rev-parse", "HEAD")
    assert not chain_intact(root)
    done = enter(root, "note", "x")
    assert done.returncode == 1 and "verify failed before" in done.stderr
    assert git(root, "rev-parse", "HEAD") == head
    assert len(entries(root)) == 1


def test_verify_runs_before_and_after(tmp_path: Path) -> None:
    """A stand-in ledger.py records each call: verify, append, verify, in that order."""
    root = make_repo(tmp_path)
    real = root / "tools/ledger.py"
    log = tmp_path / "calls.log"
    shutil.move(real, root / "tools/ledger_real.py")
    real.write_text(
        "import subprocess, sys\n"
        "TYPES = ('note', 'ruling', 'amendment')\n"
        "if __name__ == '__main__':\n"
        f"    open({str(log)!r}, 'a').write(sys.argv[1] + '\\n')\n"
        "    sys.exit(subprocess.run([sys.executable, "
        f"{str(root / 'tools/ledger_real.py')!r}, *sys.argv[1:]]).returncode)\n",
        encoding="utf-8",
    )
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "wrap")
    done = enter(root, "note", "x")
    assert done.returncode == 0, done.stderr
    assert log.read_text(encoding="utf-8").split() == ["verify", "append", "verify"]


def test_dirty_ledger_refused(tmp_path: Path) -> None:
    """Uncommitted edits to the ledger file stop the tool (the commit would carry them)."""
    root = make_repo(tmp_path)
    with (root / LEDGER_REL).open("a", encoding="utf-8") as handle:
        handle.write("\n")
    head = git(root, "rev-parse", "HEAD")
    done = enter(root, "note", "x")
    assert done.returncode == 1 and "uncommitted" in done.stderr
    assert git(root, "rev-parse", "HEAD") == head
    assert len(entries(root)) == 1


def test_bad_input_raises(tmp_path: Path) -> None:
    """Unknown type, bad --data and a multi-line text exit 1 with the cause, writing nothing."""
    root = make_repo(tmp_path)
    cases = [
        (("bogus", "x"), "unknown type"),
        (("note", "x", "--data", "[1]"), "must be a JSON object"),
        (("note", "x", "--data", "{bad"), "not valid JSON"),
        (("note", "a\nb"), "one non-empty line"),
    ]
    for args, fragment in cases:
        done = enter(root, *args)
        assert done.returncode == 1, args
        assert fragment in done.stderr, args
    assert len(entries(root)) == 1


def test_data_keys_never_overwritten(tmp_path: Path) -> None:
    """R1: --data holding a key the tool sets itself is refused, naming the key."""
    root = make_repo(tmp_path)
    for key in ("quote", "source", "ruled_on", "act_date", "entered_on", "entered_after_run"):
        done = enter(root, "note", "x", "--data", json.dumps({key: "v"}))
        assert done.returncode == 1, key
        assert key in done.stderr and "sets itself" in done.stderr, key
    assert len(entries(root)) == 1


def test_non_terminal_needs_actor_role_and_quote(tmp_path: Path) -> None:
    """R2b: without a terminal, no default actor/role and no quote-less ruling."""
    root = make_repo(tmp_path)

    def bare(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [str(root / "tools/enter.sh"), *args],
            cwd=root.parent, capture_output=True, text=True, stdin=subprocess.DEVNULL,
        )

    no_actor = bare("note", "x", "--role", "agent")
    assert no_actor.returncode == 1 and "--actor and --role" in no_actor.stderr
    no_role = bare("note", "x", "--actor", "a")
    assert no_role.returncode == 1 and "--actor and --role" in no_role.stderr
    no_quote = enter(root, "ruling", "x")
    assert no_quote.returncode == 1 and "needs --quote" in no_quote.stderr
    assert len(entries(root)) == 1


def test_dry_run_refuses_what_real_run_refuses(tmp_path: Path) -> None:
    """R3: dry run rejects an unknown type and a missing --files path; command is shlex-quoted."""
    root = make_repo(tmp_path)
    assert "unknown type" in enter(root, "bogus", "x", "--dry-run").stderr
    missing = enter(root, "amendment", "x", "--files", "NOPE.md", "--dry-run")
    assert missing.returncode == 1 and "not found: NOPE.md" in missing.stderr
    shown = enter(root, "note", "a $(touch pwn) b", "--dry-run")
    assert shown.returncode == 0
    assert "'a $(touch pwn) b'" in shown.stdout  # single quotes: inert if pasted


def test_commit_failure_says_appended_not_committed(tmp_path: Path) -> None:
    """R5: a failing pre-commit hook after a good append gives the explicit message."""
    root = make_repo(tmp_path)
    hook = root / ".git/hooks/pre-commit"
    hook.write_text("#!/bin/sh\nexit 1\n", encoding="utf-8")
    hook.chmod(0o755)
    done = enter(root, "note", "x")
    assert done.returncode == 1
    assert "appended and verified, but NOT committed" in done.stderr
    assert "do NOT re-run" in done.stderr
    assert len(entries(root)) == 2 and chain_intact(root)


def test_sync_hint_names_only_hashed_files(tmp_path: Path) -> None:
    """R6: the hint copies the ledger alone, plus ROADMAP.md only if the entry hashes it."""
    root = make_repo(tmp_path)
    plain = enter(root, "note", "x")
    assert f"git checkout develop -- {LEDGER_REL}\n" in plain.stdout
    assert "ROADMAP.md" not in plain.stdout
    (root / "ROADMAP.md").write_text("r", encoding="utf-8")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "roadmap")
    amended = enter(root, "amendment", "y", "--files", "ROADMAP.md")
    assert f"git checkout develop -- {LEDGER_REL} ROADMAP.md\n" in amended.stdout
