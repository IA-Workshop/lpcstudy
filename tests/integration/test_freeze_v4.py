"""Test the owner script ``tools/freeze_v4.sh`` in a stub repository.

No sealed seed is drawn: a stub replaces ``tools/seal_confirmatory_seed.py``
and returns fixed synthetic values. The real ``tools/ledger.py`` writes to a
ledger under ``tmp_path``. The reference for a commitment is ``hashlib``. All
checks are exact, so no tolerance applies.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
IDS = [f"CONF-{n}" for n in range(10, 15)]
LEDGER = "docs/agent/governance/ledger.jsonl"

STUB_LAW = """
import sys
from pathlib import Path
import numpy as np
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir(parents=True)
np.savez(out / "chua_DEV-0.npz", error=np.arange(3.0))
"""
# Each call gives the next number, so that the five seeds differ.
STUB_SEAL = """
import hashlib
from pathlib import Path
count = Path("runs/draws")
seed = 1000 + (int(count.read_text()) if count.exists() else 0)
count.write_text(str(seed - 999))
print("CONF-1 seed :", seed)
print("CONF-1 salt :", "ab")
print("commitment  :", hashlib.sha256(f"{seed}:ab".encode()).hexdigest())
print("Store seed and salt outside the repository.")
"""


def git(root: Path, *command: str) -> str:
    """Run git in the stub repository and return its output."""
    done = subprocess.run(
        ["git", *command], cwd=root, check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture
def repository(tmp_path) -> Path:
    """Make a clean repository with the script, the ledger tool and stubs."""
    root = tmp_path / "stub"
    for name in ("lpc", "lpcstudy", "tools", "docs/study"):
        (root / name).mkdir(parents=True)
    (root / LEDGER).parent.mkdir(parents=True)
    (root / LEDGER).touch()
    for name in ("lpc/__init__.py", "lpcstudy/__init__.py"):
        (root / name).touch()
    for name in ("freeze_v4.sh", "ledger.py", "screen.py"):
        shutil.copy(ROOT / "tools" / name, root / "tools" / name)
    files = {
        "tools/error_law.py": STUB_LAW,
        "tools/seal_confirmatory_seed.py": STUB_SEAL,
        "tools/run_sealed_v4.sh": "",
        "tools/run_tests.sh": "#!/bin/sh\necho gpu tests\n",
        "docs/study/methods_v4.md": "text\n",
        "requirements.txt": "",
        ".gitignore": "runs/\n__pycache__/\n",
    }
    for name, text in files.items():
        (root / name).write_text(text)
    (root / "tools/run_tests.sh").chmod(0o755)
    git(root, "init", "-q")
    git(root, "config", "user.name", "Owner")
    git(root, "config", "user.email", "owner@example.com")
    git(root, "config", "commit.gpgsign", "false")
    git(root, "config", "tag.gpgsign", "false")
    git(root, "add", ".")
    git(root, "commit", "-qm", "stub")
    reference = root / "runs/dev/v4-rehearsal/run1"
    subprocess.run(
        [sys.executable, "tools/error_law.py", "--out", str(reference)],
        cwd=root,
        check=True,
    )
    return root


def run_script(root: Path, step: str, answer: str = "", hold: str = "no"):
    """Run one step of the script, by default as if there were no hold."""
    return subprocess.run(
        ["bash", "tools/freeze_v4.sh", step],
        cwd=root,
        env=os.environ | {"LPC_PYTHON": sys.executable, "LPC_V4_ON_HOLD": hold},
        input=answer,
        capture_output=True,
        text=True,
        check=False,
    )


def test_freeze_seals_five_seeds_and_tags(repository) -> None:
    """The printed seeds match the tagged ledger, and only the ledger moves."""
    frozen = git(repository, "rev-parse", "HEAD")
    checked = run_script(repository, "check")
    assert checked.returncode == 0, checked.stderr
    assert "0 of 3 values differ" in checked.stdout
    done = run_script(repository, "freeze", "freeze\n")
    assert done.returncode == 0, done.stderr
    printed = [x.split() for x in done.stdout.splitlines() if x[:5] == "CONF-"]
    assert [name for name, *_ in printed] == IDS
    assert len({seed for _, seed, _ in printed}) == 5
    tagged = git(repository, "show", f"freeze-v4:{LEDGER}")
    first, *commitments = [json.loads(x) for x in tagged.splitlines()]
    assert first["type"] == "classification"
    assert first["data"]["commit"] == frozen
    assert "docs/study/methods_v4.md" in first["files"]
    assert [
        (c["data"]["seed_id"], c["data"]["sha256"]) for c in commitments
    ] == [
        (name, hashlib.sha256(f"{seed}:{salt}".encode()).hexdigest())
        for name, seed, salt in printed
    ]
    assert git(repository, "diff", "--name-only", frozen, "freeze-v4") == LEDGER
    assert git(repository, "status", "--porcelain") == ""


def test_hold_stops_both_steps(repository) -> None:
    """During the hold no step runs, and no seed is drawn."""
    assert run_script(repository, "check").returncode == 0
    for step in ("check", "freeze"):
        done = run_script(repository, step, "freeze\n", hold="yes")
        assert done.returncode != 0
        assert "on hold" in done.stderr
    assert (repository / LEDGER).read_text() == ""
    assert git(repository, "tag") == ""


def test_freeze_needs_check_and_approval(repository) -> None:
    """Without a check of this commit or the typed word, nothing changes."""
    assert "run 'check'" in run_script(repository, "freeze", "freeze\n").stderr
    assert run_script(repository, "check").returncode == 0
    assert "not approved" in run_script(repository, "freeze", "yes\n").stderr
    git(repository, "commit", "-q", "--allow-empty", "-m", "other")
    assert "run 'check'" in run_script(repository, "freeze", "freeze\n").stderr
    assert not (repository / "runs/draws").exists()
    assert (repository / LEDGER).read_text() == ""
    assert git(repository, "tag") == ""


def test_check_refuses_changed_values(repository) -> None:
    """One different value stops the freeze."""
    import numpy as np

    reference = repository / "runs/dev/v4-rehearsal/run1/chua_DEV-0.npz"
    np.savez(reference, error=np.array([0.0, 1.0, 2.5]))
    done = run_script(repository, "check")
    assert done.returncode == 1
    assert "1 of 3 values differ" in done.stdout
    assert not (repository / "runs/dev/v4-checked.txt").exists()
