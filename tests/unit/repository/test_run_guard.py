"""Tests of the Bash hook ``.claude/hooks/run_guard.py``.

The hook runs as Claude Code runs it: JSON on stdin, exit code 2 to block.
Reference: the two cases in its docstring, written here as commands.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

HOOK = Path(__file__).resolve().parents[3] / ".claude/hooks/run_guard.py"


def exit_code(command: str) -> int:
    """Return the exit code of the hook for one Bash command."""
    return subprocess.run(
        [sys.executable, str(HOOK)],
        input=json.dumps({"tool_input": {"command": command}}),
        capture_output=True,
        text=True,
        check=False,
    ).returncode


@pytest.mark.parametrize(
    "command",
    [
        "python -m lpcstudy --preset full --confirmatory CONF-1",
        "python3 tools/seal_confirmatory_seed.py",
        "python -m lpcstudy --preset pilot --out runs/dev",
        "cd x && python -m lpcstudy --preset=full --seed-id DEV-1",
        "echo ok\npython -m lpcstudy --preset phasej",
    ],
)
def test_sealed_seeds_and_unlocked_runs_are_blocked(command: str) -> None:
    """The confirmatory path and heavy runs without the lock give exit 2."""
    assert exit_code(command) == 2


@pytest.mark.parametrize(
    "command",
    [
        "tools/run_preset.sh pilot DEV-1 runs/dev/x",
        "python -m lpcstudy --preset full --report-only --out runs/dev",
        "python -m lpcstudy --preset smoke --out runs/dev",
        "tools/run_tests.sh gate",
        "python -m pytest tests",
    ],
)
def test_other_commands_pass(command: str) -> None:
    """Locked runs, smoke runs and all test commands pass."""
    assert exit_code(command) == 0
