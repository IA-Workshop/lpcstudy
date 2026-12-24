"""PreToolUse hook on Bash: guard the sealed seeds and the shared GPU.

The hook blocks a command, with exit code 2 and a reason, in two cases:

1. The command names the confirmatory path or the seal script. The sealed
   seeds belong to the owner.
2. The command starts a ``pilot``, ``full`` or ``phasej`` run without the GPU
   lock. ``tools/run_preset.sh`` takes the lock. ``--report-only`` runs
   compute nothing, so they need no lock.

Every other command goes to the normal permission flow (exit 0, no output).
"""

from __future__ import annotations

import json
import re
import sys


def problem(command: str) -> str | None:
    """Return why a shell command is blocked, or None if it is allowed."""
    if re.search(r"--confirmatory|seal_confirmatory_seed", command):
        return "The confirmatory path and the seal script are for the owner only."
    for segment in re.split(r"[;&|\n]+", command):
        heavy = re.search(r"--preset[\s=]+(pilot|full|phasej)\b", segment)
        if heavy and not re.search(
            r"--report-only|\bflock\b|run_preset\.sh", segment
        ):
            return (
                f"A {heavy.group(1)} run must hold the GPU lock: use "
                "tools/run_preset.sh <preset> <DEV-n> <out-dir>."
            )
    return None


def main() -> int:
    """Read the hook input from stdin and return the exit code."""
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    reason = problem(payload.get("tool_input", {}).get("command") or "")
    if reason:
        print(reason, file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
