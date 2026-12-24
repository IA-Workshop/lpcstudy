"""Test ``tools/check_results.sh``, which rebuilds the stored verdicts."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def run_check(root: Path) -> subprocess.CompletedProcess:
    """Run the script of ``root``, or skip if a shallow clone has no tags."""
    done = subprocess.run(
        [root / "tools/check_results.sh"],
        env={**os.environ, "LPC_PYTHON": sys.executable},
        capture_output=True,
        text=True,
        timeout=600,
    )
    if done.returncode == 64:
        pytest.skip(done.stderr.strip())
    return done


def test_stored_verdicts_pass():
    """All four checks pass on the repository as it is."""
    done = run_check(REPO_ROOT)
    assert done.returncode == 0, done.stdout + done.stderr
    assert done.stdout.count("PASS") == 4


def test_changed_verdicts_fail(tmp_path: Path):
    """A changed verdict in either result makes the checks of it fail.

    The test changes a clone: one stored system verdict of CONF-1, and
    the verdict table of phase J. The ledger is not changed, so its check
    still passes.
    """
    root = tmp_path / "clone"
    clone = ["git", "clone", "-q", "--shared", str(REPO_ROOT), str(root)]
    subprocess.run(clone, check=True)
    script = root / "tools/check_results.sh"
    script.write_text((REPO_ROOT / "tools/check_results.sh").read_text())
    script.chmod(0o755)

    path = root / "promoted/CONF-1/results.json"
    results = json.loads(path.read_text())
    row = results["systems"]["lorenz63"]["H2b"]
    assert row["verdict"] == "pass"
    row["verdict"] = "fail"
    path.write_text(json.dumps(results))

    table = root / "promoted/phase-J/confirm/confirm.md"
    text = table.read_text()
    assert "not confirmed" in text
    table.write_text(text.replace("not confirmed", "confirmed"))

    done = run_check(root)
    assert done.returncode == 1
    words = [line.split()[:2] for line in done.stdout.splitlines()]
    assert ["FAIL", "promoted"] in words
    assert ["PASS", "ledger"] in words
    assert ["FAIL", "CONF-1:"] in words
    assert ["FAIL", "phase"] in words
