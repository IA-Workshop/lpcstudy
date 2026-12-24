"""Check that the first example runs from the command line."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_example_runs():
    """The example prints both tables, with a finite number in each cell."""
    done = subprocess.run(
        [sys.executable, "examples/first_forecast.py", "--moments", "40"],
        cwd=REPO_ROOT,
        env={**os.environ, "PYTHONPATH": str(REPO_ROOT)},
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    rows = [
        line[24:].split()
        for line in done.stdout.splitlines()
        if line.startswith(("calm ", "sensitive "))
    ]
    assert [len(row) for row in rows] == [4] * 4 + [6] * 4
    assert "nan" not in done.stdout and "inf" not in done.stdout
    assert "not a result of the study" in done.stdout
