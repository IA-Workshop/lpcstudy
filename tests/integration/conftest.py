"""Share one smoke run between the integration tests that only read it.

A smoke run (the small version of the study) takes about a minute, and
several test files need the same run. ``shared_smoke`` makes each variant one
time for the whole test session, also when pytest-xdist runs the files in
separate processes.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SMOKE_LIMIT_SECONDS = 1800


@pytest.fixture(scope="session")
def shared_smoke(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[..., Path]:
    """Return a function that gives the folder of a finished smoke run.

    The function takes the extra command-line flags of the run, for example
    ``--states-dump``. The first call for a set of flags makes the run on
    DEV-0 (the default seed). Later calls, in any test process, get the same
    folder. The folder is shared: copy it before you change a file in it. A
    failed run fails each test that asks for it, with the end of its stderr.
    """
    base = tmp_path_factory.getbasetemp()
    if "PYTEST_XDIST_WORKER" in os.environ:
        base = base.parent  # the folder that all workers of a session share

    def get(*flags: str) -> Path:
        """Make the run if no process made it before. Return its folder."""
        name = "smoke" + "".join(flags)
        out, status = base / name, base / f"{name}.status"
        with (base / f"{name}.lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not status.exists():
                done = subprocess.run(
                    [sys.executable, "-m", "lpcstudy", "--preset", "smoke"]
                    + ["--out", str(out), *flags],
                    cwd=REPO_ROOT,
                    env={
                        **os.environ,
                        "JAX_PLATFORMS": "cpu",
                        "XLA_PYTHON_CLIENT_PREALLOCATE": "false",
                    },
                    capture_output=True,
                    timeout=SMOKE_LIMIT_SECONDS,
                    check=False,
                )
                tail = done.stderr.decode(errors="replace").splitlines()[-20:]
                status.write_text("\n".join([str(done.returncode), *tail]))
        code, _, tail = status.read_text().partition("\n")
        assert code == "0", f"smoke {flags} exited {code}:\n{tail}"
        return out / "smoke"

    return get
