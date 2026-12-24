"""Tests of ``tools/run_tests.sh``, the shell script that runs pytest.

The wrapper sets the safe environment (CPU only outside the ``gpu`` tier, no
GPU memory grab), splits its CPUs between parallel test processes, stops a
run that hangs, and takes the GPU lock for the ``gpu`` tier.

Reference for every test: the usage text at the top of the script, applied by
hand. The wrapper runs in a throwaway root folder in ``tmp_path``
(``wrapper_helpers.FakeRoot``) with a fake Python interpreter and a fake
``timeout`` that record what they were called with, so there is no real pytest
run and no real GPU lock. The expected values are written literally.

Tolerance: none. Every outcome is a string, a set of arguments or an exit
code, compared for exact equality. The one timing check bounds the lock wait:
about 1 s is expected (``LPC_GPU_WAIT=1``), and the bound is 30 s.
"""

from __future__ import annotations

import fcntl
import os
import subprocess
import time
from pathlib import Path

import pytest
from wrapper_helpers import REPO, TIERS, FakeRoot, write_script

TIMEOUTS = {"unit": "1800", "integration": "3600", "slow": "14400", "gpu": "7200"}
FIXED_FLAGS = ["-q", "--tb=short", "-rfE"]


@pytest.fixture
def fake(tmp_path: Path) -> FakeRoot:
    """Return a throwaway root with ``run_tests.sh`` and the fake programs."""
    return FakeRoot(tmp_path)


def only_call(fake: FakeRoot) -> dict:
    """Return the one recorded call of the fake interpreter.

    The test fails if there is not exactly one call.
    """
    calls = fake.calls()
    assert len(calls) == 1, calls
    return calls[0]


def test_wrapper_is_executable() -> None:
    """The script exists and is executable.

    Reference: ``os.access``.
    """
    assert os.access(REPO / "tools" / "run_tests.sh", os.X_OK)


def test_unit_tier_environment_and_arguments(fake: FakeRoot) -> None:
    """Unit tier: CPU only, 4 threads each, no preallocation, fixed flags.

    Reference: the text of the acceptance criterion. The inherited
    ``JAX_PLATFORMS=cuda`` and ``OMP_NUM_THREADS=1`` must be overridden.
    ``LPC_THREADS`` is unset, so the default of 4 applies. The fixed flags are
    ``-q --tb=short -rfE`` (quiet output and short tracebacks).
    """
    env = fake.environment(
        JAX_PLATFORMS="cuda",
        OMP_NUM_THREADS="1",
        XLA_PYTHON_CLIENT_PREALLOCATE="true",
    )
    done = fake.run("run_tests.sh", "unit", "tests/unit/test_x.py", env=env)
    assert done.returncode == 0, done.stderr
    call = only_call(fake)
    got = call["env"]
    assert got["JAX_PLATFORMS"] == "cpu"
    assert (
        got["OMP_NUM_THREADS"],
        got["MKL_NUM_THREADS"],
        got["OPENBLAS_NUM_THREADS"],
    ) == ("4", "4", "4")
    assert got["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    argv = call["argv"]
    assert argv[:2] == ["-m", "pytest"]
    assert argv[2:5] == FIXED_FLAGS, argv
    assert argv[5:] == ["tests/unit/test_x.py"]


def test_lpc_threads_is_copied_to_the_thread_variables(fake: FakeRoot) -> None:
    """``LPC_THREADS=3`` sets all three thread variables to 3.

    Larger values inherited from the caller (8) must be overridden.
    """
    env = fake.environment(
        LPC_THREADS="3", OMP_NUM_THREADS="8", MKL_NUM_THREADS="8"
    )
    done = fake.run("run_tests.sh", "unit", "tests/unit/test_x.py", env=env)
    assert done.returncode == 0, done.stderr
    got = only_call(fake)["env"]
    assert (
        got["OMP_NUM_THREADS"],
        got["MKL_NUM_THREADS"],
        got["OPENBLAS_NUM_THREADS"],
    ) == ("3", "3", "3")


@pytest.mark.parametrize("tier", ["unit", "gpu"])
@pytest.mark.parametrize(
    ("threads", "expected"), [(None, "4"), ("2", "2"), ("17", "17")]
)
def test_xla_thread_cap_is_exported_from_lpc_threads(
    fake: FakeRoot, tier: str, threads: str | None, expected: str
) -> None:
    """``PJRT_NPROC`` and ``NPROC`` equal the checked ``LPC_THREADS``.

    The default is 4. These two environment variables cap the threads that
    XLA (the compiler behind JAX) starts. Reference: the text of the
    acceptance criterion, and the research note
    ``2026-10-11-research-xla-threads.md``. The XLA function
    ``DefaultThreadPoolSize()`` reads these two plain variables. The
    expected strings are written literally (4, 2, 17), not taken from the
    wrapper. Larger values inherited from the caller (``9``) must be overridden,
    as for OMP. Tolerance: none, exact string equality.
    """
    extra = {"PJRT_NPROC": "9", "NPROC": "9"}
    if threads is not None:
        extra["LPC_THREADS"] = threads
    done = fake.run(
        "run_tests.sh",
        tier,
        f"tests/{tier}/test_x.py",
        env=fake.environment(**extra),
    )
    assert done.returncode == 0, done.stderr
    got = only_call(fake)["env"]
    assert (got["PJRT_NPROC"], got["NPROC"]) == (expected, expected)
    assert got["OMP_NUM_THREADS"] == expected
    assert got["LPC_THREADS"] == expected


@pytest.mark.parametrize("threads", ["0", "100", "four", "-1", "2.5"])
def test_invalid_lpc_threads_still_refused_and_no_cap_is_set(
    fake: FakeRoot, threads: str
) -> None:
    """An invalid ``LPC_THREADS`` gives exit 64 and one message line.

    The refusal comes before any child process starts.
    """
    done = fake.run(
        "run_tests.sh",
        "unit",
        "tests/unit/test_x.py",
        env=fake.environment(LPC_THREADS=threads),
    )
    assert done.returncode == 64, (done.stdout, done.stderr)
    assert len(done.stderr.strip().splitlines()) == 1, done.stderr
    assert fake.calls() == [] and fake.timeout_calls() == []


@pytest.mark.parametrize("tier", ["unit", "gpu"])
def test_xla_flags_is_passed_through_unchanged_and_never_added(
    fake: FakeRoot, tier: str
) -> None:
    """The wrapper does not set or change ``XLA_FLAGS``.

    An unknown ``XLA_FLAGS`` token aborts XLA, so the thread cap must not
    travel through it (research note, claims 1 and 2). Reference: the
    behavior before the thread cap was added (an inherited value
    passes unchanged, an absent one stays absent) and a literal scan of the
    script: no code line (comments excluded) names ``XLA_FLAGS``. Tolerance:
    none.
    """
    absent = fake.run("run_tests.sh", tier, f"tests/{tier}/test_x.py")
    assert absent.returncode == 0, absent.stderr
    assert "XLA_FLAGS" not in only_call(fake)["env"]
    supplied = "--xla_cpu_multi_thread_eigen=false"
    done = fake.run(
        "run_tests.sh",
        tier,
        f"tests/{tier}/test_x.py",
        env=fake.environment(XLA_FLAGS=supplied),
    )
    assert done.returncode == 0, done.stderr
    assert fake.calls()[-1]["env"]["XLA_FLAGS"] == supplied
    code = [
        line
        for line in (REPO / "tools" / "run_tests.sh").read_text().splitlines()
        if not line.lstrip().startswith("#")
    ]
    assert not [line for line in code if "XLA_FLAGS" in line]


@pytest.mark.parametrize("tier", ["integration", "slow"])
def test_other_cpu_tiers_force_cpu(fake: FakeRoot, tier: str) -> None:
    """The integration and slow tiers also run with ``JAX_PLATFORMS=cpu``.

    Reference: DEVELOPMENT_WORKFLOW.md, section 4.5.
    """
    env = fake.environment(JAX_PLATFORMS="cuda")
    done = fake.run("run_tests.sh", tier, f"tests/{tier}/test_x.py", env=env)
    assert done.returncode == 0, done.stderr
    assert only_call(fake)["env"]["JAX_PLATFORMS"] == "cpu"


def test_gpu_tier_disables_preallocation(fake: FakeRoot) -> None:
    """GPU tier: memory preallocation stays off, also if ``true`` is inherited.

    The fake lock is free, so the child runs. ``JAX_PLATFORMS`` is
    ``cuda,cpu`` (DEVELOPMENT_WORKFLOW.md, section 4.5).
    """
    env = fake.environment(XLA_PYTHON_CLIENT_PREALLOCATE="true")
    done = fake.run("run_tests.sh", "gpu", "tests/gpu/test_x.py", env=env)
    assert done.returncode == 0, done.stderr
    got = only_call(fake)["env"]
    assert got["XLA_PYTHON_CLIENT_PREALLOCATE"] == "false"
    assert got["JAX_PLATFORMS"] == "cuda,cpu"


def test_gpu_tier_exits_75_within_30_s_when_the_lock_is_held(
    fake: FakeRoot,
) -> None:
    """A competing lock holder gives exit 75 in under 30 s, and nothing runs.

    Reference: ``fcntl.flock`` in the test process, which is the same advisory
    lock (a lock programs agree to respect) as the ``flock`` command on Linux.
    ``LPC_GPU_WAIT=1`` shortens the wait (about 1 s expected). The bound is
    the 30 s of the criterion.
    """
    with open(fake.lock, "w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        start = time.monotonic()
        done = fake.run(
            "run_tests.sh",
            "gpu",
            "tests/gpu/test_x.py",
            env=fake.environment(LPC_GPU_WAIT="1"),
        )
        elapsed = time.monotonic() - start
    assert done.returncode == 75, done.stderr
    assert elapsed < 30.0
    assert fake.calls() == []
    assert len(done.stderr.strip().splitlines()) == 1


def test_gpu_tier_default_wait_is_30_s(fake: FakeRoot) -> None:
    """With a fake ``flock`` on the path, the wrapper runs ``flock -w 30 9``."""
    write_script(
        fake.bin / "flock",
        "#!/usr/bin/env bash\n" 'echo "$*" >>"$FAKE_DIR/flock.log"\nexit 0\n',
    )
    done = fake.run("run_tests.sh", "gpu", "tests/gpu/test_x.py")
    assert done.returncode == 0, done.stderr
    assert (fake.fake_dir / "flock.log").read_text().splitlines() == ["-w 30 9"]


def test_cpu_tiers_take_no_lock(fake: FakeRoot) -> None:
    """A held lock does not block the unit tier.

    Only the gpu tier takes the lock (DEVELOPMENT_WORKFLOW.md, section 4.5).
    """
    with open(fake.lock, "w") as holder:
        fcntl.flock(holder, fcntl.LOCK_EX | fcntl.LOCK_NB)
        done = fake.run("run_tests.sh", "unit", "tests/unit/test_x.py")
    assert done.returncode == 0, done.stderr


@pytest.mark.parametrize("tier", TIERS)
def test_timeout_per_tier(fake: FakeRoot, tier: str) -> None:
    """``timeout`` gets the hang limit of the tier and a 30 s kill delay."""
    done = fake.run("run_tests.sh", tier, f"tests/{tier}/test_x.py")
    assert done.returncode == 0, done.stderr
    calls = fake.timeout_calls()
    assert len(calls) == 1
    assert calls[0][:2] == ["--kill-after=30", TIMEOUTS[tier]], calls[0]


def test_timeout_exit_124_is_reported(fake: FakeRoot) -> None:
    """A child exit of 124 gives 124 and a TIMEOUT line.

    The code 124 is what ``timeout`` returns.
    """
    done = fake.run(
        "run_tests.sh",
        "unit",
        "tests/unit/test_x.py",
        env=fake.environment(FAKE_EXIT="124"),
    )
    assert done.returncode == 124
    assert "TIMEOUT" in done.stderr and "1800 s" in done.stderr


def test_timeout_kill_exit_137_is_reported(fake: FakeRoot) -> None:
    """Report a child exit of 137, the code of ``timeout`` after a forced kill.

    Reference: the ``timeout`` command, which exits 137 when it had to send
    SIGKILL after ``--kill-after``. The fake interpreter exits 137. The
    wrapper returns 137 and prints a TIMEOUT line that names the limit of the
    tier (1800 s) and the code.
    """
    done = fake.run(
        "run_tests.sh",
        "unit",
        "tests/unit/test_x.py",
        env=fake.environment(FAKE_EXIT="137"),
    )
    assert done.returncode == 137
    assert (
        "TIMEOUT" in done.stderr
        and "137" in done.stderr
        and "1800 s" in done.stderr
    )


def test_pytest_exit_code_is_returned(fake: FakeRoot) -> None:
    """Pass on the failure code of pytest (1).

    Then ``tools/test_impact.py --run`` sees it.
    """
    done = fake.run(
        "run_tests.sh",
        "unit",
        "tests/unit/test_x.py",
        env=fake.environment(FAKE_EXIT="1"),
    )
    assert done.returncode == 1
    assert "TIMEOUT" not in done.stderr


def test_pytest_options_and_test_ids_reach_pytest(fake: FakeRoot) -> None:
    """Options follow the fixed flags, then the paths. A test id is kept."""
    done = fake.run(
        "run_tests.sh",
        "unit",
        "--lf",
        "--tb=long",
        "-x",
        "tests/unit/test_x.py::test_a[1 2]",
    )
    assert done.returncode == 0, done.stderr
    assert only_call(fake)["argv"][2:] == FIXED_FLAGS + [
        "--lf",
        "--tb=long",
        "-x",
        "tests/unit/test_x.py::test_a[1 2]",
    ]


@pytest.mark.parametrize("args", [[], ["tests/unit"]])
def test_whole_tier_runs_in_parallel_on_the_same_cpus(
    fake: FakeRoot, args: list[str]
) -> None:
    """A whole tier uses LPC_THREADS processes with one thread each.

    Without a path the whole tier runs. The CPU use stays 3, as for one
    process with three threads.
    """
    env = fake.environment(LPC_THREADS="3", FAKE_XDIST="1")
    done = fake.run("run_tests.sh", "unit", *args, env=env)
    assert done.returncode == 0, done.stderr
    call = only_call(fake)
    assert call["argv"][2:] == FIXED_FLAGS + [
        "-n",
        "3",
        "--dist",
        "loadfile",
        "tests/unit",
    ]
    for name in ("LPC_THREADS", "OMP_NUM_THREADS", "PJRT_NPROC", "NPROC"):
        assert call["env"][name] == "1", name
    (pool,) = fake.jobpool_calls()
    assert pool[:3] == ["run", "--cpus", "3"]


def test_one_file_and_a_missing_xdist_run_in_one_process(
    fake: FakeRoot,
) -> None:
    """One file never starts workers. Without pytest-xdist, no tier does."""
    env = fake.environment(FAKE_XDIST="1")
    fake.run("run_tests.sh", "unit", "tests/unit/test_x.py", env=env)
    without = fake.run("run_tests.sh", "unit")
    assert "pytest-xdist is not installed" in without.stderr
    for call in fake.calls():
        assert "-n" not in call["argv"]
        assert call["env"]["OMP_NUM_THREADS"] == "4"


def test_gate_runs_unit_and_integration_and_keeps_a_failure(
    fake: FakeRoot,
) -> None:
    """``gate`` runs both tiers, also after a failure, and returns the code."""
    done = fake.run(
        "run_tests.sh", "gate", env=fake.environment(FAKE_EXIT="1")
    )
    assert done.returncode == 1
    assert [call["argv"][-1] for call in fake.calls()] == [
        "tests/unit",
        "tests/integration",
    ]


def test_time_limit_can_be_set(fake: FakeRoot) -> None:
    """``LPC_TEST_TIMEOUT`` replaces the limit of the tier."""
    env = fake.environment(LPC_TEST_TIMEOUT="77")
    fake.run("run_tests.sh", "slow", "tests/slow/test_x.py", env=env)
    assert fake.timeout_calls()[0][:2] == ["--kill-after=30", "77"]


def test_relative_path_from_another_directory(fake: FakeRoot) -> None:
    """Read a path from the caller folder and pass it relative to the root."""
    done = subprocess.run(
        [str(fake.root / "tools" / "run_tests.sh"), "unit", "test_x.py"],
        cwd=fake.root / "tests" / "unit",
        env=fake.environment(),
        capture_output=True,
        text=True,
        timeout=20,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert only_call(fake)["argv"][-1] == "tests/unit/test_x.py"


@pytest.mark.parametrize(
    ("args", "env"),
    [
        (["unit", "tests"], {}),
        (["unit", "tests/"], {}),
        (["unit", "."], {}),
        (["unit", "tests/integration/test_x.py"], {}),
        (["unit", "tests/unit/../integration/test_x.py"], {}),
        (["unit", "tests/unit/test_missing.py"], {}),
        (["unit", "", "tests/unit/test_x.py"], {}),
        (["integration", "tests/unit/test_x.py"], {}),
        (["nosuchtier", "tests/unit/test_x.py"], {}),
        ([], {}),
        (["gate", "tests/unit"], {}),
        (["unit"], {"LPC_TEST_TIMEOUT": "0"}),
        (["unit", "tests/unit/test_x.py"], {"LPC_THREADS": "0"}),
        (["unit", "tests/unit/test_x.py"], {"LPC_THREADS": "100"}),
        (["unit", "tests/unit/test_x.py"], {"LPC_THREADS": "four"}),
        (["gpu", "tests/gpu/test_x.py"], {"LPC_GPU_WAIT": "-1"}),
        (["gpu", "tests/gpu/test_x.py"], {"LPC_GPU_WAIT": "abc"}),
    ],
)
def test_refusals_exit_64_with_one_line(
    fake: FakeRoot, args: list[str], env: dict[str, str]
) -> None:
    """Refuse bad requests with exit 64.

    Bad requests are paths outside the tier, missing paths and bad limits.

    Each refusal prints exactly one line on stderr and starts nothing (no fake
    call).
    """
    done = fake.run("run_tests.sh", *args, env=fake.environment(**env))
    assert done.returncode == 64, (done.stdout, done.stderr)
    assert len(done.stderr.strip().splitlines()) == 1, done.stderr
    assert fake.calls() == []
    assert fake.timeout_calls() == []


def test_background_logs_and_records_the_exit_code(fake: FakeRoot) -> None:
    """``--background`` prints ``pid=... log=...``, exits 0, records the code.

    The exit code of the child goes to ``<log>.exit``. Reference: the specified
    paths ``runs/tests/<tier>-<stamp>.log`` and ``<log>.exit``. The fake
    interpreter exits 3, so the exit file must hold ``3``. The test waits at
    most 5 s.
    """
    done = fake.run(
        "run_tests.sh",
        "slow",
        "--background",
        "tests/slow/test_x.py",
        env=fake.environment(FAKE_EXIT="3"),
    )
    assert done.returncode == 0, done.stderr
    fields = dict(part.split("=", 1) for part in done.stdout.split())
    log = Path(fields["log"])
    assert log.parent == fake.root / "runs" / "tests"
    assert log.name.startswith("slow-")
    exit_file = Path(str(log) + ".exit")
    deadline = time.monotonic() + 5.0
    while not exit_file.exists() and time.monotonic() < deadline:
        time.sleep(0.02)
    assert exit_file.read_text().strip() == "3"
    call = only_call(fake)
    assert call["argv"][2:5] == FIXED_FLAGS
    assert "--background" not in call["argv"]
    assert fake.timeout_calls()[0][:2] == ["--kill-after=30", "14400"]


def test_unopenable_lock_file_is_refused(fake: FakeRoot) -> None:
    """A lock path that cannot be opened gives exit 64 and one line.

    The wrapper must not quietly run without the lock.
    """
    done = fake.run(
        "run_tests.sh",
        "gpu",
        "tests/gpu/test_x.py",
        env=fake.environment(LPC_GPU_LOCK=str(fake.base / "missing" / "lock")),
    )
    assert done.returncode == 64
    assert len(done.stderr.strip().splitlines()) == 1, done.stderr
    assert fake.calls() == []


def test_pytest_runs_under_jobpool_unless_inside_a_pool_job(fake: FakeRoot) -> None:
    """Check the pool rule: LPC_THREADS slots, and none inside a pool job.

    Reference: the wrapper rule ``jobpool run --cpus LPC_THREADS --``. With
    ``JOBPOOL_HELD`` set, the parent already holds the slots, so no call.
    """
    env = fake.environment(LPC_THREADS="3")
    done = fake.run("run_tests.sh", "unit", "tests/unit/test_x.py", env=env)
    assert done.returncode == 0, done.stderr
    (call,) = fake.jobpool_calls()
    assert call[:4] == ["run", "--cpus", "3", "--"]
    held = fake.environment(JOBPOOL_HELD="1")
    done = fake.run("run_tests.sh", "unit", "tests/unit/test_x.py", env=held)
    assert done.returncode == 0, done.stderr
    assert len(fake.jobpool_calls()) == 1
