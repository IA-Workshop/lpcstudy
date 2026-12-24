"""Record the provenance of a run: what each result came from.

The *provenance* of a result is the record of its origin. Two runs that
give the same number are comparable only if the code version, the
settings, the seed identifier, the library versions and the machine of
each are known. This module collects that record in one dictionary, the
*block*, which ``__main__`` writes in ``results.json``:

* ``collect`` makes the block at the start of a run, before any output.
* ``finish`` completes it before the final save: end time, wall time and
  peak memory.

The module also supplies SHA-256 *digests* (``array_digest``,
``index_digest``). A digest is a short fingerprint of an array that
changes if one bit of one value changes. ``data`` and ``networks`` use
them to show that two runs followed the same trajectory. ``allocation``
uses the integer version.

The block records the seed identifier, never the value of the
confirmatory seed. No failure is silent: ``git_error`` records a git
failure, and a package that is not installed gets ``null``. The caller logs
both. See LPC.PC.18 (provenance and determinism) in
docs/agent/governance/project-constitution.md.
"""

from __future__ import annotations

import ctypes
import dataclasses
import datetime as dt
import hashlib
import os
import platform
import re
import resource
import subprocess
import sys
import time
from importlib import metadata
from pathlib import Path

import jax
import numpy as np

# Import for the side effect only: it loads the OpenBLAS library of scipy
# into the process, so that ``blas_record`` finds it.
import scipy.linalg  # noqa: F401

from .config import StudyConfig

# Name and version of the block layout.
SCHEMA = "lpcstudy.provenance/2"
# Root directory of the repository.
ROOT = Path(__file__).resolve().parents[1]
# Packages whose versions the block records.
PACKAGES = (
    "jax",
    "jaxlib",
    "optax",
    "numpy",
    "scipy",
    "scikit-learn",
    "matplotlib",
)
# Environment variables that can change the numerical results. The block
# records their values.
ENV_NAMES = (
    "JAX_PLATFORMS",
    "XLA_FLAGS",
    "XLA_PYTHON_CLIENT_PREALLOCATE",
    "LPC_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PJRT_NPROC",
    "NPROC",
    "OPENBLAS_CORETYPE",
    "NPY_DISABLE_CPU_FEATURES",
)
# Longest wait for one git call (s).
GIT_TIMEOUT_SECONDS = 30
# Git variables that can point git at a different repository. They are
# removed from the environment of each git call.
GIT_REDIRECT_VARIABLES = (
    "GIT_DIR",
    "GIT_WORK_TREE",
    "GIT_INDEX_FILE",
    "GIT_OBJECT_DIRECTORY",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    "GIT_COMMON_DIR",
    "GIT_NAMESPACE",
)
# Tags that ``git ls-files -v`` prints for the files with the skip-worktree
# or assume-unchanged bit. ``git status`` does not show these files.
HIDDEN_TAGS = ("S", "s", "h")
# Linux files with the CPU description and the memory map of this process.
CPUINFO = Path("/proc/cpuinfo")
MAPS = Path("/proc/self/maps")
ISA_FLAGS = (
    "sse4_1",
    "sse4_2",
    "avx",
    "avx2",
    "fma",
    "f16c",
    "bmi1",
    "bmi2",
    "avx_vnni",
    "avx512f",
    "avx512dq",
    "avx512cd",
    "avx512bw",
    "avx512vl",
    "avx512_vnni",
    "avx512_bf16",
    "avx512_fp16",
    "amx_tile",
)
"""The flags of ``/proc/cpuinfo`` that OpenBLAS, numpy and LLVM depend on.

OpenBLAS reads them through ``cpuid``, and numpy reads them for its
dispatch. The block does not record the full flags line: the kernel adds
synthetic and mitigation flags that change with the kernel version on the
same hardware."""
# Names of the C functions that give the OpenBLAS kernel name and the
# build configuration. OpenBLAS builds use different names, so the probe
# tries them in this order.
CORENAME_SYMBOLS = (
    "scipy_openblas_get_corename64_",
    "scipy_openblas_get_corename",
    "openblas_get_corename64_",
    "openblas_get_corename",
)
CONFIG_SYMBOLS = (
    "scipy_openblas_get_config64_",
    "scipy_openblas_get_config",
    "openblas_get_config64_",
    "openblas_get_config",
)


class RunClock:
    """Hold the start times of one run.

    The clock keeps the value of ``time.perf_counter`` and the UTC time at
    the moment when it is made.

    Attributes
    ----------
    start_utc : str
        Start time as an ISO 8601 string in UTC, to the second.
    """

    def __init__(self) -> None:
        """Start the clock."""
        self._start = time.perf_counter()
        self.start_utc = dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"
        )

    def elapsed(self) -> float:
        """Return the time since the clock was made (s)."""
        return time.perf_counter() - self._start


def git_state(root: Path) -> tuple[str | None, bool | None, str | None]:
    """Read the git commit, and find if the working tree has changes.

    A *dirty* tree has code that is not exactly the code of the commit. Then
    the commit name alone does not reproduce the run. ``dirty`` is True if
    ``git status --porcelain`` gives output (changed, staged or untracked
    files), or if ``git ls-files -v`` shows a tracked file with the
    skip-worktree or assume-unchanged bit (tags ``S``, ``s``, ``h``).

    The function closes these ways to hide a change:

    * the settings ``status.showUntrackedFiles`` and the submodule setting.
      The status call gives ``--untracked-files=normal
      --ignore-submodules=none``.
    * ``core.excludesFile`` from a config file or from the environment. The
      status call sets it to ``/dev/null``, and the environment of git has
      no ``GIT_CONFIG*`` variable. This also removes the global ignore
      file of the user.
    * the skip-worktree and assume-unchanged bits.
    * the variables in ``GIT_REDIRECT_VARIABLES``.

    Two ways stay open, as accepted limits. The pre-run checks of a
    confirmatory run cover them. They are a file in a ``.gitignore`` of
    the tree (the declared ignore list of the project), and a line in
    ``.git/info/exclude``. A list of the untracked files with only the
    ``.gitignore`` files of the tree can close the second way. But a git
    worktree shares ``info/exclude`` with its main checkout. The worktrees
    of the project have a ``.venv`` symbolic link that only
    ``info/exclude`` hides: the pattern ``.venv/`` does not match a link.
    Thus that list would mark each such worktree dirty. In an ordinary
    checkout, the closed ways do not change the value of ``dirty``.

    Parameters
    ----------
    root : Path
        The repository directory.

    Returns
    -------
    tuple[str | None, bool | None, str | None]
        ``(commit, dirty, error)``. On a failure, ``(None, None, <error
        text>)``. The caller records the error.
    """
    environment = {
        name: value
        for name, value in os.environ.items()
        if name not in GIT_REDIRECT_VARIABLES
        and not name.startswith("GIT_CONFIG")
    }

    def run(*args: str) -> str:
        """Run one git command in ``root``, and return its output."""
        done = subprocess.run(
            ["git", "-C", str(root), *args],
            capture_output=True,
            text=True,
            timeout=GIT_TIMEOUT_SECONDS,
            env=environment,
        )
        if done.returncode != 0:
            raise RuntimeError(
                f"git {' '.join(args)} exited {done.returncode}: "
                f"{done.stderr.strip()[:200]}"
            )
        return done.stdout

    try:
        commit = run("rev-parse", "HEAD").strip()
        status = run(
            "-c",
            "core.excludesFile=/dev/null",
            "status",
            "--porcelain",
            "--untracked-files=normal",
            "--ignore-submodules=none",
        )
        listing = run("ls-files", "-v")
    except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
        return None, None, f"{type(exc).__name__}: {exc}"
    hidden = any(line[:1] in HIDDEN_TAGS for line in listing.splitlines())
    return commit, bool(status.strip()) or hidden, None


def peak_rss_bytes() -> int:
    """Return the peak resident memory of this process (bytes).

    The *resident set size* is the part of the memory of the process that
    is in RAM. ``ru_maxrss`` is in KiB on Linux and in bytes on Darwin
    (macOS). Limits: a child process inherits the peak of its parent,
    because the image before the exec counts. Thus the value can be the
    peak of the launcher. The kernel counters are also approximate, to
    about 25 MB at 32 CPUs (see ``tests/unit/test_provenance.py``).
    """
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def device_peak_bytes() -> int | None:
    """Return the peak memory of the first JAX device (bytes).

    The value is None if the device gives no peak. The CPU gives none.
    """
    stats = jax.devices()[0].memory_stats()
    if not stats or "peak_bytes_in_use" not in stats:
        return None
    return int(stats["peak_bytes_in_use"])


def array_digest(values: np.ndarray) -> str:
    """Return the SHA-256 fingerprint of a float64 array.

    The digest covers the IEEE-754 binary64 values, little-endian, in
    row-major (C) order. It is a bitwise fingerprint without a shape or
    dtype prefix. Thus ``sha256`` of ``ctx.whiten.tobytes()`` on a
    little-endian host gives the same string, and a signed zero or a NaN
    payload changes it. The order is that of the logical array: a copy in
    Fortran order or as ``>f8`` gives the same digest, a transpose does
    not.

    Parameters
    ----------
    values : np.ndarray
        Array of 64-bit floats, in either byte order.

    Returns
    -------
    str
        64 lowercase hexadecimal characters.

    Raises
    ------
    TypeError
        If the dtype is not a 64-bit float. No value is converted silently.
    """
    array = np.asarray(values)
    if array.dtype.kind != "f" or array.dtype.itemsize != 8:
        raise TypeError(
            f"array_digest needs a 64-bit float array, got {array.dtype}"
        )
    return hashlib.sha256(
        np.asarray(array, dtype="<f8").tobytes(order="C")
    ).hexdigest()


def index_digest(values: np.ndarray) -> str:
    """Return the SHA-256 fingerprint of a signed integer array.

    This is the integer form of ``array_digest``. The digest covers the
    integers as little-endian int64, in row-major (C) order, without a
    shape or dtype prefix. It identifies an index array, for example the
    leaf of each (state, draw) pair in a regression tree. A signed integer
    of any width becomes int64 first. This change loses nothing, so the
    same values give the same digest.

    Parameters
    ----------
    values : np.ndarray
        Array of signed integers, in either byte order.

    Returns
    -------
    str
        64 lowercase hexadecimal characters.

    Raises
    ------
    TypeError
        If the dtype is not a signed integer: a float, an unsigned integer
        or a boolean. No value is converted silently.
    """
    array = np.asarray(values)
    if array.dtype.kind != "i":
        raise TypeError(
            f"index_digest needs a signed integer array, got {array.dtype}"
        )
    return hashlib.sha256(
        np.asarray(array, dtype="<i8").tobytes(order="C")
    ).hexdigest()


def _error_text(exc: BaseException) -> str:
    """Return an exception as ``"<Type>: <message>"``, as in ``git_error``."""
    return f"{type(exc).__name__}: {exc}"


def cpu_record() -> dict:
    """Describe the CPU of this host. Never raise.

    The last bits of a numerical result can be different on a different
    CPU, because the linear-algebra libraries select different instruction
    sets (ISA flags such as ``avx2``). The record of the CPU can explain
    such differences. The model is the first ``model name`` line of
    ``/proc/cpuinfo``. Otherwise it is ``platform.processor()`` if not
    empty, or ``"unknown"``. ``isa`` is the sorted intersection of the
    first ``flags`` line with ``ISA_FLAGS``, or ``[]``.

    Returns
    -------
    dict
        ``model`` (str), ``source`` (``"/proc/cpuinfo"``,
        ``"platform.processor"`` or ``"none"``), ``isa`` (list of str), and
        ``error`` (the read failure as text, or None).
    """
    text, error = "", None
    try:
        text = CPUINFO.read_text(encoding="utf-8")
    except Exception as exc:  # noqa: BLE001  (recorded below, never dropped)
        error = _error_text(exc)
    model = re.search(r"^model name\s*:\s*(.*)$", text, re.MULTILINE)
    flags = re.search(r"^flags\s*:\s*(.*)$", text, re.MULTILINE)
    isa = sorted(set(flags.group(1).split()) & set(ISA_FLAGS)) if flags else []
    if model and model.group(1).strip():
        return {
            "model": model.group(1).strip(),
            "source": "/proc/cpuinfo",
            "isa": isa,
            "error": error,
        }
    processor = platform.processor().strip()
    if processor:
        return {
            "model": processor,
            "source": "platform.processor",
            "isa": isa,
            "error": error,
        }
    return {"model": "unknown", "source": "none", "isa": isa, "error": error}


def _site_relative(path: Path) -> str:
    """Return ``path`` relative to the site-packages of numpy or scipy.

    If ``path`` is under neither, the function returns the absolute path.
    Thus the record does not depend on the location of the virtual
    environment.
    """
    for module in (np, scipy):
        try:
            return path.relative_to(
                Path(module.__file__).resolve().parents[1]
            ).as_posix()
        except ValueError:
            continue
    return str(path)


def _mapped_openblas() -> list[Path]:
    """Return the paths of the OpenBLAS libraries loaded in this process."""
    paths: set[Path] = set()
    for line in MAPS.read_text(encoding="utf-8").splitlines():
        fields = line.split(maxsplit=5)
        if (
            len(fields) == 6
            and fields[5].startswith("/")
            and "openblas" in fields[5].lower()
        ):
            paths.add(Path(fields[5].removesuffix(" (deleted)")))
    return sorted(paths)


def _call_string(handle: object, names: tuple[str, ...]) -> str:
    """Call the first C function in ``names`` that ``handle`` defines.

    Returns
    -------
    str
        The text that the function returns.

    Raises
    ------
    AttributeError
        If ``handle`` defines none of the functions.
    """
    for name in names:
        try:
            function = getattr(handle, name)
        except AttributeError:
            continue
        function.restype = ctypes.c_char_p
        return function().decode("ascii", errors="replace")
    raise AttributeError(f"none of {', '.join(names)} is defined")


def _probe_library(path: Path) -> dict:
    """Get the corename and configuration of one loaded OpenBLAS library.

    The ``error`` field of the entry records a failure. The function does
    not raise.
    """
    entry: dict = {
        "library": _site_relative(path),
        "corename": None,
        "config": None,
        "error": None,
    }
    try:
        handle = ctypes.CDLL(str(path), mode=os.RTLD_NOLOAD | os.RTLD_LAZY)
        entry["corename"] = _call_string(handle, CORENAME_SYMBOLS)
        entry["config"] = _call_string(handle, CONFIG_SYMBOLS)
    except (
        Exception
    ) as exc:  # noqa: BLE001  (recorded in the entry, never dropped)
        entry["error"] = _error_text(exc)
    return entry


def blas_record() -> dict:
    """Record the OpenBLAS kernel (corename) that runs. Never raise.

    OpenBLAS does the matrix arithmetic of numpy and scipy. At start-up it
    selects a *kernel*: a set of routines tuned for the CPU. The function
    opens each library of ``/proc/self/maps`` with ``RTLD_NOLOAD``, which
    loads nothing new, and gets its corename and configuration string. The
    corename is the kernel that runs. It is not always the kernel that
    ``OPENBLAS_CORETYPE`` requests, and ``np.show_config`` shows only the
    build-time string.

    Returns
    -------
    dict
        ``libraries``: a list of ``{"library", "corename", "config",
        "error"}``, sorted by path, with ``library`` relative to
        site-packages. ``error``: the reason why the list failed, or None.
    """
    try:
        paths = _mapped_openblas()
    except Exception as exc:  # noqa: BLE001  (recorded, never dropped)
        return {"libraries": [], "error": _error_text(exc)}
    return {
        "libraries": [_probe_library(path) for path in paths],
        "error": None,
    }


def simd_record() -> dict:
    """Record the SIMD dispatch of numpy at run time. Never raise.

    SIMD (single instruction, multiple data) instructions let the CPU
    operate on several numbers at once. The function reads the ``found``
    list of ``np.show_config``: the instruction sets that numpy found on
    this machine.

    Returns
    -------
    dict
        ``found`` (list of str, ``[]`` if numpy gives none) and ``error``
        (text, or None).
    """
    try:
        found = (
            np.show_config(mode="dicts")
            .get("SIMD Extensions", {})
            .get("found", [])
        )
        return {"found": [str(name) for name in found], "error": None}
    except Exception as exc:  # noqa: BLE001  (recorded, never dropped)
        return {"found": [], "error": _error_text(exc)}


def probe_errors(block: dict) -> list[str]:
    """Return the platform probes that failed or used a weaker source.

    The caller counts and logs the texts, so that no failure or fallback is
    silent. A *failure* is an ``error`` that is not None. A *fallback*
    raises nothing but uses a weaker source: the CPU model from
    ``platform.processor`` or "unknown", no ISA flags on x86-64, or no
    OpenBLAS library found by a probe that did not fail.

    Parameters
    ----------
    block : dict
        A provenance block from ``collect``.

    Returns
    -------
    list[str]
        One text for each failure or fallback. Empty if there is none.
    """
    found = []
    cpu = block["cpu"]
    if cpu["error"]:
        found.append(f"cpu: {cpu['error']}")
    if cpu["source"] != "/proc/cpuinfo":
        found.append(f"cpu: model from {cpu['source']}")
    if not cpu["isa"] and platform.machine() == "x86_64":
        found.append("cpu: no ISA flags found on x86_64")
    for name in ("blas", "numpy_simd"):
        if block[name]["error"]:
            found.append(f"{name}: {block[name]['error']}")
    if not block["blas"]["libraries"] and not block["blas"]["error"]:
        found.append("blas: no OpenBLAS library mapped")
    for entry in block["blas"]["libraries"]:
        if entry["error"]:
            found.append(f"blas {entry['library']}: {entry['error']}")
    return found


def header_label(seed_id: str) -> str:
    """Return the label that each output shows for a seed identifier.

    The label shows if a result comes from a development run ("not a
    hypothesis test") or from a confirmatory run that is not promoted. See
    LPC.PC.13 (regeneration and promotion) in
    docs/agent/governance/project-constitution.md.

    Parameters
    ----------
    seed_id : str
        ``DEV-n`` or ``CONF-n``.

    Returns
    -------
    str
        The label.

    Raises
    ------
    ValueError
        If ``seed_id`` is neither ``DEV-n`` nor ``CONF-n``.
    """
    if seed_id.startswith("DEV-"):
        return f"DEVELOPMENT ({seed_id}): not a hypothesis test"
    if seed_id.startswith("CONF-"):
        return "CONFIRMATORY: UNPROMOTED"
    raise ValueError(f"seed id {seed_id!r} is neither DEV-n nor CONF-n")


def config_record(config: StudyConfig) -> dict:
    """Return the configuration as a dict.

    For a confirmatory identifier, the seed value becomes None, so that the
    sealed seed never goes to disk. See LPC.PC.7 (seed separation) in
    docs/agent/governance/project-constitution.md.
    """
    record = dataclasses.asdict(config)
    if config.seed_id.startswith("CONF-"):
        record["seed"] = None
    return record


def _package_versions() -> dict[str, str | None]:
    """Return the installed version of each package in ``PACKAGES``.

    A package that is not installed gets None. The caller logs it.
    """
    versions: dict[str, str | None] = {}
    for name in PACKAGES:
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = None
    return versions


def collect(
    config: StudyConfig,
    seed_id: str,
    argv: list[str],
    clock: RunClock,
) -> dict:
    """Make the provenance block at the start of a run.

    Parameters
    ----------
    config : StudyConfig
        Configuration of the run. The record has a null seed for a
        confirmatory run.
    seed_id : str
        ``DEV-n`` or ``CONF-n``. The block never records the seed value of
        ``CONF-n``.
    argv : list[str]
        Command-line arguments, so that the run can be made again.
    clock : RunClock
        Clock of the run, which supplies ``start_utc``.

    Returns
    -------
    dict
        The block, with ``complete`` False and null end-of-run fields.
    """
    commit, dirty, git_error = git_state(ROOT)
    devices = jax.devices()
    precision = jax.config.jax_default_matmul_precision
    return {
        "schema": SCHEMA,
        "seed_id": seed_id,
        "seed_kind": (
            "confirmatory" if seed_id.startswith("CONF-") else "development"
        ),
        "label": header_label(seed_id),
        "promoted": False,
        "commit": commit,
        "dirty": dirty,
        "git_error": git_error,
        "preset": config.name,
        "config": config_record(config),
        "argv": list(argv),
        "python": platform.python_version(),
        "packages": _package_versions(),
        "platform": platform.platform(),
        "cpu": cpu_record(),
        "blas": blas_record(),
        "numpy_simd": simd_record(),
        "device": {
            "backend": jax.default_backend(),
            "kind": devices[0].device_kind,
            "count": len(devices),
        },
        "jax_x64": bool(jax.config.jax_enable_x64),
        "jax_matmul_precision": None if precision is None else str(precision),
        "env": {name: os.environ.get(name) for name in ENV_NAMES},
        "start_utc": clock.start_utc,
        "end_utc": None,
        "wall_seconds": None,
        "peak_rss_bytes": None,
        "device_peak_bytes": None,
        "complete": False,
    }


def finish(block: dict, clock: RunClock) -> dict:
    """Return a copy of ``block``, completed at the end of the run.

    The copy adds the end time, the wall time from ``clock`` (s), the peak
    memory (bytes), and sets ``complete`` to True.
    """
    return {
        **block,
        "end_utc": dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "wall_seconds": clock.elapsed(),
        "peak_rss_bytes": peak_rss_bytes(),
        "device_peak_bytes": device_peak_bytes(),
        "complete": True,
    }
