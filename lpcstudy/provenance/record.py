"""Collect what made a result: commit, seed, settings, versions and platform."""

from __future__ import annotations

import dataclasses
import datetime as dt
import os
import platform
import time
from importlib import metadata
from pathlib import Path

import jax

from lpcstudy.config import StudyConfig
from lpcstudy.provenance.git import git_state
from lpcstudy.provenance.hardware import (
    blas_record,
    cpu_record,
    device_peak_bytes,
    peak_rss_bytes,
    simd_record,
)

# Name and version of the block layout.
SCHEMA = "lpcstudy.provenance/2"
# Root directory of the repository.
ROOT = Path(__file__).resolve().parents[2]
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
