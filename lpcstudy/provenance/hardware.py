"""Describe the processor and the libraries that made the numbers."""

from __future__ import annotations

import ctypes
import os
import platform
import re
import resource
import sys
from pathlib import Path

import jax
import numpy as np
import scipy.linalg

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
