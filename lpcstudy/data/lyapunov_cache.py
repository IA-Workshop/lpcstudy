"""Keep the Lyapunov exponent of each system in a cache file."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from lpc.systems.lyapunov import lyapunov_guarded
from lpc.systems.orbits import OrbitDivergence, checked_bound
from lpc.systems.spec import SystemSpec


def lyapunov_record(spec: SystemSpec, cache: Path) -> tuple[float, float]:
    """Return the largest Lyapunov exponent and the orbit maximum.

    The exponent sets the time unit of the study. It needs a long trajectory,
    so the function computes it one time and keeps it in the JSON file
    ``cache``: ``{name: {"lambda_max": ..., "orbit_max_abs": ...}}``. An
    *old-form entry* is a bare number, from before the orbit guard. The
    function computes it again with the guard, and requires the same bits
    (DEC-0017 Q1 in docs/agent/records/decisions.md).

    Raises
    ------
    OrbitDivergence
        If an orbit, computed or cached, is not in the bound of the system.
    RuntimeError
        If the new value of an old-form entry differs in one bit or more.
    ValueError
        If the bound is not usable, or the entry is malformed.
    """
    bound = checked_bound(spec)
    store = json.loads(cache.read_text()) if cache.exists() else {}
    entry = store.get(spec.name)
    where = f"{cache}: entry '{spec.name}'"
    if isinstance(entry, dict):
        return _read_entry(entry, where, bound)
    if entry is not None and (
        isinstance(entry, bool) or not isinstance(entry, (int, float))
    ):
        raise ValueError(f"{where} is malformed: {entry!r}")
    lam, largest = lyapunov_guarded(
        spec, 20 * spec.max_dt, n_steps=spec.lyapunov_steps, burn_in=5_000
    )
    if entry is not None:
        _require_same_bits(float(entry), lam, f"{cache}: '{spec.name}'")
    store[spec.name] = {"lambda_max": lam, "orbit_max_abs": largest}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(store, indent=2))
    return lam, largest


def _read_entry(entry: dict, where: str, bound: float) -> tuple[float, float]:
    """Return the two numbers of a cached entry, after a check of both."""
    if set(entry) != {"lambda_max", "orbit_max_abs"} or not all(
        isinstance(v, float) for v in entry.values()
    ):
        raise ValueError(f"{where} is malformed: {entry!r}")
    if not entry["orbit_max_abs"] <= bound:  # also refuses NaN
        raise OrbitDivergence(
            f"{where}: cached orbit max|x| {entry['orbit_max_abs']!r} "
            f"exceeds the bound {bound:g}"
        )
    return entry["lambda_max"], entry["orbit_max_abs"]


def _require_same_bits(old: float, new: float, where: str) -> None:
    """Refuse a recomputed exponent that differs from the cached one."""
    if struct.pack("<d", new) != struct.pack("<d", old):
        raise RuntimeError(
            f"{where}: legacy exponent {old!r} differs from the "
            f"recomputation under the orbit guard {new!r} (a CPU, XLA build "
            "or code change; delete the cache entry only after the owner has "
            "seen this)"
        )
