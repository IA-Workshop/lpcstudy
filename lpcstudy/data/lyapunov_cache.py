"""Keep the Lyapunov exponent of each system in a cache file."""

from __future__ import annotations

import json
import struct
from pathlib import Path

from lpc.systems.catalog import SystemSpec
from lpc.systems.lyapunov import lyapunov_guarded
from lpc.systems.orbits import OrbitDivergence, checked_bound


def lyapunov_record(spec: SystemSpec, cache: Path) -> tuple[float, float]:
    """Return the largest Lyapunov exponent and the orbit maximum, with a cache.

    The exponent sets the time unit of the study. It needs a long trajectory,
    so the function computes it one time and keeps it in a cache file. The
    cache holds ``{name: {"lambda_max": ..., "orbit_max_abs": ...}}``. The
    function reads an entry in this form and does not compute it again. An
    *old-form entry* is a bare number, from before the orbit guard. The
    function computes it again one time, with the guard. The IEEE bytes of
    the new value must be equal to the cached value. Then the function
    writes the entry in the new form. See DEC-0017 Q1 (diverging orbit
    refuses the run) in docs/agent/records/decisions.md.

    Parameters
    ----------
    spec : SystemSpec
        The system description. It must have ``orbit_bound``.
    cache : Path
        The JSON file of the exponents from earlier computations.

    Returns
    -------
    tuple[float, float]
        The exponent (per natural time unit), and ``max |x|`` over the orbit
        that gave it.

    Raises
    ------
    OrbitDivergence
        If a computed orbit fails the guard, or a cached ``orbit_max_abs``
        is above the bound or is not finite.
    RuntimeError
        If the new value of an old-form entry is different in one bit or
        more.
    ValueError
        If the bound is not usable, or the entry is not a number and not a
        complete entry in the new form.
    """
    bound = checked_bound(spec)
    store = json.loads(cache.read_text()) if cache.exists() else {}
    entry = store.get(spec.name)
    if isinstance(entry, dict):
        if set(entry) != {"lambda_max", "orbit_max_abs"} or not all(
            isinstance(v, float) for v in entry.values()
        ):
            raise ValueError(
                f"{cache}: entry '{spec.name}' is malformed: {entry!r}"
            )
        if not entry["orbit_max_abs"] <= bound:  # also refuses NaN
            raise OrbitDivergence(
                f"{cache}: cached orbit max|x| {entry['orbit_max_abs']!r} of "
                f"'{spec.name}' exceeds the bound {bound:g}"
            )
        return entry["lambda_max"], entry["orbit_max_abs"]
    if entry is not None and (
        isinstance(entry, bool) or not isinstance(entry, (int, float))
    ):
        raise ValueError(
            f"{cache}: entry '{spec.name}' is malformed: {entry!r}"
        )
    interval = 20 * spec.max_dt
    lam, largest = lyapunov_guarded(
        spec,
        interval,
        n_steps=spec.lyapunov_steps,
        burn_in=5_000,
    )
    if entry is not None and struct.pack("<d", lam) != struct.pack(
        "<d",
        float(entry),
    ):
        raise RuntimeError(
            f"{cache}: legacy exponent of '{spec.name}' {float(entry)!r} "
            f"differs from the "
            f"recomputation under the orbit guard {lam!r} (a CPU, XLA build or "
            f"code change; "
            "delete the cache entry only after the owner has seen this)"
        )
    store[spec.name] = {"lambda_max": lam, "orbit_max_abs": largest}
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(store, indent=2))
    return lam, largest
