"""Integrate the equations in time, and refuse an orbit that diverges."""

from __future__ import annotations

import math
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from lpc.systems.catalog import SystemSpec


def make_flow_step(
    spec: SystemSpec, params: dict[str, float], interval: float
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build the flow map over one observation interval (fixed-step RK4).

    The interval is cut into equal substeps, none longer than
    ``spec.max_dt``, and one RK4 step is taken for each substep.

    Parameters
    ----------
    spec : SystemSpec
        System description (provides the vector field and ``max_dt``).
    params : dict[str, float]
        Parameters to integrate with (nominal or perturbed).
    interval : float
        Observation interval ``Delta`` in natural time units.

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        Pure function ``state -> Phi^Delta(state)``.
    """
    substeps = max(1, math.ceil(interval / spec.max_dt))
    dt = interval / substeps
    field_fn = spec.field_fn

    def rk4_step(state: jnp.ndarray) -> jnp.ndarray:
        """Take one classical RK4 step of length ``dt``."""
        k1 = field_fn(state, params)
        k2 = field_fn(state + 0.5 * dt * k1, params)
        k3 = field_fn(state + 0.5 * dt * k2, params)
        k4 = field_fn(state + dt * k3, params)
        return state + dt / 6.0 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)

    def flow_step(state: jnp.ndarray) -> jnp.ndarray:
        """Take ``substeps`` RK4 steps, one observation interval."""
        return jax.lax.fori_loop(0, substeps, lambda _, s: rk4_step(s), state)

    return flow_step


def simulate_trajectory(
    step_fn: Callable[[jnp.ndarray], jnp.ndarray],
    initial: jnp.ndarray,
    n_steps: int,
) -> np.ndarray:
    """Iterate a flow map and return the visited states.

    Parameters
    ----------
    step_fn : Callable
        Flow map over one observation interval.
    initial : jnp.ndarray
        Initial state.
    n_steps : int
        Number of states returned (the first is ``initial``).

    Returns
    -------
    np.ndarray
        Array of shape ``(n_steps, m)``.
    """

    def body(state, _):
        """Advance the state and emit the state before the step."""
        nxt = step_fn(state)
        return nxt, state

    _, states = jax.jit(lambda s: jax.lax.scan(body, s, None, length=n_steps))(
        jnp.asarray(initial, dtype=jnp.float64)
    )
    return np.asarray(states)


class OrbitDivergence(RuntimeError):
    """Signal that an orbit left the attractor bound or became non-finite.

    The run stops. A diverging orbit can give a finite, plausible Lyapunov
    exponent, and that exponent sets the time unit of the study. See
    DEC-0017 Q1 (diverging orbit refuses the run) in
    docs/agent/records/decisions.md.
    """


def checked_bound(spec: SystemSpec) -> float:
    """Return ``spec.orbit_bound`` after a check that the guards can use it.

    Raises
    ------
    ValueError
        If the bound is missing, not finite or not positive. Also if
        ``spec.observed_index`` is not 0: the bound is for the first
        coordinate, so a guard on another coordinate could pass a diverging
        orbit with no report.
    """
    bound = spec.orbit_bound
    if bound is None or not (math.isfinite(bound) and bound > 0.0):
        raise ValueError(
            f"orbit_bound of '{spec.name}' must be a positive finite float, "
            f"got {bound!r}: a spec without a bound is refused, never "
            "unguarded"
        )
    if spec.observed_index != 0:
        raise ValueError(
            f"observed_index of '{spec.name}' is {spec.observed_index}: the "
            "orbit bound applies to coordinate 0 only"
        )
    return float(bound)


def refuse(
    spec: SystemSpec, orbit: str, largest: float, first: int
) -> OrbitDivergence:
    """Build the refusal error for one orbit.

    The message gives the system, the orbit, the first failing step, the
    largest ``|x|`` and the bound.
    """
    size = f"{largest:.17g}" if math.isfinite(largest) else "non-finite"
    return OrbitDivergence(
        f"orbit '{orbit}' of '{spec.name}' left the bound: first failing "
        f"step {first}, max|x| {size}, bound {spec.orbit_bound:g} "
        "(the start is step 0)"
    )


def guard_orbit(spec: SystemSpec, orbit: str, states: np.ndarray) -> float:
    """Accept an orbit only if all values are finite and ``|x| <= B``.

    The test is ``|states[:, 0]| <= B``. The bound is closed, so ``B``
    itself passes. The owner is to review this guard before the freeze,
    because it sets the time unit of the study.

    Parameters
    ----------
    spec : SystemSpec
        System description. ``spec.orbit_bound`` is ``B``.
    orbit : str
        Name of the orbit in the refusal message (``statistics``, ``main``,
        ``estimator``).
    states : np.ndarray
        Simulated orbit of shape ``(n, m)``, with ``n`` rows and ``m``
        coordinates. It includes the burn-in. Row 0 is the start.

    Returns
    -------
    float
        ``max_t |states[t, 0]|``, or NaN if a coordinate of a row is not
        finite.

    Raises
    ------
    OrbitDivergence
        If a row fails. The message names the first failing row.
    ValueError
        If the bound is unusable (see ``checked_bound``), or ``states`` has
        the wrong shape or no rows.
    """
    bound = checked_bound(spec)
    if states.ndim != 2 or states.shape[0] == 0 or states.shape[1] != spec.dim:
        raise ValueError(
            f"orbit '{orbit}' of '{spec.name}': shape {states.shape} is not "
            f"(n >= 1, {spec.dim})"
        )
    finite = np.isfinite(states).all(axis=1)
    # NaN marks any non-finite coordinate.
    size = np.where(finite, np.abs(states[:, 0]), np.nan)
    failed = ~(finite & (size <= bound))
    # NaN propagates through max. The predicate above is the specification.
    largest = float(size.max())
    if failed.any():
        raise refuse(spec, orbit, largest, int(np.argmax(failed)))
    return largest
