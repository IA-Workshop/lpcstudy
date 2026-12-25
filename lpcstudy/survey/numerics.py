"""Check that the study can integrate a system, and measure its exponents.

The rules are fixed in ``docs/agent/notes/2026-12-25-dysts-preparation.md``.
Time is in natural units here, except where a name says steps. One Lyapunov
time (LT) is 30 steps.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, replace

import jax
import jax.numpy as jnp
import numpy as np

from lpc.systems.catalog import SystemSpec
from lpc.systems.orbits import make_flow_step

STEPS = 30
"""Observation steps in one Lyapunov time, as in the study."""

STEP_ERROR = 1e-4
"""Largest error of one step, in standard deviations of each coordinate.

The study accepts up to 9.4e-5 (Rossler). The reading noise is 1e-2."""

SUBSTEP_LIMIT = 200
"""Most RK4 substeps in one step. The most costly study system needs 62."""

ORBIT_STEPS = 500_000
"""Length of the long orbit: the longest orbit of a version 4 run."""

MEMBERS, SETTLE, AVERAGE = 64, 20, 100
"""Orbits of the exponent estimate, and its two durations (LT)."""


@dataclass(frozen=True)
class Exponents:
    """Hold the Lyapunov exponents of a system.

    Attributes:
        mean: Exponents, largest first (1/time).
        error: Standard error of each exponent over the orbits (1/time).
        interval: Step length that the estimate used (time).
    """

    mean: np.ndarray
    error: np.ndarray
    interval: float

    @property
    def largest(self) -> float:
        """Return the largest exponent (1/time)."""
        return float(self.mean[0])

    @property
    def neutral(self) -> float:
        """Return the size of the exponent nearest 0, over the largest."""
        return float(np.min(np.abs(self.mean[1:])) / abs(self.largest))


def advance(spec: SystemSpec, interval: float, starts, steps: int):
    """Return the states of many orbits after a number of steps."""
    step = jax.vmap(make_flow_step(spec, spec.params, interval))
    return jax.jit(
        lambda s: jax.lax.fori_loop(0, steps, lambda _, u: step(u), s)
    )(starts)


def long_orbit(spec: SystemSpec, interval: float, start) -> np.ndarray:
    """Return an orbit of ``ORBIT_STEPS`` steps, shape ``(T, m)``."""
    step = make_flow_step(spec, spec.params, interval)
    scan = jax.jit(
        lambda s: jax.lax.scan(
            lambda u, _: (step(u), u), s, None, length=ORBIT_STEPS
        )
    )
    return np.asarray(scan(jnp.asarray(start))[1])


def step_error(spec: SystemSpec, interval: float, states) -> float:
    """Return the largest integration error over one step.

    The reference is the same step with substeps of half the length. Each
    coordinate is divided by its standard deviation over the states.
    """
    fine = replace(spec, max_dt=interval / (2 * substeps(spec, interval)))
    coarse, half = (
        jax.jit(jax.vmap(make_flow_step(s, s.params, interval)))(states)
        for s in (spec, fine)
    )
    gap = jnp.abs(coarse - half) / jnp.std(states, axis=0)
    # A comparison with NaN is false, so a failed step counts as infinite.
    worst = float(jnp.max(gap))
    return worst if math.isfinite(worst) else math.inf


def substeps(spec: SystemSpec, interval: float) -> int:
    """Return the number of RK4 substeps in one step."""
    return max(1, math.ceil(interval / spec.max_dt * (1 - 1e-12)))


def choose_step(spec: SystemSpec, interval: float, states) -> SystemSpec:
    """Return the system with the largest step that is accurate enough.

    The number of substeps doubles from 1 until ``step_error`` is at most
    ``STEP_ERROR``, or until it is above ``SUBSTEP_LIMIT``.
    """
    count = 1
    trial = replace(spec, max_dt=interval)
    while (
        step_error(trial, interval, states) > STEP_ERROR
        and count <= SUBSTEP_LIMIT
    ):
        count *= 2
        trial = replace(spec, max_dt=interval / count)
    return trial


def measure_exponents(spec: SystemSpec, interval: float, states) -> Exponents:
    """Measure all Lyapunov exponents with Benettin's method.

    One orbit starts at each state. The tangent vectors turn for ``SETTLE``
    LT first. The estimate is the mean growth over the next ``AVERAGE`` LT.

    Args:
        spec: The system.
        interval: Step length (time).
        states: States on the attractor, shape ``(MEMBERS, m)``.
    """
    step = make_flow_step(spec, spec.params, interval)

    def body(carry, _):
        """Move the state and the tangent vectors by one step."""
        state, basis = carry
        moved, push = jax.linearize(step, state)
        basis, growth = jnp.linalg.qr(jax.vmap(push, 1, 1)(basis))
        return (moved, basis), jnp.log(jnp.abs(jnp.diag(growth)))

    def follow(state):
        """Return the mean growth of the tangent vectors of one orbit."""
        carry = (state, jnp.eye(spec.dim))
        carry, _ = jax.lax.scan(body, carry, None, length=SETTLE * STEPS)
        _, growth = jax.lax.scan(body, carry, None, length=AVERAGE * STEPS)
        return jnp.mean(growth, axis=0) / interval

    rates = np.asarray(jax.jit(jax.vmap(follow))(jnp.asarray(states)))
    order = np.argsort(-rates.mean(axis=0))
    error = rates.std(axis=0, ddof=1) / math.sqrt(len(rates))
    return Exponents(rates.mean(axis=0)[order], error[order], interval)


def pick_states(orbit: np.ndarray, count: int) -> np.ndarray:
    """Return states at equal distances along an orbit."""
    return orbit[np.linspace(0, len(orbit) - 1, count).astype(int)]


def drift(orbit: np.ndarray) -> float:
    """Return how much the last tenth of an orbit differs from all of it.

    The value is the largest of two changes over the coordinates: the change
    of the mean in standard deviations, and the relative change of the
    standard deviation. An orbit that leaves the chaotic set has a large value.
    """
    last, scale = orbit[-len(orbit) // 10 :], orbit.std(axis=0)
    shift = np.abs(last.mean(axis=0) - orbit.mean(axis=0)) / scale
    spread = np.abs(last.std(axis=0) / scale - 1.0)
    return float(np.max([shift, spread]))


def settle(spec: SystemSpec, interval: float) -> np.ndarray:
    """Return states on the attractor, one from each fifth LT of an orbit.

    The first 500 LT are left out.
    """
    fine = replace(spec, max_dt=min(spec.max_dt, interval / 16))
    step = jax.jit(make_flow_step(fine, fine.params, 5 * STEPS * interval))
    state = advance(
        fine, interval, jnp.asarray([spec.initial_state]), 500 * STEPS
    )[0]
    _, states = jax.lax.scan(
        lambda s, _: (step(s), s), state, None, length=20 * MEMBERS
    )
    return np.asarray(states)


def check_system(spec: SystemSpec, guess: float) -> tuple[SystemSpec, dict]:
    """Choose the numerics of a system and measure what the rules need.

    Args:
        spec: The system of ``equations.make_spec``.
        guess: The largest exponent that ``dysts`` gives (1/time).

    Returns:
        The system with its time step and orbit bound, and the measurements.

    Raises:
        FloatingPointError: If the first orbit is not finite.
    """
    interval = 1.0 / (STEPS * guess)
    states = settle(spec, interval)
    if not np.isfinite(states).all():
        raise FloatingPointError("the first orbit is not finite")
    # The stored exponent can be wrong, so the unit is measured two times.
    for _ in range(2):
        spec = choose_step(spec, interval, states)
        exponents = measure_exponents(
            spec, interval, pick_states(states, MEMBERS)
        )
        if not exponents.largest > 0:
            break
        interval = 1.0 / (STEPS * exponents.largest)
    spec = choose_step(spec, interval, states)
    orbit = long_orbit(spec, interval, states[-1])
    finite = bool(np.isfinite(orbit).all())
    largest = float(np.max(np.abs(orbit[:, 0]))) if finite else math.inf
    values = {
        **asdict(exponents),
        "neutral": exponents.neutral,
        "guess": guess,
        "interval": interval,
        "substeps": substeps(spec, interval),
        "step_error": step_error(spec, interval, states),
        "finite": finite,
        "largest_x": largest,
        "drift": drift(orbit) if finite else math.inf,
    }
    return replace(spec, orbit_bound=1.5 * largest), values


def failures(values: dict) -> list[str]:
    """Return the rules N1 to N5 that the measurements of a system break."""
    largest, error = values["mean"][0], values["error"][0]
    rules = {
        "N1 step": values["step_error"] <= STEP_ERROR
        and values["substeps"] <= SUBSTEP_LIMIT,
        "N2 orbit": values["finite"] and values["drift"] <= 0.2,
        "N3 chaos": largest > 0 and error <= 0.05 * largest,
        "N4 flow": values["neutral"] <= 0.1,
        "N5 contraction": sum(values["mean"]) < -0.01 * largest,
    }
    return [name for name, holds in rules.items() if not holds]
