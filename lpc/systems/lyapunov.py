"""Compute how fast a small error grows: the Lyapunov exponents of a system.

Benettin's method follows small perturbations along the orbit. After each step,
a QR factorization makes their directions orthonormal again. An exponent is the
mean log growth rate of one direction.

The largest exponent sets the time unit of the study. Thus a regression test
and the V4 check (v3, section 6) fix its value bit for bit on one CPU and one
build of the XLA compiler. The owner is to review the orbit guard before the
freeze.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from lpc.systems.catalog import SystemSpec
from lpc.systems.orbits import (
    OrbitDivergence,
    checked_bound,
    make_flow_step,
    refuse,
)

StepFn = Callable[[jnp.ndarray], jnp.ndarray]
"""A flow map: a state ``(m,)`` to the state one step later."""

Watch = tuple[jnp.ndarray, jnp.ndarray]
"""The largest ``|x|`` so far, and the first failing step (-1 for none)."""


def lyapunov_guarded(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> tuple[float, float]:
    """Estimate the largest Lyapunov exponent, with the orbit guard.

    The guard checks each state of the burn-in and of the averaging loop (the
    start is state 0). ``interval`` is the length of one step (natural time
    units). ``n_steps`` averaging steps follow ``burn_in`` discarded steps.

    Returns
    -------
    tuple[float, float]
        The exponent (per natural time unit), and ``max |x|`` over the
        checked states.

    Raises
    ------
    OrbitDivergence
        If the orbit fails the guard. The message gives the first failing
        step.
    ValueError
        If the bound is unusable (see ``checked_bound``).
    """
    bound = checked_bound(spec)
    step_fn = make_flow_step(spec, spec.params, interval)
    state, watch = _burn_guarded(spec, step_fn, burn_in)
    jac_fn = jax.jacfwd(step_fn)

    def body(carry, _):
        """Check, propagate and re-orthonormalize one averaging step."""
        current, basis, index, watch = carry
        watch = _watch_state(watch, current, index, bound=bound)
        basis, growth = _stretch_basis(jac_fn(current), basis)
        return (step_fn(current), basis, index + 1, watch), growth[0]

    index = jnp.asarray(burn_in, dtype=jnp.int64)
    (_, _, _, (largest, first)), growth = jax.jit(
        lambda c: jax.lax.scan(body, c, None, length=n_steps)
    )((state, jnp.eye(spec.dim), index, watch))
    if int(first) >= 0:
        raise refuse(spec, "lyapunov", float(largest), int(first))
    return float(jnp.sum(growth) / (n_steps * interval)), float(largest)


def _burn_guarded(
    spec: SystemSpec, step_fn: StepFn, burn_in: int
) -> tuple[jnp.ndarray, Watch]:
    """Discard the burn-in steps, and check each of their states."""
    bound = checked_bound(spec)

    def body(index, carry):
        """Check one burn-in state, then advance it."""
        state, watch = carry
        return step_fn(state), _watch_state(watch, state, index, bound=bound)

    state = jnp.asarray(spec.initial_state, dtype=jnp.float64)
    watch = (
        jnp.asarray(0.0, dtype=jnp.float64),
        jnp.asarray(-1, dtype=jnp.int64),
    )
    return jax.jit(lambda c: jax.lax.fori_loop(0, burn_in, body, c))(
        (state, watch)
    )


def _watch_state(
    watch: Watch, state: jnp.ndarray, index: jnp.ndarray, *, bound: float
) -> Watch:
    """Update the largest ``|x|`` and the first failing step.

    A state fails if ``not (all finite and |x| <= bound)``. The Jacobian at a
    NaN state can be finite, so the exponent alone cannot show a divergence.
    """
    largest, first = watch
    size = _state_size(state)
    # NaN fails the comparison.
    bad = jnp.logical_not(size <= bound)
    return (
        jnp.maximum(largest, size),
        jnp.where((first < 0) & bad, index, first),
    )


def _state_size(state: jnp.ndarray) -> jnp.ndarray:
    """Return ``|x|``, or NaN if a coordinate of the state is not finite."""
    finite = jnp.all(jnp.isfinite(state))
    return jnp.where(finite, jnp.abs(state[0]), jnp.nan)


def _stretch_basis(
    jacobian: jnp.ndarray, basis: jnp.ndarray
) -> tuple[jnp.ndarray, jnp.ndarray]:
    """Move the directions by one step, and make them orthonormal again.

    The second result is the log growth of each direction.
    """
    q_mat, r_mat = jnp.linalg.qr(jacobian @ basis)
    stretch = jnp.diag(r_mat)
    return q_mat * jnp.sign(stretch), jnp.log(jnp.abs(stretch))


def estimate_lyapunov(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> float:
    """Return only the exponent of :func:`lyapunov_guarded`.

    The parameters are those of :func:`lyapunov_guarded`. The result is the
    largest Lyapunov exponent (per natural time unit).

    Raises
    ------
    OrbitDivergence
        If the orbit fails the guard, as in :func:`lyapunov_guarded`.
    ValueError
        If the bound is unusable (see ``checked_bound``).
    """
    return lyapunov_guarded(spec, interval, n_steps, burn_in)[0]


def lyapunov_spectrum(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> np.ndarray:
    """Estimate all Lyapunov exponents (per natural time unit).

    The arguments are those of :func:`lyapunov_guarded`. This function
    averages the growth of every direction, not only the first. The orbit
    guard checks only the averaging states, not the burn-in states.

    Returns
    -------
    np.ndarray
        Exponents, sorted from the largest, shape ``(spec.dim,)``.

    Raises
    ------
    OrbitDivergence
        If an averaging state is non-finite or has ``|x| > B``.
    ValueError
        If the bound is unusable (see ``checked_bound``).
    """
    bound = checked_bound(spec)
    step_fn = make_flow_step(spec, spec.params, interval)
    jac_fn = jax.jacfwd(step_fn)

    def body(carry, _):
        """Propagate and re-orthonormalize one step, and emit its growth."""
        current, basis = carry
        basis, growth = _stretch_basis(jac_fn(current), basis)
        return (step_fn(current), basis), (growth, _state_size(current))

    state = jax.jit(
        lambda s: jax.lax.fori_loop(0, burn_in, lambda _, c: step_fn(c), s)
    )(jnp.asarray(spec.initial_state, dtype=jnp.float64))
    _, (growth, sizes) = jax.jit(
        lambda c: jax.lax.scan(body, c, None, length=n_steps)
    )((state, jnp.eye(spec.dim)))
    largest = float(jnp.max(sizes))
    if not largest <= bound:
        raise OrbitDivergence(
            f"{spec.name}: spectrum orbit max {largest!r} fails the bound "
            f"{bound:g}"
        )
    exponents = np.asarray(jnp.sum(growth, axis=0)) / (n_steps * interval)
    return np.sort(exponents)[::-1]


def kaplan_yorke(exponents: np.ndarray) -> float:
    """Return the Kaplan-Yorke dimension of a spectrum.

    The dimension is
    ``D_KY = j + (lambda_1 + ... + lambda_j) / |lambda_{j+1}|``, with ``j``
    the largest index whose partial sum is non-negative. If the first
    exponent is negative, the dimension is 0. If all partial sums are
    non-negative, the dimension is ``len(exponents)``.

    Parameters
    ----------
    exponents : np.ndarray
        Exponents, sorted from the largest (per natural time unit).

    Returns
    -------
    float
        The Kaplan-Yorke dimension (dimensionless).
    """
    sums = np.cumsum(exponents)
    if sums[0] < 0.0:
        return 0.0
    if sums[-1] >= 0.0:
        return float(len(exponents))
    j = int(np.max(np.nonzero(sums >= 0.0)[0])) + 1
    return j + float(sums[j - 1]) / abs(float(exponents[j]))
