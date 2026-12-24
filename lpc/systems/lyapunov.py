"""Compute how fast a small error grows: the Lyapunov exponents of a system."""

from __future__ import annotations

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


def lyapunov_guarded(
    spec: SystemSpec, interval: float, n_steps: int, burn_in: int
) -> tuple[float, float]:
    """Estimate the largest Lyapunov exponent, with the orbit guard.

    Benettin's method follows small perturbations along the orbit. After
    each step, a QR factorization makes the directions orthonormal again.
    The exponent is the mean log growth rate of the first direction.

    The guard checks the states ``0 ... burn_in + n_steps - 1`` (the start
    is state 0) in the burn-in and the averaging loops. A state fails if
    ``not (all finite and |x| <= B)``. The state arithmetic is that of the
    unguarded loop, so the exponent is the same bit for bit on one CPU and
    XLA build. A regression test and the V4 check (v3, section 6) fix the
    XLA float path. The Jacobian at a NaN state can be finite, so the
    exponent alone cannot show a divergence. The owner is to review this
    guard before the freeze, because it sets the time unit of the study.

    Parameters
    ----------
    spec : SystemSpec
        System description (``orbit_bound`` is required).
    interval : float
        Step length used for tangent propagation (natural time units).
    n_steps : int
        Number of averaging steps.
    burn_in : int
        Number of steps discarded before averaging.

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
        If the bound is unusable (see ``SystemSpec.orbit_bound``).
    """
    bound = checked_bound(spec)
    step_fn = make_flow_step(spec, spec.params, interval)
    jac_fn = jax.jacfwd(step_fn)

    def check(state, index, largest, first):
        """Update the running max of ``|x|`` and the first failing index."""
        finite = jnp.all(jnp.isfinite(state))
        # NaN marks a non-finite state.
        size = jnp.where(finite, jnp.abs(state[0]), jnp.nan)
        bad = jnp.logical_not(finite & (size <= bound))
        return jnp.maximum(largest, size), jnp.where(
            (first < 0) & bad, index, first
        )

    def burn_body(index, carry):
        """Check one burn-in state, then advance it."""
        state, largest, first = carry
        largest, first = check(state, index, largest, first)
        return step_fn(state), largest, first

    state = jnp.asarray(spec.initial_state, dtype=jnp.float64)
    state, largest, first = jax.jit(
        lambda c: jax.lax.fori_loop(0, burn_in, burn_body, c)
    )(
        (
            state,
            jnp.asarray(0.0, dtype=jnp.float64),
            jnp.asarray(-1, dtype=jnp.int64),
        )
    )

    def body(carry, _):
        """Check, propagate and re-orthonormalize one averaging step."""
        current, basis, index, largest, first = carry
        largest, first = check(current, index, largest, first)
        propagated = jac_fn(current) @ basis
        q_mat, r_mat = jnp.linalg.qr(propagated)
        signs = jnp.sign(jnp.diag(r_mat))
        q_mat = q_mat * signs
        log_growth = jnp.log(jnp.abs(jnp.diag(r_mat)))
        return (
            (step_fn(current), q_mat, index + 1, largest, first),
            log_growth[0],
        )

    basis = jnp.eye(spec.dim)
    (_, _, _, largest, first), growth = jax.jit(
        lambda c: jax.lax.scan(body, c, None, length=n_steps)
    )((state, basis, jnp.asarray(burn_in, dtype=jnp.int64), largest, first))
    if int(first) >= 0:
        raise refuse(spec, "lyapunov", float(largest), int(first))
    return float(jnp.sum(growth) / (n_steps * interval)), float(largest)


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
    """Estimate the full Lyapunov spectrum by Benettin's method.

    The loop is that of :func:`lyapunov_guarded`, but it averages the log
    growth of every direction, not only the first. The orbit guard checks
    only the averaging states, not the burn-in states.

    Parameters
    ----------
    spec : SystemSpec
        System description (``orbit_bound`` is required).
    interval : float
        Step length used for tangent propagation (natural time units).
    n_steps : int
        Number of averaging steps.
    burn_in : int
        Number of steps discarded before averaging.

    Returns
    -------
    np.ndarray
        Exponents per natural time unit, sorted from the largest, shape
        ``(spec.dim,)``.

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
    state = jnp.asarray(spec.initial_state, dtype=jnp.float64)

    def burn_body(_, current):
        """Advance one burn-in state."""
        return step_fn(current)

    state = jax.jit(lambda s: jax.lax.fori_loop(0, burn_in, burn_body, s))(
        state
    )

    def body(carry, _):
        """Propagate and re-orthonormalize one step, and emit its growth."""
        current, basis = carry
        q_mat, r_mat = jnp.linalg.qr(jac_fn(current) @ basis)
        q_mat = q_mat * jnp.sign(jnp.diag(r_mat))
        size = jnp.where(
            jnp.all(jnp.isfinite(current)), jnp.abs(current[0]), jnp.nan
        )
        return (step_fn(current), q_mat), (
            jnp.log(jnp.abs(jnp.diag(r_mat))),
            size,
        )

    _, (growth, sizes) = jax.jit(
        lambda c: jax.lax.scan(body, c, None, length=n_steps)
    )((state, jnp.eye(spec.dim)))
    largest = float(jnp.max(sizes))
    if not largest <= bound:
        raise OrbitDivergence(
            f"{spec.name}: spectrum orbit max {largest!r} fails the bound "
            f"{bound:g}"
        )
    return np.sort(np.asarray(jnp.sum(growth, axis=0)) / (n_steps * interval))[
        ::-1
    ]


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
