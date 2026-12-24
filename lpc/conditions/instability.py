"""Compute instability: how much a small error of the state grows.

The *gain* ``g_H`` is the largest factor by which a small error of the start
state grows in the observation after ``H`` steps. The *growth exponent* is the
slope of ``ln g_H``.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

# Type of a flow map: a state (m,) to the state one step later (m,).
StepFn = Callable[[jnp.ndarray], jnp.ndarray]


def make_amplification(
    step_fn: StepFn,
    observed_index: int,
    obs_scale: float,
    unwhiten: np.ndarray,
    n_steps: int,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a batched function that gives ``g_H(s) = ||Gamma_H(s)||``.

    The row vector ``Gamma_H(s) = grad h(Phi^H s) D Phi^H(s)`` gives the
    change of the observation ``H`` steps later for a small error in the
    start state. ``D Phi^H`` is the Jacobian of ``H`` flow steps. The
    function multiplies it on the right by ``C^{1/2}`` (whitened latent
    coordinates) and divides it by ``sigma_x`` (normalized observation).

    Parameters
    ----------
    step_fn : StepFn
        Flow map over one observation interval.
    observed_index : int
        Index of the observed coordinate.
    obs_scale : float
        Standard deviation ``sigma_x`` of the observation (observation units).
    unwhiten : np.ndarray
        ``C^{1/2}``, the square root of the state covariance ``C``.
    n_steps : int
        Largest horizon (steps).

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        A function from physical states ``(n, m)`` to ``g_H`` with the shape
        ``(n, n_steps)`` (dimensionless).
    """
    jac = jax.jacfwd(step_fn)
    root = jnp.asarray(unwhiten)

    def single(state: jnp.ndarray) -> jnp.ndarray:
        """Return ``g_H`` of one state for ``H = 1..n_steps``."""

        def body(carry, _):
            """Do one step of the state and the tangent, and return ``g_H``."""
            s, tangent = carry
            tangent = jac(s) @ tangent
            s = step_fn(s)
            return (s, tangent), (
                jnp.linalg.norm(tangent[observed_index]) / obs_scale
            )

        _, gains = jax.lax.scan(body, (state, root), None, length=n_steps)
        return gains

    return jax.jit(jax.vmap(single))


def growth_exponent(gains: np.ndarray, window: int) -> np.ndarray:
    """Return the effective growth exponent of each state.

    The exponent is the least-squares slope of ``ln g_H`` against
    ``H = 1..window``. Thus it is the mean exponential growth rate of the
    amplification factor in the window.

    Parameters
    ----------
    gains : np.ndarray
        Amplification factors ``g_H`` (dimensionless). The shape is
        ``(n, k)`` for ``n`` states and ``k >= window`` horizons.
    window : int
        Number of horizons in the fit.

    Returns
    -------
    np.ndarray
        Slopes (per step), shape ``(n,)``.
    """
    horizons = np.arange(1, window + 1, dtype=float)
    centered = horizons - horizons.mean()
    # The floor 1e-300 keeps the logarithm finite if a gain is 0. It is not
    # counted.
    logs = np.log(np.maximum(gains[:, :window], 1e-300))
    return ((logs - logs.mean(axis=1, keepdims=True)) @ centered) / np.sum(
        centered**2
    )


def make_finite_growth(
    step_fn: StepFn,
    observed_index: int,
    obs_scale: float,
    unwhiten: np.ndarray,
    n_steps: int,
    n_dirs: int,
    rng: np.random.Generator,
) -> Callable[[jnp.ndarray, float], jnp.ndarray]:
    """Build the finite-size growth rate ``Lambda_fin`` from random kicks.

    ``make_amplification`` gives the growth of an infinitesimal (tangent)
    error. This function gives the growth of perturbations with a finite
    size ``eps``, along random directions in whitened coordinates.

    Parameters
    ----------
    step_fn : StepFn
        Flow map.
    observed_index : int
        Index of the observed coordinate.
    obs_scale : float
        Standard deviation ``sigma_x`` of the observation (observation units).
    unwhiten : np.ndarray
        ``C^{1/2}``, the square root of the state covariance ``C``.
    n_steps, n_dirs : int
        Length of the fit window (steps), and number of random unit
        directions.
    rng : np.random.Generator
        Source of the directions. The function takes ``n_dirs * m`` normal
        draws from it one time. The caller makes a new
        ``make_rng(seed, system, "finite-growth")`` for each call. Thus all
        perturbation sizes use the same directions (common random numbers),
        and each seed and system has different directions.

    Returns
    -------
    Callable[[jnp.ndarray, float], jnp.ndarray]
        A function from physical states ``(n, m)`` and a size ``eps``
        (whitened units) to slopes per step ``(n,)``. Each slope is the fit
        of ``0.5 ln(mean |dh|^2 / eps^2)`` against ``H``.
    """
    dim = unwhiten.shape[0]
    dirs = rng.standard_normal((n_dirs, dim))
    dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
    offsets = jnp.asarray(dirs @ unwhiten.T)

    def paths(states: jnp.ndarray) -> jnp.ndarray:
        """Return the raw observation paths of a batch of states."""

        def body(s, _):
            """Do one step, and return the raw observation."""
            nxt = step_fn(s)
            return nxt, nxt[observed_index]

        return jax.lax.scan(body, states, None, length=n_steps)[1]

    batched = jax.vmap(paths)

    @jax.jit
    def run(states: jnp.ndarray, eps: float) -> jnp.ndarray:
        """Return the finite-size growth rate of each state for one ``eps``."""
        base = batched(states)  # shape (n, n_steps)
        perturbed = jax.vmap(lambda s: batched(s[None, :] + eps * offsets))(
            states
        )
        diff = (perturbed - base[:, None, :]) / obs_scale
        log_growth = 0.5 * jnp.log(jnp.mean(diff**2, axis=1) / eps**2)
        horizons = jnp.arange(1, n_steps + 1, dtype=float)
        centered = horizons - horizons.mean()
        return (
            (log_growth - log_growth.mean(axis=1, keepdims=True))
            @ centered
            / jnp.sum(centered**2)
        )

    return run
