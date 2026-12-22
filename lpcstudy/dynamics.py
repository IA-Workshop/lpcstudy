"""Build batched functions that propagate many states at once.

The physics-based forecaster (PLP) estimates the hidden state, then
integrates the known equations. PLP and the local predictability conditions
must move many states forward in time together, and they must know how
small errors grow. This module builds these batched functions from a *flow
map*: the function that moves a state forward by one observation interval
(see ``systems.make_flow_step``).

* ``make_observation_paths``: the forecast path of the observed coordinate.
* ``make_amplification``: the *amplification factor* ``g_H``, which is the
  factor by which a small initial error grows after ``H`` steps.
  ``growth_exponent`` gives its mean growth rate.
* ``make_finite_growth``: the growth rate of random perturbations with a
  finite size.
* ``make_observability``: the *observability factor* ``nu``, which is the
  factor by which a state estimate magnifies the observation noise.
  ``delay_map_forward`` gives the delay map that ``nu`` is about.

The callers are ``ensemble``, ``oracle``, ``estimation``, ``validation`` and
``experiments``.

Conventions: the functions take latent states in *physical* coordinates,
unless a docstring says otherwise. The amplification and observability
factors use *whitened* latent coordinates (scaled so that the state has unit
covariance) and *normalized* observation units (``x / sigma_x``). Thus they
are dimensionless, and they are comparable between systems. Time is in
steps (30 steps = 1 Lyapunov time).
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from .vocabulary import TINY

# Type of a flow map: a state (m,) to the state one step later (m,).
StepFn = Callable[[jnp.ndarray], jnp.ndarray]


def make_observation_paths(
    step_fn: StepFn,
    observed_index: int,
    obs_mean: float,
    obs_scale: float,
    n_steps: int,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build a batched function that gives the normalized forecast observations.

    Parameters
    ----------
    step_fn : StepFn
        Flow map over one observation interval (the forecast model).
    observed_index : int
        Index of the observed coordinate.
    obs_mean, obs_scale : float
        Mean and scale that normalize the observation (observation units).
    n_steps : int
        Number of steps to propagate (``H = 1..n_steps``).

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        A function from states ``(n, m)`` to observations ``(n, n_steps)``,
        for ``n`` states of dimension ``m``. Entry ``H-1`` is
        ``h(Phi^H(s))``, where ``h`` is the normalized observation and
        ``Phi^H`` is ``H`` steps of the flow map. A non-finite value (an
        orbit that leaves the attractor) becomes ``+inf``. The caller
        handles it.
    """

    def single(state: jnp.ndarray) -> jnp.ndarray:
        """Return the normalized observation path of one state."""

        def body(s, _):
            """Do one step, and return the normalized observation."""
            nxt = step_fn(s)
            return nxt, (nxt[observed_index] - obs_mean) / obs_scale

        _, path = jax.lax.scan(body, state, None, length=n_steps)
        return jnp.where(jnp.isfinite(path), path, jnp.inf)

    return jax.jit(jax.vmap(single))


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
    logs = np.log(np.maximum(gains[:, :window], TINY))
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


def make_observability(
    step_fn: StepFn,
    observed_index: int,
    obs_scale: float,
    whiten: np.ndarray,
    delay: int,
    embed_dim: int,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build the observability factor ``nu(s)`` of the delay map.

    The factor ``nu`` is how much a state estimate from a delay vector
    magnifies the observation noise. The function uses only forward steps.
    Let ``s_old = s_{t-(D-1) tau}`` and ``Q = D Phi^{(D-1) tau}(s_old)``.
    Row ``k`` of ``A = d X_t / d s_old`` is
    ``grad h D Phi^{(D-1-k) tau}(s_old) / sigma_x``. The Jacobian of the
    delay map at ``s_t`` is ``J_G = A Q^{-1}``, so
    ``(J_G^T J_G)^{-1} = Q (A^T A)^{-1} Q^T``. In whitened coordinates,
    ``nu^2 = tr[C^{-1/2} Q (A^T A)^{-1} Q^T C^{-1/2}]``. Thus no backward
    integration and no inverse of ``Q`` is necessary.

    Parameters
    ----------
    step_fn : StepFn
        Flow map.
    observed_index : int
        Index of the observed coordinate.
    obs_scale : float
        Standard deviation ``sigma_x`` of the observation (observation units).
    whiten : np.ndarray
        ``C^{-1/2}``, the inverse square root of the state covariance ``C``.
    delay, embed_dim : int
        Delay ``tau`` (steps) and embedding dimension ``D``.

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        A function from the *oldest* window states ``s_old`` ``(n, m)`` to
        ``nu`` ``(n,)`` (dimensionless).
    """
    jac = jax.jacfwd(step_fn)
    span = (embed_dim - 1) * delay
    w_mat = jnp.asarray(whiten)

    def single(state: jnp.ndarray) -> jnp.ndarray:
        """Return ``nu`` of one oldest window state."""
        dim = state.shape[0]

        def body(carry, _):
            """Do one step, and return the observed row of the tangent."""
            s, tangent = carry
            tangent = jac(s) @ tangent
            return (step_fn(s), tangent), tangent[observed_index]

        (_, q_mat), rows = jax.lax.scan(
            body, (state, jnp.eye(dim)), None, length=span
        )
        rows = jnp.concatenate(
            [jnp.eye(dim)[observed_index][None, :], rows], axis=0
        )
        # Row j is grad h D Phi^j(s_old). Entry k of X_t uses
        # j = (D-1-k) tau.
        a_mat = (
            rows[(embed_dim - 1 - jnp.arange(embed_dim)) * delay] / obs_scale
        )
        info_inv = jnp.linalg.inv(a_mat.T @ a_mat)
        cov = w_mat @ q_mat @ info_inv @ q_mat.T @ w_mat.T
        return jnp.sqrt(jnp.trace(cov))

    return jax.jit(jax.vmap(single))


def delay_map_forward(
    step_fn: StepFn,
    observed_index: int,
    obs_mean: float,
    obs_scale: float,
    delay: int,
    embed_dim: int,
) -> Callable[[jnp.ndarray], jnp.ndarray]:
    """Build the delay vector as a function of the oldest window state.

    A *delay vector* holds the observation at the current time and at
    ``D - 1`` earlier times, ``delay`` steps apart. Forward steps from the
    oldest state of the window give each entry. The Gauss-Newton estimator
    and the validation checks use this map.

    Parameters
    ----------
    step_fn : StepFn
        Flow map.
    observed_index : int
        Index of the observed coordinate.
    obs_mean, obs_scale : float
        Mean and scale that normalize the observation (observation units).
    delay, embed_dim : int
        Delay ``tau`` (steps) and embedding dimension ``D``.

    Returns
    -------
    Callable[[jnp.ndarray], jnp.ndarray]
        The map ``s_old -> X_t`` for one state (not batched). The newest
        entry is first, as in ``embedding.delay_vectors``.
    """
    span = (embed_dim - 1) * delay

    def single(state: jnp.ndarray) -> jnp.ndarray:
        """Return the delay vector ``X_t`` of one oldest window state."""

        def body(s, _):
            """Do one step, and return the raw observation."""
            nxt = step_fn(s)
            return nxt, nxt[observed_index]

        _, path = jax.lax.scan(body, state, None, length=span)
        path = jnp.concatenate([state[observed_index][None], path])
        values = (path - obs_mean) / obs_scale
        return values[(embed_dim - 1 - jnp.arange(embed_dim)) * delay]

    return single
