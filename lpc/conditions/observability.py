"""Compute observability: how well the recent signal fixes the hidden state.

The observability factor ``nu`` is the error of the estimated state for one unit
of observation noise. A large value means that different states give almost the
same signal.
"""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import StepFn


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
        entry is first, as in ``delay_vectors.delay_vectors``.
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
