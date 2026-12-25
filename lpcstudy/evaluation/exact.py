"""Compute the exact conditions of a state, from the true state.

A forecaster in use does not know the true state. These values are the reference
answers for the estimated conditions in ``lpc.blend.profile``.
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from lpc.conditions.instability import growth_exponent, make_amplification
from lpc.conditions.local_dimension import local_dimension_counted
from lpc.conditions.observability import make_observability
from lpc.floors import TINY
from lpc.randomness import make_rng
from lpc.systems.orbits import make_flow_step
from lpcstudy.data.context import SystemContext

ORACLE_COUNTERS: tuple[str, ...] = (
    "local_dim_zero_distance",
    "oracle_gain_floor",
    "oracle_nonfinite",
)
"""Columns of ``StateOracles.handled``. Each column counts states.

The counts go to the results, so that no bad value is handled silently."""


@dataclass
class StateOracles:
    """Hold the oracle values of the ``n`` states of one split.

    The values do not depend on the noise level. ``subset`` keeps a part of
    the states.
    """

    nu: np.ndarray
    """Noise amplification ``nu(s)`` in whitened coordinates, ``(n,)``."""

    gains: np.ndarray
    """Error amplification ``g_H(s)`` for ``H = 1..window``, ``(n, window)``."""

    growth: np.ndarray
    """Growth exponent ``Lambda_bar``: the slope of ``ln g_H`` (per step)."""

    local_dim: np.ndarray
    """Levina-Bickel local dimension of the latent state, ``(n,)``."""

    handled: np.ndarray | None = None
    """Flags of ``oracle_handling``, ``(n, 3)``, int64.

    A nonzero count means that an assumption or the code failed. None for an
    object made by hand."""

    def subset(self, rows: np.ndarray) -> "StateOracles":
        """Return the values of the states ``rows`` (indices or a mask)."""
        return StateOracles(
            self.nu[rows],
            self.gains[rows],
            self.growth[rows],
            self.local_dim[rows],
            None if self.handled is None else self.handled[rows],
        )


def state_oracles(
    ctx: SystemContext,
    split: str,
    window: int,
    seed: int,
    chunk: int = 2000,
) -> StateOracles:
    """Compute ``nu``, ``g_H`` and ``Lambda_bar`` along the true trajectory.

    Parameters
    ----------
    ctx, split : SystemContext, str
        The system, and the name of the split that gives the states.
    window : int
        Number of horizons for ``g_H`` and for the fit of the exponent: one
        Lyapunov time (steps).
    seed : int
        Master seed (``config.seed``). All splits of a system use one
        reference pool for the dimension estimate. Different systems or seeds
        use different pools.
    chunk : int, optional
        Number of states in one batch.
    """
    times = ctx.split_indices[split]
    nu, gains = _noise_and_gains(ctx, times, window, chunk=chunk)
    pool = _reference_pool(ctx, make_rng(seed, ctx.spec.name, "oracle-pool"))
    dims, zero_distance = local_dimension_counted(
        ctx.whiten_states(pool), ctx.whiten_states(ctx.eval_states[times])
    )
    return StateOracles(
        nu=nu,
        gains=gains,
        growth=growth_exponent(gains, window),
        local_dim=dims,
        handled=oracle_handling(nu, gains, window, zero_distance),
    )


def _noise_and_gains(
    ctx: SystemContext, times: np.ndarray, window: int, *, chunk: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``nu`` and the gains ``g_1..g_window`` of the states at ``times``.

    ``nu`` comes from the state at the start of the delay window.
    """
    index, scale = ctx.spec.observed_index, ctx.obs_scale
    step_fn = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    nu_fn = make_observability(
        step_fn, index, scale, ctx.whiten, ctx.delay, ctx.embed_dim
    )
    gain_fn = make_amplification(step_fn, index, scale, ctx.unwhiten, window)
    nu_parts, gain_parts = [], []
    for start in range(0, len(times), chunk):
        batch = times[start : start + chunk]
        oldest = jnp.asarray(ctx.eval_states[batch - ctx.history])
        newest = jnp.asarray(ctx.eval_states[batch])
        nu_parts.append(np.asarray(nu_fn(oldest)))
        gain_parts.append(np.asarray(gain_fn(newest)))
    return np.concatenate(nu_parts), np.concatenate(gain_parts)


def _reference_pool(ctx: SystemContext, rng: np.random.Generator) -> np.ndarray:
    """Draw at most 20 000 library states for the dimension estimate."""
    count = len(ctx.library_states)
    return ctx.library_states[
        rng.choice(count, size=min(20_000, count), replace=False)
    ]


def oracle_handling(
    nu: np.ndarray,
    gains: np.ndarray,
    window: int,
    zero_distance: np.ndarray,
) -> np.ndarray:
    """Flag the bad oracle values of each state. Replace no value.

    ``nu`` has the shape ``(n,)`` and ``gains`` ``(n, window)``. The result
    is int64, ``(n, 3)``, with the columns ``ORACLE_COUNTERS``:

    * ``local_dim_zero_distance``: the input ``zero_distance``, the second
      output of ``local_dimension_counted``.
    * ``oracle_gain_floor``: a gain below the floor ``1e-300`` of
      ``growth_exponent`` in the first ``window`` columns. NaN does not
      count, because ``NaN < x`` is False.
    * ``oracle_nonfinite``: a value of ``nu`` or a gain that is not finite.
      It goes on as NaN into ``growth`` and the weights, where it is
      visible.
    """
    floor = (gains[:, :window] < TINY).any(axis=1)
    nonfinite = ~np.isfinite(nu) | ~np.isfinite(gains).all(axis=1)
    return np.column_stack([zero_distance, floor, nonfinite]).astype(np.int64)
