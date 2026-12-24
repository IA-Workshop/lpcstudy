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
from lpc.randomness import make_rng
from lpc.signal.context import SystemContext

ORACLE_COUNTERS: tuple[str, ...] = (
    "local_dim_zero_distance",
    "oracle_gain_floor",
    "oracle_nonfinite",
)
"""Columns of ``StateOracles.handled``. Each column counts states.

The counts go to the results, so that no bad value is handled silently."""


@dataclass
class StateOracles:
    """Hold the oracle values of the states of one split.

    The values do not depend on the noise level. ``n`` is the number of
    states.

    Attributes
    ----------
    nu : np.ndarray
        Noise-amplification factor ``nu(s)`` in whitened coordinates, shape
        ``(n,)`` (dimensionless).
    gains : np.ndarray
        Error amplification ``g_H(s)`` for ``H = 1..window``, shape
        ``(n, window)`` (dimensionless).
    growth : np.ndarray
        Effective growth exponent ``Lambda_bar``: the slope of ``ln g_H``,
        shape ``(n,)`` (per step).
    local_dim : np.ndarray
        Levina-Bickel local dimension of the latent state, shape ``(n,)``
        (dimensionless).
    handled : np.ndarray or None
        Flags of 0 or 1 for each state, shape ``(n, 3)``, int64, with the
        columns ``ORACLE_COUNTERS``. See ``oracle_handling``. A nonzero
        count means that an assumption or the code failed. None for an
        object made by hand.
    """

    nu: np.ndarray
    gains: np.ndarray
    growth: np.ndarray
    local_dim: np.ndarray
    handled: np.ndarray | None = None

    def subset(self, rows: np.ndarray) -> "StateOracles":
        """Return the oracle values of a subset of the states.

        Parameters
        ----------
        rows : np.ndarray
            Indices or a boolean mask of the states to keep.

        Returns
        -------
        StateOracles
            The values of the selected states.
        """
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
    ctx : SystemContext
        System context.
    split : str
        Split name.
    window : int
        Number of horizons for ``g_H`` and for the fit of the exponent: one
        Lyapunov time (steps).
    seed : int
        Master seed (``config.seed``). Each call draws the reference pool of
        the dimension estimate from a new ``make_rng(seed, system,
        "oracle-pool")``. Thus all splits of a system use one pool, and
        different systems or seeds use different pools.
    chunk : int, optional
        Number of states in one batch.

    Returns
    -------
    StateOracles
        Oracle values of the split.
    """
    # Import here: a local choice. systems imports no lpcstudy module, so
    # no circular import forces it.
    from lpc.systems.orbits import make_flow_step

    step_fn = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    nu_fn = make_observability(
        step_fn,
        ctx.spec.observed_index,
        ctx.obs_scale,
        ctx.whiten,
        ctx.delay,
        ctx.embed_dim,
    )
    amp_fn = make_amplification(
        step_fn,
        ctx.spec.observed_index,
        ctx.obs_scale,
        ctx.unwhiten,
        window,
    )
    times = ctx.split_indices[split]
    nu_parts, gain_parts = [], []
    for start in range(0, len(times), chunk):
        t_chunk = times[start : start + chunk]
        oldest = ctx.eval_states[t_chunk - ctx.history]
        nu_parts.append(np.asarray(nu_fn(jnp.asarray(oldest))))
        gain_parts.append(
            np.asarray(amp_fn(jnp.asarray(ctx.eval_states[t_chunk])))
        )
    gains = np.concatenate(gain_parts)
    nu = np.concatenate(nu_parts)
    rng = make_rng(seed, ctx.spec.name, "oracle-pool")
    pool = ctx.library_states[
        rng.choice(
            len(ctx.library_states),
            size=min(20_000, len(ctx.library_states)),
            replace=False,
        )
    ]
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


def oracle_handling(
    nu: np.ndarray,
    gains: np.ndarray,
    window: int,
    zero_distance: np.ndarray,
) -> np.ndarray:
    """Flag the bad oracle values of each state. Replace no value.

    The columns are those of ``ORACLE_COUNTERS``:

    * ``local_dim_zero_distance``: the input ``zero_distance``.
    * ``oracle_gain_floor``: a gain below the floor ``1e-300`` of
      ``growth_exponent`` in the first ``window`` columns. NaN does not
      count, because ``NaN < x`` is False.
    * ``oracle_nonfinite``: a value of ``nu`` or a gain that is not finite.
      It goes on as NaN into ``growth`` and the weights, where it is
      visible.

    Parameters
    ----------
    nu, gains : np.ndarray
        Oracle ``nu``, shape ``(n,)``, and gains, shape ``(n, window)``.
    window : int
        Growth window (steps).
    zero_distance : np.ndarray
        Boolean, shape ``(n,)``: the second output of
        ``local_dimension_counted``.

    Returns
    -------
    np.ndarray
        Flags, shape ``(n, 3)``, int64.
    """
    floor = (gains[:, :window] < 1e-300).any(axis=1)
    nonfinite = ~np.isfinite(nu) | ~np.isfinite(gains).all(axis=1)
    return np.column_stack([zero_distance, floor, nonfinite]).astype(np.int64)
