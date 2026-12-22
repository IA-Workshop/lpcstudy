"""Compute the oracle values of each state and the best blending weight.

The study design is docs/study/proposal_and_methods_v3.md (v3). The study
asks if four local predictability conditions decide how to blend two
forecasters. *CP* is the analog forecaster (context parroting). It copies
the future of the nearest past delay vector. *PLP* is the physics-based
forecaster (latent-state propagation). It estimates the hidden state, then
integrates the known equations. *Oracle* values use the true state, which a
deployed forecaster does not have. They are the reference answers.

* Oracle values of each state: the noise amplification ``nu``, the error
  amplification ``g_H`` and its growth exponent, and the local dimension of
  the attractor (``StateOracles``, ``state_oracles``).
* The best weight ``w*`` on CP at each state and horizon, the expected
  squared error of a weight, and the excess error of a weight over the best
  weight (``oracle_weight``, ``hybrid_mse``, ``excess_mse``).
* Forecast horizons: the first step at which the error exceeds a tolerance
  (``characteristic_horizon``, ``realized_horizon``).

``e_C`` and ``e_P`` are the CP and PLP forecast errors against the
noise-free truth. ``ensemble.py`` supplies their moments, and
``dynamics.py`` supplies the amplification factors. ``allocation.py``,
``pipeline.py`` and ``analysis.py`` use the results to score the allocation
rules and to test the hypotheses. Whitened states make all errors
dimensionless (v3, section 5).
"""

from __future__ import annotations

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np
from scipy.spatial import cKDTree

from .data import SystemContext, make_rng
from .dynamics import growth_exponent, make_amplification, make_observability
from .ensemble import EnsembleMoments, worker_count
from .vocabulary import TINY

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


def local_dimension_counted(
    reference: np.ndarray, queries: np.ndarray, n_neighbors: int = 20
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate the local dimension, and flag the floored distances.

    The estimate is the Levina-Bickel maximum-likelihood estimate of the
    dimension of the set of the reference points, seen from each query
    point. It uses the ratios of the distances to the ``k`` nearest
    neighbors. A distance below ``1e-300`` is set to ``1e-300`` before the
    logarithm. Such a distance comes from an exact copy of the query in the
    reference, which the contract excludes. The flag marks those states
    (counter ``local_dim_zero_distance``).

    Parameters
    ----------
    reference : np.ndarray
        Reference sample of whitened states, shape ``(N, m)``.
    queries : np.ndarray
        Whitened query states that are not in ``reference``, shape
        ``(n, m)``.
    n_neighbors : int, optional
        Number of neighbors ``k``.

    Returns
    -------
    dims : np.ndarray
        Local dimensions ``(k - 2) / S``, shape ``(n,)``, with ``S`` the sum
        of the log distance ratios (dimensionless).
    floored : np.ndarray
        Boolean, shape ``(n,)``. True if one or more of the ``k`` distances
        is below ``1e-300``.
    """
    dist, _ = cKDTree(reference).query(
        queries, k=n_neighbors, workers=worker_count()
    )
    floored = (dist < TINY).any(axis=1)
    dist = np.maximum(dist, TINY)
    logs = np.log(dist[:, -1:] / dist[:, :-1])
    return (n_neighbors - 2) / np.sum(logs, axis=1), floored


def inverse_dimension(
    local_dim: np.ndarray, n_neighbors: int = 20
) -> np.ndarray:
    """Return the Levina-Bickel inverse dimension ``S / (k - 1)`` of each state.

    This value is the independent reference of hypothesis H1a, "the analog
    seed shrinks with library size as nearest-neighbor theory predicts" (v3,
    section 2). ``S = sum_{j<k} ln(T_k / T_j)`` is the sum of the ``k - 1``
    log distance ratios of a state. If the neighbors are uniform on a flat
    set of dimension ``d``, then ``S d ~ Gamma(k - 1, 1)``. Thus
    ``E[S / (k - 1)] = 1 / d`` exactly (Levina and Bickel 2005, NIPS 17,
    section 3.1). The inverse of ``(k - 2) / S`` is too high by
    ``1 / (k - 2)``, 5.6 % at ``k = 20``. This function corrects for it, so
    that ``inverse_dimension(local_dimension_counted(r, q, k)[0], k)`` is
    ``S / (k - 1)``.

    Parameters
    ----------
    local_dim : np.ndarray
        First output of ``local_dimension_counted``, shape ``(n,)``. NaN
        stays NaN. Infinity (``S = 0``) gives 0. The caller excludes and
        counts such states.
    n_neighbors : int, optional
        The ``k`` of ``local_dim``, with the same default as
        ``local_dimension_counted``.

    Returns
    -------
    np.ndarray
        ``(k - 2) / ((k - 1) local_dim)``, shape ``(n,)`` (dimensionless).

    Raises
    ------
    ValueError
        If ``n_neighbors < 3``. At ``k = 2`` the estimate is always 0.
    """
    if n_neighbors < 3:
        raise ValueError(f"n_neighbors must be at least 3; got {n_neighbors}")
    return (n_neighbors - 2) / (
        (n_neighbors - 1) * np.asarray(local_dim, dtype=float)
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
    from .systems import make_flow_step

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
    floor = (gains[:, :window] < TINY).any(axis=1)
    nonfinite = ~np.isfinite(nu) | ~np.isfinite(gains).all(axis=1)
    return np.column_stack([zero_distance, floor, nonfinite]).astype(np.int64)


def oracle_weight(moments: EnsembleMoments, clip: bool = True) -> np.ndarray:
    """Return the weight on CP with the least mean squared error at each state.

    The weight ``w`` blends the errors as ``w e_C + (1 - w) e_P``. The best
    weight is ``u = E[e_P (e_P - e_C)] / E[(e_C - e_P)^2]``, clipped to
    [0, 1] (Theorem P1, proposal_and_methods_v3.md). ``E`` is the mean over
    the noise draws of a state. ``u`` is the exact minimizer of the mean of
    ``(w e_C + (1 - w) e_P)^2``. It is Proposition 3 of Mathematical
    Framework v2 with sample moments. Thus it includes the copied-noise
    term and the cross-covariance of the seeds. The curvature has a floor
    of ``1e-300`` before the division.

    Parameters
    ----------
    moments : EnsembleMoments
        Ensemble moments, shape ``(n, nH)`` for ``n`` states and ``nH``
        horizons.
    clip : bool, optional
        If True, clip to the admissible interval [0, 1].

    Returns
    -------
    np.ndarray
        Weights, shape ``(n, nH)`` (dimensionless).
    """
    curv = curvature(moments)
    raw = (moments.sq_plp - moments.cross) / np.maximum(curv, TINY)
    return np.clip(raw, 0.0, 1.0) if clip else raw


def curvature(moments: EnsembleMoments) -> np.ndarray:
    """Return the curvature ``kappa = E[(e_C - e_P)^2]`` of the error quadratic.

    The expected squared error is a quadratic function of the weight. The
    curvature is its second-order coefficient (Theorem P1, v3).

    Parameters
    ----------
    moments : EnsembleMoments
        Ensemble moments, shape ``(n, nH)``.

    Returns
    -------
    np.ndarray
        Curvature, shape ``(n, nH)`` (squared error units).
    """
    return moments.sq_cp + moments.sq_plp - 2.0 * moments.cross


def hybrid_mse(moments: EnsembleMoments, weight: np.ndarray) -> np.ndarray:
    """Return the expected squared error ``E[(w e_C + (1-w) e_P)^2]``.

    Parameters
    ----------
    moments : EnsembleMoments
        Ensemble moments, shape ``(n, nH)``.
    weight : np.ndarray
        Weights on CP that broadcast to ``(n, nH)`` (dimensionless).

    Returns
    -------
    np.ndarray
        Expected squared error against the noise-free truth, shape
        ``(n, nH)`` (squared error units).
    """
    w = np.broadcast_to(weight, moments.sq_cp.shape)
    return (
        w**2 * moments.sq_cp
        + (1 - w) ** 2 * moments.sq_plp
        + 2 * w * (1 - w) * moments.cross
    )


def excess_mse(moments: EnsembleMoments, weight: np.ndarray) -> np.ndarray:
    """Return the exact excess error ``V(w) - V(w*)`` of a weight.

    The excess error is the extra expected squared error of ``weight`` over
    the best admissible weight (Theorem P1(a), v3). With the curvature
    ``kappa`` and the unclipped minimizer ``u``, ``V(w) = kappa (w - u)^2 +
    V(u)``. The best weight is ``w* = clip(u, 0, 1)``, so ``V(w) - V(w*) =
    kappa [(w - u)^2 - (w* - u)^2]``. This is ``kappa (w - w*)^2`` only if
    ``u`` is in [0, 1]. Otherwise ``kappa (w - w*)^2`` is too small.

    The theorem needs ``kappa > 0`` (``kappa >= rho^2 / k``). This function
    does not filter a curvature that is not positive or not finite. The
    entries with ``kappa < 1e-300`` are counted as ``curvature_floor`` in
    ``handling`` (``pipeline.moment_counters``).

    Parameters
    ----------
    moments : EnsembleMoments
        Ensemble moments, shape ``(n, nH)``.
    weight : np.ndarray
        Weights, shape ``(n, nH)`` or ``(n, E, nH)`` for ``E`` draws. For
        three axes, the moments broadcast along axis 1 (dimensionless).

    Returns
    -------
    np.ndarray
        Excess squared error against the noise-free truth, with the shape
        of ``weight`` (squared error units).

    Raises
    ------
    ValueError
        If the shape of ``weight`` is not ``(n, nH)`` or ``(n, E, nH)``.
    """
    unclipped = oracle_weight(moments, clip=False)
    curv = curvature(moments)
    if weight.ndim == 2 and weight.shape == curv.shape:
        pass
    elif (
        weight.ndim == 3
        and weight.shape[0] == curv.shape[0]
        and weight.shape[2] == curv.shape[1]
    ):
        unclipped, curv = unclipped[:, None, :], curv[:, None, :]
    else:
        raise ValueError(
            f"weight shape {weight.shape} does not match moments "
            f"{curv.shape}: expected (n, nH) or (n, E, nH)"
        )
    optimum = np.clip(unclipped, 0.0, 1.0)
    # Evaluate the difference of squares from the same u that gives w*.
    # Rounding is monotone and |w - u| >= |w* - u|, so in IEEE arithmetic
    # the result is >= 0, and it is exactly 0.0 at w = w*. The factored
    # form (w - w*)(kappa (w + w*) - 2 b), with b = kappa u, can be
    # negative near w*. A
    # curvature that is not positive makes u infinite or NaN through the
    # floor 1e-300 of oracle_weight.
    return curv * ((weight - unclipped) ** 2 - (optimum - unclipped) ** 2)


def characteristic_horizon(
    mse: np.ndarray, horizons: np.ndarray, noise: float, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first horizon at which the RMS error exceeds ``theta``.

    The root-mean-square (RMS) error is against the noisy truth. Thus the
    function adds the verification noise in quadrature to the expected
    squared error. A state with an error that never exceeds ``theta`` is
    *censored*: its horizon is only known to be at least ``H_max``.

    Parameters
    ----------
    mse : np.ndarray
        Expected squared error against the noise-free truth, shape
        ``(n, nH)``, on the horizons ``1..H_max`` (squared units of
        ``sigma_x``).
    horizons : np.ndarray
        Horizons ``1..H_max`` (steps).
    noise : float
        Verification-noise level ``rho`` (fraction of ``sigma_x``).
    theta : float
        Tolerance (fraction of ``sigma_x``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Horizon in steps (``H_max`` if censored), and the event indicator.

    Raises
    ------
    ValueError
        If the horizons are not ``1..H_max``.
    """
    if not np.array_equal(horizons, np.arange(1, len(horizons) + 1)):
        raise ValueError("characteristic horizon needs horizons 1..H_max")
    exceed = np.sqrt(mse + noise**2) > theta
    event = exceed.any(axis=1)
    first = np.where(event, exceed.argmax(axis=1) + 1, len(horizons))
    return first, event


def realized_horizon(
    errors: np.ndarray, horizons: np.ndarray, theta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the first horizon at which a realized error exceeds ``theta``.

    A *realized* error is the actual forecast error against the noisy
    truth, not an expected error. A path with an error that never exceeds
    ``theta`` is censored.

    Parameters
    ----------
    errors : np.ndarray
        Realized errors against the noisy truth, shape ``(..., nH)``, on
        the horizons ``1..H_max`` (fractions of ``sigma_x``).
    horizons : np.ndarray
        Horizons ``1..H_max`` (steps). Only the length is used.
    theta : float
        Tolerance (fraction of ``sigma_x``).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        First-passage horizon in steps (``H_max`` if censored), and the
        event indicator.
    """
    exceed = np.abs(errors) > theta
    event = exceed.any(axis=-1)
    first = np.where(event, exceed.argmax(axis=-1) + 1, len(horizons))
    return first, event
