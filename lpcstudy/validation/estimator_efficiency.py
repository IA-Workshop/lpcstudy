"""Check that the state fit reaches the smallest error that theory allows."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from lpc.conditions.observability import delay_map_forward, make_observability
from lpc.randomness import make_rng
from lpc.signal.context import SystemContext
from lpc.systems.orbits import make_flow_step
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import bootstrap_statistic
from lpcstudy.records import Cell


# Research question 1 (RQ1, "mechanism", v3, section 2): do the four
# conditions predict the error of each forecaster with the forms of the
# theory?
def v7_efficiency(
    levels: np.ndarray,
    deltas: np.ndarray,
    nu: np.ndarray,
    config: StudyConfig,
    system: str,
) -> dict:
    """Check that the estimator reaches the Cramer-Rao scaling (check V7).

    The Cramer-Rao bound is the smallest error of an unbiased estimator of
    the state. Here, the estimation error ``delta`` must grow in proportion
    to the noise level ``rho``, with the factor ``nu`` of each state. V7 is
    a check of the validation gate (v3, section 6, E0), and it is decided as
    check V2 is. It has two parts, each on medians over the sweep states:

    * The median over states of the least-squares slope of ``ln delta_i``
      on ``ln rho`` is in [0.9, 1.1] (v3, section 6).
    * At each ``rho``, the median over states of ``delta_i / (rho nu_i)``
      is in [0.9, 1.1], with the oracle ``nu_i`` of each state (Methods v2,
      section M10).

    The intervals are only reported. They do not enter the two flags. A
    state with a non-finite or non-positive ``delta`` at a level, or a
    non-finite or non-positive ``nu_i``, is counted in ``n_nonfinite`` and
    kept. Its statistics are NaN, so the median is NaN and ``pass`` is
    False.

    Parameters
    ----------
    levels : np.ndarray
        Noise levels ``rho``, shape ``(L,)`` for ``L`` levels, as fractions
        of sigma_x. At least two distinct positive values.
    deltas : np.ndarray
        Root-mean-square whitened estimation error ``delta_i(rho)``, shape
        ``(n, L)`` for ``n`` states (dimensionless: the states are
        whitened).
    nu : np.ndarray
        Oracle ``nu_i`` of each state, shape ``(n,)``. It is noise-free, and
        the states are the same at each level (dimensionless).
    config : StudyConfig
        Study configuration: the bootstrap settings.
    system : str
        System name. The bootstrap generators are ``make_rng(config.seed,
        system, "bootstrap", "V7", "slope")`` and ``(..., "V7",
        f"efficiency-{rho:g}")``.

    Returns
    -------
    dict
        ``median_slope``, its reported interval ``ci``, ``threshold`` and
        ``slope_pass``. For each level: ``efficiency_median_by_noise``, its
        reported interval ``efficiency_ci_by_noise`` and
        ``efficiency_pass_by_noise``. Also ``n_states``, ``n_nonfinite``
        and ``n_dropped_resamples``: the NaN resamples that the intervals
        ``slope`` and ``efficiency[rho]`` dropped. ``pass`` is True if the
        slope and each level pass. The bands are closed.

    Raises
    ------
    ValueError
        If the shapes disagree or the levels are not at least two distinct
        positive values.
    """
    levels = np.asarray(levels, dtype=float)
    deltas = np.asarray(deltas, dtype=float)
    nu = np.asarray(nu, dtype=float)
    if (
        levels.ndim != 1
        or deltas.ndim != 2
        or deltas.shape[1] != len(levels)
        or nu.shape != (deltas.shape[0],)
    ):
        raise ValueError(
            f"V7 needs levels (L,), deltas (n, L), nu (n,); got "
            f"{levels.shape}, {deltas.shape}, {nu.shape}"
        )
    if len(np.unique(levels)) < 2 or not np.all(levels > 0):
        raise ValueError(
            f"V7 needs at least two distinct positive levels; got {levels}"
        )
    low, high = 0.9, 1.1
    bad = ~np.all(np.isfinite(deltas) & (deltas > 0), axis=1) | ~(
        np.isfinite(nu) & (nu > 0)
    )
    n_bad = int(bad.sum())
    safe_deltas = np.where(
        bad[:, None], np.nan, deltas
    )  # counted in n_nonfinite, fails pass
    safe_nu = np.where(bad, np.nan, nu)
    log_delta = np.log(safe_deltas)
    centered = np.log(levels) - np.log(levels).mean()
    slopes = (
        (log_delta - log_delta.mean(axis=1, keepdims=True))
        @ centered
        / np.sum(centered**2)
    )
    efficiency = safe_deltas / (levels[None, :] * safe_nu[:, None])
    nan_ci = (
        float("nan"),
        float("nan"),
    )  # no bootstrap on NaN statistics (all-NaN quantile)
    dropped_slope = (
        0  # no bootstrap runs when a state is bad, so nothing is dropped
    )
    if n_bad:
        est, lo, hi = float(np.median(slopes)), *nan_ci
    else:
        est, lo, hi, dropped_slope = bootstrap_statistic(
            config,
            lambda idx: float(np.median(slopes[idx])),
            len(slopes),
            make_rng(config.seed, system, "bootstrap", "V7", "slope"),
        )
    out_eff, out_ci, out_pass, out_dropped = {}, {}, {}, {}
    for i, rho in enumerate(levels):
        key = f"{rho:g}"
        out_eff[key] = float(np.median(efficiency[:, i]))
        out_dropped[key] = 0
        if n_bad:
            out_ci[key] = list(nan_ci)
        else:
            _, boot_lo, boot_hi, dropped = bootstrap_statistic(
                config,
                lambda idx: float(np.median(efficiency[idx, i])),
                len(efficiency),
                make_rng(
                    config.seed,
                    system,
                    "bootstrap",
                    "V7",
                    f"efficiency-{rho:g}",
                ),
            )
            out_ci[key], out_dropped[key] = [boot_lo, boot_hi], int(dropped)
        out_pass[key] = bool(low <= out_eff[key] <= high)
    slope_pass = bool(low <= est <= high)
    return {
        "median_slope": est,
        "ci": [lo, hi],
        "threshold": [low, high],
        "slope_pass": slope_pass,
        "efficiency_median_by_noise": out_eff,
        "efficiency_ci_by_noise": out_ci,
        "efficiency_pass_by_noise": out_pass,
        "n_states": int(len(nu)),
        "n_nonfinite": n_bad,
        "n_dropped_resamples": {
            "slope": int(dropped_slope),
            "efficiency": out_dropped,
        },
        "pass": bool(slope_pass and all(out_pass.values()) and n_bad == 0),
    }


def v7_noise_scaling(
    noise_cells: dict[float, Cell], config: StudyConfig
) -> dict:
    """Run check V7 on the cells of the noise sweep.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        Cells of the noise sweep, keyed by noise level (fraction of sigma_x).
        The cells hold the same test-sweep states at each level.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        The result of :func:`v7_efficiency`, with the levels in ascending
        order.
    """
    levels = sorted(noise_cells)
    deltas = np.column_stack(
        [noise_cells[r].splits["test"].moments.est_seed for r in levels]
    )
    nu = noise_cells[levels[0]].oracles["test"].nu
    return v7_efficiency(
        np.array(levels), deltas, nu, config, noise_cells[levels[0]].system
    )


def check_cramer_rao(
    ctx: SystemContext,
    noise: float = 1e-4,
    n_states: int = 5,
    n_draws: int = 200,
    seed: int = 0,
) -> dict[str, float]:
    """Make sure that least squares attains ``rho^2 nu^2`` at small noise (V2).

    The estimate uses the forward parametrization: it fits the oldest
    window state, then the flow maps it to ``s_t``. No backward integration
    occurs. Each fit starts at the true window-start state and does three
    Gauss-Newton steps. The error is in whitened coordinates.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    noise : float, optional
        Small noise level ``rho`` (fraction of ``sigma_x``).
    n_states : int, optional
        Number of test states to check.
    n_draws : int, optional
        Number of Monte Carlo draws for each state.
    seed : int, optional
        Seed of the noise draws.

    Returns
    -------
    dict[str, float]
        Median, minimum and maximum over the states of
        ``E||W (s_hat - s)||^2 / (rho^2 nu^2)``, with ``W`` the whitening
        matrix (dimensionless).

    Notes
    -----
    The default seed is the fixed literal 0 on purpose. V2 is a
    verification fixture: a deterministic comparison with the Cramer-Rao
    bound, which must not move with the study seed. Thus it stays outside
    the ``make_rng`` convention.
    """
    step = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    fwd = delay_map_forward(
        step,
        ctx.spec.observed_index,
        ctx.obs_mean,
        ctx.obs_scale,
        ctx.delay,
        ctx.embed_dim,
    )
    jac = jax.jit(jax.jacfwd(fwd))
    fwd_j = jax.jit(fwd)
    advance = jax.jit(
        lambda s: jax.lax.fori_loop(0, ctx.history, lambda _, x: step(x), s)
    )
    nu_fn = make_observability(
        step,
        ctx.spec.observed_index,
        ctx.obs_scale,
        ctx.whiten,
        ctx.delay,
        ctx.embed_dim,
    )
    rng = np.random.default_rng(seed)
    ratios = []
    for t in ctx.split_indices["test"][:n_states]:
        s_old = ctx.eval_states[t - ctx.history]
        s_t = ctx.eval_states[t]
        clean = np.asarray(fwd_j(jnp.asarray(s_old)))
        nu = float(nu_fn(jnp.asarray(s_old[None, :]))[0])
        errs = []
        for _ in range(n_draws):
            target = clean + noise * rng.standard_normal(len(clean))
            est = s_old.copy()
            for _ in range(3):
                a_mat = np.asarray(jac(jnp.asarray(est)))
                resid = target - np.asarray(fwd_j(jnp.asarray(est)))
                est = est + np.linalg.lstsq(a_mat, resid, rcond=None)[0]
            s_hat = np.asarray(advance(jnp.asarray(est)))
            errs.append(np.sum((ctx.whiten @ (s_hat - s_t)) ** 2))
        ratios.append(np.mean(errs) / (noise * nu) ** 2)
    return {
        "crlb_ratio_median": float(np.median(ratios)),
        "crlb_ratio_min": float(np.min(ratios)),
        "crlb_ratio_max": float(np.max(ratios)),
    }
