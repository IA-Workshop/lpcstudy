"""Run the validation gate: checks that the code works before results count.

The study design is docs/study/proposal_and_methods_v3.md (v3). Before
the study tests a hypothesis, it checks its own machinery (v3, section 6).
Checks V1 to V6 run before the experiments, and V7 runs after experiment
E1 (the noise sweep):

* V1 compares the Jacobians from automatic differentiation with finite
  differences.
* V2 checks that the state estimator reaches the Cramer-Rao floor at
  small noise. This floor is the smallest error that an unbiased
  estimator can reach.
* V3 reports the *valid-prediction time* of the analog forecaster (CP): the
  time that its forecast stays within the tolerance. It is a reference
  against published values.
* V5 checks the Kaplan-Meier survival estimator on data with a known
  answer.
* V6 checks the fourth-order Runge-Kutta (RK4) flow map: it halves the
  step.

Other modules compute V4, the draw-count convergence check, and V7, the
estimator efficiency (``analysis.py``). ``gate_status`` turns the numbers
into pass or fail flags.

The module also verifies Theorem P2(c) of v3, section 3
(``check_p2_bound``). The theorem bounds how much observation noise moves
the retrieved analog. This verification is for reports only. It is not a
hypothesis test and not part of the gate.

``experiments.py`` calls these checks. They use ``dynamics.py`` (delay map,
amplification, observability), ``ensemble.py`` (forecasts and the analog
library), ``statistics.py`` (Kaplan-Meier) and ``systems.py`` (flow maps).
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from scipy import special

from .criteria import V1_REL_ERR, V2_BAND, V5_MAX_DEV, V6_MAX_DEV
from .data import SystemContext
from .dynamics import delay_map_forward, make_amplification, make_observability
from .ensemble import (
    AnalogLibrary,
    ForecastSetup,
    retrieval_spread,
    worker_count,
)
from .oracle import realized_horizon
from .statistics import kaplan_meier
from .systems import make_flow_step, simulate_trajectory


def check_jacobians(
    ctx: SystemContext, n_states: int = 10, horizon: int = 30
) -> dict[str, float]:
    """Compare the automatic Jacobians with central finite differences (V1).

    A central finite difference estimates a derivative as
    ``(f(s + h) - f(s - h)) / (2h)``. It is slow, but independent of the
    automatic differentiation, so agreement is good evidence that the
    Jacobians are correct. The check uses the first ``n_states`` test
    states.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    n_states : int, optional
        Number of states to check.
    horizon : int, optional
        Horizon of ``Gamma_H`` and of the gain ``g_H`` (steps).

    Returns
    -------
    dict[str, float]
        Largest relative errors of the delay-map Jacobian ``A`` (largest
        absolute entry error over the largest absolute entry) and of
        ``g_H`` (dimensionless).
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
    times = ctx.split_indices["test"][:n_states]
    olds = ctx.eval_states[times - ctx.history]
    scale = np.sqrt(np.diag(ctx.unwhiten @ ctx.unwhiten.T))
    worst_a = 0.0
    for s_old in olds:
        auto = np.asarray(jax.jacfwd(fwd)(jnp.asarray(s_old)))
        fd = np.zeros_like(auto)
        for j in range(len(s_old)):
            h = 1e-6 * scale[j]
            e = np.zeros_like(s_old)
            e[j] = h
            fd[:, j] = (
                np.asarray(fwd(jnp.asarray(s_old + e)))
                - np.asarray(fwd(jnp.asarray(s_old - e)))
            ) / (2 * h)
        worst_a = max(
            worst_a, float(np.max(np.abs(auto - fd)) / np.max(np.abs(auto)))
        )

    amp = make_amplification(
        step, ctx.spec.observed_index, ctx.obs_scale, ctx.unwhiten, horizon
    )
    states = ctx.eval_states[times]
    gains = np.asarray(amp(jnp.asarray(states)))[:, -1]

    def obs_after(s: np.ndarray) -> float:
        """Return the observable after ``horizon`` steps (units of sigma_x)."""
        traj = simulate_trajectory(step, jnp.asarray(s), horizon + 1)
        return float(traj[-1, ctx.spec.observed_index]) / ctx.obs_scale

    worst_g = 0.0
    for state, gain in zip(states, gains):
        row = np.zeros(len(state))
        for j in range(len(state)):
            direction = ctx.unwhiten[:, j]
            h = 1e-6
            row[j] = (
                obs_after(state + h * direction)
                - obs_after(state - h * direction)
            ) / (2 * h)
        worst_g = max(worst_g, abs(np.linalg.norm(row) - gain) / gain)
    return {"delay_jacobian_rel_err": worst_a, "gain_rel_err": worst_g}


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


def check_kaplan_meier(
    seed: int = 0, n_samples: int = 20_000, horizon_max: int = 60
) -> dict[str, float]:
    """Compare Kaplan-Meier with the exact survival of geometric times (V5).

    The event times are geometric, with a constant *hazard* of 0.05: the
    chance of failure in each step. Uniform random times in
    ``1..horizon_max`` censor them, and so does the horizon
    ``horizon_max``. The exact survival curve is ``(1 - hazard)^t``, so the
    check compares the estimator with a known answer.

    Parameters
    ----------
    seed : int, optional
        Seed of the draws.
    n_samples : int, optional
        Sample size.
    horizon_max : int, optional
        Administrative censoring horizon (steps).

    Returns
    -------
    dict[str, float]
        Largest absolute deviation from the true survival function
        (dimensionless).

    Notes
    -----
    The default seed is the fixed literal 0 on purpose. V5 is a
    verification fixture, and its comparison with the exact survival must
    not move with the study seed. Thus it stays outside the ``make_rng``
    convention.
    """
    rng = np.random.default_rng(seed)
    hazard = 0.05
    event_times = rng.geometric(hazard, n_samples)
    censor_times = rng.integers(1, horizon_max + 1, n_samples)
    durations = np.minimum(np.minimum(event_times, censor_times), horizon_max)
    events = (event_times <= censor_times) & (event_times <= horizon_max)
    curve = kaplan_meier(durations, events, horizon_max)
    truth = (1 - hazard) ** curve.times
    return {"km_max_abs_dev": float(np.max(np.abs(curve.survival - truth)))}


def check_integrator(
    ctx: SystemContext, n_states: int = 20, horizon: int = 30
) -> dict[str, float]:
    """Check the RK4 flow map with a halved step over one Lyapunov time (V6).

    The check runs the flow map with the normal largest step and with half
    of it. For a fourth-order method, the two results agree closely if the
    step is small enough. The default horizon of 30 steps is one Lyapunov
    time.

    Parameters
    ----------
    ctx : SystemContext
        System context.
    n_states : int, optional
        Number of test states to check.
    horizon : int, optional
        Number of steps to integrate.

    Returns
    -------
    dict[str, float]
        Largest difference of the observable (units of ``sigma_x``).
    """
    # Import here: only this check uses ``replace``.
    from dataclasses import replace

    coarse = make_flow_step(ctx.spec, ctx.spec.params, ctx.interval)
    fine = make_flow_step(
        replace(ctx.spec, max_dt=ctx.spec.max_dt / 2),
        ctx.spec.params,
        ctx.interval,
    )
    worst = 0.0
    for t in ctx.split_indices["test"][:n_states]:
        a = simulate_trajectory(
            coarse, jnp.asarray(ctx.eval_states[t]), horizon + 1
        )
        b = simulate_trajectory(
            fine, jnp.asarray(ctx.eval_states[t]), horizon + 1
        )
        worst = max(
            worst,
            float(
                np.max(
                    np.abs(
                        a[:, ctx.spec.observed_index]
                        - b[:, ctx.spec.observed_index]
                    )
                )
            ),
        )
    return {"integrator_max_dev_sigma": worst / ctx.obs_scale}


def check_cp_horizon(
    setup: ForecastSetup,
    library: AnalogLibrary,
    unit_noise: np.ndarray,
    verify_unit: np.ndarray,
    horizon_max: int,
    theta: float,
    steps_per_lyapunov: int,
    reference_horizon: int | None = None,
) -> dict:
    """Report the valid-prediction time of CP, as a reference (V3).

    The valid-prediction time is the time that the forecast stays within
    the tolerance ``theta``, measured against the noisy verifying
    observation. It is a reference against Zhang and Gilpin (2026, v3
    references). The study reports it and does not gate it.

    Parameters
    ----------
    setup : ForecastSetup
        Forecasters at the core noise level.
    library : AnalogLibrary
        Core library.
    unit_noise : np.ndarray
        Standard-normal query noise, shape ``(n, 1, D)`` for ``n`` states
        and ``D`` delay coordinates.
    verify_unit : np.ndarray
        Standard-normal verification noise, shape ``(n, 1, H_max)``.
    horizon_max : int
        Largest horizon ``H_max`` (steps).
    theta : float
        Tolerance (units of ``sigma_x``).
    steps_per_lyapunov : int
        Number of steps in one Lyapunov time.
    reference_horizon : int, optional
        ``H_ref`` (steps), for the ``H_ref`` columns of the handling counts.

    Returns
    -------
    dict
        * ``cp_median_vpt_lyapunov``: the Kaplan-Meier median CP horizon,
          in Lyapunov times.
        * ``handling``: the counts of the forecasts (column sums of
          ``handled``, ``clip_entries``, sizes, the noise level, ``D - m``
          and the Levenberg-Marquardt arrays of the estimates). The caller
          records and removes it, so the validation result gets no new
          leaf. Only the CP clip can change this check. PLP is computed but
          not used, so the PLP counters of the record have no effect.
    """
    # Import here: only this check uses these names.
    from .ensemble import DRAW_COLUMN, DRAW_COUNTERS, forecast_draws

    horizons = np.arange(1, horizon_max + 1)
    rows = np.arange(len(unit_noise))
    batch = forecast_draws(
        setup, library, "test", rows, unit_noise, horizons, reference_horizon
    )
    err = batch.cp_err[:, 0] - setup.noise * verify_unit[:, 0]
    dur, ev = realized_horizon(err, horizons, theta)
    return {
        "cp_median_vpt_lyapunov": kaplan_meier(dur, ev, horizon_max).median()
        / steps_per_lyapunov,
        "handling": {
            "handled": {
                name: int(batch.handled[:, DRAW_COLUMN[name]].sum())
                for name in DRAW_COUNTERS
            },
            "clip_entries": dict(batch.clip_entries),
            "n_states": len(rows),
            "n_draws": unit_noise.shape[1],
            "n_horizons": len(horizons),
            "noise": setup.noise,
            "dof": setup.ctx.embed_dim - setup.ctx.spec.dim,
            "lm": (batch.lm_residual, batch.lm_accepted, batch.lm_late),
        },
    }


def gate_status(validation: dict, v7: dict) -> dict[str, bool]:
    """Return the pass flags of the validation gate.

    The gate covers V1, V2, V4, V5, V6 and V7. V3 is only reported. V7, the
    estimator efficiency (:func:`lpcstudy.analysis.v7_efficiency`), needs
    the noise sweep of E1, so the gate is final only after E1. The limits
    are those of v3, section 6:

    * V1: both relative errors below 1e-4.
    * V2: the median ratio in [0.8, 1.2].
    * V5: the largest deviation below 0.01.
    * V6: the largest difference below 1e-3 sigma_x.

    Parameters
    ----------
    validation : dict
        Validation results of one system (V1 to V6).
    v7 : dict
        The V7 result of the same system. Its ``"pass"`` flag is the V7
        flag.

    Returns
    -------
    dict[str, bool]
        One flag for each check, and the overall ``"gate_pass"``: True if
        and only if V1, V2, V4, V5, V6 and V7 all pass.
    """
    flags = {
        "V1": validation["delay_jacobian_rel_err"] < V1_REL_ERR
        and validation["gain_rel_err"] < V1_REL_ERR,
        "V2": V2_BAND[0] <= validation["crlb_ratio_median"] <= V2_BAND[1],
        "V4": bool(validation["convergence"]["pass"]),
        "V5": validation["km_max_abs_dev"] < V5_MAX_DEV,
        "V6": validation["integrator_max_dev_sigma"] < V6_MAX_DEV,
        "V7": bool(v7["pass"]),
    }
    flags["gate_pass"] = all(flags.values())
    return {k: bool(v) for k, v in flags.items()}


# Verification of Theorem P2(c): the noise sensitivity N against the bound,
# state by state. It is not a hypothesis test and not part of the gate. It
# is for reports only: a violation is a defect, never a mark.
P2C_KAPPA: float = 1e-13
"""Relative slack on the distance relations of the k-d tree (dimensionless).

It is about 450 unit round-offs. It is 22 times the first-order bound
``20 u (r2 + ||eta||)`` on the round-off of a computed ``Delta``.
"""

UNIT_ROUNDOFF: float = 2.0**-53
"""Unit round-off ``u`` of IEEE float64, for the bound ``tau_N``."""

# Text of the "kind" field of the P2(c) block.
P2C_KIND: str = (
    "verification check (NVVUQ.14, v3 Theorem P2(c)); not a hypothesis test; "
    "no verdict; not in the validation gate"
)

# Text of the "form" field of the P2(c) block: the inequality chain that the
# check tests.
P2C_FORM: str = (
    "N_M^2 <= A_M <= B_M on the same M draws (the empirical law of the draws "
    "is a law of eta, so P2(c) holds for it exactly); the population form "
    "B_inf and z_B are report-only"
)


def chi_tail_moment(
    order: int | float, threshold: float | np.ndarray, dim: int
) -> float | np.ndarray:
    """Return ``E[chi_D^j 1{chi_D >= t}]`` in closed form.

    ``chi_D`` is the length of a standard normal vector in ``D``
    dimensions. The substitution ``s = c^2 / 2`` in the chi density gives
    ``2^(j/2) Gamma((D+j)/2) / Gamma(D/2) * Q((D+j)/2, t^2/2)``. ``Q`` is
    the regularized upper incomplete gamma function.

    Parameters
    ----------
    order : int or float
        Moment order ``j``.
    threshold : float or np.ndarray
        Lower limit ``t >= 0`` of the chi variable (dimensionless).
    dim : int
        Degrees of freedom ``D``.

    Returns
    -------
    float or np.ndarray
        The moment (dimensionless). It is 1 for ``j = 0, t = 0`` and ``D``
        for ``j = 2, t = 0``.
    """
    return (
        2.0 ** (order / 2)
        * special.poch(dim / 2, order / 2)
        * special.gammaincc((dim + order) / 2, np.asarray(threshold) ** 2 / 2)
    )


def p2_bound_population(
    r1: np.ndarray, delta: np.ndarray, noise: float, dim: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the population bound ``B_inf`` of P2(c) and a term variance.

    ``B_inf = 4 / (rho^2 D) * E[(r1 + ||eta||)^2 1{||eta|| >= Delta/2}]``
    for ``eta ~ N(0, rho^2 I_D)``, so ``||eta|| / rho ~ chi_D``. With
    ``G_j = chi_tail_moment(j, t, D)`` and ``t = Delta / (2 rho)``, it is
    ``4 / (rho^2 D) (r1^2 G0 + 2 r1 rho G1 + rho^2 G2)``. The per-draw term
    ``b_r`` has ``Var(b_r) = (4 / (rho^2 D))^2 (m2 - m1^2)``, with
    ``m1 = r1^2 G0 + 2 r1 rho G1 + rho^2 G2`` and
    ``m2 = sum_k C(4, k) r1^(4-k) rho^k G_k``. The Monte Carlo variance of
    ``B_M``, the mean of ``M`` terms, is ``Var(b_r) / M``. Both are for
    reports only (Theorem P2(c), proposal_and_methods_v3.md, and section M5
    of docs/study/methods_experimental_procedures_v2.md).

    Parameters
    ----------
    r1, delta : np.ndarray
        For each state, the distance to the nearest library vector, and the
        gap ``r2 - r1 >= 0`` to the second nearest (units of sigma_x).
    noise : float
        Noise level ``rho`` (fraction of sigma_x).
    dim : int
        Delay dimension ``D``.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``B_inf`` and ``Var(b_r)`` for each state. The variance is a
        difference of two terms, and it loses digits if it is small
        relative to ``m2``. Only a sum over states uses it.
    """
    tail = delta / (2.0 * noise)
    moments = [chi_tail_moment(k, tail, dim) for k in range(5)]
    first = (
        r1**2 * moments[0] + 2 * r1 * noise * moments[1] + noise**2 * moments[2]
    )
    second = sum(
        special.comb(4, k) * r1 ** (4 - k) * noise**k * moments[k]
        for k in range(5)
    )
    scale = 4.0 / (noise**2 * dim)
    return scale * first, scale**2 * (second - first**2)


def p2_bound_terms(
    library: AnalogLibrary,
    clean: np.ndarray,
    unit_noise: np.ndarray,
    noise: float,
) -> dict[str, np.ndarray]:
    """Compute the terms of Theorem P2(c) for a set of states.

    The terms are those of v3, section 3, and of Methods v2, section M5,
    on the production retrieval path. ``x`` is a clean query (a row of
    ``clean``). ``X_1`` is its nearest library vector, at distance ``r1``.
    ``r2`` is the second distance, ``Delta = r2 - r1``, and
    ``eta_r = ||q_r - x||``. The function forms the draws
    ``q_r = x + rho z_r`` as ``forecast_draws`` does. It retrieves ``Y_r``
    through ``AnalogLibrary.query`` and ``analog_vectors`` (k = 1). The
    Notes section lists the terms.

    Parameters
    ----------
    library : AnalogLibrary
        The library, a fixed set of noisy vectors.
    clean : np.ndarray
        Clean query delay vectors ``(n, D)`` (units of sigma_x).
    unit_noise : np.ndarray
        Standard-normal query noise ``(n, M, D)``.
    noise : float
        Query noise level ``rho > 0`` (fraction of sigma_x).

    Returns
    -------
    dict[str, np.ndarray]
        Arrays of length ``n``, one value for each state. The Notes section
        lists the keys.

    Raises
    ------
    ValueError
        If the shapes disagree, if ``noise <= 0``, or if the library holds
        fewer than two vectors.
    FloatingPointError
        If a ratio has a zero denominator (``r1 = 0`` and ``eta = 0``). The
        function raises and does not return a silent inf.

    Notes
    -----
    The terms:

    * ``N_M``: ``retrieval_spread`` of the ``Y_r``, the N of the code on
      the same draws.
    * ``A_M = mean ||Y_r - X_1||^2 / (rho^2 D)``.
    * ``B_M = 4 mean (r1 + eta_r)^2 1{eta_r >= Delta/2} / (rho^2 D)``, the
      bound of the theorem on the same draws. ``B_sw`` is the same with the
      indicator ``1{Y_r is not X_1}``, and is only reported.
    * ``B_plus``: ``B_M`` with the indicator widened by
      ``s_r = kappa (r2 + eta_r)``. The check uses this bound, because it
      is safe against round-off.

    In exact arithmetic, ``N_M^2 <= A_M <= B_M`` for each state and each
    ``M``. This follows from the Huygens identity, the per-draw triangle
    inequality and P2(a). The ``n_*`` and ``fail_*`` arrays count the
    per-state checks. ``P2C_KAPPA`` and ``tau_N`` are not tolerances to
    tune.

    ``X_1`` comes from ``library.tree.data`` at the tree position of the
    clean query, not through ``analog_vectors``. ``eta_r`` comes from the
    same array ``q`` that is queried. Thus the chain checks can detect an
    indexing defect.

    The keys of the result: ``r1``, ``r2``, ``delta``, ``n_m``, ``a_m``,
    ``b_m``, ``b_sw``, ``b_plus``, ``tau`` (``tau_N = M u max|Y| / rho``),
    ``center`` (``||Ybar - X_1||^2 / (rho^2 D)``), ``max_ratio`` (largest
    ``||Y_r - X_1|| / (2 (r1 + eta_r))``) and ``eta_sq``
    (``sum_r eta_r^2``). The draw counts are ``n_switch`` (draws whose
    ``Y_r`` is not the nearest vector), ``n_p2a``, ``n_triangle``,
    ``n_consistency`` and ``n_band``. The booleans are ``fail_n_le_a``,
    ``fail_a_le_b``, ``fail_headline`` and ``violation``.
    """
    data = library.tree.data
    if (
        unit_noise.ndim != 3
        or clean.ndim != 2
        or len(clean) != len(unit_noise)
        or unit_noise.shape[2] != clean.shape[1]
        or data.shape[1] != clean.shape[1]
    ):
        raise ValueError(
            f"shapes disagree: clean {clean.shape}, "
            f"unit_noise {unit_noise.shape}, library vectors {data.shape}"
        )
    if not noise > 0:
        raise ValueError(f"noise must be positive, got {noise}")
    if len(data) < 2:
        raise ValueError("P2(c) needs a library of at least two vectors")
    n_states, n_draws, dim = unit_noise.shape
    kappa = P2C_KAPPA

    # The clean query: r1, r2 and X_1 directly from the tree.
    dist_clean, pos_clean = library.tree.query(
        clean, k=2, workers=worker_count()
    )
    r1, r2 = dist_clean[:, 0], dist_clean[:, 1]
    delta = r2 - r1
    nearest = data[pos_clean[:, 0]]

    # The noisy queries and their retrieval, as forecast_draws does it.
    queries = clean[:, None, :] + noise * unit_noise
    eta = np.linalg.norm(queries - clean[:, None, :], axis=-1)
    lib_idx, dist_tree = library.query(queries.reshape(-1, dim), 1)
    retrieved = library.analog_vectors(lib_idx).reshape(n_states, n_draws, dim)
    dist_tree = dist_tree.reshape(n_states, n_draws)
    switched = (
        lib_idx.reshape(n_states, n_draws)
        != library.indices[pos_clean[:, 0]][:, None]
    )

    dist_nearest = np.linalg.norm(retrieved - nearest[:, None, :], axis=-1)
    dist_query = np.linalg.norm(queries - retrieved, axis=-1)
    slack = kappa * (r2[:, None] + eta)
    half = delta[:, None] / 2
    scale = 1.0 / (noise**2 * dim)
    squared = (r1[:, None] + eta) ** 2
    a_m = scale * np.mean(dist_nearest**2, axis=-1)
    b_m = 4 * scale * np.mean(squared * (eta >= half), axis=-1)
    b_sw = 4 * scale * np.mean(squared * switched, axis=-1)
    b_plus = 4 * scale * np.mean(squared * (eta >= half - slack), axis=-1)
    n_m = retrieval_spread(retrieved, noise)
    tau = n_draws * UNIT_ROUNDOFF * np.abs(retrieved).max(axis=(1, 2)) / noise
    center = scale * np.sum((retrieved.mean(axis=1) - nearest) ** 2, axis=-1)
    with np.errstate(divide="raise", invalid="raise"):
        max_ratio = (dist_nearest / (2 * (r1[:, None] + eta))).max(axis=1)

    n_consistency = (
        np.abs(dist_query - dist_tree)
        > kappa * np.maximum(dist_query, dist_tree)
    ).sum(axis=1) + (
        np.abs(np.linalg.norm(clean - nearest, axis=-1) - r1) > kappa * r1
    )
    fail_n_le_a = n_m**2 > a_m * (1 + kappa) + tau**2
    fail_a_le_b = a_m > b_plus * (1 + 4 * kappa)
    fail_headline = n_m**2 > b_plus * (1 + 5 * kappa) + tau**2
    n_p2a = (switched & (eta < half - slack)).sum(axis=1)
    n_triangle = (dist_nearest > 2 * (r1[:, None] + eta) * (1 + kappa)).sum(
        axis=1
    )
    violation = (
        fail_n_le_a
        | fail_a_le_b
        | fail_headline
        | (n_p2a > 0)
        | (n_triangle > 0)
        | (n_consistency > 0)
    )
    return {
        "r1": r1,
        "r2": r2,
        "delta": delta,
        "n_m": n_m,
        "a_m": a_m,
        "b_m": b_m,
        "b_sw": b_sw,
        "b_plus": b_plus,
        "tau": tau,
        "center": center,
        "max_ratio": max_ratio,
        "eta_sq": np.sum(eta**2, axis=1),
        "n_switch": switched.sum(axis=1),
        "n_p2a": n_p2a,
        "n_triangle": n_triangle,
        "n_consistency": n_consistency,
        "n_band": (np.abs(eta - half) <= slack).sum(axis=1),
        "fail_n_le_a": fail_n_le_a,
        "fail_a_le_b": fail_a_le_b,
        "fail_headline": fail_headline,
        "violation": violation,
    }


def pool_terms(parts: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Join the per-state arrays of several ``p2_bound_terms`` results.

    For example, ``check_p2_bound`` uses it to pool the splits of one cell.

    Parameters
    ----------
    parts : list[dict[str, np.ndarray]]
        Results of ``p2_bound_terms``, at least one, with the same keys.

    Returns
    -------
    dict[str, np.ndarray]
        For each key, the arrays of all parts, in order.
    """
    return {
        key: np.concatenate([part[key] for part in parts]) for key in parts[0]
    }


def _spread(values: np.ndarray) -> dict:
    """Return the median, 90th percentile, maximum and count of ``values``.

    The statistics are None if ``values`` is empty.
    """
    if len(values) == 0:
        return {"n_states": 0, "median": None, "p90": None, "max": None}
    return {
        "n_states": int(len(values)),
        "median": float(np.median(values)),
        "p90": float(np.quantile(values, 0.9)),
        "max": float(np.max(values)),
    }


def p2_bound_summary(
    terms: dict[str, np.ndarray], noise: float, n_draws: int, dim: int
) -> dict:
    """Summarize pooled ``p2_bound_terms`` as numbers ready for JSON.

    The result holds the fields of ``verification.P2c``. The Notes section
    lists them.

    Parameters
    ----------
    terms : dict[str, np.ndarray]
        Pooled output of :func:`p2_bound_terms`.
    noise : float
        Query noise level ``rho`` (fraction of sigma_x).
    n_draws : int
        Number of draws ``M`` for each state.
    dim : int
        Delay dimension ``D``.

    Returns
    -------
    dict
        The summary, in plain Python types.

    Notes
    -----
    Counts of states:

    * ``n_violations``: states that fail the main inequality
      ``N^2 <= B_plus (1 + 5k) + tau_N^2`` or an item of the chain.
    * ``n_headline_violations``, and ``n_chain_violations`` for
      ``N_le_A``, ``A_le_B``, ``p2a``, ``triangle`` and ``consistency``:
      the states with at least one failure.
    * ``n_switching_states``: states where a draw retrieves another vector.
    * ``n_zero_bound_states``: states with ``B_M == 0``.
    * ``n_ties``: states with ``Delta <= kappa r2``, which the check cannot
      tell from a tie (the bound holds for ties).
    * ``n_band_draws``: draws within the slack of the threshold. The
      expected rate is about 1e-12 for each draw.

    ``tightness`` holds ``N / sqrt(B_M)`` over the states with ``B_M > 0``.
    It also holds the medians of ``N^2/A``, ``A/B_sw`` and ``B_sw/B`` over
    the switching states with ``A > 0`` and ``B > 0``, and their count.
    ``population`` holds ``sum N^2 / sum B_inf`` and
    ``z_B = (sum B_M - sum B_inf) / sqrt(sum Var(b) / M)``. Each is None if
    its denominator is not positive. There is no per-state count against
    ``B_inf``, because it has no pass or fail meaning.
    ``noise_second_moment`` is the mean of ``||eta||^2 / (D rho^2)`` over
    all draws, with its standard error ``sqrt(2 / (n M D))``.
    """
    n_states = len(terms["r1"])
    switching = terms["n_switch"] > 0
    positive = terms["b_m"] > 0
    ratio_states = switching & positive & (terms["a_m"] > 0)
    b_inf, variance = p2_bound_population(
        terms["r1"], terms["delta"], noise, dim
    )
    sum_b_inf, sum_var = float(b_inf.sum()), float(variance.sum())
    out_population = {
        "sum_ratio_inf": (
            float(np.sum(terms["n_m"] ** 2) / sum_b_inf)
            if sum_b_inf > 0
            else None
        ),
        "z_B": (
            float((terms["b_m"].sum() - sum_b_inf) / np.sqrt(sum_var / n_draws))
            if sum_var > 0
            else None
        ),
    }
    n, a, b, bsw = (
        terms[k][ratio_states] for k in ("n_m", "a_m", "b_m", "b_sw")
    )
    return {
        "kind": P2C_KIND,
        "form": P2C_FORM,
        "n_states": int(n_states),
        "n_violations": int(terms["violation"].sum()),
        "fraction_violations": float(terms["violation"].mean()),
        "n_headline_violations": int(terms["fail_headline"].sum()),
        "n_chain_violations": {
            "N_le_A": int(terms["fail_n_le_a"].sum()),
            "A_le_B": int(terms["fail_a_le_b"].sum()),
            "p2a": int((terms["n_p2a"] > 0).sum()),
            "triangle": int((terms["n_triangle"] > 0).sum()),
            "consistency": int((terms["n_consistency"] > 0).sum()),
        },
        "n_switching_states": int(switching.sum()),
        "fraction_switching_draws": float(
            terms["n_switch"].sum() / (n_states * n_draws)
        ),
        "n_zero_bound_states": int((~positive).sum()),
        "n_ties": int((terms["delta"] <= P2C_KAPPA * terms["r2"]).sum()),
        "n_band_draws": int(terms["n_band"].sum()),
        "tightness": {
            "N_over_sqrt_B": _spread(
                terms["n_m"][positive] / np.sqrt(terms["b_m"][positive])
            ),
            "median_N2_over_A": _spread(n**2 / a)["median"],
            "median_A_over_Bsw": _spread(a / bsw)["median"],
            "median_Bsw_over_B": _spread(bsw / b)["median"],
            "n_ratio_states": int(ratio_states.sum()),
        },
        "population": out_population,
        "noise_second_moment": {
            "value": float(
                terms["eta_sq"].sum() / (n_states * n_draws * dim * noise**2)
            ),
            "se": float(np.sqrt(2.0 / (n_states * n_draws * dim))),
        },
        "tolerances": {
            "kappa": P2C_KAPPA,
            "tau_N": "M u max|Y| / rho per state, u = 2**-53",
            "tau_N_max": float(terms["tau"].max()),
        },
    }


def check_p2_bound(
    library: AnalogLibrary,
    cleans: dict[str, np.ndarray],
    unit_noises: dict[str, np.ndarray],
    noise: float,
    noise_sens: dict[str, np.ndarray] | None = None,
) -> dict:
    """Build the P2(c) verification block for several splits of one cell.

    The caller stores the block as ``verification.P2c``.

    Parameters
    ----------
    library : AnalogLibrary
        The library of the cell.
    cleans : dict[str, np.ndarray]
        Clean query delay vectors ``(n, D)`` for each split (units of
        sigma_x).
    unit_noises : dict[str, np.ndarray]
        Standard-normal oracle noise ``(n, M, D)`` for each split: the same
        arrays that the cell used.
    noise : float
        Query noise level ``rho`` (fraction of sigma_x).
    noise_sens : dict[str, np.ndarray], optional
        The ``moments.noise_sens`` of the cell for each split. If given,
        ``same_draws_identical`` is True if and only if the recomputed
        ``N_M`` is bitwise equal to it, which shows that the check uses the
        same draws. If not given, it is None (no comparison).

    Returns
    -------
    dict
        :func:`p2_bound_summary` of the pooled splits, plus ``splits`` (the
        number of states of each split) and ``same_draws_identical``.

    Raises
    ------
    ValueError, FloatingPointError
        As ``p2_bound_terms``.
    """
    parts = {
        name: p2_bound_terms(library, cleans[name], unit_noises[name], noise)
        for name in cleans
    }
    first = next(iter(unit_noises.values()))
    out = p2_bound_summary(
        pool_terms(list(parts.values())), noise, first.shape[1], first.shape[2]
    )
    out["splits"] = {name: int(len(part["r1"])) for name, part in parts.items()}
    out["same_draws_identical"] = (
        None
        if noise_sens is None
        else bool(
            all(
                np.array_equal(parts[name]["n_m"], noise_sens[name])
                for name in parts
            )
        )
    )
    return out
