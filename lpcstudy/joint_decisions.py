"""Run experiment C of the LPC contribution study: one profile, two decisions.

The experiment asks if one profile of the four local predictability
conditions (LPC) informs both decisions of the study: the *allocation* (the
weight ``w`` on the analog forecaster) and the *horizon* (how far ahead to
trust the forecast). The plan is section 4 C of
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md (the plan).
The mathematics specification,
docs/archive/notes/2026-10-26-phase-j-math-spec.md (the specification),
replaces its C2 design and governs where they differ.

Every number is a *development estimate*: a number on a DEV seed, labeled
``contribution.LABEL``. Tables fixed before any result of C was seen read
the numbers. No number is passed or failed. The module reuses the parts of
``lpcstudy.contribution``: the learner with inner blocked cross-validation,
the losses, the realized per-draw score, the guards and the shared
moving-block index sets. It runs offline on the state dump of schema /3.

Terms (see also ``lpcstudy.contribution``):

* *CP* is the analog forecaster (context parroting). It copies the future of
  the nearest past delay vector. *PLP* is the physics-based forecaster
  (latent-state propagation). It estimates the hidden state, then
  integrates the known equations.
* ``E_C``, ``E_P``, ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and
  ``E[e_C e_P]``, the means over the noise draws of a state (squared error
  units). The curvature is ``kappa = E[(e_C - e_P)^2]``. The unclipped
  minimizer is ``u = E[e_P (e_P - e_C)] / kappa`` (dimensionless).
* ``L_A`` is the excess MSE over ``w* = clip(u, 0, 1)`` (squared error
  units). ``L_w = mean[(g - u)^2 - (w* - u)^2]`` is the excess in weight
  units, where each state counts once.
* The *crossing time* ``T_c`` is the time (steps) at which the RMS error of
  a hybrid first exceeds ``theta``, by log-linear interpolation.
* The *Kish effective size* of ``x`` is ``(sum x)^2 / sum x^2``.
* The *trusted horizon* ``q_0.1`` is the predicted 10 % quantile of the
  horizon. The *false-trust rate* is ``P(T <= q_0.1)``, with target 10 %.

C1, separate performance (:func:`c1_rows`)
    A table read from the records of experiments A and D of
    ``tools/lpc_contrib.py``, with no refit.

C2, shared information, on the oracle and the deployable profiles
(:func:`analyze_joint`, :func:`c2_profile`)
    *Forward bottleneck*: the horizon quantile models, fitted on the five
    allocation outputs ``g`` instead of the profile. Their target is
    ``Y = ln min(T_c, H_max)`` of the oracle hybrid, as in
    ``lpcstudy.contribution``. The
    outputs ``g`` are the clipped weights at the five evaluation horizons,
    per draw on the deployable profile. A median model is also fitted on
    the output of each single horizon. *Reverse bottleneck*: the
    allocation model at each horizon (``u`` with sample weight
    ``kappa / mean kappa``), fitted on the three horizon quantile outputs
    ``h`` instead of the profile.

    The bottleneck inputs of the training states are cross-fitted. Each of
    five contiguous time blocks is predicted by the model fitted on the
    other four, with its own inner cross-validation. Thus no training state
    sees its own target through them. The test inputs come from the models
    fitted on all training states.

    Scoring: oracle allocation rows use the moment form. Deployable rows
    use the realized per-draw score. Their guard is the Kish effective size
    of the substituted excess of the full model (addendum R2 of the
    specification). The ``L_w`` companions are the reverse rows refitted
    with unit weights and scored by ``L_w``, and the forward rows fed with
    the outputs ``g_w`` of the ``L_w`` fits.

    The *retained skill* is ``[L(constant) - L(bottleneck)] / [L(constant)
    - L(F)]``, with its paired 95 % interval from the shared index sets.
    ``L`` is the pinball loss at 0.5 for the horizon, the MSE for the
    ``L_A`` rows, and ``L_w`` for their companions. The reading, fixed in
    advance, is:

    * "keeps most" if the interval is above 0.5.
    * "loses most" if the interval is below 0.5.
    * "not determined" if the interval spans 0.5, or the 95 % lower bound
      of the full-model skill ``L(constant) - L(F)`` is ``<= 0``
      ("full-profile skill not established"), or failed resamples make a
      bound infinite. For ``L_A`` rows, also if
      ``min(Kish(kappa), Kish(excess of F)) < 50``.

    The 1.05 table also reads the MSE ratio ``MSE(bottleneck) / MSE(F)``.
    :func:`retention_comparison` gives the difference of the retained
    shares, deployable minus oracle, with its paired interval.

    :func:`shapley_rank_rows` gives the rank correlation of the Shapley
    shares of the two decisions on the oracle profile: the allocation
    ``L_A`` at each horizon against the horizon pinball loss. It is
    descriptive: four items, no interval, no test.

C3, the deployable chain (:func:`analyze_joint`)
    Each policy has a weight per (state, draw) on ``1..H_max`` and a
    trusted horizon ``q_0.1`` per (state, draw):

    * ``A2 + constant``: the stored weight of rule A2 (one global weight per
      horizon), the pooled minimizer on the construction moments. It is
      rebuilt on ``1..H_max`` and checked bit for bit against the dumped A2
      at the five horizons. The horizon is the training 10 % quantile of its
      crossing time.
    * ``A2 + h(F-hat)``: the same weight. Quantile models on the deployable
      profile predict its crossing time (C3 step 1).
    * ``A4 + KM leaf``: the stored weight of rule A4 (the closed form). The
      horizon ``q_0.1`` is set for each leaf of rule A5 (the regime lookup,
      ``core/a5_leaf``). It is the Kaplan-Meier 10 % quantile (the smallest
      ``H`` with ``S(H) <= 0.9``) of the characteristic horizon of the A4
      hybrid over the calibration (state, draw) pairs of the leaf
      (``a5_leaf_calibration``). The run uses realized horizons for A5. The
      dump has no per-draw calibration errors on the full grid, so the
      characteristic horizon replaces them, and each table says so. A test
      leaf with no calibration pair takes the pooled quantile, and the
      module counts it.
    * ``g(F-hat) + h(F-hat)`` (the full system, C3 step 2): the learned
      deployable allocation (the ``A/ROIN`` model of
      ``lpcstudy.contribution`` at each horizon). Its five outputs per
      draw are extended to ``1..H_max`` by linear interpolation in
      ``ln H``, and are constant before 8 and after 120 steps
      (:func:`full_grid_weight`). Quantile models on the
      deployable profile predict its horizon. They train on the crossing
      time of that hybrid per training (state, draw), with cross-fitted
      training weights.

    The training states are construction plus calibration, as in
    ``lpcstudy.contribution``. The plan says "trained on construction", and
    this module reads that as the training rows of ``lpcstudy.contribution``.

    Joint metrics on the test states, with 95 % intervals from the shared
    index sets:

    * the realized hybrid MSE at each evaluation horizon
      (``contribution.realized_score``). The 1.05 table reads its ratio to
      A2, with the guard of addendum R2.
    * the false-trust rate. ``T`` is the realized first passage per draw
      (``oracle.realized_horizon`` of ``blend - verify_noise``, the
      definition of the run). The crossing time is given beside it.
    * the mean trusted horizon ``q_0.1`` (Lyapunov times).

    The trusted horizon is capped at ``H_max``. Then a censored path
    (``T > H_max``) is never a false trust, so the rate is exact.

Randomness: the caller gives the shared index sets of
``contribution.bootstrap_generator`` and the learner of
``lpcstudy.contribution``, with its scikit-learn seed. The module draws no
new random number.

The module counts each handled case: clipped weights, quantile crossings
and caps, empty leaves, ``T = 1`` and ``e_{T-1} = theta`` in ``T_c``, and
failed fits.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np

from . import contribution as cb
from .ablation import CONDITIONS, subset_key
from .mechanisms import spearman
from .oracle import realized_horizon
from .statistics import kaplan_meier, percentile_interval

RETAIN_LEVEL: float = 0.5
"""Retained skill between "keeps most" and "loses most" (dimensionless)."""
TRUST_LEVEL: float = 0.1
"""Quantile level of the trusted horizon, and the false-trust target.

The level is dimensionless.
"""
FULL_KEY: str = subset_key(cb.FULL)
"""Key of the full profile, ``"ROIN"``."""


def pooled_weight(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the A2 weight of each column.

    The weight is ``clip(sum(E_P - C) / max(sum kappa, 1e-300), 0, 1)``, with
    the sums over the states. The arithmetic is that of
    ``allocation.global_weight``.

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        Construction moments ``E_C``, ``E_P`` and ``C``, shape ``(n, H)`` for
        ``n`` states and ``H`` horizons (squared error units).

    Returns
    -------
    np.ndarray
        Weight on CP, shape ``(H,)`` (dimensionless).
    """
    num = np.sum(e_p - cross, axis=0)
    den = np.sum(e_c + e_p - 2.0 * cross, axis=0)
    return np.clip(num / np.maximum(den, cb.CURVATURE_FLOOR), 0.0, 1.0)


def full_grid_weight(
    weight: np.ndarray, horizons: np.ndarray, h_max: int
) -> np.ndarray:
    """Extend weights at ``horizons`` (the last axis) to ``1..h_max``.

    The weight is linear in ``ln H`` between the given horizons, and constant
    before the first and after the last. This is the rule of ``np.interp``,
    row by row. At the given horizons the result equals the input exactly.

    Parameters
    ----------
    weight : np.ndarray
        Weight on CP, with the horizons on the last axis (dimensionless).
    horizons : np.ndarray
        Increasing horizons of the last axis (steps).
    h_max : int
        Last horizon of the grid (steps).

    Returns
    -------
    np.ndarray
        Weight with a last axis of length ``h_max``.
    """
    grid = np.log(np.arange(1, h_max + 1, dtype=float))
    knots = np.log(np.asarray(horizons, dtype=float))
    upper = np.clip(
        np.searchsorted(knots, grid, side="right"), 1, len(knots) - 1
    )
    lower = upper - 1
    frac = np.clip(
        (grid - knots[lower]) / (knots[upper] - knots[lower]), 0.0, 1.0
    )
    out = weight[..., lower] * (1.0 - frac) + weight[..., upper] * frac
    exact = np.searchsorted(knots, grid)
    hit = (exact < len(knots)) & (
        knots[np.minimum(exact, len(knots) - 1)] == grid
    )
    out[..., hit] = weight[..., exact[hit]]
    return out


def policy_crossing(
    e_c: np.ndarray,
    e_p: np.ndarray,
    cross: np.ndarray,
    weight: np.ndarray,
    noise: float,
    theta: float,
) -> cb.Crossing:
    """Return the characteristic crossing time of a policy per (state, draw).

    The RMS error curve is ``e_H = sqrt(V_H(w_H) + rho^2)``. Here ``V`` is the
    moment form of the MSE at the weight of the policy. ``ceil(T_c)`` is
    ``characteristic_horizon`` of the same curve.

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        Moments ``E_C``, ``E_P`` and ``C``, shape ``(n, H)`` for ``n``
        states and ``H`` horizons (squared error units).
    weight : np.ndarray
        Weight on CP, shape ``(H,)``, ``(n, H)`` or ``(n, r, H)`` for ``r``
        draws (dimensionless).
    noise, theta : float
        Noise level ``rho`` and error tolerance, as fractions of sigma_x.

    Returns
    -------
    cb.Crossing
        Crossing times of shape ``(n, r)``. ``r = 1`` unless ``weight`` has
        three axes.
    """
    w = np.asarray(weight)
    if w.ndim < 3:
        w = np.broadcast_to(w, e_c.shape)[:, None, :]
    mse = cb.quad_mse(w, e_c[:, None, :], e_p[:, None, :], cross[:, None, :])
    return cb.rms_crossing(np.sqrt(mse + noise**2), theta)


def realized_policy_horizon(
    weight: np.ndarray,
    cp_err: np.ndarray,
    plp_err: np.ndarray,
    verify_noise: np.ndarray,
    theta: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return the realized first passage per (state, draw), as in the run.

    The passage is ``oracle.realized_horizon`` of
    ``w e_C + (1 - w) e_P - verify_noise``, the error of the blend against
    the noisy truth, as in ``scoring.score_rules``.

    Parameters
    ----------
    weight, cp_err, plp_err, verify_noise : np.ndarray
        Weight on CP (broadcast), CP and PLP errors, and verification noise.
        Shape ``(n, E, H_max)`` for ``n`` states and ``E`` draws.
    theta : float
        Error tolerance, as a fraction of sigma_x.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Durations (steps) and event flags, each of shape ``(n, E)``.
    """
    blend = weight * cp_err + (1.0 - weight) * plp_err
    horizons = np.arange(1, cp_err.shape[-1] + 1)
    return realized_horizon(blend - verify_noise, horizons, theta)


def km_quantile(
    durations: np.ndarray, events: np.ndarray, h_max: int, level: float
) -> float:
    """Return the smallest ``H`` with Kaplan-Meier ``S(H) <= 1 - level``.

    The curve is ``statistics.kaplan_meier``. If the curve never falls that
    low, the result is ``h_max``, the cap of the trusted horizon.

    Parameters
    ----------
    durations, events : np.ndarray
        Durations (steps) and event flags.
    h_max : int
        Last horizon of the curve (steps).
    level : float
        Quantile level (dimensionless).

    Returns
    -------
    float
        Quantile (steps).
    """
    curve = kaplan_meier(durations, events, h_max)
    hit = np.nonzero(curve.survival <= 1.0 - level)[0]
    return float(curve.times[hit[0]]) if hit.size else float(h_max)


def leaf_quantiles(
    leaf_cal: np.ndarray,
    durations: np.ndarray,
    events: np.ndarray,
    leaf_test: np.ndarray,
    h_max: int,
    level: float = TRUST_LEVEL,
) -> tuple[np.ndarray, dict]:
    """Return the Kaplan-Meier quantile of its leaf for each test entry.

    The method is that of A5. The calibration pairs ``(n_cal, E)`` give the
    curve of each leaf. A test leaf with no calibration pair takes the
    pooled quantile, and the function counts it.

    Parameters
    ----------
    leaf_cal, durations, events : np.ndarray
        Leaf, duration (steps) and event flag of each calibration pair.
    leaf_test : np.ndarray
        Leaf of each test entry.
    h_max : int
        Last horizon (steps).
    level : float, optional
        Quantile level (dimensionless).

    Returns
    -------
    tuple
        The quantile (steps) per test entry, with the shape of
        ``leaf_test``, and a record of the quantiles and sizes of the leaves
        and the fallback count.
    """
    pooled = km_quantile(durations.ravel(), events.ravel(), h_max, level)
    table: dict[int, float] = {}
    sizes: dict[int, int] = {}
    for leaf in np.unique(leaf_cal):
        rows = leaf_cal == leaf
        table[int(leaf)] = km_quantile(
            durations[rows], events[rows], h_max, level
        )
        sizes[int(leaf)] = int(rows.sum())
    out = np.full(leaf_test.shape, pooled)
    missing = 0
    for leaf in np.unique(leaf_test):
        rows = leaf_test == leaf
        if int(leaf) in table:
            out[rows] = table[int(leaf)]
        else:
            missing += int(rows.sum())
    return out, {
        "quantile_by_leaf": {str(k): v for k, v in table.items()},
        "calibration_pairs_by_leaf": {str(k): v for k, v in sizes.items()},
        "pooled_quantile": pooled,
        "n_test_entries_pooled_fallback": missing,
    }


def false_trust(y: np.ndarray, event: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return the rate of ``T <= q`` over the draws of each state.

    The comparison is on the log scale, and it is exact. A censored entry
    (``event`` False) never counts, because its ``T`` exceeds
    ``H_max >= q``.

    Parameters
    ----------
    y : np.ndarray
        ``ln min(T, H_max)`` per (state, draw), with ``T`` in steps.
    event : np.ndarray
        True where the passage occurs by ``H_max``.
    q : np.ndarray
        Trusted horizon per (state, draw), capped at ``ln H_max`` (log
        steps).

    Returns
    -------
    np.ndarray
        Rate per state (dimensionless).
    """
    return np.mean(event & (y <= q), axis=1)


def subset_job(job: cb.FitJob, keep: np.ndarray, held: np.ndarray) -> cb.FitJob:
    """Return the job that trains on ``keep`` and predicts the states ``held``.

    A sample weight is normalized again to mean 1 on ``keep``. This is the
    weight ``kappa / mean_train(kappa)`` of the specification on the smaller
    training set.

    Parameters
    ----------
    job : cb.FitJob
        Job on all training states.
    keep, held : np.ndarray
        Indices of the training states to fit on and to predict.

    Returns
    -------
    cb.FitJob
        The smaller job.
    """
    weight = None
    if job.weight is not None:
        weight = job.weight[keep] / job.weight[keep].mean()
    return cb.FitJob(
        job.task,
        job.x_train[keep],
        job.y_train[keep],
        weight,
        job.domain[keep],
        job.order[keep],
        job.x_train[held],
        job.loss,
        {k: v[keep] for k, v in job.aux.items()},
        tau=job.tau,
        cap=job.cap,
    )


def cross_fit_jobs(
    job: cb.FitJob, n_folds: int
) -> list[tuple[np.ndarray, cb.FitJob]]:
    """Return one job per contiguous time block of the training states.

    Each job predicts its block from the other ``n_folds - 1`` blocks.

    Returns
    -------
    list[tuple[np.ndarray, cb.FitJob]]
        The indices of each block, with its job.
    """
    everything = np.arange(len(job.y_train))
    out = []
    for fold in cb.time_folds(job.order, n_folds):
        keep = np.setdiff1d(everything, fold)
        out.append((fold, subset_job(job, keep, fold)))
    return out


def assemble(
    folds: list[np.ndarray], preds: list[np.ndarray], n: int
) -> np.ndarray:
    """Return the out-of-fold predictions ``(n, r)`` of all blocks."""
    out = np.full((n, preds[0].shape[1]), np.nan)
    for fold, pred in zip(folds, preds):
        out[fold] = pred
    return out


def _alloc_job(
    data: cb.SystemData,
    target: cb.Allocation,
    x_train: np.ndarray,
    x_test: np.ndarray,
    unit: bool = False,
) -> cb.FitJob:
    """Return the allocation job ``A/<set>``, or its companion ``W/<set>``.

    The ``A/<set>`` job of ``lpcstudy.contribution`` fits ``u`` with the
    sample weight ``kappa / mean kappa`` and the loss ``kappa_excess``. With
    ``unit``, the ``W/<set>`` job fits ``u`` with unit weights and the loss
    ``unit_excess``. This is the ``L_w`` fit of the specification.

    Parameters
    ----------
    data : cb.SystemData
        Dump of the system.
    target : cb.Allocation
        Allocation targets of the training states.
    x_train, x_test : np.ndarray
        Inputs of the training and test states.
    unit : bool, optional
        True for the unit-weight companion.

    Returns
    -------
    cb.FitJob
        The job.
    """
    return cb.FitJob(
        "regression",
        x_train,
        target.u,
        None if unit else target.kappa / target.kappa.mean(),
        np.ones(len(target.u), bool),
        data.train["state_index"],
        x_test,
        "unit_excess" if unit else "kappa_excess",
        {"kappa": target.kappa, "u": target.u, "w_star": target.w_star},
    )


def _quantile_job(
    data: cb.SystemData,
    y: np.ndarray,
    tau: float,
    x_train: np.ndarray,
    x_test: np.ndarray,
) -> cb.FitJob:
    """Return the quantile job ``Q<tau>/<set>`` on the target ``y``.

    The job is that of ``lpcstudy.contribution``. The target has one value
    per state or per row, in log steps. The pinball loss scores it, and the
    cap is ``ln H_max``.
    """
    return cb.FitJob(
        "quantile",
        x_train,
        y,
        None,
        np.ones(len(y), bool),
        data.train["state_index"],
        x_test,
        "pinball",
        {"y": y},
        tau=tau,
        cap=float(np.log(data.h_max)),
    )


def quantile_triplet(
    preds: list[np.ndarray], cap: float
) -> tuple[np.ndarray, int, int]:
    """Sort the three quantile predictions and cap them, with both counts.

    Returns
    -------
    tuple[np.ndarray, int, int]
        The sorted and capped predictions, the count of crossed
        predictions, and the count of predictions above ``cap``.
    """
    ordered, crossed = cb.rearrange(np.stack(preds, axis=-1))
    return np.minimum(ordered, cap), crossed, int(np.sum(ordered > cap))


def retained_reading(
    row: dict, skill: dict, n_eff: tuple[float, ...] = ()
) -> str:
    """Return the C2 reading of a retained-skill row.

    The module docstring gives the reading table. The guards apply in this
    order: the full-model skill, the effective sizes, failed resamples.

    Parameters
    ----------
    row : dict
        Retained-skill row, with ``ci``.
    skill : dict
        Full-model skill row, with ``ci``.
    n_eff : tuple[float, ...], optional
        Effective sizes of the guard. Empty means no guard.

    Returns
    -------
    str
        The reading.
    """
    lower_skill = skill["ci"][0]
    if lower_skill is None or lower_skill <= 0:
        return "not determined (full-profile skill not established)"
    if any(not np.isfinite(v) or v < cb.MIN_EFFECTIVE for v in n_eff):
        return f"not determined (n_eff < {cb.MIN_EFFECTIVE})"
    lower, upper = row["ci"]
    if lower is None or upper is None:
        return "not determined (failed resamples)"
    if lower > RETAIN_LEVEL:
        return "keeps most"
    if upper < RETAIN_LEVEL:
        return "loses most"
    return "not determined (interval spans 0.5)"


def retained_rows(
    const: np.ndarray,
    bottleneck: np.ndarray,
    full: np.ndarray,
    index: np.ndarray,
    n_eff: tuple[float, ...] = (),
) -> dict:
    """Return the retained skill of a bottleneck, the full skill and a reading.

    ``retained = mean(const - bottleneck) / mean(const - full)``. It is 1 for
    a bottleneck equal to the full model, and 0 for one equal to the
    constant. Tests check both identities.

    Parameters
    ----------
    const, bottleneck, full : np.ndarray
        Loss of each test state for the constant, the bottleneck and the
        full model.
    index : np.ndarray
        Shared moving-block index sets ``(B, n_test)``.
    n_eff : tuple[float, ...], optional
        Effective sizes of the guard.

    Returns
    -------
    dict
        ``retained`` (with its ``reading``) and ``full_skill``.
    """
    row = cb.ratio_row(
        const - bottleneck, const - full, index, cb.SHAPLEY_LEVEL, read=False
    )
    skill = cb.difference_row(const, full, index, cb.SHAPLEY_LEVEL)
    row["reading"] = retained_reading(row, skill, n_eff)
    return {"retained": row, "full_skill": skill}


def shapley_rank_rows(abd_system: dict) -> dict:
    """Return the Spearman rho of the Shapley shares of the two decisions.

    The profile is the oracle profile. For each horizon, the allocation
    shares ``phi`` (``L_A``) are compared with the horizon shares ``phi``
    (pinball loss). The rows are descriptive: four items, no interval, no
    test.

    Parameters
    ----------
    abd_system : dict
        Record of experiments A, B and D for one system.

    Returns
    -------
    dict
        For each horizon key: ``horizon``, ``spearman``, ``phi_allocation``
        and ``phi_horizon``.
    """
    horizon = abd_system["horizon"]["oracle"]["shapley_pinball"]["rows"]
    phi_h = np.array([horizon[x]["phi"] for x in CONDITIONS])
    out = {}
    for hkey, blocks in abd_system["allocation"].items():
        rows = blocks["oracle"]["shapley_L_A"]["rows"]
        phi_a = np.array([rows[x]["phi"] for x in CONDITIONS])
        out[hkey] = {
            "horizon": blocks["oracle"]["horizon"],
            "spearman": spearman(phi_a, phi_h),
            "phi_allocation": dict(zip(CONDITIONS, phi_a.tolist())),
            "phi_horizon": dict(zip(CONDITIONS, phi_h.tolist())),
        }
    return out


# Allocation rungs of the C1 table, in table order.
C1_ALLOCATION: tuple[str, ...] = (
    "none",
    "A2 (stored)",
    "separation",
    "A4 (stored)",
    "A5 (stored)",
    "RO",
    "ROIN",
    "X",
    "A3 (stored)",
    "X+F",
)
# Horizon rungs of the C1 table, in table order.
C1_HORIZON: tuple[str, ...] = ("none", "lyapunov", "RO", "ROIN", "X", "X+F")


def c1_rows(abd_system: dict) -> dict:
    """Return C1: the numbers of experiments A and D for both decisions.

    The function does no refit. A *rung* is one predictor of the ladder of
    experiment D. For the allocation, the table gives the MSE of each rung
    and the ladder reading of each rung against ``F``. For the horizon, it
    gives the pinball loss at 0.5, Harrell's C and the ``q_0.1`` coverage of
    each rung.

    Parameters
    ----------
    abd_system : dict
        Record of experiments A, B and D for one system.

    Returns
    -------
    dict
        ``allocation`` and ``horizon`` tables.
    """
    alloc = {}
    for hkey, blocks in abd_system["allocation"].items():
        for kind, b in blocks.items():
            lad = b["ladder"]
            alloc.setdefault(hkey, {})[kind] = {
                "horizon": b["horizon"],
                "mse": {
                    k: lad["mse"][k] for k in C1_ALLOCATION if k in lad["mse"]
                },
                "reading_vs_F": {
                    k: lad["vs_full"][k]["mse_ratio"].get("reading")
                    for k in C1_ALLOCATION
                    if k in lad["vs_full"]
                },
                "ratio_vs_F": {
                    k: lad["vs_full"][k]["mse_ratio"].get("ratio")
                    for k in C1_ALLOCATION
                    if k in lad["vs_full"]
                },
                "G_F": b["subsets"][FULL_KEY]["G"]["ratio"],
            }
    horizon = {}
    for kind, b in abd_system["horizon"].items():
        horizon[kind] = {
            k: {
                "pinball": b["rows"][k]["pinball_0.5"],
                "c_index": b["rows"][k]["c_index"]["c_index"],
                "coverage_0.1": b["rows"][k]["coverage"]["0.1"][
                    "coverage_below_cap"
                ],
                "reading_vs_F": (
                    b["ladder"]["vs_full"][k]["pinball_ratio"].get("reading")
                    if k in b["ladder"]["vs_full"]
                    else None
                ),
            }
            for k in C1_HORIZON
            if k in b["rows"]
        }
        horizon[kind]["lyapunov_rank_c"] = b["lyapunov_rank"]["c_index"]
    return {"allocation": alloc, "horizon": horizon}


# Executor with the signature of ``map``.
Mapper = Callable[[Callable, Iterable], Iterable]


def _run(jobs: dict, learner: cb.Learner, mapper: Mapper) -> dict:
    """Run each job with ``learner`` through ``mapper``, keyed as ``jobs``."""
    keys = list(jobs)
    return dict(
        zip(keys, mapper(cb.run_job, [(jobs[k], learner) for k in keys]))
    )


def _with_cross_fit(
    jobs: dict, name: tuple, job: cb.FitJob, n_folds: int, folds_out: dict
) -> None:
    """Add ``job`` and its cross-fit jobs to ``jobs``, and its blocks to a dict.

    The blocks go to ``folds_out[name]``.

    The full job has the key ``(*name, "full")``, and the job of block ``k``
    the key ``(*name, k)``. Both dictionaries change in place.
    """
    jobs[(*name, "full")] = job
    parts = cross_fit_jobs(job, n_folds)
    folds_out[name] = [fold for fold, _ in parts]
    for k, (_, sub) in enumerate(parts):
        jobs[(*name, k)] = sub


def _oof(results: dict, name: tuple, folds: dict, n: int) -> np.ndarray:
    """Return the out-of-fold predictions ``(n, r)`` of the job ``name``."""
    preds = [results[(*name, k)].pred for k in range(len(folds[name]))]
    return assemble(folds[name], preds, n)


MOMENTS = ("E_C", "E_P", "C")
FULL_SYSTEM = "g(F-hat) + h(F-hat)"
REFERENCE_POLICY = "A2 + constant"
POLICY_METRICS = (
    "false_trust_realized",
    "false_trust_characteristic",
    "trusted_lt",
)


@dataclass(frozen=True)
class JointInputs:
    """What both fitting stages of one system read.

    Attributes
    ----------
    data : SystemData
        The system's dump.
    targets : dict[int, tuple[Allocation, Allocation]]
        Training and test allocation targets per evaluation-horizon column.
    train_cross, test_cross : Crossing
        Crossing times of the oracle hybrid.
    profiles : dict[str, tuple[np.ndarray, np.ndarray]]
        Training and test model inputs per profile kind.
    a2_full : np.ndarray
        The A2 weight on ``1..H_max``.
    a2_train : Crossing
        Crossing times of the A2 hybrid on the training states.
    cap : float
        ``ln H_max``, the largest log horizon (log steps).
    """

    data: cb.SystemData
    targets: dict
    train_cross: cb.Crossing
    test_cross: cb.Crossing
    profiles: dict[str, tuple[np.ndarray, np.ndarray]]
    a2_full: np.ndarray
    a2_train: cb.Crossing
    cap: float


@dataclass(frozen=True)
class StageOne:
    """The stage 1 fits, clipped and capped, with their counts.

    ``weights`` is keyed by (model, profile kind, split), ``quantiles`` by
    (profile kind, split). ``g_train`` holds the crossing times of the learned
    deployable hybrid on the training states.
    """

    results: dict
    weights: dict[tuple[str, str, str], np.ndarray]
    quantiles: dict[tuple[str, str], np.ndarray]
    n_clipped: dict[str, int]
    quantile_counts: dict[str, int]
    g_train: cb.Crossing


@dataclass(frozen=True)
class Policy:
    """One joint policy on the test states.

    ``weight`` is the analog weight at the evaluation horizons, ``weight_full``
    the weight on ``1..H_max``, and ``log_q01`` the 10% quantile of the
    predicted horizon (log steps).
    """

    weight: np.ndarray
    weight_full: np.ndarray
    log_q01: np.ndarray


@dataclass(frozen=True)
class HorizonModel:
    """Predicted horizon quantiles of one hybrid and their constant rival."""

    quantiles: np.ndarray
    constant: np.ndarray
    n_crossed: int
    n_capped: int


def analyze_joint(
    data: cb.SystemData,
    arrays: dict[str, np.ndarray],
    learner: cb.Learner,
    index: np.ndarray,
    *,
    mapper: Mapper = map,
) -> dict:
    """Compute C2 and C3 for one system of one run.

    The module docstring gives the design.

    Parameters
    ----------
    data : SystemData
        Dump of the system (``contribution.SystemData``).
    arrays : dict[str, np.ndarray]
        Raw dump: the per-draw errors on the full grid, the verification
        noise, the leaves and the calibration split.
    learner : Learner
        Learner of ``lpcstudy.contribution`` (``contribution.Learner`` with
        the master seed of the run and ``GRID``). Thus each fit is the one
        that ``lpcstudy.contribution`` makes.
    index : np.ndarray
        Shared moving-block index sets ``(B, n_test)`` of the system, for
        ``B`` resamples (``contribution.resample_indices`` of
        ``contribution.bootstrap_generator``, as in ``lpcstudy.contribution``).
    mapper : callable, optional
        Executor of ``contribution.run_job``, with the signature of ``map``.

    Raises
    ------
    ValueError
        If A2 rebuilt on ``1..H_max`` differs from ``split/test/a2_weight``,
        or if the stored A4 weight depends on the horizon.

    Returns
    -------
    dict
        ``label``, ``checks``, ``C2`` and ``C3``.
    """
    inputs, a2_counts = _joint_inputs(data, arrays)
    one = _fit_stage_one(inputs, learner, mapper)
    two = _run(_stage_two_jobs(inputs, one), learner, mapper)
    c3, crossings = _c3_record(inputs, arrays, one, two, index)
    return {
        "label": cb.LABEL.format(seed_id=data.seed_id),
        "system": data.system,
        "checks": {
            "a2_full_grid_equals_dump": True,
            "a2_full_grid_counts": a2_counts,
            "a4_horizon_free": True,
            "crossing_counts": {
                name: [cross.n_first_step, cross.n_exact_theta]
                for name, cross in crossings.items()
            },
            **_reproduction_checks(inputs, one),
        },
        "C2": _c2_record(inputs, one, two, index),
        "C3": c3,
    }


def _joint_inputs(
    data: cb.SystemData, arrays: dict[str, np.ndarray]
) -> tuple[JointInputs, dict[str, int]]:
    """Return the shared inputs and the counts of the rebuilt A2 weight."""
    a2_full, a2_counts = _rebuilt_a2(data, arrays)
    a4_dumped = data.test["a4_weight"]
    if not np.all(a4_dumped == a4_dumped[:, :, :1]):
        raise ValueError("the stored A4 weight depends on the horizon")
    inputs = JointInputs(
        data=data,
        targets={
            c: tuple(
                cb.allocation_targets(*(split[k][:, h] for k in MOMENTS))
                for split in (data.train, data.test)
            )
            for c, h in enumerate(data.horizons - 1)
        },
        train_cross=_oracle_crossing(data, data.train),
        test_cross=_oracle_crossing(data, data.test),
        profiles={
            kind: (
                cb.profile_inputs(data, kind, "train"),
                cb.profile_inputs(data, kind, "test"),
            )
            for kind in ("oracle", "deployable")
        },
        a2_full=a2_full,
        a2_train=_split_crossing(data, data.train, a2_full),
        cap=float(np.log(data.h_max)),
    )
    return inputs, a2_counts


def _rebuilt_a2(
    data: cb.SystemData, arrays: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict[str, int]]:
    """Return A2 on ``1..H_max`` from the construction moments, with counts.

    Raises
    ------
    ValueError
        If the weight differs from the dumped one at an evaluation horizon.
    """
    e_c, e_p, c = (arrays[f"split/construction/{k}"] for k in MOMENTS)
    a2_full = pooled_weight(e_c, e_p, c)
    counts = {
        "pooled_curvature_floor": int(
            np.sum(np.sum(e_c + e_p - 2 * c, 0) < cb.CURVATURE_FLOOR)
        ),
        "columns_at_0_or_1": int(np.sum((a2_full == 0.0) | (a2_full == 1.0))),
    }
    dumped = data.test["a2_weight"]
    rebuilt = np.broadcast_to(a2_full[data.horizons - 1], dumped.shape)
    if not np.array_equal(rebuilt, dumped):
        raise ValueError(
            "A2 rebuilt on 1..H_max differs from split/test/a2_weight"
        )
    return a2_full, counts


def _oracle_crossing(
    data: cb.SystemData, split: dict[str, np.ndarray]
) -> cb.Crossing:
    """Return the crossing times of the oracle hybrid on one split."""
    return cb.crossing_time(
        *(split[k] for k in MOMENTS), data.noise, data.theta
    )


def _split_crossing(
    data: cb.SystemData, split: dict[str, np.ndarray], weight: np.ndarray
) -> cb.Crossing:
    """Return the crossing times of the hybrid with ``weight`` on one split."""
    return policy_crossing(
        *(split[k] for k in MOMENTS), weight, data.noise, data.theta
    )


def _fit_stage_one(
    inputs: JointInputs, learner: cb.Learner, mapper: Mapper
) -> StageOne:
    """Fit ``g``, ``g_w`` and ``h`` per profile, and ``h_A2``.

    ``g`` and ``g_w`` are the ``L_A`` and ``L_w`` allocation fits per horizon,
    and ``h`` is the three horizon quantiles. Each is cross-fitted on the
    training states.
    """
    jobs, folds = _stage_one_jobs(inputs, learner.n_folds)
    results = _run(jobs, learner, mapper)
    weights, n_clipped = _allocation_weights(inputs, results, folds)
    quantiles, counts = _horizon_quantiles(inputs, results, folds)
    data = inputs.data
    g_full = full_grid_weight(
        weights[("g", "deployable", "train")], data.horizons, data.h_max
    )
    return StageOne(
        results=results,
        weights=weights,
        quantiles=quantiles,
        n_clipped=n_clipped,
        quantile_counts=counts,
        g_train=_split_crossing(data, data.train, g_full),
    )


def _stage_one_jobs(inputs: JointInputs, n_folds: int) -> tuple[dict, dict]:
    """Return the stage 1 jobs and the cross-fitting folds of each model."""
    data = inputs.data
    jobs: dict = {}
    folds: dict = {}
    for kind, (x_tr, x_te) in inputs.profiles.items():
        for c, (tr, _) in inputs.targets.items():
            for name, unit in (("g", False), ("gw", True)):
                job = _alloc_job(data, tr, x_tr, x_te, unit=unit)
                _with_cross_fit(jobs, (name, kind, c), job, n_folds, folds)
        for tau in cb.TAUS:
            job = _quantile_job(data, inputs.train_cross.y, tau, x_tr, x_te)
            _with_cross_fit(jobs, ("h", kind, tau), job, n_folds, folds)
    for tau in cb.TAUS:
        jobs[("hA2", tau)] = _quantile_job(
            data, inputs.a2_train.y[:, 0], tau, *inputs.profiles["deployable"]
        )
    return jobs, folds


def _allocation_weights(
    inputs: JointInputs, results: dict, folds: dict
) -> tuple[dict, dict[str, int]]:
    """Return the clipped ``g`` and ``g_w`` outputs, with the clip counts."""
    n_train = len(inputs.train_cross.y)
    weights: dict[tuple[str, str, str], np.ndarray] = {}
    n_clipped: dict[str, int] = {}
    for kind in inputs.profiles:
        for name in ("g", "gw"):
            outputs = {
                "test": [
                    results[(name, kind, c, "full")].pred
                    for c in inputs.targets
                ],
                "train": [
                    _oof(results, (name, kind, c), folds, n_train)
                    for c in inputs.targets
                ],
            }
            for split, preds in outputs.items():
                raw = np.stack(preds, axis=-1)
                label = "train_oof" if split == "train" else split
                n_clipped[f"{name}_{kind}_{label}"] = int(
                    np.sum((raw < 0.0) | (raw > 1.0))
                )
                weights[(name, kind, split)] = np.clip(raw, 0.0, 1.0)
    return weights, n_clipped


def _horizon_quantiles(
    inputs: JointInputs, results: dict, folds: dict
) -> tuple[dict, dict[str, int]]:
    """Return the ``h`` quantiles per profile and split, with their counts."""
    n_train = len(inputs.train_cross.y)
    quantiles: dict[tuple[str, str], np.ndarray] = {}
    counts: dict[str, int] = {}
    for kind in inputs.profiles:
        outputs = {
            "test": [results[("h", kind, tau, "full")].pred for tau in cb.TAUS],
            "train": [
                _oof(results, ("h", kind, tau), folds, n_train)
                for tau in cb.TAUS
            ],
        }
        for split, preds in outputs.items():
            q, crossed, capped = quantile_triplet(preds, inputs.cap)
            quantiles[(kind, split)] = q
            counts[f"h_{kind}_{split}_crossed"] = crossed
            counts[f"h_{kind}_{split}_capped"] = capped
    return quantiles, counts


def _stage_two_jobs(inputs: JointInputs, one: StageOne) -> dict:
    """Return the bottleneck fits of both profiles and ``h`` of the hybrid."""
    data, y = inputs.data, inputs.train_cross.y
    jobs: dict = {}
    for kind in inputs.profiles:
        g_tr, g_te = (one.weights[("g", kind, s)] for s in ("train", "test"))
        gw = [one.weights[("gw", kind, s)] for s in ("train", "test")]
        h = [one.quantiles[(kind, s)] for s in ("train", "test")]
        for tau in cb.TAUS:
            jobs[("fwd", kind, tau)] = _quantile_job(data, y, tau, g_tr, g_te)
            jobs[("fwdw", kind, tau)] = _quantile_job(data, y, tau, *gw)
        for c, (tr, _) in inputs.targets.items():
            jobs[("fwd1", kind, c)] = _quantile_job(
                data, y, 0.5, g_tr[..., c : c + 1], g_te[..., c : c + 1]
            )
            jobs[("rev", kind, c)] = _alloc_job(data, tr, *h)
            jobs[("revw", kind, c)] = _alloc_job(data, tr, *h, unit=True)
    for tau in cb.TAUS:
        jobs[("hg", tau)] = _quantile_job(
            data, one.g_train.y, tau, *inputs.profiles["deployable"]
        )
    return jobs


def _c2_record(
    inputs: JointInputs, one: StageOne, two: dict, index: np.ndarray
) -> dict:
    """Return C2 of both profiles, then oracle against deployable."""
    c2: dict = {"counts": one.quantile_counts}
    parts: dict[str, dict] = {}
    for kind in inputs.profiles:
        c2[kind], parts[kind] = c2_profile(inputs, kind, one, two, index)
    c2["oracle_vs_deployable"] = retention_comparison(
        parts["oracle"],
        parts["deployable"],
        c2["oracle"],
        c2["deployable"],
        index,
    )
    return c2


def _c3_record(
    inputs: JointInputs,
    arrays: dict[str, np.ndarray],
    one: StageOne,
    two: dict,
    index: np.ndarray,
) -> tuple[dict, dict[str, cb.Crossing]]:
    """Return C3 and the crossing times whose counts the checks report."""
    data = inputs.data
    a2_model = _horizon_model(
        [one.results[("hA2", tau)].pred for tau in cb.TAUS],
        inputs.a2_train.y[:, 0],
        inputs.cap,
    )
    g_model = _horizon_model(
        [two[("hg", tau)].pred for tau in cb.TAUS], one.g_train.y, inputs.cap
    )
    log_leaf_q01, leaf_record, leaf_cross = _leaf_horizon(inputs, arrays)
    policies = _joint_policies(inputs, one, a2_model, g_model, log_leaf_q01)
    per_state = {
        name: _policy_states(data, arrays, policy, inputs.cap)
        for name, policy in policies.items()
    }
    a2_test = _split_crossing(data, data.test, inputs.a2_full)
    g_test = _split_crossing(data, data.test, policies[FULL_SYSTEM].weight_full)
    a2_row = _horizon_model_row(
        a2_model, a2_test.y[:, 0], a2_test.event[:, 0], index, inputs.cap
    )
    a2_row["c_index"] = cb.harrell_c(
        np.minimum(a2_test.T_c[:, 0], data.h_max),
        a2_test.event[:, 0],
        a2_model.quantiles[..., 1],
    )[0]
    record = {
        "profile": "deployable",
        "policies": _policy_rows(inputs, policies, per_state, index),
        "full_minus_comparator": _policy_contrasts(per_state, index),
        "horizon_models": {
            "h_A2(F-hat)": a2_row,
            "h_g(F-hat)": _horizon_model_row(
                g_model, g_test.y, g_test.event, index, inputs.cap
            ),
        },
        "km_leaf": leaf_record,
        "notes": [
            "A4 + KM leaf: characteristic horizon of the calibration A4 hybrid "
            "per pair (the dump has no per-draw calibration errors on 1..H_max)",
            "g(F-hat) on 1..H_max: linear in ln H between the five horizons, "
            "constant beyond them",
            "false trust: q_0.1 capped at H_max; censored paths never count",
        ],
    }
    crossings = {
        "a2_train": inputs.a2_train,
        "g_train": one.g_train,
        "a2_test": a2_test,
        "g_test": g_test,
        "calibration_a4": leaf_cross,
    }
    return record, crossings


def _horizon_model(
    preds: list[np.ndarray], y_train: np.ndarray, cap: float
) -> HorizonModel:
    """Return the ordered, capped quantiles beside the training quantiles."""
    q, crossed, capped = quantile_triplet(preds, cap)
    constant = np.minimum(np.quantile(y_train, cb.TAUS), cap)
    return HorizonModel(q, constant, crossed, capped)


def _leaf_horizon(
    inputs: JointInputs, arrays: dict[str, np.ndarray]
) -> tuple[np.ndarray, dict, cb.Crossing]:
    """Return the A4 leaf quantile per test pair (log steps, capped).

    The quantile is the Kaplan-Meier 10% quantile of the characteristic
    horizon of the A4 hybrid over the calibration pairs of the leaf. The leaf
    record and the calibration crossing times come with it.
    """
    data = inputs.data
    calibration = {k: arrays[f"split/calibration/{k}"] for k in MOMENTS}
    # The A4 formula (WU-0048 check).
    weight = cb.separation_weight(
        arrays["split/calibration/profile_deployable"]
    )
    cross = _split_crossing(
        data, calibration, np.repeat(weight[:, :, None], data.h_max, axis=2)
    )
    leaf_q, record = leaf_quantiles(
        arrays["core/a5_leaf_calibration"],
        cross.T,
        cross.event,
        arrays["core/a5_leaf"],
        data.h_max,
    )
    return np.minimum(np.log(leaf_q), inputs.cap), record, cross


def _joint_policies(
    inputs: JointInputs,
    one: StageOne,
    a2_model: HorizonModel,
    g_model: HorizonModel,
    log_leaf_q01: np.ndarray,
) -> dict[str, Policy]:
    """Return the four policies of C3 (see the module docstring)."""
    data = inputs.data
    pairs = (len(inputs.test_cross.y), data.n_draws)
    at_horizons = (*pairs, len(data.horizons))
    full_grid = (*pairs, data.h_max)
    a2_weight = np.broadcast_to(inputs.a2_full[data.horizons - 1], at_horizons)
    a2_grid = np.broadcast_to(inputs.a2_full, full_grid)
    a4 = data.test["a4_weight"][:, :, :1]
    g_weight = one.weights[("g", "deployable", "test")]
    return {
        REFERENCE_POLICY: Policy(
            a2_weight, a2_grid, np.full(pairs, a2_model.constant[0])
        ),
        "A2 + h(F-hat)": Policy(a2_weight, a2_grid, a2_model.quantiles[..., 0]),
        "A4 + KM leaf": Policy(
            np.broadcast_to(a4, at_horizons),
            np.broadcast_to(a4, full_grid),
            log_leaf_q01,
        ),
        FULL_SYSTEM: Policy(
            g_weight,
            full_grid_weight(g_weight, data.horizons, data.h_max),
            g_model.quantiles[..., 0],
        ),
    }


def _policy_states(
    data: cb.SystemData,
    arrays: dict[str, np.ndarray],
    policy: Policy,
    cap: float,
) -> dict:
    """Return the per-state trust metrics of one policy and their counts."""
    durations, events = realized_policy_horizon(
        policy.weight_full,
        *(
            arrays[f"split/test/{k}"]
            for k in ("cp_err_full", "plp_err_full", "verify_noise")
        ),
        data.theta,
    )
    cross = _split_crossing(data, data.test, policy.weight_full)
    q01 = policy.log_q01
    return {
        "false_trust_realized": false_trust(np.log(durations), events, q01),
        "false_trust_characteristic": false_trust(cross.y, cross.event, q01),
        "trusted_lt": np.mean(np.exp(q01), axis=1) / data.steps_per_lt,
        "n_q_at_cap": int(np.sum(q01 >= cap)),
        "share_realized_censored": float(np.mean(~events)),
        "share_characteristic_censored": float(np.mean(~cross.event)),
    }


def _horizon_score(
    inputs: JointInputs, pred: np.ndarray, c: int, realized: bool
) -> cb.AllocScore:
    """Score a weight at evaluation-horizon column ``c`` on the test states.

    The score is the realized one per draw, or the moment form.
    """
    data, t = inputs.data, inputs.data.test
    h = int(data.horizons[c])
    return cb.score_allocation(
        pred,
        inputs.targets[c][1],
        tuple(t[k][:, h - 1] for k in MOMENTS),
        (t["cp_err"][:, :, c], t["plp_err"][:, :, c]) if realized else None,
    )


def _policy_rows(
    inputs: JointInputs,
    policies: dict[str, Policy],
    per_state: dict[str, dict],
    index: np.ndarray,
) -> dict[str, dict]:
    """Return the table rows of every policy, with the MSE ratio to A2."""
    scores = {
        name: [
            _horizon_score(
                inputs,
                np.ascontiguousarray(policy.weight[..., c]),
                c,
                realized=True,
            )
            for c in inputs.targets
        ]
        for name, policy in policies.items()
    }
    rows = {}
    for name, states in per_state.items():
        rows[name] = {
            "mse": _policy_mse(
                inputs, scores[name], scores[REFERENCE_POLICY], index
            ),
            "false_trust_realized": cb.estimate_row(
                states["false_trust_realized"], index
            ),
            "false_trust_characteristic": cb.estimate_row(
                states["false_trust_characteristic"], index
            ),
            "mean_trusted_lt": cb.estimate_row(states["trusted_lt"], index),
            "n_q_at_cap": states["n_q_at_cap"],
            "share_realized_censored": states["share_realized_censored"],
            "share_characteristic_censored": states[
                "share_characteristic_censored"
            ],
        }
    return rows


def _policy_mse(
    inputs: JointInputs,
    scores: list[cb.AllocScore],
    references: list[cb.AllocScore],
    index: np.ndarray,
) -> dict[str, dict]:
    """Return the MSE of one policy and its ratio to A2, per horizon."""
    data = inputs.data
    rows = {}
    for c, h in enumerate(data.horizons):
        test, score, ref = inputs.targets[c][1], scores[c], references[c]
        rows[str(int(h))] = {
            "horizon": data.horizon_label(int(h)),
            "mse": float(score.mse.mean()),
            "ratio_to_A2": cb.ratio_row(
                score.mse,
                ref.mse,
                index,
                cb.SHAPLEY_LEVEL,
                n_eff=cb.guard_sizes(test.kappa, ref.subst - test.v_star),
            ),
            "n_pred_clipped": score.n_clipped,
        }
    return rows


def _policy_contrasts(
    per_state: dict[str, dict], index: np.ndarray
) -> dict[str, dict]:
    """Return the full system minus every other policy, paired per state."""
    full = per_state[FULL_SYSTEM]
    return {
        name: {
            key: cb.estimate_row(full[key] - states[key], index)
            for key in POLICY_METRICS
        }
        for name, states in per_state.items()
        if name != FULL_SYSTEM
    }


def _horizon_model_row(
    model: HorizonModel,
    y: np.ndarray,
    event: np.ndarray,
    index: np.ndarray,
    cap: float,
) -> dict:
    """Score a horizon model on its own characteristic target ``y``."""
    q = model.quantiles
    pin = cb.pinball(y, q[..., 1], 0.5)
    pin_constant = cb.pinball(y, np.full(q.shape[:2], model.constant[1]), 0.5)
    return {
        "pinball": float(pin.mean()),
        "pinball_constant": float(pin_constant.mean()),
        "pinball_ratio_constant_over_model": cb.ratio_row(
            pin_constant, pin, index, cb.SHAPLEY_LEVEL
        ),
        "coverage": {
            f"{tau:g}": cb.coverage(y, event, q[..., i], cap)
            for i, tau in enumerate(cb.TAUS)
        },
        "n_crossed": model.n_crossed,
        "n_capped": model.n_capped,
    }


def _reproduction_checks(inputs: JointInputs, one: StageOne) -> dict:
    """Return the WU-0048 ``A/ROIN`` and ``W/ROIN`` values of the same fits."""
    horizons = [str(int(h)) for h in inputs.data.horizons]

    def score(name: str, kind: str, c: int, realized: bool) -> cb.AllocScore:
        """Score one allocation of stage 1 at this horizon."""
        pred = one.results[(name, kind, c, "full")].pred
        return _horizon_score(inputs, pred, c, realized)

    return {
        "g_mse": {
            kind: {
                h: float(score("g", kind, c, kind != "oracle").mse.mean())
                for c, h in enumerate(horizons)
            }
            for kind in inputs.profiles
        },
        "gw_L_w": {
            kind: {
                h: float(score("gw", kind, c, False).excess_w.mean())
                for c, h in enumerate(horizons)
            }
            for kind in inputs.profiles
        },
        "n_pred_clipped": one.n_clipped,
        "settings": {
            f"g/{kind}/{h}": one.results[("g", kind, c, "full")].setting
            for kind in inputs.profiles
            for c, h in enumerate(horizons)
        },
    }


def c2_profile(
    inputs: JointInputs,
    kind: str,
    one: StageOne,
    two: dict,
    index: np.ndarray,
) -> tuple[dict, dict]:
    """Compute C2 on one profile: forward and reverse bottlenecks.

    Oracle allocation rows use the moment form. Deployable rows use the
    realized per-draw score, with the guard of addendum R2 (the Kish size of
    the substituted excess of the full model). ``L_w`` rows use the
    unit-weight fits and have no effective-size guard. The forward ``L_w``
    companion feeds the horizon model with the ``L_w`` outputs ``g_w``.

    Parameters
    ----------
    data, kind, targets
        Dump of the system, profile name, and allocation targets by horizon.
    tr_cross, te_cross
        Crossing times of the oracle hybrid on the training and test states.
    res1, res2
        Fit results of stages 1 and 2 of :func:`analyze_joint`.
    h_test, index, cap
        Test quantile outputs, shared index sets, and ``ln H_max``.

    Returns
    -------
    tuple
        The record, and for each retained-skill row the losses per state
        ``(constant, bottleneck, F)`` with the guard sizes of the row, for
        :func:`retention_comparison`.
    """
    h_test = one.quantiles[(kind, "test")]
    forward, parts = _forward_bottleneck(inputs, kind, two, h_test, index)
    reverse: dict = {}
    for c, h in enumerate(inputs.data.horizons):
        row, losses = _reverse_row(inputs, kind, c, one.results, two, index)
        reverse[str(int(h))] = row
        parts[f"reverse/{int(h)}"] = losses["L_A"]
        parts[f"reverse_w/{int(h)}"] = losses["L_w"]
    record = {
        "profile": kind,
        "forward": forward,
        "reverse": reverse,
        "prediction_check": c2_prediction(forward, reverse),
    }
    return record, parts


def _forward_bottleneck(
    inputs: JointInputs,
    kind: str,
    two: dict,
    h_test: np.ndarray,
    index: np.ndarray,
) -> tuple[dict, dict]:
    """Return the horizon skill that the allocation outputs retain."""
    data, cross, cap = inputs.data, inputs.test_cross, inputs.cap
    median = np.quantile(inputs.train_cross.y, cb.TAUS)[1]
    pin_const = cb.pinball(cross.y, np.full((len(cross.y), 1), median), 0.5)
    pin_full = cb.pinball(cross.y, h_test[..., 1], 0.5)
    time = np.minimum(cross.T_c, data.h_max)
    forward: dict = {
        "target": "Y = ln min(T_c, H_max), oracle hybrid (the WU-0048 "
        "horizon target)",
        "inputs": "g: clipped allocation outputs at the five evaluation "
        "horizons (g_w: the L_w fits)",
        "pinball": {
            "constant": float(pin_const.mean()),
            "F": float(pin_full.mean()),
        },
        "c_index": {"F": cb.harrell_c(time, cross.event, h_test[..., 1])[0]},
        "single_horizon": {},
    }
    parts: dict = {}
    for name, label, key in (("fwd", "g", ""), ("fwdw", "g_w", "_w")):
        q, crossed, capped = quantile_triplet(
            [two[(name, kind, tau)].pred for tau in cb.TAUS], cap
        )
        pin = cb.pinball(cross.y, q[..., 1], 0.5)
        rows = retained_rows(pin_const, pin, pin_full, index)
        forward["pinball"][label] = float(pin.mean())
        forward["c_index"][label] = cb.harrell_c(time, cross.event, q[..., 1])[
            0
        ]
        forward[f"retained{key}"] = rows["retained"]
        forward["full_skill"] = rows["full_skill"]
        forward[f"pinball_ratio_bottleneck_over_F{key}"] = cb.ratio_row(
            pin, pin_full, index, cb.SHAPLEY_LEVEL
        )
        forward[f"n_crossed{key}"], forward[f"n_capped{key}"] = crossed, capped
        parts[f"forward{key}"] = ((pin_const, pin, pin_full), ())
    for c, h in enumerate(data.horizons):
        raw = two[("fwd1", kind, c)].pred
        pin = cb.pinball(cross.y, np.minimum(raw, cap), 0.5)
        rows = retained_rows(pin_const, pin, pin_full, index)
        forward["single_horizon"][str(int(h))] = {
            "horizon": data.horizon_label(int(h)),
            "pinball": float(pin.mean()),
            "retained": rows["retained"],
            "n_capped": int(np.sum(raw > cap)),
        }
    return forward, parts


def _reverse_row(
    inputs: JointInputs,
    kind: str,
    c: int,
    res1: dict,
    res2: dict,
    index: np.ndarray,
) -> tuple[dict, dict]:
    """Return the allocation skill that the horizon outputs retain.

    The per-state losses of the ``L_A`` and ``L_w`` rows come with the row of
    evaluation-horizon column ``c``.
    """
    data = inputs.data
    realized = kind == "deployable"
    tr, te = inputs.targets[c]
    shape = (len(te.u), data.n_draws if realized else 1)

    def score(pred: np.ndarray) -> cb.AllocScore:
        """Score the allocation ``pred`` at this horizon."""
        return _horizon_score(inputs, pred, c, realized)

    const = score(np.full(shape, cb.kappa_baseline(tr.kappa, tr.u)))
    full = score(res1[("g", kind, c, "full")].pred)
    bott = score(res2[("rev", kind, c)].pred)
    const_w = score(np.full(shape, float(tr.u.mean())))
    full_w = score(res1[("gw", kind, c, "full")].pred)
    bott_w = score(res2[("revw", kind, c)].pred)
    n_eff = cb.guard_sizes(
        te.kappa, full.subst - te.v_star if realized else full.excess
    )
    losses = (const.mse, bott.mse, full.mse)
    losses_w = (const_w.excess_w, bott_w.excess_w, full_w.excess_w)
    rows_w = retained_rows(*losses_w, index)
    row = {
        "horizon": data.horizon_label(int(data.horizons[c])),
        "inputs": "h: the three horizon quantile outputs (log steps)",
        "scoring": "realized per draw" if realized else "moment form",
        "mse": {
            "constant": float(const.mse.mean()),
            "F": float(full.mse.mean()),
            "h": float(bott.mse.mean()),
        },
        "L_w": {
            "constant": float(const_w.excess_w.mean()),
            "F": float(full_w.excess_w.mean()),
            "h": float(bott_w.excess_w.mean()),
        },
        "n_eff": list(n_eff),
        "mse_ratio_bottleneck_over_F": cb.ratio_row(
            bott.mse, full.mse, index, cb.SHAPLEY_LEVEL, n_eff=n_eff
        ),
        **retained_rows(*losses, index, n_eff),
        "retained_w": rows_w["retained"],
        "full_skill_w": rows_w["full_skill"],
        "n_pred_clipped": bott.n_clipped,
        "n_pred_clipped_w": bott_w.n_clipped,
        "setting": res2[("rev", kind, c)].setting,
        "setting_w": res2[("revw", kind, c)].setting,
    }
    return row, {"L_A": (losses, n_eff), "L_w": (losses_w, ())}


def retention_comparison(
    oracle_parts: dict,
    deployable_parts: dict,
    oracle_record: dict,
    deployable_record: dict,
    index: np.ndarray,
) -> dict:
    """Return the retained skill, deployable minus oracle, for each C2 row.

    The statistic is the difference of the two ratios of means, with the
    paired 95 % interval from the shared index sets. A resample fails if
    either ratio fails in it. The reading, fixed in advance, is:

    * "not determined" if the row of either profile reads "not determined"
      for its full-profile skill or its effective size.
    * Else "deployable retains less" if the interval is below 0.
    * Else "deployable retains more" if the interval is above 0.
    * Else "no difference detected".

    Parameters
    ----------
    oracle_parts, deployable_parts : dict
        Losses of each row, from :func:`c2_profile`.
    oracle_record, deployable_record : dict
        C2 records, from :func:`c2_profile`.
    index : np.ndarray
        Shared index sets ``(B, n_test)``.

    Returns
    -------
    dict
        For each row: ``oracle``, ``deployable``, ``difference``, ``ci``,
        ``n_failed_resamples`` and ``reading``.
    """

    def values(triple: tuple) -> tuple[float, np.ndarray]:
        """Return the point and resampled retained skill of a row."""
        const, bott, full = triple
        point = float(
            cb._ratio(
                np.array(np.mean(const - bott)), np.array(np.mean(const - full))
            )
        )
        boot = cb._ratio(
            cb.resampled_mean(const - bott, index),
            cb.resampled_mean(const - full, index),
        )
        return point, boot

    def reading_of(record: dict, key: str) -> str:
        """Return the retained-skill reading of row ``key`` in ``record``."""
        if key.startswith("forward"):
            return record["forward"]["retained" + key[len("forward") :]][
                "reading"
            ]
        part, hkey = key.split("/")
        row = "retained_w" if part.endswith("_w") else "retained"
        return record["reverse"][hkey][row]["reading"]

    out = {}
    for key, (triple_o, _) in oracle_parts.items():
        triple_d, _ = deployable_parts[key]
        p_o, v_o = values(triple_o)
        p_d, v_d = values(triple_d)
        lower, upper, n_failed = percentile_interval(
            v_d - v_o, cb.SHAPLEY_LEVEL
        )
        row = {
            "oracle": p_o,
            "deployable": p_d,
            "difference": p_d - p_o,
            "ci": [
                float(lower) if np.isfinite(lower) else None,
                float(upper) if np.isfinite(upper) else None,
            ],
            "n_failed_resamples": n_failed,
        }
        readings = (
            reading_of(oracle_record, key),
            reading_of(deployable_record, key),
        )
        blocked = [
            x
            for x in readings
            if x.startswith("not determined (full-profile")
            or x.startswith("not determined (n_eff")
        ]
        if blocked:
            row["reading"] = "not determined (" + blocked[0][16:-1] + ")"
        elif row["ci"][1] is not None and row["ci"][1] < 0:
            row["reading"] = "deployable retains less"
        elif row["ci"][0] is not None and row["ci"][0] > 0:
            row["reading"] = "deployable retains more"
        else:
            row["reading"] = "no difference detected"
        out[key] = row
    return out


def c2_prediction(forward: dict, reverse: dict) -> dict:
    """Compare the C2 prediction of the specification with the readings.

    The result is descriptive. The prediction is that both bottlenecks lose
    most of their skill. The reading is:

    * "not consistent" if any reading is "keeps most".
    * Else "consistent" if the forward reading is "loses most", so that at
      least one reading is determined.
    * Else "not determined".

    Parameters
    ----------
    forward, reverse : dict
        Forward and reverse records of :func:`c2_profile`.

    Returns
    -------
    dict
        ``reading``, the retained skill of each single-horizon forward model,
        and the horizon key with the largest one.
    """
    readings = [forward["retained"]["reading"]] + [
        r["retained"]["reading"] for r in reverse.values()
    ]
    determined = [r for r in readings if r in ("keeps most", "loses most")]
    if "keeps most" in determined:
        text = "not consistent"
    elif determined and forward["retained"]["reading"] == "loses most":
        text = "consistent"
    else:
        text = "not determined"
    single = {
        h: r["retained"]["ratio"] for h, r in forward["single_horizon"].items()
    }
    return {
        "reading": text,
        "forward_single_horizon_retained": single,
        "forward_single_largest_at": (
            max(
                (h for h in single if single[h] is not None),
                key=lambda h: single[h],
                default=None,
            )
        ),
    }
