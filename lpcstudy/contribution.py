"""Measure what each local predictability condition adds to two decisions.

This module computes experiments A, B and D of the phase J LPC contribution
study. Experiment A drops one condition at a time and gives Shapley shares.
Experiment B tests the interaction of each pair of conditions. Experiment D
compares the profile with simpler and richer predictors. The study design is
docs/study/proposal_and_methods_v3.md (v3). The plan is
docs/archive/notes/2026-10-26-phase-j-lpc-contribution-plan.md (the phase J
plan). The mathematics specification
docs/archive/notes/2026-10-26-phase-j-math-spec.md (the math spec) governs
where the two differ. Its sections M-1 to M-8 and its addenda R1 to R3 give
the rules below. Section 5 of the phase J plan lists the acceptance tests
(a) to (g). Section 9 adds the choices made after a first look at the data:
inner cross-validation of the complexity of the learner, the Kish effective
size of the curvature, readings on the MSE ratio, the separation formula as
a reference column, the logit scale for B, and horizon labels in steps and
Lyapunov times.

Every number is a *development estimate*: a number on a DEV seed, labeled
``LABEL``. A table gives each number a *reading*, the fixed words for its
interval. No number passes or fails. The module runs offline on the
optional state dump of schema /3 (``lpcstudy.dump``, the ``split/`` group).
It never runs a forecast.

Terms
    *CP* is the analog forecaster (context parroting). It copies the future
    of the nearest past delay vector. *PLP* is the physics-based forecaster
    (latent-state propagation). It estimates the hidden state, then
    integrates the known equations. ``e_C`` and ``e_P`` are their forecast
    errors against the noise-free truth, in units of sigma_x. ``E_C``,
    ``E_P`` and ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and ``E[e_C e_P]``, the
    means over the noise draws of a *state*, the start point of a forecast
    (squared error units). The *LPC profile* has the four local
    predictability conditions recurrence (R), observability (O),
    instability (I) and noise sensitivity (N). The *oracle* profile uses the
    true state. The *deployable* profile uses only the observations, with
    one row for each of the ``E`` evaluation draws of a state.

The two decisions
    *Allocation* sets the weight ``w`` on CP at each evaluation horizon
    ``H``, with one fit for each horizon (math spec, section M-1). The
    *curvature* is ``kappa = E_C + E_P - 2C``, and ``u = (E_P - C) / kappa``
    is the unclipped minimizer. The expected squared error of weight ``w``
    is ``V(w) = kappa (w - u)^2 + V(u)``. Thus the excess over the best
    weight ``w* = clip(u, 0, 1)`` is ``kappa [(w - u)^2 - (w* - u)^2]``
    (Theorem P1 in docs/study/proposal_and_methods_v3.md,
    :func:`excess_kappa`). The mean excess is the decision loss ``L_A``. A
    learned rule fits ``u`` with the sample weight ``kappa /
    mean_train(kappa)`` (section M-2). Its predictions are clipped to
    ``[0, 1]``, and the clips are counted. The second loss ``L_w`` has
    ``kappa = 1`` and a fit with unit weights. It is reported beside
    ``L_A``. The moment form scores the rows of the oracle profile. The
    *realized score* ``S_i = mean_j (g_ij e_C + (1 - g_ij) e_P)^2`` scores
    the rows of the deployable profile, with ``g_ij`` the weight of the rule
    on draw ``j`` of state ``i`` (section M-8, :func:`realized_score`).
    Beside it are the value with ``V`` in place of ``S`` and its
    *dependence bias*, ``mean (t1 + t2)`` of :func:`dependence_terms`, with
    an interval (addendum R3). The bias is reported and does not gate a
    result. The ``z`` value of the earlier V(w) substitution check is a
    secondary column.

    *Horizon* is the crossing time ``T_c`` of the *oracle hybrid*, the blend
    with weight ``w*`` at each horizon, at the tolerance ``theta``. ``T_c``
    comes from a log-linear interpolation, with ``ceil(T_c) = T`` (section
    M-4). Quantile boosting at the levels 0.1, 0.5 and 0.9 predicts
    ``Y = ln min(T_c, H_max)``. The scores are the pinball loss, Harrell's C
    with the tie rules of section M-4, and the coverage below the cap with
    the bracket over all states. A *censored* state is a state that is still
    accurate at the cutoff ``H_max``.

The learner
    The learner is scikit-learn ``HistGradientBoosting``. The
    hyperparameters of Q-N, "how much does N add to the other three?" (v3,
    section 2), are one setting of a small grid fixed in advance
    (``GRID``). Inner blocked cross-validation on the training states only
    chooses the setting of each model. It uses five contiguous blocks in
    time order and the decision loss of the model. A tie goes to the more
    regularized setting. ``min_samples_leaf`` counts states. A deployable
    model trains on one row for each (state, draw) pair, so it has ``E``
    times as many rows, and each row carries ``1/E`` of the weight of its
    state. The empty subset of conditions is the closed-form constant: rule
    A2 (one global weight per horizon) refitted on the training rows.

Uncertainty and readings
    Each system has one paired *moving-block bootstrap*: it resamples
    blocks of 5 consecutive test states in time order with replacement, so
    their serial dependence stays. It draws ``B`` resamples. Every model is
    held fixed, and one index set is shared by every row, decision, profile
    and horizon of the system. A resample *fails* if its value is not
    finite. Each failure is counted (section M-7). The allocation rows are
    read on the MSE ratio ``MSE(simpler) / MSE(richer)`` by
    ``ablation.ratio_reading``, with the margin 1.05. The excess-loss ratio
    and the gain share ``G`` are estimates without a reading. The *Kish
    effective size* of values ``x`` is ``(sum x)^2 / sum x^2``. A ratio
    reads "undetermined (n_eff < 50)" if either of two effective sizes is
    below 50. The first is that of ``kappa`` on the test states. The second
    is that of the excess of the reference rule for each state, in moment
    form. Deployable rows use the excess with ``V`` substituted (addendum
    R2). Holm's step-down method adjusts the bootstrap p-values within each
    family, and the intervals are at the level ``1 - 0.05/m`` for a family
    of ``m`` rows. The families are the four drop-one rows of A, the six
    pairs of B, and the rungs of D against the full profile. A pair of B
    with an upper bound below 0 reads "no interaction gain; the pair model
    fits worse" (addendum R1). Shapley shares and the reference columns are
    estimates at 95%. The theory gap is an upper bound (section M-2,
    rule 3).

Randomness: the bootstrap indices come from ``make_rng(seed, system,
"bootstrap", "phase-J-contrib")``. The scikit-learn seed is
``sklearn_seed(seed, "phase-j-learner")``. The module draws no other random
number. The folds and the interaction sample are deterministic.

Each handled case is counted, never silent: a curvature below the
``1e-300`` floor, a prediction clipped to ``[0, 1]``, a quantile crossing
or cap, ``T = 1`` and ``e_{T-1} = theta`` in ``T_c``, a training set with a
single class, a failed cross-validation fold, an undefined Lyapunov form,
and a failed resample.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from scipy.special import expit
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from .ablation import (
    CONDITIONS,
    SUBSETS,
    ratio_reading_reason,
    shapley_weight,
    subset_key,
)
from .data import make_rng, sklearn_seed
from .statistics import (
    MIN_STATES,
    block_resample_indices,
    endpoint_mc_error,
    holm_adjust,
    percentile_interval,
)

LABEL: str = "DEVELOPMENT ({seed_id}): exploratory, not a hypothesis test"
"""Label of every table and record (phase J plan, section 3.4)."""
TAUS: tuple[float, float, float] = (0.1, 0.5, 0.9)
"""Quantile levels of the horizon models (dimensionless)."""
N_FOLDS: int = 5
"""Number of inner cross-validation folds, contiguous in time order."""
MIN_EFFECTIVE: int = MIN_STATES
"""Smallest Kish effective size for a determined ratio reading.

See the math spec, section M-2, rule 1.
"""
CURVATURE_FLOOR: float = 1e-300
"""Floor on the curvature, as in ``oracle.oracle_weight`` (squared error
units). A curvature below it is counted.
"""
INDICATOR_SHARE: float = 0.05
"""B fits the ``w* = 1`` part only if its share of the test states is
above this (dimensionless).
"""
INTERACTION_SAMPLE: int = 200
"""Number of evenly spaced test states for Friedman's H^2."""
LATENT_DIM: int = 3
"""Dimension ``m`` of the Lyapunov horizon form.

The three core systems are 3-dimensional.
"""
SHAPLEY_LEVEL: float = 0.95
"""Confidence level of the Shapley rows and the reference columns.

These rows are estimates without a reading (dimensionless).
"""
PAIRS: tuple[tuple[int, int], ...] = tuple(combinations(range(4), 2))
"""The six pairs of condition indices of experiment B."""
NO_GAIN: str = "no interaction gain; the pair model fits worse"
"""Reading of a B row with an upper bound below 0 (math spec, addendum
R1).
"""
PRIMARY_PAIRS: tuple[str, str] = ("RI", "OI")
"""Pairs named primary in advance: R x I and O x I (phase J plan,
section 3.4).
"""
FULL: tuple[int, ...] = SUBSETS[-1]
"""Condition indices of the full profile, ``(0, 1, 2, 3)``."""
INTERIOR_LIMIT: float = 1.0
"""Smallest ``u`` of the ``w* = 1`` part (dimensionless).

A state with ``u <= 0`` is in the ``w* = 0`` part.
"""


# The learner and its cross-validation.
@dataclass(frozen=True)
class Setting:
    """Hold one complexity setting of the learner.

    Attributes
    ----------
    name : str
        Name of the setting in ``GRID``.
    max_iter, learning_rate, max_leaf_nodes, l2 : int or float
        The scikit-learn arguments ``max_iter``, ``learning_rate``,
        ``max_leaf_nodes`` and ``l2_regularization``.
    min_leaf_states : int
        Smallest number of states in a leaf.
    """

    name: str
    max_iter: int
    learning_rate: float
    max_leaf_nodes: int
    min_leaf_states: int
    l2: float


GRID: tuple[Setting, ...] = (
    Setting("qn", 300, 0.05, 15, 20, 1.0),
    Setting("mid", 100, 0.05, 8, 100, 1.0),
    Setting("low", 50, 0.05, 4, 200, 1.0),
)
"""The settings of the learner, from least to most regularized.

Setting ``qn`` is ``qn.qn_regressor``. The grid was fixed on
2026-10-26, before any phase J data were read.
"""


@dataclass(frozen=True)
class Learner:
    """Hold the learner: the master seed, the grid and the number of folds.

    A grid of one setting skips the cross-validation.

    Attributes
    ----------
    seed : int
        Master seed of the run.
    grid : tuple[Setting, ...]
        Settings to choose from.
    n_folds : int
        Number of inner cross-validation folds.
    """

    seed: int
    grid: tuple[Setting, ...] = GRID
    n_folds: int = N_FOLDS


def make_estimator(
    task: str,
    setting: Setting,
    seed: int,
    rows_per_state: int,
    tau: float | None = None,
    cst: list[list[int]] | None = None,
):
    """Return an unfitted gradient-boosting estimator for a task.

    ``early_stopping`` is off, as in the Q-N model, so the fit draws no random
    number. The leaf size is ``min_leaf_states * rows_per_state`` rows.

    Parameters
    ----------
    task : str
        ``"regression"`` (squared loss), ``"quantile"`` (pinball loss at
        ``tau``) or ``"classifier"`` (log loss).
    setting : Setting
        Complexity setting.
    seed : int
        Master seed. The scikit-learn seed comes from it.
    rows_per_state : int
        Number of rows of each state in the training data.
    tau, cst : optional
        Quantile level (dimensionless) and ``interaction_cst``.

    Raises
    ------
    ValueError
        If ``task`` is not one of the three tasks.
    """
    common = dict(
        max_iter=setting.max_iter,
        learning_rate=setting.learning_rate,
        max_leaf_nodes=setting.max_leaf_nodes,
        min_samples_leaf=setting.min_leaf_states * rows_per_state,
        l2_regularization=setting.l2,
        early_stopping=False,
        interaction_cst=cst,
        random_state=sklearn_seed(seed, "phase-j-learner"),
    )
    if task == "regression":
        return HistGradientBoostingRegressor(**common)
    if task == "quantile":
        return HistGradientBoostingRegressor(
            loss="quantile", quantile=tau, **common
        )
    if task == "classifier":
        return HistGradientBoostingClassifier(**common)
    raise ValueError(f"unknown task {task!r}")


@dataclass
class FitJob:
    """Hold one model to fit: training data, test inputs, loss and constraints.

    Arrays are per state. Inputs have the shape ``(n, r, p)``: ``n`` states,
    ``r`` rows for each state and ``p`` input columns. ``r`` is 1 for the
    oracle profile and ``E`` draws for the deployable profile.

    Attributes
    ----------
    task : str
        ``regression``, ``quantile`` or ``classifier``.
    x_train, x_test : np.ndarray
        Inputs ``(n_tr, r, p)`` and ``(n_te, r', p)``.
    y_train : np.ndarray
        Target for each training state ``(n_tr,)``, or for each row
        ``(n_tr, r)`` if the target differs between the draws of a state.
    weight : np.ndarray or None
        Normalized sample weight of each training state, or None.
    domain : np.ndarray
        Boolean mask ``(n_tr,)`` of the training states in the domain of the
        target.
    order : np.ndarray
        Time index of each training state, for the folds.
    loss : str
        Decision loss of :func:`state_loss` for the choice of the setting.
    aux : dict[str, np.ndarray]
        Arrays of the loss, one value for each training state.
    tau : float or None
        Quantile level (dimensionless).
    cap : float or None
        Cap on the predictions of a horizon model. The test rows count the
        capped predictions.
    cst : list or None
        ``interaction_cst`` of the estimator.
    h2_sample : np.ndarray or None
        Points ``(m, p)`` for Friedman's H^2 of the final model, or None.
    """

    task: str
    x_train: np.ndarray
    y_train: np.ndarray
    weight: np.ndarray | None
    domain: np.ndarray
    order: np.ndarray
    x_test: np.ndarray
    loss: str
    aux: dict[str, np.ndarray]
    tau: float | None = None
    cap: float | None = None
    cst: list[list[int]] | None = None
    h2_sample: np.ndarray | None = None


@dataclass
class FitResult:
    """Hold the test predictions of one job and the record of its selection.

    Attributes
    ----------
    pred : np.ndarray
        Test predictions ``(n_te, r')``. NaN if the final fit failed because
        the target has a single class.
    setting : str
        Name of the chosen setting.
    cv_loss : dict[str, float]
        Mean fold loss of each setting. NaN if every fold failed, or if the
        grid has one setting.
    n_fold_failed : int
        Number of failed (setting, fold) fits.
    failed : bool
        True if the final fit failed.
    h2 : dict[str, float]
        Friedman's H^2 of each pair of conditions, if the job asks for it.
    """

    pred: np.ndarray
    setting: str
    cv_loss: dict[str, float]
    n_fold_failed: int
    failed: bool
    h2: dict[str, float] = field(default_factory=dict)


def time_folds(order: np.ndarray, n_folds: int) -> list[np.ndarray]:
    """Split positions into contiguous blocks in time order.

    Parameters
    ----------
    order : np.ndarray
        Time index of each position.
    n_folds : int
        Number of blocks. An empty block is dropped.

    Returns
    -------
    list[np.ndarray]
        Positions of each block.
    """
    ranked = np.argsort(order, kind="stable")
    return [b for b in np.array_split(ranked, n_folds) if b.size]


def _flatten(x: np.ndarray) -> np.ndarray:
    """Merge the state and row axes: ``(n, r, p)`` becomes ``(n r, p)``."""
    return x.reshape(-1, x.shape[-1])


def _fit(job: FitJob, setting: Setting, learner: Learner, rows: np.ndarray):
    """Fit the estimator of a job on a subset of the training states.

    Each row of a state gets ``1/r`` of the weight of the state. Without a job
    weight, each state has weight 1.

    Parameters
    ----------
    job : FitJob
        The model to fit.
    setting : Setting
        Complexity setting.
    learner : Learner
        Seed and grid of the learner.
    rows : np.ndarray
        Positions of the training states to use.

    Returns
    -------
    estimator or None
        The fitted estimator. None if the job is a classifier and the target
        has a single class.
    """
    r = job.x_train.shape[1]
    y = (
        job.y_train[rows].reshape(-1)
        if job.y_train.ndim == 2
        else np.repeat(job.y_train[rows], r)
    )
    if job.task == "classifier" and np.unique(y).size < 2:
        return None
    weight = None
    if job.weight is not None:
        weight = np.repeat(job.weight[rows] / r, r)
    elif r > 1:
        weight = np.full(y.size, 1.0 / r)
    model = make_estimator(job.task, setting, learner.seed, r, job.tau, job.cst)
    return model.fit(_flatten(job.x_train[rows]), y, sample_weight=weight)


def predict_rows(model, task: str, x: np.ndarray) -> np.ndarray:
    """Return the predictions ``(n, r)`` for inputs ``(n, r, p)``.

    A classifier returns its raw log-odds (``decision_function``). Thus the
    log loss needs no clip of the probabilities.

    Parameters
    ----------
    model : estimator
        A fitted estimator.
    task : str
        Task of the job.
    x : np.ndarray
        Inputs ``(n, r, p)``.
    """
    flat = _flatten(x)
    out = (
        model.decision_function(flat)
        if task == "classifier"
        else model.predict(flat)
    )
    return np.asarray(out, dtype=float).reshape(x.shape[0], x.shape[1])


def state_loss(
    kind: str,
    pred: np.ndarray,
    aux: dict[str, np.ndarray],
    tau: float | None = None,
) -> np.ndarray:
    """Return the decision loss of each state, as the mean over its rows.

    The loss ``kind`` is one of these, with ``g`` the prediction:

    * ``kappa_excess``: ``kappa [(clip(g) - u)^2 - (w* - u)^2]``, the moment
      form of ``L_A`` (aux ``kappa``, ``u``, ``w_star``).
    * ``unit_excess``: the same with ``kappa = 1`` (``L_w``).
    * ``squared``: ``(g - y)^2``.
    * ``log_loss``: ``ln(1 + e^g) - y g``, with ``g`` the raw log-odds.
    * ``pinball``: ``max(tau (y - g), (tau - 1)(y - g))``.

    ``pred`` is ``(n, r)``. ``aux["y"]`` is ``(n,)`` or ``(n, r)``.

    Raises
    ------
    ValueError
        If ``kind`` is not one of these losses.
    """
    if kind in ("kappa_excess", "unit_excess"):
        g = np.clip(pred, 0.0, 1.0)
        kappa = aux["kappa"][:, None] if kind == "kappa_excess" else 1.0
        u, ws = aux["u"][:, None], aux["w_star"][:, None]
        return np.mean(kappa * ((g - u) ** 2 - (ws - u) ** 2), axis=1)
    y = aux["y"] if aux["y"].ndim == 2 else aux["y"][:, None]
    if kind == "squared":
        return np.mean((pred - y) ** 2, axis=1)
    if kind == "log_loss":
        return np.mean(np.logaddexp(0.0, pred) - y * pred, axis=1)
    if kind == "pinball":
        diff = y - pred
        return np.mean(np.maximum(tau * diff, (tau - 1.0) * diff), axis=1)
    raise ValueError(f"unknown loss {kind!r}")


def _capped(job: FitJob, pred: np.ndarray) -> np.ndarray:
    """Cap the predictions at ``job.cap``, if the job has a cap."""
    return pred if job.cap is None else np.minimum(pred, job.cap)


def select_setting(
    job: FitJob, learner: Learner
) -> tuple[Setting, dict[str, float], int]:
    """Choose the setting by blocked cross-validation on the training states.

    Only ``job.x_train``, ``job.y_train``, ``job.weight``, ``job.aux`` and
    ``job.order`` are read, so the test inputs never enter the choice. The
    fold loss is the decision loss of the job, as a mean over the states of the
    fold. The score of a setting is the state-weighted mean over its successful
    folds. A tie goes to the later, more regularized setting. A grid of one
    setting skips the cross-validation. If every fold fails for every setting,
    the first setting is chosen.

    Returns
    -------
    tuple
        The setting, the score of each setting, and the number of failed fits.
    """
    if len(learner.grid) == 1:
        return learner.grid[0], {learner.grid[0].name: float("nan")}, 0
    states = np.flatnonzero(job.domain)
    folds = time_folds(job.order[states], learner.n_folds)
    scores: dict[str, float] = {}
    n_failed = 0
    for setting in learner.grid:
        total, count = 0.0, 0
        for fold in folds:
            held = states[fold]
            kept = np.setdiff1d(states, held)
            model = _fit(job, setting, learner, kept)
            if model is None:
                n_failed += 1
                continue
            pred = _capped(
                job, predict_rows(model, job.task, job.x_train[held])
            )
            aux = {k: v[held] for k, v in job.aux.items()}
            total += float(np.sum(state_loss(job.loss, pred, aux, job.tau)))
            count += held.size
        scores[setting.name] = total / count if count else float("nan")
    finite = [(v, i) for i, v in enumerate(scores.values()) if np.isfinite(v)]
    if not finite:
        return learner.grid[0], scores, n_failed
    best = min(v for v, _ in finite)
    chosen = max(i for v, i in finite if v == best)
    return learner.grid[chosen], scores, n_failed


def friedman_h2(model, task: str, x: np.ndarray) -> dict[str, float]:
    """Compute Friedman's H^2 for each pair of the first four inputs.

    H^2 is descriptive. It is the share of the joint partial dependence of a
    pair that is not additive. The partial dependences ``PD`` are evaluated at
    the rows of ``x`` ``(m, p)`` and centered. Then ``H^2_jk = sum (PD_jk -
    PD_j - PD_k)^2 / sum PD_jk^2``. The value is NaN if the partial dependence
    of the pair is identically 0.

    Returns
    -------
    dict[str, float]
        H^2 of each pair, keyed by the two condition letters, such as "RO".
    """
    m = len(x)

    def pd(cols: tuple[int, ...]) -> np.ndarray:
        """Return the centered partial dependence on the columns ``cols``."""
        grid = np.repeat(x[None, :, :], m, axis=0)  # grid[i, l] is x_l
        for c in cols:
            grid[:, :, c] = x[:, None, c]  # set the cols to x_i
        out = predict_rows(model, task, grid).mean(axis=1)
        return out - out.mean()

    single = {j: pd((j,)) for j in range(4)}
    out = {}
    for j, k in PAIRS:
        joint = pd((j, k))
        denominator = float(np.sum(joint**2))
        key = CONDITIONS[j] + CONDITIONS[k]
        out[key] = (
            float(np.sum((joint - single[j] - single[k]) ** 2) / denominator)
            if denominator > 0.0
            else float("nan")
        )
    return out


def run_job(item: tuple[FitJob, Learner]) -> FitResult:
    """Select the setting, refit, and predict the test states.

    The refit uses every training state in the domain of the target. The
    function is at module level, so that a process pool can run it.

    Parameters
    ----------
    item : tuple[FitJob, Learner]
        The job and the learner, as one argument for ``map``.

    Returns
    -------
    FitResult
        Predictions and the record of the selection.
    """
    job, learner = item
    setting, scores, n_failed = select_setting(job, learner)
    model = _fit(job, setting, learner, np.flatnonzero(job.domain))
    if model is None:
        nan = np.full(job.x_test.shape[:2], np.nan)
        return FitResult(nan, setting.name, scores, n_failed, True)
    pred = predict_rows(model, job.task, job.x_test)
    h2 = (
        friedman_h2(model, job.task, job.h2_sample)
        if job.h2_sample is not None
        else {}
    )
    return FitResult(pred, setting.name, scores, n_failed, False, h2)


def kappa_baseline(kappa: np.ndarray, u: np.ndarray) -> float:
    """Return the constant rule ``sum kappa u / sum kappa`` (dimensionless).

    This is rule A2 (one global weight per horizon), refitted and not clipped.
    It is the initial prediction of the kappa-weighted learner.
    """
    return float(np.sum(kappa * u) / np.sum(kappa))


# Allocation: the error quadratic and its scores.
def quad_mse(
    w: np.ndarray, e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the expected squared error ``V(w)`` of the blend.

    ``V(w) = w^2 E_C + (1 - w)^2 E_P + 2 w (1 - w) C`` (Theorem P1,
    proposal_and_methods_v3.md). The arguments broadcast.

    Parameters
    ----------
    w : np.ndarray
        Weight on CP (dimensionless).
    e_c, e_p, cross : np.ndarray
        ``E_C``, ``E_P`` and ``C`` (squared error units).

    Returns
    -------
    np.ndarray
        ``V(w)`` (squared error units).
    """
    return w**2 * e_c + (1 - w) ** 2 * e_p + 2 * w * (1 - w) * cross


def excess_kappa(
    w: np.ndarray, kappa: np.ndarray, u: np.ndarray, w_star: np.ndarray
) -> np.ndarray:
    """Return the excess ``V(w) - V(w*) = kappa [(w - u)^2 - (w* - u)^2]``.

    This is the kappa form of the excess (Theorem P1,
    proposal_and_methods_v3.md). The result is in squared error units.
    """
    return kappa * ((w - u) ** 2 - (w_star - u) ** 2)


def realized_score(
    weight: np.ndarray, e_c: np.ndarray, e_p: np.ndarray
) -> np.ndarray:
    """Return the realized score of each state.

    The score is ``mean_j (w e_C + (1 - w) e_P)^2`` over the draws ``j``.

    See the math spec, section M-8. For a stored rule, the result equals
    ``core/state_mse``.

    Parameters
    ----------
    weight, e_c, e_p : np.ndarray
        Weights on CP (dimensionless) and errors ``e_C``, ``e_P``, each
        ``(n, E)`` for ``n`` states and ``E`` draws.

    Returns
    -------
    np.ndarray
        Score ``(n,)`` (squared error units).
    """
    return np.mean((weight * e_c + (1.0 - weight) * e_p) ** 2, axis=1)


@dataclass
class Allocation:
    """Hold the allocation targets of one horizon on one split.

    Attributes
    ----------
    kappa : np.ndarray
        Curvature of each state (squared error units).
    u : np.ndarray
        Unclipped minimizer of each state (dimensionless).
    w_star : np.ndarray
        Best weight ``clip(u, 0, 1)`` of each state (dimensionless).
    v_star : np.ndarray
        ``V(w*)`` of each state (squared error units).
    n_floor : int
        Number of curvatures below ``CURVATURE_FLOOR``.
    """

    kappa: np.ndarray
    u: np.ndarray
    w_star: np.ndarray
    v_star: np.ndarray
    n_floor: int


def allocation_targets(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> Allocation:
    """Compute the curvature, ``u``, ``w*`` and ``V(w*)`` of each state.

    The arithmetic is that of ``oracle.curvature`` and ``oracle_weight``
    (Theorem P1, proposal_and_methods_v3.md).

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        ``E_C``, ``E_P`` and ``C`` of each state (squared error units).

    Returns
    -------
    Allocation
        The targets.
    """
    kappa = e_c + e_p - 2.0 * cross
    u = (e_p - cross) / np.maximum(kappa, CURVATURE_FLOOR)
    w_star = np.clip(u, 0.0, 1.0)
    return Allocation(
        kappa,
        u,
        w_star,
        quad_mse(w_star, e_c, e_p, cross),
        int(np.sum(kappa < CURVATURE_FLOOR)),
    )


def kish_size(values: np.ndarray) -> float:
    """Return the Kish effective size ``(sum x)^2 / sum x^2`` of ``values``.

    The result is NaN if ``sum x^2`` is 0.
    """
    square = float(np.sum(values**2))
    return float(np.sum(values) ** 2 / square) if square > 0 else float("nan")


@dataclass
class AllocScore:
    """Hold the scores of one allocation rule on each test state.

    Attributes
    ----------
    mse : np.ndarray
        MSE of each state: the moment form for the oracle profile, the
        realized score for the deployable profile (squared error units).
    excess : np.ndarray
        ``mse - V(w*)`` (squared error units).
    excess_w : np.ndarray
        Excess with ``kappa = 1``, for ``L_w`` (dimensionless).
    subst : np.ndarray
        MSE with ``V`` substituted, for deployable rows. It equals ``mse`` for
        oracle rows (squared error units).
    weight : np.ndarray
        Clipped weights ``(n, r)`` (dimensionless).
    n_clipped : int
        Number of predictions outside ``[0, 1]``.
    """

    mse: np.ndarray
    excess: np.ndarray
    excess_w: np.ndarray
    subst: np.ndarray
    weight: np.ndarray
    n_clipped: int


def score_allocation(
    pred: np.ndarray,
    target: Allocation,
    moments: tuple[np.ndarray, np.ndarray, np.ndarray],
    errors: tuple[np.ndarray, np.ndarray] | None,
) -> AllocScore:
    """Clip the weights to ``[0, 1]``, count the clips, and score them.

    Parameters
    ----------
    pred : np.ndarray
        Predicted weights ``(n, r)`` (dimensionless).
    target : Allocation
        Targets of the test states.
    moments : tuple of np.ndarray
        ``E_C``, ``E_P`` and ``C`` of each state (squared error units).
    errors : tuple of np.ndarray or None
        ``e_C`` and ``e_P``, each ``(n, E)``, for deployable rows. With them,
        the MSE is the realized score. Without them, it is the moment form.

    Returns
    -------
    AllocScore
        The scores.
    """
    n_clipped = int(np.sum((pred < 0.0) | (pred > 1.0)))
    g = np.clip(pred, 0.0, 1.0)
    u, ws = target.u[:, None], target.w_star[:, None]
    excess_w = np.mean((g - u) ** 2 - (ws - u) ** 2, axis=1)
    e_c, e_p, cross = (m[:, None] for m in moments)
    subst = np.mean(quad_mse(g, e_c, e_p, cross), axis=1)
    if errors is None:
        excess = np.mean(excess_kappa(g, target.kappa[:, None], u, ws), axis=1)
        mse = target.v_star + excess
        subst = mse
    else:
        mse = realized_score(g, *errors)
        excess = mse - target.v_star
    return AllocScore(mse, excess, excess_w, subst, g, n_clipped)


def separation_weight(profile: np.ndarray) -> np.ndarray:
    """Return the weight ``1 / (1 + e^{2(R - O)})`` of the separation formula.

    The formula has zero fitted parameters. ``R`` and ``O`` are the first two
    coordinates of ``profile`` ``(..., 4)``. The result has the leading shape
    of ``profile`` (dimensionless).
    """
    return expit(2.0 * (profile[..., 1] - profile[..., 0]))


def dependence_terms(
    weight: np.ndarray,
    e_c: np.ndarray,
    e_p: np.ndarray,
    moments: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict[str, np.ndarray]:
    """Split the paired difference of the bias check into three terms.

    Over the draws of a state, write ``w = wbar + d``, ``Delta = e_C - e_P``,
    ``a = e_P Delta - (C - E_P)`` and ``b = Delta^2 - kappa``. Then the paired
    difference ``(S_i - S_i(A1)) - (Q_i - Q_i(A1))`` is exactly ``t0 + t1 +
    t2``. Here ``Q`` is the score with ``V`` substituted and A1 is PLP alone:

    * ``t0 = mean_j (2 wbar a + wbar^2 b)``, the realized noise at the mean
      weight of the draws.
    * ``t1 = mean_j 2 d (a + wbar b)``, the ``2 Cov(d, h)`` part.
    * ``t2 = mean_j d^2 b``, the ``Cov(d^2, Delta^2)`` part.

    See the math spec, addendum R3, and its script ``rulings_0045b.py``.
    Inputs are ``(n, E)``, and the moments are ``(n,)``.

    Returns
    -------
    dict
        ``t0``, ``t1``, ``t2``, and ``total``, the paired difference computed
        directly. Each is ``(n,)`` (squared error units).
    """
    e_cc, e_pp, cross = (m[:, None] for m in moments)
    delta = e_c - e_p
    a = e_p * delta - (cross - e_pp)
    b = delta**2 - (e_cc + e_pp - 2.0 * cross)
    wbar = weight.mean(axis=1, keepdims=True)
    d = weight - wbar
    realized = realized_score(weight, e_c, e_p) - np.mean(e_p**2, axis=1)
    substituted = (
        np.mean(quad_mse(weight, e_cc, e_pp, cross), axis=1) - e_pp[:, 0]
    )
    return {
        "t0": np.mean(2.0 * wbar * a + wbar**2 * b, axis=1),
        "t1": np.mean(2.0 * d * (a + wbar * b), axis=1),
        "t2": np.mean(d**2 * b, axis=1),
        "total": realized - substituted,
    }


Z_OUTLIER: float = 4.0
"""Above this ``|z|``, a dependence-bias row is examined (dimensionless).

The value ``z`` uses the half-draw standard error. The limit comes from
the earlier V(w) substitution check (math spec, addendum R3).
"""


def dependence_bias(
    weight: np.ndarray,
    errors: tuple[np.ndarray, np.ndarray],
    full: tuple[np.ndarray, np.ndarray, np.ndarray],
    halves: tuple[tuple, tuple],
    half_sizes: tuple[int, int],
    index: np.ndarray,
) -> dict:
    """Estimate the dependence bias of the V substitution for one rule.

    The bias is reported. It does not gate a result (math spec, section M-8
    and addendum R3). The estimate is ``mean_i (t1 + t2)`` of
    :func:`dependence_terms`: the dependence part of the paired difference
    between the realized score and the score with ``V`` substituted. Its
    interval is a paired moving-block interval over the test states, at 95%,
    with the shared index sets. Its sign is not known in advance. Secondary
    columns give ``D_i = S_i - Q_i`` of the earlier V(w) substitution check,
    directly and paired with A1, with its half-draw standard error and ``z``.
    A row with ``|z| > 4`` and a ``t1 + t2`` interval that contains 0 reads
    "realized-noise outlier, no detectable dependence bias".

    Returns
    -------
    dict
        ``dependence`` (``estimate``, ``rel`` to the mean V of the rule,
        ``ci``, ``t0_rel``), ``reading``, and ``direct`` and ``paired``
        (``mean_d``, ``se``, ``z``, ``rel``).
    """
    e_c, e_p = errors
    realized = realized_score(weight, e_c, e_p)
    a1_realized = np.mean(e_p**2, axis=1)
    m_a, m_b = half_sizes
    inv = 1.0 / m_a + 1.0 / m_b
    n_draws = weight.shape[1]
    zero = np.zeros_like(weight)
    scale = float(np.mean(quad_mse(weight, *(m[:, None] for m in full))))
    out: dict = {}
    for name, paired in (("direct", False), ("paired", True)):

        def q(mom: tuple) -> np.ndarray:
            """Return ``V(w)`` of ``mom``, less ``V(0)`` if paired."""
            e_cc, e_pp, cross = (m[:, None] for m in mom)
            value = quad_mse(weight, e_cc, e_pp, cross)
            return (
                value - quad_mse(zero, e_cc, e_pp, cross) if paired else value
            )

        q_a, q_b = q(halves[0]), q(halves[1])
        var = ((q_a - q_b) ** 2 / inv).sum(axis=1) / n_draws**2 + (
            q_a.mean(axis=1) - q_b.mean(axis=1)
        ) ** 2 / inv / (m_a + m_b)
        se = float(np.sqrt(var.sum()) / len(weight))
        s = realized - a1_realized if paired else realized
        mean_d = float(np.mean(s - q(full).mean(axis=1)))
        out[name] = {
            "mean_d": mean_d,
            "se": se,
            "z": mean_d / se if se > 0 else float("nan"),
            "rel": mean_d / scale if scale > 0 else float("nan"),
        }
    terms = dependence_terms(weight, e_c, e_p, full)
    part = estimate_row(terms["t1"] + terms["t2"], index)
    lower, upper = part["ci"]
    covers = lower is None or upper is None or lower <= 0.0 <= upper
    part["rel"] = part["estimate"] / scale if scale > 0 else float("nan")
    part["t0_rel"] = float(terms["t0"].mean() / scale) if scale > 0 else None
    out["dependence"] = part
    z = out["paired"]["z"]
    if np.isfinite(z) and abs(z) > Z_OUTLIER and covers:
        out["reading"] = "realized-noise outlier, no detectable dependence bias"
    elif covers:
        out["reading"] = "no detectable dependence bias"
    else:
        out["reading"] = "dependence bias detectable (interval excludes 0)"
    return out


# Horizon: crossing times, coverage and concordance.
@dataclass
class Crossing:
    """Hold the horizon of each state, or of each entry of a policy.

    Attributes
    ----------
    T : np.ndarray
        First step with an error above ``theta``, or ``H_max`` if the state is
        censored (integer, steps).
    event : np.ndarray
        True if the error exceeds ``theta`` before the cutoff.
    T_c : np.ndarray
        Interpolated crossing time (steps). Infinite if censored.
    y : np.ndarray
        ``ln min(T_c, H_max)``.
    n_first_step : int
        Number of entries with ``T = 1``. These get ``T_c = 1``.
    n_exact_theta : int
        Number of entries with ``e_{T-1} = theta``. These get ``T_c = T - 1``.
    exact : np.ndarray
        True for the entries that ``n_exact_theta`` counts.
    """

    T: np.ndarray
    event: np.ndarray
    T_c: np.ndarray
    y: np.ndarray
    n_first_step: int
    n_exact_theta: int
    exact: np.ndarray


def crossing_time(
    e_c: np.ndarray,
    e_p: np.ndarray,
    cross: np.ndarray,
    noise: float,
    theta: float,
) -> Crossing:
    """Compute the crossing time of the oracle hybrid from full-grid moments.

    The RMS error is ``e_H = sqrt(V_H(w*_H) + rho^2)``, as in
    ``oracle.characteristic_horizon``. Then ``T_c = T - 1 + (ln theta - ln
    e_{T-1}) / (ln e_T - ln e_{T-1})`` (math spec, section M-4).

    Parameters
    ----------
    e_c, e_p, cross : np.ndarray
        ``E_C``, ``E_P`` and ``C``, each ``(n, H_max)`` (squared error units).
    noise : float
        Noise level ``rho`` (fraction of sigma_x).
    theta : float
        Tolerance (fraction of sigma_x).

    Returns
    -------
    Crossing
        The horizon of each state.
    """
    target = allocation_targets(e_c, e_p, cross)
    return rms_crossing(np.sqrt(target.v_star + noise**2), theta)


def rms_crossing(rms: np.ndarray, theta: float) -> Crossing:
    """Compute the crossing time of RMS error curves ``(..., H_max)``.

    The steps are ``1..H_max``. ``T`` is the first step with ``e_H > theta``,
    as in ``oracle.characteristic_horizon``. If no step exceeds ``theta``,
    ``T`` is ``H_max``, ``event`` is False and ``T_c`` is infinite. For ``T >
    1``, ``T_c = T - 1 + (ln theta - ln e_{T-1}) / (ln e_T - ln e_{T-1})``.
    For ``T = 1``, ``T_c = 1``, and these entries are counted. An exact
    ``e_{T-1} = theta`` gives ``T_c = T - 1``, counted in ``n_exact_theta``.
    Each array of the result has the leading shape of ``rms``.

    Parameters
    ----------
    rms : np.ndarray
        RMS errors (fraction of sigma_x).
    theta : float
        Tolerance (fraction of sigma_x).
    """
    shape = rms.shape[:-1]
    flat = rms.reshape(-1, rms.shape[-1])
    exceed = flat > theta
    event = exceed.any(axis=1)
    h_max = flat.shape[1]
    first = np.where(event, exceed.argmax(axis=1) + 1, h_max)
    t_c = np.full(len(first), np.inf)
    first_step = event & (first == 1)
    t_c[first_step] = 1.0
    inner = event & (first > 1)
    rows = np.flatnonzero(inner)
    after = np.log(flat[rows, first[rows] - 1])
    before = np.log(flat[rows, first[rows] - 2])
    t_c[rows] = first[rows] - 1 + (np.log(theta) - before) / (after - before)
    exact = np.zeros(len(first), bool)
    exact[rows] = flat[rows, first[rows] - 2] == theta
    y = np.log(np.minimum(t_c, h_max))
    return Crossing(
        first.reshape(shape),
        event.reshape(shape),
        t_c.reshape(shape),
        y.reshape(shape),
        int(first_step.sum()),
        int(exact.sum()),
        exact.reshape(shape),
    )


def rearrange(q: np.ndarray) -> tuple[np.ndarray, int]:
    """Sort the quantile predictions ``(..., 3)`` and count the crossed entries.

    An entry is crossed if the sort changes its order.
    """
    ordered = np.sort(q, axis=-1)
    crossed = int(np.sum(np.any(ordered != q, axis=-1)))
    return ordered, crossed


def coverage(
    y: np.ndarray, event: np.ndarray, q: np.ndarray, cap: float
) -> dict:
    """Compute the coverage ``P(Y <= q)`` of predictions ``q`` ``(n, r)``.

    See the math spec, section M-4. The coverage is exact for each entry with
    ``q < cap``. At the cap, the indicator is 1 for an event and unknown for a
    censored state. The bracket over all entries sets the unknowns to 0 and
    to 1. ``y`` and ``event`` are ``(n,)`` for each state or ``(n, r)`` for
    each entry.

    Returns
    -------
    dict
        See :func:`_coverage_record`.
    """
    yy = y if y.ndim == 2 else y[:, None]
    ev = np.broadcast_to(event if event.ndim == 2 else event[:, None], q.shape)
    below = q < cap
    hit = yy <= q
    unknown = ~below & ~ev
    return _coverage_record(hit, below, unknown)


def interval_coverage(
    y: np.ndarray,
    event: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    cap: float,
) -> dict:
    """Compute the coverage ``P(q_lo < Y <= q_hi)`` with the same cap rule.

    The cap rule of :func:`coverage` applies to the upper end ``q_hi``.
    ``y`` and ``event`` are ``(n,)``. ``lower`` and ``upper`` are ``(n, r)``.
    """
    yy, ev = y[:, None], np.broadcast_to(event[:, None], upper.shape)
    below = upper < cap
    hit = (lower < yy) & (yy <= upper)
    unknown = ~below & ~ev
    return _coverage_record(hit, below, unknown)


def _coverage_record(
    hit: np.ndarray, below: np.ndarray, unknown: np.ndarray
) -> dict:
    """Return the coverage record of the hit, below-cap and unknown masks.

    Returns
    -------
    dict
        ``coverage_below_cap`` (NaN if no entry is below the cap),
        ``n_below_cap``, ``n_at_cap``, ``n_unknown``, and ``bracket``, the
        coverage with the unknowns set to 0 and to 1.
    """
    n_below = int(below.sum())
    known = hit & ~unknown
    return {
        "coverage_below_cap": (
            float(hit[below].mean()) if n_below else float("nan")
        ),
        "n_below_cap": n_below,
        "n_at_cap": int((~below).sum()),
        "n_unknown": int(unknown.sum()),
        "bracket": [
            float(known.mean()),
            float((known | unknown).mean()),
        ],
    }


def pinball(y: np.ndarray, q: np.ndarray, tau: float) -> np.ndarray:
    """Return the pinball loss of each state, as the mean over its rows.

    ``q`` is ``(n, r)``, and ``tau`` is the quantile level (dimensionless).
    """
    return state_loss("pinball", q, {"y": y}, tau)


def comparable_pairs(time: np.ndarray, event: np.ndarray) -> np.ndarray:
    """Return the matrix ``P[i, j]``: True if the pair is comparable.

    The rules are those of the math spec, section M-4, with ``i`` the shorter
    time. A pair is comparable if ``i`` is an event with ``t_i < t_j``, or if
    ``t_i = t_j`` with ``i`` an event and ``j`` censored. Tied event times and
    censored pairs are excluded.
    """
    ti, tj = time[:, None], time[None, :]
    ei, ej = event[:, None], event[None, :]
    return ei & ((ti < tj) | ((ti == tj) & ~ej))


def concordance_matrix(score: np.ndarray) -> np.ndarray:
    """Return ``K[i, j]``: 1 if ``s_i < s_j``, 1/2 if tied, else 0.

    For scores ``(n, r)``, the result is the mean over the ``r`` columns.
    """
    s = score if score.ndim == 2 else score[:, None]
    out = np.zeros((len(s), len(s)))
    for col in s.T:
        si, sj = col[:, None], col[None, :]
        out += np.where(si < sj, 1.0, np.where(si == sj, 0.5, 0.0))
    return out / s.shape[1]


def harrell_c(
    time: np.ndarray, event: np.ndarray, score: np.ndarray
) -> tuple[float, int, int]:
    """Compute Harrell's C with the rules of the math spec, section M-4.

    A higher score means a longer horizon.

    Returns
    -------
    tuple[float, int, int]
        C (NaN if no pair is comparable), the number of comparable pairs, and
        the number of excluded pairs with tied event times.
    """
    comp = comparable_pairs(time, event)
    n_comp = int(comp.sum())
    tied = np.triu(
        event[:, None] & event[None, :] & (time[:, None] == time[None, :]), 1
    )
    if n_comp == 0:
        return float("nan"), 0, int(tied.sum())
    c = float(np.sum(concordance_matrix(score)[comp]) / n_comp)
    return c, n_comp, int(tied.sum())


def lyapunov_horizon(
    profile: np.ndarray, noise: float, theta: float, steps_per_lt: int
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the zero-parameter Lyapunov form ``T0`` of the horizon.

    See the math spec, section M-5. ``T0 = (steps_per_lt / I) (ln(theta
    sqrt(m) / rho) - s)``, with ``s = softmin(R, O) = -ln(e^{-2R} + e^{-2O}) /
    2``. ``R``, ``O`` and ``I`` are profile coordinates 0, 1 and 2, ``rho`` is
    ``noise`` and ``m`` is ``LATENT_DIM``. The form is undefined, with ``T0``
    infinite, where ``I <= 0`` or the log term is ``<= 0``.

    Parameters
    ----------
    profile : np.ndarray
        Profiles ``(..., 4)``.
    noise, theta : float
        Noise level and tolerance (fraction of sigma_x).
    steps_per_lt : int
        Steps in one Lyapunov time.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        ``T0`` (steps) and the mask of the defined entries.
    """
    soft = -0.5 * np.logaddexp(-2.0 * profile[..., 0], -2.0 * profile[..., 1])
    head = np.log(theta * np.sqrt(LATENT_DIM) / noise) - soft
    rate = profile[..., 2]
    defined = (rate > 0.0) & (head > 0.0)
    t0 = np.full(rate.shape, np.inf)
    t0[defined] = steps_per_lt * head[defined] / rate[defined]
    return t0, defined


# Bootstrap rows and readings.
def resample_indices(
    n_items: int, n_resamples: int, block: int, rng: np.random.Generator
) -> np.ndarray:
    """Return the shared moving-block index sets ``(B, n)``.

    The blocks come from ``statistics.block_resample_indices``.
    """
    return np.stack(
        list(block_resample_indices(n_items, n_resamples, block, rng))
    )


def bootstrap_generator(seed: int, system: str) -> np.random.Generator:
    """Return the phase J bootstrap random stream of one system."""
    return make_rng(seed, system, "bootstrap", "phase-J-contrib")


def resampled_mean(
    values: np.ndarray, index: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """Return the mean of ``values`` on each resample of ``index`` ``(B, n)``.

    With ``mask``, only the masked states count. A resample with no masked
    state gives NaN.
    """
    if mask is None:
        return values[index].mean(axis=1)
    keep = mask[index]
    count = keep.sum(axis=1)
    total = np.where(keep, values[index], 0.0).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan)


def _mean(values: np.ndarray, mask: np.ndarray | None) -> float:
    """Return the mean of the masked values. NaN if the mask selects nothing."""
    if mask is None:
        return float(values.mean())
    return float(values[mask].mean()) if mask.any() else float("nan")


def _ratio(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Return ``num / den``. NaN where ``den <= 0``."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0, num / np.where(den > 0, den, 1.0), np.nan)


def _finite(value: float) -> float | None:
    """Return the value as a float, or None if it is not finite."""
    return float(value) if np.isfinite(value) else None


def _interval(values: np.ndarray, level: float) -> dict:
    """Return the percentile interval of resampled values, with its record.

    Returns
    -------
    dict
        ``ci`` (None for an infinite bound), ``ci_raw``, ``ci_mc_se`` (Monte
        Carlo error of the endpoints), ``n_failed_resamples`` and ``level``.
    """
    lower, upper, n_failed = percentile_interval(values, level)
    return {
        "ci": [_finite(lower), _finite(upper)],
        "ci_raw": (lower, upper),
        "ci_mc_se": list(endpoint_mc_error(values, level)),
        "n_failed_resamples": n_failed,
        "level": level,
    }


def guarded_reading(
    lower: float,
    upper: float,
    n_states: int,
    n_eff: tuple[float, ...] = (),
) -> tuple[str, str | None]:
    """Return the ratio reading with its three guards.

    The guards are the state count, the failures and the effective sizes.

    The first two guards are those of ``ablation.ratio_reading_reason``: fewer
    than 50 states, or an infinite bound. Then, if an effective size of
    ``n_eff`` is not finite or is below ``MIN_EFFECTIVE``, the reading is
    "undetermined", with the reason "n_eff < 50".

    Returns
    -------
    tuple[str, str | None]
        The reading, and its reason or None.
    """
    reading, reason = ratio_reading_reason(lower, upper, n_states)
    if reason is None and any(
        not np.isfinite(v) or v < MIN_EFFECTIVE for v in n_eff
    ):
        return "undetermined", f"n_eff < {MIN_EFFECTIVE}"
    return reading, reason


def guard_sizes(
    kappa: np.ndarray, reference_excess: np.ndarray
) -> tuple[float, float]:
    """Return the two effective sizes of the guard: Kish(kappa) and Kish(x).

    ``x`` is the excess of the reference rule for each state, in moment form.
    For an oracle row it is ``V(g) - V(w*)``. For a deployable row it is the
    substituted ``mean_j V(g_ij) - V(w*)`` (math spec, addendum R2). The
    realized excess would measure draw noise, not concentration. A ratio reads
    "undetermined" if the smaller size is below 50.
    """
    return (kish_size(kappa), kish_size(reference_excess))


def ratio_row(
    num: np.ndarray,
    den: np.ndarray,
    index: np.ndarray,
    level: float,
    *,
    mask: np.ndarray | None = None,
    read: bool = True,
    n_eff: tuple[float, ...] = (),
) -> dict:
    """Return ``mean(num) / mean(den)`` with its paired interval and reading.

    A resample with an empty mask or a mean denominator ``<= 0`` fails.
    With ``read`` False, the row is an estimate without a reading.
    ``n_eff`` gives the effective sizes of the guard.
    """
    point = _ratio(np.array(_mean(num, mask)), np.array(_mean(den, mask)))
    values = _ratio(
        resampled_mean(num, index, mask), resampled_mean(den, index, mask)
    )
    row = {"ratio": _finite(float(point)), **_interval(values, level)}
    lower, upper = row.pop("ci_raw")
    n_states = int(mask.sum()) if mask is not None else len(num)
    row["n_states"] = n_states
    if read:
        row["reading"], row["reason"] = guarded_reading(
            lower, upper, n_states, n_eff
        )
    return row


def difference_row(
    first: np.ndarray,
    second: np.ndarray,
    index: np.ndarray,
    level: float,
    *,
    mask: np.ndarray | None = None,
) -> dict:
    """Return ``mean(first) - mean(second)``, its interval and its p-value.

    The p-value is one-sided: ``p = (1 + #{diff* <= 0 or failed}) / (B + 1)``
    (math spec, sections M-3 and M-7). It is small if the difference is
    positive on almost every resample.
    """
    diff = first - second
    values = resampled_mean(diff, index, mask)
    row = {"difference": _finite(_mean(diff, mask)), **_interval(values, level)}
    row.pop("ci_raw")
    bad = ~np.isfinite(values) | (values <= 0.0)
    row["p_value"] = float((1 + int(bad.sum())) / (len(values) + 1))
    return row


def add_holm(rows: dict[str, dict], alpha: float = 0.05) -> None:
    """Add the Holm-adjusted p-values of a family to its rows, in place.

    Each row gets ``p_holm``, and ``detected`` if ``p_holm <= alpha``.
    """
    names = list(rows)
    adjusted = holm_adjust([rows[k]["p_value"] for k in names])
    for name, p in zip(names, adjusted):
        rows[name]["p_holm"] = p
        rows[name]["detected"] = bool(p <= alpha)


def estimate_row(
    values: np.ndarray, index: np.ndarray, level: float = SHAPLEY_LEVEL
) -> dict:
    """Return the mean of the values of each state, with its interval.

    The row has no reading.
    """
    row = {
        "estimate": float(values.mean()),
        **_interval(resampled_mean(values, index), level),
    }
    row.pop("ci_raw")
    return row


# Shapley shares.
def shapley_values(loss: dict[tuple[int, ...], np.ndarray]) -> np.ndarray:
    """Compute the Shapley shares of the four conditions from 16 subset losses.

    ``phi_X = sum_{S not containing X} w(|S|) [L(S) - L(S + X)]``, with the
    value ``v(S) = -L(S)``. Thus ``sum_X phi_X = L(empty) - L(F)``, with ``F``
    the full profile. A loss can be an array, with one value for each
    resample. The result has a leading axis of length 4.
    """
    out = []
    for j in range(len(CONDITIONS)):
        out.append(
            sum(
                shapley_weight(len(s))
                * (loss[s] - loss[tuple(sorted((*s, j)))])
                for s in SUBSETS
                if j not in s
            )
        )
    return np.array(out)


def shapley_rows(
    per_state: dict[tuple[int, ...], np.ndarray], index: np.ndarray
) -> dict:
    """Return the Shapley rows, estimates at 95%, from the losses of each state.

    ``per_state`` maps each of the 16 subsets to its loss for each test state.
    """
    point = shapley_values({s: float(v.mean()) for s, v in per_state.items()})
    boot = shapley_values(
        {s: resampled_mean(v, index) for s, v in per_state.items()}
    )
    total = float(per_state[()].mean() - per_state[FULL].mean())
    rows = {}
    for j, name in enumerate(CONDITIONS):
        row = {
            "phi": float(point[j]),
            "share": float(point[j] / total) if total != 0 else None,
            **_interval(boot[j], SHAPLEY_LEVEL),
        }
        row.pop("ci_raw")
        rows[name] = row
    return {
        "rows": rows,
        "sum": float(point.sum()),
        "empty_minus_full": total,
    }


# The dump of one system.
SPLIT_NAMES: tuple[str, str, str] = ("construction", "calibration", "test")
"""Names of the three splits of the dump."""


@dataclass
class SystemData:
    """Hold the arrays of the dump of one system that phase J reads.

    The training set is the construction split, then the calibration split,
    in the order of Q-N. Each array of ``train`` and ``test`` is per state.
    Full-grid moments are ``(n, H_max)``.

    Attributes
    ----------
    system, seed_id : str
        System name and development seed identifier.
    noise, theta : float
        Noise level ``rho`` and tolerance (fraction of sigma_x).
    steps_per_lt : int
        Steps in one Lyapunov time.
    horizons : np.ndarray
        Evaluation horizons (steps). ``ref_index`` is the index of ``H_ref``.
    n_draws, n_oracle : int
        Number of evaluation draws ``E`` and oracle draws of each state.
    half_sizes : tuple[int, int]
        Number of oracle draws in each half.
    train, test : dict[str, np.ndarray]
        Arrays of the training and test states.
    """

    system: str
    seed_id: str
    noise: float
    theta: float
    steps_per_lt: int
    horizons: np.ndarray
    ref_index: int
    n_draws: int
    n_oracle: int
    half_sizes: tuple[int, int]
    train: dict[str, np.ndarray]
    test: dict[str, np.ndarray]

    @property
    def h_max(self) -> int:
        """Return the cutoff ``H_max`` of the full grid (steps)."""
        return int(self.train["E_C"].shape[1])

    @classmethod
    def from_arrays(cls, arrays: dict[str, np.ndarray]) -> SystemData:
        """Build the data from a loaded ``states/<system>.npz`` of schema /3.

        Raises
        ------
        ValueError
            If the schema is not /3, or the ``split/`` group is missing.
        """
        schema = str(arrays.get("meta/schema", ""))
        if schema != "lpcstudy.states/3" or "split/test/cp_err" not in arrays:
            raise ValueError(
                f"need a schema /3 dump with split/ (got {schema!r})"
            )
        names = (
            "state_index",
            "delay_clean",
            "delay_eval",
            "E_C",
            "E_P",
            "C",
            "profile_oracle",
            "profile_deployable",
            "T",
            "T_censored",
        )

        def split(s: str, keys: Iterable[str]) -> dict[str, np.ndarray]:
            """Return the arrays ``keys`` of split ``s``."""
            return {k: arrays[f"split/{s}/{k}"] for k in keys}

        parts = [split(s, names) for s in SPLIT_NAMES[:2]]
        train = {k: np.concatenate([p[k] for p in parts]) for k in names}
        test = split("test", names)
        for key in (
            "cp_err",
            "plp_err",
            "a2_weight",
            "a3_weight",
            "a4_weight",
            "E_C_A",
            "E_P_A",
            "C_A",
            "E_C_B",
            "E_P_B",
            "C_B",
        ):
            test[key] = arrays[f"split/test/{key}"]
        test["a5_weight_href"] = arrays["core/weight_href/A5"]
        for rule in ("A0", "A1", "A2", "A3", "A4", "A5"):
            test[f"state_mse/{rule}"] = arrays[f"core/state_mse/{rule}"]
        halves = arrays["core/half_n_draws"]
        return cls(
            system=str(arrays["meta/system"]),
            seed_id=str(arrays["meta/seed_id"]),
            noise=float(arrays["meta/core_noise"]),
            theta=float(arrays["meta/horizon_threshold"]),
            steps_per_lt=int(arrays["meta/steps_per_lyapunov"]),
            horizons=np.asarray(arrays["core/horizons"]),
            ref_index=int(arrays["core/ref_index"]),
            n_draws=int(arrays["meta/n_eval_draws"]),
            n_oracle=int(arrays["meta/n_oracle_draws"]),
            half_sizes=(int(halves[0]), int(halves[1])),
            train=train,
            test=test,
        )

    def horizon_label(self, h: int) -> str:
        """Return a label in steps and Lyapunov times: ``"H=8 (0.27 LT)"``."""
        return f"H={h} ({h / self.steps_per_lt:.2f} LT)"


def check_stored_scores(data: SystemData) -> dict:
    """Recompute the stored scores of each state and compare them with the dump.

    :func:`realized_score` recomputes ``core/state_mse`` for A0 (weight 1), A1
    (weight 0), A2, A3 and A4 at each evaluation horizon, and for A5 at
    ``H_ref``. Output key: "f1_state_mse".

    Returns
    -------
    dict
        ``max_rel_diff``, the largest relative difference of each rule, and
        ``within_1e-12``, True if each difference is at most 1e-12.
    """
    t = data.test
    e_c, e_p = t["cp_err"], t["plp_err"]
    weights = {
        "A0": np.ones_like(e_c),
        "A1": np.zeros_like(e_c),
        "A2": t["a2_weight"],
        "A3": t["a3_weight"],
        "A4": t["a4_weight"],
    }
    out = {}
    for rule, w in weights.items():
        stored = t[f"state_mse/{rule}"]
        mine = np.stack(
            [
                realized_score(w[:, :, h], e_c[:, :, h], e_p[:, :, h])
                for h in range(e_c.shape[2])
            ],
            axis=1,
        )
        out[rule] = float(np.max(np.abs(mine - stored) / np.abs(stored)))
    ref = data.ref_index
    a5 = realized_score(t["a5_weight_href"], e_c[:, :, ref], e_p[:, :, ref])
    stored = t["state_mse/A5"][:, ref]
    out["A5"] = float(np.max(np.abs(a5 - stored) / np.abs(stored)))
    return {
        "max_rel_diff": out,
        "within_1e-12": bool(all(v <= 1e-12 for v in out.values())),
    }


def qn_cross_check(
    data: SystemData, seed: int, n_resamples: int, block: int
) -> dict:
    """Recompute the Q-N ablation rows (b1) and (b2) from the dump.

    The function calls ``ablation.profile_ablation_block`` on the oracle
    profile. It uses the targets of Q-N: ``w*(H_ref)`` from the dumped split
    moments, with the arithmetic of ``oracle_weight``, and ``ln T`` from
    ``split/T``. It also uses the regressor and the resamples of Q-N. The
    generator ``make_rng(seed, system, "bootstrap", "Q-N")`` is new, and it
    repeats the stream of Q-N on purpose. Thus the rows compare with the
    leaves of the run.
    """
    # Import here: only this cross-check uses these names.
    from .ablation import PROFILE_LEVEL, profile_ablation_block

    col = int(data.horizons[data.ref_index]) - 1

    def targets(part: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return ``w*(H_ref)`` and ``ln T`` of each state of a split."""
        curv = (
            part["E_C"][:, col] + part["E_P"][:, col] - 2.0 * part["C"][:, col]
        )
        raw = (part["E_P"][:, col] - part["C"][:, col]) / np.maximum(
            curv, CURVATURE_FLOOR
        )
        return np.clip(raw, 0.0, 1.0), np.log(part["T"])

    w_train, t_train = targets(data.train)
    w_test, t_test = targets(data.test)
    return profile_ablation_block(
        data.train["profile_oracle"],
        data.test["profile_oracle"],
        w_train,
        w_test,
        t_train,
        t_test,
        seed=seed,
        n_resamples=n_resamples,
        block=block,
        boot_seed=make_rng(seed, data.system, "bootstrap", "Q-N"),
        level=PROFILE_LEVEL,
        horizon_cap=float(np.log(data.h_max)),
    )


# Model inputs and fit jobs.
PROFILES: tuple[str, str] = ("oracle", "deployable")
"""The two profiles: oracle (moment form) and deployable (realized score)."""


def profile_inputs(data: SystemData, kind: str, split: str) -> np.ndarray:
    """Return the profile ``(n, r, 4)`` of a split (oracle: ``r = 1``)."""
    part = data.train if split == "train" else data.test
    if kind == "oracle":
        return part["profile_oracle"][:, None, :]
    return part["profile_deployable"]


def delay_inputs(data: SystemData, kind: str, split: str) -> np.ndarray:
    """Return the delay vector ``X_t`` ``(n, r, D)``, clean or noisy."""
    part = data.train if split == "train" else data.test
    if kind == "oracle":
        return part["delay_clean"][:, None, :]
    return part["delay_eval"]


def swap_inputs(data: SystemData, column: int, split: str) -> np.ndarray:
    """Return the oracle profile with one coordinate replaced by its estimate.

    The result has one row for each draw ``(n, E, 4)``.
    """
    oracle = profile_inputs(data, "oracle", split)
    deployable = profile_inputs(data, "deployable", split)
    out = np.repeat(oracle, deployable.shape[1], axis=1)
    out[..., column] = deployable[..., column]
    return out


def input_sets(
    data: SystemData, kind: str, split: str
) -> dict[str, np.ndarray]:
    """Return each learned input set of a profile, keyed by name.

    The sets are the 15 non-empty subsets of conditions (by their letters),
    ``X`` (the delay vector) and ``X+F`` (the delay vector and the profile).
    """
    profile = profile_inputs(data, kind, split)
    delay = delay_inputs(data, kind, split)
    sets = {subset_key(s): profile[..., list(s)] for s in SUBSETS[1:]}
    sets["X"] = delay
    sets["X+F"] = np.concatenate(
        [delay, np.broadcast_to(profile, (*delay.shape[:2], 4))], axis=-1
    )
    return sets


def _alloc_aux(target: Allocation) -> dict[str, np.ndarray]:
    """Return the auxiliary arrays of the allocation losses."""
    return {"kappa": target.kappa, "u": target.u, "w_star": target.w_star}


def allocation_jobs(
    data: SystemData, column: int, kind: str, train: Allocation
) -> dict[str, FitJob]:
    """Return the allocation fits of one horizon and profile, for A and D.

    For each input set, the jobs are ``A/<set>`` and ``W/<set>``. Both fit
    ``u``. ``A/<set>`` has the weight ``kappa / mean kappa`` and the loss
    ``kappa_excess``. ``W/<set>`` has unit weights and ``unit_excess``. The
    deployable profile adds the four swap hybrids ``A/swap-<X>`` for D.
    """
    order = data.train["state_index"]
    weight = train.kappa / train.kappa.mean()
    everywhere = np.ones(len(train.u), bool)
    jobs = {}
    sets = input_sets(data, kind, "train")
    tests = input_sets(data, kind, "test")
    if kind == "deployable":
        for j, name in enumerate(CONDITIONS):
            sets[f"swap-{name}"] = swap_inputs(data, j, "train")
            tests[f"swap-{name}"] = swap_inputs(data, j, "test")
    for name, x in sets.items():
        jobs[f"A/{name}"] = FitJob(
            "regression",
            x,
            train.u,
            weight,
            everywhere,
            order,
            tests[name],
            "kappa_excess",
            _alloc_aux(train),
        )
        if not name.startswith("swap"):
            jobs[f"W/{name}"] = FitJob(
                "regression",
                x,
                train.u,
                None,
                everywhere,
                order,
                tests[name],
                "unit_excess",
                _alloc_aux(train),
            )
    return jobs


def _logit(u: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """Return ``logit u`` on the rows, and 0 elsewhere (``u = 0.5`` there)."""
    inner = np.where(rows, u, 0.5)
    return np.log(inner / (1.0 - inner))


def pair_constraints() -> dict[str, list[list[int]] | None]:
    """Return the ``interaction_cst`` of B: additive, each pair, and none.

    Key "full" has no constraint.
    """
    out: dict[str, list[list[int]] | None] = {
        "add": [[0], [1], [2], [3]],
    }
    for j, k in PAIRS:
        rest = [[c] for c in range(4) if c not in (j, k)]
        out[CONDITIONS[j] + CONDITIONS[k]] = [[j, k], *rest]
    out["full"] = None
    return out


def pair_jobs(base: FitJob, full: bool = True) -> dict[str, FitJob]:
    """Return the B variants of a base job: additive, six pairs, and full.

    The full variant is left out if ``full`` is False. Only the full variant
    keeps ``h2_sample``.
    """
    out = {}
    for name, cst in pair_constraints().items():
        if name == "full" and not full:
            continue
        job = FitJob(**{**base.__dict__, "cst": cst})
        if name != "full":
            job.h2_sample = None
        out[name] = job
    return out


def interaction_parts(
    data: SystemData,
    column: int,
    kind: str,
    train: Allocation,
    test: Allocation,
) -> dict[str, tuple[FitJob, np.ndarray, str]]:
    """Return the base jobs of B for allocation.

    The result maps each part to (job, test mask, loss):

    * ``logit``: logit ``u`` on interior states, with the squared loss.
    * ``zero``: ``1{w* = 0}``, with the log loss.
    * ``one``: ``1{w* = 1}``, only if its test share is above 5%.
    * ``decision``: kappa-weighted ``u``. On this scale, R x O is expected to
      interact through the link alone, not through a mechanism.
    """
    order = data.train["state_index"]
    x = profile_inputs(data, kind, "train")
    x_test = profile_inputs(data, kind, "test")
    interior = (train.u > 0.0) & (train.u < INTERIOR_LIMIT)
    interior_test = (test.u > 0.0) & (test.u < INTERIOR_LIMIT)
    everywhere = np.ones(len(train.u), bool)
    sample = x_test[
        np.linspace(
            0, len(x_test) - 1, min(INTERACTION_SAMPLE, len(x_test))
        ).astype(int),
        0,
        :,
    ]
    y_logit = _logit(train.u, interior)
    parts = {
        "logit": (
            FitJob(
                "regression",
                x,
                y_logit,
                None,
                interior,
                order,
                x_test,
                "squared",
                {"y": y_logit},
                h2_sample=sample,
            ),
            interior_test,
            "squared",
        ),
    }
    for name, flag, flag_test in (
        ("zero", train.u <= 0.0, test.u <= 0.0),
        ("one", train.u >= INTERIOR_LIMIT, test.u >= INTERIOR_LIMIT),
    ):
        if name == "one" and flag_test.mean() <= INDICATOR_SHARE:
            continue
        y = flag.astype(float)
        parts[name] = (
            FitJob(
                "classifier",
                x,
                y,
                None,
                everywhere,
                order,
                x_test,
                "log_loss",
                {"y": y},
            ),
            np.ones(len(test.u), bool),
            "log_loss",
        )
    weight = train.kappa / train.kappa.mean()
    parts["decision"] = (
        FitJob(
            "regression",
            x,
            train.u,
            weight,
            everywhere,
            order,
            x_test,
            "kappa_excess",
            _alloc_aux(train),
        ),
        np.ones(len(test.u), bool),
        "kappa_excess",
    )
    return parts


def horizon_jobs(
    data: SystemData, kind: str, crossing: Crossing
) -> dict[str, FitJob]:
    """Return the quantile fits ``Q<tau>/<set>`` of the horizon.

    Each input set has one fit for each level. The deployable profile adds
    the four swap hybrids.
    """
    order = data.train["state_index"]
    cap = float(np.log(data.h_max))
    everywhere = np.ones(len(crossing.y), bool)
    sets = input_sets(data, kind, "train")
    tests = input_sets(data, kind, "test")
    if kind == "deployable":
        for j, name in enumerate(CONDITIONS):
            sets[f"swap-{name}"] = swap_inputs(data, j, "train")
            tests[f"swap-{name}"] = swap_inputs(data, j, "test")
    jobs = {}
    for name, x in sets.items():
        for tau in TAUS:
            jobs[f"Q{tau:g}/{name}"] = FitJob(
                "quantile",
                x,
                crossing.y,
                None,
                everywhere,
                order,
                tests[name],
                "pinball",
                {"y": crossing.y},
                tau=tau,
                cap=cap,
            )
    return jobs


def horizon_pair_base(
    data: SystemData, kind: str, crossing: Crossing
) -> FitJob:
    """Return the base median model of B for the horizon, on the log scale."""
    x_test = profile_inputs(data, kind, "test")
    sample = x_test[
        np.linspace(
            0, len(x_test) - 1, min(INTERACTION_SAMPLE, len(x_test))
        ).astype(int),
        0,
        :,
    ]
    return FitJob(
        "quantile",
        profile_inputs(data, kind, "train"),
        crossing.y,
        None,
        np.ones(len(crossing.y), bool),
        data.train["state_index"],
        x_test,
        "pinball",
        {"y": crossing.y},
        tau=0.5,
        cap=float(np.log(data.h_max)),
        h2_sample=sample,
    )


# Result rows of A, B and D.
def _setting_record(result: FitResult) -> dict:
    """Return the record of the selection of a fit."""
    return {
        "setting": result.setting,
        "cv_loss": result.cv_loss,
        "n_cv_fold_failed": result.n_fold_failed,
        "fit_failed": result.failed,
    }


def pair_rows(
    losses: dict[str, np.ndarray],
    index: np.ndarray,
    mask: np.ndarray | None = None,
) -> dict:
    """Return the statistics of B from the test losses of each state.

    ``losses`` has ``add``, the six pairs and, optionally, ``full``. For each
    pair, ``Delta = L(add) - L(pair)`` has its interval at ``1 - 0.05/6`` and
    its bootstrap p-value, with Holm over the six pairs. The loss ratio
    ``L(add) / L(pair)`` is read by the 1.05 table at the same level (math
    spec, section M-3). ``ceiling`` is ``L(add) - L(full)``, if ``full`` is
    given.

    The reading of each pair is one of these (addendum R1):

    * "interaction gain detected", if the Holm p-value is at most 0.05.
    * ``NO_GAIN``, if the upper bound of ``Delta`` is below 0. The overfit of
      the pair model is larger than any gain. This is not a negative
      interaction. A loss-ratio reading "lowers" gets the same words.
    * "no interaction gain detected", in all other cases.
    """
    level = 1.0 - 0.05 / len(PAIRS)
    rows = {}
    for j, k in PAIRS:
        name = CONDITIONS[j] + CONDITIONS[k]
        row = difference_row(
            losses["add"], losses[name], index, level, mask=mask
        )
        row["loss_ratio"] = ratio_row(
            losses["add"], losses[name], index, level, mask=mask
        )
        row["primary"] = name in PRIMARY_PAIRS
        rows[name] = row
    add_holm(rows)
    for row in rows.values():
        upper = row["ci"][1]
        if row["detected"]:
            row["reading"] = "interaction gain detected"
        elif upper is not None and upper < 0.0:
            row["reading"] = NO_GAIN
            if row["loss_ratio"].get("reading") == "lowers":
                row["loss_ratio"]["reading"] = NO_GAIN
        else:
            row["reading"] = "no interaction gain detected"
    out = {"pairs": rows, "level": level}
    if "full" in losses:
        out["ceiling"] = difference_row(
            losses["add"], losses["full"], index, SHAPLEY_LEVEL, mask=mask
        )
    out["loss_add"] = _mean(losses["add"], mask)
    return out


@dataclass
class Context:
    """Hold the shared state of the analysis of one system.

    Attributes
    ----------
    data : SystemData
        The dump of the system.
    index : np.ndarray
        The shared bootstrap index sets ``(B, n)``.
    """

    data: SystemData
    index: np.ndarray


def allocation_block(
    ctx: Context,
    column: int,
    kind: str,
    results: dict[str, FitResult],
    train: Allocation,
    test: Allocation,
) -> dict:
    """Return the A and D results for allocation at one horizon and profile.

    ``column`` is the index of the horizon in ``data.horizons``. ``results``
    maps the job keys of :func:`allocation_jobs` to their fits. ``train`` and
    ``test`` are the targets of the two splits. The result keeps the scores of
    each rule under ``_scores`` for :func:`gap_block`.
    """
    data, index = ctx.data, ctx.index
    constants = {
        "kappa": kappa_baseline(train.kappa, train.u),
        "unit": float(train.u.mean()),
    }
    scores, unit_scores = _allocation_scores(
        data, column, kind, results, test, constants
    )

    def n_eff_of(reference: str) -> tuple[float, float]:
        """Return the guard sizes with ``reference`` as the reference rule."""
        return guard_sizes(test.kappa, scores[reference].subst - test.v_star)

    u_a, u_b = (
        np.clip(_u_half(data.test, data, column, tag), 0, 1)
        for tag in ("A", "B")
    )
    oracle_mc = test.kappa * (u_a - u_b) ** 2 / 4.0
    constant = scores["none"]
    return {
        "horizon": data.horizon_label(int(data.horizons[column])),
        "profile": kind,
        "scoring": "moment form" if kind == "oracle" else "realized per draw",
        "n_states": len(test.u),
        "n_eff_kappa": kish_size(test.kappa),
        "n_eff_constant_excess": kish_size(constant.subst - test.v_star),
        "constant_weight": constants,
        "share_u_below_0": float(np.mean(test.u <= 0.0)),
        "share_u_above_1": float(np.mean(test.u >= 1.0)),
        "n_curvature_floor": test.n_floor + train.n_floor,
        "oracle_mc_bias_over_constant_excess": float(
            oracle_mc.mean() / constant.excess.mean()
        ),
        "subsets": _subset_rows(
            scores, unit_scores, _fit_records(results), index, n_eff_of
        ),
        "drop_one": _allocation_drops(scores, unit_scores, index, n_eff_of),
        "shapley_L_A": shapley_rows(
            {s: scores[subset_key(s)].mse for s in SUBSETS}, index
        ),
        "shapley_L_w": shapley_rows(
            {s: unit_scores[subset_key(s)].excess_w for s in SUBSETS}, index
        ),
        "ladder": _allocation_ladder(ctx, kind, scores, n_eff_of, column),
        "dependence_bias": (
            _dependence_rows(ctx, column, scores)
            if kind == "deployable"
            else {}
        ),
        "_scores": scores,
    }


def _test_moments(
    data: SystemData, column: int, suffix: str = ""
) -> tuple[np.ndarray, ...]:
    """Return ``(E_C, E_P, C)`` of the test states at one horizon column."""
    step = data.horizons[column] - 1
    return tuple(
        data.test[f"{k}{suffix}"][:, step] for k in ("E_C", "E_P", "C")
    )


def _test_errors(
    data: SystemData, column: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-draw CP and PLP test errors at one horizon column."""
    t = data.test
    return t["cp_err"][:, :, column], t["plp_err"][:, :, column]


def _allocation_scores(
    data: SystemData,
    column: int,
    kind: str,
    results: dict[str, FitResult],
    test: Allocation,
    constants: dict[str, float],
) -> tuple[dict[str, AllocScore], dict[str, AllocScore]]:
    """Score every allocation model on the test states.

    The first item holds the ``L_A`` fits, the constant, the separation
    formula and the stored rules. The second item holds the ``L_w`` fits.
    """
    realized = kind == "deployable"
    moments = _test_moments(data, column)
    errors = _test_errors(data, column) if realized else None
    shape = (len(test.u), 1 if kind == "oracle" else data.n_draws)

    def score(pred: np.ndarray) -> AllocScore:
        """Score the weights ``pred`` on the test states."""
        return score_allocation(pred, test, moments, errors)

    scores = {"none": score(np.full(shape, constants["kappa"]))}
    unit_scores = {"none": score(np.full(shape, constants["unit"]))}
    for key, result in results.items():
        family, name = key.split("/", 1)
        target = scores if family == "A" else unit_scores
        target[name] = score(result.pred)
    scores["separation"] = score(
        separation_weight(profile_inputs(data, kind, "test"))
    )
    if realized:
        for rule in ("A2", "A3", "A4"):
            scores[f"{rule} (stored)"] = score(
                data.test[f"{rule.lower()}_weight"][:, :, column]
            )
        if column == data.ref_index:
            scores["A5 (stored)"] = score(data.test["a5_weight_href"])
    return scores, unit_scores


def _fit_records(results: dict[str, FitResult]) -> dict[str, dict]:
    """Return the chosen settings per input set, by loss family."""
    records: dict[str, dict] = {}
    for key, result in results.items():
        family, name = key.split("/", 1)
        records.setdefault(name, {})[family] = _setting_record(result)
    return records


def _subset_rows(
    scores: dict[str, AllocScore],
    unit_scores: dict[str, AllocScore],
    records: dict[str, dict],
    index: np.ndarray,
    n_eff_of: Callable[[str], tuple[float, float]],
) -> dict[str, dict]:
    """Return the losses of every condition subset, beside the separation."""
    baseline, separation = scores["none"], scores["separation"]
    rows = {}
    for s in SUBSETS:
        key = subset_key(s)
        sc, usc = scores[key], unit_scores[key]
        rows[key] = {
            "mse": float(sc.mse.mean()),
            "L_A": float(sc.excess.mean()),
            "L_w": float(usc.excess_w.mean()),
            "n_pred_clipped": sc.n_clipped,
            "n_pred_clipped_w": usc.n_clipped,
            "fit": records.get(key, {"A": "closed form", "W": "closed form"}),
            "G": ratio_row(
                baseline.excess - sc.excess,
                baseline.excess,
                index,
                SHAPLEY_LEVEL,
                read=False,
            ),
            "mse_vs_separation": ratio_row(
                sc.mse,
                separation.mse,
                index,
                SHAPLEY_LEVEL,
                n_eff=n_eff_of("separation"),
            ),
        }
    return rows


def _allocation_drops(
    scores: dict[str, AllocScore],
    unit_scores: dict[str, AllocScore],
    index: np.ndarray,
    n_eff_of: Callable[[str], tuple[float, float]],
) -> dict[str, dict]:
    """Return the loss of dropping each condition from the full model."""
    level = 1.0 - 0.05 / len(CONDITIONS)
    full_key = subset_key(FULL)
    full, unit_full = scores[full_key], unit_scores[full_key]
    drop = {}
    for j, name in enumerate(CONDITIONS):
        key = subset_key(tuple(c for c in FULL if c != j))
        without, unit_without = scores[key], unit_scores[key]
        drop[name] = {
            **difference_row(without.mse, full.mse, index, level),
            "mse_ratio": ratio_row(
                without.mse, full.mse, index, level, n_eff=n_eff_of(full_key)
            ),
            "excess_ratio": ratio_row(
                without.excess, full.excess, index, level, read=False
            ),
            "L_w_ratio": ratio_row(
                unit_without.excess_w,
                unit_full.excess_w,
                index,
                level,
                read=False,
            ),
        }
    add_holm(drop)
    return drop


def _dependence_rows(
    ctx: Context, column: int, scores: dict[str, AllocScore]
) -> dict[str, dict]:
    """Return the dependence bias of every deployable model."""
    data = ctx.data
    halves = tuple(_test_moments(data, column, f"_{tag}") for tag in ("A", "B"))
    return {
        name: dependence_bias(
            sc.weight,
            _test_errors(data, column),
            _test_moments(data, column),
            halves,
            data.half_sizes,
            ctx.index,
        )
        for name, sc in scores.items()
    }


def _u_half(t: dict, data: SystemData, column: int, tag: str) -> np.ndarray:
    """Return ``u`` at one horizon from the moments of one half of the draws."""
    h = data.horizons[column] - 1
    return allocation_targets(
        t[f"E_C_{tag}"][:, h], t[f"E_P_{tag}"][:, h], t[f"C_{tag}"][:, h]
    ).u


ALLOCATION_RUNGS: dict[str, tuple[str, ...]] = {
    "oracle": (
        "none",
        "separation",
        "RO",
        "R",
        "O",
        "I",
        "N",
        "ROIN",
        "X",
        "X+F",
    ),
    "deployable": (
        "none",
        "A2 (stored)",
        "separation",
        "A4 (stored)",
        "RO",
        "R",
        "O",
        "I",
        "N",
        "ROIN",
        "X",
        "A3 (stored)",
        "X+F",
    ),
}
"""Rungs of the D ladder of allocation, simplest first.

See the phase J plan, section 4.D.
"""


def _allocation_ladder(
    ctx: Context, kind: str, scores: dict, n_eff_of, column: int
) -> dict:
    """Return the D ladder of allocation: each rung against the full profile.

    Stored A5 is inserted before the full profile if it exists. Each rung is
    also compared with the rung below it.
    """
    index = ctx.index
    rungs = [k for k in ALLOCATION_RUNGS[kind] if k in scores]
    if kind == "deployable" and "A5 (stored)" in scores:
        rungs.insert(rungs.index("ROIN"), "A5 (stored)")
    full = "ROIN"
    family = [k for k in rungs if k != full]
    level = 1.0 - 0.05 / len(family)
    vs_full = {}
    for name in family:
        row = difference_row(scores[name].mse, scores[full].mse, index, level)
        row["mse_ratio"] = ratio_row(
            scores[name].mse,
            scores[full].mse,
            index,
            level,
            n_eff=n_eff_of(full),
        )
        row["excess_ratio"] = ratio_row(
            scores[name].excess, scores[full].excess, index, level, read=False
        )
        vs_full[name] = row
    add_holm(vs_full)
    vs_below = {}
    for below, name in zip(rungs[:-1], rungs[1:]):
        vs_below[f"{below} -> {name}"] = ratio_row(
            scores[below].mse,
            scores[name].mse,
            index,
            SHAPLEY_LEVEL,
            n_eff=n_eff_of(name),
        )
    return {
        "rungs": rungs,
        "level": level,
        "vs_full": vs_full,
        "vs_below": vs_below,
        "mse": {k: float(scores[k].mse.mean()) for k in rungs},
        "L_A": {k: float(scores[k].excess.mean()) for k in rungs},
    }


def gap_block(ctx: Context, oracle: dict, deployable: dict) -> dict:
    """Return the theory and estimation gaps of allocation at one horizon (D).

    The theory gap ``L_A(oracle F)`` is an upper bound on what exact
    conditions leave. It is the floor of Theorem P3
    (proposal_and_methods_v3.md) plus the error of the learner (math spec,
    section M-2, rule 3). The estimation gap is ``L_A(deployable F) -
    L_A(oracle F)``. For each condition, a hybrid estimates only that one
    coordinate.
    """
    index = ctx.index
    o, d = oracle["_scores"], deployable["_scores"]
    full = "ROIN"
    out = {
        "theory_gap_upper_bound": estimate_row(o[full].excess, index),
        "estimation_gap": estimate_row(d[full].excess - o[full].excess, index),
        "by_condition": {},
    }
    for name in CONDITIONS:
        key = f"swap-{name}"
        if key in d:
            out["by_condition"][name] = estimate_row(
                d[key].excess - o[full].excess, index
            )
    return out


def horizon_block(
    ctx: Context,
    kind: str,
    results: dict[str, FitResult],
    train: Crossing,
    test: Crossing,
) -> dict:
    """Return the A and D results for the horizon decision on one profile.

    ``results`` maps the job keys of :func:`horizon_jobs` to their fits.
    ``train`` and ``test`` are the crossings of the two splits. The result
    keeps the pinball losses under ``_pinball`` for
    :func:`horizon_gap_block`.
    """
    data, index = ctx.data, ctx.index
    cap = float(np.log(data.h_max))
    preds, counts = _fitted_quantiles(results, cap)
    r = 1 if kind == "oracle" else data.n_draws
    preds["none"] = np.broadcast_to(
        np.quantile(train.y, TAUS), (len(test.y), r, 3)
    ).copy()
    counts["none"] = {"n_crossed": 0, "n_capped": 0, "fit": "closed form"}
    preds["lyapunov"], counts["lyapunov"], t0_test = _lyapunov_quantiles(
        data, kind, train, cap
    )
    c_row = _concordance_rows(data, test, index)
    pin = {k: pinball(test.y, v[..., 1], 0.5) for k, v in preds.items()}
    return {
        "profile": kind,
        "target": "Y = ln min(T_c, H_max), oracle hybrid at theta",
        "n_states": len(test.y),
        "n_censored": int((~test.event).sum()),
        "share_censored": float(np.mean(~test.event)),
        "rows": {
            name: {
                "pinball_0.5": float(pin[name].mean()),
                "c_index": c_row(q[..., 1]),
                "coverage": {
                    f"{tau:g}": coverage(test.y, test.event, q[..., i], cap)
                    for i, tau in enumerate(TAUS)
                },
                "coverage_80": interval_coverage(
                    test.y, test.event, q[..., 0], q[..., 2], cap
                ),
                **counts[name],
            }
            for name, q in preds.items()
        },
        # Undefined form: T0 = inf, ties count 1/2.
        "lyapunov_rank": c_row(t0_test),
        "drop_one": _pinball_rows(
            pin,
            {
                name: subset_key(tuple(c for c in FULL if c != j))
                for j, name in enumerate(CONDITIONS)
            },
            index,
            1.0 - 0.05 / len(CONDITIONS),
        ),
        "shapley_pinball": shapley_rows(
            {s: pin[subset_key(s)] for s in SUBSETS}, index
        ),
        "ladder": _horizon_ladder(pin, index),
        "_pinball": pin,
    }


def _fitted_quantiles(
    results: dict[str, FitResult], cap: float
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Return the ordered, capped quantiles of every fit, with counts."""
    preds: dict[str, np.ndarray] = {}
    counts: dict[str, dict] = {}
    for name in sorted({k.split("/", 1)[1] for k in results}):
        fits = {tau: results[f"Q{tau:g}/{name}"] for tau in TAUS}
        ordered, crossed = rearrange(
            np.stack([fit.pred for fit in fits.values()], axis=-1)
        )
        preds[name] = np.minimum(ordered, cap)
        counts[name] = {
            "n_crossed": crossed,
            "n_capped": int(np.sum(ordered > cap)),
            "fit": {
                f"{tau:g}": _setting_record(fit) for tau, fit in fits.items()
            },
        }
    return preds, counts


def _lyapunov_quantiles(
    data: SystemData, kind: str, train: Crossing, cap: float
) -> tuple[np.ndarray, dict, np.ndarray]:
    """Return the Lyapunov-time quantiles (M-5), their counts and ``T0``.

    The rule has six constants and no fitted function of the profile: the
    residual quantiles where ``T0`` is defined, and the target quantiles where
    it is not. ``T0`` (steps) is the one of the test states.
    """
    (t0_train, ok_train), (t0_test, ok_test) = (
        lyapunov_horizon(
            profile_inputs(data, kind, split),
            data.noise,
            data.theta,
            data.steps_per_lt,
        )
        for split in ("train", "test")
    )
    y_rows = np.broadcast_to(train.y[:, None], ok_train.shape)
    residual = np.quantile(y_rows[ok_train] - np.log(t0_train[ok_train]), TAUS)
    undefined = np.quantile(
        y_rows[~ok_train] if (~ok_train).any() else train.y, TAUS
    )
    ordered, crossed = rearrange(
        np.where(
            ok_test[..., None],
            np.log(np.where(ok_test, t0_test, 1.0))[..., None] + residual,
            undefined,
        )
    )
    counts = {
        "n_crossed": crossed,
        "n_capped": int(np.sum(ordered > cap)),
        "n_undefined_train": int((~ok_train).sum()),
        "n_undefined_test": int((~ok_test).sum()),
        "fit": "6 constants",
    }
    return np.minimum(ordered, cap), counts, t0_test


def _concordance_rows(
    data: SystemData, test: Crossing, index: np.ndarray
) -> Callable[[np.ndarray], dict]:
    """Return the function that gives the C-index row of a horizon score.

    The comparable pairs and their resampled totals are computed once, because
    every score shares them.
    """
    comparable = comparable_pairs(np.minimum(test.T_c, data.h_max), test.event)
    count_matrix = _count_matrix(index, len(test.y))

    def resampled_total(pairs: np.ndarray) -> np.ndarray:
        """Return the pair total of each bootstrap resample."""
        return np.einsum(
            "bi,ij,bj->b", count_matrix, pairs, count_matrix, optimize=True
        )

    totals = resampled_total(comparable.astype(float))

    def c_row(score: np.ndarray) -> dict:
        """Return Harrell's C of a score, with its bootstrap interval."""
        k = concordance_matrix(score) * comparable
        point = (
            float(k.sum() / comparable.sum())
            if comparable.any()
            else float("nan")
        )
        values = _ratio(resampled_total(k), totals)
        row = {"c_index": _finite(point), **_interval(values, SHAPLEY_LEVEL)}
        row.pop("ci_raw")
        return row

    return c_row


def _pinball_rows(
    pin: dict[str, np.ndarray],
    rivals: dict[str, str],
    index: np.ndarray,
    level: float,
) -> dict[str, dict]:
    """Compare the pinball loss of each rival with the full model's.

    ``rivals`` maps the name of a row to the key of its loss in ``pin``. The
    rows carry Holm-adjusted p values.
    """
    full = pin[subset_key(FULL)]
    rows = {
        name: {
            **difference_row(pin[key], full, index, level),
            "pinball_ratio": ratio_row(pin[key], full, index, level),
        }
        for name, key in rivals.items()
    }
    add_holm(rows)
    return rows


def _horizon_ladder(pin: dict[str, np.ndarray], index: np.ndarray) -> dict:
    """Return the ladder of horizon models, against the full one and below."""
    full_key = subset_key(FULL)
    order = ("none", "lyapunov", "RO", *CONDITIONS, full_key, "X", "X+F")
    rungs = [k for k in order if k in pin]
    family = [k for k in rungs if k != full_key]
    level = 1.0 - 0.05 / len(family)
    return {
        "rungs": rungs,
        "level": level,
        "vs_full": _pinball_rows(pin, {k: k for k in family}, index, level),
        "vs_below": {
            f"{a} -> {b}": ratio_row(pin[a], pin[b], index, SHAPLEY_LEVEL)
            for a, b in zip(rungs[:-1], rungs[1:])
        },
    }


def _count_matrix(index: np.ndarray, n: int) -> np.ndarray:
    """Return how often each state occurs in each resample, ``(B, n)``."""
    out = np.zeros((len(index), n))
    rows = np.repeat(np.arange(len(index)), index.shape[1])
    np.add.at(out, (rows, index.ravel()), 1.0)
    return out


def horizon_gap_block(ctx: Context, oracle: dict, deployable: dict) -> dict:
    """Return the theory and estimation gaps of the horizon (pinball loss)."""
    index = ctx.index
    o, d = oracle["_pinball"], deployable["_pinball"]
    out = {
        "theory_pinball_upper_bound": estimate_row(o["ROIN"], index),
        "estimation_gap": estimate_row(d["ROIN"] - o["ROIN"], index),
        "by_condition": {},
    }
    for name in CONDITIONS:
        key = f"swap-{name}"
        if key in d:
            out["by_condition"][name] = estimate_row(d[key] - o["ROIN"], index)
    return out


# Analysis of one system.
Mapper = Callable[[Callable, Iterable], Iterable]
"""Type of a ``map``-like executor, such as the ``map`` of a process pool."""


def analyze_system(
    data: SystemData,
    seed: int,
    *,
    n_resamples: int,
    block: int,
    mapper: Mapper = map,
    grid: tuple[Setting, ...] = GRID,
    profiles: tuple[str, ...] = PROFILES,
) -> dict:
    """Compute experiments A, B and D for one system of one run.

    Parameters
    ----------
    data : SystemData
        The dump of the system.
    seed : int
        The master seed of the run (``config.seed``). It sets the bootstrap
        stream (:func:`bootstrap_generator`) and the scikit-learn seed.
    n_resamples, block : int
        Number of bootstrap resamples and block length, from the run.
    mapper : callable, optional
        ``map``-like executor of :func:`run_job`.
    grid : tuple[Setting, ...], optional
        Settings of the learner.
    profiles : tuple[str, ...], optional
        Profiles to analyze.

    Returns
    -------
    dict
        ``label``, ``checks``, ``allocation``, ``interactions``, ``gaps`` and
        ``horizon``. ``checks`` has the stored-score check and the ``T_c``
        counts.

    Raises
    ------
    ValueError
        If the recomputed horizon differs from ``split/T``, or if
        ``ceil(T_c)`` differs from ``T``.
    """
    learner = Learner(seed=seed, grid=grid)
    index = resample_indices(
        len(data.test["T"]),
        n_resamples,
        block,
        bootstrap_generator(seed, data.system),
    )
    ctx = Context(data, index)
    crossings = {
        part: _checked_crossing(data, part) for part in ("train", "test")
    }
    targets = {
        column: tuple(
            allocation_targets(
                *(split[k][:, h - 1] for k in ("E_C", "E_P", "C"))
            )
            for split in (data.train, data.test)
        )
        for column, h in enumerate(data.horizons)
    }
    jobs, parts_meta = _system_jobs(data, profiles, targets, crossings["train"])
    keys = list(jobs)
    results = dict(
        zip(keys, mapper(run_job, [(jobs[k], learner) for k in keys]))
    )
    decisions, checks = _decision_records(
        ctx, profiles, targets, results, parts_meta
    )
    return {
        "label": LABEL.format(seed_id=data.seed_id),
        "system": data.system,
        "seed_id": data.seed_id,
        "n_resamples": n_resamples,
        "block": block,
        "grid": [s.__dict__ for s in grid],
        "checks": {
            "f1_state_mse": check_stored_scores(data),
            "crossing_time": {
                **{
                    part: {
                        "n_first_step": cross.n_first_step,
                        "n_exact_theta": cross.n_exact_theta,
                    }
                    for part, cross in crossings.items()
                },
                "ceil_T_c_equals_T": True,
            },
            **checks,
        },
        **decisions,
        **_horizon_records(ctx, profiles, crossings, results),
    }


def _checked_crossing(data: SystemData, part: str) -> Crossing:
    """Return the oracle crossing times of one split, checked with the dump.

    Raises
    ------
    ValueError
        If the horizon differs from the dumped one, or ``ceil(T_c)`` from
        ``T`` where ``theta`` is not met exactly.
    """
    split = getattr(data, part)
    cross = crossing_time(
        split["E_C"], split["E_P"], split["C"], data.noise, data.theta
    )
    if not np.array_equal(cross.T, split["T"]) or not (
        np.array_equal(~cross.event, split["T_censored"])
    ):
        raise ValueError(f"{part}: the recomputed horizon differs from split/T")
    check = np.isfinite(cross.T_c) & ~cross.exact
    if np.any(np.ceil(cross.T_c[check]) != cross.T[check]):
        raise ValueError("ceil(T_c) differs from T")
    return cross


def _system_jobs(
    data: SystemData,
    profiles: tuple[str, ...],
    targets: dict[int, tuple[Allocation, Allocation]],
    train_cross: Crossing,
) -> tuple[dict[tuple, FitJob], dict[tuple, tuple[np.ndarray, str]]]:
    """Return every fit of one system, keyed by its place in the record.

    The second item gives the test mask and the loss of each interaction part.
    """
    jobs: dict[tuple, FitJob] = {}
    parts_meta: dict[tuple, tuple[np.ndarray, str]] = {}
    for column, (tr, te) in targets.items():
        for kind in profiles:
            for key, job in allocation_jobs(data, column, kind, tr).items():
                jobs[("alloc", column, kind, key)] = job
            for part, (base, mask, loss) in interaction_parts(
                data, column, kind, tr, te
            ).items():
                parts_meta[(column, kind, part)] = (mask, loss)
                variants = pair_jobs(base, full=part != "decision")
                for name, job in variants.items():
                    jobs[("pair", column, kind, part, name)] = job
    for kind in profiles:
        for key, job in horizon_jobs(data, kind, train_cross).items():
            jobs[("horizon", kind, key)] = job
        for name, job in pair_jobs(
            horizon_pair_base(data, kind, train_cross)
        ).items():
            jobs[("pair", "horizon", kind, "median", name)] = job
    return jobs, parts_meta


def _decision_records(
    ctx: Context,
    profiles: tuple[str, ...],
    targets: dict[int, tuple[Allocation, Allocation]],
    results: dict[tuple, FitResult],
    parts_meta: dict[tuple, tuple[np.ndarray, str]],
) -> tuple[dict[str, dict], dict[str, float]]:
    """Return the allocation, interaction and gap records per horizon.

    The second item holds the largest difference of the separation weight from the
    stored A4 weight at ``H_ref``, if the deployable profile is analyzed.
    """
    data = ctx.data
    out: dict[str, dict] = {"allocation": {}, "interactions": {}, "gaps": {}}
    checks: dict[str, float] = {}
    for column, (tr, te) in targets.items():
        label = str(int(data.horizons[column]))
        blocks = {}
        for kind in profiles:
            mine = {
                key[3]: res
                for key, res in results.items()
                if key[:3] == ("alloc", column, kind)
            }
            blocks[kind] = allocation_block(ctx, column, kind, mine, tr, te)
        out["interactions"][label] = {
            kind: _interaction_record(
                ctx, results, column, kind, parts_meta, te
            )
            for kind in profiles
        }
        if set(profiles) == set(PROFILES):
            out["gaps"][label] = gap_block(
                ctx, blocks["oracle"], blocks["deployable"]
            )
        if column == data.ref_index and "deployable" in blocks:
            sep = blocks["deployable"]["_scores"]["separation"].weight
            stored = data.test["a4_weight"][:, :, column]
            checks["separation_vs_stored_A4_max_abs"] = float(
                np.max(np.abs(sep - stored))
            )
        for kind in profiles:
            blocks[kind].pop("_scores")
        out["allocation"][label] = blocks
    return out, checks


def _horizon_records(
    ctx: Context,
    profiles: tuple[str, ...],
    crossings: dict[str, Crossing],
    results: dict[tuple, FitResult],
) -> dict[str, dict]:
    """Return the horizon-decision record per profile, and their gaps."""
    cap = float(np.log(ctx.data.h_max))
    blocks = {}
    for kind in profiles:
        mine = {
            key[2]: res
            for key, res in results.items()
            if key[:2] == ("horizon", kind)
        }
        blocks[kind] = horizon_block(
            ctx, kind, mine, crossings["train"], crossings["test"]
        )
        pairs = {
            key[4]: res
            for key, res in results.items()
            if key[:4] == ("pair", "horizon", kind, "median")
        }
        losses = {
            name: pinball(crossings["test"].y, np.minimum(res.pred, cap), 0.5)
            for name, res in pairs.items()
        }
        blocks[kind]["interactions"] = {
            **pair_rows(losses, ctx.index),
            "friedman_h2_full": pairs["full"].h2,
        }
    out = {"horizon": blocks}
    if set(profiles) == set(PROFILES):
        out["horizon_gaps"] = horizon_gap_block(
            ctx, blocks["oracle"], blocks["deployable"]
        )
    for block in blocks.values():
        block.pop("_pinball")
    return out


def _interaction_record(
    ctx: Context,
    results: dict,
    column: int,
    kind: str,
    parts_meta: dict,
    test: Allocation,
) -> dict:
    """Return the B results for allocation at one horizon and profile, by part.

    A part with a failed fit reads "undetermined", with the reason
    "single-class training set".
    """
    out = {}
    for (col, k, part), (mask, loss) in parts_meta.items():
        if col != column or k != kind:
            continue
        found = {
            key[4]: res
            for key, res in results.items()
            if key[:4] == ("pair", column, kind, part)
        }
        if any(res.failed for res in found.values()):
            out[part] = {
                "reading": "undetermined",
                "reason": "single-class training set",
            }
            continue
        aux = (
            {"y": _logit(test.u, mask)}
            if part == "logit"
            else (
                {"y": (test.u <= 0.0).astype(float)}
                if part == "zero"
                else (
                    {"y": (test.u >= INTERIOR_LIMIT).astype(float)}
                    if part == "one"
                    else _alloc_aux(test)
                )
            )
        )
        losses = {
            name: state_loss(loss, res.pred, aux) for name, res in found.items()
        }
        record = pair_rows(
            losses, ctx.index, mask=mask if part == "logit" else None
        )
        record["scale"] = {
            "logit": "logit u, interior states (primary)",
            "zero": "log-odds of 1{w* = 0}",
            "one": "log-odds of 1{w* = 1}",
            "decision": (
                "u scale, kappa-weighted (decision loss); R x O is expected "
                "here through the link, not a mechanism"
            ),
        }[part]
        record["settings"] = {n: r.setting for n, r in found.items()}
        if "full" in found:
            record["friedman_h2_full"] = found["full"].h2
        out[part] = record
    return out
