"""Fit the learned models of phase J, and choose their complexity."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import numpy as np
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)

from lpc.randomness import sklearn_seed
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS

N_FOLDS: int = 5
"""Number of inner cross-validation folds, contiguous in time order."""
PAIRS: tuple[tuple[int, int], ...] = tuple(combinations(range(4), 2))
"""The six pairs of condition indices of experiment B."""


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

Setting ``qn`` is ``noise_redundancy.qn_regressor``. The grid was fixed on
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
