"""Predict how the best CP weight of each state moves when a condition changes.

The study blends an analog forecaster (CP) and a physics-based forecaster
(PLP) as ``w e_C + (1 - w) e_P``. Here ``e_C`` and ``e_P`` are their errors.
The best weight ``w*`` is the minimizer ``u`` of the mean squared error over
noise draws, clipped to [0, 1] (Theorem P1, proposal_and_methods_v3.md).
A *condition* is a pair (noise level, library size). The *shift* of a state
is ``dw* = w*(modified) - w*(base)`` between two conditions. *Oracle* values
use the true state. *Deployable* values use only the observations.

The module computes the labels ``dw*`` and their standard errors. It fits
and scores matched predictors of ``dw*`` from the deployable profile of the
four local predictability conditions (LPC) and from the noisy delay vector
(empirical). See test T5c in docs/agent/notes/rq5/plan-t5cf.md, section 3.

Every number is a development estimate with a *reading*: fixed words for
its interval, not a pass or fail verdict. Its label is ``analysis.LABEL``
plus "provisional thresholds". Oracle data come only from
``store.read_oracle``, so they cannot enter a predictor.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path

import numpy as np

from lpcstudy.evaluation.clipping import DRAW_COUNTERS, ENTRY_COUNTERS
from lpc.randomness import make_rng
from lpcstudy.phase_j import analysis
from lpcstudy.phase_j import learner as phase_j_learner
from lpcstudy.rq5 import store
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.rq5.sweep import labeled_subset
from lpcstudy.sensitivity.ablation.readings import ratio_reading_reason
from lpcstudy.statistics.bootstrap import block_resample_indices
from lpcstudy.statistics.intervals import percentile_interval

# Smallest |dw*| that counts as a meaningful shift, in weight units
# (dimensionless).
DELTA = 0.10
# Other meaningful-shift thresholds, read as sensitivity rows (dimensionless).
SENSITIVITY_DELTAS = (0.05, 0.20)
# Label-noise guard (output keys "b1_*"): above this RMS standard error of
# dw*, the MAE ratio rows read "undetermined" (dimensionless).
GUARD_B1 = 0.05
# Length of a bootstrap block, in consecutive test states.
BLOCK = 5
# Number of bootstrap resamples.
RESAMPLES = 2000
# Confidence level of the bootstrap intervals (dimensionless).
LEVEL = 0.95
# Floor on the curvature before division, as in oracle.oracle_weight
# (squared error units).
KAPPA_FLOOR = 1e-300
# A curvature below this fraction of E_C + E_P flags the state as
# near-degenerate (dimensionless).
RELATIVE_FLOOR = 0.01
# Fewest meaningful test states for a determined ratio reading.
MIN_MEANINGFUL = 50
# Fewest true switches for a determined switch reading.
MIN_SWITCHES = 20
# Accepted range of SE(half the draws) / SE(all draws). The expected
# value is sqrt(2) (dimensionless).
SE_RATIO_BAND = (1.2, 1.7)
# Primary horizon H_ref, in steps (30 steps = 1 Lyapunov time).
REFERENCE_HORIZON = 30
# Number of draw groups G of the oracle moments.
GROUPS = 8
# Clip categories of a state, base then modified condition: I is interior
# (0 < u < 1), B is at a bound of [0, 1]. BB-same is at the same bound in
# both conditions, BB-cross at opposite bounds.
CATEGORIES = ("II", "IB", "BI", "BB-same", "BB-cross")
# Baseline and modified condition (noise as a fraction of sigma_x, library
# size in points) of each modification: a larger library, or more noise.
MODIFICATIONS = {
    "lib": (CellSpec("", 0.01, 10_000), CellSpec("", 0.01, 100_000)),
    "noise": (CellSpec("", 0.01, 10_000), CellSpec("", 0.02, 10_000)),
}
# Words of this test for each reading of ablation.ratio_reading_reason. The
# ratio is the MAE or MSE of a rival predictor over that of the LPC predictor.
WORDING = {
    "lowers": "empirical better",
    "negligible": "no practical difference",
    "small": "LPC better, small",
    "substantial": "LPC better, >= 5 % in MAE",
    "needed, size not determined": "LPC better, size undetermined",
    "undetermined": "undetermined",
}
# Predictor inputs: the deployable profile, the noisy delay vector, both
# together ("xf"), and the oracle profile (a reference, not deployable).
INPUT_SETS = ("lpc", "empirical", "xf", "oracle")
# Suffix of the development label of every result.
THRESHOLDS_NOTE = "provisional thresholds"


@dataclass(frozen=True)
class PairMoments:
    """Hold the three second moments of the errors that fix the best weight.

    The expectation ``E`` is the mean over the noise draws of a state.

    Attributes
    ----------
    sq_cp, sq_plp, cross : np.ndarray
        ``E[e_C^2]``, ``E[e_P^2]`` and ``E[e_C e_P]`` (squared error units).
        The shape is ``(n,)`` for ``n`` states, or ``(n, G)`` for ``G``
        groups of draws.
    """

    sq_cp: np.ndarray
    sq_plp: np.ndarray
    cross: np.ndarray


@dataclass(frozen=True)
class ShiftTargets:
    """Hold the oracle labels of one modification at one horizon.

    Each field has one value per state. Suffix ``_base`` is the baseline
    condition, suffix ``_mod`` the modified condition.

    Attributes
    ----------
    kappa_base, kappa_mod : np.ndarray
        Curvature ``kappa`` of the error quadratic (squared error units).
    u_base, u_mod : np.ndarray
        Unclipped minimizers ``u`` of the error quadratic (dimensionless).
    w_base, w_mod : np.ndarray
        Best weights ``w* = clip(u, 0, 1)`` (dimensionless).
    delta_w, delta_u : np.ndarray
        Shifts ``w_mod - w_base`` and ``u_mod - u_base`` (dimensionless).
    category : np.ndarray
        Clip category, as an index into ``CATEGORIES``.
    flagged : np.ndarray
        True if the curvature is near-degenerate in either condition.
    """

    kappa_base: np.ndarray
    kappa_mod: np.ndarray
    u_base: np.ndarray
    u_mod: np.ndarray
    w_base: np.ndarray
    w_mod: np.ndarray
    delta_w: np.ndarray
    delta_u: np.ndarray
    category: np.ndarray
    flagged: np.ndarray


def curvature_of(moments: PairMoments) -> np.ndarray:
    """Return the curvature ``kappa = E[(e_C - e_P)^2]`` (squared error units).

    The operations are those of ``weight.curvature``, so the result is the
    same bit for bit.
    """
    return moments.sq_cp + moments.sq_plp - 2.0 * moments.cross


def unclipped_weight(moments: PairMoments) -> tuple[np.ndarray, np.ndarray]:
    """Return the curvature and the unclipped minimizer ``u`` of one condition.

    Theorem P1 gives ``u = E[e_P (e_P - e_C)] / E[(e_C - e_P)^2]``. The
    arithmetic is that of ``weight.oracle_weight`` with ``clip=False``. The
    division uses the curvature floored at ``KAPPA_FLOOR``.
    """
    curv = curvature_of(moments)
    return curv, (moments.sq_plp - moments.cross) / np.maximum(curv, KAPPA_FLOOR)


def clip_category(u_base: np.ndarray, u_mod: np.ndarray) -> np.ndarray:
    """Return the clip category of each state as an index into ``CATEGORIES``.

    A state is at a bound if ``u <= 0`` (then ``w* = 0``) or ``u >= 1``
    (then ``w* = 1``). Otherwise it is interior. The categories are:

    * II: interior in both conditions.
    * IB: interior at baseline, at a bound after the modification.
    * BI: at a bound at baseline, interior after the modification.
    * BB-same: at the same bound in both conditions.
    * BB-cross: at opposite bounds.
    """
    low_base, high_base = u_base <= 0.0, u_base >= 1.0
    low_mod, high_mod = u_mod <= 0.0, u_mod >= 1.0
    bound_base, bound_mod = low_base | high_base, low_mod | high_mod
    code = np.zeros(u_base.shape, dtype=np.int64)
    code[~bound_base & bound_mod] = 1
    code[bound_base & ~bound_mod] = 2
    both = bound_base & bound_mod
    code[both & (low_base == low_mod)] = 3
    code[both & (low_base != low_mod)] = 4
    return code


def degenerate_flags(moments: PairMoments) -> np.ndarray:
    """Flag the states with a near-degenerate curvature in one condition.

    A state is flagged if ``kappa < 1e-300`` or if
    ``kappa / (E_C + E_P) < 0.01``. A state with ``E_C + E_P = 0`` is also
    flagged.
    """
    curv = curvature_of(moments)
    total = moments.sq_cp + moments.sq_plp
    relative = np.divide(
        curv, total, out=np.zeros_like(curv), where=total > 0.0
    )
    return (curv < KAPPA_FLOOR) | (relative < RELATIVE_FLOOR)


def shift_targets(base: PairMoments, modified: PairMoments) -> ShiftTargets:
    """Return the shift labels from the moments of the two conditions."""
    kappa_base, u_base = unclipped_weight(base)
    kappa_mod, u_mod = unclipped_weight(modified)
    w_base = np.clip(u_base, 0.0, 1.0)
    w_mod = np.clip(u_mod, 0.0, 1.0)
    return ShiftTargets(
        kappa_base=kappa_base,
        kappa_mod=kappa_mod,
        u_base=u_base,
        u_mod=u_mod,
        w_base=w_base,
        w_mod=w_mod,
        delta_w=w_mod - w_base,
        delta_u=u_mod - u_base,
        category=clip_category(u_base, u_mod),
        flagged=degenerate_flags(base) | degenerate_flags(modified),
    )


def combine_groups(values: np.ndarray) -> np.ndarray:
    """Return the mean over the group axis (axis 1) of equal-size groups.

    Raises
    ------
    ValueError
        If ``values`` has no axis 1, or axis 1 is empty.
    """
    if values.ndim < 2 or values.shape[1] < 1:
        raise ValueError("need a group axis of length >= 1")
    return values.mean(axis=1)


def combine_moments(groups: PairMoments) -> PairMoments:
    """Return the moments of all draws together from the moments per group."""
    return PairMoments(
        combine_groups(groups.sq_cp),
        combine_groups(groups.sq_plp),
        combine_groups(groups.cross),
    )


def _leave_out(groups: PairMoments) -> PairMoments:
    """Return, for each group ``g``, the moments of the other groups.

    The result has the shape ``(n, G)`` of the input. Column ``g`` is the
    mean over all groups except ``g``.

    Raises
    ------
    ValueError
        If there are fewer than 2 groups.
    """
    count = groups.sq_cp.shape[1]
    if count < 2:
        raise ValueError("a jackknife needs at least 2 groups")

    def drop(values: np.ndarray) -> np.ndarray:
        """Return the mean over the other groups, for each group."""
        return (values.sum(axis=1, keepdims=True) - values) / (count - 1)

    return PairMoments(drop(groups.sq_cp), drop(groups.sq_plp), drop(groups.cross))


def jackknife_se(base: PairMoments, modified: PairMoments) -> np.ndarray:
    """Return the paired leave-one-group-out jackknife standard error of dw*.

    Both conditions use the same noise draws (common random numbers). The
    jackknife deletes group ``g`` from both conditions together, so the
    shared noise cancels as it does in ``dw*``. With ``dw_(-g)`` the shift
    without group ``g``, ``SE = sqrt((G - 1) / G * sum_g (dw_(-g) - mean)^2)``.

    Parameters
    ----------
    base, modified : PairMoments
        Moments per group, shape ``(n, G)``, from the same draws.

    Returns
    -------
    np.ndarray
        Standard error of each state, shape ``(n,)`` (dimensionless).
    """
    _, u_base = unclipped_weight(_leave_out(base))
    _, u_mod = unclipped_weight(_leave_out(modified))
    shift = np.clip(u_mod, 0.0, 1.0) - np.clip(u_base, 0.0, 1.0)
    count = shift.shape[1]
    centered = shift - shift.mean(axis=1, keepdims=True)
    return np.sqrt((count - 1) / count * np.sum(centered**2, axis=1))


def label_noise_floor(se: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Return the label-noise floor ``mean(SE) * sqrt(2/pi)``.

    The floor is the MAE of a perfect predictor against noisy labels. The
    factor assumes a Gaussian label error. The shift has a heavy tail, so
    the floor is approximate. The mean is over ``mask``, or over all states
    if ``mask`` is None. The result is NaN if no state is selected.
    """
    chosen = se if mask is None else se[mask]
    return float(np.mean(chosen) * np.sqrt(2.0 / np.pi)) if chosen.size else np.nan


def label_noise_guard(se: np.ndarray, mask: np.ndarray | None = None) -> dict:
    """Return the label-noise guard: the RMS SE and if it is more than 0.05.

    The RMS is over ``mask``, or over all states if ``mask`` is None. The
    output keys are ``rms_se``, ``fires`` and ``n_states``.
    """
    chosen = se if mask is None else se[mask]
    rms = float(np.sqrt(np.mean(chosen**2))) if chosen.size else np.nan
    return {"rms_se": rms, "fires": bool(rms > GUARD_B1), "n_states": int(chosen.size)}


def se_ratio_check(
    se_half: np.ndarray, se_full: np.ndarray, mask: np.ndarray
) -> dict:
    """Compare the SE from half of the draws with the SE from all draws.

    The SE decreases as one over the square root of the draw count, so the
    expected ratio is sqrt(2). The function gives the median and the RMS
    of the ratio over the ``mask`` states with a nonzero ``se_full``. If
    either value is outside [1.2, 1.7], the label-noise guard is unreliable
    (key ``b1_unreliable``). With no such state, the guard is unreliable.
    """
    ok = mask & (se_full > 0.0)
    if not ok.any():
        return {"median": np.nan, "rms": np.nan, "b1_unreliable": True, "n_states": 0}
    ratio = se_half[ok] / se_full[ok]
    median, rms = float(np.median(ratio)), float(np.sqrt(np.mean(ratio**2)))
    low, high = SE_RATIO_BAND
    unreliable = not (low <= median <= high and low <= rms <= high)
    return {
        "median": median,
        "rms": rms,
        "b1_unreliable": bool(unreliable),
        "n_states": int(ok.sum()),
    }


def mean_abs_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the MAE of each state, ``mean_j |pred_ij - target_i|``.

    ``pred`` has shape ``(n, r)``: ``r`` predictions (rows) for each state.
    """
    return np.mean(np.abs(pred - target[:, None]), axis=1)


def mean_sq_error(pred: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Return the MSE of each state, ``mean_j (pred_ij - target_i)^2``.

    ``pred`` has shape ``(n, r)``: ``r`` predictions (rows) for each state.
    """
    return np.mean((pred - target[:, None]) ** 2, axis=1)


def direction_accuracy(
    pred: np.ndarray, target: np.ndarray, delta: float
) -> tuple[float, int]:
    """Return the fraction of meaningful states with the correct sign.

    A state is meaningful if ``|target| >= delta``. A predicted shift of
    exactly 0 counts as wrong. The second value is the number of meaningful
    states. With no meaningful state the fraction is NaN.
    """
    meaningful = np.abs(target) >= delta
    count = int(meaningful.sum())
    if count == 0:
        return float("nan"), 0
    hit = np.sign(pred[meaningful]) == np.sign(target[meaningful])
    return float(hit.mean()), count


def three_class(values: np.ndarray, delta: float) -> np.ndarray:
    """Return the class of each shift: -1 down, 0 none, or +1 up.

    A shift is down if it is ``<= -delta`` and up if it is ``>= delta``.
    """
    return np.where(values >= delta, 1, np.where(values <= -delta, -1, 0))


def macro_f1(true: np.ndarray, pred: np.ndarray) -> tuple[float, int]:
    """Return the macro F1 over the classes -1, 0, 1 and the classes left out.

    The macro F1 is the mean of the F1 score of each class. A class with no
    true member has no recall, so the mean leaves it out. The second value
    is the number of classes left out. A class with true members and no
    correct prediction scores 0. With no class left, the F1 is NaN.
    """
    scores = []
    for label in (-1, 0, 1):
        actual, called = true == label, pred == label
        if not actual.any():
            continue
        hits = int(np.sum(actual & called))
        denominator = int(actual.sum() + called.sum())
        scores.append(2.0 * hits / denominator)
    absent = 3 - len(scores)
    return (float(np.mean(scores)) if scores else float("nan")), absent


def switch_flags(
    w_base: np.ndarray, w_mod: np.ndarray, delta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Return the states that switch forecaster, and the states with a tie.

    The preferred forecaster is CP if the weight is above 0.5, and PLP if it
    is below. A state *switches* if the preference changes and
    ``|w_mod - w_base| >= delta``. A *tie* is a weight of exactly 0.5 in
    either condition. A tie never counts as a change of preference.
    """
    flips = ((w_base > 0.5) & (w_mod < 0.5)) | ((w_base < 0.5) & (w_mod > 0.5))
    return flips & (np.abs(w_mod - w_base) >= delta), (w_base == 0.5) | (w_mod == 0.5)


def switch_scores(true: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    """Return the F1 of the switch class and the balanced accuracy.

    The balanced accuracy is the mean of the recall and the specificity.
    Each score is NaN if it is not defined: F1 with no true and no predicted
    switch, balanced accuracy if all states are of one class.
    """
    hits = int(np.sum(true & pred))
    denominator = int(true.sum() + pred.sum())
    f1 = 2.0 * hits / denominator if denominator else float("nan")
    positives, negatives = int(true.sum()), int((~true).sum())
    if positives == 0 or negatives == 0:
        balanced = float("nan")
    else:
        recall = hits / positives
        specificity = int(np.sum(~true & ~pred)) / negatives
        balanced = 0.5 * (recall + specificity)
    return {"f1": f1, "balanced_accuracy": balanced}


def shift_metrics(
    pred_shift: np.ndarray,
    pred_base: np.ndarray,
    targets: ShiftTargets,
    delta: float = DELTA,
) -> dict[str, object]:
    """Return the errors and the classification scores of one predictor.

    Parameters
    ----------
    pred_shift, pred_base : np.ndarray
        Predicted shift and baseline weight of each state and draw ``(n, r)``.
        Only the switches use the baseline weight, clipped to [0, 1].
    targets : ShiftTargets
        Oracle labels of the same states.
    delta : float
        Smallest meaningful shift (dimensionless).

    Returns
    -------
    dict
        ``mae`` and ``mse`` of each state. From the mean over the draws:
        ``direction`` (accuracy, count), ``f1`` (macro F1, classes left out),
        ``switch`` (F1, balanced accuracy), the predicted ``switch_flags``
        and the ``classes``.
    """
    mean_shift = pred_shift.mean(axis=1)
    weight = np.clip(pred_base.mean(axis=1), 0.0, 1.0)
    true_switch, _ = switch_flags(targets.w_base, targets.w_mod, delta)
    pred_switch, _ = switch_flags(weight, weight + mean_shift, delta)
    classes = three_class(mean_shift, delta)
    return {
        "mae": mean_abs_error(pred_shift, targets.delta_w),
        "mse": mean_sq_error(pred_shift, targets.delta_w),
        "direction": direction_accuracy(mean_shift, targets.delta_w, delta),
        "f1": macro_f1(three_class(targets.delta_w, delta), classes),
        "switch": switch_scores(true_switch, pred_switch),
        "switch_flags": pred_switch,
        "classes": classes,
    }


@dataclass
class ShiftData:
    """Hold the data of one analysis: a system, a modification and a horizon.

    Attributes
    ----------
    targets : ShiftTargets
        Labels of all states, training and test.
    se : np.ndarray
        Paired jackknife SE of ``delta_w`` of each state (dimensionless).
    se_half : np.ndarray or None
        The same SE from the first half of the draw groups.
    is_test, order : np.ndarray
        True for a test state, and the time index of each state.
    inputs : dict[str, np.ndarray]
        Predictor inputs ``(n, r, p)``, ``p`` features, keys ``INPUT_SETS``.
    seed_id : str
        Development seed ID, for the label.
    fraction : float
        Fraction of the training states to use, the earliest in time order.
    """

    targets: ShiftTargets
    se: np.ndarray
    se_half: np.ndarray | None
    is_test: np.ndarray
    order: np.ndarray
    inputs: dict[str, np.ndarray]
    seed_id: str
    fraction: float = 1.0


def train_mask(data: ShiftData) -> np.ndarray:
    """Return a mask of the earliest ``fraction`` of the non-test states."""
    mask = ~data.is_test
    if data.fraction >= 1.0:
        return mask
    rows = np.nonzero(mask)[0]
    earliest = rows[np.argsort(data.order[rows], kind="stable")]
    keep = np.zeros_like(mask)
    keep[earliest[: len(labeled_subset(len(rows), data.fraction))]] = True
    return keep


def transfer_data(
    sources: Sequence[ShiftData], target: ShiftData, recalibration: int = 0
) -> ShiftData:
    """Return data that trains on ``sources`` and tests on ``target``.

    The training rows are the non-test states of each source, then the
    earliest ``recalibration`` non-test states of ``target`` in time order.
    The test rows are the test states of ``target``, and only those. Each
    part keeps its own time order. An offset on ``order`` puts each part
    after the previous part.
    """
    rows = np.nonzero(~target.is_test)[0]
    chosen = np.zeros_like(target.is_test)
    chosen[rows[np.argsort(target.order[rows], kind="stable")][:recalibration]] = True
    parts = [(source, ~source.is_test, False) for source in sources]
    parts += [(target, chosen, False), (target, target.is_test, True)]
    names = [f.name for f in fields(ShiftTargets)]
    offsets = np.cumsum([0] + [int(p.order.max()) + 1 for p, _, _ in parts])
    with_half = all(p.se_half is not None for p, _, _ in parts)
    return ShiftData(
        targets=ShiftTargets(*(
            np.concatenate([getattr(p.targets, n)[m] for p, m, _ in parts])
            for n in names
        )),
        se=np.concatenate([p.se[m] for p, m, _ in parts]),
        se_half=(
            np.concatenate([p.se_half[m] for p, m, _ in parts]) if with_half else None
        ),
        is_test=np.concatenate([np.full(int(m.sum()), test) for _, m, test in parts]),
        order=np.concatenate([p.order[m] + o for (p, m, _), o in zip(parts, offsets)]),
        inputs={
            key: np.concatenate([p.inputs[key][m] for p, m, _ in parts])
            for key in target.inputs
        },
        seed_id=target.seed_id,
        fraction=target.fraction,
    )


def shift_jobs(data: ShiftData, name: str) -> dict[str, phase_j_learner.FitJob]:
    """Return the shift fit job and the baseline-weight fit job of one input.

    The shift job minimizes the squared loss on ``delta_w``. The baseline
    job has the form of the allocation fit of the Phase J contribution
    study (ROADMAP.md, section 10). Its target is ``u_base``, its sample
    weight is ``kappa / mean(kappa)``, and its loss is ``kappa_excess``.
    That loss is the excess MSE of a weight over ``w*``, from Theorem P1.
    """
    train, test = train_mask(data), data.is_test
    x_train, x_test = data.inputs[name][train], data.inputs[name][test]
    target = data.targets
    every = np.ones(int(train.sum()), dtype=bool)
    order = data.order[train]
    kappa = target.kappa_base[train]
    shift = phase_j_learner.FitJob(
        "regression", x_train, target.delta_w[train], None, every, order,
        x_test, "squared", {"y": target.delta_w[train]},
    )
    base = phase_j_learner.FitJob(
        "regression", x_train, target.u_base[train], kappa / kappa.mean(),
        every, order, x_test, "kappa_excess",
        {"kappa": kappa, "u": target.u_base[train], "w_star": target.w_base[train]},
    )
    return {"shift": shift, "base": base}


def assert_matched(first: phase_j_learner.FitJob, second: phase_j_learner.FitJob) -> None:
    """Make sure that two fit jobs differ only in their inputs.

    Matched jobs have the same task, loss, training states, time order,
    sample weights, domain and target.

    Raises
    ------
    ValueError
        If the jobs differ in anything other than the inputs.
    """
    same = (
        first.task == second.task
        and first.loss == second.loss
        and first.y_train.shape == second.y_train.shape
        and np.array_equal(first.y_train, second.y_train)
        and np.array_equal(first.order, second.order)
        and np.array_equal(first.domain, second.domain)
        and first.x_train.shape[:2] == second.x_train.shape[:2]
        and first.x_test.shape[:2] == second.x_test.shape[:2]
        and (first.weight is None) == (second.weight is None)
        and (
            first.weight is None
            or np.array_equal(first.weight, second.weight)
        )
    )
    if not same:
        raise ValueError("matched jobs differ in more than their inputs")


def _fit_rows(
    data: ShiftData, learner: phase_j_learner.Learner
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, object]]:
    """Fit every input set and return the predictions and the learner record.

    The record holds the chosen settings, the failed jobs, the count of
    failed folds, and the count of baseline predictions outside [0, 1].
    """
    predictions: dict[str, dict[str, np.ndarray]] = {}
    record = {"settings": {}, "failed": [], "folds_failed": 0, "base_clips": 0}
    jobs = {name: shift_jobs(data, name) for name in data.inputs}
    if "lpc" in jobs and "empirical" in jobs:
        for kind in ("shift", "base"):
            assert_matched(jobs["lpc"][kind], jobs["empirical"][kind])
    for name, pair in jobs.items():
        predictions[name] = {}
        for kind, job in pair.items():
            result = phase_j_learner.run_job((job, learner))
            predictions[name][kind] = result.pred
            record["settings"][f"{name}/{kind}"] = result.setting
            record["folds_failed"] += result.n_fold_failed
            if result.failed:
                record["failed"].append(f"{name}/{kind}")
            if kind == "base":
                outside = (result.pred < 0.0) | (result.pred > 1.0)
                record["base_clips"] += int(np.sum(outside))
    return predictions, record


def _constant_rows(data: ShiftData) -> dict[str, np.ndarray]:
    """Return the constant predictor: the training means of dw* and w_base."""
    train, test = train_mask(data), data.is_test
    width = data.inputs["lpc"].shape[1]
    size = (int(test.sum()), width)
    return {
        "shift": np.full(size, data.targets.delta_w[train].mean()),
        "base": np.full(size, data.targets.w_base[train].mean()),
    }


def _masked_ratio(
    numerator: np.ndarray, denominator: np.ndarray, mask: np.ndarray,
    indices: np.ndarray | None,
) -> np.ndarray | float:
    """Return the ratio of the masked sums, on all states or per resample.

    If ``indices`` is None, return one float. Otherwise return one ratio for
    each row of ``indices`` (one bootstrap resample).
    """
    if indices is None:
        return float(np.sum(mask * numerator) / np.sum(mask * denominator))
    top = np.sum((mask * numerator)[indices], axis=1)
    bottom = np.sum((mask * denominator)[indices], axis=1)
    return top / bottom


def _ratio_row(
    numerator: np.ndarray, denominator: np.ndarray, mask: np.ndarray,
    indices: np.ndarray, n_states: int, guarded: bool,
) -> dict[str, object]:
    """Return a ratio of masked means, its interval, reading and wording.

    If ``guarded`` is True, the label-noise guard fired. Then the reading is
    "undetermined" with the reason "label noise".
    """
    value = _masked_ratio(numerator, denominator, mask, None)
    draws = _masked_ratio(numerator, denominator, mask, indices)
    lower, upper, failed = percentile_interval(np.asarray(draws), LEVEL)
    reading, reason = ratio_reading_reason(lower, upper, n_states)
    if guarded:
        reading, reason = "undetermined", "label noise"
    return {
        "value": value, "lower": lower, "upper": upper, "failed_resamples": failed,
        "reading": reading, "wording": WORDING[reading], "reason": reason,
    }


def _difference_row(
    values: Callable[[np.ndarray], float], indices: np.ndarray, point: float
) -> dict[str, object]:
    """Return a difference, its bootstrap interval and its reading.

    ``values`` maps one resample of indices to the difference. The reading
    is "LPC higher" if the interval is above 0, "LPC lower" if it is below
    0, "no difference shown" if it contains 0, and "undetermined" if a bound
    is not finite.
    """
    draws = np.array([values(index) for index in indices])
    lower, upper, failed = percentile_interval(draws, LEVEL)
    if not (np.isfinite(lower) and np.isfinite(upper)):
        reading = "undetermined"
    elif lower > 0.0:
        reading = "LPC higher"
    elif upper < 0.0:
        reading = "LPC lower"
    else:
        reading = "no difference shown"
    return {
        "value": point, "lower": lower, "upper": upper,
        "failed_resamples": failed, "reading": reading,
    }


def handling_record(
    counters: Mapping[str, np.ndarray], targets: ShiftTargets, delta: float
) -> dict[str, object]:
    """Return the counts of each clip, replacement and flag of one analysis.

    Parameters
    ----------
    counters : mapping
        ``handled_base`` and ``handled_mod`` ``(n, len(DRAW_COUNTERS))``,
        and ``clip_base`` and ``clip_mod`` ``(len(ENTRY_COUNTERS),)``. Each
        is a sum over the draw groups.
    targets : ShiftTargets
        The labels.
    delta : float
        Smallest meaningful shift, for the switch rule of the tie count.

    Returns
    -------
    dict
        For each condition, the total of each draw counter and each clip
        entry. Also the clip category counts, the degeneracy flags, the
        states under ``KAPPA_FLOOR`` and the ties.
    """
    record: dict[str, object] = {}
    for tag in ("base", "mod"):
        handled = counters[f"handled_{tag}"]
        record[f"draw_counters_{tag}"] = {
            name: int(handled[..., i].sum()) for i, name in enumerate(DRAW_COUNTERS)
        }
        clips = counters[f"clip_{tag}"]
        record[f"clip_entries_{tag}"] = {
            name: int(clips[..., i].sum()) for i, name in enumerate(ENTRY_COUNTERS)
        }
    record["categories"] = {
        name: int(np.sum(targets.category == code))
        for code, name in enumerate(CATEGORIES)
    }
    record["flagged"] = int(targets.flagged.sum())
    record["kappa_floor"] = int(
        np.sum((targets.kappa_base < KAPPA_FLOOR) | (targets.kappa_mod < KAPPA_FLOOR))
    )
    _, ties = switch_flags(targets.w_base, targets.w_mod, delta)
    record["ties"] = int(ties.sum())
    return record


def _subset_rows(data: ShiftData) -> dict[str, np.ndarray]:
    """Return masks of the test states: all, the II category, and unflagged."""
    test = data.is_test
    return {
        "all": np.ones(int(test.sum()), dtype=bool),
        "II": data.targets.category[test] == 0,
        "unflagged": ~data.targets.flagged[test],
    }


def analyze_shift(
    data: ShiftData,
    learner: phase_j_learner.Learner,
    rng_factory: Callable[[], np.random.Generator],
    delta: float = DELTA,
    resamples: int = RESAMPLES,
    block: int = BLOCK,
    counters: Mapping[str, np.ndarray] | None = None,
    draws_out: dict[str, np.ndarray] | None = None,
) -> dict[str, object]:
    """Fit matched predictors of ``dw*``, score them, and read the scores.

    A ratio reads "undetermined" if the label-noise guard fires (MAE only),
    or if fewer than ``MIN_MEANINGFUL`` test states have a meaningful shift.

    Parameters
    ----------
    data : ShiftData
        States of one system, modification and horizon.
    learner : Learner
        The learner of every predictor, with one grid and one fold split.
    rng_factory : callable
        Returns a new bootstrap generator, so all rows share one index set.
    delta : float
        Primary meaningful shift. The ``SENSITIVITY_DELTAS`` are also read.
    resamples, block : int
        Moving-block bootstrap size, and block length in test states.
    counters : mapping, optional
        Inputs of ``handling_record``.
    draws_out : dict, optional
        If given, receives the resampled primary ratio under ``"primary"``.

    Returns
    -------
    dict
        Label, guards, rows, readings and handling. The primary ratio
        ``mae_empirical_over_lpc`` is MAE(empirical) / MAE(LPC).
    """
    test = data.is_test
    targets = ShiftTargets(*(getattr(data.targets, f)[test] for f in ShiftTargets.__dataclass_fields__))
    fitted, learner_record = _fit_rows(data, learner)
    rows = {name: dict(parts) for name, parts in fitted.items()}
    rows["constant"] = _constant_rows(data)
    n_test = int(test.sum())
    indices = np.array(
        list(block_resample_indices(n_test, resamples, block, rng_factory()))
    )
    subsets = _subset_rows(data)
    se = data.se[test]
    guard_all = label_noise_guard(se)
    guard_interior = label_noise_guard(se, targets.category == 0)
    summary = {
        name: shift_metrics(parts["shift"], parts["base"], targets, delta)
        for name, parts in rows.items()
    }
    meaningful = int(np.sum(np.abs(targets.delta_w) >= delta))
    switches, _ = switch_flags(targets.w_base, targets.w_mod, delta)
    n_switches = int(switches.sum())
    thin = meaningful < MIN_MEANINGFUL
    result: dict[str, object] = {
        "label": analysis.LABEL.format(seed_id=data.seed_id) + "; " + THRESHOLDS_NOTE,
        "n_test": n_test,
        "meaningful": meaningful,
        "switches": n_switches,
        "guards": {
            "b1_all": guard_all,
            "b1_interior": guard_interior,
            "floor_all": label_noise_floor(se),
            "floor_interior": label_noise_floor(se, targets.category == 0),
            "thin_meaningful": thin,
        },
        "learner": learner_record,
        "rows": {
            name: {
                "mae": float(np.mean(item["mae"])),
                "mse": float(np.mean(item["mse"])),
                "direction": item["direction"],
                "macro_f1": item["f1"],
                "switch": item["switch"],
            }
            for name, item in summary.items()
        },
    }
    if data.se_half is not None:
        result["guards"]["se_ratio"] = se_ratio_check(
            data.se_half[test], se, targets.category == 0
        )
    readings: dict[str, object] = {}
    for tag, mask in subsets.items():
        # The unflagged subset is a sensitivity row only if a state is flagged.
        if tag == "unflagged" and not targets.flagged.any():
            continue
        weights = mask.astype(float)
        for rival in ("empirical", "constant"):
            for stat in ("mae", "mse"):
                key = f"{stat}_{rival}_over_lpc" + ("" if tag == "all" else f"|{tag}")
                row = _ratio_row(
                    summary[rival][stat], summary["lpc"][stat], weights, indices,
                    int(mask.sum()), stat == "mae" and bool(guard_all["fires"]),
                )
                if draws_out is not None and key == "mae_empirical_over_lpc":
                    draws_out["primary"] = np.asarray(
                        _masked_ratio(summary[rival][stat], summary["lpc"][stat], weights, indices)
                    )
                if thin:
                    row["reading"], row["reason"] = "undetermined", f"n={meaningful}"
                    row["wording"] = WORDING["undetermined"]
                readings[key] = row
    readings["delta_rows"] = _delta_rows(targets, rows, indices, delta)
    result["readings"] = readings
    if counters is not None:
        result["handling"] = handling_record(counters, data.targets, delta)
    return result


def _delta_rows(
    targets: ShiftTargets,
    rows: dict[str, dict[str, np.ndarray]],
    indices: np.ndarray,
    primary: float,
) -> dict[str, object]:
    """Return the classification scores of LPC minus those of each rival.

    The result has one block for each meaningful-shift threshold: the
    primary value and the ``SENSITIVITY_DELTAS``. Each difference has a
    paired bootstrap interval from the shared ``indices``. A switch score
    with fewer than ``MIN_SWITCHES`` true switches reads "undetermined".
    """
    mean_shift = {n: p["shift"].mean(axis=1) for n, p in rows.items()}
    weight = {n: np.clip(p["base"].mean(axis=1), 0.0, 1.0) for n, p in rows.items()}
    everything = np.arange(targets.delta_w.shape[0])
    out: dict[str, object] = {}
    for delta in (primary, *SENSITIVITY_DELTAS):
        true_class = three_class(targets.delta_w, delta)
        true_switch, _ = switch_flags(targets.w_base, targets.w_mod, delta)
        pred_class = {n: three_class(mean_shift[n], delta) for n in rows}
        pred_switch = {
            n: switch_flags(weight[n], weight[n] + mean_shift[n], delta)[0]
            for n in rows
        }
        n_switch = int(true_switch.sum())

        def score(name: str, stat: str, index: np.ndarray) -> float:
            """Return score ``stat`` of predictor ``name`` on ``index``."""
            if stat == "direction":
                return direction_accuracy(
                    mean_shift[name][index], targets.delta_w[index], delta
                )[0]
            if stat == "macro_f1":
                return macro_f1(true_class[index], pred_class[name][index])[0]
            key = "f1" if stat == "switch_f1" else "balanced_accuracy"
            return switch_scores(true_switch[index], pred_switch[name][index])[key]

        block: dict[str, object] = {"switches": n_switch}
        for rival in ("empirical", "constant"):
            for stat in ("direction", "macro_f1", "switch_f1", "switch_balanced"):
                row = _difference_row(
                    lambda index, s=stat, r=rival: score("lpc", s, index) - score(r, s, index),
                    indices,
                    score("lpc", stat, everything) - score(rival, stat, everything),
                )
                if stat.startswith("switch") and n_switch < MIN_SWITCHES:
                    row["reading"] = f"undetermined (n={n_switch})"
                block[f"{stat}_lpc_minus_{rival}"] = row
        out[f"{delta:g}"] = block
    return out


def _plain(value: object) -> object:
    """Return a copy for JSON: arrays and NumPy scalars become Python values.

    A float that is not finite becomes None, because JSON has no NaN.
    """
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def load_condition(
    root: Path, seed_id: str, system: str, spec: CellSpec
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the deployable and the oracle arrays of one stored condition.

    ``spec`` gives the noise level, library size and variant. The system of
    ``spec`` is replaced by ``system``.
    """
    directory = store.cell_directory(
        root, seed_id, system,
        CellSpec(system, spec.noise, spec.size, spec.variant).label,
    )
    return store.read_deployable(directory), store.read_oracle(directory)


def _moments(oracle: Mapping[str, np.ndarray], column: int) -> PairMoments:
    """Return the group moments ``(n, G)`` at one horizon column."""
    return PairMoments(
        oracle["oracle_sq_cp"][:, :, column],
        oracle["oracle_sq_plp"][:, :, column],
        oracle["oracle_cross"][:, :, column],
    )


def _first(moments: PairMoments, count: int) -> PairMoments:
    """Return the moments of the first ``count`` draw groups."""
    return PairMoments(
        moments.sq_cp[:, :count], moments.sq_plp[:, :count], moments.cross[:, :count]
    )


def shift_data(
    base_dep: Mapping[str, np.ndarray],
    base_ora: Mapping[str, np.ndarray],
    mod_ora: Mapping[str, np.ndarray],
    column: int,
    seed_id: str,
    inputs: dict[str, np.ndarray],
    fraction: float = 1.0,
) -> tuple[ShiftData, dict[str, np.ndarray]]:
    """Return the shift data of one horizon column and the handling counters.

    ``base_dep`` is the deployable data of the baseline cell. ``base_ora``
    and ``mod_ora`` are the oracle data of the two conditions. The half-draw
    SE uses the first half of the groups, and at least 2 groups.
    """
    base_groups = _moments(base_ora, column)
    mod_groups = _moments(mod_ora, column)
    targets = shift_targets(combine_moments(base_groups), combine_moments(mod_groups))
    half = max(2, base_groups.sq_cp.shape[1] // 2)
    data = ShiftData(
        targets=targets,
        se=jackknife_se(base_groups, mod_groups),
        se_half=jackknife_se(_first(base_groups, half), _first(mod_groups, half)),
        is_test=base_dep["is_test"].astype(bool),
        order=base_dep["state_index"],
        inputs=inputs,
        seed_id=seed_id,
        fraction=fraction,
    )
    counters = {
        "handled_base": base_ora["oracle_handled"],
        "handled_mod": mod_ora["oracle_handled"],
        "clip_base": base_ora["oracle_clip_entries"],
        "clip_mod": mod_ora["oracle_clip_entries"],
    }
    return data, counters


def condition_inputs(base_dep: Mapping[str, np.ndarray], base_ora: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Return the four input sets of ``INPUT_SETS`` from the baseline cell."""
    return {
        "lpc": base_dep["profile_deployable"],
        "empirical": base_dep["delay_eval"],
        "xf": np.concatenate(
            [base_dep["delay_eval"], base_dep["profile_deployable"]], axis=2
        ),
        "oracle": base_ora["profile_oracle"],
    }


def run(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    resamples: int = RESAMPLES,
    grid: tuple[phase_j_learner.Setting, ...] = phase_j_learner.GRID,
) -> dict[str, object]:
    """Analyze the stored shift-test cells of one seed and write the readings.

    The function reads the cells ``<out_dir>/<seed_id>/<system>/<cell>/`` of
    the baseline and of the two modified conditions of ``MODIFICATIONS``.
    ``lpcstudy.rq5.driver`` writes them, and its docstring has the key table.
    The keys that this function uses are:

    * ``deployable.npz`` of the baseline cell: ``state_index``, ``is_test``,
      ``profile_deployable`` ``(n, E, 4)`` and ``delay_eval`` ``(n, E, p)``.
    * ``oracle.npz``: ``oracle_sq_cp``, ``oracle_sq_plp`` and
      ``oracle_cross`` ``(n, G, nH)``, ``oracle_horizons``,
      ``oracle_handled`` ``(n, K)`` (sum over the groups),
      ``oracle_clip_entries`` ``(3,)``, and ``profile_oracle`` ``(n, r, 4)``
      (the same for each draw).

    Here ``E`` is the number of evaluation draws, ``p`` the delay-vector
    length, ``nH`` the number of horizons and ``K`` ``len(DRAW_COUNTERS)``.

    Parameters
    ----------
    spec : RQ5Spec
        Names the systems and the allowed stages.
    seed_id : str
        A development seed ID, as checked by ``lpcstudy.rq5.guard``.
    stage : str
        One of ``spec.stages``.
    out_dir : Path
        Store root. The result goes to
        ``<out_dir>/<seed_id>/t5c_analysis.json``.
    resamples : int
        Bootstrap size (2000 for a reported result).
    grid : tuple[Setting, ...]
        Hyperparameter grid of the learner.

    Returns
    -------
    dict
        The record that the function wrote. If ``out_dir/overrides.json``
        exists, ``rq5.variation`` reads the seed at the condition that the
        file names, and the function returns the primary summary.

    Raises
    ------
    FileExistsError
        If the result file exists already.
    """
    # Import here: rq5.variation imports this module (circular import).
    from lpcstudy.rq5 import variation

    seed = spec.check(seed_id, stage)
    condition = variation.read_condition(out_dir)
    if condition is not None:
        return variation.t5c_variation(  # type: ignore[return-value]
            spec, seed_id, stage, out_dir, condition, resamples
        )
    target = out_dir / seed_id / "t5c_analysis.json"
    if target.exists():
        raise FileExistsError(f"{target} already written")
    learner = phase_j_learner.Learner(seed, grid)
    record: dict[str, object] = {
        "label": analysis.LABEL.format(seed_id=seed_id) + "; " + THRESHOLDS_NOTE,
        "systems": {},
    }
    for system in spec.systems:
        base_spec = MODIFICATIONS["lib"][0]
        base_dep, base_ora = load_condition(out_dir, seed_id, system, base_spec)
        inputs = condition_inputs(base_dep, base_ora)
        horizons = base_ora["oracle_horizons"]
        entry: dict[str, object] = {}
        for name, (_, changed) in MODIFICATIONS.items():
            _, mod_ora = load_condition(out_dir, seed_id, system, changed)
            per_horizon: dict[str, object] = {}
            for column, horizon in enumerate(horizons):
                data, counters = shift_data(
                    base_dep, base_ora, mod_ora, column, seed_id, inputs
                )

                # Same labels each time, so every horizon and modification
                # uses the same bootstrap indices.
                def factory() -> np.random.Generator:
                    """Return the bootstrap generator of this system."""
                    return make_rng(seed, system, "bootstrap", "rq5-t5c")

                per_horizon[str(int(horizon))] = analyze_shift(
                    data, learner, factory, resamples=resamples, counters=counters
                )
            entry[name] = per_horizon
        record["systems"][system] = entry
    plain = _plain(record)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(plain, indent=2, sort_keys=True))
    return plain  # type: ignore[return-value]
