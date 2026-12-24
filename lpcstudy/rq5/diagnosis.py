"""Compare two classifiers that diagnose the cause of a forecast failure.

The study design is docs/study/proposal_and_methods_v3.md (v3). An *origin*
is a pair (test state, noise draw). A *failed* origin is one where the
blend forecast leaves the tolerance in the window. Interventions give it a
*category*: A if only CP responds, B if only PLP responds, C if both
respond, and D if neither responds. A *stable* origin keeps its category
at the other windows and is not near the response threshold.

The *LPC model* classifies from the profile of the four local
predictability conditions (LPC). The *empirical model* classifies from the
raw noisy history. Both models use the same learner family, training
origins, folds, class weights and selection metric. Only the empirical
model also tunes the history length, which favors it. The *macro-F1* is
the mean of the F1 scores of the classes. Hypothesis H5b says that the
LPC model diagnoses better. Its outcome is the mean over the systems of
the macro-F1 difference on the held-out stable failed origins. Its
interval comes from a moving-block bootstrap of the test states in each
seed. See test T5b in docs/agent/notes/rq5/plan-t5bde.md, section 4.4.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.phase_j.learner import GRID, Learner, Setting, make_estimator
from lpcstudy.rq5 import store
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import CATEGORIES
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.statistics.bootstrap import block_resample_indices
from lpcstudy.statistics.intervals import endpoint_mc_error, percentile_interval
from lpcstudy.statistics.verdicts import MIN_STATES

SPEC = RQ5Spec("t5b", ("train", "heldout"), ("lorenz63", "rossler", "chua"))
"""Name, stages and core systems of this test."""
HELD_OUT_SEEDS: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(10, 15))
"""Held-out development seeds DEV-10 to DEV-14."""
PRACTICAL_MARGIN = 0.05
"""Smallest mean macro-F1 difference that is meaningful (dimensionless)."""
EMPTY_CLASS_FLAG = 0.01
"""Fraction of resamples with an empty true class that flags a reading.

The value is dimensionless.
"""
SEED_LABELS = ("rq5", "t5b")
"""First labels of each random stream of this module."""
BLOCK_SENSITIVITY: tuple[int, ...] = (20, 40)
"""Block lengths of the fixed sensitivity rows of the mean, in test states.
"""
BLOCK_RESAMPLES = 2000
"""Number of resamples of each sensitivity row."""
HOLM_LEVELS: tuple[float, ...] = (0.95, 0.975)
"""One-sided levels of a Holm step with two hypotheses (dimensionless)."""
LABEL_KEY = "t5b_label"
"""Store key of the true category code of each origin."""
PRED_LPC_KEY = "t5b_pred_lpc"
"""Store key of the category code that the LPC model predicts."""
PRED_EMP_KEY = "t5b_pred_emp"
"""Store key of the category code that the empirical model predicts."""
NOT_PRIMARY = -1
"""Code of an origin that is not a stable failed origin."""
MEETS = "meets the H5b criteria (development)"
"""Reading if the lower bound is above 0 and the mean reaches the margin."""
NOT_MEETS = "does not meet"
"""Reading if the H5b criteria are not met."""
INCONCLUSIVE = "inconclusive"
"""Reading if fewer than two systems are estimable."""


def label_text(seed_id: str | Sequence[str]) -> str:
    """Return the development label of each record of this test.

    A pooled record gives the sequence of its seeds. Then the label names
    all of them, joined by "/".
    """
    seeds = seed_id if isinstance(seed_id, str) else "/".join(seed_id)
    return f"{LABEL.format(seed_id=seeds)}; provisional thresholds"


def _codes(values: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Return the position in ``labels`` of each value, as a flat array.

    Raises
    ------
    ValueError
        If a value is not in ``labels``.
    """
    values = np.asarray(values)
    lookup = {name: k for k, name in enumerate(labels)}
    try:
        return np.array([lookup[str(v)] for v in values.ravel()], dtype=np.int64)
    except KeyError as err:
        raise ValueError(f"label {err} is not in {tuple(labels)}") from err


def confusion_counts(
    y: np.ndarray, y_hat: np.ndarray, labels: Sequence[str] = CATEGORIES
) -> np.ndarray:
    """Return the confusion matrix, rows true and columns predicted.

    Parameters
    ----------
    y, y_hat : np.ndarray
        True and predicted labels, of the same shape.
    labels : sequence of str
        Class names, in the order of the matrix.

    Returns
    -------
    np.ndarray
        Integer counts, shape ``(K, K)`` for ``K`` classes.

    Raises
    ------
    ValueError
        If the shapes differ, or for an unknown label.
    """
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    if y.shape != y_hat.shape:
        raise ValueError("y and y_hat must have the same shape")
    size = len(labels)
    cells = _codes(y, labels) * size + _codes(y_hat, labels)
    return np.bincount(cells, minlength=size * size).reshape(size, size)


def _f1_from_counts(counts: np.ndarray) -> np.ndarray:
    """Return the F1 of each class from a confusion matrix.

    The F1 is ``2 TP / (2 TP + FP + FN)``. It is 0 for a class with no true
    member and no prediction.
    """
    true_pos = np.diag(counts).astype(np.float64)
    false_neg = counts.sum(axis=1) - true_pos
    false_pos = counts.sum(axis=0) - true_pos
    denominator = 2.0 * true_pos + false_pos + false_neg
    return np.divide(
        2.0 * true_pos,
        denominator,
        out=np.zeros_like(true_pos),
        where=denominator > 0,
    )


def class_f1(
    y: np.ndarray, y_hat: np.ndarray, labels: Sequence[str] = CATEGORIES
) -> np.ndarray:
    """Return the F1 of each class.

    A class with no true member and no prediction has the F1 0.
    ``unpredicted_classes`` counts the classes with no prediction.
    """
    return _f1_from_counts(confusion_counts(y, y_hat, labels))


def macro_f1(
    y: np.ndarray, y_hat: np.ndarray, labels: Sequence[str] = CATEGORIES
) -> float:
    """Return the macro-F1: the unweighted mean of the F1 of the classes."""
    return float(class_f1(y, y_hat, labels).mean())


def unpredicted_classes(
    y_hat: np.ndarray, labels: Sequence[str] = CATEGORIES
) -> int:
    """Return the number of classes that no prediction gives.

    The callers report this count, so no empty class is hidden.
    """
    present = set(np.asarray(y_hat).ravel().tolist())
    return sum(1 for name in labels if name not in present)


def _class_weights(y: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    """Return the weight of each sample, inverse to the frequency of its class.

    The weight of class ``c`` is ``n / (k n_c)``, with ``n`` samples, ``k``
    classes present and ``n_c`` samples of class ``c``.
    """
    counts = {name: int(np.sum(y == name)) for name in labels}
    present = sum(1 for c in counts.values() if c > 0)
    weight = {n: len(y) / (present * c) for n, c in counts.items() if c > 0}
    return np.array([weight[v] for v in y], dtype=np.float64)


@dataclass
class MatchedFit:
    """Hold the selected model of one feature family.

    Attributes
    ----------
    name : str
        Selected candidate feature set.
    setting : Setting
        Selected complexity setting.
    model : object
        The classifier, fit again on all training origins.
    cv_scores : dict
        ``(candidate, setting)`` to the mean leave-one-seed-out macro-F1.
    n_configs : int
        Number of candidates times the number of settings.
    train_index : np.ndarray
        Indices of the training origins. They are the same for each family.
    folds : tuple[str, ...]
        Held-out seed of each fold, in order.
    unpredicted : int
        Classes with no prediction, summed over the cross-validation folds.
    """

    name: str
    setting: Setting
    model: object
    cv_scores: dict[tuple[str, str], float]
    n_configs: int
    train_index: np.ndarray
    folds: tuple[str, ...]
    unpredicted: int = 0


def fit_matched(
    features: Mapping[str, np.ndarray],
    y: np.ndarray,
    seed_id: np.ndarray,
    learner: Learner,
    labels: Sequence[str] = CATEGORIES,
) -> MatchedFit:
    """Fit one feature family, with leave-one-seed-out selection on macro-F1.

    The search crosses each candidate in ``features`` with each setting of
    ``learner.grid``. The class weights are inverse to the class frequency
    in each training set. The best pair is fit again on all origins. A tie
    goes to the earlier candidate, then to the earlier setting of the grid
    (the more complex one).

    Parameters
    ----------
    features : mapping
        Candidate name to its matrix of shape ``(n, p)``: ``n`` origins and
        ``p`` features. All candidates use the same ``y``.
    y, seed_id : np.ndarray
        Category and seed ID of each training origin. Each fold holds out
        one seed.
    learner : Learner
        Master seed and grid.
    labels : sequence of str
        Class names.

    Returns
    -------
    MatchedFit
        The selected model and its search record.

    Raises
    ------
    ValueError
        For no candidate, fewer than two seeds, lengths that do not agree,
        or features that are not finite.
    """
    y, seed_id = np.asarray(y), np.asarray(seed_id)
    seeds_present = tuple(sorted(set(seed_id.tolist())))
    if not features or len(seeds_present) < 2:
        raise ValueError("need a candidate and at least two seeds")
    for name, matrix in features.items():
        if matrix.ndim != 2 or len(matrix) != len(y) or len(seed_id) != len(y):
            raise ValueError(f"feature set {name!r} does not match y")
        if not np.all(np.isfinite(matrix)):
            raise ValueError(f"feature set {name!r} is not finite")
    scores: dict[tuple[str, str], float] = {}
    unpredicted = 0
    for name, matrix in features.items():
        for setting in learner.grid:
            fold_scores = []
            for held in seeds_present:
                test = seed_id == held
                model = make_estimator("classifier", setting, learner.seed, 1)
                model.fit(
                    matrix[~test],
                    y[~test],
                    sample_weight=_class_weights(y[~test], labels),
                )
                predicted = model.predict(matrix[test])
                unpredicted += unpredicted_classes(predicted, labels)
                fold_scores.append(macro_f1(y[test], predicted, labels))
            scores[(name, setting.name)] = float(np.mean(fold_scores))
    best = max(scores, key=lambda key: scores[key])
    best_setting = next(s for s in learner.grid if s.name == best[1])
    refit = make_estimator("classifier", best_setting, learner.seed, 1)
    refit.fit(
        features[best[0]], y, sample_weight=_class_weights(y, labels)
    )
    return MatchedFit(
        name=best[0],
        setting=best_setting,
        model=refit,
        cv_scores=scores,
        n_configs=len(features) * len(learner.grid),
        train_index=np.arange(len(y)),
        folds=seeds_present,
        unpredicted=unpredicted,
    )


@dataclass
class PairedF1:
    """Hold the paired macro-F1 bootstrap of one system.

    Attributes
    ----------
    f1_lpc, f1_emp, delta : np.ndarray
        Macro-F1 of the two models on each resample, and the difference
        LPC minus empirical, shape ``(B,)`` for ``B`` resamples.
    f1_lpc_hat, f1_emp_hat, delta_hat : float
        The same values on the original data.
    empty_class_resamples : int
        Number of resamples in which a class had no true member.
    n_resamples, block : int
        Number of resamples, and the block length in test states.
    """

    f1_lpc: np.ndarray
    f1_emp: np.ndarray
    delta: np.ndarray
    f1_lpc_hat: float
    f1_emp_hat: float
    delta_hat: float
    empty_class_resamples: int
    n_resamples: int
    block: int

    @property
    def empty_share(self) -> float:
        """Return the fraction of resamples with an empty true class."""
        return self.empty_class_resamples / self.n_resamples


def paired_f1_bootstrap(
    y: np.ndarray,
    pred_lpc: np.ndarray,
    pred_emp: np.ndarray,
    state_index: np.ndarray,
    seed_index: np.ndarray,
    n_states: int,
    rng_seed: int,
    system: str,
    seed_labels: Sequence[str],
    n_resamples: int = 2000,
    block: int = 5,
    labels: Sequence[str] = CATEGORIES,
) -> PairedF1:
    """Bootstrap the paired macro-F1 difference of one system.

    In each seed, ``bootstrap.block_resample_indices`` draws blocks of
    ``block`` consecutive test states, in time order over all ``n_states``
    test states. Each stable failed origin gets the multiplicity of its
    state. Both models use the same resample. Each seed has its own stream,
    so the systems and the seeds are independent.

    Parameters
    ----------
    y, pred_lpc, pred_emp : np.ndarray
        True and predicted category of each stable failed origin.
    state_index, seed_index : np.ndarray
        Test state (``0..n_states-1``) of each origin, and the position of
        its seed in ``seed_labels``.
    n_states : int
        Number of test states of each seed, of all origin types.
    rng_seed, system : int, str
        Master seed, and the system name as a stream label.
    seed_labels : sequence of str
        Seed IDs in index order. They are also stream labels.
    n_resamples, block : int
        Number of resamples ``B`` (10 000 for the primary, 2000 for the
        other rows), and the block length in test states.
    labels : sequence of str
        Class names.

    Returns
    -------
    PairedF1
        The resampled and the original macro-F1 values.

    Raises
    ------
    ValueError
        If the lengths do not agree, an index is out of range, or ``B < 20``.
    """
    y_code = _codes(y, labels)
    lpc_code = _codes(pred_lpc, labels)
    emp_code = _codes(pred_emp, labels)
    state_index = np.asarray(state_index)
    seed_index = np.asarray(seed_index)
    sizes = {len(a) for a in (y_code, lpc_code, emp_code, state_index, seed_index)}
    if len(sizes) != 1 or n_resamples < 20:
        raise ValueError("inconsistent lengths or fewer than 20 resamples")
    if state_index.min() < 0 or state_index.max() >= n_states:
        raise ValueError("state index outside 0..n_states-1")
    if seed_index.min() < 0 or seed_index.max() >= len(seed_labels):
        raise ValueError("seed index outside seed_labels")
    size = len(labels)
    cells_lpc = y_code * size + lpc_code
    cells_emp = y_code * size + emp_code
    own = [seed_index == s for s in range(len(seed_labels))]
    states = [state_index[m] for m in own]
    parts = [(cells_lpc[m], cells_emp[m]) for m in own]
    streams = [
        block_resample_indices(
            n_states,
            n_resamples,
            block,
            make_rng(rng_seed, *SEED_LABELS, "f1-boot", system, label),
        )
        for label in seed_labels
    ]
    f1_lpc = np.empty(n_resamples)
    f1_emp = np.empty(n_resamples)
    empty = 0
    for b, draws in enumerate(zip(*streams)):
        counts_lpc = np.zeros(size * size)
        counts_emp = np.zeros(size * size)
        for draw, st, (c_lpc, c_emp) in zip(draws, states, parts):
            weight = np.bincount(draw, minlength=n_states)[st]
            counts_lpc += np.bincount(c_lpc, weights=weight, minlength=size * size)
            counts_emp += np.bincount(c_emp, weights=weight, minlength=size * size)
        matrix_lpc = counts_lpc.reshape(size, size)
        empty += int(np.any(matrix_lpc.sum(axis=1) == 0))
        f1_lpc[b] = _f1_from_counts(matrix_lpc).mean()
        f1_emp[b] = _f1_from_counts(counts_emp.reshape(size, size)).mean()
    hat_lpc = float(
        _f1_from_counts(np.bincount(cells_lpc, minlength=size * size).reshape(size, size)).mean()
    )
    hat_emp = float(
        _f1_from_counts(np.bincount(cells_emp, minlength=size * size).reshape(size, size)).mean()
    )
    return PairedF1(
        f1_lpc=f1_lpc,
        f1_emp=f1_emp,
        delta=f1_lpc - f1_emp,
        f1_lpc_hat=hat_lpc,
        f1_emp_hat=hat_emp,
        delta_hat=hat_lpc - hat_emp,
        empty_class_resamples=empty,
        n_resamples=n_resamples,
        block=block,
    )


@dataclass(frozen=True)
class H5bReading:
    """Hold the outcome, as a mean over the systems, and its reading.

    ``delta*`` is the mean difference on one resample. All values are
    macro-F1 differences or probabilities (dimensionless).

    Attributes
    ----------
    systems : tuple[str, ...]
        Estimable systems in the mean.
    delta_hat : float
        Mean of ``delta_hat`` over the systems.
    n_resamples : int
        Number of resamples ``B``.
    lower_95, lower_975 : float
        One-sided lower bounds of the mean at 95 % and 97.5 %.
    mc_error : float or None
        Monte Carlo error of the bound at ``level``.
    at_margin : bool
        True if ``|bound| < 2 * mc_error`` at ``level``. It is a label only.
    p_value : float
        ``(1 + #{delta* <= 0}) / (B + 1)``, or 1 if inconclusive.
    bound_p_disagree : bool
        True if ``lower_95 > 0`` disagrees with ``p_value < 0.05``.
    by_system : dict
        For each system: ``delta_hat``, and the one-sided 95 % lower and
        upper bounds.
    empty_flag : bool
        True if a system has more than 1 % of resamples with an empty class.
    not_replicated : bool
        True if the range of ``delta_hat`` over the refits contains 0.
    reading : str
        Development reading with qualifiers. It has no verdict word.
    label : str
        The development label.
    """

    systems: tuple[str, ...]
    delta_hat: float
    n_resamples: int
    lower_95: float
    lower_975: float
    mc_error: float | None
    at_margin: bool
    p_value: float
    bound_p_disagree: bool
    by_system: dict[str, dict[str, float]]
    empty_flag: bool
    not_replicated: bool
    reading: str
    label: str
    by_level: dict[str, dict[str, object]] = field(default_factory=dict)
    """At-margin label and reading at each level of ``HOLM_LEVELS``."""


def h5b_reading(
    delta_by_system: Mapping[str, np.ndarray],
    delta_hat: Mapping[str, float],
    seed_id: str | Sequence[str],
    practical: float = PRACTICAL_MARGIN,
    level: float = 0.95,
    empty_share: Mapping[str, float] | None = None,
    refit_range: tuple[float, float] | None = None,
) -> H5bReading:
    """Read the mean over the systems of the macro-F1 difference.

    ``delta_by_system`` holds only the estimable systems. With fewer than
    two, the reading is "inconclusive" and the p-value is 1. Otherwise the
    reading is "meets the H5b criteria (development)" if the one-sided 95 %
    lower bound of the mean is above 0 and the mean is at least
    ``practical``. If not, it is "does not meet". ``family.holm_family``
    makes the reading after the Holm adjustment.

    Parameters
    ----------
    delta_by_system, delta_hat : mapping
        System to its resampled differences ``(B,)``, drawn independently,
        and to its difference on the original data.
    seed_id : str or sequence of str
        Seed ID or IDs for the label.
    practical, level : float
        Smallest meaningful mean difference, and the one-sided level of the
        at-margin label (the level that the Holm step used).
    empty_share : mapping, optional
        System to its fraction of resamples with an empty true class.
    refit_range : tuple, optional
        Smallest and largest ``delta_hat`` over the refits that leave out
        one training seed.

    Returns
    -------
    H5bReading
        The mean outcome and its reading.

    Raises
    ------
    ValueError
        If the resample counts differ, or ``delta_hat`` misses a system.
    """
    names = tuple(delta_by_system)
    lengths = {len(v) for v in delta_by_system.values()}
    if len(lengths) > 1 or any(n not in delta_hat for n in names):
        raise ValueError("systems need equal B and a point estimate each")
    by_system = {
        n: {
            "delta_hat": float(delta_hat[n]),
            "lower_95": float(percentile_interval(delta_by_system[n], 0.90)[0]),
            "upper_95": float(percentile_interval(delta_by_system[n], 0.90)[1]),
        }
        for n in names
    }
    flag = any(
        share > EMPTY_CLASS_FLAG for share in (empty_share or {}).values()
    )
    not_replicated = bool(
        refit_range is not None and refit_range[0] <= 0.0 <= refit_range[1]
    )
    if len(names) < 2:
        return H5bReading(
            names, float("nan"), next(iter(lengths), 0), float("nan"),
            float("nan"), None, False, 1.0, False, by_system, flag,
            not_replicated, INCONCLUSIVE + " (fewer than 2 estimable systems)",
            label_text(seed_id),
        )
    star = np.mean([delta_by_system[n] for n in names], axis=0)
    n_resamples = len(star)
    hat = float(np.mean([delta_hat[n] for n in names]))
    lower_95 = float(percentile_interval(star, 0.90)[0])
    lower_975 = float(percentile_interval(star, 0.95)[0])
    mc_error = endpoint_mc_error(star, 2.0 * level - 1.0)[0]
    bound = lower_95 if level == 0.95 else lower_975
    at_margin = mc_error is not None and abs(bound) < 2.0 * mc_error
    p_value = (1.0 + float(np.sum(star <= 0.0))) / (n_resamples + 1.0)
    meets = lower_95 > 0.0 and hat >= practical
    base = MEETS if meets else NOT_MEETS

    def text(at: bool) -> str:
        """Return the reading with its active qualifiers."""
        out = base
        for note, active in (
            ("at the margin", at),
            ("empty-class resamples above 1 %", flag),
            ("not replicated across training seeds", not_replicated),
        ):
            if active:
                out += f"; {note}"
        return out

    by_level = {}
    for lv in HOLM_LEVELS:
        err = endpoint_mc_error(star, 2.0 * lv - 1.0)[0]
        low = float(percentile_interval(star, 2.0 * lv - 1.0)[0])
        near = bool(err is not None and abs(low) < 2.0 * err)
        by_level[f"{lv:g}"] = {
            "level": lv, "lower_bound": low, "mc_error": err,
            "at_margin": near, "reading": text(near),
        }
    reading = text(bool(at_margin))
    return H5bReading(
        systems=names,
        delta_hat=hat,
        n_resamples=n_resamples,
        lower_95=lower_95,
        lower_975=lower_975,
        mc_error=mc_error,
        at_margin=bool(at_margin),
        p_value=p_value,
        bound_p_disagree=bool((lower_95 > 0.0) != (p_value < 0.05)),
        by_system=by_system,
        empty_flag=flag,
        not_replicated=not_replicated,
        reading=reading,
        label=label_text(seed_id),
        by_level=by_level,
    )


def distinct_states(
    y: np.ndarray, state_index: np.ndarray, seed_index: np.ndarray,
    labels: Sequence[str] = CATEGORIES,
) -> dict[str, int]:
    """Return the number of distinct pairs (seed, state) of each class.

    The class-count rule needs 50 distinct states in each class. An empty
    input gives zero states in each class. Thus a training pool with no
    stable failed origin reads "not estimable (class count)".
    """
    if np.size(state_index) == 0:
        return {name: 0 for name in labels}
    pairs = np.asarray(seed_index) * (int(np.max(state_index)) + 1) + np.asarray(state_index)
    return {
        name: int(len(np.unique(pairs[np.asarray(y) == name]))) for name in labels
    }


def run(
    spec: RQ5Spec,
    seed_id: str,
    stage: str,
    out_dir: Path,
    n_resamples: int = 10_000,
    learner: Learner | None = None,
) -> Mapping[str, object]:
    """Run one stage of this test (the ``RQ5Run`` protocol).

    Stage ``train`` builds the tables of DEV-1 to DEV-4 from the store and
    tunes both models (``t5b_train.train_system``). It writes the
    leave-one-seed-out predictions of each training cell, the models and
    ``t5b_train.json``. Stage ``heldout`` predicts each held-out cell with
    the trained models, then analyzes only the ``t5b_predictions.npz`` of
    each cell. A system with no model is not estimable, and the summary
    records it. A system is estimable if each category has at least
    ``MIN_STATES`` distinct states in the pooled held-out origins.
    ``seed_id`` is the key of the bootstrap stream. Each held-out seed goes
    through ``guard.resolve_seed``. If ``out_dir/overrides.json`` exists,
    one held-out seed is read at its condition (``rq5.variation``). The
    summary goes to ``out_dir/t5b_analysis.json``.

    Raises
    ------
    ValueError
        For an unknown stage, or held-out seeds with different test counts.
    FileExistsError
        If ``t5b_analysis.json`` already exists.
    lpcstudy.rq5.guard.RQ5Refusal
        For a refused seed ID.
    """
    # Import here: t5b_train imports this module (circular import).
    from lpcstudy.rq5 import t5b_train

    # Import here: variation imports this module (circular import).
    from lpcstudy.rq5 import variation

    rng_seed = spec.check(seed_id, stage)
    condition = variation.read_condition(out_dir)
    if condition is not None:
        return variation.t5b_variation(
            spec, seed_id, stage, out_dir, condition, n_resamples=n_resamples
        )
    root = out_dir.parent if out_dir.name == "t5b" else out_dir
    learner = learner or Learner(seed=rng_seed)
    if stage == "train":
        return t5b_train.run_train(spec, root, out_dir, learner, seed_id)
    for held_out in HELD_OUT_SEEDS:
        resolve_seed(held_out)
    target = out_dir / "t5b_analysis.json"
    if target.exists():
        raise FileExistsError(f"{target} already written")
    t5b_train.predict_heldout(spec, root, out_dir, HELD_OUT_SEEDS)
    results: dict[str, object] = {}
    deltas, hats, empties = {}, {}, {}
    blocks: dict[int, dict[str, np.ndarray]] = {b: {} for b in BLOCK_SENSITIVITY}
    refit_deltas: dict[str, list[float]] = {}
    models = t5b_train.load_models(out_dir)
    categories_of = t5b_train.load_categories(out_dir)
    for system in spec.systems:
        cell = CellSpec(system, 0.01, 10_000)
        columns: dict[str, list[np.ndarray]] = {
            k: [] for k in ("y", "lpc", "emp", "state", "seed")
        }
        n_states = 0
        all_labels, all_state, all_seed = [], [], []
        if system not in categories_of or not all(
            (store.cell_directory(root, h, system, cell.label)
             / store.PREDICTIONS_FILE).exists()
            for h in HELD_OUT_SEEDS
        ):
            results[system] = {"estimable": False, "reason": "no trained model"}
            continue
        for position, held_out in enumerate(HELD_OUT_SEEDS):
            data = store.read_predictions(
                store.cell_directory(root, held_out, system, cell.label)
            )
            code = data[LABEL_KEY]
            if n_states and code.shape[0] != n_states:
                raise ValueError("held-out seeds differ in the number of test states")
            n_states = code.shape[0]
            primary = np.nonzero(code != NOT_PRIMARY)
            all_labels.append(np.asarray(CATEGORIES)[code[primary]])
            all_state.append(primary[0])
            all_seed.append(np.full(len(primary[0]), position))
            rows, draws = np.nonzero(data[PRED_LPC_KEY] != NOT_PRIMARY)
            columns["y"].append(np.asarray(CATEGORIES)[code[rows, draws]])
            columns["lpc"].append(np.asarray(CATEGORIES)[data[PRED_LPC_KEY][rows, draws]])
            columns["emp"].append(np.asarray(CATEGORIES)[data[PRED_EMP_KEY][rows, draws]])
            columns["state"].append(rows)
            columns["seed"].append(np.full(len(rows), position))
        joined = {k: np.concatenate(v) for k, v in columns.items()}
        categories = categories_of[system]
        counts = distinct_states(
            np.concatenate(all_labels), np.concatenate(all_state),
            np.concatenate(all_seed),
        )
        estimable = all(counts[c] >= MIN_STATES for c in categories)
        row: dict[str, object] = {
            "distinct_states": counts,
            "categories": list(categories),
            "origins_dropped": {
                c: int(np.sum(np.concatenate(all_labels) == c))
                for c in CATEGORIES if c not in categories
            },
            "estimable": estimable,
        }
        if estimable:
            boot = paired_f1_bootstrap(
                joined["y"], joined["lpc"], joined["emp"], joined["state"],
                joined["seed"], n_states, rng_seed, system, HELD_OUT_SEEDS,
                n_resamples=n_resamples, labels=categories,
            )
            deltas[system], hats[system] = boot.delta, boot.delta_hat
            empties[system] = boot.empty_share
            for width in BLOCK_SENSITIVITY:
                blocks[width][system] = paired_f1_bootstrap(
                    joined["y"], joined["lpc"], joined["emp"], joined["state"],
                    joined["seed"], n_states, rng_seed, system, HELD_OUT_SEEDS,
                    n_resamples=BLOCK_RESAMPLES, block=width, labels=categories,
                ).delta
            refits = t5b_train.refit_predictions(
                root, system, models[system], categories, learner,
                [
                    t5b_train.build_table(
                        store.cell_directory(root, h, system, cell.label)
                    )
                    for h in HELD_OUT_SEEDS
                ],
            )
            refit_deltas[system] = [
                macro_f1(joined["y"], pair[0], categories)
                - macro_f1(joined["y"], pair[1], categories)
                for pair in refits
            ]
            row["refit_delta_hat"] = refit_deltas[system]
            row.update(
                f1_lpc=boot.f1_lpc_hat,
                f1_emp=boot.f1_emp_hat,
                delta_hat=boot.delta_hat,
                empty_share=boot.empty_share,
                unpredicted_lpc=unpredicted_classes(joined["lpc"], categories),
                unpredicted_emp=unpredicted_classes(joined["emp"], categories),
            )
        results[system] = row
    averages = (
        [float(np.mean(v)) for v in zip(*(refit_deltas[n] for n in deltas))]
        if len(deltas) >= 2 else []
    )
    refit_range = (min(averages), max(averages)) if averages else None
    reading = h5b_reading(
        deltas, hats, HELD_OUT_SEEDS, empty_share=empties, refit_range=refit_range
    )
    sensitivity = {}
    for width, per_system in blocks.items():
        if len(per_system) >= 2:
            star = np.mean(list(per_system.values()), axis=0)
            low, _, failed = percentile_interval(star, 0.90)
            sensitivity[str(width)] = {
                "lower_95": float(low),
                "lower_975": float(percentile_interval(star, 0.95)[0]),
                "p_value": (1.0 + float(np.sum(star <= 0.0))) / (len(star) + 1.0),
                "disagrees": bool((low > 0.0) != (reading.lower_95 > 0.0)),
                "failed_resamples": int(failed),
            }
    summary = {
        "systems": results, "h5b": asdict(reading), "label": label_text(HELD_OUT_SEEDS),
        "refit_delta_avg": averages, "block_sensitivity": sensitivity,
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(summary, indent=2, sort_keys=True, default=float))
    return summary


__all__ = [
    "GRID",
    "H5bReading",
    "MatchedFit",
    "PairedF1",
    "SPEC",
    "class_f1",
    "confusion_counts",
    "distinct_states",
    "fit_matched",
    "h5b_reading",
    "macro_f1",
    "paired_f1_bootstrap",
    "run",
    "unpredicted_classes",
]
