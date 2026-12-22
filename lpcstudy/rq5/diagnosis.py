"""T5b: failure diagnosis with LPC features against a raw-history model (H5b).

**Needs owner review before freeze** (statistics code: ``fit_matched``,
``paired_f1_bootstrap``, ``h5b_reading``).

Both models are the same learner family on the same training origins with the
same folds, class weights and selection metric. The empirical side also tunes
the history length, which is conservative toward it. The primary outcome is
the system-averaged macro-F1 difference between the LPC model and the
empirical model on held-out stable failed origins, with a seed-stratified
moving-block bootstrap over test states (AM-8, AM-28).
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from lpcstudy.contribution import GRID, LABEL, Learner, Setting, make_estimator
from lpcstudy.data import make_rng
from lpcstudy.rq5 import store
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.interventions import CATEGORIES
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.statistics import (
    MIN_STATES,
    block_resample_indices,
    endpoint_mc_error,
    percentile_interval,
)

SPEC = RQ5Spec("t5b", ("train", "heldout"), ("lorenz63", "rossler", "chua"))
HELD_OUT_SEEDS: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(10, 15))
PRACTICAL_MARGIN = 0.05
"""Smallest macro-F1 difference read as meaningful (AM-12)."""
EMPTY_CLASS_FLAG = 0.01
"""Share of resamples with an empty true class that flags a reading (AM-28)."""
SEED_LABELS = ("rq5", "t5b")
BLOCK_SENSITIVITY: tuple[int, ...] = (20, 40)
"""Blocks of the fixed sensitivity rows of the average (AM-11)."""
BLOCK_RESAMPLES = 2000
HOLM_LEVELS: tuple[float, ...] = (0.95, 0.975)
"""One-sided levels of a two-hypothesis Holm step (AM-43)."""
LABEL_KEY = "t5b_label"
PRED_LPC_KEY = "t5b_pred_lpc"
PRED_EMP_KEY = "t5b_pred_emp"
NOT_PRIMARY = -1
"""Code of an origin outside the stable failed population."""
MEETS = "meets the H5b criteria (development)"
NOT_MEETS = "does not meet"
INCONCLUSIVE = "inconclusive"


def label_text(seed_id: str | Sequence[str]) -> str:
    """Return the label of every T5b record (AM-5).

    A pooled record passes the sequence of its seeds; the label names them all.
    """
    seeds = seed_id if isinstance(seed_id, str) else "/".join(seed_id)
    return f"{LABEL.format(seed_id=seeds)}; provisional thresholds"


def _codes(values: np.ndarray, labels: Sequence[str]) -> np.ndarray:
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
        True and predicted labels, equal length.
    labels : sequence of str
        Class names in matrix order.

    Returns
    -------
    np.ndarray
        Integer ``(K, K)`` counts.

    Raises
    ------
    ValueError
        For unequal lengths or an unknown label.
    """
    y, y_hat = np.asarray(y), np.asarray(y_hat)
    if y.shape != y_hat.shape:
        raise ValueError("y and y_hat must have the same shape")
    size = len(labels)
    cells = _codes(y, labels) * size + _codes(y_hat, labels)
    return np.bincount(cells, minlength=size * size).reshape(size, size)


def _f1_from_counts(counts: np.ndarray) -> np.ndarray:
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
    """Return the F1 of each class; a class with no support or prediction is 0.

    Use ``unpredicted_classes`` to count the classes with no prediction.
    """
    return _f1_from_counts(confusion_counts(y, y_hat, labels))


def macro_f1(
    y: np.ndarray, y_hat: np.ndarray, labels: Sequence[str] = CATEGORIES
) -> float:
    """Return the unweighted mean of the class F1 values."""
    return float(class_f1(y, y_hat, labels).mean())


def unpredicted_classes(
    y_hat: np.ndarray, labels: Sequence[str] = CATEGORIES
) -> int:
    """Count the classes that never appear in the predictions (PRIME.4)."""
    present = set(np.asarray(y_hat).ravel().tolist())
    return sum(1 for name in labels if name not in present)


def _class_weights(y: np.ndarray, labels: Sequence[str]) -> np.ndarray:
    counts = {name: int(np.sum(y == name)) for name in labels}
    present = sum(1 for c in counts.values() if c > 0)
    weight = {n: len(y) / (present * c) for n, c in counts.items() if c > 0}
    return np.array([weight[v] for v in y], dtype=np.float64)


@dataclass
class MatchedFit:
    """The selected model of one feature family.

    Attributes
    ----------
    name : str
        Selected candidate feature set.
    setting : Setting
        Selected complexity setting.
    model : object
        The classifier refit on all training origins.
    cv_scores : dict
        ``(candidate, setting)`` to the mean leave-one-seed-out macro-F1.
    n_configs : int
        Candidates times settings searched.
    train_index : np.ndarray
        Indices of the training origins (identical across families).
    folds : tuple[str, ...]
        Held-out seed of each fold, in order.
    unpredicted : int
        Classes with no prediction summed over the CV folds (counted).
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
    """Fit one family with leave-one-seed-out selection of macro-F1.

    Every candidate in ``features`` is crossed with every setting of
    ``learner.grid``. Classes are weighted by inverse frequency in each
    training set. The winner is refit on all origins. Ties go to the earlier
    candidate and the more complex setting, in grid order.

    Parameters
    ----------
    features : mapping
        Candidate name to its ``(n, p)`` matrix. All share ``y``.
    y : np.ndarray
        Category of each training origin.
    seed_id : np.ndarray
        Seed id of each origin; the folds hold out one seed each.
    learner : Learner
        Master seed and grid.
    labels : sequence of str
        Class names.

    Returns
    -------
    MatchedFit

    Raises
    ------
    ValueError
        For no candidates, mismatched lengths, non-finite features or fewer
        than two seeds.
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
    """Paired macro-F1 bootstrap of one system.

    Attributes
    ----------
    f1_lpc, f1_emp, delta : np.ndarray
        ``(B,)`` resampled macro-F1 values and their difference.
    f1_lpc_hat, f1_emp_hat, delta_hat : float
        Values on the original data.
    empty_class_resamples : int
        Resamples in which a class had no true member (counted, AM-28).
    n_resamples, block : int
        Bootstrap size and block length.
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
        """Share of resamples with an empty true class."""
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
    """Bootstrap the paired macro-F1 difference of one system (AM-28).

    **Needs owner review before freeze** (statistics code).

    Within each seed, blocks of ``block`` consecutive test states are drawn in
    time order over all ``n_states`` test states, with
    ``statistics.block_resample_indices``. A stable failed origin is kept with
    the multiplicity of its state. Both models use the same resample. Seeds are
    strata; each has its own stream, so systems and seeds are independent.

    Parameters
    ----------
    y, pred_lpc, pred_emp : np.ndarray
        True and predicted category of each primary origin.
    state_index : np.ndarray
        Test state (``0..n_states-1``) of each origin.
    seed_index : np.ndarray
        Position in ``seed_labels`` of each origin's seed.
    n_states : int
        Test states per seed, primary or not.
    rng_seed : int
        Master seed.
    system : str
        System name, a stream label.
    seed_labels : sequence of str
        Seed ids in index order; stream labels.
    n_resamples : int
        ``B`` (10 000 for the primary, 2000 elsewhere).
    block : int
        Block length.
    labels : sequence of str
        Class names.

    Returns
    -------
    PairedF1

    Raises
    ------
    ValueError
        For inconsistent lengths, an out-of-range index or ``B < 20``.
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
    """The system-averaged outcome and its development reading.

    Attributes
    ----------
    systems : tuple[str, ...]
        Estimable systems in the average.
    delta_hat : float
        Average of the per-system ``delta_hat``.
    n_resamples : int
        ``B``.
    lower_95, lower_975 : float
        One-sided 5 % and 2.5 % lower bounds of the average (AM-8).
    mc_error : float or None
        Monte Carlo error of the bound at ``level``.
    at_margin : bool
        ``|bound| < 2 * mc_error`` at ``level`` (AM-9); label only.
    p_value : float
        ``(1 + #{delta* <= 0}) / (B + 1)``; 1 if inconclusive (AM-8).
    bound_p_disagree : bool
        ``lower_95 > 0`` disagrees with ``p_value < 0.05`` (counted).
    by_system : dict
        Per system ``delta_hat``, 5 % lower bound and 95 % upper bound.
    empty_flag : bool
        Some system had empty-class resamples above 1 % (AM-28).
    not_replicated : bool
        The range of the refit ``delta_hat`` contains 0 (AM-10).
    reading : str
        Development reading with qualifiers; no verdict word.
    label : str
        The AM-5 label.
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
    """At-margin label and reading at each of ``HOLM_LEVELS`` (AM-9, AM-43)."""


def h5b_reading(
    delta_by_system: Mapping[str, np.ndarray],
    delta_hat: Mapping[str, float],
    seed_id: str | Sequence[str],
    practical: float = PRACTICAL_MARGIN,
    level: float = 0.95,
    empty_share: Mapping[str, float] | None = None,
    refit_range: tuple[float, float] | None = None,
) -> H5bReading:
    """Read the system-averaged macro-F1 difference (AM-8, AM-10, AM-22).

    **Needs owner review before freeze** (statistics code).

    ``delta_by_system`` holds only the estimable systems. With fewer than two,
    the reading is "inconclusive" and the p-value is 1. Otherwise it is "meets
    the H5b criteria (development)" if the 5 % lower bound of the average is
    above 0 and the average is at least ``practical``, else "does not meet".
    The Holm-adjusted reading is made in ``family.holm_family``.

    Parameters
    ----------
    delta_by_system : mapping
        System to its ``(B,)`` resampled differences, drawn independently.
    delta_hat : mapping
        System to its difference on the original data.
    seed_id : str or sequence of str
        Id for the label.
    practical : float
        Smallest average difference read as meaningful.
    level : float
        One-sided level of the at-margin label (the Holm-used level).
    empty_share : mapping, optional
        System to its share of resamples with an empty true class.
    refit_range : tuple, optional
        Smallest and largest ``delta_hat`` over the leave-one-training-seed-out
        refits.

    Returns
    -------
    H5bReading

    Raises
    ------
    ValueError
        For unequal resample counts or a system missing from ``delta_hat``.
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
    """Return the number of distinct (seed, state) pairs of each class (AM-27).

    An empty input has zero states in every class (AM-44: a training pool with
    no stable failed origin reads "not estimable (class count)", AM-22).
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
    """Run a T5b stage (the ``RQ5Run`` protocol).

    Stage ``train`` builds the tables of DEV-1 to DEV-4 from the store, tunes
    both models (``t5b_train.train_system``), writes the leave-one-seed-out
    predictions of each training cell, the models and ``t5b_train.json``.
    Stage ``heldout`` predicts each held-out cell with the trained models
    (a system without a model is not estimable, counted), then analyzes the
    predictions as below.

    ``seed_id`` keys the bootstrap stream. Each held-out seed goes through
    ``guard.resolve_seed``. A system is estimable if every category has at
    least ``MIN_STATES`` distinct states in the pooled held-out origins
    (AM-27). If ``out_dir/overrides.json`` exists, one held-out seed is read at
    the condition it names (``rq5.variation``). Reads each cell's ``t5b_predictions.npz`` only, which the T5b fit stage writes (AM-32). The summary is written
    to ``out_dir/t5b_analysis.json``.

    Raises
    ------
    ValueError
        For an unknown stage.
    lpcstudy.rq5.guard.RQ5Refusal
        For a refused seed id.
    """
    from lpcstudy.rq5 import t5b_train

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
