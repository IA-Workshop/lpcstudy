"""Train the two T5b diagnosis models and write their predictions.

The study design is docs/study/proposal_and_methods_v3.md (v3). See test
T5b in docs/agent/notes/rq5/plan-t5bde.md, section 2.3. An *origin* is a
pair (test state, noise draw). For each origin, the driver stores the
errors and the deployable features. This module makes the T5b response
labels from them (see ``interventions``). The labeled population is the
*stable failed origins*: the origins whose blend fails within the window
and whose response category is stable.

The module then:

* counts the distinct states of each class against the minimum
  ``MIN_STATES``
* tunes the LPC model (inputs: the deployable profile of the local
  predictability conditions) and the empirical model (inputs: the noisy
  history) with the same learner, grid, folds and rows
  (``diagnosis.fit_matched``)
* writes the label and the two predictions of each origin beside the cell
  (``store.write_predictions``).

Neither model gets an intervention outcome as an input.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

from lpcstudy.contribution import GRID, Learner, make_estimator
from lpcstudy.joint_decisions import realized_policy_horizon
from lpcstudy.rq5 import store
from lpcstudy.rq5.diagnosis import (
    LABEL_KEY,
    NOT_PRIMARY,
    PRED_EMP_KEY,
    PRED_LPC_KEY,
    MatchedFit,
    _class_weights,
    distinct_states,
    fit_matched,
    macro_f1,
    label_text,
    unpredicted_classes,
)
from lpcstudy.rq5.constants import (
    BASE_NOISE,
    BASE_SIZE,
    T5B_CATEGORIES_FILE,
    T5B_MODELS_FILE,
    TRAIN_SEEDS,
)
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.spec import CellSpec, RQ5Spec
from lpcstudy.rq5.interventions import (
    CATEGORIES,
    STABILITY_WINDOWS,
    WINDOW,
    failed_origins,
    relative_gain,
    stable_labels,
    window_loss,
)
from lpcstudy.statistics import MIN_STATES

STEPS = 36
"""Number of stored steps that the tables read."""
THETA = 0.2
"""Failure tolerance of the blend (units of sigma_x)."""
VARIANT = "g2"
"""The PLP intervention of condition 2 that this module reads.

It is candidate G2. That candidate did not pass the validation of the PLP
intervention.
"""
NOISE = BASE_NOISE
"""Noise level of the training cell (fraction of sigma_x)."""
SIZE = BASE_SIZE
"""Library size of the training cell (points)."""
MODELS_FILE = T5B_MODELS_FILE
"""Name of the file of the fitted models."""
CATEGORIES_FILE = T5B_CATEGORIES_FILE
"""Name of the file of the categories of each trained system."""
LENGTHS = ("taps", "base", "full")
"""History length options of the empirical candidates (``history_features``)."""


@dataclass
class OriginTable:
    """Hold the T5b table of one seed and system.

    The shapes use ``n`` states, ``E`` draws and ``W`` history samples.

    Attributes
    ----------
    codes : np.ndarray
        Category code of each counted origin, else ``NOT_PRIMARY``,
        ``(n, E)``. The code is an index into ``CATEGORIES``.
    status : dict[str, int]
        Counts of failed origins for each stability status, and the counts
        ``failed`` and ``total``.
    profile, history : np.ndarray
        Deployable profile ``(n, E, 4)`` and noisy history ``(n, E, W)``.
    shared : np.ndarray
        Residual block, then noise level and log10 library size,
        ``(n, E, 6)``.
    taps : tuple[int, int]
        Embedding dimension and delay (steps).
    """

    codes: np.ndarray
    status: dict[str, int]
    profile: np.ndarray
    history: np.ndarray
    shared: np.ndarray
    taps: tuple[int, int]

    @property
    def primary(self) -> np.ndarray:
        """Return the ``(n, E)`` mask of the counted origins."""
        return self.codes != NOT_PRIMARY


def residual_block(
    weight: np.ndarray,
    cp_err: np.ndarray,
    plp_err: np.ndarray,
    verify_noise: np.ndarray,
    theta: float = THETA,
    window: int = WINDOW,
) -> np.ndarray:
    """Return the baseline residual features, ``(n, E, 4)``.

    The first column is the first step at which the blend residual is above
    ``theta``, or ``window + 1`` if it never is in the window. The other
    three are ``log(RMS + 1e-12)`` of the blend, CP and PLP residuals over
    steps 1 to ``window``. A residual is against the noisy observation.
    """
    duration, event = realized_policy_horizon(
        weight, cp_err, plp_err, verify_noise, theta
    )
    first = np.where(event & (duration <= window), duration, window + 1)
    cut = slice(0, window)
    blend = weight * cp_err + (1.0 - weight) * plp_err
    parts = [blend - verify_noise, cp_err - verify_noise, plp_err - verify_noise]
    logs = [
        np.log(np.sqrt(np.mean(part[..., cut] ** 2, axis=-1)) + 1e-12)
        for part in parts
    ]
    return np.stack([first.astype(np.float64), *logs], axis=-1)


def _weight(raw: np.ndarray) -> np.ndarray:
    """Return the stored weight with a step axis, cut to ``STEPS`` steps."""
    return raw[..., None] if raw.ndim == 2 else raw[..., :STEPS]


def history_features(
    history: np.ndarray, length: str, taps: tuple[int, int]
) -> np.ndarray:
    """Return the raw-history columns of one length option.

    ``taps`` is (``D``, ``tau``): embedding dimension and delay (steps).
    The option ``"taps"`` keeps the ``D`` samples at the delay positions,
    ``"base"`` the last ``(D - 1) tau + 1`` samples, and ``"full"`` the
    whole window.

    Raises
    ------
    ValueError
        If the option is unknown.
    """
    dimension, delay = taps
    width = history.shape[-1]
    if length == "full":
        return history
    if length == "base":
        return history[..., width - ((dimension - 1) * delay + 1):]
    if length == "taps":
        return history[..., width - 1 - np.arange(dimension) * delay]
    raise ValueError(f"unknown history length {length!r}")


def build_table(
    directory: Path,
    theta: float = THETA,
    variant: str = VARIANT,
    stable_only: bool = True,
    noise: float = NOISE,
    size: int = SIZE,
) -> OriginTable:
    """Return the T5b table of one cell from the store of the driver.

    The gains are the relative reductions of the window loss at the windows
    24, 30 and 36, with the baseline weight (``interventions``). The counted
    origins are the stable failed origins at ``theta``. If ``stable_only``
    is False, they are all failed origins, each with its label at the main
    window (a secondary analysis). ``noise`` and ``size`` are the condition
    features of the cell. ``variant`` names the PLP intervention.

    Raises
    ------
    KeyError
        If the cell has no driver array or no ``taps`` meta entry.
    ValueError
        From ``relative_gain``, for a baseline loss that is not positive.
    """
    data = store.read_deployable(directory)
    meta = store.read_meta(directory)
    weight = _weight(data["weight_a5"])
    cp0, plp0 = data["cp_err"][..., :STEPS], data["plp_err"][..., :STEPS]
    verify = data["verify_noise"][..., :STEPS]
    cp1, plp2 = data["cp_err1"], data[f"plp_err2_{variant}"]
    gains = {}
    for window in (WINDOW, *STABILITY_WINDOWS):
        base = window_loss(weight, cp0, plp0, window)
        gains[window] = (
            relative_gain(base, window_loss(weight, cp1, plp0, window)),
            relative_gain(base, window_loss(weight, cp0, plp2, window)),
        )
    label, status = stable_labels(gains)
    failed = failed_origins(weight, cp0, plp0, verify, theta)
    primary = failed & ((status == "stable") | (not stable_only))
    codes = np.where(
        primary, np.searchsorted(np.asarray(CATEGORIES), label), NOT_PRIMARY
    )
    residual = residual_block(weight, cp0, plp0, verify, theta)
    conditions = np.broadcast_to(
        [noise, np.log10(size)], residual.shape[:-1] + (2,)
    )
    taps = tuple(int(v) for v in meta["taps"])  # type: ignore[attr-defined]
    return OriginTable(
        codes=codes,
        status={
            "total": int(failed.size),
            "failed": int(failed.sum()),
            **{
                name: int((failed & (status == name)).sum())
                for name in ("stable", "borderline", "unstable")
            },
        },
        profile=data["profile_test"],
        history=data["history"],
        shared=np.concatenate([residual, conditions], axis=-1),
        taps=(taps[0], taps[1]),
    )


def family_features(
    table: OriginTable, rows: np.ndarray
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Return the LPC and empirical candidate matrices of the rows ``rows``.

    Parameters
    ----------
    table : OriginTable
        The table of one seed.
    rows : np.ndarray
        Mask of the origins, ``(n, E)``.

    Returns
    -------
    lpc, empirical : dict
        Candidate name to a matrix ``(r, p)``: ``r`` selected origins,
        ``p`` features. Both families also get the residual block and the
        condition features.
    """
    shared = table.shared[rows]
    lpc = {"lpc": np.concatenate([table.profile[rows], shared], axis=1)}
    empirical = {
        f"history_{name}": np.concatenate(
            [history_features(table.history, name, table.taps)[rows], shared],
            axis=1,
        )
        for name in LENGTHS
    }
    return lpc, empirical


def _stack(
    tables: Mapping[str, OriginTable],
) -> tuple[dict, dict, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return the counted origins of all tables, one table after another.

    Returns
    -------
    tuple
        The LPC and empirical candidate matrices, then for each row: the
        category name, the table key, the state index and the table index.
    """
    lpc: dict[str, list[np.ndarray]] = {}
    emp: dict[str, list[np.ndarray]] = {}
    labels, seeds, states, origins = [], [], [], []
    for position, (name, table) in enumerate(tables.items()):
        rows = table.primary
        left, right = family_features(table, rows)
        for key, value in left.items():
            lpc.setdefault(key, []).append(value)
        for key, value in right.items():
            emp.setdefault(key, []).append(value)
        state, _ = np.nonzero(rows)
        labels.append(np.asarray(CATEGORIES)[table.codes[rows]])
        seeds.append(np.full(len(state), name))
        states.append(state)
        origins.append(np.full(len(state), position))
    cat = np.concatenate
    return (
        {k: cat(v) for k, v in lpc.items()},
        {k: cat(v) for k, v in emp.items()},
        cat(labels), cat(seeds), cat(states), cat(origins),
    )


def select_categories(counts: Mapping[str, int]) -> tuple[str, ...]:
    """Return the categories with at least ``MIN_STATES`` distinct states.

    The order is that of ``CATEGORIES``. A category below the minimum is
    left out. It is never merged with another category.
    """
    return tuple(c for c in CATEGORIES if counts.get(c, 0) >= MIN_STATES)


def train_system(
    tables: Mapping[str, OriginTable], learner: Learner
) -> dict[str, object]:
    """Tune and fit again both model families of one system.

    Both families get the same rows, folds (leave one seed out), class
    weights, grid and selection metric. The categories are those with at
    least ``MIN_STATES`` distinct states in the training pool, never
    merged. The rows of the other categories are not used, and their counts
    are reported. A system with fewer than two categories is not fitted.

    Returns
    -------
    dict
        ``distinct_states`` and ``origins`` of each of the four classes,
        ``categories`` (those used), ``status`` and ``estimable``. If the
        system is estimable, also ``fits`` (the two ``MatchedFit``),
        ``oof`` (the out-of-fold predictions of the counted origins of each
        seed), ``lpc_cv``, ``emp_cv``, ``oof_f1`` and ``unpredicted``.

    Raises
    ------
    ValueError
        If the two families trained on different rows.
    """
    lpc, emp, y, seeds, states, order = _stack(tables)
    counts = distinct_states(y, states, order)
    categories = select_categories(counts)
    report: dict[str, object] = {
        "distinct_states": counts,
        "origins": {k: int(np.sum(y == k)) for k in CATEGORIES},
        "categories": list(categories),
        "status": {name: t.status for name, t in tables.items()},
        "estimable": len(categories) >= 2,
    }
    if not report["estimable"]:
        return report
    keep = np.isin(y, categories)
    lpc = {k: v[keep] for k, v in lpc.items()}
    emp = {k: v[keep] for k, v in emp.items()}
    y, seeds = y[keep], seeds[keep]
    fit_lpc = fit_matched(lpc, y, seeds, learner, categories)
    fit_emp = fit_matched(emp, y, seeds, learner, categories)
    if not np.array_equal(fit_lpc.train_index, fit_emp.train_index):
        raise ValueError("the two families trained on different rows")
    oof = {}
    for name in tables:
        test = seeds == name
        oof[name] = tuple(
            _refit(fit, matrices[fit.name], y, test, learner, categories)
            for fit, matrices in ((fit_lpc, lpc), (fit_emp, emp))
        )
    report.update(
        fits=(fit_lpc, fit_emp),
        oof=oof,
        lpc_cv=_summary(fit_lpc),
        emp_cv=_summary(fit_emp),
        oof_f1={
            name: [macro_f1(y[seeds == name], p, categories) for p in pair]
            for name, pair in oof.items()
        },
        unpredicted=fit_lpc.unpredicted + fit_emp.unpredicted,
    )
    return report


def _summary(fit: MatchedFit) -> dict[str, object]:
    """Return the report entries of one fit: choice, grid size and score."""
    return {
        "selected": fit.name,
        "setting": fit.setting.name,
        "n_configs": fit.n_configs,
        "cv_best": max(fit.cv_scores.values()),
        "unpredicted": fit.unpredicted,
    }


def _refit(
    fit: MatchedFit,
    matrix: np.ndarray,
    y: np.ndarray,
    test: np.ndarray,
    learner: Learner,
    categories: Sequence[str] = CATEGORIES,
) -> np.ndarray:
    """Return the predictions on the ``test`` rows of a fit on the others.

    The fit uses the candidate and the setting of ``fit``, with class
    weights over ``categories``.
    """
    model = make_estimator("classifier", fit.setting, learner.seed, 1)
    model.fit(matrix[~test], y[~test], sample_weight=_class_weights(y[~test], categories))
    return model.predict(matrix[test])


def write_cell_predictions(
    directory: Path,
    table: OriginTable,
    fits: tuple[MatchedFit, MatchedFit],
    predictions: tuple[np.ndarray, np.ndarray] | None = None,
    categories: Sequence[str] = CATEGORIES,
) -> None:
    """Write the labels and the predictions of both models for one cell.

    Each array holds ``(n, E)`` category codes. The label array keeps every
    counted origin, so the counts of the left-out categories stay readable.
    The prediction arrays are ``NOT_PRIMARY`` except at the origins with a
    category in ``categories``. If ``predictions`` is given (those rows in
    row-major order), the models are not called.

    Raises
    ------
    FileExistsError
        If the cell already has a predictions file.
    """
    rows = table.primary & np.isin(
        table.codes, np.searchsorted(np.asarray(CATEGORIES), list(categories))
    )
    if predictions is None:
        lpc, emp = family_features(table, rows)
        predictions = (
            fits[0].model.predict(lpc[fits[0].name]),
            fits[1].model.predict(emp[fits[1].name]),
        )
    arrays = {LABEL_KEY: table.codes}
    for key, text in zip((PRED_LPC_KEY, PRED_EMP_KEY), predictions):
        codes = np.full(rows.shape, NOT_PRIMARY, dtype=np.int64)
        codes[rows] = np.searchsorted(np.asarray(CATEGORIES), text)
        arrays[key] = codes
    store.write_predictions(directory, arrays)


def tables_for(
    root: Path, seeds: Sequence[str], system: str, cell: str
) -> dict[str, OriginTable]:
    """Return the table of each seed for one system at the cell ``cell``."""
    return {
        seed: build_table(store.cell_directory(root, seed, system, cell))
        for seed in seeds
    }


def save_models(
    directory: Path,
    fits: Mapping[str, tuple[MatchedFit, MatchedFit]],
    categories: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Write the fitted models and the categories of each estimable system.

    Without ``categories``, every system gets all of ``CATEGORIES``.
    """
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(fits), directory / MODELS_FILE)
    used = {
        s: list(categories[s]) if categories else list(CATEGORIES) for s in fits
    }
    (directory / CATEGORIES_FILE).write_text(json.dumps(used, sort_keys=True))


def load_categories(directory: Path) -> dict[str, tuple[str, ...]]:
    """Return the categories of each trained system, or {} with no file."""
    path = directory / CATEGORIES_FILE
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    return {system: tuple(names) for system, names in record.items()}


def load_models(directory: Path) -> dict[str, tuple[MatchedFit, MatchedFit]]:
    """Return the models of ``save_models``.

    The file is local and trusted, so ``joblib.load`` is safe here.
    """
    return joblib.load(directory / MODELS_FILE)


def refit_predictions(
    root: Path,
    system: str,
    fits: tuple[MatchedFit, MatchedFit],
    categories: Sequence[str],
    learner: Learner,
    held_tables: Sequence[OriginTable],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict the held-out origins with four refits, each without one seed.

    Each refit leaves out one of ``TRAIN_SEEDS`` and fits both families on
    the other three. The candidate and the setting of ``fits`` stay fixed.
    ``diagnosis`` reads the range of the refit results for the qualifier
    "not replicated across training seeds". The held-out origins are those
    of ``write_cell_predictions``: counted, with a category in
    ``categories``, in row-major order, and the tables one after another in
    the given order.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        One pair (LPC, empirical) of predicted category names per refit.
    """
    cell = CellSpec(system, NOISE, SIZE).label
    lpc, emp, y, seeds, _, _ = _stack(tables_for(root, TRAIN_SEEDS, system, cell))
    keep = np.isin(y, list(categories))
    y, seeds = y[keep], seeds[keep]
    train = (
        ({k: v[keep] for k, v in lpc.items()}, fits[0]),
        ({k: v[keep] for k, v in emp.items()}, fits[1]),
    )
    held = []
    for table in held_tables:
        rows = table.primary & np.isin(
            table.codes, np.searchsorted(np.asarray(CATEGORIES), list(categories))
        )
        held.append(family_features(table, rows))
    out = []
    for left in TRAIN_SEEDS:
        test = seeds == left
        pair = []
        for position, (matrices, fit) in enumerate(train):
            model = make_estimator("classifier", fit.setting, learner.seed, 1)
            model.fit(
                matrices[fit.name][~test], y[~test],
                sample_weight=_class_weights(y[~test], categories),
            )
            pair.append(np.concatenate(
                [model.predict(features[position][fit.name]) for features in held]
            ))
        out.append((pair[0], pair[1]))
    return out


def run_train(
    spec: RQ5Spec, root: Path, out_dir: Path, learner: Learner, seed_id: str
) -> dict[str, object]:
    """Train each system of ``spec`` on ``TRAIN_SEEDS`` and write the output.

    Each seed goes through ``guard.resolve_seed``. The function writes the
    out-of-fold predictions of each training cell, ``t5b_models.joblib``,
    ``t5b_categories.json`` and ``t5b_train.json``.

    Raises
    ------
    FileExistsError
        If a training cell of an estimable system already has predictions,
        for example in a second call.
    guard.RQ5Refusal
        If a training seed is not available to RQ5 code.
    """
    for seed in TRAIN_SEEDS:
        resolve_seed(seed)
    fits: dict[str, tuple[MatchedFit, MatchedFit]] = {}
    used: dict[str, tuple[str, ...]] = {}
    summary: dict[str, object] = {}
    for system in spec.systems:
        cell = CellSpec(system, NOISE, SIZE).label
        tables = tables_for(root, TRAIN_SEEDS, system, cell)
        result = train_system(tables, learner)
        if result["estimable"]:
            fits[system] = result.pop("fits")  # type: ignore[arg-type]
            used[system] = tuple(result["categories"])  # type: ignore[arg-type]
            oof = result.pop("oof")
            for name, table in tables.items():
                write_cell_predictions(
                    store.cell_directory(root, name, system, cell),
                    table, fits[system], oof[name],  # type: ignore[index]
                    used[system],
                )
        summary[system] = result
    save_models(out_dir, fits, used)
    record = {"systems": summary, "min_states": MIN_STATES,
              "label": label_text(seed_id)}
    (out_dir / "t5b_train.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, default=float)
    )
    return record


def predict_heldout(
    spec: RQ5Spec, root: Path, out_dir: Path, seeds: Sequence[str]
) -> int:
    """Write the predictions of each held-out cell of a trained system.

    A cell that already has predictions is skipped. A system that is not in
    the models file is skipped, and the analysis reports it as "no trained
    model".

    Returns
    -------
    int
        Number of cells written.

    Raises
    ------
    FileNotFoundError
        If the models file or the categories file is missing. A wrong
        ``out_dir`` stops the run, so it cannot read as "not estimable".
    """
    for name in (MODELS_FILE, CATEGORIES_FILE):
        if not (out_dir / name).exists():
            raise FileNotFoundError(f"{out_dir / name} is missing")
    fits = load_models(out_dir)
    used = load_categories(out_dir)
    written = 0
    for system, pair in fits.items():
        cell = CellSpec(system, NOISE, SIZE).label
        for seed in seeds:
            directory = store.cell_directory(root, seed, system, cell)
            if (directory / store.PREDICTIONS_FILE).exists():
                continue
            write_cell_predictions(
                directory, build_table(directory), pair, None, used[system]
            )
            written += 1
    return written


__all__ = [
    "run_train",
    "predict_heldout",
    "GRID",
    "OriginTable",
    "TRAIN_SEEDS",
    "build_table",
    "family_features",
    "history_features",
    "load_categories",
    "load_models",
    "select_categories",
    "residual_block",
    "save_models",
    "tables_for",
    "train_system",
    "unpredicted_classes",
    "write_cell_predictions",
]
