"""T5b training stage: tables from the driver's store, matched fits, predictions.

The driver stores per-origin errors and deployable features. This module turns
them into the T5b response labels (stable failed origins, AM-4), reports the
class counts per distinct state against the AM-27 minimum, tunes the LPC and
empirical models with the same learner, grid, folds and rows
(``diagnosis.fit_matched``), and writes each origin's label and predictions
beside the cell (``store.write_predictions``, AM-32). Neither model sees
intervention outcomes as inputs.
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

TRAIN_SEEDS: tuple[str, ...] = tuple(f"DEV-{n}" for n in range(1, 5))
STEPS = 36
THETA = 0.2
VARIANT = "g2"
"""PLP condition-2 intervention read here: G2, not validated (AM-42)."""
NOISE = 0.01
SIZE = 10_000
MODELS_FILE = "t5b_models.joblib"
CATEGORIES_FILE = "t5b_categories.json"
LENGTHS = ("taps", "base", "full")


@dataclass
class OriginTable:
    """The T5b table of one seed and system.

    Attributes
    ----------
    codes : np.ndarray
        ``(n, E)`` category code of each stable failed origin, else
        ``NOT_PRIMARY``.
    status : dict[str, int]
        Counts of failed origins by stability status, and ``failed``/``total``.
    profile : np.ndarray
        Deployable profile, ``(n, E, 4)``.
    history : np.ndarray
        Noisy history windows, ``(n, E, W)``.
    shared : np.ndarray
        Residual block and conditions, ``(n, E, 6)``.
    taps : tuple[int, int]
        Embedding dimension and delay.
    """

    codes: np.ndarray
    status: dict[str, int]
    profile: np.ndarray
    history: np.ndarray
    shared: np.ndarray
    taps: tuple[int, int]

    @property
    def primary(self) -> np.ndarray:
        """Boolean ``(n, E)`` mask of the stable failed origins."""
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

    The columns are the first step at which the blend residual crosses
    ``theta`` (``window + 1`` if it does not), and the log RMS over steps
    1 to ``window`` of the blend, CP and PLP residuals against the noisy
    observation.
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
    return raw[..., None] if raw.ndim == 2 else raw[..., :STEPS]


def history_features(
    history: np.ndarray, length: str, taps: tuple[int, int]
) -> np.ndarray:
    """Return the raw-history columns of one length option.

    ``taps`` keeps the D samples at the delay positions, ``base`` the last
    ``(D - 1) tau + 1`` samples and ``full`` the whole window.

    Raises
    ------
    ValueError
        For an unknown option.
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
    """Build the T5b table of one cell from the driver's store.

    Gains are relative reductions of the window loss at windows 24, 30 and 36
    under the baseline weight (``interventions``). The primary population is
    the stable failed origins at ``theta``; with ``stable_only`` false it is
    every failed origin with its point label (secondary analysis a). ``noise``
    and ``size`` are the cell's condition features.

    Raises
    ------
    KeyError
        If the cell lacks a driver array or the ``taps`` meta entry.
    ValueError
        From ``relative_gain`` for a non-positive baseline loss.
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
        One seed's table.
    rows : np.ndarray
        Boolean ``(n, E)`` mask of origins.

    Returns
    -------
    lpc, empirical : dict
        Candidate name to ``(rows, p)``. Both share the residual block and
        the conditions.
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

    The order is that of ``CATEGORIES``. Categories below the minimum are
    dropped, never merged (AM-42).
    """
    return tuple(c for c in CATEGORIES if counts.get(c, 0) >= MIN_STATES)


def train_system(
    tables: Mapping[str, OriginTable], learner: Learner
) -> dict[str, object]:
    """Tune and refit both families of one system on the training seeds.

    Both families get the same rows, folds (leave-one-seed-out), class
    weights, grid and selection metric. The categories are those with at
    least ``MIN_STATES`` distinct states in the training pool (AM-27, AM-42),
    never merged; the rows of the others are not used, and their counts are
    reported. A system with fewer than two categories is not fitted.

    Returns
    -------
    dict
        ``distinct_states`` and ``origins`` per class (all four, so the B and
        C counts are reported), ``categories`` (those used), ``estimable``,
        and, if estimable, ``fits`` (the two ``MatchedFit``), ``oof`` (the
        leave-one-seed-out predictions of each seed's primary origins) and
        report entries.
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
    """Write a cell's labels and both models' predictions, once (AM-32).

    Arrays are ``(n, E)`` category codes. The label array keeps every stable
    failed origin, so the counts of the dropped categories stay readable;
    the prediction arrays are ``NOT_PRIMARY`` off the origins whose category
    is in ``categories`` (AM-42). With ``predictions`` (those rows in
    row-major order) the models are not called.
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
    """Build the table of each seed for one system."""
    return {
        seed: build_table(store.cell_directory(root, seed, system, cell))
        for seed in seeds
    }


def save_models(
    directory: Path,
    fits: Mapping[str, tuple[MatchedFit, MatchedFit]],
    categories: Mapping[str, Sequence[str]] | None = None,
) -> None:
    """Write the fitted models and the categories of every estimable system."""
    directory.mkdir(parents=True, exist_ok=True)
    joblib.dump(dict(fits), directory / MODELS_FILE)
    used = {
        s: list(categories[s]) if categories else list(CATEGORIES) for s in fits
    }
    (directory / CATEGORIES_FILE).write_text(json.dumps(used, sort_keys=True))


def load_categories(directory: Path) -> dict[str, tuple[str, ...]]:
    """Read the categories each system was trained on (AM-42)."""
    path = directory / CATEGORIES_FILE
    if not path.exists():
        return {}
    record = json.loads(path.read_text())
    return {system: tuple(names) for system, names in record.items()}


def load_models(directory: Path) -> dict[str, tuple[MatchedFit, MatchedFit]]:
    """Read the models saved by ``save_models`` (a local, trusted file)."""
    return joblib.load(directory / MODELS_FILE)


def refit_predictions(
    root: Path,
    system: str,
    fits: tuple[MatchedFit, MatchedFit],
    categories: Sequence[str],
    learner: Learner,
    held_tables: Sequence[OriginTable],
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Predict held-out origins with the four leave-one-training-seed-out refits.

    Each refit drops one of ``TRAIN_SEEDS`` and refits both families on the
    other three, with the selected candidate and setting of ``fits`` kept
    fixed (AM-10, AM-43). The held-out primary origins are those of
    ``write_cell_predictions``: ``table.primary`` in ``categories``, in
    row-major order, tables concatenated in the order given.

    Returns
    -------
    list[tuple[np.ndarray, np.ndarray]]
        One ``(LPC, empirical)`` pair of predicted category names per refit.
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
    """Train every system of ``spec`` on ``TRAIN_SEEDS`` and write the outputs.

    Each seed goes through ``guard.resolve_seed``. Writes the out-of-fold
    predictions of each training cell, ``t5b_models.joblib`` and
    ``t5b_train.json``; a second call raises ``FileExistsError``.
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
    """Write predictions of every held-out cell of a trained system.

    Returns the number of cells written; a cell with predictions is not
    rewritten. Systems absent from an existing models file are skipped
    (reported by the analysis as "no trained model").

    Raises
    ------
    FileNotFoundError
        If the models file or the categories file is missing: a wrong
        ``out_dir`` must stop the run, not read as "not estimable" (AM-43).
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
