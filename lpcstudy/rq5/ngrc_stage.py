"""Fit the NGRC forecaster again on each seed, and store its test errors.

The study design is docs/study/proposal_and_methods_v3.md (v3). The
next-generation reservoir computing (NGRC) forecaster is the benchmark of
the hybrid comparison test. See test T5a in
docs/agent/notes/rq5/plan-t5a.md, section 2.3. An *origin* is a pair
(test state, noise draw).

The structure of each cell is frozen in
``rq5-10-ngrc-frozen-draft.json``. Each seed fits the structure again on
its own noisy library series. It chooses the ridge penalty ``alpha`` on
the grid by the loss: the mean squared error at step 30, with each error
clipped at 10 ``sigma_x``. The mean is over every origin of the
construction and calibration splits and over all draws. A configuration
is *excluded* if more than 1 % of its rollouts are non-finite or leave
``|y| <= 10`` within 120 steps. If the choice is at an edge of the grid,
the grid gets one more value at that edge. The errors of the first test
states go to the store beside the cell (``store.write_ngrc``), with each
count of clipped and non-finite values.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lpcstudy.evaluation.clipping import clip_errors
from lpcstudy.phase_j.analysis import LABEL
from lpcstudy.rq5 import store, tuning
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.ngrc import NgrcConfig, count_excursions, fit_ridge, rollout
from lpcstudy.rq5.origins import build_origins
from lpcstudy.rq5.spec import CellSpec
from lpcstudy.rq5.sweep import BASE_NOISE, BASE_SIZE, VARIATIONS

if TYPE_CHECKING:
    from lpcstudy.cells.study import Study

DRAFT = Path(__file__).resolve().parents[2] / "docs/agent/notes/rq5/rq5-10-ngrc-frozen-draft.json"
"""Path of the file of the frozen NGRC structures."""
STRUCTURE_KEY = {"rossler_hyper": "hyper7"}
"""Key in the structure file of a system with a key other than its name."""
EDGE_EXTENSION = {"low": 1e-13, "high": 10.0}
"""Penalty ``alpha`` added at each edge of the grid (dimensionless)."""
STATES = 1000
"""Number of test states to score: the first 1000, the primary set of T5a."""
H_STORE = 240
"""Number of forecast steps of the stored errors (steps)."""


def t5a_cells(system: str) -> tuple[CellSpec, ...]:
    """Return the cells of the hybrid comparison test and of its variations.

    The cells are the core cell and the noise and library variations of
    the robustness sweep that apply to t5a. The horizon and
    higher-dimension variations use the core cell again.
    """
    cells = [CellSpec(system, BASE_NOISE, BASE_SIZE)]
    for row in VARIATIONS:
        if "t5a" not in row.tests:
            continue
        if row.axis == "noise":
            cells.append(CellSpec(system, float(row.value), BASE_SIZE))
        elif row.axis == "library":
            cells.append(CellSpec(system, BASE_NOISE, int(row.value)))
    return tuple(cells)


def structure_name(spec: CellSpec) -> str:
    """Return the key of a cell in the structure file.

    The base cell is ``core``. A noise cell is ``rho<noise>``, and a size
    cell is ``n<size>``. The ``D10`` variant of the core cell (embedding
    dimension 10) is also ``core``.

    Raises
    ------
    ValueError
        For a cell that changes noise and size together, a variant other
        than ``D10``, or a ``D10`` cell that is not the core cell.
    """
    if spec.variant and spec.variant != "D10":
        raise ValueError("variant cells have no NGRC structure")
    if spec.variant:
        if spec.noise != BASE_NOISE or spec.size != BASE_SIZE:
            raise ValueError("only the core cell has a D = 10 NGRC structure")
        return "core"
    if spec.noise == BASE_NOISE and spec.size == BASE_SIZE:
        return "core"
    if spec.size == BASE_SIZE:
        return f"rho{spec.noise:g}"
    if spec.noise == BASE_NOISE:
        return f"n{spec.size}"
    raise ValueError(f"no NGRC structure for {spec.label}")


def load_structure(
    system: str, spec: CellSpec, draft: Mapping[str, object] | None = None
) -> NgrcConfig:
    """Return the frozen structure of a cell.

    The penalty ``alpha = 1e-6`` is a placeholder. A ``D10`` cell uses the
    structure ``hyper10``. The default ``draft`` is the file ``DRAFT``.

    Raises
    ------
    KeyError
        For an unknown system or cell.
    ValueError
        From ``structure_name``, for a cell with no structure.
    """
    record = draft or json.loads(DRAFT.read_text())
    tag = STRUCTURE_KEY.get(system, system)
    if spec.variant == "D10":
        tag = "hyper10"
    name = structure_name(spec)
    entry = record["systems"][tag]  # type: ignore[index]
    row = entry["core"] if name == "core" else entry["cells"][name]
    return NgrcConfig(
        row["k"], row["s"], row["m"], row["basis"], row["odd_only"], alpha=1e-6
    )


def pick_alpha(rows: Sequence[Mapping[str, float]]) -> Mapping[str, float]:
    """Return the admissible row with the lowest loss.

    A row is admissible if it is not excluded and its loss is finite. A tie
    goes to the smaller ``alpha``.

    Raises
    ------
    ValueError
        If every row is excluded or non-finite.
    """
    pool = [
        r for r in rows if not r["excluded"] and np.isfinite(r["loss"])
    ]
    if not pool:
        raise ValueError("no admissible penalty")
    return min(pool, key=lambda r: (r["loss"], r["alpha"]))


def _score(
    config: NgrcConfig,
    data: tuning.TuneData,
    alphas: Sequence[float],
    forward: Callable[..., np.ndarray] = rollout,
) -> list[dict[str, float]]:
    """Score each penalty of ``alphas`` for one structure.

    Each row has the penalty, the loss at step 30, the count of non-finite
    errors at step 30, the fraction of divergent rollouts, and the flag
    ``excluded``. ``forward`` is ``ngrc.rollout`` or a function with the same
    arguments, such as ``ngrc_rollout.rollout_device``.

    Raises
    ------
    MemoryError
        From ``tuning.memory_guard``, if the free memory is too small.
    """
    tuning.memory_guard(len(data.series), tuning.feature_count(config, 1))
    center = data.center if config.odd_only else None
    rows = []
    truth = data.future[:, tuning.H_LOSS - 1][:, None]
    for model in fit_ridge(config, data.series, alphas, center=center):
        pred = forward(model, data.windows, tuning.H_ROLL)
        loss, nonfinite = tuning.clipped_loss(pred[..., tuning.H_LOSS - 1], truth)
        share = float(tuning.diverged(pred).mean())
        rows.append({
            "alpha": model.config.alpha,
            "loss": loss,
            "nonfinite_h30": nonfinite,
            "diverged": share,
            "excluded": share > tuning.EXCLUDE_FRACTION,
        })
    return rows


def choose_penalty(
    config: NgrcConfig,
    data: tuning.TuneData,
    forward: Callable[..., np.ndarray] = rollout,
) -> tuple[Mapping[str, float], list[dict[str, float]], str]:
    """Choose the penalty of one seed by the loss, with one grid extension.

    If the choice is the smallest or the largest value of
    ``tuning.ALPHA_GRID``, the value of ``EDGE_EXTENSION`` at that edge is
    also scored, and the choice is made again over all rows. ``forward`` is
    the rollout function (see ``_score``).

    Returns
    -------
    chosen : mapping
        The selected row.
    rows : list
        Every scored penalty, extension included.
    extension : str
        ``""``, ``"low"`` or ``"high"``: the edge that caused the
        extension, or none.

    Raises
    ------
    ValueError
        If no row is admissible.
    """
    rows = _score(config, data, tuning.ALPHA_GRID, forward)
    chosen = pick_alpha(rows)
    extension = ""
    if chosen["alpha"] == min(tuning.ALPHA_GRID):
        extension = "low"
    elif chosen["alpha"] == max(tuning.ALPHA_GRID):
        extension = "high"
    if extension:
        rows += _score(config, data, (EDGE_EXTENSION[extension],), forward)
        chosen = pick_alpha(rows)
    return chosen, rows, extension


def clipped_errors(
    prediction: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    """Return the errors against the truth after the clip of v3, and counts.

    The clip is that of the physics-based forecaster (PLP) in
    ``clipping.clip_errors``. A non-finite prediction takes the clip value.
    The counts of the clipped and of the non-finite entries are returned.
    No entry is dropped silently.
    """
    _, error, masks = clip_errors(prediction, prediction, truth)
    return error, {
        "clipped": int(masks.plp.sum()),
        "nonfinite": int(masks.nonfinite.sum()),
    }


def fit_cell(
    study: Study,
    system: str,
    spec: CellSpec,
    seed_id: str,
    stored: Mapping[str, np.ndarray],
    digest: str,
    states: int = STATES,
) -> tuple[np.ndarray, dict[str, object]]:
    """Fit, choose the penalty and score the first test states of one cell.

    Parameters
    ----------
    study : lpcstudy.cells.study.Study
        The study of the seed. Its device must be that of the store.
    system : str
        System name.
    spec : CellSpec
        The cell.
    seed_id : str
        Development seed id.
    stored : mapping
        The arrays of ``deployable.npz`` of the cell. The windows of the
        origins must equal ``history``, and the library series must equal
        ``training_series``.
    digest : str
        The ``main_digest`` of the store.
    states : int
        Number of test states to score.

    Returns
    -------
    errors : np.ndarray
        Clipped errors, ``(states, E, H_STORE)``, for ``E`` draws
        (sigma_x).
    record : dict
        Structure, penalty table, choice, counts and timings.

    Raises
    ------
    ValueError
        If the context digest, the library series or the windows differ
        from those of the store, or if no penalty is admissible.
    """
    start = time.time()
    config = load_structure(system, spec)
    data = tuning.build_data(
        study, system, study.context(system).embed_dim, spec.noise, spec.size, seed_id
    )
    ctx = study.context(system)
    if ctx.meta["main_digest"] != digest:
        raise ValueError("context digest differs from the store's")
    if not np.array_equal(data.series, stored["training_series"]):
        raise ValueError("library series differs from the store's")
    chosen, rows, extension = choose_penalty(config, data)
    final = replace(config, alpha=float(chosen["alpha"]))
    center = data.center if final.odd_only else None
    model = fit_ridge(final, data.series, center=center)[0]
    origins = build_origins(
        study, ctx, "test", spec.noise, data.windows.shape[1],
        length=2 * ctx.history + 1, seed_id=seed_id,
    )
    windows = origins.windows[:states]
    if not np.array_equal(windows, stored["history"][:states]):
        raise ValueError("test windows differ from the store's")
    prediction = rollout(model, windows, H_STORE)
    truth = origins.future_clean[:states, None, :H_STORE]
    errors, counts = clipped_errors(prediction, truth)
    record = {
        "label": LABEL.format(seed_id=seed_id) + "; provisional thresholds",
        "system": system,
        "cell": spec.label,
        "structure": {
            "k": config.k, "s": config.s, "m": config.degree,
            "basis": config.basis, "odd_only": config.odd_only,
        },
        "alpha": float(chosen["alpha"]),
        "alpha_extension": extension,
        "alpha_at_lowest_grid_value": bool(chosen["alpha"] <= 1e-13),
        "selection_loss": float(chosen["loss"]),
        "penalties": rows,
        "tuning_origins": int(data.windows.shape[0] * data.windows.shape[1]),
        "test_origins": int(windows.shape[0] * windows.shape[1]),
        "counts": {
            **counts,
            "excursion_steps": int(count_excursions(model, prediction).sum()),
            "diverged_share_test": float(tuning.diverged(prediction[..., :120]).mean()),
        },
        "main_digest": digest,
        "seconds": time.time() - start,
        "peak_rss_gb": tuning.peak_rss_gb(),
    }
    return errors, record


def run_cell(
    study: Study, root: Path, system: str, spec: CellSpec, seed_id: str
) -> dict[str, object]:
    """Fit and store one cell. A cell with stored NGRC errors is skipped.

    Returns
    -------
    dict
        The stage record, or ``{"skipped": True}``.

    Raises
    ------
    RQ5Refusal
        If ``guard.resolve_seed`` refuses the seed.
    """
    resolve_seed(seed_id)
    directory = store.cell_directory(root, seed_id, system, spec.label)
    if (directory / store.NGRC_FILE).exists():
        return {"skipped": True}
    stored = store.read_deployable(directory)
    digest = store.read_meta(directory)["digests"]["main_digest"]  # type: ignore[index]
    errors, record = fit_cell(study, system, spec, seed_id, stored, digest)
    store.write_ngrc(directory, errors, record)
    return record
