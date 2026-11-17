"""The T5a NGRC stage: per-seed refit, penalty choice and stored errors.

The structure of each cell is frozen (``rq5-10-ngrc-frozen-draft.json``). Each
seed refits it on its own noisy library series and chooses the penalty on the
grid by the AM-17 loss: mean squared error at h = 30, clipped at 10 ``sigma_x``,
over every construction and calibration origin and all draws. A configuration
is excluded when more than 1 % of its rollouts leave ``|y| <= 10`` or are
non-finite within 120 steps. If the choice sits at an edge of the grid, the
grid is extended once. The errors of the first test states go to the store
beside the cell (``store.write_ngrc``), with every clip and non-finite count.
"""

from __future__ import annotations

import json
import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from lpcstudy.contribution import LABEL
from lpcstudy.ensemble import clip_errors
from lpcstudy.rq5 import store, tuning
from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.ngrc import NgrcConfig, count_excursions, fit_ridge, rollout
from lpcstudy.rq5.origins import build_origins
from lpcstudy.rq5.spec import CellSpec
from lpcstudy.rq5.sweep import BASE_NOISE, BASE_SIZE, VARIATIONS

if TYPE_CHECKING:
    from lpcstudy.pipeline import Study

DRAFT = Path(__file__).resolve().parents[2] / "docs/agent/notes/rq5/rq5-10-ngrc-frozen-draft.json"
STRUCTURE_KEY = {"rossler_hyper": "hyper7"}
EDGE_EXTENSION = {"low": 1e-13, "high": 10.0}
STATES = 1000
"""Test states scored (the T5a primary set, AM-3)."""
H_STORE = 240


def t5a_cells(system: str) -> tuple[CellSpec, ...]:
    """Return the cells T5a and its T5f rows read: the core and the T5a variations.

    The horizon and higher-dimension rows reuse the core cell.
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

    The base cell is ``core``; a noise cell is ``rho<noise>`` and a size cell
    is ``n<size>``.

    Raises
    ------
    ValueError
        For a cell that varies noise and size together or has a variant.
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
    """Return the frozen structure of a cell (the penalty is a placeholder).

    Raises
    ------
    KeyError
        For an unknown system or cell.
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
    """Return the admissible row of lowest loss; ties go to the smaller alpha.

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
    config: NgrcConfig, data: tuning.TuneData, alphas: Sequence[float]
) -> list[dict[str, float]]:
    tuning.memory_guard(len(data.series), tuning.feature_count(config, 1))
    center = data.center if config.odd_only else None
    rows = []
    truth = data.future[:, tuning.H_LOSS - 1][:, None]
    for model in fit_ridge(config, data.series, alphas, center=center):
        pred = rollout(model, data.windows, tuning.H_ROLL)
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
    config: NgrcConfig, data: tuning.TuneData
) -> tuple[Mapping[str, float], list[dict[str, float]], str]:
    """Choose the penalty of one seed by the AM-17 loss, with one extension.

    Returns
    -------
    chosen : mapping
        The selected row.
    rows : list
        Every scored penalty, extension included.
    extension : str
        ``""``, ``"low"`` or ``"high"``: the edge that triggered the extension.
    """
    rows = _score(config, data, tuning.ALPHA_GRID)
    chosen = pick_alpha(rows)
    extension = ""
    if chosen["alpha"] == min(tuning.ALPHA_GRID):
        extension = "low"
    elif chosen["alpha"] == max(tuning.ALPHA_GRID):
        extension = "high"
    if extension:
        rows += _score(config, data, (EDGE_EXTENSION[extension],))
        chosen = pick_alpha(rows)
    return chosen, rows, extension


def clipped_errors(
    prediction: np.ndarray, truth: np.ndarray
) -> tuple[np.ndarray, dict[str, int]]:
    """Return the errors against the truth after the v3 clip, and the counts.

    Non-finite predictions take the clip value, as for PLP; the counts of
    clipped and non-finite entries are returned, never dropped silently.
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
    study : lpcstudy.pipeline.Study
        The seed's study (the device must match the store's).
    system : str
        System name.
    spec : CellSpec
        The cell.
    seed_id : str
        Development seed id.
    stored : mapping
        The cell's ``deployable.npz`` arrays; the origins' windows and the
        library series must equal ``history`` and ``training_series``.
    digest : str
        The store's ``main_digest``.
    states : int
        Test states to score.

    Returns
    -------
    errors : np.ndarray
        ``(states, E, H_STORE)``.
    record : dict
        Structure, penalty table, choice, counts and timings.

    Raises
    ------
    ValueError
        If the context digest, the library series or the windows differ from
        the store's.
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
    """Fit and store one cell; a stored cell is not refitted.

    Returns
    -------
    dict
        The stage record, or ``{"skipped": True}``.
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
