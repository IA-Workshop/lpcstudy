"""Hold what the clip-sensitivity block reads, and check it."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.config import StudyConfig
from lpcstudy.records import Cell, FittedRules, RuleScores


@dataclass(frozen=True)
class ClipInputs:
    """Hold the arrays and results of one system that the block reads.

    Attributes
    ----------
    cell : Cell
        The core cell (all splits, all horizons, with evaluation draws).
    rules : FittedRules
        The rules fitted on the core cell.
    weights : dict[str, np.ndarray]
        Weight of each rule on the test split, shape ``(n, E, nH)`` for
        ``nH`` horizons (dimensionless).
    scores : dict[str, RuleScores]
        Scores of the test split: the baseline of the recomputation.
    noise_cells, library_cells : dict
        The noise sweep and the library sweep.
    results : dict
        The results so far. The block skips an absent criterion.
    config : StudyConfig
        Configuration.
    """

    cell: Cell
    rules: FittedRules
    weights: dict[str, np.ndarray]
    scores: dict[str, RuleScores]
    noise_cells: dict[float, Cell]
    library_cells: dict[tuple[float, int], Cell]
    results: dict
    config: StudyConfig


def _arrays_missing(cells: list) -> str | None:
    """Return a reason if a moments object lacks one of the two clip arrays.

    ``cells`` has pairs ``(name, moments)``. The arrays are ``handled`` and
    ``clip_cross_ref``.
    """
    for name, moments in cells:
        if moments.handled is None or moments.clip_cross_ref is None:
            return (
                f"clip arrays absent in {name} moments (hand-built, or made "
                "without a reference horizon)"
            )
    return None


def _cp_clips(objects: list) -> int:
    """Return the sum of ``error_clips_cp`` over the objects with totals.

    The function skips views, because they have no totals.
    """
    return int(
        sum(
            o.clip_entries["error_clips_cp"]
            for o in objects
            if o.clip_entries is not None
        )
    )


def _unique_cells(*groups: dict) -> list:
    """Return the distinct cells of the sweep dictionaries, in a stable order.

    A cell can be in both dictionaries.
    """
    seen: dict[int, object] = {}
    for group in groups:
        for cell in group.values():
            seen.setdefault(id(cell), cell)
    return list(seen.values())


def refusal_reason(inputs: ClipInputs) -> str | None:
    """Return why the block cannot be computed, or None if it can.

    The reasons are absent clip arrays, or a clipped CP error (the CP
    hypothesis of ``perturb``).
    """
    splits = inputs.cell.splits
    sweeps = _unique_cells(inputs.noise_cells, inputs.library_cells)
    named = [
        (f"core {name}", splits[name].moments)
        for name in ("construction", "calibration", "test")
    ]
    named += [
        (f"sweep cell {i}", cell.splits["test"].moments)
        for i, cell in enumerate(sweeps)
    ]
    reason = _arrays_missing(named)
    if reason is not None:
        return reason
    if any(
        splits[name].evals.clip_sign_ref is None
        for name in ("calibration", "test")
    ):
        return "clip_sign_ref absent in the core evaluation draws"
    n_cp = _cp_clips(
        [
            *(s.moments for s in splits.values()),
            *(s.evals for s in splits.values() if s.evals is not None),
            *(cell.splits["test"].moments for cell in sweeps),
        ]
    )
    return f"CP clip sentinel nonzero ({n_cp} entries)" if n_cp else None
