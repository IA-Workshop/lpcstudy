"""Count the special cases of one cell of the study."""

from __future__ import annotations

import numpy as np

from lpc.state.fit_quality import lm_summary
from lpcstudy.counts.counters import (
    CELL_COUNTERS,
    CELL_DENOMINATORS,
    KINDS,
    moment_counters,
)
from lpcstudy.evaluation.clipping import (
    DRAW_COLUMN,
    DRAW_COUNTERS,
    ENTRY_COUNTERS,
)
from lpcstudy.evaluation.draws import LM_FIELDS
from lpcstudy.evaluation.moments import EnsembleMoments
from lpcstudy.evaluation.scoring import EvaluationDraws
from lpcstudy.records import SplitData


def cell_id(label: str, noise: float, library_size: int, core: bool) -> str:
    """Return the id of a cell in ``handling.cells``.

    The form is ``<label>|rho=<g>|n_lib=<n>|core``, or ``sweep`` in place of
    ``core``.
    """
    kind = "core" if core else "sweep"
    return f"{label}|rho={noise:g}|n_lib={library_size}|{kind}"


def _new_kind() -> dict:
    """Return an empty record of one kind, with all counts and denominators 0.

    The record has the keys ``counts`` and ``denominators``.
    """
    return {
        "counts": dict.fromkeys(CELL_COUNTERS, 0),
        "denominators": dict.fromkeys(CELL_DENOMINATORS, 0),
    }


def _add_to_kind(
    kind: dict,
    handled: np.ndarray,
    clip_entries: dict[str, int],
    moment: dict[str, int] | None,
    denominators: dict[str, int],
) -> None:
    """Add the per-state columns, entry totals and moment counters to a kind.

    The function changes ``kind`` in place. ``handled`` has one row for each
    state and one column for each name of ``DRAW_COUNTERS``. ``moment`` is
    the output of ``moment_counters``, or None.
    """
    counts = kind["counts"]
    for name in DRAW_COUNTERS:
        counts[name] += int(handled[:, DRAW_COLUMN[name]].sum())
    for name in ENTRY_COUNTERS:
        counts[name] += int(clip_entries[name])
        counts["error_clips"] += int(clip_entries[name])
    for name, value in (moment or {}).items():
        counts[name] += int(value)
    for name, value in denominators.items():
        kind["denominators"][name] += int(value)


LMParts = dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
"""For each kind, the ``(residual, accepted, late_progress)`` arrays of each
computation of the cell."""


def _lm_arrays(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten and join the arrays of a number of computations.

    If there are no computations, the three arrays are empty.
    """
    if not parts:
        return (
            np.zeros(0),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )
    return tuple(
        np.concatenate([part[i].ravel() for part in parts]) for i in range(3)
    )


def lm_block(parts: LMParts, noise: float, dof: int) -> dict:
    """Return the ``lm`` block of a cell record.

    The block is a summary of the Levenberg-Marquardt fits. Each fit is the
    iterative search that estimates one start state from noisy data. The
    block is only reported. No verdict reads it, and it is not in ``totals``.

    ``parts`` holds the arrays of each kind. A missing kind has no
    computations. ``noise`` is the noise level ``rho`` (dimensionless).
    ``dof`` is ``D - m``, the embedding dimension minus the state dimension.
    It is the number of degrees of freedom of the goodness-of-fit reference.

    The result is ``lm_summary`` of all estimates of the cell, and
    ``by_kind``, the summary of each kind. A kind without estimates has
    ``n_estimates`` 0 and None values.
    """
    by_kind = {
        kind: lm_summary(*_lm_arrays(parts.get(kind, [])), noise, dof)
        for kind in KINDS
    }
    pooled = [part for kind in KINDS for part in parts.get(kind, [])]
    return {**lm_summary(*_lm_arrays(pooled), noise, dof), "by_kind": by_kind}


def cell_record(kinds: dict[str, dict], lm: dict | None = None) -> dict:
    """Assemble a cell record from its kinds. A missing kind counts as 0.

    The counts and denominators are the sums over ``KINDS``. ``by_kind``
    keeps the parts. If ``lm`` (the ``lm_block``) is given, the record has
    it under the key ``lm``.
    """
    full = {kind: kinds.get(kind) or _new_kind() for kind in KINDS}
    record = {
        "counts": {
            name: sum(full[k]["counts"][name] for k in KINDS)
            for name in CELL_COUNTERS
        },
        "by_kind": full,
        "denominators": {
            name: sum(full[k]["denominators"][name] for k in KINDS)
            for name in CELL_DENOMINATORS
        },
    }
    if lm is not None:
        record["lm"] = lm
    return record


def _lm_part(
    source: EnsembleMoments | EvaluationDraws, name: str, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the Levenberg-Marquardt arrays of a computation.

    Raises
    ------
    ValueError
        If an array is missing, or an array does not have the shape
        ``shape``.
    """
    arrays = tuple(getattr(source, field_name) for field_name in LM_FIELDS)
    if any(a is None for a in arrays):
        raise ValueError(
            f"{name}: carries no Levenberg-Marquardt arrays "
            "(built by hand or a view)"
        )
    if any(a.shape != shape for a in arrays):
        raise ValueError(
            f"{name}: Levenberg-Marquardt arrays have shapes "
            f"{[a.shape for a in arrays]}, expected {shape} each"
        )
    return arrays


def cell_handling(
    splits: dict[str, SplitData],
    n_oracle_draws: int,
    reference_horizon: int,
    noise: float,
    dof: int,
) -> dict:
    """Return the handling record of one cell, from the counts it stored.

    The record sums over the splits. The function computes no forecast again
    and makes no random draw. ``n_oracle_draws`` is the number ``M`` of
    oracle draws for each state. ``reference_horizon`` is in steps. ``noise``
    and ``dof`` are those of ``lm_block``.

    The result is ``{counts, by_kind, denominators, lm}``.

    Raises
    ------
    ValueError
        If the moments or draws of a split have no counts or no
        Levenberg-Marquardt arrays (made by hand, or after a subset). Also
        if the arrays do not have the shape of the draws.
    """
    kinds = {"oracle": _new_kind(), "eval": _new_kind()}
    lm_parts: LMParts = {"oracle": [], "eval": []}
    for name, data in splits.items():
        moments, evals = data.moments, data.evals
        source = f"split {name!r}"
        _require_counts(moments, f"{source}: moments")
        shape = (len(moments.handled), n_oracle_draws)
        lm_parts["oracle"].append(_lm_part(moments, f"{source} moments", shape))
        _add_moments(
            kinds["oracle"], moments, n_oracle_draws, reference_horizon
        )
        if evals is not None:
            _require_counts(evals, f"{source}: evaluation draws")
            shape = (len(moments.handled), evals.cp_err.shape[1])
            lm_parts["eval"].append(
                _lm_part(evals, f"{source} evaluation draws", shape)
            )
            _add_evals(kinds["eval"], evals)
    return cell_record(kinds, lm_block(lm_parts, noise, dof))


def _require_counts(part: EnsembleMoments | EvaluationDraws, name: str) -> None:
    """Make sure that the moments or the draws of a split have their counts.

    Raises
    ------
    ValueError
        If a count is missing.
    """
    if part.handled is None or part.clip_entries is None:
        raise ValueError(f"{name} carry no counts (built by hand or a view)")


def _add_moments(
    kind: dict, moments: EnsembleMoments, n_draws: int, reference_horizon: int
) -> None:
    """Add the counts of the oracle moments of one split to ``kind``."""
    n_states, n_horizons = len(moments.handled), len(moments.horizons)
    estimates = n_states * n_draws
    _add_to_kind(
        kind,
        moments.handled,
        moments.clip_entries,
        moment_counters(moments, reference_horizon),
        {
            "states": n_states,
            "estimates": estimates,
            "error_entries": estimates * n_horizons,
            "href_draws": estimates,
            "moment_entries": n_states * n_horizons,
        },
    )


def _add_evals(kind: dict, evals: EvaluationDraws) -> None:
    """Add the counts of the evaluation draws of one split to ``kind``."""
    n_states, n_draws, n_horizons = evals.cp_err.shape
    estimates = n_states * n_draws
    _add_to_kind(
        kind,
        evals.handled,
        evals.clip_entries,
        None,
        {
            "estimates": estimates,
            "error_entries": estimates * n_horizons,
            "href_draws": estimates,
            "eval_draws": estimates,
        },
    )


def check_record(
    handled: dict[str, int],
    clip_entries: dict[str, int],
    n_states: int,
    n_draws: int,
    n_horizons: int,
    noise: float,
    dof: int,
    lm: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    """Return the handling record of a validation check (V3 or V4).

    These checks make their own forecasts, so they are not cells.
    ``handled`` holds the column sums of ``DrawBatch.handled``, by name.
    ``clip_entries`` holds the totals of ``ENTRY_COUNTERS``. ``lm`` holds the
    ``(residual, accepted, late_progress)`` arrays, with one value for each
    estimate. The record keeps only their summary. ``noise`` and ``dof`` are
    those of ``lm_block``.

    The result is a cell record with only the ``check`` kind filled.

    Raises
    ------
    ValueError
        If an array does not have ``n_states * n_draws`` values.
    """
    if any(np.size(a) != n_states * n_draws for a in lm):
        raise ValueError(
            f"check_record: expected {n_states * n_draws} estimates per array, "
            f"got {[np.size(a) for a in lm]}"
        )
    kind = _new_kind()
    matrix = np.array(
        [[handled[name] for name in DRAW_COUNTERS]], dtype=np.int64
    )
    _add_to_kind(
        kind,
        matrix,
        clip_entries,
        None,
        {
            "states": n_states,
            "estimates": n_states * n_draws,
            "error_entries": n_states * n_draws * n_horizons,
            "href_draws": n_states * n_draws,
        },
    )
    return cell_record({"check": kind}, lm_block({"check": [lm]}, noise, dof))
