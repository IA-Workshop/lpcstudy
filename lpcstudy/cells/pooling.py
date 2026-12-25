"""Stack the states of several cells, so that one fit can use them all."""

from __future__ import annotations

import numpy as np

from lpcstudy.evaluation.draws import LM_FIELDS, stack_optional
from lpcstudy.evaluation.moments import CORRELATION_FIELDS, EnsembleMoments
from lpcstudy.evaluation.scoring import EvaluationDraws

STATE_FIELDS = (
    "mean_cp",
    "mean_plp",
    "sq_cp",
    "sq_plp",
    "cross",
    "analog_seed",
    "est_seed",
    "noise_sens",
)
"""Fields of ``EnsembleMoments`` that every cell has, one row per state."""


def concat_moments(parts: list[EnsembleMoments]) -> EnsembleMoments:
    """Stack the moments of a number of cells with the same horizons.

    Raises
    ------
    ValueError
        If only some parts have a correlation field or a ``handled`` array.
    """
    if len(parts) == 1:
        return parts[0]
    kept_keys = set.intersection(*(set(p.kept) for p in parts))
    return EnsembleMoments(
        horizons=parts[0].horizons,
        kept={k: np.concatenate([p.kept[k] for p in parts]) for k in kept_keys},
        handled=_stack_handled(parts),
        clip_entries=_sum_entries(parts),
        clip_cross_ref=stack_optional([p.clip_cross_ref for p in parts]),
        **{
            k: stack_optional([getattr(p, k) for p in parts]) for k in LM_FIELDS
        },
        **_stack_correlations(parts),
        **{
            k: np.concatenate([getattr(p, k) for p in parts])
            for k in STATE_FIELDS
        },
    )


def _stack_correlations(
    parts: list[EnsembleMoments],
) -> dict[str, np.ndarray | None]:
    """Stack the correlation fields. All parts must have a field, or none.

    Raises
    ------
    ValueError
        If only some parts have a field.
    """
    stacked = {}
    for key in CORRELATION_FIELDS:
        present = [getattr(p, key) is not None for p in parts]
        if any(present) and not all(present):
            raise ValueError(f"cannot stack moments: only some carry {key!r}")
        stacked[key] = (
            np.concatenate([getattr(p, key) for p in parts])
            if all(present)
            else None
        )
    return stacked


def concat_evals(parts: list[EvaluationDraws]) -> EvaluationDraws:
    """Stack the evaluation draws of a number of cells with the same horizons.

    Raises
    ------
    ValueError
        If only some parts have a ``handled`` array.
    """
    if len(parts) == 1:
        return parts[0]
    stacked = {
        k: np.concatenate([getattr(p, k) for p in parts])
        for k in parts[0].__dict__
        if k
        not in (
            "horizons",
            "handled",
            "clip_entries",
            "clip_sign_ref",
            *LM_FIELDS,
        )
    }
    return EvaluationDraws(
        horizons=parts[0].horizons,
        handled=_stack_handled(parts),
        clip_entries=_sum_entries(parts),
        clip_sign_ref=stack_optional([p.clip_sign_ref for p in parts]),
        **{
            k: stack_optional([getattr(p, k) for p in parts]) for k in LM_FIELDS
        },
        **stacked,
    )


def _stack_handled(parts: list) -> np.ndarray | None:
    """Stack the per-state ``handled`` arrays of a number of cells.

    Return None if no part has one.

    Raises
    ------
    ValueError
        If only some parts have a ``handled`` array.
    """
    present = [p.handled is not None for p in parts]
    if any(present) and not all(present):
        raise ValueError("cannot stack: only some parts carry 'handled'")
    return np.concatenate([p.handled for p in parts]) if all(present) else None


def _sum_entries(parts: list) -> dict[str, int] | None:
    """Add the ``clip_entries`` totals of a number of cells.

    Return None if a part does not have them.
    """
    if any(p.clip_entries is None for p in parts):
        return None
    return {
        k: sum(p.clip_entries[k] for p in parts) for k in parts[0].clip_entries
    }
