"""Compute the targets of the two decisions from the moments of one system."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.phase_j.allocation_scores import Allocation, allocation_targets
from lpcstudy.phase_j.horizon_scores import Crossing, crossing_time
from lpcstudy.phase_j.system_data import SystemData

MOMENTS: tuple[str, str, str] = ("E_C", "E_P", "C")
"""Names of the moment arrays of a split (squared error units)."""


@dataclass(frozen=True)
class HorizonTargets:
    """Hold the allocation targets of one evaluation horizon.

    Attributes
    ----------
    column : int
        Index of the horizon in ``SystemData.horizons``.
    train, test : Allocation
        Targets of the training and test states.
    """

    column: int
    train: Allocation
    test: Allocation


def horizon_targets(data: SystemData) -> tuple[HorizonTargets, ...]:
    """Return the allocation targets of each evaluation horizon."""
    return tuple(
        HorizonTargets(
            column,
            *(
                allocation_targets(*(split[k][:, step] for k in MOMENTS))
                for split in (data.train, data.test)
            ),
        )
        for column, step in enumerate(data.horizons - 1)
    )


def oracle_crossing(data: SystemData, split: dict[str, np.ndarray]) -> Crossing:
    """Return the crossing times of the oracle hybrid on one split."""
    return crossing_time(*(split[k] for k in MOMENTS), data.noise, data.theta)


def checked_crossing(data: SystemData, part: str) -> Crossing:
    """Return the oracle crossing times of a split, checked with the dump.

    ``part`` is ``"train"`` or ``"test"``.

    Raises
    ------
    ValueError
        If the horizon differs from the dumped one, or ``ceil(T_c)`` from
        ``T`` where ``theta`` is not met exactly.
    """
    split = getattr(data, part)
    cross = oracle_crossing(data, split)
    if not np.array_equal(cross.T, split["T"]) or not (
        np.array_equal(~cross.event, split["T_censored"])
    ):
        raise ValueError(f"{part}: the recomputed horizon differs from split/T")
    check = np.isfinite(cross.T_c) & ~cross.exact
    if np.any(np.ceil(cross.T_c[check]) != cross.T[check]):
        raise ValueError("ceil(T_c) differs from T")
    return cross
