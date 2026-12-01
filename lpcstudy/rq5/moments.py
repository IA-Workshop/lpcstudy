"""Oracle moments over groups of noise draws (the C2 core, AM-34, AM-35).

``ensemble_moments`` averages over all oracle draws of a state. Here the draws
are cut into equal groups along the draw axis, ``ensemble_moments`` runs on each
group, and the group moments are kept so a later step can form a mean, a
leave-one-group-out jackknife, or the moments of any subset of groups. The
group-mean of the additive moments equals the one-pass moment up to
summation order, and exactly so when there is one group.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpcstudy.ensemble import (
    AnalogLibrary,
    EnsembleMoments,
    ForecastSetup,
    ensemble_moments,
)

ADDITIVE = ("mean_cp", "mean_plp", "sq_cp", "sq_plp", "cross")
"""Moments that are plain means over draws, so group means combine linearly."""


@dataclass(frozen=True)
class GroupMoments:
    """Moments of each group of oracle draws.

    Attributes
    ----------
    horizons : np.ndarray
        Horizons in steps, ``(nH,)``.
    moments : dict[str, np.ndarray]
        ``mean_cp``, ``mean_plp``, ``sq_cp``, ``sq_plp``, ``cross``, each
        ``(n, G, nH)``.
    analog_seed_sq, est_seed_sq : np.ndarray
        Mean squared whitened analog mismatch and estimation error per group,
        ``(n, G)``.
    noise_sens : np.ndarray
        Per-group retrieval spread, ``(n, G)``. It is a spread about each
        group's own mean, so it is not combined across groups.
    handled : np.ndarray
        Per-state handling counts summed over groups, ``(n, 8)`` int64.
    clip_entries : dict[str, int]
        Entry counters summed over groups.
    group_size : int
        Draws per group.
    """

    horizons: np.ndarray
    moments: dict[str, np.ndarray]
    analog_seed_sq: np.ndarray
    est_seed_sq: np.ndarray
    noise_sens: np.ndarray
    handled: np.ndarray
    clip_entries: dict[str, int]
    group_size: int

    @property
    def n_groups(self) -> int:
        """Return the number of groups."""
        return self.analog_seed_sq.shape[1]


def grouped_moments(
    setup: ForecastSetup,
    library: AnalogLibrary,
    split: str,
    unit_noise: np.ndarray,
    horizons: np.ndarray,
    groups: int,
    reference_horizon: int | None = None,
) -> GroupMoments:
    """Run ``ensemble_moments`` on each of ``groups`` equal blocks of draws.

    Parameters
    ----------
    setup, library, split, horizons, reference_horizon
        As in ``ensemble_moments``.
    unit_noise : np.ndarray
        Standard-normal query noise ``(n, M, D)``; group ``g`` takes draws
        ``[g M/G, (g+1) M/G)``.
    groups : int
        Number of groups ``G``; ``M`` must be a multiple of it.

    Returns
    -------
    GroupMoments
        The per-group moments.

    Raises
    ------
    ValueError
        If ``groups`` is not positive or does not divide ``M``.
    """
    n_draws = unit_noise.shape[1]
    if groups < 1 or n_draws % groups:
        raise ValueError(f"{groups} groups do not divide {n_draws} draws")
    size = n_draws // groups
    parts: list[EnsembleMoments] = [
        ensemble_moments(
            setup,
            library,
            split,
            unit_noise[:, g * size : (g + 1) * size],
            horizons,
            reference_horizon=reference_horizon,
        )
        for g in range(groups)
    ]
    entries = {
        key: sum(p.clip_entries[key] for p in parts)
        for key in parts[0].clip_entries
    }
    return GroupMoments(
        horizons=np.asarray(horizons),
        moments={
            k: np.stack([getattr(p, k) for p in parts], axis=1)
            for k in ADDITIVE
        },
        analog_seed_sq=np.stack([p.analog_seed**2 for p in parts], axis=1),
        est_seed_sq=np.stack([p.est_seed**2 for p in parts], axis=1),
        noise_sens=np.stack([p.noise_sens for p in parts], axis=1),
        handled=sum(p.handled for p in parts),
        clip_entries=entries,
        group_size=size,
    )


def combine_groups(
    grouped: GroupMoments, keep: np.ndarray | None = None
) -> dict[str, np.ndarray]:
    """Return the moments over the draws of the kept groups.

    Parameters
    ----------
    grouped : GroupMoments
        Output of ``grouped_moments``.
    keep : np.ndarray, optional
        Boolean ``(G,)`` mask of groups to include (all by default); a
        leave-one-group-out jackknife drops one.

    Returns
    -------
    dict[str, np.ndarray]
        The additive moments ``(n, nH)`` plus ``analog_seed`` and
        ``est_seed`` ``(n,)``: the square roots of the mean squares.

    Raises
    ------
    ValueError
        If ``keep`` has the wrong length or keeps no group.
    """
    mask = (
        np.ones(grouped.n_groups, dtype=bool)
        if keep is None
        else np.asarray(keep, dtype=bool)
    )
    if mask.shape != (grouped.n_groups,) or not mask.any():
        raise ValueError("keep must select at least one of the groups")
    out = {k: v[:, mask].mean(axis=1) for k, v in grouped.moments.items()}
    out["analog_seed"] = np.sqrt(grouped.analog_seed_sq[:, mask].mean(axis=1))
    out["est_seed"] = np.sqrt(grouped.est_seed_sq[:, mask].mean(axis=1))
    return out
