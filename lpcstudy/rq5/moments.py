"""Compute the oracle moments of each group of noise draws.

A *moment* is a mean over the noise draws of a state, such as ``E[e_C^2]``.
Here ``e_C`` and ``e_P`` are the errors of the analog forecaster (CP) and
the physics-based forecaster (PLP) against the noise-free truth. *Oracle*
values use the true state.

``moments.ensemble_moments`` takes the mean over all oracle draws of a
state. This module cuts the draws into equal groups along the draw axis,
runs ``ensemble_moments`` on each group, and keeps the moments of each
group. A later step can then form the mean, a leave-one-group-out
jackknife, or the moments of any subset of the groups. The mean over the
groups of an additive moment is equal to the one-pass moment, but for the
order of the sums. With one group the two are equal bit for bit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.setup import ForecastSetup
from lpcstudy.evaluation.moments import EnsembleMoments, ensemble_moments

ADDITIVE = ("mean_cp", "mean_plp", "sq_cp", "sq_plp", "cross")
"""Moments that are plain means over the draws.

The mean of their group values is the moment of all the draws.
"""


@dataclass(frozen=True)
class GroupMoments:
    """Hold the moments of each group of oracle draws.

    Shapes use ``n`` states, ``G`` groups and ``nH`` horizons.

    Attributes
    ----------
    horizons : np.ndarray
        Horizons, ``(nH,)`` (steps).
    moments : dict[str, np.ndarray]
        ``mean_cp``, ``mean_plp`` (sigma_x) and ``sq_cp``, ``sq_plp``,
        ``cross`` (squared error units), each ``(n, G, nH)``.
    analog_seed_sq, est_seed_sq : np.ndarray
        Mean square of the whitened analog mismatch and of the estimation
        error in each group, ``(n, G)`` (dimensionless).
    noise_sens : np.ndarray
        Retrieval spread of each group, ``(n, G)`` (dimensionless). It is a
        spread about the mean of its own group, so the groups do not
        combine.
    handled : np.ndarray
        Handling counts of each state, summed over the groups, ``(n, 8)``,
        int64.
    clip_entries : dict[str, int]
        Entry counters, summed over the groups.
    group_size : int
        Number of draws in each group.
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

    The shapes use ``n`` states, ``M`` draws and ``D`` coordinates.

    Parameters
    ----------
    setup, library, split, horizons, reference_horizon
        As in ``ensemble_moments``.
    unit_noise : np.ndarray
        Standard-normal query noise, ``(n, M, D)`` (dimensionless). Group
        ``g`` takes the draws ``[g M/G, (g+1) M/G)``.
    groups : int
        Number of groups ``G``. ``M`` must be a multiple of ``G``.

    Returns
    -------
    GroupMoments
        The moments of each group.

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
        Boolean mask ``(G,)`` of the groups to include. The default
        includes all groups. A leave-one-group-out jackknife drops one.

    Returns
    -------
    dict[str, np.ndarray]
        The additive moments, ``(n, nH)``. Also ``analog_seed`` and
        ``est_seed``, ``(n,)``: the square roots of the mean squares
        (dimensionless).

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
