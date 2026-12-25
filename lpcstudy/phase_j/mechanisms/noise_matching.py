"""Ask why the library size changes the correlation of the errors (H2e)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.phase_j.estimates import resample_indices
from lpcstudy.phase_j.mechanisms.descriptions import (
    group_median,
    median_row,
    spearman_row,
    terciles,
)
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS


# E-H2e: library size and correlation.
def h2e_block(
    data: SystemData,
    arrays: dict[str, np.ndarray],
    seed: int,
    n_resamples: int,
    block: int,
) -> dict:
    """Return the E-H2e block for each noise level of the library sweep.

    The block uses the sweep states. ``n_resamples`` and ``block`` are the
    number of resamples and the block length (states) of the interval.
    """
    n_sweep = int(arrays["meta/n_test_sweep"])
    profile = data.test["profile_oracle"][:n_sweep]
    index = resample_indices(
        n_sweep,
        n_resamples,
        block,
        make_rng(seed, data.system, "bootstrap", "phase-J-H2e"),
    )
    strata = {
        name: terciles(profile[:, j]) for j, name in enumerate(CONDITIONS)
    }
    sizes = [int(v) for v in arrays["h1a/n_lib"]]
    return {
        "n_sweep_states": n_sweep,
        "library_ends": [min(sizes), max(sizes)],
        "levels": {
            f"{float(rho):g}": _h2e_level(
                _library_change(arrays, f"{float(rho):g}", sizes), strata, index
            )
            for rho in arrays["h1a/noise_levels"]
        },
    }


@dataclass(frozen=True)
class _LibraryChange:
    """Hold what changes from the smallest to the largest library, per state.

    Attributes
    ----------
    delta_r : np.ndarray
        Change of ``R``. NaN where a squared analog seed error is not valid.
    delta_c : np.ndarray
        Change of the error correlation. NaN where one is not finite.
    corr : tuple[np.ndarray, np.ndarray]
        Error correlations at the smallest and the largest library.
    """

    delta_r: np.ndarray
    delta_c: np.ndarray
    corr: tuple[np.ndarray, np.ndarray]

    @property
    def valid(self) -> np.ndarray:
        """Return the mask of the states with both changes."""
        return np.isfinite(self.delta_r) & np.isfinite(self.delta_c)


def _library_change(
    arrays: dict[str, np.ndarray], rho: str, sizes: list[int]
) -> _LibraryChange:
    """Return the changes at one noise level ``rho`` of the sweep.

    A squared seed error is valid if it is finite and positive.
    """
    errors = arrays[f"h1a/rho={rho}/seed_sq"]
    s_lo, s_hi = (errors[:, sizes.index(n)] for n in (min(sizes), max(sizes)))
    c_lo, c_hi = (
        arrays[f"sweep/rho={rho}|n_lib={n}/err_corr_href"]
        for n in (min(sizes), max(sizes))
    )
    seed_ok = np.isfinite(s_lo) & np.isfinite(s_hi) & (s_lo > 0) & (s_hi > 0)
    corr_ok = np.isfinite(c_lo) & np.isfinite(c_hi)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_r = np.where(seed_ok, 0.5 * (np.log(s_hi) - np.log(s_lo)), np.nan)
        delta_c = np.where(corr_ok, c_hi - c_lo, np.nan)
    return _LibraryChange(delta_r, delta_c, (c_lo, c_hi))


def _h2e_level(
    change: _LibraryChange,
    strata: dict[str, tuple[np.ndarray, list]],
    index: np.ndarray,
) -> dict:
    """Return E-H2e at one noise level."""
    valid, (c_lo, c_hi) = change.valid, change.corr
    corr_ok = np.isfinite(change.delta_c)
    defined = valid & (c_lo != 0.0) & (c_hi != 0.0)
    parts = {
        "all": _h2e_part(change, valid, index),
        "both_defined": _h2e_part(change, defined, index),
    }
    return {
        "n_valid": int(valid.sum()),
        "n_seed_excluded": int(np.isnan(change.delta_r).sum()),
        "n_corr_nonfinite": int((~corr_ok).sum()),
        "n_corr_zero_smallest": int(np.sum(corr_ok & (c_lo == 0.0))),
        "n_corr_zero_largest": int(np.sum(corr_ok & (c_hi == 0.0))),
        "n_both_defined": int(defined.sum()),
        "median_corr": {
            "smallest": float(np.median(c_lo[corr_ok])),
            "largest": float(np.median(c_hi[corr_ok])),
        },
        "median_delta_R": float(np.median(change.delta_r[valid])),
        "by_tercile": _h2e_terciles(change, strata),
        "parts": parts,
        "reading": _h2e_reading(parts),
        "figure": {
            "delta_R": change.delta_r[valid].tolist(),
            "delta_corr": change.delta_c[valid].tolist(),
            "zero_at_smallest": (c_lo == 0.0)[valid].tolist(),
        },
    }


def _h2e_part(
    change: _LibraryChange, mask: np.ndarray, index: np.ndarray
) -> dict:
    """Return the statistics and the reading of one set of states."""
    valid = change.valid
    part = {
        "median_delta_corr": median_row(change.delta_c, index, mask),
        # Outside ``mask``, the inputs are placeholders. They are never read.
        "spearman_delta_corr_delta_R": spearman_row(
            np.where(valid, change.delta_c, 0.0),
            np.where(valid, change.delta_r, 0.0),
            index,
            mask,
        ),
    }
    return {**part, "reading": h2e_part_reading(part)}


def _h2e_reading(parts: dict[str, dict]) -> str:
    """Return the primary reading, if the sensitivity part agrees with it."""
    primary = parts["all"]["reading"]
    if primary == parts["both_defined"]["reading"]:
        return primary
    return "not determined (depends on the zero-variance convention)"


def _h2e_terciles(
    change: _LibraryChange, strata: dict[str, tuple[np.ndarray, list]]
) -> dict[str, dict]:
    """Return the changes by tercile of each condition and of ``delta_R``."""
    delta_c, delta_r, valid = change.delta_c, change.delta_r, change.valid
    by = {
        name: {
            "cuts": cuts,
            "median_delta_corr": group_median(delta_c, valid, groups),
            "mean_delta_corr": _group_mean(delta_c, valid, groups),
            "median_delta_R": group_median(delta_r, valid, groups),
        }
        for name, (groups, cuts) in strata.items()
    }
    dr_groups = np.full(len(valid), -1)  # invalid states: no group
    dr_groups[valid], dr_cuts = terciles(delta_r[valid])
    by["delta_R"] = {
        "cuts": dr_cuts,
        "median_delta_corr": group_median(delta_c, valid, dr_groups),
        "median_delta_R": group_median(delta_r, valid, dr_groups),
    }
    return by


def _group_mean(
    values: np.ndarray, mask: np.ndarray, groups: np.ndarray
) -> list[float | None]:
    """Return the mean of the masked values of each tercile, or None."""
    members = [values[mask & (groups == g)] for g in range(3)]
    return [float(part.mean()) if part.size else None for part in members]


def h2e_part_reading(part: dict) -> str:
    """Return the E-H2e reading of one state set (``docs/phase_j.md``)."""
    m_lo, m_hi = part["median_delta_corr"]["ci"]
    s_lo, s_hi = part["spearman_delta_corr_delta_R"]["ci"]
    if (s_lo is not None and s_lo > 0) or (m_hi is not None and m_hi < 0):
        return "not consistent"
    if m_lo is not None and m_lo > 0 and s_hi is not None and s_hi < 0:
        return "consistent"
    return "not determined"
