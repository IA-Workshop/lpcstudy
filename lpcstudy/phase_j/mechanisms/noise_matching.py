"""Ask why the library size changes the correlation of the errors (H2e)."""

from __future__ import annotations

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
    sizes = [int(v) for v in arrays["h1a/n_lib"]]
    ends = (int(np.argmin(sizes)), int(np.argmax(sizes)))
    index = resample_indices(
        n_sweep,
        n_resamples,
        block,
        make_rng(seed, data.system, "bootstrap", "phase-J-H2e"),
    )
    strata = {
        name: terciles(profile[:, j]) for j, name in enumerate(CONDITIONS)
    }
    levels = {}
    for rho in arrays["h1a/noise_levels"]:
        key = f"{float(rho):g}"
        errors = arrays[f"h1a/rho={key}/seed_sq"]
        levels[key] = _h2e_level(
            tuple(errors[:, column] for column in ends),
            tuple(
                arrays[f"sweep/rho={key}|n_lib={sizes[column]}/err_corr_href"]
                for column in ends
            ),
            strata,
            index,
        )
    return {
        "n_sweep_states": n_sweep,
        "library_ends": [sizes[column] for column in ends],
        "levels": levels,
    }


def _h2e_level(
    seed_sq: tuple[np.ndarray, np.ndarray],
    corr: tuple[np.ndarray, np.ndarray],
    strata: dict[str, tuple[np.ndarray, list]],
    index: np.ndarray,
) -> dict:
    """Return E-H2e at one noise level.

    ``seed_sq`` and ``corr`` hold the squared analog seed errors and the error
    correlations per state, at the smallest and at the largest library.
    """
    (s_lo, s_hi), (c_lo, c_hi) = seed_sq, corr
    seed_ok = np.isfinite(s_lo) & np.isfinite(s_hi) & (s_lo > 0) & (s_hi > 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        delta_r = np.where(seed_ok, 0.5 * (np.log(s_hi) - np.log(s_lo)), np.nan)
    corr_ok = np.isfinite(c_lo) & np.isfinite(c_hi)
    delta_c = np.where(corr_ok, c_hi - c_lo, np.nan)
    valid = seed_ok & corr_ok
    defined = valid & (c_lo != 0.0) & (c_hi != 0.0)
    parts = {}
    for part, mask in (("all", valid), ("both_defined", defined)):
        # Outside ``mask``, the inputs are placeholders. They are never read.
        parts[part] = {
            "median_delta_corr": median_row(delta_c, index, mask),
            "spearman_delta_corr_delta_R": spearman_row(
                np.where(valid, delta_c, 0.0),
                np.where(valid, delta_r, 0.0),
                index,
                mask,
            ),
        }
        parts[part]["reading"] = h2e_part_reading(parts[part])
    primary = parts["all"]["reading"]
    final = (
        primary
        if primary == parts["both_defined"]["reading"]
        else "not determined (depends on the zero-variance convention)"
    )
    return {
        "n_valid": int(valid.sum()),
        "n_seed_excluded": int((~seed_ok).sum()),
        "n_corr_nonfinite": int((~corr_ok).sum()),
        "n_corr_zero_smallest": int(np.sum(corr_ok & (c_lo == 0.0))),
        "n_corr_zero_largest": int(np.sum(corr_ok & (c_hi == 0.0))),
        "n_both_defined": int(defined.sum()),
        "median_corr": {
            "smallest": float(np.median(c_lo[corr_ok])),
            "largest": float(np.median(c_hi[corr_ok])),
        },
        "median_delta_R": float(np.median(delta_r[valid])),
        "by_tercile": _h2e_terciles(delta_c, delta_r, valid, strata),
        "parts": parts,
        "reading": final,
        "figure": {
            "delta_R": delta_r[valid].tolist(),
            "delta_corr": delta_c[valid].tolist(),
            "zero_at_smallest": (c_lo == 0.0)[valid].tolist(),
        },
    }


def _h2e_terciles(
    delta_c: np.ndarray,
    delta_r: np.ndarray,
    valid: np.ndarray,
    strata: dict[str, tuple[np.ndarray, list]],
) -> dict[str, dict]:
    """Return the changes by tercile of each condition and of ``delta_R``."""
    by = {}
    for name, (groups, cuts) in strata.items():
        by[name] = {
            "cuts": cuts,
            "median_delta_corr": group_median(delta_c, valid, groups),
            "mean_delta_corr": [
                (
                    float(delta_c[valid & (groups == g)].mean())
                    if (valid & (groups == g)).any()
                    else None
                )
                for g in range(3)
            ],
            "median_delta_R": group_median(delta_r, valid, groups),
        }
    dr_groups = np.full(len(valid), -1)  # invalid states: no group
    dr_groups[valid], dr_cuts = terciles(delta_r[valid])
    by["delta_R"] = {
        "cuts": dr_cuts,
        "median_delta_corr": group_median(delta_c, valid, dr_groups),
        "median_delta_R": group_median(delta_r, valid, dr_groups),
    }
    return by


def h2e_part_reading(part: dict) -> str:
    """Return the E-H2e reading of one state set (see the module docstring)."""
    m_lo, m_hi = part["median_delta_corr"]["ci"]
    s_lo, s_hi = part["spearman_delta_corr_delta_R"]["ci"]
    if (s_lo is not None and s_lo > 0) or (m_hi is not None and m_hi < 0):
        return "not consistent"
    if m_lo is not None and m_lo > 0 and s_hi is not None and s_hi < 0:
        return "consistent"
    return "not determined"
