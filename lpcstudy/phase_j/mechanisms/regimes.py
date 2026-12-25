"""Ask why a few regimes lose skill on some systems (H3c)."""

from __future__ import annotations

import math

import numpy as np
from scipy.stats import rankdata

from lpcstudy.phase_j.allocation_scores import allocation_targets
from lpcstudy.phase_j.mechanisms.descriptions import (
    TOP_SHARE,
    autocorrelation,
    marginal_summary,
    pair_spearman,
    tail_share,
    terciles,
    variance_split,
)
from lpcstudy.phase_j.system_data import SystemData
from lpcstudy.phase_j.targets import MOMENTS
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS

HEAVY_TAIL: float = 0.10
"""Smallest share of the sum for a heavy tail in E-H3c (dimensionless).

This share is 10 times the share of the top 1 % in the count."""
LIGHT_TAIL: float = 0.05
"""Share of the sum below which the E-H3c tail is not heavy (dimensionless)."""
UNIMODAL_BC: float = 5.0 / 9.0
"""Limit of the Sarle bimodality coefficient (dimensionless).

It is the value of the coefficient for a uniform distribution."""
MAX_LAG: int = 5
"""Largest lag of the autocorrelation of the difference for each state."""


# E-H3c: A5 against A4 for each system.
def h3c_block(
    data: SystemData,
    arrays: dict[str, np.ndarray],
    system_results: dict,
    block: int,
) -> dict:
    """Return the E-H3c descriptions of one system.

    The block computes no interval. The only interval is the H3c interval
    of the run. ``block`` is the bootstrap block length (states).
    """
    t = data.test
    loss5, loss4 = (
        t[f"state_mse/{rule}"][:, data.ref_index] for rule in ("A5", "A4")
    )
    diff = loss5 - loss4
    count = max(1, math.ceil(TOP_SHARE * len(diff)))
    top = _largest(np.abs(diff), count)
    leaf_test = arrays["core/a5_leaf"]
    return {
        "H3c": _run_interval(system_results["H3c"]),
        "n_states": len(diff),
        "top_count": count,
        "mean_loss": {"A5": float(loss5.mean()), "A4": float(loss4.mean())},
        "tail_share": {
            "A5": tail_share(loss5),
            "A4": tail_share(loss4),
            "abs_difference": tail_share(np.abs(diff)),
        },
        "autocorrelation_difference": autocorrelation(diff, MAX_LAG),
        "block_means": _block_means(diff, block),
        "chosen_K": int(system_results["fitted"]["chosen_K"]),
        "occupancy_test": _leaf_occupancy(leaf_test),
        "occupancy_calibration": _leaf_occupancy(
            arrays["core/a5_leaf_calibration"]
        ),
        "w_star_variance_by_leaf": _weight_variance(data, leaf_test),
        **_profile_shapes(t),
        "top_abs_difference": _state_location(t, diff, top),
        "top_A5_loss": _state_location(t, diff, _largest(loss5, count)),
        "figure": {
            "cumulative_share": _cumulative_share(np.abs(diff))[
                : max(10 * count, 100)
            ].tolist(),
            "n_states": len(diff),
            "histograms": _profile_histograms(
                _pooled_draws(t), t["profile_oracle"][top]
            ),
        },
    }


def _largest(values: np.ndarray, count: int) -> np.ndarray:
    """Return the positions of the ``count`` largest values."""
    return np.argsort(values, kind="stable")[-count:]


def _run_interval(h3c: dict) -> dict:
    """Return the H3c ratio and interval of the run, without its verdict."""
    ci = h3c.get("ci")
    lower, upper = h3c.get("ci", [None, None])
    missing = lower is None or upper is None
    return {
        "ratio": h3c.get("A5_over_A4_mse"),
        "ci": ci,
        "level": h3c.get("level"),
        "width": None if missing else upper - lower,
        "n_failed_resamples": h3c.get("n_failed_resamples"),
    }


def _block_means(diff: np.ndarray, block: int) -> dict:
    """Describe the means of ``diff`` over blocks of consecutive states."""
    n_blocks = len(diff) // block
    means = diff[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    variance = np.var(diff)
    return {
        "block": block,
        "lag1_autocorrelation": autocorrelation(means, 1)[0],
        "variance_ratio": (
            float(np.var(means) * block / variance) if variance > 0 else None
        ),
    }


def _weight_variance(data: SystemData, leaves: np.ndarray) -> dict:
    """Split the variance of ``w*(H_ref)`` in and between the leaves.

    ``leaves`` has the leaf of each (state, draw) pair.
    """
    step = int(data.horizons[data.ref_index]) - 1
    w_star = allocation_targets(
        *(data.test[k][:, step] for k in MOMENTS)
    ).w_star
    return variance_split(np.repeat(w_star, leaves.shape[1]), leaves.ravel())


def _profile_shapes(t: dict[str, np.ndarray]) -> dict:
    """Describe the marginals and the pairs of the two profiles."""
    oracle, deployable = t["profile_oracle"], _pooled_draws(t)
    return {
        "marginals_oracle": marginal_summary(oracle),
        "marginals_deployable": marginal_summary(deployable),
        "spearman_oracle": pair_spearman(oracle),
        "spearman_deployable": pair_spearman(deployable),
    }


def _pooled_draws(t: dict[str, np.ndarray]) -> np.ndarray:
    """Return the deployable profile, one row for each (state, draw) pair."""
    return t["profile_deployable"].reshape(-1, 4)


def _cumulative_share(values: np.ndarray) -> np.ndarray:
    """Return the share of the sum in the largest 1, 2, ... values."""
    ordered = np.sort(values)[::-1]
    return np.cumsum(ordered) / ordered.sum()


def _leaf_occupancy(leaves: np.ndarray) -> dict:
    """Count the (state, draw) pairs per leaf of the A5 tree."""
    ids, counts = np.unique(leaves, return_counts=True)
    return {
        "n_leaves_used": int(len(ids)),
        "counts": {str(int(i)): int(c) for i, c in zip(ids, counts)},
        "largest_share": float(counts.max() / counts.sum()),
        "smallest_share": float(counts.min() / counts.sum()),
    }


def _state_location(
    t: dict[str, np.ndarray], diff: np.ndarray, rows: np.ndarray
) -> dict:
    """Describe where the states ``rows`` lie on the attractor.

    The percentiles are ranks among the test states: of each oracle condition
    and of ``|x|``. ``diff`` is the loss of A5 minus the loss of A4 per state.
    """
    oracle, window = t["profile_oracle"], t["delay_clean"]
    n = len(diff)
    pct = (rankdata(oracle, axis=0) - 0.5) / n
    groups, _ = terciles(oracle[:, 2])
    x_pct = (rankdata(np.abs(window[:, 0])) - 0.5) / n
    switch = np.any(np.sign(window) != np.sign(window[:, :1]), axis=1)
    return {
        "mean_percentile": {
            name: float(pct[rows, j].mean())
            for j, name in enumerate(CONDITIONS)
        },
        "median_I_percentile": float(np.median(pct[rows, 2])),
        "share_high_I_tercile": float(np.mean(groups[rows] == 2)),
        "median_abs_x_percentile": float(np.median(x_pct[rows])),
        "share_sign_change_in_window": float(np.mean(switch[rows])),
        "share_of_signed_difference": (
            float(diff[rows].sum() / diff.sum()) if diff.sum() != 0 else None
        ),
    }


def _profile_histograms(
    profile: np.ndarray, top_states: np.ndarray
) -> dict[str, dict]:
    """Return a histogram of each condition, with the ``top_states`` beside.

    The bins cover the 0.1% to 99.9% quantiles; the entries outside them are
    counted.
    """
    bins = 40
    hist = {}
    for j, name in enumerate(CONDITIONS):
        lo, hi = np.quantile(profile[:, j], [0.001, 0.999])
        edges = np.linspace(lo, hi, bins + 1)
        counts, _ = np.histogram(profile[:, j], edges)  # outside: counted
        hist[name] = {
            "edges": edges.tolist(),
            "counts": counts.tolist(),
            "n_outside_shown": int(
                np.sum((profile[:, j] < lo) | (profile[:, j] > hi))
            ),
            "top_states": top_states[:, j].tolist(),
        }
    return hist


def h3c_reading(blocks: dict[str, dict]) -> dict:
    """Return the E-H3c reading of one seed from the blocks of three systems.

    ``docs/phase_j.md`` gives the reading rule.
    """
    widths = {s: b["H3c"]["width"] for s, b in blocks.items()}
    needed = ("lorenz63", "rossler", "chua")
    if any(widths.get(s) is None for s in needed):
        return {
            "reading": "not determined (an H3c interval is missing)",
            "widths": widths,
        }
    reproduced = widths["lorenz63"] == max(widths[s] for s in needed) and (
        widths["rossler"] == min(widths[s] for s in needed)
    )
    share = blocks["lorenz63"]["tail_share"]["abs_difference"]
    percentile = blocks["lorenz63"]["top_abs_difference"]["median_I_percentile"]
    bimodality = {
        name: v["bimodality_coefficient"]
        for name, v in blocks["rossler"]["marginals_deployable"].items()
    }
    parts = (_lorenz_part(share, percentile), _rossler_part(bimodality))
    return {
        "reading": (
            _overall_reading(parts)
            if reproduced
            else "not determined (pattern not reproduced)"
        ),
        "pattern_reproduced": bool(reproduced),
        "widths": widths,
        "lorenz63_part": parts[0],
        "lorenz63_tail_share": share,
        "lorenz63_top_median_I_percentile": percentile,
        "rossler_part": parts[1],
        "rossler_bimodality": bimodality,
    }


def _lorenz_part(share: float, percentile: float) -> str:
    """Read if a heavy-tailed loss in the high-I states widens the interval.

    ``share`` is the part of ``sum |A5 - A4|`` in the top 1 % of the states,
    and ``percentile`` is their median percentile of ``I``.
    """
    if share >= HEAVY_TAIL and percentile >= 2.0 / 3.0:
        return "consistent"
    if share < LIGHT_TAIL or percentile < 0.5:
        return "not consistent"
    return "not determined"


def _rossler_part(bimodality: dict[str, float]) -> str:
    """Read if each coordinate of the deployable profile has one mode."""
    if all(v < UNIMODAL_BC for v in bimodality.values()):
        return "consistent"
    if sum(v > UNIMODAL_BC for v in bimodality.values()) >= 2:
        return "not consistent"
    return "not determined"


def _overall_reading(parts: tuple[str, str]) -> str:
    """Combine the readings of the Lorenz-63 part and the Rossler part."""
    if "not consistent" in parts:
        return "not consistent"
    if parts == ("consistent", "consistent"):
        return "consistent"
    return "not determined"
