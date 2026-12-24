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
    ref = data.ref_index
    h3c = system_results["H3c"]
    loss5 = t["state_mse/A5"][:, ref]
    loss4 = t["state_mse/A4"][:, ref]
    diff = loss5 - loss4
    n = len(diff)
    k = max(1, math.ceil(TOP_SHARE * n))
    top = np.argsort(np.abs(diff), kind="stable")[-k:]
    top5 = np.argsort(loss5, kind="stable")[-k:]
    oracle = t["profile_oracle"]
    deploy = t["profile_deployable"].reshape(-1, 4)
    n_blocks = n // block
    means = diff[: n_blocks * block].reshape(n_blocks, block).mean(axis=1)
    leaf_test = arrays["core/a5_leaf"]
    leaf_cal = arrays["core/a5_leaf_calibration"]
    h = int(data.horizons[ref]) - 1
    w_star = allocation_targets(
        t["E_C"][:, h], t["E_P"][:, h], t["C"][:, h]
    ).w_star
    w_pairs = np.repeat(w_star, leaf_test.shape[1])

    sorted_abs = np.sort(np.abs(diff))[::-1]
    cumulative = np.cumsum(sorted_abs) / sorted_abs.sum()
    return {
        "H3c": {
            "ratio": h3c.get("A5_over_A4_mse"),
            "ci": h3c.get("ci"),
            "level": h3c.get("level"),
            "width": (
                h3c["ci"][1] - h3c["ci"][0]
                if None not in h3c.get("ci", [None, None])
                else None
            ),
            "n_failed_resamples": h3c.get("n_failed_resamples"),
        },
        "n_states": n,
        "top_count": k,
        "mean_loss": {"A5": float(loss5.mean()), "A4": float(loss4.mean())},
        "tail_share": {
            "A5": tail_share(loss5),
            "A4": tail_share(loss4),
            "abs_difference": tail_share(np.abs(diff)),
        },
        "autocorrelation_difference": autocorrelation(diff, MAX_LAG),
        "block_means": {
            "block": block,
            "lag1_autocorrelation": autocorrelation(means, 1)[0],
            "variance_ratio": (
                float(np.var(means) * block / np.var(diff))
                if np.var(diff) > 0
                else None
            ),
        },
        "chosen_K": int(system_results["fitted"]["chosen_K"]),
        "occupancy_test": _leaf_occupancy(leaf_test),
        "occupancy_calibration": _leaf_occupancy(leaf_cal),
        "w_star_variance_by_leaf": variance_split(w_pairs, leaf_test.ravel()),
        "marginals_oracle": marginal_summary(oracle),
        "marginals_deployable": marginal_summary(deploy),
        "spearman_oracle": pair_spearman(oracle),
        "spearman_deployable": pair_spearman(deploy),
        "top_abs_difference": _state_location(t, diff, top),
        "top_A5_loss": _state_location(t, diff, top5),
        "figure": {
            "cumulative_share": cumulative[: max(10 * k, 100)].tolist(),
            "n_states": n,
            "histograms": _profile_histograms(deploy, oracle[top]),
        },
    }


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
    """Return the E-H3c reading of one seed from the blocks of three systems."""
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
    lorenz = blocks["lorenz63"]
    share = lorenz["tail_share"]["abs_difference"]
    pct = lorenz["top_abs_difference"]["median_I_percentile"]
    if share >= HEAVY_TAIL and pct >= 2.0 / 3.0:
        lorenz_part = "consistent"
    elif share < LIGHT_TAIL or pct < 0.5:
        lorenz_part = "not consistent"
    else:
        lorenz_part = "not determined"
    bc = {
        name: v["bimodality_coefficient"]
        for name, v in blocks["rossler"]["marginals_deployable"].items()
    }
    n_bimodal = sum(v > UNIMODAL_BC for v in bc.values())
    if all(v < UNIMODAL_BC for v in bc.values()):
        rossler_part = "consistent"
    elif n_bimodal >= 2:
        rossler_part = "not consistent"
    else:
        rossler_part = "not determined"
    if not reproduced:
        overall = "not determined (pattern not reproduced)"
    elif "not consistent" in (lorenz_part, rossler_part):
        overall = "not consistent"
    elif lorenz_part == rossler_part == "consistent":
        overall = "consistent"
    else:
        overall = "not determined"
    return {
        "reading": overall,
        "pattern_reproduced": bool(reproduced),
        "widths": widths,
        "lorenz63_part": lorenz_part,
        "lorenz63_tail_share": share,
        "lorenz63_top_median_I_percentile": pct,
        "rossler_part": rossler_part,
        "rossler_bimodality": bc,
    }
