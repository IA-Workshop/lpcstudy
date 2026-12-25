"""Compare which conditions matter for the two decisions (C1)."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j.estimates import FULL
from lpcstudy.phase_j.mechanisms.descriptions import spearman
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS, subset_key

FULL_KEY: str = subset_key(FULL)
"""Key of the full profile, ``"ROIN"``."""


def shapley_rank_rows(abd_system: dict) -> dict:
    """Return the Spearman rho of the Shapley shares of the two decisions.

    The profile is the oracle profile. For each horizon, the allocation
    shares ``phi`` (``L_A``) are compared with the horizon shares ``phi``
    (pinball loss). The rows are descriptive: four items, no interval, no
    test.

    Parameters
    ----------
    abd_system : dict
        Record of experiments A, B and D for one system.

    Returns
    -------
    dict
        For each horizon key: ``horizon``, ``spearman``, ``phi_allocation``
        and ``phi_horizon``.
    """
    horizon = abd_system["horizon"]["oracle"]["shapley_pinball"]["rows"]
    phi_h = np.array([horizon[x]["phi"] for x in CONDITIONS])
    out = {}
    for hkey, blocks in abd_system["allocation"].items():
        rows = blocks["oracle"]["shapley_L_A"]["rows"]
        phi_a = np.array([rows[x]["phi"] for x in CONDITIONS])
        out[hkey] = {
            "horizon": blocks["oracle"]["horizon"],
            "spearman": spearman(phi_a, phi_h),
            "phi_allocation": dict(zip(CONDITIONS, phi_a.tolist())),
            "phi_horizon": dict(zip(CONDITIONS, phi_h.tolist())),
        }
    return out


# Allocation rungs of the C1 table, in table order.
C1_ALLOCATION: tuple[str, ...] = (
    "none",
    "A2 (stored)",
    "separation",
    "A4 (stored)",
    "A5 (stored)",
    "RO",
    "ROIN",
    "X",
    "A3 (stored)",
    "X+F",
)
# Horizon rungs of the C1 table, in table order.
C1_HORIZON: tuple[str, ...] = ("none", "lyapunov", "RO", "ROIN", "X", "X+F")


def c1_rows(abd_system: dict) -> dict:
    """Return C1: the numbers of experiments A and D for both decisions.

    The function does no refit. ``abd_system`` is the record of experiments A,
    B and D for one system. A *rung* is one predictor of the ladder of
    experiment D.
    """
    allocation = {
        horizon: {kind: _allocation_table(b) for kind, b in blocks.items()}
        for horizon, blocks in abd_system["allocation"].items()
    }
    horizon = {
        kind: _horizon_table(b) for kind, b in abd_system["horizon"].items()
    }
    return {"allocation": allocation, "horizon": horizon}


def _allocation_table(block: dict) -> dict:
    """Return the MSE of each rung, and its ladder reading against ``F``."""
    mse = block["ladder"]["mse"]
    ratios = {
        rung: row["mse_ratio"]
        for rung, row in block["ladder"]["vs_full"].items()
    }
    rivals = [k for k in C1_ALLOCATION if k in ratios]
    return {
        "horizon": block["horizon"],
        "mse": {k: mse[k] for k in C1_ALLOCATION if k in mse},
        "reading_vs_F": {k: ratios[k].get("reading") for k in rivals},
        "ratio_vs_F": {k: ratios[k].get("ratio") for k in rivals},
        "G_F": block["subsets"][FULL_KEY]["G"]["ratio"],
    }


def _horizon_table(block: dict) -> dict:
    """Return the pinball loss, Harrell's C and coverage of each rung."""
    rows, rivals = block["rows"], block["ladder"]["vs_full"]
    table = {
        k: {
            "pinball": rows[k]["pinball_0.5"],
            "c_index": rows[k]["c_index"]["c_index"],
            "coverage_0.1": rows[k]["coverage"]["0.1"]["coverage_below_cap"],
            "reading_vs_F": (
                rivals[k]["pinball_ratio"].get("reading")
                if k in rivals
                else None
            ),
        }
        for k in C1_HORIZON
        if k in rows
    }
    return {**table, "lyapunov_rank_c": block["lyapunov_rank"]["c_index"]}
