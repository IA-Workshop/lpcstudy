"""Compare which conditions matter for the two decisions (C1)."""

from __future__ import annotations

import numpy as np

from lpcstudy.phase_j import estimates
from lpcstudy.phase_j.mechanisms.descriptions import spearman
from lpcstudy.sensitivity.ablation.conditions import CONDITIONS, subset_key

FULL_KEY: str = subset_key(estimates.FULL)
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

    The function does no refit. A *rung* is one predictor of the ladder of
    experiment D. For the allocation, the table gives the MSE of each rung
    and the ladder reading of each rung against ``F``. For the horizon, it
    gives the pinball loss at 0.5, Harrell's C and the ``q_0.1`` coverage of
    each rung.

    Parameters
    ----------
    abd_system : dict
        Record of experiments A, B and D for one system.

    Returns
    -------
    dict
        ``allocation`` and ``horizon`` tables.
    """
    alloc = {}
    for hkey, blocks in abd_system["allocation"].items():
        for kind, b in blocks.items():
            lad = b["ladder"]
            alloc.setdefault(hkey, {})[kind] = {
                "horizon": b["horizon"],
                "mse": {
                    k: lad["mse"][k] for k in C1_ALLOCATION if k in lad["mse"]
                },
                "reading_vs_F": {
                    k: lad["vs_full"][k]["mse_ratio"].get("reading")
                    for k in C1_ALLOCATION
                    if k in lad["vs_full"]
                },
                "ratio_vs_F": {
                    k: lad["vs_full"][k]["mse_ratio"].get("ratio")
                    for k in C1_ALLOCATION
                    if k in lad["vs_full"]
                },
                "G_F": b["subsets"][FULL_KEY]["G"]["ratio"],
            }
    horizon = {}
    for kind, b in abd_system["horizon"].items():
        horizon[kind] = {
            k: {
                "pinball": b["rows"][k]["pinball_0.5"],
                "c_index": b["rows"][k]["c_index"]["c_index"],
                "coverage_0.1": b["rows"][k]["coverage"]["0.1"][
                    "coverage_below_cap"
                ],
                "reading_vs_F": (
                    b["ladder"]["vs_full"][k]["pinball_ratio"].get("reading")
                    if k in b["ladder"]["vs_full"]
                    else None
                ),
            }
            for k in C1_HORIZON
            if k in b["rows"]
        }
        horizon[kind]["lyapunov_rank_c"] = b["lyapunov_rank"]["c_index"]
    return {"allocation": alloc, "horizon": horizon}
