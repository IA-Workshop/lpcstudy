"""Test H1c: the horizon grows with the logarithm of the tolerance.

The *horizon* ``T`` of a forecast is the number of steps until its error first
exceeds the tolerance ``theta``. For each state, ``T`` must change linearly
with ``ln theta``, with the slope ``1 / Lambda_bar``. Here ``Lambda_bar`` is
the local growth rate of errors (per step). Thus the ratio ``Lambda_bar x
slope`` of each state must be 1.

Only the median of the physics-based forecaster (PLP) decides (v3, section 2,
"(PLP)"). The median of the analog forecaster (CP) has no verdict.
"""

from __future__ import annotations

import numpy as np

from lpc.horizon.crossing import characteristic_horizon
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import counted_interval, criterion_decision
from lpcstudy.records import Cell
from lpcstudy.statistics.correlation import ols_slope
from lpcstudy.statistics.verdicts import criterion_verdict

# H1c band on the PLP horizon ratio, closed (dimensionless).
H1C_BAND = (0.8, 1.25)


H1C_MIN_INTERVAL = 10
"""Fewest finite H1c ratios for which the code computes an interval.

For 10 to 49 states, the result gives the interval, but the verdict reads
``n_states < 50``. Fewer than 10 states give no number.
"""


def h1c_horizon_law(
    cell: Cell, config: StudyConfig, capture: dict | None = None
) -> dict:
    """Test H1c: the horizon grows with the log tolerance at rate 1/Lambda.

    H1c is "Horizon law: horizon grows with log tolerance at rate 1/Lambda"
    (v3, section 2). The top level repeats the decision of PLP.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.
    capture : dict, optional
        State dump. The function puts in it references to ``thresholds``,
        ``<name>/ratio`` and ``<name>/eligible`` for PLP and CP. The caller
        copies them. No value flows back.
    """
    m = cell.splits["test"].moments
    thetas = np.array(config.admissible_thresholds(cell.noise))
    res: dict = {"thresholds": thetas.tolist()}
    if capture is not None:
        capture["thresholds"] = thetas
    for name, mse in (("PLP", m.sq_plp), ("CP", m.sq_cp)):
        ratios, eligible = _state_ratios(cell, mse, thetas)
        if capture is not None:
            capture[f"{name}/ratio"] = ratios
            capture[f"{name}/eligible"] = eligible
        res[name] = h1c_ratio_block(
            ratios[eligible], config, cell.system, with_verdict=name == "PLP"
        )
        res[name]["n_ineligible_states"] = int((~eligible).sum())
    decision = ("verdict", "reason", "pass", "n_failed_resamples", "n_states")
    return {
        **res,
        "threshold": list(H1C_BAND),
        **{key: res["PLP"][key] for key in decision},
    }


def _state_ratios(
    cell: Cell, mse: np.ndarray, thetas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``Lambda_bar x slope`` of each state, and which are eligible.

    A state is eligible if it has positive growth, and at least three observed
    horizons above one step that are not all equal. The ratio of each other
    state is NaN.
    """
    growth = cell.oracles["test"].growth
    horizons, observed = _horizon_table(cell, mse, thetas)
    ratios = np.full(len(horizons), np.nan)
    eligible = np.zeros(len(horizons), dtype=bool)
    for i, horizon in enumerate(horizons):
        ok = observed[i] & (horizon > 1)
        if ok.sum() >= 3 and growth[i] > 0 and np.ptp(horizon[ok]) > 0:
            slope = ols_slope(np.log(thetas[ok]), horizon[ok].astype(float))
            ratios[i] = growth[i] * slope
            eligible[i] = True
    return ratios, eligible


def _horizon_table(
    cell: Cell, mse: np.ndarray, thetas: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the horizon (steps) per state and tolerance, and if observed."""
    steps = cell.splits["test"].moments.horizons
    passages = [
        characteristic_horizon(mse, steps, cell.noise, theta)
        for theta in thetas
    ]
    return (
        np.column_stack([horizon for horizon, _ in passages]),
        np.column_stack([observed for _, observed in passages]),
    )


def h1c_ratio_block(
    ratios: np.ndarray,
    config: StudyConfig,
    system: str,
    *,
    with_verdict: bool = True,
) -> dict:
    """Return the median of the H1c ratios and its 95 % bootstrap interval.

    Non-finite ratios are excluded and counted. For fewer than
    ``H1C_MIN_INTERVAL`` finite ratios, ``median_ratio`` and ``ci`` are None.
    PLP and CP use the same generator labels.

    Parameters
    ----------
    ratios : np.ndarray
        ``Lambda_bar x slope`` of each eligible state (dimensionless).
    system : str
        System name, a label of the bootstrap generator.
    with_verdict : bool, optional
        If True, add ``verdict``, ``reason`` and ``pass``: the interval
        against the closed band [0.8, 1.25], with the 50-state minimum.
    """
    values = np.asarray(ratios, dtype=float)
    kept = values[np.isfinite(values)]
    n_states = int(kept.size)
    out: dict = {
        "median_ratio": None,
        "ci": None,
        "n_states": n_states,
        "n_excluded_nonfinite": int(values.size - n_states),
        "n_failed_resamples": 0,
    }
    estimate = lower = upper = float("nan")
    if n_states >= H1C_MIN_INTERVAL:
        rng = make_rng(config.seed, system, "bootstrap", "H1c")
        boot = counted_interval(
            config, lambda idx: float(np.median(kept[idx])), n_states, rng
        )
        estimate, lower, upper = boot.estimate, boot.lower, boot.upper
        out.update(
            median_ratio=estimate,
            ci=[lower, upper],
            n_failed_resamples=int(boot.n_failed),
        )
    if with_verdict:
        decision = criterion_verdict(
            estimate, lower, upper, H1C_BAND, n_states=n_states
        )
        out.update(criterion_decision(*decision))
    return out
