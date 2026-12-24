"""Test H1c: the horizon grows with the logarithm of the tolerance."""

from __future__ import annotations

import numpy as np

from lpc.horizon.crossing import characteristic_horizon
from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import H1_LEVEL, criterion_decision
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import block_bootstrap_counted
from lpcstudy.statistics.correlation import ols_slope
from lpcstudy.statistics.verdicts import criterion_verdict

# H1c band on the PLP horizon ratio, closed (dimensionless).
H1C_BAND = (0.8, 1.25)


H1C_MIN_INTERVAL = 10
"""Fewest finite H1c ratios for which the code computes an interval.

For 10 to 49 states, the result gives the interval, but the verdict reads
``n_states < 50``. Fewer than 10 states give no number.
"""


def h1c_ratio_block(
    ratios: np.ndarray,
    config: StudyConfig,
    system: str,
    *,
    with_verdict: bool = True,
) -> dict:
    """Return the median of the H1c ratios and its 95 % bootstrap interval.

    Non-finite ratios are excluded and counted in ``n_excluded_nonfinite``.
    ``n_states`` is the number of finite ratios. For at least
    ``H1C_MIN_INTERVAL`` (10) of them, ``block_bootstrap_counted`` gives the
    interval with a new ``make_rng(config.seed, system, "bootstrap", "H1c")``.
    PLP and CP use the same labels. The failure rule applies, with the count
    ``n_failed_resamples``. For fewer ratios, ``median_ratio`` and ``ci`` are
    None, so a number that was not computed does not appear.
    ``criterion_verdict`` applies the 50-state minimum (inconclusive,
    ``n_states < 50``). This minimum can only make a verdict inconclusive.
    The band is [0.8, 1.25], closed (v3, section 2).

    Parameters
    ----------
    ratios : np.ndarray
        ``Lambda_bar x slope`` of each eligible state (dimensionless).
    config : StudyConfig
        Study configuration: resamples, block length and seed.
    system : str
        System name, a label of the bootstrap generator.
    with_verdict : bool, optional
        If True, add ``verdict``, ``reason`` and ``pass``. False for CP, which
        has no verdict, because v3 section 2 names PLP for H1c.

    Returns
    -------
    dict
        ``median_ratio``, ``ci``, ``n_states``, ``n_excluded_nonfinite`` and
        ``n_failed_resamples``. With a verdict, also ``verdict``, ``reason``
        and ``pass``.
    """
    values = np.asarray(ratios, dtype=float)
    finite = np.isfinite(values)
    kept = values[finite]
    out: dict = {
        "median_ratio": None,
        "ci": None,
        "n_states": int(kept.size),
        "n_excluded_nonfinite": int((~finite).sum()),
        "n_failed_resamples": 0,
    }
    estimate = lower = upper = float("nan")
    if kept.size >= H1C_MIN_INTERVAL:
        interval = block_bootstrap_counted(
            lambda idx: float(np.median(kept[idx])),
            int(kept.size),
            config.bootstrap_resamples,
            config.bootstrap_block,
            make_rng(config.seed, system, "bootstrap", "H1c"),
            H1_LEVEL,
        )
        estimate, lower, upper = (
            interval.estimate,
            interval.lower,
            interval.upper,
        )
        out.update(
            median_ratio=estimate,
            ci=[lower, upper],
            n_failed_resamples=int(interval.n_failed),
        )
    if with_verdict:
        verdict, reason = criterion_verdict(
            estimate, lower, upper, H1C_BAND, n_states=int(kept.size)
        )
        out.update(criterion_decision(verdict, reason))
    return out


def h1c_horizon_law(
    cell: Cell, config: StudyConfig, capture: dict | None = None
) -> dict:
    """Test H1c: the horizon grows with the log tolerance at rate 1/Lambda.

    H1c is "Horizon law: horizon grows with log tolerance at rate 1/Lambda"
    (v3, section 2).

    The *horizon* ``T`` of a forecast is the number of steps until its error
    first exceeds the tolerance ``theta``. For each state, ``T`` must change
    linearly with ``ln theta``, with the slope ``1 / Lambda_bar``. Here
    ``Lambda_bar`` is the local growth rate of errors of the state (per step).
    Thus the ratio ``Lambda_bar x slope`` of each state must be 1.

    Only the PLP median decides (v3, section 2, "(PLP)"). Its 95 % interval
    passes in the closed band [0.8, 1.25], fails if it misses the band, and
    else is inconclusive. The 50-state minimum applies. The CP median and
    interval have no verdict. A state is eligible if it has at least three
    events at the admissible thresholds, horizons above one step, positive
    growth and horizons that are not all equal. ``n_ineligible_states``
    counts the other states, and ``n_excluded_nonfinite`` counts the
    non-finite ratios. :func:`h1c_ratio_block` gives the bootstrap of both
    medians, with the generator labels ``(seed, system, "bootstrap", "H1c")``.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.
    capture : dict, optional
        The opt-in state dump. If given, the function puts in it references
        to arrays that it makes. The caller copies them, as
        ``StateDump.record_extra`` does. The keys are ``thresholds`` and, for
        ``PLP`` and ``CP``, ``<name>/ratio`` and ``<name>/eligible`` (bool).
        The ratio array has the ratio of each state, NaN for a state that is
        not eligible. The ratios of the eligible states, in order, are the
        input of :func:`h1c_ratio_block`. No extra value is computed for the
        dump, and no value flows back.

    Returns
    -------
    dict
        ``thresholds``, ``threshold`` [0.8, 1.25], and ``PLP`` and ``CP``:
        the result of :func:`h1c_ratio_block` plus ``n_ineligible_states``.
        Only ``PLP`` has ``verdict``, ``reason`` and ``pass``. The top level
        repeats the PLP ``verdict``, ``reason``, ``pass``,
        ``n_failed_resamples`` and ``n_states``, as each criterion result
        does.
    """
    m = cell.splits["test"].moments
    growth = cell.oracles["test"].growth
    thetas = np.array(config.admissible_thresholds(cell.noise))
    res: dict = {"thresholds": thetas.tolist()}
    if capture is not None:
        capture["thresholds"] = thetas
    for name, mse in (("PLP", m.sq_plp), ("CP", m.sq_cp)):
        passages = [
            characteristic_horizon(mse, m.horizons, cell.noise, t)
            for t in thetas
        ]
        horizons = np.column_stack([horizon for horizon, _ in passages])
        events = np.column_stack([event for _, event in passages])
        ratios, eligible = [], np.zeros(len(horizons), dtype=bool)
        for i in range(len(horizons)):
            ok = events[i] & (horizons[i] > 1)
            if ok.sum() >= 3 and growth[i] > 0 and np.ptp(horizons[i][ok]) > 0:
                ratios.append(
                    growth[i]
                    * ols_slope(
                        np.log(thetas[ok]), horizons[i][ok].astype(float)
                    )
                )
                eligible[i] = True
        if capture is not None:
            per_state = np.full(len(horizons), np.nan)
            per_state[eligible] = ratios
            capture.update(
                {f"{name}/ratio": per_state, f"{name}/eligible": eligible}
            )
        res[name] = h1c_ratio_block(
            np.asarray(ratios), config, cell.system, with_verdict=name == "PLP"
        )
        res[name]["n_ineligible_states"] = int(len(horizons) - len(ratios))
    res["threshold"] = list(H1C_BAND)
    res.update(
        {
            key: res["PLP"][key]
            for key in (
                "verdict",
                "reason",
                "pass",
                "n_failed_resamples",
                "n_states",
            )
        }
    )
    return res
