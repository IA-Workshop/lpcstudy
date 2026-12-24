"""Test H1b: the physics error is the starting error times the gain."""

from __future__ import annotations

import numpy as np

from lpc.randomness import make_rng
from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.criteria import H1_LEVEL, bootstrap_statistic
from lpcstudy.records import Cell
from lpcstudy.statistics.bootstrap import block_bootstrap_counted
from lpcstudy.statistics.correlation import ols_slope
from lpcstudy.statistics.verdicts import criterion_verdict

# H1b band on the slope, closed (dimensionless).
H1B_BAND = (0.8, 1.2)


def h1b_seed_amplifier(cell: Cell, config: StudyConfig) -> dict:
    """Test H1b, "PLP error = seed x amplifier" (v3, section 2).

    At the reference horizon ``H_ref``, the regression of ``log rms(e_H)`` on
    ``log(g_H seed / sqrt(m))`` must have the slope 1. Here ``g_H`` is the
    error gain, ``seed`` the initial error and ``m`` the dimension.

    Only the PLP regression decides. Its 95 % interval passes in the closed
    band [0.8, 1.2], fails if it misses the band, and else is inconclusive.
    See DEC-0008 A1 (boundary convention) in docs/agent/records/decisions.md.
    The CP slope and interval have no verdict. They are a diagnostic, because
    the copied observation noise contaminates the CP regression. A state with
    a non-finite pair (``x``, ``y``) is excluded from that regression and
    counted in ``n_excluded_nonfinite``. The PLP verdict applies the minimum
    of 50 states after the exclusion. A CP exclusion never removes states
    from the PLP regression.

    The squared error enters as ``max(E e^2 - floor, 1e-12)``. The floor of
    CP is the copied noise variance, and the floor of PLP is 0. If the bound
    1e-12 applies, ``y`` is fixed at ``0.5 ln 1e-12 = -13.8``, an outlier
    with high leverage. The state stays and is counted in ``n_floored``. For
    PLP this count is a sentinel that must read 0.

    The two regressions each use a new generator ``make_rng(config.seed,
    system, "bootstrap", "H1b")``, so their resamples are paired. If the
    numbers of kept states differ, the index arrays differ. The failure rule
    applies to the PLP slope, with the count ``PLP.n_failed_resamples``. The
    CP interval drops non-finite resamples (``block_bootstrap_dropped``). It
    is only reported, and ``CP.n_dropped_resamples`` counts the drops.

    Parameters
    ----------
    cell : Cell
        Core cell.
    config : StudyConfig
        Study configuration.

    Returns
    -------
    dict
        ``CP`` (``slope``, ``ci``, ``n_excluded_nonfinite``, ``n_floored``,
        ``n_dropped_resamples``) and ``PLP`` (``slope``, ``ci``,
        ``n_excluded_nonfinite``, ``n_floored``, ``n_failed_resamples``).
        Also ``threshold`` [0.8, 1.2], ``n_states`` and
        ``n_excluded_nonfinite`` of the PLP regression, ``verdict``,
        ``reason`` and ``pass``.
    """
    m = cell.splits["test"].moments
    o = cell.oracles["test"]
    col = m.at(config.reference_horizon)
    gain = o.gains[:, config.reference_horizon - 1]
    dim = cell.ctx.spec.dim
    copied = cell.noise**2 / cell.setup.n_analogs
    res: dict = {}
    for name, seed_err, sq, floor in (
        ("CP", m.analog_seed, m.sq_cp[:, col], copied),
        ("PLP", m.est_seed, m.sq_plp[:, col], 0.0),
    ):
        x_all = np.log(gain * seed_err / np.sqrt(dim))
        y_all = 0.5 * np.log(np.maximum(sq - floor, 1e-12))
        keep = np.isfinite(x_all) & np.isfinite(y_all)  # excluded and counted
        x, y = x_all[keep], y_all[keep]
        n_excluded = int(len(x_all) - len(x))
        n_floored = int(
            ((sq - floor) < 1e-12)[keep].sum()
        )  # the floor binds: y = -13.8
        stat = lambda idx: ols_slope(x[idx], y[idx])
        n_dropped = 0
        if len(x) == 0:
            est = lo = hi = float("nan")
            n_failed = 0
        elif name == "CP":
            est, lo, hi, n_dropped = bootstrap_statistic(
                config,
                stat,
                len(x),
                make_rng(config.seed, cell.system, "bootstrap", "H1b"),
            )
            n_failed = 0
        else:
            interval = block_bootstrap_counted(
                stat,
                len(x),
                config.bootstrap_resamples,
                config.bootstrap_block,
                make_rng(config.seed, cell.system, "bootstrap", "H1b"),
                H1_LEVEL,
            )
            est, lo, hi, n_failed = (
                interval.estimate,
                interval.lower,
                interval.upper,
                interval.n_failed,
            )
        res[name] = {
            "slope": est,
            "ci": [lo, hi],
            "n_excluded_nonfinite": n_excluded,
            "n_floored": n_floored,
        }
        if name == "CP":
            res[name]["n_dropped_resamples"] = int(n_dropped)
        else:
            res[name]["n_failed_resamples"] = int(n_failed)
            n_states = int(len(x))
    verdict, reason = criterion_verdict(
        res["PLP"]["slope"], *res["PLP"]["ci"], H1B_BAND, n_states=n_states
    )
    res.update(
        {
            "threshold": list(H1B_BAND),
            "n_states": n_states,
            "n_excluded_nonfinite": res["PLP"]["n_excluded_nonfinite"],
            "verdict": verdict,
            "reason": reason,
            "pass": bool(verdict == "pass"),
        }
    )
    return res
