"""Check the theorems of the study on the states of a run.

Each check is a numerical check of a theorem, not a hypothesis test. It has no
verdict and is not in the validation gate. The module also runs check V3 on
the core cell and counts the replaced estimates of V7.
"""

from __future__ import annotations

import logging

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.cells.study import Study
from lpcstudy.counts.cells import check_record
from lpcstudy.data.build import SPLITS
from lpcstudy.evaluation.clipping import DRAW_COLUMN
from lpcstudy.hypotheses.gain_bound import p1d_prime_check
from lpcstudy.records import Cell
from lpcstudy.validation.analog_horizon import check_cp_horizon
from lpcstudy.validation.error_bound import check_p2_bound

LOG = logging.getLogger("lpcstudy")


def cp_horizon_check(
    study: Study,
    core: Cell,
    library: AnalogLibrary,
    vt: np.ndarray,
    vv: np.ndarray,
) -> dict:
    """Do check V3 (``check_cp_horizon``) and record its handling counts.

    The counts go to the study under the ID ``V3-cp-horizon``. ``log_handling``
    marks the counters of the physics-based forecaster as *inert*, because V3
    does not use its forecasts.
    """
    cfg = study.config
    out = check_cp_horizon(
        core.setup,
        library,
        vt,
        vv,
        cfg.horizon_max,
        0.4,
        cfg.steps_per_lyapunov,
        cfg.reference_horizon,
    )
    study.handling.record_cell(
        core.system,
        core.label,
        "V3-cp-horizon",
        check_record(**out.pop("handling")),
    )
    return out


def p2c_verification(study: Study, core: Cell, library: AnalogLibrary) -> dict:
    """Check Theorem P2(c), proposal_and_methods_v3.md, for each core state.

    Theorem P2(c) bounds the noise sensitivity ``N`` of the analog retrieval.
    The check uses the library and the oracle noise draws of the core cell, on
    all three splits. The noise comes again from the same ``make_rng`` labels,
    so ``N`` must agree bit for bit with the cell (``same_draws_identical``).
    The result goes to ``verification.P2c``.

    Returns
    -------
    dict
        The result of :func:`lpcstudy.validation.error_bound.check_p2_bound`,
        plus ``cell``: the settings of the check.

    Raises
    ------
    ValueError
        If the core cell does not use exactly one analog.
    """
    if core.setup.n_analogs != 1:
        raise ValueError(
            f"P2(c) is stated for the single nearest analog, got "
            f"k = {core.setup.n_analogs}"
        )
    out = check_p2_bound(
        library,
        _clean_queries(core),
        _oracle_noise(study, core),
        core.noise,
        {s: core.splits[s].moments.noise_sens for s in SPLITS},
    )
    out["cell"] = {
        "noise": core.noise,
        "n_lib": core.library_size,
        "n_analogs": 1,
        "draws": study.config.n_oracle_draws,
        "splits": list(SPLITS),
    }
    _log_p2c(core.system, out)
    return out


def _clean_queries(core: Cell) -> dict[str, np.ndarray]:
    """Return the noise-free delay vectors of each split (units of sigma_x)."""
    ctx = core.ctx
    return {
        s: delay_vectors(
            ctx.eval_clean, ctx.split_indices[s], ctx.delay, ctx.embed_dim
        )
        for s in SPLITS
    }


def _oracle_noise(study: Study, core: Cell) -> dict[str, np.ndarray]:
    """Return the standard-normal oracle noise of each split."""
    ctx, n_draws = core.ctx, study.config.n_oracle_draws
    return {
        s: study.unit_noise(ctx, s, "oracle", n_draws, ctx.embed_dim)
        for s in SPLITS
    }


def _log_p2c(system: str, out: dict) -> None:
    """Log the P2(c) check, with a warning for a violation or a mismatch.

    Either one is a defect. It is never a reason to widen a tolerance.
    """
    if out["n_violations"] or not out["same_draws_identical"]:
        LOG.warning(
            "%s P2(c) verification FAILED (a defect, not a tolerance): %d of "
            "%d states violate (chain %s, headline %d), "
            "same_draws_identical = %s",
            system,
            out["n_violations"],
            out["n_states"],
            out["n_chain_violations"],
            out["n_headline_violations"],
            out["same_draws_identical"],
        )
    LOG.info(
        "%s P2(c) verification: %d of %d states violate, %d switching states",
        system,
        out["n_violations"],
        out["n_states"],
        out["n_switching_states"],
    )


def p1d_prime_verification(study: Study, core: Cell) -> dict:
    """Check Theorem P1(d') on the core cell, and log a violation.

    The result is that of ``p1d_prime_check``.
    It goes to ``verification.P1d_prime``.
    """
    out = p1d_prime_check(core, study.config)
    if out["n_violations"]:
        LOG.warning(
            "%s P1(d') verification FAILED (a defect, not a tolerance)",
            core.system,
        )
    LOG.info(
        "%s P1(d') verification: %d of %d checked states violate",
        core.system,
        out["n_violations"],
        out["n_checked"],
    )
    return out


def v7_replacements(noise_cells: dict[float, Cell]) -> dict[str, int]:
    """Count the replaced estimates at each noise level, on the V7 states.

    ``StateEstimator`` replaces a non-finite state by the invariant mean, so the
    non-finite rule of V7 never acts. This count, from the oracle draws of the
    noise sweep, shows those replacements next to the V7 result. It is only
    reported.

    Returns
    -------
    dict[str, int]
        Maps ``f"{rho:g}"`` to the count of replaced (state, draw) estimates.

    Raises
    ------
    ValueError
        If a noise cell has no ``handled`` counts.
    """
    column = DRAW_COLUMN["invariant_mean_replacements"]
    out = {}
    for rho in sorted(noise_cells):
        handled = noise_cells[rho].splits["test"].moments.handled
        if handled is None:
            raise ValueError(
                f"the noise cell at rho={rho:g} carries no handled counts"
            )
        out[f"{rho:g}"] = int(handled[:, column].sum())
    return out
