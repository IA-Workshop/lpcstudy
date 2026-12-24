"""Check the theorems of the study on the states of a run."""

from __future__ import annotations

import logging

import numpy as np

from lpc.forecast.analog import AnalogLibrary
from lpc.forecast.clipping import DRAW_COLUMN
from lpc.signal.delay_vectors import delay_vectors
from lpcstudy.cells.study import Study
from lpcstudy.counts.cells import check_record
from lpcstudy.data.build import SPLITS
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

    V3 reports the valid prediction time of CP (v3, section 6). The counts
    go to the study under the ID ``V3-cp-horizon``. Only the CP clip count
    can change V3. PLP is computed but not used, so the PLP counters of that
    block are *inert*, and ``log_handling`` marks them so.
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
    study.record_cell(
        core.system,
        core.label,
        "V3-cp-horizon",
        check_record(**out.pop("handling")),
    )
    return out


def p2c_verification(study: Study, core: Cell, library: AnalogLibrary) -> dict:
    """Check Theorem P2(c), proposal_and_methods_v3.md, for each core state.

    Theorem P2(c) bounds the noise sensitivity ``N`` of the analog retrieval.
    The result goes to ``verification.P2c``. It is a numerical check of a
    theorem hypothesis, not a hypothesis test. It has no verdict and is not
    in the validation gate. The check uses the library of the core cell and
    its oracle noise draws on all three splits. It recomputes ``N`` with them
    and compares it bit for bit with ``noise_sens`` of the cell
    (``same_draws_identical``). The checks and their slack are those of
    :func:`lpcstudy.validation.error_bound.p2_bound_terms`. The oracle noise
    comes again from the same ``make_rng`` labels, so no new random number is
    drawn and no other result changes.

    A violation, or a mismatch with ``noise_sens``, is a defect. The run log
    gets one WARNING line for it. It is never a reason to widen a tolerance.

    Parameters
    ----------
    study : Study
        The study (configuration and the noise generators).
    core : Cell
        The core cell, with ``k = 1`` analog.
    library : AnalogLibrary
        The core library, built as ``run_cell`` builds it.

    Returns
    -------
    dict
        The result of :func:`lpcstudy.validation.error_bound.check_p2_bound`,
        plus ``cell``: the noise, library size, analogs, draws and splits.

    Raises
    ------
    ValueError
        If the core cell does not use exactly one analog.
    """
    cfg = study.config
    ctx = core.ctx
    if core.setup.n_analogs != 1:
        raise ValueError(
            f"P2(c) is stated for the single nearest analog, got "
            f"k = {core.setup.n_analogs}"
        )
    cleans = {
        s: delay_vectors(
            ctx.eval_clean, ctx.split_indices[s], ctx.delay, ctx.embed_dim
        )
        for s in SPLITS
    }
    noises = {
        s: study.unit_noise(ctx, s, "oracle", cfg.n_oracle_draws, ctx.embed_dim)
        for s in SPLITS
    }
    sensitivity = {s: core.splits[s].moments.noise_sens for s in SPLITS}
    out = check_p2_bound(library, cleans, noises, core.noise, sensitivity)
    out["cell"] = {
        "noise": core.noise,
        "n_lib": core.library_size,
        "n_analogs": 1,
        "draws": cfg.n_oracle_draws,
        "splits": list(SPLITS),
    }
    if out["n_violations"] or not out["same_draws_identical"]:
        LOG.warning(
            "%s P2(c) verification FAILED (a defect, not a tolerance): %d of "
            "%d states violate (chain %s, headline %d), "
            "same_draws_identical = %s",
            core.system,
            out["n_violations"],
            out["n_states"],
            out["n_chain_violations"],
            out["n_headline_violations"],
            out["same_draws_identical"],
        )
    LOG.info(
        "%s P2(c) verification: %d of %d states violate, %d switching states",
        core.system,
        out["n_violations"],
        out["n_states"],
        out["n_switching_states"],
    )
    return out


def p1d_prime_verification(study: Study, core: Cell) -> dict:
    """Check Theorem P1(d') on the core cell, and log a violation.

    The result goes to ``verification.P1d_prime``. It has no verdict and is
    not in the validation gate.

    Parameters
    ----------
    study : Study
        The study (configuration).
    core : Cell
        The core cell.

    Returns
    -------
    dict
        The result of :func:`lpcstudy.hypotheses.gain_bound.p1d_prime_check`.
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

    V7 checks that the state estimator is efficient (v3, section 6). The
    counts are a leaf of the ``V7`` results. The non-finite rule of V7 never
    acts, because ``StateEstimator`` already replaces a non-finite state by
    the invariant mean. This count, from the oracle draws of the test-sweep
    states of each noise cell, shows those replacements next to the V7
    result. It is reported only, and V7 does not change.

    Parameters
    ----------
    noise_cells : dict[float, Cell]
        The cells of the noise sweep, as given to ``v7_noise_scaling``.

    Returns
    -------
    dict[str, int]
        Maps ``f"{rho:g}"`` to the count of replaced (state, draw)
        estimates.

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
