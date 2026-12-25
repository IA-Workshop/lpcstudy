"""Compute the sensitivity of the verdicts of one system to the error clip."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import numpy as np

from lpc.blend.weight import oracle_weight
from lpcstudy.config import (
    StudyConfig,
)

from lpcstudy.sensitivity.error_clip.criteria import (
    h1b_part,
    h2a_parts,
    h2b_parts,
    h2c_parts,
    h2d_part,
    h2e_parts,
    h3c_part,
    part_names,
)
from lpcstudy.sensitivity.error_clip.entries import (
    hypothesis_entry,
    not_computed,
)
from lpcstudy.sensitivity.error_clip.inputs import ClipInputs, refusal_reason
from lpcstudy.sensitivity.error_clip.invariance import (
    H3A_INPUTS,
    INVARIANCE_EXACT,
    INVARIANCE_NOT_COMPUTED,
    invariance,
)
from lpcstudy.sensitivity.error_clip.perturb import perturb_errors
from lpcstudy.sensitivity.error_clip.refit import (
    BaselineMismatch,
    ClipCounts,
    Refit,
    check_invariant_weights,
    count_clips,
    refit_weights,
    rescore_rules,
)

LOG = logging.getLogger("lpcstudy")


def _all_not_computed(results: dict, reason: str) -> dict:
    """Return each part as not computed, with ``reason``.

    This is the fallback for the whole block.
    """
    return {
        h: hypothesis_entry({n: not_computed(reason) for n in parts})
        for h, parts in part_names(results).items()
    }


def clip_sensitivity_block(inputs: ClipInputs) -> dict:
    """Return the ``clip_sensitivity`` result of one system.

    This is a report-only block. It catches each exception in it, so that a
    defect here cannot stop a run and lose the verdicts. ``run_robustness``
    uses the same pattern.

    The block then has ``status = "not_computed"`` and ``reason = "error:
    <repr>"``, and the log has the traceback. ``n_caught_exceptions`` counts
    the exceptions that the three broad ``except`` clauses of this module
    catch: one for each failed criterion in ``_guarded``, one for the whole
    block here, and one for a failed list of the parts in ``_failed``. It is
    a sentinel, with the expected value 0. A refusal with its own reason
    (absent arrays, a CP clip, a baseline that the code does not reproduce)
    is not an exception, and the count does not include it.
    """
    caught: list[str] = []
    try:
        return _block(inputs, caught)
    # Report-only block: record and log the error, and do not stop the run.
    except Exception as exc:  # noqa: BLE001
        LOG.exception("clip sensitivity: block not computed: %r", exc)
        caught.append(repr(exc))
        return _failed(inputs, f"error: {exc!r}", len(caught))


def _failed(inputs: ClipInputs, reason: str, n_caught: int = 0) -> dict:
    """Return a block that is not computed, with each part not computed.

    Each part has the reason, and no part has a False flag. The results give
    the list of the parts. If this list fails, the function logs it and adds
    one to ``n_caught``, the number of exceptions caught before this call.
    """
    try:
        by_hypothesis = _all_not_computed(inputs.results, reason)
    # Malformed results: there are no parts to list, but the reason stays.
    except Exception as exc:  # noqa: BLE001
        LOG.exception(
            "clip sensitivity: the parts of the failed block could not be "
            "listed: %r",
            exc,
        )
        by_hypothesis = {}
        n_caught += 1
    return {
        **_clip_levels(inputs.config),
        "status": "not_computed",
        "reason": reason,
        "by_hypothesis": by_hypothesis,
        "invariance": dict.fromkeys(
            ("H1c", "H2a_i", "H3a"), INVARIANCE_NOT_COMPUTED
        ),
        "affected_states": {"Q-N": None, "H3b": None},
        "n_caught_exceptions": int(n_caught),
    }


def _clip_levels(config: StudyConfig) -> dict[str, float]:
    """Return the clip level and the doubled level (units of sigma_x).

    The change is upward only. The clipped second moments are lower bounds of
    the unclipped ones, and a halved level would clip regular errors on the
    attractor.
    """
    return {
        "clip_level": config.error_clip,
        "perturbed_level": 2.0 * config.error_clip,
    }


def _block(inputs: ClipInputs, caught: list[str]) -> dict:
    """Return the block, or a refused block with its reason.

    The caller catches each exception that this function raises. ``caught``
    collects the repr of each exception that the code catches while it
    builds the block. The list belongs to the caller, so the count stays if
    the whole block fails later.
    """
    reason = refusal_reason(inputs)
    if reason is not None:
        return _failed(inputs, reason, len(caught))
    try:
        computed = _compute(inputs, caught)
    except BaselineMismatch as exc:
        return _failed(inputs, str(exc), len(caught))
    return {
        **_clip_levels(inputs.config),
        "status": "computed",
        "reason": None,
        **computed,
        "n_caught_exceptions": len(caught),
    }


def _guarded(names: list[str], build, tier_b: bool, caught: list[str]) -> dict:
    """Return ``build()``, or each part not computed if ``build`` raises.

    The function logs and counts the error: it appends its repr to
    ``caught``, which gives ``n_caught_exceptions`` of the block.
    """
    try:
        return build()
    # A flag that cannot be computed is reported, not fatal.
    except Exception as exc:  # noqa: BLE001
        LOG.exception("clip sensitivity: %s", exc)
        caught.append(repr(exc))
        return hypothesis_entry(
            {n: not_computed(f"error: {exc!r}", bound=tier_b) for n in names}
        )


@dataclass(frozen=True)
class _Recomputed:
    """Hold what the doubled clip gives, for the builders of the criteria.

    Attributes
    ----------
    inputs : ClipInputs
        The original arrays and results.
    counts : ClipCounts
        What the doubled clip changed.
    refit : Refit
        A2 and A5 under the doubled clip, and the new test moments.
    mse_2 : dict[str, np.ndarray]
        New MSE of each test state at ``H_ref``, for each rule (squared
        error units).
    """

    inputs: ClipInputs
    counts: ClipCounts
    refit: Refit
    mse_2: dict[str, np.ndarray]


def _compute(inputs: ClipInputs, caught: list[str]) -> dict:
    """Return the body of the block, for inputs with the clip arrays.

    ``caught`` gets the repr of each failed criterion (see ``_guarded``).

    Raises
    ------
    BaselineMismatch
        If the original clip level does not give the stored baseline, the
        clip arrays disagree, or the bitwise A5 check of H3a fails.
    """
    counts = count_clips(inputs.cell)
    refit = refit_weights(inputs)
    mse_2, share = rescore_rules(inputs, refit)
    new = _Recomputed(inputs, counts, refit, mse_2)
    # Before the check of H3a, so that the count of exceptions is complete.
    by_hypothesis = _criteria(new, caught)
    statements = invariance(
        inputs.config,
        {
            name: (counts.entries[name], counts.draws[name])
            for name in H3A_INPUTS
        },
        refit.a5_shift,
        refit.empty_used,
    )
    if statements["H3a"] == INVARIANCE_EXACT:
        check_invariant_weights(refit)
    return {
        "href_clipped_draws": counts.draws,
        "held_fixed_entries": counts.held_fixed_entries,
        "test_eval_clipped_entries": counts.entries["test_eval"],
        "weight_shift": {"A2": refit.a2_shift, "A5_max": refit.a5_shift},
        "share_test": share,
        "by_hypothesis": by_hypothesis,
        "affected_states": {
            "Q-N": sum(int((q > 0).sum()) for q in counts.per_state.values()),
            "H3b": int((counts.per_state["construction_oracle"] > 0).sum()),
        },
        "invariance": statements,
    }


def _criteria(new: _Recomputed, caught: list[str]) -> dict[str, dict]:
    """Return each criterion that has a result, under the doubled clip."""
    names = part_names(new.inputs.results)
    return {
        name: _guarded(names[name], partial(build, new), name == "H2e", caught)
        for name, build in _BUILDERS.items()
        if name in names
    }


def _build_h3c(new: _Recomputed) -> dict:
    """Return H3c, with the new regime and A4 errors."""
    draws = new.counts.draws
    part = h3c_part(
        new.inputs.results["H3c"],
        new.mse_2["A5"],
        new.mse_2["A4"],
        new.inputs.config,
        new.inputs.cell.system,
        draws["test_eval"]
        + draws["calibration_oracle"]
        + new.refit.empty_used * draws["construction_oracle"],
    )
    return hypothesis_entry({"A5_over_A4": part})


def _build_h2d(new: _Recomputed) -> dict:
    """Return H2d, with the new A3 and A4 errors."""
    part = h2d_part(
        new.inputs.results["H2d"],
        new.mse_2["A3"],
        new.mse_2["A4"],
        new.inputs.config,
        new.inputs.cell.system,
        new.counts.draws["test_eval"],
    )
    return hypothesis_entry({"A4_over_A3": part})


def _perturbed_calibration(inputs: ClipInputs) -> SimpleNamespace:
    """Return the calibration errors with the new PLP errors at ``H_ref``."""
    evals = inputs.cell.splits["calibration"].evals
    plp = evals.plp_err.copy()
    col = int(
        np.nonzero(evals.horizons == inputs.config.reference_horizon)[0][0]
    )
    plp[:, :, col] = perturb_errors(
        plp[:, :, col], evals.clip_sign_ref, inputs.config.error_clip
    )
    return SimpleNamespace(
        evals=SimpleNamespace(
            horizons=evals.horizons, cp_err=evals.cp_err, plp_err=plp
        )
    )


def _build_h2c(new: _Recomputed) -> dict:
    """Return H2c, with the new calibration errors."""
    inputs, draws = new.inputs, new.counts.draws
    shared = draws["test_eval"] + draws["calibration_eval"]
    return h2c_parts(
        inputs.results["H2c"],
        new.mse_2,
        _perturbed_calibration(inputs),
        inputs.config,
        inputs.cell.system,
        {
            "A4_minus_A2": shared + draws["construction_oracle"],
            part_names(inputs.results)["H2c"][1]: shared,
        },
    )


def _build_h1b(new: _Recomputed) -> dict:
    """Return H1b for PLP, with the new test moments."""
    cell, config, col = new.inputs.cell, new.inputs.config, new.refit.col
    moments, oracle = cell.splits["test"].moments, cell.oracles["test"]
    part = h1b_part(
        new.inputs.results["H1b"],
        moments.sq_plp[:, col],
        new.refit.test_moments.sq_plp[:, col],
        oracle.gains[:, config.reference_horizon - 1],
        moments.est_seed,
        cell.ctx.spec.dim,
        config,
        cell.system,
        new.counts.draws["test_oracle"],
    )
    return hypothesis_entry({"PLP": part})


def _build_h2a(new: _Recomputed) -> dict:
    """Return H2a(ii), with the two seeds as controls."""
    cell, config = new.inputs.cell, new.inputs.config
    moments = cell.splits["test"].moments
    seeds = np.column_stack(
        [
            np.log(moments.analog_seed / cell.noise),
            np.log(moments.est_seed / cell.noise),
        ]
    )
    return h2a_parts(
        new.inputs.results["H2a"],
        oracle_weight(new.refit.test_moments)[:, new.refit.col],
        cell.oracles["test"].growth * config.steps_per_lyapunov,
        seeds,
        config,
        cell.system,
        new.counts.draws["test_oracle"],
    )


def _build_h2b(new: _Recomputed) -> dict:
    """Return H2b, from the noise and library sweeps."""
    inputs = new.inputs
    return h2b_parts(
        inputs.results["H2b"],
        inputs.noise_cells,
        inputs.library_cells,
        inputs.config,
        inputs.config.n_oracle_draws,
    )


def _build_h2e(new: _Recomputed) -> dict:
    """Return H2e, from the library sweep."""
    inputs = new.inputs
    return h2e_parts(inputs.results["H2e"], inputs.library_cells, inputs.config)


# The builder of each criterion of tier A or B, in the order of the result.
_BUILDERS: dict[str, Callable[[_Recomputed], dict]] = {
    "H3c": _build_h3c,
    "H2d": _build_h2d,
    "H2c": _build_h2c,
    "H1b": _build_h1b,
    "H2a": _build_h2a,
    "H2b": _build_h2b,
    "H2e": _build_h2e,
}
