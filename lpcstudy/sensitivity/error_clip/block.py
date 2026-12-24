"""Compute the sensitivity of the verdicts of one system to the error clip."""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np

from lpc.blend.constant import global_weight
from lpc.blend.profile import deployable_profile
from lpc.blend.regimes import regime_weight
from lpc.blend.weight import oracle_weight
from lpc.forecast.clipping import ERROR_CLIP
from lpc.forecast.moments import EnsembleMoments
from lpcstudy.config import StudyConfig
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
from lpcstudy.sensitivity.error_clip.invariance import (
    INVARIANCE_EXACT,
    INVARIANCE_NOT_COMPUTED,
    invariance,
)
from lpcstudy.sensitivity.error_clip.perturb import (
    STATE_RULES,
    clipped_draws,
    perturb_errors,
    perturb_moments,
    rule_state_mse,
)

LOG = logging.getLogger("lpcstudy")

# Clip level of the doubled clip (units of sigma_x). The change is upward
# only. The clipped second moments are lower bounds of the unclipped ones,
# and a halved level would clip regular errors on the attractor.
PERTURBED_LEVEL: float = 2.0 * ERROR_CLIP


class _BaselineMismatch(Exception):
    """Signal that the recomputation does not give the stored weights or MSEs.

    This is a defect, not a finding. The block then reports "not_computed"
    with the reason.
    """


def _all_not_computed(results: dict, reason: str) -> dict:
    """Return each part as not computed, with ``reason``.

    This is the fallback for the whole block.
    """
    return {
        h: hypothesis_entry({n: not_computed(reason) for n in parts})
        for h, parts in part_names(results).items()
    }


def _arrays_missing(cells: list) -> str | None:
    """Return a reason if a moments object lacks the two clip arrays.

    Parameters
    ----------
    cells : list
        Pairs ``(name, moments)``.

    Returns
    -------
    str or None
        The reason, or None if each object has ``handled`` and
        ``clip_cross_ref``.
    """
    for name, moments in cells:
        if moments.handled is None or moments.clip_cross_ref is None:
            return (
                f"clip arrays absent in {name} moments (hand-built, or made "
                "without a reference horizon)"
            )
    return None


def _cp_clips(objects: list) -> int:
    """Return the sum of ``error_clips_cp`` over the objects with totals.

    The function skips views, because they have no totals.
    """
    return int(
        sum(
            o.clip_entries["error_clips_cp"]
            for o in objects
            if o.clip_entries is not None
        )
    )


def _unique_cells(*groups: dict) -> list:
    """Return the distinct cells of the sweep dictionaries, in a stable order.

    A cell can be in both dictionaries.
    """
    seen: dict[int, object] = {}
    for group in groups:
        for cell in group.values():
            seen.setdefault(id(cell), cell)
    return list(seen.values())


def clip_sensitivity_block(
    cell,
    rules,
    weights: dict[str, np.ndarray],
    scores: dict,
    noise_cells: dict,
    library_cells: dict,
    results: dict,
    config: StudyConfig,
) -> dict:
    """Return the ``clip_sensitivity`` result of one system.

    The module docstring gives the definitions. This is a report-only
    block. It catches each exception in it, so that a defect here cannot
    stop a run and lose the verdicts.

    Parameters
    ----------
    cell : Cell
        The core cell (all splits, all horizons, with evaluation draws).
    rules : FittedRules
        The rules fitted on the core cell.
    weights : dict[str, np.ndarray]
        ``rule_weights`` of the test split for each rule, shape
        ``(n, E, nH)`` for ``nH`` horizons (dimensionless).
    scores : dict[str, RuleScores]
        ``score_rules`` of the test split. Its ``state_mse_ref`` is the
        baseline of the recomputation.
    noise_cells : dict[float, Cell]
        The noise sweep, as given to ``h2b_knob_response``.
    library_cells : dict[tuple[float, int], Cell]
        The library sweep.
    results : dict
        The results of the system so far: ``H1b``, ``H2a``, ``H2b``,
        ``H2c``, ``H2d``, ``H2e`` and ``H3c``. The block skips an absent
        criterion.
    config : StudyConfig
        Configuration.

    Returns
    -------
    dict
        ``clip_level``, ``perturbed_level``, ``status`` ("computed" or
        "not_computed", with ``reason``), ``href_clipped_draws``,
        ``held_fixed_entries``, ``test_eval_clipped_entries``,
        ``share_test``, ``weight_shift``, ``by_hypothesis`` (``parts`` and
        ``flag`` for each criterion), ``invariance``, ``affected_states``
        and ``n_caught_exceptions``.

    Notes
    -----
    ``share_test`` gives, for each rule, the share of the pooled squared
    error on the test draws with a clipped PLP error. It shows where the
    error is. For A0 it is the share of the CP squared error. Only its
    change under the doubled clip is 0.

    The block catches each exception, records it as ``status =
    "not_computed"`` with ``reason = "error: <repr>"``, and logs it with
    ``LOG.exception``. ``run_robustness`` uses the same pattern.
    ``n_caught_exceptions`` counts the exceptions that the three broad
    ``except`` clauses of this module catch: one for each failed criterion
    in ``_guarded``, one for the whole block here, and one for a failed list
    of the parts in ``_failed``. The count is 0 if there is no exception. It
    is a sentinel, with the expected value 0. A refusal with its own reason
    (absent arrays, a CP clip, a baseline that the code does not reproduce)
    is not an exception, and the count does not include it.
    """
    caught: list[str] = []
    try:
        return _block(
            cell,
            rules,
            weights,
            scores,
            noise_cells,
            library_cells,
            results,
            config,
            caught,
        )
    # Report-only block: record and log the error, and do not stop the run.
    except Exception as exc:  # noqa: BLE001
        LOG.exception("clip sensitivity: block not computed: %r", exc)
        caught.append(repr(exc))
        return _failed(results, f"error: {exc!r}", len(caught))


def _failed(results: dict, reason: str, n_caught: int = 0) -> dict:
    """Return a block that is not computed, with each part not computed.

    Each part has the reason, and no part has a False flag.

    Parameters
    ----------
    results : dict
        The results of the system, for the list of the parts.
    reason : str
        Why the block is not computed.
    n_caught : int
        Number of exceptions that the code caught before this call. If the
        list of the parts fails, the function logs it and adds one.

    Returns
    -------
    dict
        The block, with ``status = "not_computed"``.
    """
    try:
        by_hypothesis = _all_not_computed(results, reason)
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
        "clip_level": ERROR_CLIP,
        "perturbed_level": PERTURBED_LEVEL,
        "status": "not_computed",
        "reason": reason,
        "by_hypothesis": by_hypothesis,
        "invariance": dict.fromkeys(
            ("H1c", "H2a_i", "H3a"), INVARIANCE_NOT_COMPUTED
        ),
        "affected_states": {"Q-N": None, "H3b": None},
        "n_caught_exceptions": int(n_caught),
    }


def _block(
    cell,
    rules,
    weights,
    scores,
    noise_cells,
    library_cells,
    results,
    config,
    caught: list[str],
) -> dict:
    """Return the body of ``clip_sensitivity_block``.

    The function checks the inputs first: the clip arrays, and the CP
    hypothesis. The caller catches each exception that this function
    raises. ``caught`` collects the repr of each exception that the code
    catches while it builds the block. The list belongs to the caller, so
    the count stays if the whole block fails later.
    """
    out: dict = {
        "clip_level": ERROR_CLIP,
        "perturbed_level": PERTURBED_LEVEL,
        "status": "computed",
        "reason": None,
    }
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    sweeps = _unique_cells(noise_cells, library_cells)
    reason = _arrays_missing(
        [
            ("core construction", con.moments),
            ("core calibration", cal.moments),
            ("core test", test.moments),
            *(
                (f"sweep cell {i}", c.splits["test"].moments)
                for i, c in enumerate(sweeps)
            ),
        ]
    )
    if reason is None and (
        cal.evals.clip_sign_ref is None or test.evals.clip_sign_ref is None
    ):
        reason = "clip_sign_ref absent in the core evaluation draws"
    if reason is None:
        n_cp = _cp_clips(
            [
                *(s.moments for s in cell.splits.values()),
                *(s.evals for s in cell.splits.values() if s.evals is not None),
                *(c.splits["test"].moments for c in sweeps),
            ]
        )
        if n_cp:
            reason = f"CP clip sentinel nonzero ({n_cp} entries)"
    if reason is not None:
        return _failed(results, reason, len(caught))
    try:
        out.update(
            _compute(
                cell,
                rules,
                weights,
                scores,
                noise_cells,
                library_cells,
                results,
                config,
                sweeps,
                caught,
            )
        )
    except _BaselineMismatch as exc:
        return _failed(results, str(exc), len(caught))
    out["n_caught_exceptions"] = len(caught)
    return out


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
class _ClipCounts:
    """What the P2 clip changed in the arrays of one main cell.

    ``per_state`` holds the clipped draws per state of each oracle ensemble,
    ``draws`` the clipped draws per ensemble at ``H_ref``, and ``entries`` the
    clipped array entries per ensemble over every horizon.
    """

    per_state: dict[str, np.ndarray]
    draws: dict[str, int]
    entries: dict[str, int]


@dataclass(frozen=True)
class _Refit:
    """A2 and A5 refitted from the perturbed oracle moments.

    ``a2`` and ``a5`` are ``(original, perturbed)`` weight pairs on the oracle
    horizons, ``col`` is the ``H_ref`` column, ``empty`` marks the regimes
    without a calibration member, and ``empty_used`` is true if a test draw
    falls in one of them. ``test_moments`` are the perturbed test moments.
    """

    a2: tuple[np.ndarray, np.ndarray]
    a5: tuple[np.ndarray, np.ndarray]
    col: int
    regime_test: np.ndarray
    empty: np.ndarray
    empty_used: bool
    test_moments: EnsembleMoments


def _compute(
    cell,
    rules,
    weights,
    scores,
    noise_cells,
    library_cells,
    results,
    config,
    sweeps,
    caught: list[str],
) -> dict:
    """Return the body of ``clip_sensitivity_block`` for inputs with the arrays.

    The function recomputes the weights of A2 and A5 from the new oracle
    moments. It makes sure that the recomputation at the original clip level
    gives the stored baseline. Then it builds each criterion again.
    ``caught`` gets the repr of each failed criterion (see ``_guarded``).

    Raises
    ------
    _BaselineMismatch
        If the recomputation does not give the stored baseline, the clip
        arrays disagree, or the bitwise A5 check of H3a fails.
    """
    counts = _count_clips(cell)
    refit = _refit_weights(cell, rules, config)
    a2_shift = refit.a2[1][refit.col] - refit.a2[0][refit.col]
    a5_shift = np.max(
        np.abs(refit.a5[1][:, refit.col] - refit.a5[0][:, refit.col])
    )
    mse_2, share = _rescore_rules(cell, weights, scores, refit, config)
    names = part_names(results)
    builders = {
        **_state_rule_builders(cell, results, config, mse_2, counts, refit),
        **_moment_builders(cell, results, config, counts, refit),
        "H2b": lambda: h2b_parts(
            results["H2b"],
            noise_cells,
            library_cells,
            config,
            config.n_oracle_draws,
        ),
        "H2e": lambda: h2e_parts(results["H2e"], library_cells, config),
    }
    out = {
        "href_clipped_draws": counts.draws,
        "held_fixed_entries": counts.entries["construction_oracle"]
        + counts.entries["calibration_oracle"]
        + counts.entries["calibration_eval"],
        "test_eval_clipped_entries": counts.entries["test_eval"],
        "weight_shift": {"A2": float(a2_shift), "A5_max": float(a5_shift)},
        "share_test": share,
        "by_hypothesis": {
            name: _guarded(names[name], build, name == "H2e", caught)
            for name, build in builders.items()
            if name in names
        },
        "affected_states": {
            "Q-N": sum(int((q > 0).sum()) for q in counts.per_state.values()),
            "H3b": int((counts.per_state["construction_oracle"] > 0).sum()),
        },
        "invariance": invariance(
            config,
            {
                name: (counts.entries[name], counts.draws[name])
                for name in (
                    "test_eval",
                    "calibration_eval",
                    "calibration_oracle",
                    "construction_oracle",
                )
            },
            float(a5_shift),
            refit.empty_used,
        ),
    }
    if out["invariance"]["H3a"] == INVARIANCE_EXACT:
        _check_invariant_weights(refit)
    return out


def _count_clips(cell) -> _ClipCounts:
    """Count the clipped draws and entries of the main cell.

    Raises
    ------
    _BaselineMismatch
        If ``clip_sign_ref`` disagrees with ``handled`` in an evaluation set.
    """
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    ensembles = {
        "construction_oracle": con.moments,
        "calibration_oracle": cal.moments,
        "calibration_eval": cal.evals,
        "test_oracle": test.moments,
        "test_eval": test.evals,
    }
    draws = {}
    for name, ensemble in ensembles.items():
        draws[name] = int(clipped_draws(ensemble.handled).sum())
        if name.endswith("_eval") and draws[name] != int(
            np.abs(ensemble.clip_sign_ref).sum()
        ):
            raise _BaselineMismatch(
                f"clip_sign_ref disagrees with handled in the {name} draws"
            )
    return _ClipCounts(
        per_state={
            name: clipped_draws(ensemble.handled)
            for name, ensemble in ensembles.items()
            if name.endswith("_oracle")
        },
        draws=draws,
        entries={
            name: int(
                ensemble.clip_entries["error_clips_plp"]
                + ensemble.clip_entries["error_clips_nonfinite"]
            )
            for name, ensemble in ensembles.items()
        },
    )


def _refit_weights(cell, rules, config: StudyConfig) -> _Refit:
    """Refit A2 and A5 from the perturbed moments (the fitting channel).

    The tree and the regime assignment are held fixed. A regime with no
    calibration member takes the fallback A2' (the construction oracle).

    Raises
    ------
    _BaselineMismatch
        If the unperturbed refit differs from the stored weights, or the empty
        regimes differ from those of the map.
    """
    con, cal, test = (
        cell.splits[s] for s in ("construction", "calibration", "test")
    )
    col = con.moments.at(config.reference_horizon)
    con_2, cal_2, test_2 = (
        perturb_moments(s.moments, col, config.n_oracle_draws)
        for s in (con, cal, test)
    )
    rmap = rules.regimes[rules.chosen_regimes]
    regime_cal, regime_test = (
        rmap.assign(
            deployable_profile(
                s.evals, rules.proxies, cell.noise, config.steps_per_lyapunov
            )
        )
        for s in (cal, test)
    )
    empty = np.array(
        [not (regime_cal == k).any() for k in range(rmap.n_regimes)]
    )
    if rmap.empty is not None and not np.array_equal(rmap.empty, empty):
        raise _BaselineMismatch(
            "the empty regimes of the map disagree with the calibration "
            "assignment"
        )

    def regime_weights(
        fallback: np.ndarray, moments: EnsembleMoments
    ) -> np.ndarray:
        """Return the weights of calibrate_regimes, one row per regime."""
        # An empty regime keeps the fallback. The others get regime_weight.
        table = np.tile(fallback, (rmap.n_regimes, 1)).astype(float)
        for k in np.nonzero(~empty)[0]:
            table[k] = regime_weight(moments, np.nonzero(regime_cal == k)[0])
        return table

    a2_0, a2_2 = global_weight(con.moments), global_weight(con_2)
    a5_0, a5_2 = regime_weights(a2_0, cal.moments), regime_weights(a2_2, cal_2)
    if not (
        np.array_equal(a2_0, rules.global_weights)
        and np.array_equal(a5_0, rmap.weights)
    ):
        raise _BaselineMismatch("baseline A2 or A5 weights not reproduced")
    return _Refit(
        a2=(a2_0, a2_2),
        a5=(a5_0, a5_2),
        col=col,
        regime_test=regime_test,
        empty=empty,
        empty_used=bool(empty[regime_test].any()),
        test_moments=test_2,
    )


def _rescore_rules(
    cell, weights, scores, refit: _Refit, config: StudyConfig
) -> tuple[dict[str, np.ndarray], dict[str, float | None]]:
    """Return the perturbed per-state MSE of every rule (evaluation channel).

    The second item is the share of the test squared error at ``H_ref`` that
    the clipped draws carry, per rule.

    Raises
    ------
    _BaselineMismatch
        If the original weights or MSE at ``H_ref`` are not reproduced.
    """
    evals = cell.splits["test"].evals
    ecol = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
    cp, plp = evals.cp_err[:, :, ecol], evals.plp_err[:, :, ecol]
    plp_2 = perturb_errors(plp, evals.clip_sign_ref)
    (a2_0, a2_2), (a5_0, a5_2) = refit.a2, refit.a5
    col, regime = refit.col, refit.regime_test
    w_0 = {r: weights[r][:, :, ecol] for r in STATE_RULES}
    w_2 = {
        **w_0,
        "A2": np.broadcast_to(a2_2[col], plp.shape),
        "A5": a5_2[regime, col],
    }
    if not (
        np.array_equal(w_0["A5"], a5_0[regime, col])
        and np.array_equal(w_0["A2"], np.broadcast_to(a2_0[col], plp.shape))
        and all(
            np.array_equal(
                rule_state_mse(w_0[r], cp, plp), scores[r].state_mse_ref
            )
            for r in STATE_RULES
        )
    ):
        raise _BaselineMismatch(
            "baseline A2/A5 weights or per-state MSE at H_ref not reproduced"
        )
    clipped = evals.clip_sign_ref != 0

    def share(rule: str) -> float | None:
        """Return the share of the squared error on clipped test draws."""
        h2 = (w_0[rule] * cp + (1 - w_0[rule]) * plp) ** 2
        return float(h2[clipped].sum() / h2.sum()) if h2.sum() > 0 else None

    mse_2 = {r: rule_state_mse(w_2[r], cp, plp_2) for r in STATE_RULES}
    return mse_2, {r: share(r) for r in ("A0", "A1", "A2", "A3", "A4", "A5")}


def _state_rule_builders(
    cell,
    results: dict,
    config: StudyConfig,
    mse_2: dict[str, np.ndarray],
    counts: _ClipCounts,
    refit: _Refit,
) -> dict[str, Callable[[], dict]]:
    """Return the builders of the criteria that read per-state rule errors."""
    draws = counts.draws

    def build_h3c() -> dict:
        """Return H3c, with the new regime and A4 errors."""
        n_clipped = (
            draws["test_eval"]
            + draws["calibration_oracle"]
            + refit.empty_used * draws["construction_oracle"]
        )
        part = h3c_part(
            results["H3c"],
            mse_2["A5"],
            mse_2["A4"],
            config,
            cell.system,
            n_clipped,
        )
        return hypothesis_entry({"A5_over_A4": part})

    def build_h2d() -> dict:
        """Return H2d, with the new A3 and A4 errors."""
        part = h2d_part(
            results["H2d"],
            mse_2["A3"],
            mse_2["A4"],
            config,
            cell.system,
            draws["test_eval"],
        )
        return hypothesis_entry({"A4_over_A3": part})

    def build_h2c() -> dict:
        """Return H2c, with the new calibration errors."""
        evals = cell.splits["calibration"].evals
        plp = evals.plp_err.copy()
        col = int(np.nonzero(evals.horizons == config.reference_horizon)[0][0])
        plp[:, :, col] = perturb_errors(plp[:, :, col], evals.clip_sign_ref)
        calibration_2 = SimpleNamespace(
            evals=SimpleNamespace(
                horizons=evals.horizons, cp_err=evals.cp_err, plp_err=plp
            )
        )
        shared = draws["test_eval"] + draws["calibration_eval"]
        n_clipped = {
            "A4_minus_A2": shared + draws["construction_oracle"],
            part_names(results)["H2c"][1]: shared,
        }
        return h2c_parts(
            results["H2c"], mse_2, calibration_2, config, cell.system, n_clipped
        )

    return {"H3c": build_h3c, "H2d": build_h2d, "H2c": build_h2c}


def _moment_builders(
    cell,
    results: dict,
    config: StudyConfig,
    counts: _ClipCounts,
    refit: _Refit,
) -> dict[str, Callable[[], dict]]:
    """Return the builders of the criteria that read the test moments."""
    moments = cell.splits["test"].moments
    col = moments.at(config.reference_horizon)
    n_clipped = counts.draws["test_oracle"]

    def build_h1b() -> dict:
        """Return H1b for PLP, with the new test moments."""
        part = h1b_part(
            results["H1b"],
            moments.sq_plp[:, col],
            refit.test_moments.sq_plp[:, col],
            cell.oracles["test"].gains[:, config.reference_horizon - 1],
            moments.est_seed,
            cell.ctx.spec.dim,
            config,
            cell.system,
            n_clipped,
        )
        return hypothesis_entry({"PLP": part})

    def build_h2a() -> dict:
        """Return H2a(ii), with the two seeds as controls."""
        seeds = np.column_stack(
            [
                np.log(moments.analog_seed / cell.noise),
                np.log(moments.est_seed / cell.noise),
            ]
        )
        return h2a_parts(
            results["H2a"],
            oracle_weight(refit.test_moments)[:, col],
            cell.oracles["test"].growth * config.steps_per_lyapunov,
            seeds,
            config,
            cell.system,
            n_clipped,
        )

    return {"H1b": build_h1b, "H2a": build_h2a}


def _check_invariant_weights(refit: _Refit) -> None:
    """Check P-c of Amendment 1 where H3a is reported as exactly invariant.

    With no clipped entry feeding A5 or the Kaplan-Meier order, the A5 weights
    at ``H_ref`` that H3a reads must be bitwise unchanged. The row of an empty
    regime matters only if a test draw falls in one. A failure is a defect, not
    a finding.
    """
    rows = ~refit.empty | refit.empty_used
    original, perturbed = (a5[rows, refit.col] for a5 in refit.a5)
    if not np.array_equal(perturbed, original):
        raise _BaselineMismatch(
            "P-c failed: the A5 weights at H_ref changed although no "
            "clipped entry feeds H3a (defect)"
        )
