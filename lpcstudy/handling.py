"""Counts of every clipped, replaced or failed value (PRIME.4).

``pipeline`` and ``experiments`` gather these counts into the ``handling``
block of ``results.json``, so that no replacement is silent. ``cell_handling``
makes the record of one cell, ``fit_block`` that of one rule fit, and
``check_record`` that of a check. ``COUNTER_DENOMINATOR`` names the total that
each count is a part of.
"""

from __future__ import annotations

import numpy as np

from .allocation import RegimeMap, closed_form_floor_count, nu_cap_clip_count
from .ensemble import (
    DRAW_COUNTERS,
    DRAW_COLUMN,
    ENTRY_COUNTERS,
    LM_FIELDS,
    EnsembleMoments,
    EvaluationDraws,
)
from .estimation import lm_summary
from .oracle import ORACLE_COUNTERS, StateOracles, curvature
from .records import Cell, FittedRules, SplitData


# Handling counters.
def moment_counters(
    moments: EnsembleMoments, reference_horizon: int
) -> dict[str, int]:
    """Count the special cases in the stored moment arrays.

    The counts come from the stored arrays, so the moment code needs no
    extra counters. A *sentinel* is a counter that is expected to stay 0.

    * ``zero_variance_corr``: moment entries (state, horizon) where the CP
      error or the PLP error is constant over the oracle draws. The code
      sets the correlation of such an entry to 0. ``_cp`` and ``_plp`` are
      the two parts, so ``zero_variance_corr == _cp + _plp - both``. The
      count is over all horizons. H2e, "noise matching" (v3, section 2),
      reports the ``H_ref`` slice.
    * ``curvature_floor``: entries with ``kappa = E[(e_C - e_P)^2] < 1e-300``,
      by the expression of ``oracle.curvature``. Thus negative values from
      cancellation also count. Theorem P1(a) gives ``kappa >= rho^2 / k``,
      with ``k`` the number of analogs that CP averages. Thus this counter
      is a sentinel.
    * ``decisive_floor``: states with ``E[e_P^2] < 1e-300`` at ``H_ref``.
      This is the floor of the decisive ratio in ``score_rules``. It is
      also a sentinel.

    Parameters
    ----------
    moments : EnsembleMoments
        Oracle moments of a split of a cell, from ``ensemble_moments``,
        with the constancy masks.
    reference_horizon : int
        Reference horizon ``H_ref`` (steps).

    Returns
    -------
    dict[str, int]
        The five counters.

    Raises
    ------
    ValueError
        If the moments have no ``cp_constant`` or no ``plp_constant``, or if
        ``H_ref`` is not one of the horizons.
    """
    if moments.cp_constant is None or moments.plp_constant is None:
        raise ValueError(
            "moment_counters needs moments from ensemble_moments "
            "(constancy masks)"
        )
    where = np.nonzero(moments.horizons == reference_horizon)[0]
    if where.size == 0:
        raise ValueError(
            f"reference horizon {reference_horizon} is not among the horizons"
        )
    cp, plp = moments.cp_constant, moments.plp_constant
    return {
        "zero_variance_corr": int((cp | plp).sum()),
        "zero_variance_corr_cp": int(cp.sum()),
        "zero_variance_corr_plp": int(plp.sum()),
        "curvature_floor": int((curvature(moments) < 1e-300).sum()),
        "decisive_floor": int((moments.sq_plp[:, where[0]] < 1e-300).sum()),
    }


FIT_COUNTERS: tuple[str, ...] = (
    "empty_regime_fallback",
    "empty_regime_fallback_chosen",
    "pooled_curvature_floor",
    "regime_target_constant",
)
"""Scalar counters of one ``fit_rules`` call.

``FittedRules.handled`` also holds ``empty_regime_fallback_by_K``, a dict
with the string of ``K`` as key."""


def fit_counters(
    regimes: dict[int, RegimeMap],
    chosen: int,
    a2_floor: int,
    target_constant: int,
) -> dict[str, object]:
    """Count the special cases of one rule fit.

    * ``empty_regime_fallback``: (K, regime) pairs with no calibration
      (state, draw), summed over all fitted ``K``. The count for each ``K``
      is in ``empty_regime_fallback_by_K``. The count at the chosen ``K`` is
      ``empty_regime_fallback_chosen``. Only the chosen ``K`` goes into rule
      A5 and the H3 hypotheses.
    * ``pooled_curvature_floor``: (pool, horizon) pairs where the summed
      curvature of the pool is below ``1e-300``. The pools are the A2 pool
      and each regime pool of each ``K``.
    * ``regime_target_constant``: constant tree targets, counted once for
      each fit.

    Parameters
    ----------
    regimes : dict[int, RegimeMap]
        Calibrated maps by ``K`` (built by ``calibrate_regimes``).
    chosen : int
        The chosen ``K``.
    a2_floor : int
        :func:`pooled_floor_count` of the rule A2 pool.
    target_constant : int
        :func:`constant_target_count` of the tree targets.

    Returns
    -------
    dict[str, object]
        The counters of ``FIT_COUNTERS`` and ``empty_regime_fallback_by_K``.
    """
    by_k = {str(k): int(regimes[k].empty.sum()) for k in sorted(regimes)}
    return {
        "empty_regime_fallback": sum(by_k.values()),
        "empty_regime_fallback_by_K": by_k,
        "empty_regime_fallback_chosen": by_k[str(chosen)],
        "pooled_curvature_floor": int(
            a2_floor + sum(r.pooled_curvature_floor for r in regimes.values())
        ),
        "regime_target_constant": int(target_constant),
    }


# The handling block.
HANDLING_SCHEMA: str = "lpcstudy.handling/2"
"""Schema id of the handling block.

Version 2 adds the ``lm`` block of each cell and the counters
``lm_nonfinite_cost`` and ``lm_nonfinite_jacobian`` to version 1. It does not
remove or change a part of version 1."""


CELL_COUNTERS: tuple[str, ...] = (
    "invariant_mean_replacements",
    "nu_replacements",
    "error_clips",
    "error_clips_cp",
    "error_clips_plp",
    "error_clips_nonfinite",
    "error_clips_plp_href",
    "error_clips_nonfinite_href",
    "gain_replacements",
    "gain_floor",
    "zero_variance_corr",
    "zero_variance_corr_cp",
    "zero_variance_corr_plp",
    "curvature_floor",
    "decisive_floor",
    "lm_nonfinite_cost",
    "lm_nonfinite_jacobian",
)
"""Counters of a cell record, for each kind and in total.

They are ``DRAW_COUNTERS`` and ``ENTRY_COUNTERS`` (from ``ensemble``), the
sum ``error_clips`` of the entry counters, and the ``moment_counters``."""


EVALUATION_COUNTERS: tuple[str, ...] = (
    "nu_cap_clips",
    "closed_form_floor_a4",
    "closed_form_floor_a4o",
)
"""Counters of the ``evaluation`` block of a core cell.

They depend on the fitted proxies (``evaluation_block``)."""


ALL_COUNTERS: tuple[str, ...] = (
    *CELL_COUNTERS,
    *ORACLE_COUNTERS,
    *EVALUATION_COUNTERS,
    *FIT_COUNTERS,
)
"""All counter names. The ``totals`` of a block have exactly these keys."""


KINDS: tuple[str, ...] = ("oracle", "eval", "check")
"""Sources of the counts of a cell record.

The sources are the oracle draws, the evaluation draws, and a validation
check (V3 or V4) that makes its own forecasts."""


# Denominators of a cell record. Each is the number of units that a counter
# counts over, for example states or estimates.
CELL_DENOMINATORS: tuple[str, ...] = (
    "estimates",
    "error_entries",
    "href_draws",
    "eval_draws",
    "moment_entries",
    "states",
)


COUNTER_DENOMINATOR: dict[str, str | None] = {
    "invariant_mean_replacements": "estimates",
    "nu_replacements": "estimates",
    "error_clips": None,
    "error_clips_cp": "error_entries",
    "error_clips_plp": "error_entries",
    "error_clips_nonfinite": "error_entries",
    "error_clips_plp_href": "href_draws",
    "error_clips_nonfinite_href": "href_draws",
    "gain_replacements": "eval_draws",
    "gain_floor": "eval_draws",
    "zero_variance_corr": "moment_entries",
    "zero_variance_corr_cp": "moment_entries",
    "zero_variance_corr_plp": "moment_entries",
    "curvature_floor": "moment_entries",
    "decisive_floor": "states",
    "lm_nonfinite_cost": "estimates",
    "lm_nonfinite_jacobian": "estimates",
    "local_dim_zero_distance": "states",
    "oracle_gain_floor": "states",
    "oracle_nonfinite": "states",
    "nu_cap_clips": "nu_cap_estimates",
    "closed_form_floor_a4": "test_eval_draws",
    "closed_form_floor_a4o": "test_states",
    "empty_regime_fallback": "regimes",
    "empty_regime_fallback_chosen": "chosen_regimes",
    "pooled_curvature_floor": "pools",
    "regime_target_constant": "targets",
}
"""Denominator of each counter, as a key of ``denominators`` of the block.

None marks a total that mixes CP and PLP entries. Such a total has no
denominator."""


def cell_id(label: str, noise: float, library_size: int, core: bool) -> str:
    """Return the id of a cell in ``handling.cells``.

    The form is ``<label>|rho=<g>|n_lib=<n>|core``, or ``sweep`` in place of
    ``core``.
    """
    kind = "core" if core else "sweep"
    return f"{label}|rho={noise:g}|n_lib={library_size}|{kind}"


def _new_kind() -> dict:
    """Return an empty record of one kind, with all counts and denominators 0.

    The record has the keys ``counts`` and ``denominators``.
    """
    return {
        "counts": dict.fromkeys(CELL_COUNTERS, 0),
        "denominators": dict.fromkeys(CELL_DENOMINATORS, 0),
    }


def _add_to_kind(
    kind: dict,
    handled: np.ndarray,
    clip_entries: dict[str, int],
    moment: dict[str, int] | None,
    denominators: dict[str, int],
) -> None:
    """Add the per-state columns, entry totals and moment counters to a kind.

    The function changes ``kind`` in place.

    Parameters
    ----------
    kind : dict
        Record of one kind (``_new_kind``). The function adds to it.
    handled : np.ndarray
        Per-state counts, one column for each name of ``DRAW_COUNTERS``.
    clip_entries : dict[str, int]
        Totals of ``ENTRY_COUNTERS``.
    moment : dict[str, int] or None
        Output of ``moment_counters``, or None.
    denominators : dict[str, int]
        Values to add to the denominators.
    """
    counts = kind["counts"]
    for name in DRAW_COUNTERS:
        counts[name] += int(handled[:, DRAW_COLUMN[name]].sum())
    for name in ENTRY_COUNTERS:
        counts[name] += int(clip_entries[name])
        counts["error_clips"] += int(clip_entries[name])
    for name, value in (moment or {}).items():
        counts[name] += int(value)
    for name, value in denominators.items():
        kind["denominators"][name] += int(value)


LMParts = dict[str, list[tuple[np.ndarray, np.ndarray, np.ndarray]]]
"""For each kind, the ``(residual, accepted, late_progress)`` arrays of each
computation of the cell."""


def _lm_arrays(
    parts: list[tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Flatten and join the arrays of a number of computations.

    If there are no computations, the three arrays are empty.
    """
    if not parts:
        return (
            np.zeros(0),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.int32),
        )
    return tuple(
        np.concatenate([part[i].ravel() for part in parts]) for i in range(3)
    )


def lm_block(parts: LMParts, noise: float, dof: int) -> dict:
    """Return the ``lm`` block of a cell record.

    The block gives a summary of the Levenberg-Marquardt fits. Each fit is
    the iterative search that estimates one start state from noisy data.

    Parameters
    ----------
    parts : dict
        Map from a ``KINDS`` name to the list of ``(residual, accepted,
        late_progress)`` arrays of each computation of that kind. A missing
        kind has no computations.
    noise : float
        Noise level ``rho`` of the cell (dimensionless).
    dof : int
        Degrees of freedom ``D - m`` of the goodness-of-fit reference,
        stored as ``gof_dof``. It is the embedding dimension minus the state
        dimension, 4 for the main systems.

    Returns
    -------
    dict
        ``lm_summary`` of all estimates of the cell, and ``by_kind``: the
        summary of each kind of ``KINDS``. A kind without estimates has
        ``n_estimates`` 0 and None values. ``sum_totals`` reads only
        ``counts``, so this block is not in ``totals``. The block is only
        reported. No verdict reads it.
    """
    by_kind = {
        kind: lm_summary(*_lm_arrays(parts.get(kind, [])), noise, dof)
        for kind in KINDS
    }
    pooled = [part for kind in KINDS for part in parts.get(kind, [])]
    return {**lm_summary(*_lm_arrays(pooled), noise, dof), "by_kind": by_kind}


def cell_record(kinds: dict[str, dict], lm: dict | None = None) -> dict:
    """Assemble a cell record from its kinds. A missing kind counts as 0.

    The counts and denominators are the sums over ``KINDS``. ``by_kind``
    keeps the parts. If ``lm`` (the ``lm_block``) is given, the record has
    it under the key ``lm``.
    """
    full = {kind: kinds.get(kind) or _new_kind() for kind in KINDS}
    record = {
        "counts": {
            name: sum(full[k]["counts"][name] for k in KINDS)
            for name in CELL_COUNTERS
        },
        "by_kind": full,
        "denominators": {
            name: sum(full[k]["denominators"][name] for k in KINDS)
            for name in CELL_DENOMINATORS
        },
    }
    if lm is not None:
        record["lm"] = lm
    return record


def _lm_part(
    source: EnsembleMoments | EvaluationDraws, name: str, shape: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the Levenberg-Marquardt arrays of a computation.

    Raises
    ------
    ValueError
        If an array is missing, or an array does not have the shape
        ``shape``.
    """
    arrays = tuple(getattr(source, field_name) for field_name in LM_FIELDS)
    if any(a is None for a in arrays):
        raise ValueError(
            f"{name}: carries no Levenberg-Marquardt arrays "
            "(built by hand or a view)"
        )
    if any(a.shape != shape for a in arrays):
        raise ValueError(
            f"{name}: Levenberg-Marquardt arrays have shapes "
            f"{[a.shape for a in arrays]}, expected {shape} each"
        )
    return arrays


def cell_handling(
    splits: dict[str, SplitData],
    n_oracle_draws: int,
    reference_horizon: int,
    noise: float,
    dof: int,
) -> dict:
    """Return the handling record of one cell, from the counts it stored.

    The record sums over the splits. The oracle kind comes from the moments:
    the per-state ``handled``, the entry totals and the moment counters. The
    eval kind comes from the evaluation draws. The function computes no
    forecast again and makes no random draw.

    Parameters
    ----------
    splits : dict[str, SplitData]
        The splits of the cell, from ``Study.run_cell``.
    n_oracle_draws : int
        Number ``M`` of oracle draws for each state. The moments do not
        store it.
    reference_horizon : int
        Reference horizon ``H_ref`` (steps).
    noise : float
        Noise level ``rho`` of the cell (dimensionless). It scales the
        goodness-of-fit reading of the ``lm`` block.
    dof : int
        ``D - m`` of the cell: the embedding dimension minus the state
        dimension. It is the number of degrees of freedom of the chi-square
        reference of ``c / rho^2``.

    Returns
    -------
    dict
        ``{counts, by_kind, denominators, lm}``, with each counter of
        ``CELL_COUNTERS``, each denominator of ``CELL_DENOMINATORS``, and
        the ``lm_block`` of the cell.

    Raises
    ------
    ValueError
        If the moments or draws of a split have no counts or no
        Levenberg-Marquardt arrays (made by hand, or after a subset). Also
        if the arrays do not have the shape of the draws.
    """
    oracle, evaluation = _new_kind(), _new_kind()
    lm_parts: LMParts = {"oracle": [], "eval": []}
    for name, data in splits.items():
        moments, evals = data.moments, data.evals
        if moments.handled is None or moments.clip_entries is None:
            raise ValueError(
                f"split {name!r}: moments carry no counts "
                "(built by hand or a view)"
            )
        n, n_hor = len(moments.handled), len(moments.horizons)
        lm_parts["oracle"].append(
            _lm_part(moments, f"split {name!r} moments", (n, n_oracle_draws))
        )
        _add_to_kind(
            oracle,
            moments.handled,
            moments.clip_entries,
            moment_counters(moments, reference_horizon),
            {
                "states": n,
                "estimates": n * n_oracle_draws,
                "error_entries": n * n_oracle_draws * n_hor,
                "href_draws": n * n_oracle_draws,
                "moment_entries": n * n_hor,
            },
        )
        if evals is not None:
            if evals.handled is None or evals.clip_entries is None:
                raise ValueError(
                    f"split {name!r}: evaluation draws carry no counts"
                )
            draws, n_hor_ev = evals.cp_err.shape[1], evals.cp_err.shape[2]
            lm_parts["eval"].append(
                _lm_part(evals, f"split {name!r} evaluation draws", (n, draws))
            )
            _add_to_kind(
                evaluation,
                evals.handled,
                evals.clip_entries,
                None,
                {
                    "estimates": n * draws,
                    "error_entries": n * draws * n_hor_ev,
                    "href_draws": n * draws,
                    "eval_draws": n * draws,
                },
            )
    return cell_record(
        {"oracle": oracle, "eval": evaluation}, lm_block(lm_parts, noise, dof)
    )


def check_record(
    handled: dict[str, int],
    clip_entries: dict[str, int],
    n_states: int,
    n_draws: int,
    n_horizons: int,
    noise: float,
    dof: int,
    lm: tuple[np.ndarray, np.ndarray, np.ndarray],
) -> dict:
    """Return the handling record of a validation check (V3 or V4).

    These checks make their own forecasts, so they are not cells.

    Parameters
    ----------
    handled : dict[str, int]
        Column sums of ``DrawBatch.handled``, by ``DRAW_COUNTERS`` name.
    clip_entries : dict[str, int]
        Totals of ``ENTRY_COUNTERS``.
    n_states, n_draws, n_horizons : int
        Size of the check: states, draws for each state, horizons.
    noise : float
        Noise level ``rho`` of the check (dimensionless).
    dof : int
        ``D - m`` of the system of the check (see ``cell_handling``).
    lm : tuple of np.ndarray
        ``(residual, accepted, late_progress)`` of the estimates of the
        check, ``n_states * n_draws`` values each. The record keeps only
        their summary.

    Returns
    -------
    dict
        A cell record with only the ``check`` kind filled, and its ``lm``
        block.

    Raises
    ------
    ValueError
        If an array does not have ``n_states * n_draws`` values.
    """
    if any(np.size(a) != n_states * n_draws for a in lm):
        raise ValueError(
            f"check_record: expected {n_states * n_draws} estimates per array, "
            f"got {[np.size(a) for a in lm]}"
        )
    kind = _new_kind()
    matrix = np.array(
        [[handled[name] for name in DRAW_COUNTERS]], dtype=np.int64
    )
    _add_to_kind(
        kind,
        matrix,
        clip_entries,
        None,
        {
            "states": n_states,
            "estimates": n_states * n_draws,
            "error_entries": n_states * n_draws * n_horizons,
            "href_draws": n_states * n_draws,
        },
    )
    return cell_record({"check": kind}, lm_block({"check": [lm]}, noise, dof))


def oracle_block(oracles: StateOracles) -> dict:
    """Return the counts of the state oracles of one split.

    The form is ``{counts: ORACLE_COUNTERS, denominators: {states}}``.

    Raises
    ------
    ValueError
        If the state oracles have no counts (made by hand, or a view).
    """
    if oracles.handled is None:
        raise ValueError(
            "the state oracles carry no counts (built by hand or a view)"
        )
    return {
        "counts": {
            name: int(oracles.handled[:, i].sum())
            for i, name in enumerate(ORACLE_COUNTERS)
        },
        "denominators": {"states": int(len(oracles.handled))},
    }


def evaluation_block(cell: Cell, rules: FittedRules) -> dict:
    """Return the counters of a core cell that need the fitted proxies.

    Call it after ``fit_rules``. The *observability* ``nu`` is the local
    sensitivity of the state estimate to the observations (v3, section 5).
    ``nu_hat`` is its deployable estimate, capped at ``nu_cap``.

    * ``nu_cap_clips``: estimates with ``nu_hat > nu_cap``, for each split
      and in total. The cap is the 99th percentile on construction, so about
      1% of the construction estimates exceed it. On the other splits the
      count is a diagnostic.
    * ``closed_form_floor_a4``: test evaluation draws where the floor of the
      rule A4 weight applies (``eps_hat^2 + delta_hat^2 < 1e-300``).
    * ``closed_form_floor_a4o``: test states where the same floor applies
      with the oracle seeds (rule A4o).

    The two floor counters are sentinels. The counts come from the arrays.
    ``ProfileProxies.features`` has no counter, because it runs many times.
    """
    cap = rules.proxies.nu_cap
    by_split = {
        name: nu_cap_clip_count(data.evals.est_nu, cap)
        for name, data in cell.splits.items()
        if data.evals is not None
    }
    test = cell.splits["test"]
    eps_hat, delta_hat = rules.proxies.seeds(test.evals, cell.noise)
    moments = test.moments
    return {
        "counts": {
            "nu_cap_clips": sum(by_split.values()),
            "closed_form_floor_a4": closed_form_floor_count(
                eps_hat**2, delta_hat**2
            ),
            "closed_form_floor_a4o": closed_form_floor_count(
                moments.analog_seed**2, moments.est_seed**2
            ),
        },
        "by_split": {"nu_cap_clips": by_split},
        "denominators": {
            "nu_cap_estimates": int(
                sum(
                    data.evals.est_nu.size
                    for data in cell.splits.values()
                    if data.evals is not None
                )
            ),
            "test_eval_draws": int(test.evals.est_nu.size),
            "test_states": int(len(moments.analog_seed)),
        },
    }


def fit_block(rules: FittedRules, n_horizons: int) -> dict:
    """Return the ``fitting`` block of rules fitted on a core cell.

    ``n_horizons`` is the number of horizons of the cell. The ``pools``
    denominator is ``n_horizons * (1 + total number of regimes)``.
    """
    counts = {name: int(rules.handled[name]) for name in FIT_COUNTERS}
    n_regimes = sum(rules.regimes)
    return {
        "counts": counts,
        "empty_regime_fallback_by_K": dict(
            rules.handled["empty_regime_fallback_by_K"]
        ),
        "denominators": {
            "regimes": int(n_regimes),
            "chosen_regimes": int(rules.chosen_regimes),
            "pools": int(n_horizons * (1 + n_regimes)),
            "targets": 2,
        },
    }


def empty_fit_block() -> dict:
    """Return a ``fitting`` block of zeros, for a system with no rule fit."""
    return {
        "counts": dict.fromkeys(FIT_COUNTERS, 0),
        "empty_regime_fallback_by_K": {},
        "denominators": {
            "regimes": 0,
            "chosen_regimes": 0,
            "pools": 0,
            "targets": 0,
        },
    }


def sum_totals(blocks: list[dict]) -> dict[str, int]:
    """Sum each counter of ``ALL_COUNTERS`` over the blocks.

    Each block adds its ``counts``, and the counts of its ``evaluation`` and
    ``fitting`` sub-blocks if it has them. A counter that no block has is 0,
    so each key is present.
    """
    totals = dict.fromkeys(ALL_COUNTERS, 0)
    for block in blocks:
        for part in (block, block.get("evaluation"), block.get("fitting")):
            for name, value in (part or {}).get("counts", {}).items():
                totals[name] += int(value)
    return totals
