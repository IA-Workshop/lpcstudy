"""Name each special case that the study counts."""

from __future__ import annotations

import numpy as np

from lpc.blend.regimes import RegimeMap
from lpc.blend.weight import curvature
from lpc.floors import TINY
from lpcstudy.evaluation.exact import ORACLE_COUNTERS
from lpcstudy.evaluation.moments import EnsembleMoments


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
      by the expression of ``weight.curvature``. Thus negative values from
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
        "curvature_floor": int((curvature(moments) < TINY).sum()),
        "decisive_floor": int((moments.sq_plp[:, where[0]] < TINY).sum()),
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

They are ``DRAW_COUNTERS`` and ``ENTRY_COUNTERS`` (from ``lpc.forecast``), the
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
