"""Count the special cases of the exact conditions and of the fitted rules."""

from __future__ import annotations

from lpc.blend.closed_form import closed_form_floor_count
from lpc.blend.profile import nu_cap_clip_count
from lpcstudy.counts.counters import ALL_COUNTERS, FIT_COUNTERS
from lpcstudy.evaluation.exact import ORACLE_COUNTERS, StateOracles
from lpcstudy.records import Cell, FittedRules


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
