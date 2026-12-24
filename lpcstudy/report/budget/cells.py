"""Write the size of each source of error, with its flag.

Each function returns ``(size text, flag)`` for one row of the budget. The
size is a number, ``0 (...)``, or ``not estimated: <reason>``. A missing key
never raises and never gives a blank cell, so no gap is silent. The flag
tells if the size is below 10% of the sampling half-width. ``ROW_CELLS``
lists the functions in the order of the rows. The row rules come from
DEC-0024 (the uncertainty budget design, M1 to M9) in
docs/agent/records/decisions.md.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from lpcstudy.config import StudyConfig
from lpcstudy.report.budget.formulas import (
    DrawCheck,
    below_tenth,
    mc_error_reason,
    oracle_change_share,
    oracle_range_bound,
)
from lpcstudy.report.budget.parts import IntervalPart
from lpcstudy.report.budget.wording import (
    INTERVAL_UNBOUNDED,
    LM_ABSENT,
    LM_PRESENT,
    NOT_ESTIMATED,
)
from lpcstudy.report.coverage import coverage_f

# Round-off size, as a fraction of max(|lo|, |hi|) of the interval
# (dimensionless). It is the measured perturbation of the QoI statistics
# between two platforms, at most 6.0e-5 relative (DEV-0 against the v1
# pilot), rounded up.
ROUNDOFF_RELATIVE = 1e-4
# Size text of a row that needs an interval, if the results have none.
NO_INTERVAL = NOT_ESTIMATED + "no interval in these results"


@dataclass(frozen=True)
class BudgetCase:
    """Hold what one cell of a budget table needs.

    Attributes
    ----------
    qoi : str
        The quantity of interest (QoI), from ``wording.QOI_IDS``.
    part : IntervalPart
        The part of the QoI, with its stored interval.
    system : dict
        The results of one system.
    config : StudyConfig
        Source of the bootstrap, iteration, horizon and noise settings.
    level : float
        Level of the interval (dimensionless).
    """

    qoi: str
    part: IntervalPart
    system: dict
    config: StudyConfig
    level: float


def _num(value: float) -> str:
    """Format a number with three significant digits."""
    return f"{value:.3g}"


def _draw_check(system: dict) -> tuple[DrawCheck | None, str]:
    """Return check V4 of a system, or the reason for its absence.

    The result is ``(check, "")`` or ``(None, reason)``. Each cause has its
    own reason: V4 is absent, V4 has no ``used_M``, or V4 has no complete
    entry for the used number of draws.
    """
    conv = system.get("validation", {}).get("convergence")
    if not isinstance(conv, dict):
        return None, "V4 absent from these results"
    if "used_M" not in conv:
        return None, "V4 present but used_M missing"
    used = int(conv["used_M"])
    entry = conv.get(str(used))
    if not isinstance(entry, dict) or "median_half_width" not in entry:
        return (
            None,
            f"V4 present but its entry for the used M = {used} (or its "
            "median_half_width) is missing",
        )
    largest = max(int(k) for k in conv if str(k).isdigit())
    check = DrawCheck(
        float(entry["median_half_width"]),
        float(entry.get("mean_abs_dev_from_max", math.nan)),
        used,
        largest,
    )
    return check, ""


def _range_bias(case: BudgetCase) -> str:
    """Return the oracle-draw text of H2a(i), with F1 if possible."""
    check, why = _draw_check(case.system)
    # H2a(i) takes its initial segments over the horizons of at least one
    # Lyapunov time (LT).
    k = sum(1 for h in case.config.eval_horizons_lyapunov if h >= 1.0)
    if check is None:
        bound = f"F1 not computable: {why}"
    elif k not in (2, 3):
        bound = (
            "F1 not computable: tabulated for 2 or 3 horizons, this "
            f"configuration has {k}"
        )
    else:
        bound = (
            f"indicative F1 = {_num(oracle_range_bound(check.half_width, k))} "
            f"(bias of a zero-range state, independent draw noise across {k} "
            "horizons; not a bound on the median; V4 at H_ref only)"
        )
    return f"finite-M bias upward (toward fail); {bound}"


def _change_share(case: BudgetCase) -> str:
    """Return the text of F2 for H2b(ii), or why it is not computable."""
    check, why = _draw_check(case.system)
    n_states = case.part.n_states
    if check is not None:
        if not n_states or n_states < 1:
            why = "the number of states of the change is missing"
        elif not math.isfinite(check.mean_deviation):
            why = "V4's mean_abs_dev_from_max is missing or not finite"
        elif check.used_draws >= check.max_draws:
            why = (
                "V4 has no larger M than the one used "
                f"(M = {check.used_draws})"
            )
    if why:
        return f"share not computable: {why}"
    return (
        f"share ≈ F2 = {_num(oracle_change_share(check, n_states, case.level))}"
    )


def oracle_cell(case: BudgetCase) -> tuple[str, str]:
    """State the bias from the finite number ``M`` of oracle draws.

    The text gives the direction of the bias, but no size. It includes the
    indicative formulas F1 or F2 where one exists.
    """
    if case.qoi == "H2a(i)":
        text = _range_bias(case)
    elif case.qoi == "H2a(ii)":
        text = (
            "per-state draw variance on the logit scale not stored; the "
            "classical part attenuates toward 0 (favors a pass; a fail is "
            "robust)"
        )
    elif case.qoi == "H2b(i)":
        text = (
            "draw noise flips ranks across the "
            f"{len(case.config.noise_levels)} ρ cells and attenuates the mean "
            "toward 0 (against a pass; a fail is not certified against it); "
            "V4 exists only at ρ = 1%"
        )
    elif case.qoi == "H2b(ii)":
        text = (
            "finite-M clip-boundary bias (≤ 0.40 s per state near a clip "
            "bound, partly canceling in the pair); variance inside the "
            f"interval, {_change_share(case)}"
        )
    else:
        text = (
            "M-draw noise enters only through the fitted A4 and A5 inputs "
            "(the interval is conditional on them)"
        )
    return NOT_ESTIMATED + text, "not estimated"


def sampling_cell(case: BudgetCase) -> tuple[str, str]:
    """Return the half-width of the interval. The other rows compare to it."""
    if case.part.half_width is None:
        return NO_INTERVAL, "—"
    if not case.part.bounded:
        return (
            NOT_ESTIMATED
            + "interval unbounded (failed resamples at the A3 threshold)",
            "—",
        )
    return _num(case.part.half_width), "—"


def bootstrap_cell(case: BudgetCase) -> tuple[str, str]:
    """Return the larger Monte Carlo error of the two interval endpoints.

    If the error is None, the cell gives the reason.
    """
    part = case.part
    if part.ci is None:
        return NO_INTERVAL, "not estimated"
    if part.se is None:
        return (
            NOT_ESTIMATED
            + "no ci_mc_se in these results (written before WU-0008.2a)",
            "not estimated",
        )
    if len(part.se) != 2 or None in part.se:
        reason = mc_error_reason(
            part, case.config.bootstrap_resamples, case.level
        )
        return NOT_ESTIMATED + reason, "not estimated"
    size = max(float(part.se[0]), float(part.se[1]))
    text = f"{_num(size)} (lower {_num(part.se[0])}, upper {_num(part.se[1])})"
    if size == 0.0:
        text = "0 (tie at the endpoint)"
    return text, below_tenth(size, part.half_width)


def discretization_cell(case: BudgetCase) -> tuple[str, str]:
    """Return 0: the truth and the model use the same discrete map.

    The text also shows check V6, the map against a half step (σ_x).
    """
    v6 = case.system.get("validation", {}).get("integrator_max_dev_sigma")
    shown = (
        "V6 not in these results"
        if v6 is None
        else f"V6 = {_num(float(v6))} σ_x"
    )
    return (
        f"0 (LPC.NV.1: truth and model share the discrete map); {shown} "
        "(map against half step over 1 LT; not added)",
        "yes",
    )


def lm_summary_present(system: dict) -> bool:
    """Return True if the results have a Levenberg-Marquardt summary.

    The summary is ``handling.cells[<cell id>].lm``. The cell IDs depend on
    the configuration. Each part in ``by_kind`` has an ``n_estimates``. The
    summary is present if a cell has an ``lm`` block with at least one part
    with ``n_estimates > 0``. The diagnostics subsection of the report
    prints these parts.
    """
    handling = system.get("handling")
    cells = handling.get("cells") if isinstance(handling, dict) else None
    if not isinstance(cells, dict):
        return False
    for record in cells.values():
        block = record.get("lm") if isinstance(record, dict) else None
        parts = block.get("by_kind") if isinstance(block, dict) else None
        if isinstance(parts, dict) and any(
            isinstance(p, dict) and p.get("n_estimates") for p in parts.values()
        ):
            return True
    return False


def iterative_cell(case: BudgetCase) -> tuple[str, str]:
    """Return why the iterative error of the PLP state fit has no size.

    If the summary is present, the text points to the diagnostics
    subsection of the report. No number of the summary is printed as an
    estimate.
    """
    if not lm_summary_present(case.system):
        return LM_ABSENT, "not estimated"
    steps = case.config.estimator_refine_steps
    return LM_PRESENT.format(steps=steps, doubled=2 * steps), "not estimated"


def roundoff_cell(case: BudgetCase) -> tuple[str, str]:
    """Return the round-off size, a fraction of the larger bound."""
    if case.part.half_width is None:
        return NO_INTERVAL, "not estimated"
    if not case.part.bounded:
        return INTERVAL_UNBOUNDED, "not estimated"
    size = ROUNDOFF_RELATIVE * max(abs(float(b)) for b in case.part.ci)
    return _num(size), below_tenth(size, case.part.half_width)


def _recovered_share(system: dict, key: str, reference: str) -> str:
    """Return the text of one recovered gain share, in percent.

    ``key`` names the share in ``oracle_recovery``. ``reference`` is the
    oracle rule that gives 100%.
    """
    recovery = system.get("oracle_recovery")
    if not isinstance(recovery, dict) or key not in recovery:
        return f"not available (no {key} in these results)"
    value = recovery[key]
    if value is None or not math.isfinite(float(value)):
        # The denominator is not positive.
        return f"not computable (A2 ≤ {reference})"
    return f"{_num(100 * float(value))}% of {reference}"


def _proxy_correlation(system: dict, name: str) -> str:
    """Return the H1d Spearman correlation of one proxy, as text."""
    h1d = system.get("H1d")
    rows = h1d.get("rows") if isinstance(h1d, dict) else None
    if not isinstance(rows, dict):
        return "n/a"
    value = rows.get(name, {}).get("spearman")
    return "n/a" if value is None else _num(float(value))


def proxy_cell(case: BudgetCase) -> tuple[str, str]:
    """Return the proxy error.

    The error is 0 by construction for the quantities that use oracle
    values. For H3c, the row reports the fidelity of the deployable rules.
    """
    if case.qoi != "H3c":
        return (
            "0: by construction (oracle w*, oracle seeds, oracle Λ̃; no "
            "deployable proxy enters)",
            "—",
        )
    system = case.system
    return (
        NOT_ESTIMATED
        + "the QoI compares two deployable rules, so proxy error is not an "
        "error of this QoI; reported separately: A4 recovers "
        f"{_recovered_share(system, 'A4_vs_A4o', 'A4o')} gain over A2, A5 "
        f"recovers {_recovered_share(system, 'A5_vs_Astar', 'A*')} gain; H1d "
        "Spearman, proxy against oracle: analog seed "
        f"{_proxy_correlation(system, 'analog_seed')}, estimation seed "
        f"{_proxy_correlation(system, 'estimation_seed')}, growth "
        f"{_proxy_correlation(system, 'growth')} (N̂ "
        f"{_proxy_correlation(system, 'nhat')}, reported only)",
        "—",
    )


def model_form_cell(case: BudgetCase) -> tuple[str, str]:
    """Return the limitation that the model form error has no estimate."""
    return (
        NOT_ESTIMATED
        + "v3 section 8 (exact model, three systems, scalar observable)",
        "—",
    )


def coverage_cell(case: BudgetCase) -> tuple[str, str]:
    """Return the shortfall of the interval procedure.

    The size is in the units of the QoI.
    """
    shortfall = coverage_f(case.qoi, case.part.label, case.level)
    if shortfall is None:
        return (
            NOT_ESTIMATED
            + "no WU-0006 case has a binary target (C7's zero column is "
            "constant)",
            "not estimated",
        )
    if not case.part.bounded:
        return INTERVAL_UNBOUNDED, "not estimated"
    if shortfall <= 0.0:
        return "0 (coverage ≥ nominal)", "yes"
    size = shortfall * case.part.half_width
    return _num(size), below_tenth(size, case.part.half_width)


# The cell functions, in the order of ``wording.ROW_NAMES``.
ROW_CELLS: tuple[Callable[[BudgetCase], tuple[str, str]], ...] = (
    oracle_cell,
    sampling_cell,
    bootstrap_cell,
    discretization_cell,
    iterative_cell,
    roundoff_cell,
    proxy_cell,
    model_form_cell,
    coverage_cell,
)
