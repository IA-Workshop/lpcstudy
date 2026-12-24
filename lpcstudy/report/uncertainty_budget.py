"""Print the uncertainty budget: each source of error and its size.

A statistic without its uncertainty is not a result. This module writes the
*uncertainty budget*: one table for each primary quantity of interest (QoI),
with one row for each source of error. The nine rows are oracle draws,
sampling, bootstrap Monte Carlo error, discretization, iteration, round-off,
proxy error, model form and the coverage of the interval procedure.

The study design is docs/study/proposal_and_methods_v3.md (v3). The primary
hypotheses are H2a, "separation: once the seeds are fixed, w* does not depend
on horizon or instability", H2b, "w* rises with noise level, and with library
size below saturation", and H3c, "a few regimes cost almost nothing against
the closed form" (v3 section 2). The *best weight* ``w*`` is the weight on
the analog forecaster (CP) that minimizes the mean squared error of its blend
with the physics-based forecaster (PLP) (Theorem P1 in v3).
An *oracle draw* is one noise draw that gives one oracle estimate of ``w*``.

The functions are pure. They read the ``results`` dictionary and the
configuration, and they return lists of text lines. They use no randomness and
change no number in ``results.json``. ``document`` calls them.

The budget rules, in short:

* The bias from a finite number ``M`` of oracle draws is stated with its
  direction, but not sized. Only the indicative formulas F1 and F2 are given.
* Discretization error is 0: truth and model use the same discrete map.
* The iterative error of the PLP state fit is not estimated.
* Round-off is ``1e-4`` of the larger interval bound in magnitude.
* The *coverage simulation* gives the size of the interval-procedure error.
  It is a Monte Carlo study on synthetic series that measured how often the
  block-5 percentile interval covers the true value.
* A numerical row is flagged unless its size is below 10% of the sampling
  half-width.

See DEC-0024 (the uncertainty budget design, M1 to M9) in
docs/agent/records/decisions.md. The rules for these texts are NVVUQ.3 (QoI
declaration), NVVUQ.15 (uncertainty budget), NVVUQ.16 (interval labels) and
NVVUQ.22 (reported QoIs) in docs/agent/governance/LVL1-profile-NVVUQ.md.
Read ``budget_lines`` first.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from statistics import NormalDist

from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE
from lpcstudy.report.coverage import (
    COVERAGE_SEEDS_TEXT,
    coverage_f,
    coverage_how,
)
from lpcstudy.report.interval_labels import (
    interval_label,
    role_level,
    row_level,
)

# Uncertainty budget.
# Each primary QoI has one table with nine rows: the eight rows of the
# ``uq-budget`` skill, and the interval procedure. Each size cell is a
# number, ``0 (...)``, or ``not estimated: <reason>``. A missing key never
# raises and never gives a blank cell, so no gap is silent. The row rules
# come from DEC-0024 (the uncertainty budget design, M1 to M9) in
# docs/agent/records/decisions.md.

# Round-off size, as a fraction of max(|lo|, |hi|) of the interval
# (dimensionless). It is the measured perturbation of the QoI statistics
# between two platforms, at most 6.0e-5 relative (DEV-0 against the v1
# pilot), rounded up.
ROUNDOFF_RELATIVE = 1e-4
# A numerical row is small against the sampling half-width if and only if
# its size is strictly below this fraction of the half-width
# (dimensionless). The words "at least 10 times smaller" of the
# ``uq-budget`` skill differ only at equality.
FLAG_FRACTION = 0.1
# Iterative-error cell when the results have no Levenberg-Marquardt summary.
LM_ABSENT = (
    "not estimated: no Levenberg–Marquardt summary (handling.cells[*].lm with "
    "estimates) in these results"
)
# Iterative-error cell when the results have a Levenberg-Marquardt summary.
# The placeholders are the iteration count and its double.
LM_PRESENT = (
    "not estimated: the residual bounds the error in the observation metric "
    "only (cond(JᵀJ) ≈ 1e7), so it does not convert to the QoI scale; needs a "
    "{steps} → {doubled} iteration refinement of the QoI; the residual "
    "diagnostics are in the report's 'Levenberg–Marquardt diagnostics' "
    "subsection (a diagnostic, not an estimate of this error)"
)
# Note under each budget table: the results are conditional on one
# realization of each system.
CONDITIONAL_SENTENCE = (
    "Conditional on one realization per system of the trajectory, the library "
    "noise and the trained networks. Between-realization variability is not "
    "estimated (v3 section 8, future work)."
)
# Note under the H3c table: the result is conditional on the fitted rules.
H3C_SENTENCE = (
    "Conditional on the fitted A4 and A5. Fit-stage variability is outside the "
    "interval and not estimated."
)
# Note under each budget table: the iterative error is not estimated.
ITERATIVE_SENTENCE = (
    "The iterative (Levenberg–Marquardt) error is not estimated, so the "
    "numerical error of this QoI is partly unverified (PRIME.3, NVVUQ.9; "
    "DEC-0024)."
)
# Note under each budget table: the development evidence of the
# Levenberg-Marquardt doubling study on DEV-0. The placeholders come from
# ``LM_PROJECTION``.
LM_DEVELOPMENT_NOTE = (
    "Development evidence on the iterative error, not a sealed result: the "
    "Levenberg–Marquardt doubling study on the development seed DEV-0 (15, 30 "
    "and 60 iterations; docs/study/lm_doubling_dev0_report_v3.md) finds the "
    "iterative change below 10% of the sampling half-width (class N) for 5 of "
    "the 18 parts of the five QoIs and three systems (this QoI: {own}), and "
    "does not show it below 10% for the other 13 (X, not negligible, 6; U, not "
    "certified, 7). A systematic iterative change does not shrink with n while "
    "the half-width does, so its size against the half-width grows from the "
    "pilot preset to the full preset by about √(n_full/n_pilot), ×{factor} for "
    "this QoI ({sizes} in the two presets). The projection is stated, not "
    "applied: a 30/60-iteration twin of the full-size run would remove it. The "
    "iterative row of this report stays not estimated."
)
# For each primary QoI: the projection factor sqrt(n_full / n_pilot), the
# sizes that it uses (pilot and full presets), and the count of the parts of
# the QoI in class N (iterative change below 10% of the half-width). All
# three are quoted as text and never computed here. The factors and sizes
# come from the full-size projection in
# ``docs/archive/records/work/WU-0005.6-lm-doubling.md``. The counts come from
# the table in section 3 of ``docs/study/lm_doubling_dev0_report_v3.md``.
LM_PROJECTION = {
    "H2a(i)": ("1.41", "500 → 1000 test states", "class N in 0 of 3 parts"),
    "H2a(ii)": ("1.41", "500 → 1000 test states", "class N in 3 of 6 parts"),
    "H2b(i)": ("1.83", "300 → 1000 sweep states", "class N in 0 of 3 parts"),
    "H2b(ii)": ("1.83", "300 → 1000 sweep states", "class N in 2 of 3 parts"),
    "H3c": ("1.41", "500 → 1000 test states", "class N in 0 of 3 parts"),
}
# Note under each budget table: a large numerical row is flagged, and the
# interval is not made wider.
WIDENING_SENTENCE = (
    "A numerical row at or above 10% of the sampling half-width is flagged, "
    "not widened: the rule of the uq-budget skill is to widen the interval or "
    "refine, and which of the two is the owner's choice; this report does not "
    "widen."
)

# The parts of the primary QoIs that have a budget table, in report order.
QOI_IDS = ("H2a(i)", "H2a(ii)", "H2b(i)", "H2b(ii)", "H3c")
# Heading of the budget table of each QoI part.
QOI_TITLES = {
    "H2a(i)": "H2a(i): median range of w* over the initial segments of the "
    "horizons 1, 2, 4 LT",
    "H2a(ii)": "H2a(ii): partial correlation of w* (indicator or logit) with "
    "Λ̃ given the seeds",
    "H2b(i)": "H2b(i): mean per-state rank correlation of w* with ρ",
    "H2b(ii)": "H2b(ii): mean paired change in w* from N_lib = 10³ to 10⁴ at ρ "
    "= 1%",
    "H3c": "H3c: MSE ratio, regimes (A5) over closed form (A4), at H_ref",
}
# Result key of each QoI part.
QOI_KEYS = {
    "H2a(i)": "H2a",
    "H2a(ii)": "H2a",
    "H2b(i)": "H2b",
    "H2b(ii)": "H2b",
    "H3c": "H3c",
}

# Name and type of each of the nine budget rows, in table order.
ROW_NAMES = (
    ("Oracle Monte Carlo (M draws per state)", "aleatory"),
    ("Sampling of test states", "aleatory"),
    ("Bootstrap Monte Carlo error", "numerical"),
    ("Discretization (RK4)", "numerical"),
    ("Iterative (Levenberg–Marquardt)", "numerical"),
    ("Round-off", "numerical"),
    ("Proxy error (deployable against oracle)", "estimator"),
    ("Model form: exact model, three systems, scalar observable", "epistemic"),
    (
        "Interval procedure (coverage of the block-5 percentile interval)",
        "statistical method",
    ),
)
# The "Included in the reported interval?" cell of each row. Row 0 depends
# on the QoI, and its cell is in ``ORACLE_INCLUDED``.
INCLUDED = (
    "",
    "yes",
    "no",
    "no",
    "no",
    "no",
    "reported separately",
    "no",
    "no",
)
# The first cell of the "Included" column, for each QoI, in the words of
# DEC-0024 addendum A1 (budget wording amendments). The variance from the M
# oracle draws is inside the intervals of H2a and H2b, but not inside the
# interval of H3c.
ORACLE_INCLUDED = {
    "H2a(i)": "variance: yes (states resampled with their M-draw w*; "
    "eligibility redone in each resample; asymptotic for a median); finite-M "
    "bias: no",
    "H2a(ii)": "variance: yes in every part (target, domain and seed controls "
    "resampled with the states; asymptotic); finite-M bias: no",
    "H2b(i)": "variance: yes (mean of per-state Spearman values, each from "
    "that state's own draws); finite-M bias: no",
    "H2b(ii)": "variance: yes (mean of per-state paired changes; same unit "
    "draws at both N_lib); finite-M clip-boundary bias: no",
    "H3c": "no: test-state M draws do not enter the QoI; fit-stage M-draw "
    "noise (A4 proxies; A5 tree, leaf weights, K) is conditioned on",
}
# Note under the H2a(ii) table about the w* = 1 part.
H2A_ONE_NOTE = (
    "Whether the w* = 1 part is added at all is decided once on the full "
    "sample and is not resampled."
)
# Heading of the budget section.
BUDGET_HEADING = "## Uncertainty budget (NVVUQ.15)"

# Start of each size cell without a number.
NOT_ESTIMATED = "not estimated: "
# Cell for a row whose interval has an infinite bound.
INTERVAL_UNBOUNDED = "not estimated: interval unbounded"


@dataclass(frozen=True)
class _Part:
    """Hold the stored interval of one part of a QoI in one system.

    Attributes
    ----------
    label : str
        Name of the part, or the empty string for a QoI with one part.
    ci : list or None
        Stored interval ``[lo, hi]``, in the units of the QoI.
    se : list or None
        Monte Carlo standard errors of the two endpoints, in the same units.
    n_failed : int or None
        Number of failed bootstrap resamples.
    n_states : int or None
        Number of states in the statistic.
    """

    label: str
    ci: list | None
    se: list | None
    n_failed: int | None
    n_states: int | None = None


def below_tenth(size: float | None, half_width: float | None) -> str:
    """Flag a numerical row: "yes" if ``size < 0.1 * half_width``.

    The comparison is strict. Otherwise the result is "no".

    Returns
    -------
    str
        "yes" or "no". "not estimated" if ``size`` is None. "not estimated:
        interval unbounded" if ``half_width`` is None or not finite.
    """
    if size is None:
        return "not estimated"
    if half_width is None or not math.isfinite(half_width):
        return INTERVAL_UNBOUNDED
    return "yes" if size < FLAG_FRACTION * half_width else "no"


def _num(value: float) -> str:
    """Format a number with three significant digits."""
    return f"{value:.3g}"


def _half_width(ci: list | None) -> float | None:
    """Return half the width of a stored interval, or None for no pair."""
    if not isinstance(ci, (list, tuple)) or len(ci) != 2 or None in ci:
        return None
    return (float(ci[1]) - float(ci[0])) / 2.0


def oracle_range_bound(v4_half_width: float, horizons: int = 3) -> float:
    """Return F1: the indicative bias of the H2a(i) median range.

    F1 is the bias of a state with a true range of zero, from a finite
    number ``M`` of oracle draws. The expected range of ``k`` independent
    ``N(0, s^2)`` values is ``2 s / sqrt(pi)`` for ``k = 2`` and
    ``3 s / sqrt(pi)`` for ``k = 3``. Here ``s = v4_half_width / z_0.975``
    is the standard deviation of the weight of a state at H_ref, because
    the V4 median half-width is a 95% half-width. The draw noise is taken as
    independent across the horizons.

    F1 is an indicative value, not a bound on the bias of the median range.
    If more than half of the eligible states have exact separation, the
    median of the noisy ranges is near an upper quantile of the noise-only
    range. That quantile is above its mean. A synthetic case reaches 1.38 F1
    (``docs/archive/notes/2026-10-14-math-wu0003.md``, section M5). See
    DEC-0024 addendum A3 (F1 is an indicative value) in
    docs/agent/records/decisions.md.

    Parameters
    ----------
    v4_half_width : float
        Median V4 half-width of ``w*`` at H_ref (dimensionless).
    horizons : int
        Number ``k`` of horizons in the range.

    Returns
    -------
    float
        F1 (dimensionless, the units of ``w*``).

    Raises
    ------
    ValueError
        If ``horizons`` is not 2 or 3. The expected range is tabulated only
        for those.
    """
    if horizons not in (2, 3):
        raise ValueError(
            "the expected range is tabulated for 2 or 3 horizons; got "
            f"{horizons}"
        )
    return (
        horizons
        / math.sqrt(math.pi)
        * v4_half_width
        / NormalDist().inv_cdf(0.975)
    )


def oracle_change_share(
    mean_abs_dev: float,
    used_draws: int,
    max_draws: int,
    n_states: int,
    level: float,
) -> float:
    """Return F2: the oracle-draw share of the H2b(ii) half-width.

    The share is a variance share, and F2 is an upper bound. V4 gives the
    mean absolute deviation ``a`` of the weight at ``M`` draws from the
    reference at the largest ``M``. For nested draws,
    ``Var(w_M - w_Mmax) = (1 - M/M_max) s^2``. A Gaussian has
    ``E|X| = sqrt(2/pi) sigma``. Thus
    ``s_mean = a / (sqrt(2/pi) sqrt(1 - M/M_max))``, and
    ``F2 = z_L sqrt(2) s_mean / sqrt(n)``. Here ``z_L`` is the normal
    quantile of the level. The formula assumes that the draw noise has zero
    correlation across the two library sizes. It also assumes that the V4
    standard deviation at 10^4 is equal to that at 10^3.

    ``a``, the level and F2 are dimensionless.

    Raises
    ------
    ValueError
        If ``used_draws >= max_draws`` (V4 has no larger reference) or
        ``n_states < 1``.
    """
    if used_draws >= max_draws or n_states < 1:
        raise ValueError(
            "F2 needs V4 at a larger M than the one used, and at least one "
            "state"
        )
    s_mean = mean_abs_dev / (
        math.sqrt(2.0 / math.pi) * math.sqrt(1.0 - used_draws / max_draws)
    )
    z_level = NormalDist().inv_cdf((1.0 + level) / 2.0)
    return z_level * math.sqrt(2.0) * s_mean / math.sqrt(n_states)


def mc_error_reason(
    ci: list | None, n_failed: int | None, n_resamples: int, level: float
) -> str:
    """Explain why ``intervals.endpoint_mc_error`` returned None.

    The function finds the reason from the interval and the counts. It tests
    the conditions of that helper in the same order:

    1. A bound is infinite by the failure rule.
    2. The binomial window is not inside (0, 1) at this number of
       resamples B (condition 3 of the helper).
    3. Failed resamples reach the window (condition 2 of the helper).
    """
    if ci is not None and any(not math.isfinite(float(bound)) for bound in ci):
        return "bound infinite (A3)"
    alpha = (1.0 - level) / 2.0
    spread = math.sqrt(alpha * (1.0 - alpha) / n_resamples)
    if alpha - spread <= 0.0 or (1.0 - alpha) + spread >= 1.0:
        return f"B = {n_resamples} too small for the binomial window"
    if n_failed:
        return (
            f"failed resamples (F = {n_failed}) within one binomial SE of the "
            "endpoint"
        )
    return "the endpoint error is undefined for these inputs"


def _parts_of(qoi: str, system: dict) -> list[_Part] | None:
    """Return the stored interval parts of a QoI, or None if they are absent.

    The input is the results of one system. A part is a piece of the
    criterion with its own interval.
    """
    result = system.get(QOI_KEYS[qoi])
    if not isinstance(result, dict):
        return None
    if qoi == "H2a(i)":
        return [
            _Part(
                "",
                result.get("range_ci"),
                result.get("ci_mc_se"),
                result.get("range_n_failed_resamples"),
                result.get("n_eligible_states"),
            )
        ]
    if qoi == "H2a(ii)":
        parts = result.get("part_ii")
        if not isinstance(parts, dict):
            return None
        return [
            _Part(
                name,
                p.get("ci"),
                p.get("ci_mc_se"),
                p.get("n_failed_resamples"),
                p.get("n_states"),
            )
            for name, p in parts.items()
        ]
    block = {
        "H2b(i)": result.get("noise"),
        "H2b(ii)": result.get("library_change"),
        "H3c": result,
    }[qoi]
    if not isinstance(block, dict):
        return None
    return [
        _Part(
            "",
            block.get("ci"),
            block.get("ci_mc_se"),
            block.get("n_failed_resamples"),
            block.get("n_states"),
        )
    ]


def _v4(system: dict) -> tuple[tuple[float, float, int, int] | None, str]:
    """Return the values of check V4 for the budget, or the reason for none.

    The values are the median half-width, the mean absolute deviation (NaN
    if absent), the ``M`` used and the largest ``M``. The result is
    ``(values, "")`` or ``(None, reason)``. The reasons are different for
    each case:

    * V4 is absent.
    * V4 has no ``used_M``.
    * V4 has no entry for the used ``M``, or the entry has no
      ``median_half_width``.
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
    return (
        float(entry["median_half_width"]),
        float(entry.get("mean_abs_dev_from_max", math.nan)),
        used,
        largest,
    ), ""


def _long_horizons(config: StudyConfig) -> int:
    """Return the number of horizons of at least 1 Lyapunov time (LT).

    H2a(i) takes its initial segments over these horizons.
    """
    return sum(1 for h in config.eval_horizons_lyapunov if h >= 1.0)


def _oracle_cell(
    qoi: str, part: _Part, system: dict, config: StudyConfig, level: float
) -> tuple[str, str]:
    """Return row 1 of the budget: the statement of the finite-M bias.

    The text includes F1 or F2 where a formula exists. Each "not computable"
    reason names its cause: V4 absent, V4 without ``used_M``, V4 without the
    entry of the used ``M``, no larger ``M``, a missing number of states, or
    a deviation that is not finite.
    """
    flag = "not estimated"
    if qoi == "H2a(i)":
        v4, why = _v4(system)
        k = _long_horizons(config)
        if v4 is None:
            bound = f"; F1 not computable: {why}"
        elif k not in (2, 3):
            bound = (
                "; F1 not computable: tabulated for 2 or 3 horizons, this "
                f"configuration has {k}"
            )
        else:
            bound = (
                f"; indicative F1 = {_num(oracle_range_bound(v4[0], k))} (bias "
                f"of a zero-range state, independent draw noise across {k} "
                "horizons; not a bound on the median; V4 at H_ref only)"
            )
        return (
            NOT_ESTIMATED + "finite-M bias upward (toward fail)" + bound,
            flag,
        )
    if qoi == "H2a(ii)":
        return (
            NOT_ESTIMATED
            + "per-state draw variance on the logit scale not stored; the "
            "classical part attenuates toward 0 (favors a pass; a fail is "
            "robust)",
            flag,
        )
    if qoi == "H2b(i)":
        return (
            NOT_ESTIMATED + "draw noise flips ranks across the "
            f"{len(config.noise_levels)} ρ cells and attenuates the mean "
            "toward 0 (against a pass; a fail is not certified against it); "
            "V4 exists only at ρ = 1%",
            flag,
        )
    if qoi == "H2b(ii)":
        v4, why = _v4(system)
        if v4 is None:
            reason = f"share not computable: {why}"
        elif not part.n_states or part.n_states < 1:
            reason = (
                "share not computable: the number of states of the change is "
                "missing"
            )
        elif not math.isfinite(v4[1]):
            reason = (
                "share not computable: V4's mean_abs_dev_from_max is missing "
                "or not finite"
            )
        elif v4[2] >= v4[3]:
            reason = (
                "share not computable: V4 has no larger M than the one used "
                f"(M = {v4[2]})"
            )
        else:
            share = oracle_change_share(
                v4[1], v4[2], v4[3], part.n_states, level
            )
            reason = f"share ≈ F2 = {_num(share)}"
        return (
            NOT_ESTIMATED
            + "finite-M clip-boundary bias (≤ 0.40 s per state near a clip "
            "bound, partly canceling in the pair); variance inside the "
            "interval, " + reason,
            flag,
        )
    return (
        NOT_ESTIMATED
        + "M-draw noise enters only through the fitted A4 and A5 inputs "
        "(the interval is conditional on them)",
        flag,
    )


def _bootstrap_cell(
    part: _Part, half_width: float | None, config: StudyConfig, level: float
) -> tuple[str, str]:
    """Return row 3: the larger Monte Carlo error of the two endpoints.

    If the error is None, the cell gives the reason.
    """
    if part.ci is None:
        return NOT_ESTIMATED + "no interval in these results", "not estimated"
    if part.se is None:
        return (
            NOT_ESTIMATED
            + "no ci_mc_se in these results (written before WU-0008.2a)",
            "not estimated",
        )
    if len(part.se) != 2 or None in part.se:
        return (
            NOT_ESTIMATED
            + mc_error_reason(
                part.ci, part.n_failed, config.bootstrap_resamples, level
            ),
            "not estimated",
        )
    size = max(float(part.se[0]), float(part.se[1]))
    text = f"{_num(size)} (lower {_num(part.se[0])}, upper {_num(part.se[1])})"
    if size == 0.0:
        text = "0 (tie at the endpoint)"
    return text, below_tenth(size, half_width)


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


def _lm_cell(system: dict, config: StudyConfig) -> tuple[str, str]:
    """Return row 5: the iterative error, which is always "not estimated".

    The text tells why. If the summary is present, the text points to the
    diagnostics subsection of the report. No number of the summary is
    printed as an estimate.
    """
    if not lm_summary_present(system):
        return LM_ABSENT, "not estimated"
    steps = config.estimator_refine_steps
    return LM_PRESENT.format(steps=steps, doubled=2 * steps), "not estimated"


def _proxy_cell(qoi: str, system: dict) -> tuple[str, str]:
    """Return row 7: the proxy error.

    The error is 0 by construction for the quantities that use oracle
    values. For H3c, the row reports the fidelity of the deployable rules.
    """
    if qoi != "H3c":
        return (
            "0: by construction (oracle w*, oracle seeds, oracle Λ̃; no "
            "deployable proxy enters)",
            "—",
        )
    recovery = system.get("oracle_recovery")
    rows = (
        system.get("H1d", {}).get("rows")
        if isinstance(system.get("H1d"), dict)
        else None
    )

    def share(key: str, reference: str) -> str:
        """Return the text of one recovered gain share, in percent."""
        if not isinstance(recovery, dict) or key not in recovery:
            return f"not available (no {key} in these results)"
        value = recovery[key]
        if value is None or not math.isfinite(float(value)):
            # The denominator is not positive.
            return f"not computable (A2 ≤ {reference})"
        return f"{_num(100 * float(value))}% of {reference}"

    def rho(name: str) -> str:
        """Return the H1d Spearman correlation of one proxy, as text."""
        value = (
            rows.get(name, {}).get("spearman")
            if isinstance(rows, dict)
            else None
        )
        return "n/a" if value is None else _num(float(value))

    return (
        NOT_ESTIMATED
        + "the QoI compares two deployable rules, so proxy error is not an "
        "error of this QoI; reported separately: A4 recovers "
        f"{share('A4_vs_A4o', 'A4o')} gain over A2, A5 recovers "
        f"{share('A5_vs_Astar', 'A*')} gain; H1d Spearman, proxy against "
        f"oracle: analog seed {rho('analog_seed')}, estimation seed "
        f"{rho('estimation_seed')}, growth {rho('growth')} (N̂ {rho('nhat')}, "
        "reported only)",
        "—",
    )


def _coverage_cell(
    qoi: str, part: _Part, half_width: float | None, level: float
) -> tuple[str, str]:
    """Return row 9: the shortfall of the interval procedure, with its flag.

    The size is in the units of the QoI.
    """
    f_max = coverage_f(qoi, part.label, level)
    if f_max is None:
        return (
            NOT_ESTIMATED
            + "no WU-0006 case has a binary target (C7's zero column is "
            "constant)",
            "not estimated",
        )
    if half_width is None or not math.isfinite(half_width):
        return INTERVAL_UNBOUNDED, "not estimated"
    if f_max <= 0.0:
        return "0 (coverage ≥ nominal)", "yes"
    size = f_max * half_width
    return _num(size), below_tenth(size, half_width)


def _cells(
    qoi: str,
    row: int,
    part: _Part,
    system: dict,
    config: StudyConfig,
    level: float,
) -> tuple[str, str]:
    """Return the size text and flag of one row for one part and system."""
    half_width = _half_width(part.ci)
    finite = half_width is not None and math.isfinite(half_width)
    if row == 0:
        return _oracle_cell(qoi, part, system, config, level)
    if row == 1:
        if half_width is None:
            return NOT_ESTIMATED + "no interval in these results", "—"
        if not finite:
            return (
                NOT_ESTIMATED
                + "interval unbounded (failed resamples at the A3 threshold)",
                "—",
            )
        return _num(half_width), "—"
    if row == 2:
        return _bootstrap_cell(part, half_width, config, level)
    if row == 3:
        v6 = system.get("validation", {}).get("integrator_max_dev_sigma")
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
    if row == 4:
        return _lm_cell(system, config)
    if row == 5:
        if half_width is None:
            return (
                NOT_ESTIMATED + "no interval in these results",
                "not estimated",
            )
        if not finite:
            return INTERVAL_UNBOUNDED, "not estimated"
        size = ROUNDOFF_RELATIVE * max(
            abs(float(part.ci[0])), abs(float(part.ci[1]))
        )
        return _num(size), below_tenth(size, half_width)
    if row == 6:
        return _proxy_cell(qoi, system)
    if row == 7:
        return (
            NOT_ESTIMATED
            + "v3 section 8 (exact model, three systems, scalar observable)",
            "—",
        )
    return _coverage_cell(qoi, part, half_width, level)


def _how(qoi: str, row: int, config: StudyConfig, level: float) -> str:
    """Return the "How estimated" text of one row of the budget table."""
    resamples = config.bootstrap_resamples
    return (
        "V4 convergence check (core cell, ρ = 1%, N_lib = 10⁴, H_ref only); "
        "the finite-M bias is stated, not sized; F1 and F2 are indicative "
        "formulas (WU-0008 M3); whether the M-draw variance is inside the "
        "interval is in the 'Included in the reported interval?' column",
        "moving-block bootstrap percentile interval (label below); size = "
        "half-width (hi − lo)/2",
        "binomial error of the percentile index, converted to the statistic's "
        "scale: SE = (Q(q + d) − Q(q − d))/2, d = √(q(1 − q)/B), B = "
        f"{resamples} (statistics.endpoint_mc_error); the larger endpoint is "
        "compared",
        "step halving (V6); the QoI is defined on the discrete map (LPC.NV.1)",
        "WU-0005.4 residual and iteration summary: does not convert to the QoI "
        "scale (M4)",
        f"empirical cross-platform perturbation, {ROUNDOFF_RELATIVE:g} × "
        "max(|lo|, |hi|) (DEVELOPMENT (DEV-0) against the v1 pilot, M5); "
        "excludes a discrete flip (one state's share in a median or a K "
        "choice)",
        (
            "not applicable to the oracle-defined QoI: no deployable proxy "
            "enters"
            if qoi != "H3c"
            else "A4 against A4o and A5 against A*, and the H1d proxy-oracle "
            "correlations (M8)"
        ),
        "not estimated; stated as a limitation (v3 section 8)",
        coverage_how(qoi, level),
    )[row]


def seed_text(results: dict) -> str:
    """Return the kind and ID of the seed that produced the results.

    The seed ID comes from the provenance block. An ID that starts with
    ``DEV-`` gives ``DEVELOPMENT (DEV-n)``. Each other ID gives
    ``CONFIRMATORY (<id>)``. Without a seed ID, the text says that the seed
    is not recorded.
    """
    block = results.get("provenance")
    seed_id = block.get("seed_id") if isinstance(block, dict) else None
    if not isinstance(seed_id, str):
        return "seed not recorded (no provenance block)"
    kind = "DEVELOPMENT" if seed_id.startswith("DEV-") else "CONFIRMATORY"
    return f"{kind} ({seed_id})"


def _join_parts(items: list[tuple[str, str]]) -> str:
    """Return one cell from the texts of the parts.

    If there is more than one part, each text has the label of its part.
    """
    if len(items) == 1 and not items[0][0]:
        return items[0][1]
    return "; ".join(f"{label or 'all'}: {text}" for label, text in items)


def _table(
    qoi: str,
    results: dict,
    systems: list[str],
    config: StudyConfig,
    level: float,
    label: str,
) -> list[str]:
    """Return the budget table of one QoI part, with the notes under it."""
    lines = [
        f"### {QOI_TITLES[qoi]}",
        "",
        "| Source | Type | How estimated | "
        + " | ".join(f"Size: {s}" for s in systems)
        + " | Included in the reported interval? | "
        "Below 10% of the sampling half-width? |",
        "|" + "---|" * (3 + len(systems) + 2),
    ]
    for row, (name, kind) in enumerate(ROW_NAMES):
        sizes, flags = [], []
        for system_name in systems:
            system = results["systems"][system_name]
            parts = _parts_of(qoi, system)
            if parts is None:
                text = (
                    NOT_ESTIMATED
                    + f"no {QOI_KEYS[qoi]} result in these results"
                )
                sizes.append(text)
                flags.append("not estimated")
                continue
            pairs = [
                (part.label, *_cells(qoi, row, part, system, config, level))
                for part in parts
            ]
            sizes.append(
                _join_parts([(label, text) for label, text, _ in pairs])
            )
            flags.append(
                _join_parts([(label, flag) for label, _, flag in pairs])
            )
        flag_cell = (
            flags[0]
            if len(set(flags)) == 1
            else "; ".join(f"{s}: {flag}" for s, flag in zip(systems, flags))
        )
        cells = [name, kind, _how(qoi, row, config, level).replace("|", "\\|")]
        cells += [text.replace("|", "\\|") for text in sizes]
        cells += [
            ORACLE_INCLUDED[qoi] if row == 0 else INCLUDED[row],
            flag_cell,
        ]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        f"Interval label — {label}",
        "",
        f"Seed: {seed_text(results)}; the interval-procedure row: "
        f"{COVERAGE_SEEDS_TEXT}.",
        "",
        WIDENING_SENTENCE,
        "",
        CONDITIONAL_SENTENCE,
        "",
    ]
    if qoi == "H2a(ii)":
        lines += [H2A_ONE_NOTE, ""]
    if qoi == "H3c":
        lines += [H3C_SENTENCE, ""]
    factor, sizes, own = LM_PROJECTION[qoi]
    lines += [
        ITERATIVE_SENTENCE,
        "",
        LM_DEVELOPMENT_NOTE.format(factor=factor, sizes=sizes, own=own),
    ]
    return lines


def budget_lines(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the ``## Uncertainty budget`` section.

    Each primary QoI part has one table with nine rows. Each size cell is a
    number, ``0 (...)`` or ``not estimated: <reason>``. Old results without
    ``ci_mc_se`` or the LM summary, or without the QoI of a system, do not
    cause an exception. Under each table are the interval label, the seed
    line, the 10% rule, the conditional sentences (for H3c also on the fitted
    rules A4 and A5) and the iterative-error statements.

    Parameters
    ----------
    results : dict
        Study results (``systems``, ``provenance``).
    systems : list[str]
        Systems in report order.
    config : StudyConfig
        Source of the bootstrap, iteration, horizon and noise settings.

    Returns the Markdown lines.
    """

    lines = [
        BUDGET_HEADING,
        "",
        "One table per primary quantity of interest (H2a, H2b and H3c; the "
        "secondaries have no table yet). Each size is in the units of the QoI. "
        "Sampling is the half-width of the reported interval; the numerical "
        "rows are flagged against it.",
    ]
    for key in ("H2a", "H2b", "H3c"):
        row = next(r for r in HYPOTHESIS_TABLE if r.key == key)
        present = [s for s in systems if key in results["systems"][s]]
        level = row_level(row, results, present) if present else role_level(row)
        label = interval_label(row, level, config)
        for qoi in (q for q in QOI_IDS if QOI_KEYS[q] == key):
            lines += ["", *_table(qoi, results, systems, config, level, label)]
    return lines
