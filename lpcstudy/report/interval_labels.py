"""State the level and the method of each interval in a report."""

from __future__ import annotations

from lpcstudy.config import StudyConfig
from lpcstudy.hypotheses.identifiers import HYPOTHESIS_TABLE, Hypothesis

# Level of the primary intervals H2a, H2b, H3c (v3 section 7: Bonferroni over
# the three). A literal copy of ``criteria.PRIMARY_LEVEL`` (this module does
# not import ``criteria``); a test pins the equality.
PRIMARY_LEVEL = 1.0 - 0.05 / 3.0
# Level of every other interval (v3, section 7) (dimensionless).
SECONDARY_LEVEL = 0.95
# Table keys of the three primary hypotheses.
PRIMARY_KEYS = ("H2a", "H2b", "H3c")
# A stored level is equal to the level of the role if they differ by less
# than this. Both come from the same float expression, so the difference is
# 0 in practice (dimensionless).
LEVEL_TOLERANCE = 1e-12
# Number of bootstrap resamples of check V4. *V4* is the convergence check
# of the oracle weight in the number of oracle draws. The value is a literal
# of ``validation/convergence.py`` (``(200, m_draws)``). A test reads that
# source to make sure that the two are equal.
V4_RESAMPLES = 200

# Location of the stored level of each decision interval, by table key. Each
# path is a tuple of keys into the result. ``*`` stands for every key of the
# dict at that point (for H2e: each noise level). The other results store no
# level. Their label then uses the level of the role of the row.
STORED_LEVEL_PATHS: dict[str, tuple[tuple[str, ...], ...]] = {
    "H1a": (("level",),),
    "H1d": (("level",),),
    "H2b": (("library_change", "level"),),
    "H2e": (("by_noise", "*", "level"),),
    "H3b": (("weight_lambda", "level"), ("D", "level")),
    "H3c": (("level",),),
}


def role_level(row: Hypothesis) -> float:
    """Return the confidence level of the intervals of a row, from its role.

    The three primary hypotheses (H2a, H2b and H3c) have the level
    ``1 - 0.05/3``. Every other row has 95% (v3, section 7).
    """
    return PRIMARY_LEVEL if row.key in PRIMARY_KEYS else SECONDARY_LEVEL


def level_text(level: float) -> str:
    """Return the report text of a confidence level.

    The primary level prints as ``1 − 0.05/3 (98.33%)``. Each other level
    prints as a plain percentage, such as ``95%``.
    """
    if abs(level - PRIMARY_LEVEL) < LEVEL_TOLERANCE:
        return f"1 − 0.05/3 ({100 * level:.2f}%)"
    return f"{100 * level:g}%"


def stored_levels(row: Hypothesis, result: dict) -> list[float]:
    """Return the levels that a result stored for the intervals of one row.

    ``STORED_LEVEL_PATHS`` gives the paths of keys into ``result``. A ``*``
    matches every key at that point. The list is empty if the result stores
    no level.
    """
    found = []
    for path in STORED_LEVEL_PATHS.get(row.key, ()):
        nodes = [result]
        for part in path:
            nodes = [
                child
                for node in nodes
                if isinstance(node, dict)
                for name, child in node.items()
                if part in ("*", name)
            ]
        found += [float(node) for node in nodes if node is not None]
    return found


def row_level(row: Hypothesis, results: dict, systems: list[str]) -> float:
    """Return the level to print in the label of a row.

    The result is the level of the role of the row. Each level that the
    results store must be equal to it.

    Raises
    ------
    ValueError
        If a system stores a level that differs from the level of the role.
        That is a defect of the analysis, and the label does not hide it.
    """
    nominal = role_level(row)
    for system in systems:
        for found in stored_levels(row, results["systems"][system][row.key]):
            if abs(found - nominal) >= LEVEL_TOLERANCE:
                raise ValueError(
                    f"result {row.key} of system {system} stores level "
                    f"{found!r} but its role ({row.role}) has level "
                    f"{nominal!r}: a defect, not relabeled"
                )
    return nominal


def _dependence(config: StudyConfig, what: str = "test states") -> str:
    """Return the label text about serial dependence in the block bootstrap.

    ``what`` names the resampled units: test states or construction states.
    """
    return (
        f"resampled in blocks of {config.bootstrap_block} consecutive {what} "
        "in time order (Künsch 1989), so dependence is kept within a block "
        "and none is assumed beyond it"
    )


def iterative_label(config: StudyConfig) -> str:
    """Return the statement that the iterative error of PLP is unverified.

    PLP fits its start state with a fixed number of Levenberg-Marquardt
    iterations. The number comes from ``config.estimator_refine_steps``. Thus
    the label stays true for a study with a different number of iterations.
    """
    return (
        f"iterative error: the fixed {config.estimator_refine_steps}-iteration "
        "Levenberg–Marquardt error of the PLP estimator is not estimated and "
        "is unverified (DEC-0024)"
    )


# Coverage statement of the H3b label: the coverage simulation has no case
# for H3b.
H3B_COVERAGE = (
    "coverage not measured: the interval conditions on the fitted proxies and "
    "is not guaranteed to cover, because the split variable can switch between "
    "resamples (the bootstrap of a non-smooth functional; the WU-0006 coverage "
    "study has no H3b case)"
)


# Labels of the two rows with no bootstrap interval, by result key.
FIXED_LABELS = {
    "gain_bound": (
        "procedure: none, a fraction of states within the P1 bound is "
        "reported with no interval; level: not applicable; dependence: not "
        "applicable; multiplicity: none (reported with no pass/fail bar)"
    ),
    "H3a": (
        "procedure: Holm-adjusted log-rank tests between consecutive "
        "regimes, p-values with no interval; level: each adjusted p must "
        "be below 0.01; dependence: the log-rank test treats states as "
        "independent, serial dependence between neighboring states is not "
        "modeled; multiplicity: Holm over the consecutive comparisons "
        "within a system, intersection–union across systems"
    ),
}


def _procedure(row: Hypothesis, config: StudyConfig) -> str:
    """Return the label text about the bootstrap procedure of a row."""
    block, resamples = config.bootstrap_block, config.bootstrap_resamples
    if row.key == "H3b":
        return (
            "moving-block bootstrap percentile interval over construction "
            f"states, blocks of {block} consecutive states in time order, B = "
            f"{resamples}"
        )
    states, redone = "test states", ""
    if row.key == "H2a":
        # H2a resamples all states and evaluates the domains again in each
        # resample. See DEC-0008 A4 (definitions) in
        # docs/agent/records/decisions.md.
        states = "test states (all of them, not only the eligible ones)"
        redone = (
            ", with the eligibility of part (i) and the domain of part "
            "(ii) re-evaluated inside each resample (DEC-0008 A4)"
        )
    return (
        f"moving-block bootstrap percentile interval, blocks of {block} "
        f"consecutive {states} in time order, B = {resamples}{redone}"
    )


def _multiplicity(row: Hypothesis) -> str:
    """Return the label text about the correction for several tests."""
    if row.key in PRIMARY_KEYS:
        return (
            "Bonferroni over the three primaries (H2a, H2b, H3c), "
            "intersection–union across systems, every part of the criterion "
            "must pass"
        )
    if row.role == "estimate":
        return (
            "none (an estimate, read by the table of v3 section 7, not decided)"
        )
    return (
        "none (secondary, unadjusted), intersection–union across systems, "
        "every part of the criterion must pass"
    )


def interval_label(row: Hypothesis, level: float, config: StudyConfig) -> str:
    """Return the interval label of one row.

    ``level`` is the level of the interval (dimensionless). The block
    length and the number of resamples come from ``config``. H3a (adjusted
    p-values) and the gain bound (no interval) have fixed labels.

    Returns
    -------
    str
        ``procedure: ...; level: ...; dependence: ...; multiplicity: ...``,
        then a statement of what is not verified, for H3b and a primary.
    """
    if row.key in FIXED_LABELS:
        return FIXED_LABELS[row.key]
    units = "construction states" if row.key == "H3b" else "test states"
    parts = [
        f"procedure: {_procedure(row, config)}",
        f"level: {level_text(level)}",
        f"dependence: {_dependence(config, units)}",
        f"multiplicity: {_multiplicity(row)}",
    ]
    if row.key == "H3b":
        parts.append(H3B_COVERAGE)
    elif row.key in PRIMARY_KEYS:
        parts.append(iterative_label(config))
    return "; ".join(parts)


def interval_label_lines(
    results: dict, systems: list[str], config: StudyConfig
) -> list[str]:
    """Return the label lines that follow the verdict table.

    Each row with a verdict gets one line. A row without a verdict gets no
    line. Each line starts with the row ID and ends its paragraph. The block
    starts with a blank line, so that it comes after the table.
    """
    lines = [
        "",
        "Interval labels, one per row (procedure, level, dependence and "
        "multiplicity; NVVUQ.16):",
        "",
    ]
    for row in HYPOTHESIS_TABLE:
        if row.key not in results["verdicts"]:
            continue
        label = interval_label(row, row_level(row, results, systems), config)
        # The ID of the gain bound is "(reported)", so it gets no role text.
        role = "" if row.v3_id == f"({row.role})" else f" ({row.role})"
        lines.append(f"- {row.v3_id}{role} — {label}")
    return lines


def v4_label_line(config: StudyConfig) -> str:
    """Return the label of the V4 row of the validation table.

    V4 checks that the study used enough oracle draws ``M``. Its half-width
    comes from an ordinary bootstrap over the ``M`` noise draws of each state
    (see ``validation/convergence.py``). It is not the block bootstrap of the
    verdicts, because the draws are independent by construction.
    """

    return (
        "V4 half-width — procedure: ordinary percentile bootstrap over the M "
        f"= {config.n_oracle_draws} noise draws of each state, {V4_RESAMPLES} "
        "resamples (not the moving-block bootstrap of the verdicts), "
        "half-width of the 2.5% to 97.5% range, median over states; level: "
        "95%; dependence: the noise draws are independent by construction, so "
        "no blocking; multiplicity: none (a validation check with bar 0.05)."
    )
