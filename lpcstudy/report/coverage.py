"""Hold the simulated coverage of the bootstrap intervals."""

from __future__ import annotations

from dataclasses import dataclass
from statistics import NormalDist

# Seeds of the coverage simulation: the reference rates and the run-2 counts.
COVERAGE_SEEDS_TEXT = (
    "reference rates from scratch seed 20261011 (m2_coverage.py), run-2 counts "
    'from seed 6006 (make_rng(6006, "wu0006", ...)); neither is a '
    "registered seed"
)
# The texts of ORACLE_INCLUDED and WIDENING_SENTENCE, and the R_ref values
# of COVERAGE_WU0006, are those of DEC-0024 addendum A1 (budget wording
# amendments) in docs/agent/records/decisions.md. DEF0020_TEXT is the text of
# the interval-procedure row from DEC-0024 addendum A2 (row 9 under Option C)
# in the same file. Under Option C, the slow coverage tests report their
# bounds and do not assert them.
DEF0020_TEXT = (
    "DEF-0020: Option C in force (owner-ratified 2026-10-12, DEC-0026; "
    "ASSERT_ROADMAP_BOUNDS = False): the WU-0006 ROADMAP-bound coverage rows "
    "are recorded characterization rows (outcome reported, not asserted) and "
    "the consistency ranges are the defect test; no bound, level or R is "
    "changed. Whether the study widens its intervals or uses another procedure "
    "(longer block, studentized, BCa) is a separate, undecided design question "
    "for the owner and the applied-mathematician"
)


@dataclass(frozen=True)
class CoverageCase:
    """Hold one case of the coverage simulation at the level 1 - 0.05/3.

    Attributes
    ----------
    rate : float
        Reference coverage of the block-5 percentile interval, from an
        independent implementation with scratch seed 20261011
        (dimensionless). The cases here have 2*10^4 to 4*10^4 replications
        and a standard error below 0.0013.
    rate_se : float
        Monte Carlo standard error of ``rate`` (dimensionless).
    r_ref : int
        Replications of the reference run, copied by hand from the math
        note and its scripts. C1, C4 and C8 have 40000. C3, C7 and C4h have
        20000. The pooled 60000 of C7 is for its verdict counts only.
    count : int
        Run-2 coverage count out of 1000: the production check.
    n_states : int
        Number of states of the synthetic series.
    design : str
        What the case simulates.
    """

    rate: float
    rate_se: float
    r_ref: int
    count: int
    n_states: int
    design: str


# Sources of the coverage constants: the run-2 log and the math notes.
COVERAGE_PROVENANCE = (
    "WU-0006 run 2, log `runs/tests/slow-20261011T165447Z.log`, Log table at "
    "b73bbed; reference rates (scratch seed 20261011, m2_coverage.py) from "
    "docs/agent/notes/2026-10-11-math-wu0006.md and, for C4h, "
    "docs/agent/notes/2026-10-11-math-wu0008-scripts/m7b.log, which only "
    "transcribes them"
)
# Coverage at the level 1 - 0.05/3, by (case, phi). Here phi is the AR(1)
# coefficient of the synthetic latent series (dimensionless). The size is the
# reference rate with its standard error. The run-2 count is beside it. The
# values are constants with their sources. Tests read the log table of the
# coverage simulation and the math note as the independent reference.
COVERAGE_WU0006: dict[tuple[str, float], CoverageCase] = {
    ("C1", 0.0): CoverageCase(
        0.9800, 0.0007, 40000, 983, 500, "mean, Gaussian AR(1)"
    ),
    ("C1", 0.3): CoverageCase(
        0.9695, 0.0009, 40000, 969, 500, "mean, Gaussian AR(1)"
    ),
    ("C3", 0.0): CoverageCase(
        0.9807, 0.0010, 20000, 984, 500, "median, Gaussian AR(1)"
    ),
    ("C3", 0.3): CoverageCase(
        0.9732, 0.0011, 20000, 973, 500, "median, Gaussian AR(1)"
    ),
    ("C4", 0.0): CoverageCase(
        0.9772,
        0.0007,
        40000,
        971,
        500,
        "ratio of means, log-normal pair, sigma 1",
    ),
    ("C4", 0.3): CoverageCase(
        0.9715,
        0.0008,
        40000,
        961,
        500,
        "ratio of means, log-normal pair, sigma 1",
    ),
    ("C7", 0.0): CoverageCase(
        0.9794, 0.0010, 20000, 972, 500, "partial correlation, interior part"
    ),
    ("C7", 0.3): CoverageCase(
        0.9762, 0.0011, 20000, 977, 500, "partial correlation, interior part"
    ),
    ("C8", 0.0): CoverageCase(
        0.9806, 0.0007, 40000, 987, 300, "paired mean, Gaussian AR(1)"
    ),
    ("C8", 0.3): CoverageCase(
        0.9682, 0.0009, 40000, 972, 300, "paired mean, Gaussian AR(1)"
    ),
    ("C4h1.5", 0.0): CoverageCase(
        0.9744, 0.0011, 20000, 965, 500, "ratio of means, log-normal, sigma 1.5"
    ),
    ("C4h2", 0.0): CoverageCase(
        0.9669, 0.0013, 20000, 984, 500, "ratio of means, log-normal, sigma 2"
    ),
}
# Cases of the coverage simulation for each QoI and interval part. C3 is a
# proxy for H2a(i). The zero part and the w* = 1 part of H2a(ii) have no
# case. H2b(i) uses C8: one per-state series at the sweep size. The C1
# constants stay as data, because the budget design permits a mention of C1
# beside H2b(i). The cell does not print them.
QOI_COVERAGE: dict[str, dict[str, tuple[tuple[str, float], ...]]] = {
    "H2a(i)": {"": (("C3", 0.0), ("C3", 0.3))},
    "H2a(ii)": {"interior": (("C7", 0.0), ("C7", 0.3))},
    "H2b(i)": {"": (("C8", 0.0), ("C8", 0.3))},
    "H2b(ii)": {"": (("C8", 0.0), ("C8", 0.3))},
    "H3c": {"": (("C4", 0.0), ("C4", 0.3), ("C4h1.5", 0.0), ("C4h2", 0.0))},
}


def coverage_shortfall(
    rate: float, rate_se: float, level: float
) -> tuple[float, float]:
    """Return the half-width shortfall ``f = z_nom / z_obs - 1``.

    The interval covers the true value at the measured ``rate``, not at the
    nominal ``level``. Suppose that the interval acts as
    ``est +- k z_nom SE``. Then ``rate = 2 Phi(k z_nom) - 1`` and
    ``k = z_obs / z_nom``, with ``z_obs = Phi^-1((1 + rate)/2)``. The
    half-width for the nominal coverage is the reported one divided by
    ``k``. Thus ``f`` is the shortfall as a fraction of the reported
    half-width. It is negative if the coverage is above nominal. By the
    delta method, the Monte Carlo standard error of ``f`` is
    ``z_nom / z_obs^2 * rate_se / (2 phi(z_obs))``.

    Returns
    -------
    tuple[float, float]
        ``f`` and its standard error (dimensionless).
    """
    normal = NormalDist()
    z_nom = normal.inv_cdf((1.0 + level) / 2.0)
    z_obs = normal.inv_cdf((1.0 + rate) / 2.0)
    shortfall = z_nom / z_obs - 1.0
    return shortfall, z_nom / z_obs**2 * rate_se / (2.0 * normal.pdf(z_obs))


def coverage_f(qoi: str, label: str, level: float) -> float | None:
    """Return the largest shortfall over the coverage cases of a QoI part.

    The result is None if the part has no case.
    """
    cases = QOI_COVERAGE[qoi].get(label)
    if cases is None:
        return None
    return max(
        coverage_shortfall(
            COVERAGE_WU0006[c].rate, COVERAGE_WU0006[c].rate_se, level
        )[0]
        for c in cases
    )


def coverage_how(qoi: str, level: float) -> str:
    """Return the "How estimated" text of the interval-procedure row.

    The text lists the cases, their coverage rates and their shortfalls.
    """
    pieces = []
    for label, cases in QOI_COVERAGE[qoi].items():
        for case in cases:
            c = COVERAGE_WU0006[case]
            f, f_se = coverage_shortfall(c.rate, c.rate_se, level)
            name = case[0] + (f" φ = {case[1]:g}")
            pieces.append(
                f"{(label + ': ') if label else ''}{name} (n = {c.n_states}, "
                f"{c.design}): reference coverage {c.rate:.4f} (SE "
                f"{c.rate_se:.4f}, R_ref {c.r_ref}), shortfall {f:+.3f} ± "
                f"{f_se:.3f} of the half-width, run 2: {c.count}/1000"
            )
    tail = (
        "; zero and w* = 1 parts: no WU-0006 case has a binary target"
        if qoi == "H2a(ii)"
        else ""
    )
    return (
        "shortfall f = z_nom/z_obs − 1 of the reference coverage (WU-0006, the "
        "block-5 percentile interval at level 1 − 0.05/3); "
        + "; ".join(pieces)
        + tail
        + "; "
        f"{COVERAGE_SEEDS_TEXT}; the study's residual lag-1 is unmeasured "
        f"(DEC-0018 O4); {DEF0020_TEXT}; source: {COVERAGE_PROVENANCE}"
    )
