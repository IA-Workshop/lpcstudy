#!/usr/bin/env python3
"""Print the rehearsal diagnostics D1 to D6 of a finished development run.

Before the final run, the study chooses a bootstrap block length and a
number M of Monte Carlo noise draws. The study design is
docs/study/proposal_and_methods_v3.md (v3). This tool gives the numbers
behind the two choices. It reads a finished *rehearsal* run: a
``results.json`` and the per-state arrays that the run saved (the *dump*).
It prints six diagnostics, D1 to D6, and the Levenberg-Marquardt (LM) fit
readings of report section C4. The tool is for development only. Its
numbers come from one realization, it never reads the sealed seed, and it
is not a hypothesis test. The owner reviews it before the freeze, because
it supports the block-length and M decisions.

The tool only reads run directories, and the package does not import it.
``tools/rehearsal_common.py`` holds the report, dump reader and seed-id
code that this tool shares with ``tools/rehearsal_report.py``. The tests
are in ``tests/unit/test_tools_rehearsal_diagnostics.py``. Usage::

    .venv/bin/python -I tools/rehearsal_diagnostics.py RUN [--states DIR]
        [--systems S ...] [--json OUT] [--seed N] [--resamples B]
        [--permutations P]

``RUN`` is a ``results.json`` or the directory that holds it. The dump of
each system is ``<dir>/states/<system>.npz``, schema ``lpcstudy.states/1``
(the module docstring of ``lpcstudy/dump.py`` gives the schema).
``--states`` sets a different folder. The tool refuses the run (exit 2)
unless every recorded seed id is present, all agree, and each is a
development seed ``DEV-n``. The recorded seed ids are ``config.seed_id``,
``provenance.seed_id``, ``provenance.seed_kind == "development"`` and the
``meta/seed_id`` of each dump.

The definitions come from the rehearsal plan,
docs/agent/records/work/WU-0003-dev-rehearsal.md, and from sections M3 to
M6 of the mathematics note, docs/agent/notes/2026-10-14-math-wu0003.md.
The *influence series* of a criterion has one number per test state, in
time order: the first-order change of the statistic from that state.
*CP* is the analog forecaster (context parroting). It copies the future
of the nearest past delay vector. *PLP* is the physics-based forecaster
(latent-state propagation). It estimates the hidden state, then integrates
the known equations. ``e_C`` and ``e_P`` are their forecast errors against
the noise-free truth. The *best weight* on CP, ``w*``, is ``clip(u, 0, 1)``,
with ``u`` the unclipped minimizer. It minimizes the mean squared error of
``w e_C + (1 - w) e_P`` over the noise draws (Theorem P1, v3).

* **D1.** The influence series of each criterion, its autocorrelation
  function (acf) at lags 1 to 10, and the interval coverage that the acf
  implies. The acf says how much neighboring states in time resemble each
  other.
* **D2.** The exact moving-block variance ``V*(b)`` of each series for
  block lengths 5, 10 and 20, the ratio rule on these variances (printed
  as "A5 rule"), the factor beta5 from the acf, and a pooled permutation
  test. By owner ruling, only the pooled permutation reading decides if
  "block length 5 is a design question". See DEC-0030 item 8 (block-length
  rulings) in docs/agent/records/decisions.md. A *block-sensitive* label,
  for the report only, shows the primary verdicts that change if each
  interval is widened for a longer block.
* **D3.** The spread (log-SD) of the per-state evaluation mean squared
  error (MSE) of the allocation rules A1 to A5 (v3, section 5), projected
  to E = 4 evaluation draws.
* **D4.** The split-half reliability of the unclipped best weight, and the
  attenuation of the H2a(ii) partial correlation that follows from it.
* **D5.** The bias from finite M of the H2a(i) median range, by
  split-half Richardson extrapolation, and the three-level check of
  validation V4 (v3, section 6: w* is converged at M = 200).
* **D6.** The same extrapolation for H2b(ii), and ``f_b``, the fraction
  of states with a best weight near a clip bound.
* **C4.** The LM fit readings against the bands of section M6 of the
  mathematics note. A value outside its band is a FINDING, never a failure.

The hypotheses are those of v3, section 2. H2a is "separation: once the
seeds are fixed, w* does not depend on horizon or instability". Its part
(i) is the median range of w* over horizons, part (ii) the partial
correlation with the instability. H2b is "w* rises with noise level, and
with library size below saturation". Its part (i) is the rank correlation
with the noise level, part (ii) the change from library size 10^3 to 10^4.
H3c is "a few regimes cost almost nothing against the closed form". H1a
is "the analog seed shrinks with library size as nearest-neighbor theory
predicts". The other v3 titles are:

* H1b: "PLP error = seed x amplifier".
* H1c: "horizon law: horizon grows with log tolerance at rate 1/Lambda".
* H1d: "deployable estimates of recurrence, observability and instability
  track their exact values".
* H2c: "the closed-form allocator beats a global weight and the better
  single forecaster".
* H2d: "the closed form is within 10% of a learned allocator".
* H2e: "noise matching: CP and PLP errors become correlated as the library
  grows".
* Q-N: "how much does N (noise sensitivity) add to the other three?".

Some inputs give the line ``not computable: <what>: <why>``:

* a missing array
* a schema other than ``lpcstudy.states/1``, ``/2`` or ``/3``
* a half-width that is not finite
* a series that the tool cannot form
* an unexpected exception (an "INTERNAL ERROR" line that names the place).

The tool skips and replaces nothing, and it computes the rest of the report.
Where the results file holds the statistic of a series, the tool computes
the statistic again from the dump and prints MATCH or MISMATCH. A mismatch
is a defect of the dump or of this tool.

The bootstrap and permutation generators are ``make_rng(--seed, system,
label)``. The default seed ``TOOL_SEED`` is a literal scratch seed, not a
development or confirmatory seed, so a report is reproducible. The tool
never reads the seed of the run. Do not run the tool again with a
different ``--seed``, ``--resamples`` or ``--permutations`` to change a
reading. That is a question for the owner, and the report prints the
options that it used.

Exit codes:

* 0: the tool computed everything, and nothing mismatched.
* 1: at least one MISMATCH. This code takes precedence.
* 2: unreadable input, a usage error, a refused run, an internal error, or
  at least one "not computable".

The rows "block sensitivity not computable" of the block-sensitive label
are information, and they do not count toward exit 2. But a part with a
series that the tool cannot build is in the exit-2 list through that
series. The tool always prints the full report.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy import special
from scipy import stats as sps
from scipy.optimize import OptimizeWarning, curve_fit, least_squares

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lpcstudy.config import (
    PRESETS,
)  # noqa: E402  (after the path line, with no jax import)
from lpcstudy.statistics import (
    block_resample_indices,
    criterion_verdict,
)  # noqa: E402

common = sys.modules.get("rehearsal_common")
if (
    common is None
):  # The code shared by the two rehearsal tools, loaded by its path.
    _SPEC = importlib.util.spec_from_file_location(
        "rehearsal_common", Path(__file__).with_name("rehearsal_common.py")
    )
    assert _SPEC is not None and _SPEC.loader is not None
    common = importlib.util.module_from_spec(_SPEC)
    sys.modules["rehearsal_common"] = common
    _SPEC.loader.exec_module(common)

EXIT_MISMATCH = common.EXIT_MISMATCH
EXIT_INCOMPLETE = common.EXIT_INCOMPLETE
SCHEMAS = common.SCHEMAS
"""Accepted dump schema versions.

Version ``/2`` adds the groups ``h1a/`` and ``h1c/`` and keeps every key of
``/1``. The keys that this tool reads are the same in both.
"""
PRIMARY_LEVEL = common.PRIMARY_LEVEL
DEFAULT_RESAMPLES, DEFAULT_PERMUTATIONS = 2000, 1000
"""Default numbers of bootstrap resamples (D5, D6) and permutations (D2)."""
COVERAGE = {
    "H2a(i)": ((0.9448, 0.9807), (0.9292, 0.9732)),
    "H2a(ii)": ((0.9443, 0.9794), (0.9389, 0.9762)),
    "H2b(i)": ((0.9444, 0.9806), (0.9230, 0.9682)),
    "H2b(ii)": ((0.9444, 0.9806), (0.9230, 0.9682)),
    "H3c": ((0.9402, 0.9772), (0.9265, 0.9715)),
    "H2c": ((0.9395, 0.9774), (0.9282, 0.9706)),
    "H2d": ((0.9383, 0.9766), (0.9275, 0.9691)),
    "H2e": ((0.9427, 0.9782), (0.9311, 0.9736)),
    "H1d": ((0.9470, 0.9794), (0.9439, 0.9800)),
}
"""Simulated reference coverage of each criterion at the pilot size.

Each value is ``((phi = 0 at 95%, at 1 - 0.05/3), (phi = 0.3 at 95%, at
1 - 0.05/3))`` (dimensionless). Here phi is the latent serial correlation
of the simulation. The values are cases C3, C7, C8, C8, C4, C2, C5, C9 and
C6 of the coverage study, docs/agent/notes/2026-10-11-math-wu0006.md.
"""
TOOL_SEED = 20261018
"""Default seed of the bootstrap and permutations of this tool.

It is a literal scratch seed.
"""
LAGS = 10
"""Largest autocorrelation lag that the tool prints."""
BLOCKS = (5, 10, 20)
"""Block lengths of the moving-block variance ``V*(b)``, in test states."""
ACF_SMALL, ACF_LARGE = 0.15, 0.11
"""Thresholds on ``|acf(1)|`` for n <= 500 and for n > 500 (dimensionless).

Each is 3.4 standard errors, at n = 500 and at n = 1000. See section M4 of
the mathematics note.
"""
CASE_VALUE = {
    "H2b(i)": 0.30,
    "H2b(ii)": 0.30,
    "H2c": 0.30,
    "H2a(i)": 0.19,
    "H2e": 0.19,
    "H3c": 0.16,
    "H2d": 0.16,
    "H2a(ii)": 0.09,
    "H1d": 0.09,
}
"""Lag-1 autocorrelation of the influence series at a latent phi = 0.3.

The value depends on the type of statistic of the criterion
(dimensionless). See section M4.2 of the mathematics note.
"""
RATIO_RULE = (1.1, 1.15)
"""Thresholds of the ratio rule on the block variances (dimensionless).

The rule fires if ``V*(10)/V*(5)`` is above the first number or
``V*(20)/V*(5)`` is above the second.
"""
BETA_STRESS = 0.8685
"""beta_5(0.3), the stress case in the uncertainty budget (dimensionless)."""
UNION_NULL = {300: 0.210, 500: 0.164, 1000: 0.094}
"""Probability that the ratio rule fires on one series with no dependence.

The probability is that of ``V*(10)/V*(5) > 1.1`` or
``V*(20)/V*(5) > 1.15``, by series length (``m5_d5split.log``).
"""
UNION_STRESS = {300: 0.401, 500: 0.425, 1000: 0.400}
"""The same probability at phi = 0.3, which is the power of the rule."""
VERDICT_RULES = {
    "H2a(i)": ((-math.inf, 0.1), (True, False)),
    "H2a(ii)": ((-0.1, 0.1), (False, False)),
    "H2b(i)": ((0.0, math.inf), (False, True)),
    "H2b(ii)": ((0.0, math.inf), (False, True)),
    "H3c": ((-math.inf, 1.05), (True, True)),
    "H1a": ((0.75, 1.25), (True, True)),
}
"""Band and closed edges of the verdict of each primary part.

These values are copies of the rules in ``lpcstudy.analysis``:

* ``H2A_RANGE_BAND`` with closed edges ``(True, False)``
* ``H2A_PARTIAL_BAND`` with ``(False, False)``
* the one-sided band ``(0, inf)`` of H2b with ``(False, True)``
* ``H3C_BOUND`` and ``H1A_BAND``.

The tool does not import that module, because it needs the full pipeline.
A test compares the copies with the module.
"""
LOGSD_RULE = 1.5
"""D3 reading: above this log-SD, the C2h and C4h rows apply."""
PRIMARY_LEVEL_FACTOR = 1.014
"""Ratio of the mean half-width at B = 2000 to that at B = 500.

The level is 1 - 0.05/3 (dimensionless). See section M3 of the
mathematics note and ``m3_bfactor.log``.
"""
RICHARDSON = 1.0 / (math.sqrt(2.0) - 1.0)
"""Richardson factor of order 1/2 from M = 100 to M = 200 (dimensionless).

The value is 1/(2^(1/2) - 1) = 2.4142.
"""
WEIGHT_BINS = (
    ("w=0", 0.0, 0.0, True, True),
    ("0<w<0.1", 0.0, 0.1, False, False),
    ("0.1<=w<=0.9", 0.1, 0.9, True, True),
    ("0.9<w<1", 0.9, 1.0, False, False),
    ("w=1", 1.0, 1.0, True, True),
)
"""Bins of ``w`` for ``f_b``: a label, two edges, and if each edge is in."""
H2B_LIBRARY = (1_000, 10_000)
"""The two library sizes with the weights that H2b(ii) compares."""
H2E_LIBRARY = (1_000, 100_000)
"""The two library sizes with the errors that H2e compares."""
QN_TARGETS = ("logit_w_interior", "w_zero_indicator", "log_horizon")
"""The targets of Q-N, in the order of the dump."""
RULES_LOGSD = ("A1", "A2", "A3", "A4", "A5")
"""The allocation rules with the per-state MSE spread that D3 reports."""
NOT_TABULATED = {
    "H1a": "coverage not tabulated (no WU-0006 case for H1a); "
    "phi = 0 reading only",
    "H1c": "coverage not tabulated; phi = 0 reading only",
}
"""Coverage text for the criteria that the coverage study did not tabulate."""
PRIMARY_CRITERIA = ("H2a(i)", "H2a(ii)", "H2b(i)", "H2b(ii)", "H3c", "H1a")
"""The familywise set: the 18 primary series plus H1a.

At the pilot, the set has 24 series.
"""
NAMED_WHEN_MISSING = ("H1a", "H1c")
"""Criteria that the summary names when the tool cannot compute them."""
H1A_BOUNDS = (0.01, 10.0)
"""Bounds of the fitted exponent ``2/d`` in the production H1a fit."""
H1A_BOUND_TOL = 1e-6
"""Largest distance of an exponent from a bound that counts as "at it"."""
H1A_LO = np.array([-50.0, H1A_BOUNDS[0], -60.0])
"""Lower bounds of the three fit parameters, as in production."""
H1A_HI = np.array([50.0, H1A_BOUNDS[1], 10.0])
"""Upper bounds of the three fit parameters, as in production."""
HALL_SHEATHER = 1.96 ** (2.0 / 3.0) * (1.5 / (2.0 * math.pi)) ** (1.0 / 3.0)
"""Hall-Sheather bandwidth constant, 0.97157 (dimensionless).

The bandwidth is ``h = HALL_SHEATHER n^(-1/3)``. See section 5 of the H1a
influence note, docs/agent/notes/2026-10-14-math-wu0003-ma1.md.
"""
REFIT_TOLERANCE = 4e-5
"""Prior bound on the stopping noise of the production fit.

The bound is a fraction of the interval scale (dimensionless).
"""
HESSIAN_COND_MAX = 1e8
"""Largest condition number of the fit Hessian that the tool trusts."""
H1A_MIN_STATES = 8
"""Fewest states for which the density bandwidth is defined."""
H1D_ROWS = (
    ("analog_seed", 0, "eps_s"),
    ("estimation_seed", 1, "delta"),
    ("growth", 2, "Lambda_bar"),
    ("nhat", 3, "N"),
)
"""H1d pairs: a name, a column of ``core/profile``, a dumped oracle array.

Each column is a strictly increasing transform of the proxy of the first
evaluation draw: ``log(x/rho)``, ``log(x/rho)``, ``x steps_per_lyapunov``
and ``log(x + c)``. The Spearman correlation does not change under such
transforms.
"""


# Errors and the report.
NotComputable = common.NotComputable
Missing = common.Missing
Refused = common.Refused


@dataclass
class Report(common.Report):
    """Hold the shared report and the records of this tool.

    The shared part holds the lines, the lists of "not computable" items and
    mismatches, and the numbers for ``--json``.
    """

    findings: list[str] = field(default_factory=list)
    """Readings outside a band (C4). They are information only.

    They have no effect on the exit code.
    """
    uncomputed: list[tuple[str, bool]] = field(default_factory=list)
    """``(name, primary)`` of each series or criterion not computed."""
    series_log: list[dict] = field(default_factory=list)
    """One entry for each series with an acf, and its ratio-rule trigger.

    The run-level D1 and D2 lines use these entries.
    """


attempt = common.attempt
Dump = common.Dump
dig = common.dig
fmt = common.fmt


# Numerics: autocorrelation, block variances, beta_5 and trigamma.
def acf(values: np.ndarray, max_lag: int = LAGS) -> np.ndarray:
    """Return the sample autocorrelation at lags 1 to ``max_lag``.

    The series is centered, and each lag sum is divided by the lag-0 sum.
    The autocorrelation at lag k says how much the series at time t is
    similar to the series at time t + k.

    Raises
    ------
    NotComputable
        If the series is constant, has an infinite or NaN entry, or has at
        most ``max_lag`` entries.
    """
    x = np.asarray(values, dtype=float)
    if x.size <= max_lag:
        raise NotComputable(
            f"series of {x.size} entries is not longer than {max_lag} lags"
        )
    if not np.all(np.isfinite(x)):
        raise NotComputable("non-finite entry in the series")
    xc = x - x.mean()
    denom = float(xc @ xc)
    if denom == 0.0:
        raise NotComputable("constant series (zero variance)")
    return (
        np.array([float(xc[:-k] @ xc[k:]) for k in range(1, max_lag + 1)])
        / denom
    )


def block_variance(values: np.ndarray, block: int) -> float:
    """Return ``V*(b) = b * var`` of the ``n - b + 1`` overlapping block means.

    The variance uses ddof 0. ``V*(b)`` is the exact moving-block bootstrap
    variance of the mean, with no resampling noise. D2 reads its ratios
    across ``b``. If longer blocks give a larger variance, neighboring states
    are dependent, and it is possible that block length 5 is too short.

    Raises
    ------
    NotComputable
        If ``block`` is less than 1 or more than the series length.
    """
    x = np.asarray(values, dtype=float)
    if block < 1 or block > x.size:
        raise NotComputable(
            f"block length {block} does not fit a series of {x.size}"
        )
    windows = np.lib.stride_tricks.sliding_window_view(x - x.mean(), block)
    return float(block * windows.mean(axis=1).var())


def block_variances(matrix: np.ndarray, block: int) -> np.ndarray:
    """Return ``V*(b)`` of each row of a matrix, from cumulative sums.

    The rows are the permutations of the null distribution.
    """
    x = np.asarray(matrix, dtype=float)
    x = x - x.mean(axis=1, keepdims=True)
    cum = np.concatenate(
        [np.zeros((x.shape[0], 1)), np.cumsum(x, axis=1)], axis=1
    )
    return block * ((cum[:, block:] - cum[:, :-block]) / block).var(axis=1)


def _beta_poly(phi: float) -> float:
    """Return the AR(1) polynomial ``1 + 2 sum_{k<5} (1 - k/5) phi^k``.

    ``beta_five`` and ``beta_five_slope`` use it.
    """
    return 1.0 + 2.0 * sum((1.0 - k / 5.0) * phi**k for k in range(1, 5))


def beta_five(phi: float) -> float:
    """Return the block-5 variance factor of an AR(1) series.

    The factor is ``[1 + 2 sum_{k<5} (1 - k/5) phi^k] (1 - phi)/(1 + phi)``,
    with ``phi`` the lag-1 correlation. It is the fraction of the long-run
    variance that a block of length 5 gives (dimensionless).
    """
    return _beta_poly(phi) * (1.0 - phi) / (1.0 + phi)


def beta_five_slope(phi: float) -> float:
    """Return the analytic derivative of ``beta_five`` with respect to phi."""
    poly = _beta_poly(phi)
    dpoly = 2.0 * sum(k * (1.0 - k / 5.0) * phi ** (k - 1) for k in range(1, 5))
    return dpoly * (1.0 - phi) / (1.0 + phi) - 2.0 * poly / (1.0 + phi) ** 2


def trigamma(z: float) -> float:
    """Return ``psi'(z)``, the trigamma function (polygamma of order 1)."""
    return float(special.polygamma(1, z))


# Influence series (section M4.1 of the mathematics note). Each series is
# the influence at the state z_i, and 0 outside the domain.
def _domain(
    values: np.ndarray, domain: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Make sure that ``values`` agree with an optional boolean ``domain``.

    Returns the values as floats and the mask (all True if None).

    Raises
    ------
    ValueError
        If the mask has the wrong shape.
    NotComputable
        If the domain is empty or a value inside it is not finite.
    """
    v = np.asarray(values, dtype=float)
    dom = (
        np.ones(v.shape, bool)
        if domain is None
        else np.asarray(domain, dtype=bool)
    )
    if dom.shape != v.shape:
        raise ValueError(
            f"domain shape {dom.shape} differs from values {v.shape}"
        )
    if not dom.any():
        raise NotComputable("empty domain")
    if not np.all(np.isfinite(v[dom])):
        raise NotComputable("non-finite value inside the domain")
    return v, dom


def psi_sign(
    values: np.ndarray, domain: np.ndarray | None = None
) -> np.ndarray:
    """Return the rank score of a median, ``1{v < m} + 1/2 1{v = m} - 1/2``.

    The score is 0 outside the domain. Here ``m`` is the median of the
    values in the domain. The mid-rank rule handles ties and the atom at 0.
    The score is minus the influence of the median, times the density at
    ``m``. The autocorrelation and the variance ratios do not depend on that
    factor or its sign. The score sums to 0.
    """
    v, dom = _domain(values, domain)
    m = float(np.median(v[dom]))
    out = np.zeros(v.shape)
    d = v[dom]
    out[dom] = (d < m).astype(float) + 0.5 * (d == m) - 0.5
    return out


def psi_mean(
    values: np.ndarray, domain: np.ndarray | None = None
) -> np.ndarray:
    """Return the influence of a mean: ``v_i - mean`` in the domain, else 0."""
    v, dom = _domain(values, domain)
    out = np.zeros(v.shape)
    out[dom] = v[dom] - v[dom].mean()
    return out


def psi_ratio(
    numerator: np.ndarray,
    denominator: np.ndarray,
    domain: np.ndarray | None = None,
) -> np.ndarray:
    """Return the influence of the ratio of means ``R = mean(a)/mean(b)``.

    The influence is ``(a_i - R b_i)/mean(b)``. H3c and H2d use this form.

    Raises
    ------
    NotComputable
        If the mean of the denominator is 0.
    """
    a, dom = _domain(numerator, domain)
    b, _ = _domain(denominator, dom)
    mean_b = float(b[dom].mean())
    if mean_b == 0.0:
        raise NotComputable("mean of the denominator is 0")
    ratio = float(a[dom].mean()) / mean_b
    out = np.zeros(a.shape)
    out[dom] = (a[dom] - ratio * b[dom]) / mean_b
    return out


def residuals(values: np.ndarray, controls: np.ndarray) -> np.ndarray:
    """Return the least-squares residuals of ``values`` on ``[1, controls]``."""
    design = np.column_stack([np.ones(len(values)), controls])
    return values - design @ np.linalg.lstsq(design, values, rcond=None)[0]


def psi_partial_corr(
    target: np.ndarray,
    variable: np.ndarray,
    controls: np.ndarray,
    domain: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Return the influence and value of a partial correlation (H2a(ii)).

    The correlation is given ``[1, controls]``. The formula is
    ``psi_i = e_y e_x/(s_y s_x) - (r/2)(e_y^2/s_y^2 + e_x^2/s_x^2)``. Here
    ``e_y`` and ``e_x`` are the residuals of ``y`` and ``x`` on
    ``[1, Q]``, and ``s^2`` are their second moments over the domain. The
    series is 0 outside the domain.

    Raises
    ------
    NotComputable
        If the domain has too few states, or the target or variable is
        constant.
    """
    y, dom = _domain(target, domain)
    x, _ = _domain(variable, dom)
    q = np.asarray(controls, dtype=float)
    rows = int(dom.sum())
    if rows <= q.shape[1] + 2:
        raise NotComputable(
            f"{rows} states in the domain are too few for {q.shape[1]} controls"
        )
    ey, ex = residuals(y[dom], q[dom]), residuals(x[dom], q[dom])
    sy, sx = math.sqrt(float(np.mean(ey**2))), math.sqrt(float(np.mean(ex**2)))
    if sy == 0.0 or sx == 0.0 or np.ptp(y[dom]) == 0.0 or np.ptp(x[dom]) == 0.0:
        raise NotComputable(
            "a constant target or variable (partial correlation undefined)"
        )
    r = float(np.mean(ey * ex)) / (sy * sx)
    out = np.zeros(y.shape)
    out[dom] = ey * ex / (sy * sx) - 0.5 * r * (ey**2 / sy**2 + ex**2 / sx**2)
    return out, r


def psi_slope(
    x: np.ndarray, y: np.ndarray, domain: np.ndarray | None = None
) -> np.ndarray:
    """Return the influence of the ordinary least-squares slope.

    The influence is ``(x_i - xbar)(y_i - a - b x_i)/S_xx``, with ``S_xx``
    the mean of ``(x - xbar)^2``.

    Raises
    ------
    NotComputable
        If the regressor is constant.
    """
    xv, dom = _domain(x, domain)
    yv, _ = _domain(y, dom)
    xc = xv[dom] - xv[dom].mean()
    s_xx = float(np.mean(xc**2))
    if s_xx == 0.0:
        raise NotComputable("constant regressor")
    beta = float(np.mean(xc * (yv[dom] - yv[dom].mean()))) / s_xx
    out = np.zeros(xv.shape)
    out[dom] = xc * ((yv[dom] - yv[dom].mean()) - beta * xc) / s_xx
    return out


def psi_delta_r2(
    y: np.ndarray,
    pred_three: np.ndarray,
    pred_four: np.ndarray,
    domain: np.ndarray | None = None,
) -> tuple[np.ndarray, float]:
    """Return the influence and value of ``R^2(F4) - R^2(F3)`` (Q-N).

    The two models stay fixed. In the domain, ``psi_i = [(y - f3)^2 -
    (y - f4)^2 - Delta (y - ybar)^2] / mean (y - ybar)^2``. Here ``Delta``
    is the difference of the two R^2 values.

    Raises
    ------
    NotComputable
        If the target is constant.
    """
    yv, dom = _domain(y, domain)
    f3, _ = _domain(pred_three, dom)
    f4, _ = _domain(pred_four, dom)
    d = (yv[dom] - yv[dom].mean()) ** 2
    total = float(d.mean())
    if total == 0.0:
        raise NotComputable("constant target (R^2 undefined)")
    gain = (yv[dom] - f3[dom]) ** 2 - (yv[dom] - f4[dom]) ** 2
    delta = float(gain.mean()) / total
    out = np.zeros(yv.shape)
    out[dom] = (gain - delta * d) / total
    return out, delta


def psi_spearman(
    x: np.ndarray, y: np.ndarray, domain: np.ndarray | None = None
) -> tuple[np.ndarray, float]:
    """Return the influence and value of the Spearman correlation (H1d).

    The influence is at the empirical measure, and 0 outside the domain.
    The mid-distribution values ``a_j = (#{x < x_j} + #{x = x_j}/2)/n``
    and ``b_j`` (the same for ``y``) are affine in the average ranks.
    Their means are exactly 1/2. Then
    ``rho = (T - 1/4)/D``, ``D = sqrt((S_F - 1/4)(S_G - 1/4))``, with
    ``T = mean(ab)``, ``S_F = mean(a^2)`` and ``S_G = mean(b^2)``. The
    Gateaux derivative at state ``i`` includes the change of the ranks:

    * ``dT = a_i b_i + mean_j(c^x_ij b_j) + mean_j(a_j c^y_ij) - 3 T``
    * ``dS_F = a_i^2 + 2 mean_j(c^x_ij a_j) - 3 S_F``, and ``dS_G`` the same
    * ``psi_i = dT/D - (rho/2)(dS_F/(S_F - 1/4) + dS_G/(S_G - 1/4))``.

    Here ``c^x_ij = 1{x_i < x_j} + 1{x_i = x_j}/2``. The cost is O(n^2).

    Raises
    ------
    NotComputable
        If there are fewer than 3 states or either series is constant.
    """
    xv, dom = _domain(x, domain)
    yv, _ = _domain(y, dom)
    xs, ys = xv[dom], yv[dom]
    n = len(xs)
    if n < 3 or np.ptp(xs) == 0.0 or np.ptp(ys) == 0.0:
        raise NotComputable(
            "Spearman correlation undefined (too few states or a constant "
            "series)"
        )
    cx = (xs[:, None] < xs[None, :]).astype(float) + 0.5 * (
        xs[:, None] == xs[None, :]
    )
    cy = (ys[:, None] < ys[None, :]).astype(float) + 0.5 * (
        ys[:, None] == ys[None, :]
    )
    a, b = cx.sum(axis=0) / n, cy.sum(axis=0) / n
    t, s_f, s_g = (
        float(np.mean(a * b)),
        float(np.mean(a * a)),
        float(np.mean(b * b)),
    )
    var_f, var_g = s_f - 0.25, s_g - 0.25
    denom = math.sqrt(var_f * var_g)
    rho = (t - 0.25) / denom
    d_t = a * b + cx @ b / n + cy @ a / n - 3.0 * t
    d_f = a * a + 2.0 * (cx @ a) / n - 3.0 * s_f
    d_g = b * b + 2.0 * (cy @ b) / n - 3.0 * s_g
    out = np.zeros(xv.shape)
    out[dom] = d_t / denom - 0.5 * rho * (d_f / var_f + d_g / var_g)
    return out, rho


def per_state_spearman(
    levels: np.ndarray, values: np.ndarray
) -> tuple[np.ndarray, int]:
    """Return the Spearman correlation of each row of ``values`` and ``levels``.

    The ranks are average ranks. A constant row scores 0 by convention.
    Returns the correlations and the number of rows that score 0 by that
    convention (H2b(i)).
    """
    ranks = sps.rankdata(values, axis=1)
    lev = sps.rankdata(levels)
    lev_c = lev - lev.mean()
    ranks_c = ranks - ranks.mean(axis=1, keepdims=True)
    denom = np.sqrt(np.sum(ranks_c**2, axis=1) * np.sum(lev_c**2))
    good = denom > 0
    out = np.where(good, ranks_c @ lev_c / np.where(good, denom, 1.0), 0.0)
    return out, int((~good).sum())


def _spread(weights: np.ndarray, leading: np.ndarray) -> np.ndarray:
    """Return the largest minus the smallest weight over the leading horizons.

    The result has one value for each state (row).
    """
    high = np.where(leading, weights, -np.inf).max(axis=1)
    low = np.where(leading, weights, np.inf).min(axis=1)
    return high - low


def leading_ranges(
    weights: np.ndarray, small: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the range of ``w`` over the leading small-error horizons (H2a(i)).

    The *leading* horizons of a state are the horizons before the first
    horizon with a large error. A state is eligible if it has at least two
    leading horizons. Returns the range (NaN for an ineligible state), the
    eligible mask and the leading mask.
    """
    leading = np.cumprod(np.asarray(small, dtype=bool), axis=1).astype(bool)
    length = leading.sum(axis=1)
    eligible = length >= 2
    return (
        np.where(eligible, _spread(weights, leading), np.nan),
        eligible,
        leading,
    )


def segment_ranges(weights: np.ndarray, leading: np.ndarray) -> np.ndarray:
    """Return the range of ``w`` over a fixed set of leading horizons.

    The weights come from the 200-draw segments. The range is NaN if the set
    is empty.
    """
    return np.where(leading.any(axis=1), _spread(weights, leading), np.nan)


def quadratic_controls(seeds: np.ndarray) -> np.ndarray:
    """Return ``[x1, x2, x1^2, x2^2, x1 x2]`` of the log seed ratios.

    The ratios are centered on their sample mean before the products.
    """
    x = np.asarray(seeds, dtype=float)
    x = x - x.mean(axis=0)
    return np.column_stack(
        [x[:, 0], x[:, 1], x[:, 0] ** 2, x[:, 1] ** 2, x[:, 0] * x[:, 1]]
    )


def weight_from_moments(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the clipped oracle weight ``(E_P - C)/max(kappa, 1e-300)``.

    ``E_C``, ``E_P`` and ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and
    ``E[e_C e_P]`` over the noise draws (squared error units). The curvature
    is ``kappa = E_C + E_P - 2C``. The arithmetic is that of the package
    (Theorem P1, v3).
    """
    curv = e_c + e_p - 2.0 * cross
    return np.clip((e_p - cross) / np.maximum(curv, 1e-300), 0.0, 1.0)


def unclipped_optimum(
    e_c: np.ndarray, e_p: np.ndarray, cross: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Return the unclipped best weight ``u = (E_P - C)/c`` and ``c``.

    Here ``c = E_C + E_P - 2C`` is the curvature (Theorem P1, v3). ``u`` is
    NaN where ``c <= 0``, and the callers count those states.
    """
    curv = e_c + e_p - 2.0 * cross
    good = curv > 0
    return (
        np.where(good, (e_p - cross) / np.where(good, curv, 1.0), np.nan),
        curv,
    )


# D1 and D2 readings.
def acf_threshold(n: int) -> float:
    """Return the ``|acf(1)|`` threshold: 0.15 for n <= 500, else 0.11.

    Both are 3.4 standard errors (section M4 of the mathematics note).
    """
    return ACF_SMALL if n <= 500 else ACF_LARGE


def coverage_at(criterion: str, lag1: float) -> dict | None:
    """Return the D1 coverage of a criterion, or None if none is tabulated.

    At lag-1 autocorrelation ``l``, the coverage is ``cov(l) = cov0 +
    (cov0.3* - cov0) min(1, max(0, l / l_c))``, at 95% and at 1 - 0.05/3.
    The interpolation starts at ``l = 0``, not at the threshold. The anchor
    is ``cov0.3* = min(cov0, cov0.3)``, so the printed coverage never rises
    with ``l``. Only H1d at 98.3% has ``cov0.3 > cov0``. Above the case
    value ``l_c``, the rule does not extrapolate: the coverage is "at most
    cov0.3*". The rule is in the rehearsal plan, amendments 5 (item E2) and
    9 (item I1).
    """
    case, table = CASE_VALUE.get(criterion), COVERAGE.get(criterion)
    if case is None or table is None:
        return None
    (c0_95, c0_98), (c3_95, c3_98) = table
    c3_95, c3_98 = min(c0_95, c3_95), min(
        c0_98, c3_98
    )  # The anchor at phi = 0.3 is never above cov0.
    frac = min(1.0, max(0.0, lag1 / case))
    return {
        "fraction": frac,
        "beyond": bool(lag1 > case),
        "cov95": c0_95 + (c3_95 - c0_95) * frac,
        "cov983": c0_98 + (c3_98 - c0_98) * frac,
        "bound95": c3_95,
        "bound983": c3_98,
    }


def acf_reading(criterion: str, lag1: float, n: int) -> tuple[str, dict | None]:
    """Return the reading of ``acf(1)`` and its coverage at the two levels.

    The levels are 95% and 1 - 0.05/3. Returns ``(text, coverage)``, with
    ``coverage`` the result of ``coverage_at``. None means "coverage not
    tabulated", with the phi = 0 reading only.
    """
    thr = acf_threshold(n)
    case = CASE_VALUE.get(criterion)
    cov = coverage_at(criterion, lag1)
    if cov is None:
        cov_text = NOT_TABULATED.get(criterion, "coverage not tabulated")
    elif cov["beyond"]:
        cov_text = (
            f"coverage <= {cov['bound95']:.4f} (95%) / {cov['bound983']:.4f} "
            "(98.3%) "
            "(beyond the tabulated stress)"
        )
    else:
        cov_text = (
            f"coverage {cov['cov95']:.4f} (95%) / {cov['cov983']:.4f} (98.3%) "
            f"(interpolated from l = 0 to the case value {case:g})"
        )
    if case is not None and lag1 >= case:
        both = (
            " (both readings hold; the phi = 0.3 reading governs)"
            if abs(lag1) <= thr
            else ""
        )
        text = f"phi = 0.3 rows realistic (acf1 >= {case:g}){both}"
    elif abs(lag1) <= thr:
        extra = (
            ""
            if case is not None
            else " (no case value for the phi = 0.3 reading)"
        )
        text = f"phi = 0 rows apply (|acf1| <= {thr:g}){extra}"
    elif lag1 > thr:
        text = (
            f"acf1 above {thr:g}; no case value defined"
            if case is None
            else f"between the readings (acf1 {lag1:.3f} of the case "
            f"value {case:g})"
        )
    else:
        text = (
            f"acf1 below -{thr:g}: neither reading applies "
            "(negative dependence, reported)"
        )
    return f"{text}; {cov_text}", cov


def lag_zero_false_trigger(n: int) -> float:
    """Return the predicted P(``|acf1|`` > threshold) with no dependence.

    The value is ``2 (1 - Phi(thr sqrt(n)))``, with ``Phi`` the standard
    normal distribution function.
    """
    return math.erfc(acf_threshold(n) * math.sqrt(n) / math.sqrt(2.0))


@dataclass
class Series:
    """Hold one influence series over the states of its split, in time order.

    Attributes
    ----------
    system, criterion, part : str
        The system, the criterion and the part of the criterion.
    values : np.ndarray
        The series, one value for each state of the split.
    primary : bool
        True if the series is in the familywise set.
    """

    system: str
    criterion: str
    part: str
    values: np.ndarray
    primary: bool
    domain: int
    """Number of states in the domain of the criterion.

    The series is 0 outside the domain.
    """
    n_rate: int | None = None
    """Length for the lookup of the predicted D2 rate.

    None means the series length.
    """

    @property
    def name(self) -> str:
        """Return the criterion and the part, as one name."""
        return f"{self.criterion} {self.part}".strip()

    @property
    def n(self) -> int:
        """Return the series length (the number of states of the split)."""
        return int(self.values.size)


def variance_summary(values: np.ndarray) -> dict:
    """Return the block variances, their two ratios and the ratio-rule result.

    The block variances are ``V*(5)``, ``V*(10)`` and ``V*(20)`` of one
    series.

    Raises
    ------
    NotComputable
        If ``V*(5)`` is not positive and finite.
    """
    v5, v10, v20 = (block_variance(values, b) for b in BLOCKS)
    if not (v5 > 0.0 and math.isfinite(v5)):
        raise NotComputable("V*(5) is not positive")
    r10, r20 = v10 / v5, v20 / v5
    return {
        "V5": v5,
        "V10": v10,
        "V20": v20,
        "ratio10": r10,
        "ratio20": r20,
        "fires": bool(r10 > RATIO_RULE[0] or r20 > RATIO_RULE[1]),
    }


def beta_reading(lags: np.ndarray, n: int) -> dict:
    """Return the block-5 factor from the acf and its "design question" flag.

    The tool uses the reading only if each ``acf(k)``, ``k = 2..10``, is in
    ``2.5/sqrt(n)`` of ``acf(1)**k``, so the series looks AR(1). Otherwise
    ``used`` and ``fires`` are False. A failed premise is reported, not
    hidden.
    """
    phi = float(lags[0])
    beta = beta_five(phi)
    se = abs(beta_five_slope(phi)) * math.sqrt((1.0 - phi * phi) / n)
    expected = phi ** np.arange(2, LAGS + 1)
    gap = float(np.max(np.abs(lags[1:] - expected)))
    used = gap <= 2.5 / math.sqrt(n)
    return {
        "phi": phi,
        "beta5": beta,
        "se": se,
        "gap": gap,
        "used": used,
        "fires": bool(used and beta + 2.0 * se < BETA_STRESS),
    }


def permutation_null(
    series: Sequence[np.ndarray], n_perm: int, rng: np.random.Generator
) -> tuple[float, np.ndarray]:
    """Return the pooled ``mean log V*(10)/V*(5)`` and its permutation null.

    The pool is the primary series of one system. Series ``i`` covers the
    first ``n_i`` test states. A permutation draws one random key for each
    state. The order of the first ``n_i`` keys sorts series ``i``, so the
    same permutation sorts all series of the system. This keeps the
    dependence between series and the tails, and removes the serial
    dependence.

    Returns
    -------
    tuple[float, np.ndarray]
        The observed pooled statistic and the ``n_perm`` null values.

    Raises
    ------
    NotComputable
        If no series is given or a block variance is not positive.
    """
    if not series:
        raise NotComputable("no primary series")
    n_max = max(len(s) for s in series)
    keys = rng.random((n_perm, n_max))
    obs, null = [], np.zeros(n_perm)
    for s in series:
        x = np.asarray(s, dtype=float)
        v5, v10 = block_variance(x, 5), block_variance(x, 10)
        if not (v5 > 0 and v10 > 0):
            raise NotComputable("a block variance is not positive")
        obs.append(math.log(v10 / v5))
        order = np.argsort(keys[:, : len(x)], axis=1)
        perm = x[order]
        p5, p10 = block_variances(perm, 5), block_variances(perm, 10)
        if not (np.all(p5 > 0) and np.all(p10 > 0)):
            raise NotComputable("a permuted block variance is not positive")
        null += np.log(p10 / p5)
    return float(np.mean(obs)), null / len(series)


# D3 to D6: the numerics.
def log_sd(values: np.ndarray) -> tuple[float, int]:
    """Return the SD of the log of the positive entries, and the other count.

    The SD uses ddof 1. The count is the number of entries that are not
    positive.

    Raises
    ------
    NotComputable
        If fewer than two entries are positive.
    """
    v = np.asarray(values, dtype=float)
    pos = v > 0
    if pos.sum() < 2:
        raise NotComputable("fewer than two positive per-state values")
    return float(np.std(np.log(v[pos]), ddof=1)), int((~pos).sum())


def logsd_at_draws(sigma: float, n_draws: int, target: int = 4) -> float | None:
    """Project a log-SD from ``n_draws`` to ``target`` evaluation draws.

    The formula is ``sigma'^2 = sigma^2 - psi'(E/2) + psi'(target/2)``, with
    ``E = n_draws``. A Gaussian hybrid error has ``a_i = V_i chi^2_E / E``,
    and its log has the extra variance ``psi'(E/2)``. Returns None if
    ``sigma'^2`` is not positive, because then the projection is not
    defined.
    """
    value = sigma**2 - trigamma(n_draws / 2.0) + trigamma(target / 2.0)
    return math.sqrt(value) if value > 0 else None


def hybrid_state_mse(
    weight: np.ndarray | float,
    e_c: np.ndarray,
    e_p: np.ndarray,
    cross: np.ndarray,
) -> np.ndarray:
    """Return the per-state MSE with no draw noise, as a mean over the draws.

    The MSE is ``w^2 E_C + (1 - w)^2 E_P + 2 w (1 - w) C`` (squared error
    units). A 2-D ``weight`` has one column for each draw.
    """
    w = np.asarray(weight, dtype=float)
    if w.ndim == 2:
        e_c, e_p, cross = e_c[:, None], e_p[:, None], cross[:, None]
    value = w**2 * e_c + (1.0 - w) ** 2 * e_p + 2.0 * w * (1.0 - w) * cross
    return value.mean(axis=1) if w.ndim == 2 else value


def split_half_shift(stat_a: float, stat_b: float, stat_full: float) -> float:
    """Return ``Delta_sh = (s_A + s_B)/2 - s_200``.

    ``Delta_sh`` is the shift of a statistic from 100 draws (the halves A
    and B) to 200 draws.
    """
    return 0.5 * (stat_a + stat_b) - stat_full


def three_way_reading(bias: float, se: float, limit: float) -> str:
    """Return "below 10%", "not below 10%" or "not determined".

    The reading compares ``|bias| +- 2 se`` with ``limit``, which is
    ``0.1 hw_full``.

    Raises
    ------
    NotComputable
        If an input is not finite. Failed resamples put the interval at
        ``(-inf, inf)``. Without this check, the infinite half-width reads
        "below 10%", the favorable direction.
    """
    if not all(math.isfinite(v) for v in (bias, se, limit)):
        raise NotComputable(
            f"non-finite input to the reading (bias {bias}, SE {se}, "
            f"limit {limit})"
        )
    if abs(bias) + 2.0 * se < limit:
        return "below 10%"
    if abs(bias) - 2.0 * se >= limit:
        return "not below 10%"
    return "not determined"


def v4_order(
    m_small: float, m_mid: float, ratio: float = 4.0
) -> tuple[float | None, str]:
    """Return the observed order ``p = log_r[(m(M1) - m(M2))/m(M2)]`` of V4.

    Here ``m(M) = med r_M - med r_Mmax`` is the shift of the V4 median, with
    ``M2/M1 = Mmax/M2 = r``. Returns ``(p, note)``. ``p`` is None ("order not
    determined") if a shift is not positive or if p is outside [0.3, 1.5].
    """
    if not (m_mid > 0.0 and m_small - m_mid > 0.0):
        return None, "order not determined (a shift is not positive)"
    p = math.log((m_small - m_mid) / m_mid) / math.log(ratio)
    if not 0.3 <= p <= 1.5:
        return (
            None,
            f"order not determined (observed {p:.3g} outside [0.3, 1.5])",
        )
    return p, "order determined"


def near_clip(
    u_full: np.ndarray, half_sd: np.ndarray, factor: float = 2.0
) -> np.ndarray:
    """Return the mask of states near a clip bound.

    A state is near if ``min(|u|, |1 - u|) <= factor * s``. A state with an
    unclipped best weight far outside [0, 1] (``u = -0.3`` with a small
    ``s``) is not near, because the draw noise does not move its clipped
    weight.
    """
    return np.minimum(np.abs(u_full), np.abs(1.0 - u_full)) <= factor * half_sd


def logit(w: np.ndarray) -> np.ndarray:
    """Return ``log(w/(1 - w))``. The callers give only interior weights."""
    return np.log(w / (1.0 - w))


def interior_attenuation(
    u_a: np.ndarray,
    u_b: np.ndarray,
    w_full: np.ndarray,
    controls: np.ndarray,
    lam: np.ndarray,
    width: float = 3.0,
) -> dict:
    """Return the attenuation ``A`` of the H2a(ii) interior part (D4).

    The *attenuation* is the factor by which noise in the weights shrinks the
    partial correlation toward zero. It uses the delta method on the split
    halves of ``u``:

    * ``v_i = ((u_A - u_B)/2)^2/[w_i (1 - w_i)]^2`` on the interior states
      (``0 < w_i < 1``, ``w_i`` the 200-draw weight). Only the delta-valid
      states count: ``w_i +- width s_i`` in (0, 1), ``s_i = |u_A - u_B|/2``.
    * ``A = sqrt(1 - mean(v)/var(y~))``, with ``y~`` the logit of ``w``
      residualized on the controls ``Q`` over the interior domain. The
      variance is over the delta-valid states, the stricter denominator.
      ``A_all`` uses all interior states.
    * The Spearman-Brown reliability uses the states with ``u_A`` and
      ``u_B`` both in (0, 1).

    The excluded states near a clip bound are the noisiest, so both values
    overstate the reliability. Also returns the partial Spearman correlation
    of ``v`` with ``lam`` given ``[1, Q]``.

    Raises
    ------
    NotComputable
        If too few interior or delta-valid states remain.
    """
    finite = np.isfinite(u_a) & np.isfinite(u_b)
    interior = (w_full > 0.0) & (w_full < 1.0)
    dom = interior & finite
    n_interior, n_dom = int(interior.sum()), int(dom.sum())
    if n_dom < controls.shape[1] + 3:
        raise NotComputable(
            f"{n_dom} interior states with defined halves are too few"
        )
    w = w_full[dom]
    s = np.abs(u_a[dom] - u_b[dom]) / 2.0
    q = controls[dom]
    y_res = residuals(logit(w), q)
    v = s**2 / (w * (1.0 - w)) ** 2
    valid = (w - width * s > 0.0) & (w + width * s < 1.0)
    n_valid = int(valid.sum())
    if n_valid < 2:
        raise NotComputable("fewer than two delta-valid states")
    var_valid, var_all = float(np.var(y_res[valid])), float(np.var(y_res))
    mean_v = float(v[valid].mean())

    def attenuation(var: float) -> dict:
        """Return the reliability and attenuation for one denominator."""
        rel = 1.0 - mean_v / var if var > 0 else float("nan")
        return {"reliability": rel, "A": math.sqrt(rel) if rel > 0 else None}

    both = (u_a[dom] > 0) & (u_a[dom] < 1) & (u_b[dom] > 0) & (u_b[dom] < 1)
    sb: dict = {
        "n_states": int(both.sum()),
        "r_ab": None,
        "reliability": None,
        "A": None,
    }
    if both.sum() >= controls.shape[1] + 3:
        ra = residuals(logit(u_a[dom][both]), q[both])
        rb = residuals(logit(u_b[dom][both]), q[both])
        if np.ptp(ra) > 0 and np.ptp(rb) > 0:
            r_ab = float(np.corrcoef(ra, rb)[0, 1])
            rel = 2.0 * r_ab / (1.0 + r_ab) if r_ab != -1.0 else float("nan")
            sb.update(
                r_ab=r_ab,
                reliability=rel,
                A=math.sqrt(rel) if rel > 0 else None,
            )
    rank_v = residuals(sps.rankdata(v), q)
    rank_l = residuals(sps.rankdata(lam[dom]), q)
    spear = (
        float(np.corrcoef(rank_v, rank_l)[0, 1])
        if np.ptp(rank_v) > 0 and np.ptp(rank_l) > 0
        else None
    )
    main = attenuation(var_valid)
    return {
        "n_interior": n_interior,
        "n_domain": n_dom,
        "n_valid": n_valid,
        "n_excluded_delta": n_dom - n_valid,
        "n_undefined_halves": n_interior - n_dom,
        "mean_v": mean_v,
        "var_valid": var_valid,
        "var_all": var_all,
        **main,
        "A_all": attenuation(var_all)["A"],
        "bias_at_edge": (
            None if main["A"] is None else 0.1 * (1.0 - main["A"])
        ),
        "spearman_brown": sb,
        "spearman_v_lambda_given_Q": spear,
    }


def zero_reliability(
    w_a: np.ndarray, w_b: np.ndarray, w_full: np.ndarray
) -> dict:
    """Return the reliability of the H2a(ii) zero indicator (D4).

    The reliability comes from the split-half covariance:
    ``r_100 = Cov(1{w_A = 0}, 1{w_B = 0}) / Var(1{w_200 = 0})``, with
    population moments over all states. The Spearman-Brown value for 200
    draws is ``2 r/(1 + r)``, and the attenuation is its square root. The
    result also has the Pearson correlation of the two half indicators and
    its Spearman-Brown value.

    Raises
    ------
    NotComputable
        If the 200-draw zero indicator is constant.
    """
    ia, ib, ic = ((w == 0.0).astype(float) for w in (w_a, w_b, w_full))
    p = float(ic.mean())
    if p == 0.0 or p == 1.0:
        raise NotComputable("the 200-draw zero indicator is constant")
    cov = float(np.mean(ia * ib) - ia.mean() * ib.mean())
    r = cov / (p * (1.0 - p))
    out: dict = {
        "n_states": int(len(ic)),
        "share_zero": p,
        "cov": cov,
        "r100": r,
        "reliability": None,
        "A": None,
        "pearson_r": None,
        "pearson_reliability": None,
    }
    if r != -1.0:
        rel = 2.0 * r / (1.0 + r)
        out.update(reliability=rel, A=math.sqrt(rel) if rel > 0 else None)
    if np.ptp(ia) > 0 and np.ptp(ib) > 0:
        pr = float(np.corrcoef(ia, ib)[0, 1])
        out["pearson_r"] = pr
        if pr != -1.0:
            out["pearson_reliability"] = 2.0 * pr / (1.0 + pr)
    return out


def full_halfwidth(hw: float, cfg: dict, size_key: str) -> tuple[float, str]:
    """Return the half-width at the full preset, and a note on its source.

    On a full run, the half-width is the observed value. Otherwise it is the
    projection of section M3 of the mathematics note: ``hw
    sqrt(n_run/n_full)``, times 1.014 if the run has B = 500 resamples and
    the full preset has B = 2000. The factor 1.014 is that of M3 at level
    1 - 0.05/3. With a different B, the factor is 1, and the note says so.

    Raises
    ------
    NotComputable
        If the half-width is not finite and positive.
    """
    if not math.isfinite(hw) or not hw > 0.0:
        raise NotComputable(f"half-width not finite and positive: {hw}")
    full = PRESETS["full"]
    if cfg.get("name") == "full":
        return hw, "observed (full preset)"
    n_run, n_full = cfg[size_key], getattr(full, size_key)
    factor = math.sqrt(n_run / n_full)
    note = f"projected from {size_key} {n_run} to {n_full}: x{factor:.3f}"
    if (
        cfg.get("bootstrap_resamples") == 500
        and full.bootstrap_resamples == 2000
    ):
        factor *= PRIMARY_LEVEL_FACTOR
        note += f" x{PRIMARY_LEVEL_FACTOR} (B 500 to 2000)"
    else:
        note += " (B factor 1: the run's B is not 500)"
    return hw * factor, note


def bootstrap_se(
    statistic: Callable[[np.ndarray], float],
    n: int,
    n_boot: int,
    block: int,
    rng: np.random.Generator,
) -> tuple[float, int]:
    """Return the SE of a statistic over moving-block resamples, and a count.

    The SE uses ddof 1. The resamples are those of production. The count is
    the number of resamples on which the statistic is not finite. The
    function counts these resamples and never drops them silently.

    Raises
    ------
    NotComputable
        If fewer than two resamples give a finite value.
    """
    values = np.array(
        [
            statistic(idx)
            for idx in block_resample_indices(n, n_boot, block, rng)
        ]
    )
    ok = np.isfinite(values)
    if ok.sum() < 2:
        raise NotComputable("fewer than two finite bootstrap values")
    return float(np.std(values[ok], ddof=1)), int((~ok).sum())


# Influence series of the criteria (section M4.1 of the mathematics note).
@dataclass
class Context:
    """Hold all that a diagnostic of one system reads.

    Attributes
    ----------
    system : str
        The name of the system.
    dump, res, cfg : Dump, dict, dict
        The dump, the results tree and the run configuration.
    rep : Report
        The report that the diagnostics write to.
    seed, resamples, permutations : int
        The seed and the counts of this tool (the command-line options).
    """

    system: str
    dump: Dump
    res: dict
    cfg: dict
    rep: Report
    seed: int
    resamples: int
    permutations: int
    stack: dict | None = None
    """``compare_stack`` of the analysis stack against the run provenance.

    None means that no comparison was made. The tool reads None as a
    different stack.
    """

    @property
    def lt(self) -> int:
        """Return the number of steps in one Lyapunov time."""
        return int(self.dump.scalar("meta/steps_per_lyapunov"))

    @property
    def ref(self) -> int:
        """Return the column of the reference horizon H_ref in core arrays."""
        return int(self.dump.scalar("core/ref_index"))

    def rng(self, label: str) -> np.random.Generator:
        """Return ``make_rng(seed, system, label)``."""
        # Import here: lpcstudy.data needs jax, so the tool loads it only on
        # use.
        from lpcstudy.data import make_rng

        return make_rng(self.seed, self.system, label)

    def option_flag(self, kind: str) -> str:
        """Return a " [non-default option: ...]" note for a changed reading.

        The seed changes each bootstrap and permutation reading.
        ``--resamples`` changes the D5 and D6 readings, and
        ``--permutations`` changes the D2 reading. The note is empty if all
        options that apply to ``kind`` have their default values.
        """
        changed = []
        if self.seed != TOOL_SEED:
            changed.append(f"seed {self.seed}")
        if kind in ("d5", "d6") and self.resamples != DEFAULT_RESAMPLES:
            changed.append(f"resamples {self.resamples}")
        if kind == "d2" and self.permutations != DEFAULT_PERMUTATIONS:
            changed.append(f"permutations {self.permutations}")
        return f" [non-default option: {', '.join(changed)}]" if changed else ""

    def group(self, rho: float, n_lib: int) -> str:
        """Return the dump group prefix of a sweep cell."""
        return f"sweep/rho={rho:g}|n_lib={n_lib}"

    def skip(self, label: str, why: str, primary: bool) -> None:
        """Record, by name, a series or criterion that is not computable."""
        self.rep.nc(f"{self.system} {label}", why)
        self.rep.uncomputed.append((f"{self.system} {label}", primary))

    def seed_controls(self) -> np.ndarray:
        """Return the quadratic controls of the log seed ratios.

        H2a(ii) and D4 use these controls.
        """
        d = self.dump
        rho = float(dig(self.cfg, "core_noise"))
        return quadratic_controls(
            np.column_stack(
                [np.log(d["core/eps_s"] / rho), np.log(d["core/delta"] / rho)]
            )
        )


def results_leaf(
    ctx: Context, label: str, path: tuple[str, ...]
) -> float | None:
    """Return the results leaf at ``path`` as a float.

    If the leaf is absent, record a "not computable" item and return None.
    """
    try:
        return float(dig(ctx.res, *path))
    except Missing as exc:
        ctx.rep.nc(f"{ctx.system} {label}: reproduction check", str(exc))
        return None


def check(
    ctx: Context,
    label: str,
    mine: float,
    path: tuple[str, ...],
    tol: float,
    offset: float = 0.0,
    scale: float = 0.0,
) -> None:
    """Compare a statistic from the dump with its results leaf.

    The check passes (MATCH) if ``|mine - leaf| <= tol max(|leaf|, scale)``.
    A MISMATCH is a defect.

    * ``scale`` is the natural size of the terms: ``mean |terms|`` of a
      mean, the largest R^2 term of a difference of two R^2, 1 for a
      correlation. A different order of the same additions rounds at this
      scale. Without it, a statistic near 0 that is a difference of larger
      numbers gives a false MISMATCH. Example: a Delta R^2 of 7e-5 differs
      from production by about 2e-14 absolute, 3e-10 relative.
    * ``tol`` is a multiple of the round-off of the terms. 1e-12 is about
      10^3 additions of unit round-off, times a margin of 10. 1e-9 applies
      where a least-squares fit or a logarithm is in the computation.
    * With ``scale = 0`` and ``tol = 0``, the comparison is exact.
    * The check adds ``offset`` to ``mine`` first (H2d is a ratio minus 1).

    The floor ``tol x scale`` is at most 1e-9 of a natural scale. This is
    six orders below a real mismatch (a mutation test perturbs by 1e-6).
    """
    leaf = results_leaf(ctx, label, path)
    if leaf is None:
        return
    value = mine + offset
    diff = abs(value - leaf)
    allowed = tol * max(abs(leaf), scale)
    ok = bool(diff <= allowed)
    ctx.rep.say(
        f"  check {label}: dump {value:.12g} vs results {leaf:.12g} "
        f"(|diff| {diff:.2e}, allowed {allowed:.2e} = {tol:g} x max(|leaf|, "
        "scale "
        f"{scale:.3g})): {'MATCH' if ok else 'MISMATCH'}"
    )
    if not ok:
        ctx.rep.defects.append(
            f"{ctx.system} {label}: dump {value!r} vs results {leaf!r}"
        )


def h2a_inputs(ctx: Context) -> dict:
    """Return the H2a(i) inputs from the dump.

    The inputs are the weights at the horizons of at least 1 Lyapunov time
    and the small-error flags. An error is small if the root mean square
    (RMS) errors of CP and PLP are both at most ``linear_regime_rms``.

    Raises
    ------
    NotComputable
        If fewer than two horizons are at least 1 Lyapunov time.
    """
    d, lt = ctx.dump, ctx.lt
    horizons = d["core/horizons"]
    cols = np.flatnonzero(horizons >= lt)
    if cols.size < 2:
        raise NotComputable(
            "fewer than two horizons of at least 1 Lyapunov time"
        )
    rms = float(dig(ctx.cfg, "linear_regime_rms"))
    small = (np.sqrt(d["core/E_C"][:, cols]) <= rms) & (
        np.sqrt(d["core/E_P"][:, cols]) <= rms
    )
    return {
        "cols": cols,
        "horizons": horizons[cols],
        "small": small,
        "w": d["core/w_star"][:, cols],
        "w_a": d["core/w_star_A"][:, cols],
        "w_b": d["core/w_star_B"][:, cols],
    }


def series_h2a_i(ctx: Context) -> list[Series]:
    """Return the H2a(i) series: the median range of ``w`` over horizons.

    The series is the rank score of the median (``psi_sign``) of the range
    over the leading horizons.
    """
    inp = h2a_inputs(ctx)
    ranges, eligible, _ = leading_ranges(inp["w"], inp["small"])
    psi = psi_sign(ranges, eligible)
    check(
        ctx,
        "H2a(i) median range",
        float(np.median(ranges[eligible])),
        ("H2a", "median_range"),
        0.0,
    )
    return [Series(ctx.system, "H2a(i)", "", psi, True, int(eligible.sum()))]


def series_h2a_ii(ctx: Context) -> list[Series]:
    """Return the H2a(ii) partial-correlation series of each part.

    The parts are "zero", "interior" and, if triggered, "one".
    """
    d = ctx.dump
    w_ref = d["core/w_star"][:, ctx.ref]
    lam = d["core/Lambda_bar"] * ctx.lt
    controls = ctx.seed_controls()
    n = len(w_ref)
    zero, one = w_ref == 0.0, w_ref == 1.0
    interior = ~zero & ~one
    parts: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "zero": (zero.astype(float), np.ones(n, bool)),
        "interior": (
            np.log(
                np.where(interior, w_ref, 0.5)
                / (1.0 - np.where(interior, w_ref, 0.5))
            ),
            interior,
        ),
    }
    if (
        20 * int(one.sum()) > n
    ):  # The production rule: strictly more than 5% of the states.
        parts["one"] = (one.astype(float), np.ones(n, bool))
    out = []
    for name, (target, dom) in parts.items():
        try:
            psi, r = psi_partial_corr(target, lam, controls, dom)
        except NotComputable as exc:
            ctx.skip(f"H2a(ii) {name}", str(exc), True)
            continue
        check(
            ctx,
            f"H2a(ii) {name} partial correlation",
            r,
            ("H2a", "part_ii", name, "partial_corr"),
            1e-9,
            scale=1.0,
        )
        out.append(
            Series(ctx.system, "H2a(ii)", name, psi, True, int(dom.sum()))
        )
    return out


def series_h2b_i(ctx: Context) -> list[Series]:
    """Return the H2b(i) series.

    The series is the influence of the mean of the per-state Spearman
    correlation of ``w`` with the noise level.
    """
    levels = np.array(sorted(float(r) for r in dig(ctx.cfg, "noise_levels")))
    library = int(dig(ctx.cfg, "core_library"))
    w = np.column_stack(
        [ctx.dump[f"{ctx.group(r, library)}/w_star_href"] for r in levels]
    )
    spear, n_constant = per_state_spearman(levels, w)
    check(
        ctx,
        "H2b(i) mean per-state Spearman",
        float(spear.mean()),
        ("H2b", "noise", "mean_state_spearman"),
        1e-12,
        scale=float(np.mean(np.abs(spear))),
    )
    check(
        ctx,
        "H2b(i) constant states (scored 0 by the tie convention)",
        float(n_constant),
        ("H2b", "noise", "n_constant_states"),
        0.0,
    )
    return [Series(ctx.system, "H2b(i)", "", psi_mean(spear), True, len(spear))]


def series_h2b_ii(ctx: Context) -> list[Series]:
    """Return the H2b(ii) series.

    The series is the influence of the mean of the paired change of ``w``
    between the two library sizes.
    """
    rho = float(dig(ctx.cfg, "core_noise"))
    low, high = (
        ctx.dump[f"{ctx.group(rho, n)}/w_star_href"] for n in H2B_LIBRARY
    )
    diff = high - low
    check(
        ctx,
        "H2b(ii) mean paired change",
        float(diff.mean()),
        ("H2b", "library_change", "mean_change"),
        1e-12,
        scale=float(np.mean(np.abs(diff))),
    )
    return [Series(ctx.system, "H2b(ii)", "", psi_mean(diff), True, len(diff))]


def series_h3c(ctx: Context) -> list[Series]:
    """Return the H3c series: the ratio influence of the A5 over A4 MSE."""
    a5, a4 = (ctx.dump[f"core/state_mse/{r}"][:, ctx.ref] for r in ("A5", "A4"))
    check(
        ctx,
        "H3c A5/A4 ratio",
        float(a5.mean() / a4.mean()),
        ("H3c", "A5_over_A4_mse"),
        1e-12,
    )
    return [Series(ctx.system, "H3c", "", psi_ratio(a5, a4), True, len(a5))]


def series_h2c(ctx: Context) -> list[Series]:
    """Return the H2c series of the per-state MSE differences.

    The differences are A4 minus A2, and A4 minus the better single
    forecaster. Each series is the influence of the mean.
    """
    mse = {
        r: ctx.dump[f"core/state_mse/{r}"][:, ctx.ref]
        for r in ("A0", "A1", "A2", "A4")
    }
    others = ["A2"]
    try:
        others.append(str(dig(ctx.res, "H2c", "best_single")))
    except Missing as exc:
        ctx.skip("H2c A4-best", str(exc), False)
    out = []
    for other in others:
        if other not in mse:
            ctx.skip(
                f"H2c A4-{other}", f"rule {other} is not a dumped rule", False
            )
            continue
        diff = mse["A4"] - mse[other]
        check(
            ctx,
            f"H2c A4-{other} mean",
            float(diff.mean()),
            ("H2c", f"A4_minus_{other}", "mean"),
            1e-12,
            scale=float(np.mean(np.abs(diff))),
        )
        out.append(
            Series(
                ctx.system,
                "H2c",
                f"A4-{other}",
                psi_mean(diff),
                False,
                len(diff),
            )
        )
    return out


def series_h2d(ctx: Context) -> list[Series]:
    """Return the H2d series: the ratio influence of the A4 over A3 MSE."""
    a4, a3 = (ctx.dump[f"core/state_mse/{r}"][:, ctx.ref] for r in ("A4", "A3"))
    check(
        ctx,
        "H2d A4/A3 - 1",
        float(a4.mean() / a3.mean()),
        ("H2d", "in_distribution_excess"),
        1e-12,
        offset=-1.0,
        scale=float(a4.mean() / a3.mean()),
    )
    return [Series(ctx.system, "H2d", "", psi_ratio(a4, a3), False, len(a4))]


def series_h2e(ctx: Context) -> list[Series]:
    """Return the H2e series, one for each noise level.

    Each series is the rank score of the median change of the error
    correlation between the two library sizes.
    """
    out = []
    for rho in dig(ctx.cfg, "library_sweep_noises"):
        low, high = (
            ctx.dump[f"{ctx.group(float(rho), n)}/err_corr_href"]
            for n in H2E_LIBRARY
        )
        diff = high - low
        check(
            ctx,
            f"H2e rho={rho:g} median change",
            float(np.median(diff)),
            ("H2e", "by_noise", f"{float(rho):g}", "median_change"),
            1e-12,
            scale=float(np.mean(np.abs(diff))),
        )
        out.append(
            Series(
                ctx.system,
                "H2e",
                f"rho={float(rho):g}",
                psi_sign(diff),
                False,
                len(diff),
            )
        )
    return out


def series_qn(ctx: Context) -> list[Series]:
    """Return the Q-N series of the gain in R^2 of the fixed models.

    The function gives one series for each kind (oracle, deployable) and
    target.
    """
    out = []
    for kind in ("oracle", "deployable"):
        for target in QN_TARGETS:
            base = f"qn/{kind}/{target}"
            try:
                y, p3, p4, dom = (
                    ctx.dump[f"{base}/{k}"]
                    for k in ("y", "pred3", "pred4", "domain")
                )
                psi, delta = psi_delta_r2(y, p3, p4, dom)
            except NotComputable as exc:
                ctx.skip(f"Q-N {kind} {target}", str(exc), False)
                continue
            yd = y[dom]
            sst = float(np.sum((yd - yd.mean()) ** 2))
            ss3, ss4 = (
                float(np.sum((yd - p[dom]) ** 2)) / sst for p in (p3, p4)
            )
            # The terms of R^2_4 - R^2_3 = (1 - ss4) - (1 - ss3) are ss3, ss4
            # (fractions of SST) and 1. Their round-off has the size ss/SST,
            # also when both R^2 are near 0. The scale is the largest term.
            r2_size = max(abs(1.0 - ss3), abs(1.0 - ss4), ss3, ss4)
            check(
                ctx,
                f"Q-N {kind} {target} delta R^2",
                delta,
                ("Q-N", kind, target, "delta_r2"),
                1e-12,
                scale=r2_size,
            )
            out.append(
                Series(
                    ctx.system,
                    "Q-N",
                    f"{kind} {target}",
                    psi,
                    False,
                    int(dom.sum()),
                )
            )
    return out


def spearman_tiebreak_interval(
    x: np.ndarray, y: np.ndarray
) -> tuple[float, float]:
    """Return the range of Spearman(x, y) over all tie-breaks of ``x``.

    The extreme orders sort each tied group of ``x`` by ``y``: ascending for
    the maximum, descending for the minimum. By the rearrangement
    inequality, the rank correlation is largest when equal ``x`` have the
    order of ``y``. The ties of ``y`` are real, and they keep mid-ranks.
    """
    out = []
    for sign in (-1.0, 1.0):
        order = np.lexsort((sign * y, x))
        ranks = np.empty(len(x))
        ranks[order] = np.arange(len(x))
        out.append(float(sps.spearmanr(ranks, y).statistic))
    return min(out), max(out)


def h1d_reproduction(
    rho: float,
    leaf: float,
    interval: tuple[float, float] | None,
    allowed: float,
) -> str:
    """Classify an H1d reproduction as ``match``, ``tie_bound`` or ``mismatch``.

    ``match`` means ``|rho - leaf| <= allowed``. ``tie_bound`` means that
    the values differ, but the stored column has ties and the leaf is in
    the tie-break interval. All other cases are ``mismatch``.
    """
    if abs(rho - leaf) <= allowed:
        return "match"
    if interval is not None and interval[0] <= leaf <= interval[1]:
        return "tie_bound"
    return "mismatch"


def check_spearman_ties(
    ctx: Context,
    label: str,
    rho: float,
    proxy: np.ndarray,
    truth: np.ndarray,
    path: tuple[str, ...],
    scale: float,
) -> None:
    """Compare an H1d Spearman correlation with its leaf, with a rule for ties.

    A profile transform such as ``log(N-hat + c)`` can make ties that the
    raw production array does not have. Then the stored column cannot give
    the leaf exactly. If the exact comparison fails and the stored column
    has ties, the leaf is compared with the Spearman interval over all
    tie-breaks. A leaf in the interval is "not computable exactly" (exit 2,
    never a pass). A leaf outside it is a MISMATCH. With no ties, the
    comparison is exact.
    """
    leaf = results_leaf(ctx, label, path)
    if leaf is None:
        return
    allowed = 1e-12 * max(abs(leaf), scale)
    interval = None
    if abs(rho - leaf) > allowed and len(np.unique(proxy)) < len(proxy):
        interval = spearman_tiebreak_interval(proxy, truth)
    verdict = h1d_reproduction(rho, leaf, interval, allowed)
    diff = abs(rho - leaf)
    tail = {
        "match": "MATCH",
        "mismatch": "MISMATCH",
        "tie_bound": "NOT COMPUTABLE EXACTLY (the transform created ties)",
    }[verdict]
    bound = (
        f"; tie-break interval [{interval[0]:.9f}, {interval[1]:.9f}]"
        if interval
        else ""
    )
    ctx.rep.say(
        f"  check {label}: dump {rho:.12g} vs results {leaf:.12g} (|diff| "
        f"{diff:.2e}, "
        f"allowed {allowed:.2e}{bound}): {tail}"
    )
    if verdict == "mismatch":
        ctx.rep.defects.append(
            f"{ctx.system} {label}: dump {rho!r} vs results {leaf!r}"
        )
    elif verdict == "tie_bound":
        ctx.rep.nc(
            f"{ctx.system} {label}",
            f"not computable exactly: the transform created ties; "
            f"leaf within [{interval[0]:.9f}, {interval[1]:.9f}] (dump "
            f"{rho:.9f}, leaf {leaf:.9f})",
        )


def series_h1d(ctx: Context) -> list[Series]:
    """Return the H1d series: the Spearman correlation of each proxy.

    Each deployable proxy, on the first evaluation draw, is compared with
    its oracle value. The proxies are in ``core/profile[:, 0, k]`` through
    strictly increasing transforms: ``log(x/rho)`` for the two seeds,
    ``x steps_per_lyapunov`` for the growth, ``log(x + c)`` for N-hat. These
    transforms keep each rank, tie and Spearman correlation. A finite proxy
    with a profile entry that is not finite (``log 0``) is excluded here,
    but not in production. The tool compares the exclusion counts with the
    results, so that case is a MISMATCH, never silent.

    Raises
    ------
    NotComputable
        If ``core/profile`` does not have the shape ``(n, E, 4)``.
    """
    d = ctx.dump
    profile = d["core/profile"]
    if profile.ndim != 3 or profile.shape[2] != 4:
        raise NotComputable(
            f"core/profile has shape {profile.shape}, not (n, E, 4)"
        )
    out = []
    for name, column, oracle in H1D_ROWS:
        proxy, truth = profile[:, 0, column], d[f"core/{oracle}"]
        keep = np.isfinite(proxy) & np.isfinite(truth)
        try:
            psi, rho = psi_spearman(proxy, truth, keep)
        except NotComputable as exc:
            ctx.skip(f"H1d {name}", str(exc), False)
            continue
        check_spearman_ties(
            ctx,
            f"H1d {name} Spearman",
            rho,
            proxy[keep],
            truth[keep],
            ("H1d", "rows", name, "spearman"),
            scale=1.0 / math.sqrt(int(keep.sum())),
        )
        check(
            ctx,
            f"H1d {name} states excluded as non-finite",
            float((~keep).sum()),
            ("H1d", "rows", name, "n_excluded_nonfinite"),
            0.0,
        )
        out.append(Series(ctx.system, "H1d", name, psi, False, int(keep.sum())))
    return out


def series_h1b(ctx: Context) -> list[Series]:
    """Return the H1b series: the slope influence of the PLP log-error.

    The regressor is the log of the gain times the seed error. The function
    floors ``E_P`` at 1e-12 before the log, and the results count the
    floored states.
    """
    d = ctx.dump
    gain, seed_err, e_p = (
        d["core/g_H_ref"],
        d["core/delta"],
        d["core/E_P"][:, ctx.ref],
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.log(gain * seed_err)
        y = 0.5 * np.log(np.maximum(e_p, 1e-12))
    keep = np.isfinite(x) & np.isfinite(y)
    psi = psi_slope(x, y, keep)
    xc = x[keep] - x[keep].mean()
    slope = float(np.sum(xc * (y[keep] - y[keep].mean())) / np.sum(xc**2))
    check(
        ctx,
        "H1b PLP slope",
        slope,
        ("H1b", "PLP", "slope"),
        1e-9,
        scale=float(np.std(y[keep]) / np.std(x[keep])),
    )
    check(
        ctx,
        "H1b PLP states excluded as non-finite",
        float((~keep).sum()),
        ("H1b", "PLP", "n_excluded_nonfinite"),
        0.0,
    )
    check(
        ctx,
        "H1b PLP states where the floor binds",
        float((e_p[keep] < 1e-12).sum()),
        ("H1b", "PLP", "n_floored"),
        0.0,
    )
    return [Series(ctx.system, "H1b", "PLP", psi, False, int(keep.sum()))]


# The analysis stack against the provenance of the run. The *stack* is the
# Python version, packages, CPU, BLAS library, NumPy SIMD features and
# environment variables that can change the bits of a fit.
STACK_ENV = ("OPENBLAS_CORETYPE", "NPY_DISABLE_CPU_FEATURES")
"""Environment variables that the tool compares between the run and itself."""


def stack_record() -> dict:
    """Return the stack fields of this process.

    The fields come from the same ``lpcstudy.provenance`` functions that the
    run used.
    """
    # Import here: lpcstudy.provenance imports jax, and only this record
    # needs it. The standard modules are local to this function too.
    import os
    import platform

    from lpcstudy import (
        provenance as pv,
    )  # This import loads jax.

    return {
        "python": platform.python_version(),
        "packages": pv._package_versions(),
        "cpu": pv.cpu_record(),
        "blas": pv.blas_record(),
        "numpy_simd": pv.simd_record(),
        "env": {name: os.environ.get(name) for name in pv.ENV_NAMES},
    }


def _usable(block: object, *path: str) -> tuple[object, bool]:
    """Return a provenance field, and True if it is present and not null."""
    node = block
    for key in path:
        if not isinstance(node, dict) or key not in node:
            return None, False
        node = node[key]
    return node, node is not None


def _stack_fields(prov: dict) -> dict[str, tuple[object, bool]]:
    """Return the compared fields of a provenance block.

    The result is ``{name: (value, usable)}``.
    """
    out: dict[str, tuple[object, bool]] = {}
    out["python"] = _usable(prov, "python")
    for pkg in ("numpy", "scipy"):
        out[f"packages.{pkg}"] = _usable(prov, "packages", pkg)
    cpu_ok = (
        isinstance(prov.get("cpu"), dict) and prov["cpu"].get("error") is None
    )
    for key in ("model", "isa"):
        value, ok = _usable(prov, "cpu", key)
        out[f"cpu.{key}"] = (
            tuple(value) if isinstance(value, list) else value,
            ok and cpu_ok,
        )
    blas = prov.get("blas")
    libs = blas.get("libraries") if isinstance(blas, dict) else None
    blas_ok = (
        isinstance(blas, dict)
        and blas.get("error") is None
        and isinstance(libs, list)
        and len(libs) > 0
        and all(isinstance(e, dict) and e.get("error") is None for e in libs)
    )
    out["blas.libraries"] = (
        (
            tuple((e.get("library"), e.get("corename")) for e in libs)
            if isinstance(libs, list)
            else None
        ),
        blas_ok,
    )
    simd = prov.get("numpy_simd")
    found = simd.get("found") if isinstance(simd, dict) else None
    out["numpy_simd.found"] = (
        tuple(found) if isinstance(found, list) else None,
        isinstance(simd, dict)
        and simd.get("error") is None
        and isinstance(found, list),
    )
    env = prov.get("env")
    for (
        name
    ) in (
        STACK_ENV
    ):  # The run records an unset variable as null, so null is a value.
        present = isinstance(env, dict) and name in env
        out[f"env.{name}"] = (env.get(name) if present else None, present)
    return out


def compare_stack(run_prov: dict, own: dict) -> dict:
    """Compare the analysis stack with the provenance of the run, by field.

    A field that is missing, null, or has a non-null ``error`` on one side
    is not the same. An environment variable recorded as null is a value
    (unset). Returns ``{"same": bool, "rows": [(field, run value, own
    value, status)]}``. The status is ``same``, ``different`` or
    ``unusable``.
    """
    a, b = _stack_fields(run_prov), _stack_fields(own)
    rows = []
    for name in a:
        (va, ok_a), (vb, ok_b) = a[name], b[name]
        status = (
            "unusable"
            if not (ok_a and ok_b)
            else ("same" if va == vb else "different")
        )
        rows.append((name, va, vb, status))
    return {"same": all(r[3] == "same" for r in rows), "rows": rows}


def fit_rule(mine: float, leaf: float, same_stack: bool, scale: float) -> str:
    """Return ``match``, ``mismatch`` or ``needs_stack`` for a leaf from a fit.

    On the same stack, the comparison is bitwise. On a different stack, a
    difference of at most ``4e-5 scale`` gives ``needs_stack``: the tool
    cannot judge the bitwise reproduction, and the result is never a pass.
    The bound ``REFIT_TOLERANCE`` is the prior bound for two correct fits.
    A larger difference is a MISMATCH.
    """
    if same_stack:
        return (
            "match" if _bits(float(mine)) == _bits(float(leaf)) else "mismatch"
        )
    return (
        "needs_stack"
        if abs(float(mine) - float(leaf)) <= REFIT_TOLERANCE * scale
        else "mismatch"
    )


def check_fit(
    ctx: Context, label: str, mine: float, path: tuple[str, ...], scale: float
) -> None:
    """Compare a leaf from the production fit with the dump, by ``fit_rule``."""
    leaf = results_leaf(ctx, label, path)
    if leaf is None:
        return
    same = bool(ctx.stack and ctx.stack.get("same"))
    verdict = fit_rule(mine, leaf, same, scale)
    diff = abs(mine - leaf)
    stack_text = (
        "same stack: bitwise"
        if same
        else (
            f"different stack: bound {REFIT_TOLERANCE:g} x {scale:.4g} = "
            f"{REFIT_TOLERANCE * scale:.3g}"
        )
    )
    ctx.rep.say(
        f"  check {label}: dump {mine:.12g} vs results {leaf:.12g} (|diff| "
        f"{diff:.2e}; "
        f"{stack_text}): "
        + {
            "match": "MATCH",
            "mismatch": "MISMATCH",
            "needs_stack": "NOT COMPUTABLE (bitwise reproduction needs the "
            "run's stack)",
        }[verdict]
    )
    if verdict == "mismatch":
        ctx.rep.defects.append(
            f"{ctx.system} {label}: dump {mine!r} vs results {leaf!r}"
        )
    elif verdict == "needs_stack":
        ctx.rep.nc(
            f"{ctx.system} {label}",
            f"bitwise reproduction needs the run's stack (|diff| "
            f"{diff:.2e} is within {REFIT_TOLERANCE:g} x {scale:.4g})",
        )


# H1a and H1c influence series. The H1a series is in the H1a influence
# note, docs/agent/notes/2026-10-14-math-wu0003-ma1.md. The rehearsal plan,
# amendment 6 (items F1 and F2), states the readings.
def production_model(
    log_n: np.ndarray, log_c2: float, exponent: float, log_f2: float
) -> np.ndarray:
    """Return ``log(c^2 n^-b + f^2)``, the power law with a floor.

    The code is a copy of ``analysis._floor_power_law``.
    """
    return np.log(
        np.exp(log_c2) * np.exp(log_n) ** (-exponent) + np.exp(log_f2)
    )


def production_fit(sizes: np.ndarray, medians: np.ndarray) -> np.ndarray:
    """Return the three parameters of the production H1a fit.

    The fit is a copy of ``analysis._fit_seed_law``: ``curve_fit``, the
    trust-region reflective (TRF) method, default tolerances, a 2-point
    Jacobian, and the same initial guess and bounds.

    Raises
    ------
    NotComputable
        If the fit does not converge or has a residual that is not finite.
    """
    log_n = np.log(sizes)
    guess = (
        np.log(medians[0]) + 2 * 0.5 * log_n[0],
        1.0,
        np.log(medians[-1] * 0.5),
    )
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", OptimizeWarning)
            params, _ = curve_fit(
                production_model,
                log_n,
                np.log(medians),
                p0=guess,
                bounds=([-50, H1A_BOUNDS[0], -60], [50, H1A_BOUNDS[1], 10]),
                maxfev=20_000,
            )
    except (RuntimeError, ValueError) as exc:
        raise NotComputable(f"the production fit failed: {exc}") from exc
    return np.asarray(params, dtype=float)


def h1a_fraction(log_n: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return the power-law fraction ``p = e^(a-bx)/(e^(a-bx) + e^c)``."""
    return 1.0 / (1.0 + np.exp(theta[2] - (theta[0] - theta[1] * log_n)))


def h1a_jacobian(log_n: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Return the Jacobian ``(p, -x p, 1 - p)`` of ``log(e^(a-bx) + e^c)``."""
    p = h1a_fraction(log_n, theta)
    return np.column_stack([p, -log_n * p, 1.0 - p])


def h1a_residual(
    log_n: np.ndarray, y: np.ndarray, theta: np.ndarray
) -> np.ndarray:
    """Return the residual ``g(x; theta) - y``, stable through ``logaddexp``."""
    return np.logaddexp(theta[0] - theta[1] * log_n, theta[2]) - y


def h1a_hessian(
    log_n: np.ndarray, y: np.ndarray, theta: np.ndarray, curvature: bool = True
) -> np.ndarray:
    """Return the exact Hessian of ``F = 1/2 sum (g_j - y_j)^2``.

    The Hessian is ``J^T J + sum r_j p_j (1 - p_j) v_j v_j^T``, with
    ``v = (1, -x, -1)`` and ``r_j`` the residuals. ``curvature=False`` drops
    the second term. That is the Gauss-Newton form, which is 24% wrong on a
    pilot cell. Only a mutation test uses it.
    """
    jac = h1a_jacobian(log_n, theta)
    hess = jac.T @ jac
    if curvature:
        p = h1a_fraction(log_n, theta)
        v = np.column_stack([np.ones_like(log_n), -log_n, -np.ones_like(log_n)])
        hess = (
            hess
            + (v * (h1a_residual(log_n, y, theta) * p * (1.0 - p))[:, None]).T
            @ v
        )
    return hess


def h1a_fit_tight(
    log_n: np.ndarray, y: np.ndarray, x0: np.ndarray
) -> np.ndarray:
    """Return the minimizer of the H1a fit to machine precision.

    The fit starts with TRF and the analytic Jacobian (tolerances 1e-15).
    Then Newton steps with the exact Hessian continue until the relative
    step is below 1e-15.

    Raises
    ------
    NotComputable
        If the Hessian of the refit is singular.
    """
    res = least_squares(
        lambda t: h1a_residual(log_n, y, t),
        np.asarray(x0, float),
        jac=lambda t: h1a_jacobian(log_n, t),
        method="trf",
        bounds=(H1A_LO, H1A_HI),
        ftol=1e-15,
        xtol=1e-15,
        gtol=1e-15,
        max_nfev=20_000,
    )
    theta = res.x.copy()
    for _ in range(20):
        grad = h1a_jacobian(log_n, theta).T @ h1a_residual(log_n, y, theta)
        try:
            step = np.linalg.solve(h1a_hessian(log_n, y, theta), grad)
        except np.linalg.LinAlgError as exc:
            raise NotComputable(
                "the Hessian of the refit is singular (the floor or the "
                "exponent "
                "is not identified by the five medians)"
            ) from exc
        theta = theta - step
        if np.max(np.abs(step) / np.maximum(1.0, np.abs(theta))) < 1e-15:
            break
    return theta


def h1a_fit_weights(
    sizes: np.ndarray, medians: np.ndarray, theta: np.ndarray
) -> dict:
    """Return the weights ``A_j = (1/2) [H^-1 J^T]_{b, j}`` of the H1a fit.

    ``A_j`` is the response of ``1/d_fit = b/2`` to ``log m_j``, with
    ``m_j`` the median of column ``j``. The result also has the condition
    number and the smallest eigenvalue of ``H``.

    Raises
    ------
    NotComputable
        If ``lambda_min(H) <= 0`` or ``cond(H) > 1e8``. These conditions are
        hypothesis H-d of the H1a influence note.
    """
    log_n, y = np.log(sizes), np.log(medians)
    hess = h1a_hessian(log_n, y, theta)
    eig = np.linalg.eigvalsh(hess)
    cond = float(np.linalg.cond(hess))
    if not eig[0] > 0.0:
        raise NotComputable(
            f"the Hessian is not positive definite (lambda_min {eig[0]:.3g})"
        )
    if not cond <= HESSIAN_COND_MAX:
        raise NotComputable(
            f"the Hessian is ill conditioned (cond {cond:.3g} > 1e8)"
        )
    weights = 0.5 * np.linalg.solve(hess, h1a_jacobian(log_n, theta).T)[1]
    return {"A": weights, "cond": cond, "lambda_min": float(eig[0])}


def sbg_density(log_values: np.ndarray) -> float:
    """Return the Siddiqui-Bloch-Gastwirth density of the values at the median.

    The bandwidth is the Hall-Sheather value ``h = 0.97157 n^(-1/3)``. The
    density ``g`` is ``1/g = (Q(1/2 + h) - Q(1/2 - h))/(2h)``, with ``Q``
    the default NumPy quantile.

    Raises
    ------
    NotComputable
        If there are fewer than ``H1A_MIN_STATES`` values, or the spread is
        not positive. ``1/2 +- h`` must stay in (0, 1).
    """
    n = len(log_values)
    if n < H1A_MIN_STATES:
        raise NotComputable(
            f"{n} states are too few for the density bandwidth (need "
            f"{H1A_MIN_STATES})"
        )
    h = HALL_SHEATHER * n ** (-1.0 / 3.0)
    high, low = np.quantile(log_values, [0.5 + h, 0.5 - h])
    if not high - low > 0.0:
        raise NotComputable("the density spread of a column is zero")
    return 2.0 * h / float(high - low)


def sign_type(x: np.ndarray, m: np.ndarray) -> np.ndarray:
    """Return ``1/2 - 1{x < m} - 1/2 1{x = m}``.

    This is the influence of a median, times the density ``f`` at the
    median. The value above the median is +1/2.
    """
    return 0.5 - (x < m) - 0.5 * (x == m)


def h1a_psi(
    seed_sq: np.ndarray,
    inverse_dim: np.ndarray,
    medians: np.ndarray,
    mu: float,
    weights: np.ndarray,
    density: np.ndarray,
    ratio: float,
) -> np.ndarray:
    """Return the H1a influence series of the kept states.

    The influence is ``psi_i = [sum_j A_j s_ij/g_j - R (v_i - mu)]/mu``.
    The formula is in section 0 of the H1a influence note.
    """
    return (
        sign_type(seed_sq, medians[None, :]) @ (weights / density)
        - ratio * (inverse_dim - mu)
    ) / mu


def h1a_cell(
    seed_sq: np.ndarray,
    inverse_dim: np.ndarray,
    sizes: np.ndarray,
    ci_scale: float,
    at_bound_leaf: int | None = 0,
    production: Callable = production_fit,
) -> dict:
    """Return the H1a series of one noise level on the kept states.

    The kept states are compacted (the excluded states are removed).

    Raises
    ------
    NotComputable
        With the reason, if one of these holds:

        * the exponent is at a bound (the leaf flag or the new fit)
        * the tight refit differs from the production fit by more than
          ``4e-5 ci_scale``, with ``ci_scale = max(|lo|, |hi|)`` of
          ``ci_inverse_dim`` (the reason gives the difference)
        * ``lambda_min(H) <= 0`` or ``cond(H) > 1e8``
        * a density spread is zero, or there are too few states
        * a column median is not positive and finite.
    """
    medians = np.median(seed_sq, axis=0)
    if not np.all(np.isfinite(medians) & (medians > 0)):
        raise NotComputable("a column median is not positive and finite")
    params = production(sizes, medians)
    two_over_d = float(params[1])
    if (at_bound_leaf or 0) == 1 or min(
        abs(two_over_d - b) for b in H1A_BOUNDS
    ) <= H1A_BOUND_TOL:
        raise NotComputable("exponent at a bound")
    fitted = two_over_d / 2.0
    log_n, y = np.log(sizes), np.log(medians)
    theta = h1a_fit_tight(log_n, y, params)
    diff = abs(theta[1] / 2.0 - fitted)
    if diff > REFIT_TOLERANCE * ci_scale:
        raise NotComputable(
            f"refit differs: |b*/2 - fitted_inverse_dim| = {diff:.3g} > "
            f"{REFIT_TOLERANCE:g} x {ci_scale:.3g}"
        )
    fit = h1a_fit_weights(sizes, medians, theta)
    density = np.array(
        [sbg_density(np.log(seed_sq[:, j])) for j in range(seed_sq.shape[1])]
    )
    mu = float(inverse_dim.mean())
    ratio = fitted / mu
    psi = h1a_psi(seed_sq, inverse_dim, medians, mu, fit["A"], density, ratio)
    return {
        "psi": psi,
        "A": fit["A"],
        "g": density,
        "theta": theta,
        "fitted": fitted,
        "mu": mu,
        "ratio": ratio,
        "cond": fit["cond"],
        "lambda_min": fit["lambda_min"],
        "medians": medians,
        "refit_diff": diff,
    }


def series_h1a(ctx: Context) -> list[Series]:
    """Return the H1a series, one for each noise level.

    The reproduction checks come first. The H1a series are primary, because
    the familywise set includes them.
    """
    d, rep = ctx.dump, ctx.rep
    levels, sizes, inverse_all = (
        d["h1a/noise_levels"],
        d["h1a/n_lib"],
        d["h1a/inverse_dim"],
    )
    raw = {float(r): d[f"h1a/rho={float(r):g}/seed_sq"] for r in levels}
    keep = np.isfinite(inverse_all)
    for sq in raw.values():
        keep &= np.all(np.isfinite(sq), axis=1)
    n_rate, n_keep = len(inverse_all), int(keep.sum())
    inverse = inverse_all[keep]
    shared_before = len(rep.defects)
    check(ctx, "H1a states kept", float(n_keep), ("H1a", "n_states"), 0.0)
    check(
        ctx,
        "H1a states excluded as non-finite",
        float(n_rate - n_keep),
        ("H1a", "n_excluded_nonfinite"),
        0.0,
    )
    nu = n_keep * 2.0**-53
    check(
        ctx,
        "H1a inverse_dim_reference (gamma_n)",
        float(inverse.mean()) if n_keep else float("nan"),
        ("H1a", "inverse_dim_reference"),
        nu / (1.0 - nu),
    )
    if (
        len(rep.defects) > shared_before
    ):  # A shared input does not reproduce, so no H1a reading is made.
        for rho in raw:
            rep.uncomputed.append((f"{ctx.system} H1a rho={rho:g}", True))
        rep.say(
            "  H1a: a shared reproduction check failed; no H1a series is used"
        )
        return []
    out = []
    for rho, sq_all in raw.items():
        g = f"{rho:g}"
        where = f"{ctx.system} H1a rho={g}"
        before = len(rep.defects)
        sq = sq_all[keep]
        medians = (
            np.median(sq, axis=0) if n_keep else np.full(len(sizes), np.nan)
        )
        for j, n_lib in enumerate(sizes):
            check(
                ctx,
                f"H1a rho={g} median_seed_by_n_lib {int(n_lib)}",
                float(np.sqrt(medians[j])),
                ("H1a", "by_noise", g, "median_seed_by_n_lib", str(int(n_lib))),
                0.0,
            )
        got = attempt(rep, where, _h1a_one, ctx, g, sq, inverse, sizes)
        if len(rep.defects) > before:
            rep.uncomputed.append((where, True))
            continue
        if got is None:
            rep.uncomputed.append((where, True))
            continue
        out.append(
            Series(
                ctx.system,
                "H1a",
                f"rho={g}",
                got["psi"],
                True,
                n_keep,
                n_rate=n_rate,
            )
        )
    return out


def _h1a_one(
    ctx: Context, g: str, sq: np.ndarray, inverse: np.ndarray, sizes: np.ndarray
) -> dict:
    """Return the H1a cell of one noise level after its checks.

    The function also prints the fit checks and a line that compares the
    standard errors.

    Raises
    ------
    NotComputable
        If ``ci_inverse_dim`` is not finite and nonzero, or ``h1a_cell``
        raises.
    """
    ci = dig(ctx.res, "H1a", "by_noise", g, "ci_inverse_dim")
    ci_scale = max(abs(float(ci[0])), abs(float(ci[1])))
    if not math.isfinite(ci_scale) or ci_scale == 0.0:
        raise NotComputable(f"ci_inverse_dim not finite and non-zero: {ci}")
    flag = int(
        dig(ctx.res, "H1a", "by_noise", g, "n_exponent_at_bound", "point")
    )
    cell = h1a_cell(sq, inverse, sizes, ci_scale, flag)
    check_fit(
        ctx,
        f"H1a rho={g} fitted_inverse_dim (production fit)",
        cell["fitted"],
        ("H1a", "by_noise", g, "fitted_inverse_dim"),
        ci_scale,
    )
    rci = dig(ctx.res, "H1a", "by_noise", g, "ratio_ci")
    ratio_scale = max(abs(float(rci[0])), abs(float(rci[1])))
    check_fit(
        ctx,
        f"H1a rho={g} ratio",
        cell["ratio"],
        ("H1a", "by_noise", g, "ratio"),
        (
            ratio_scale
            if math.isfinite(ratio_scale) and ratio_scale > 0
            else ci_scale
        ),
    )
    psi, n = cell["psi"], len(cell["psi"])
    se_iid = float(np.std(psi, ddof=1)) / math.sqrt(n)
    se_mbb = math.sqrt(block_variance(psi, 5) / n)
    ref = (float(rci[1]) - float(rci[0])) / 3.92
    ctx.rep.say(
        f"  H1a rho={g}: cond(H) {cell['cond']:.3g}, lambda_min "
        f"{cell['lambda_min']:.3g}, "
        f"refit difference {cell['refit_diff']:.2g}; information: SE_iid of "
        f"psi {se_iid:.4f}, "
        f"SE_MBB5 {se_mbb:.4f} against (hi - lo)/3.92 of ratio_ci {ref:.4f}"
    )
    return cell


def series_h1c(ctx: Context) -> list[Series]:
    """Return the H1c series of PLP and of CP.

    Each series is the rank score of the median of the eligible, finite
    ratios, in time order and compacted.
    """
    d, out = ctx.dump, []
    for name in ("PLP", "CP"):
        ratio, eligible = d[f"h1c/{name}/ratio"], d[
            f"h1c/{name}/eligible"
        ].astype(bool)
        kept = ratio[eligible & np.isfinite(ratio)]
        check(
            ctx,
            f"H1c {name} states kept",
            float(kept.size),
            ("H1c", name, "n_states"),
            0.0,
        )
        check(
            ctx,
            f"H1c {name} ineligible states",
            float((~eligible).sum()),
            ("H1c", name, "n_ineligible_states"),
            0.0,
        )
        check(
            ctx,
            f"H1c {name} states excluded as non-finite",
            float((eligible & ~np.isfinite(ratio)).sum()),
            ("H1c", name, "n_excluded_nonfinite"),
            0.0,
        )
        if kept.size < 10:
            ctx.skip(
                f"H1c {name}",
                f"{kept.size} eligible finite ratios; the "
                "production reports no median below 10",
                False,
            )
            continue
        check(
            ctx,
            f"H1c {name} median ratio",
            float(np.median(kept)),
            ("H1c", name, "median_ratio"),
            0.0,
        )
        out.append(
            Series(
                ctx.system, "H1c", name, psi_sign(kept), False, int(kept.size)
            )
        )
    return out


SERIES_BUILDERS: tuple[tuple[str, Callable[[Context], list[Series]]], ...] = (
    ("H2a(i)", series_h2a_i),
    ("H2a(ii)", series_h2a_ii),
    ("H2b(i)", series_h2b_i),
    ("H2b(ii)", series_h2b_ii),
    ("H3c", series_h3c),
    ("H2c", series_h2c),
    ("H2d", series_h2d),
    ("H2e", series_h2e),
    ("Q-N", series_qn),
    ("H1b", series_h1b),
    ("H1d", series_h1d),
    ("H1a", series_h1a),
    ("H1c", series_h1c),
)
"""Each criterion and the function that builds its influence series."""


# The sections of the report.
def _d1_lines(ctx: Context, series: list[Series]) -> tuple[dict, list[Series]]:
    """Print D1 for one system: the acf of each series and its reading.

    Returns the rows of each series and the primary series that have a row.
    """
    rep = ctx.rep
    rep.say(
        f"D1 influence series and autocorrelation, {ctx.system} "
        f"(P = primary; lags 1 to {LAGS}; rule 0.15 for n <= 500, 0.11 above)"
    )
    rows: dict = {}
    for s in series:
        try:
            lags = acf(s.values)
        except NotComputable as exc:
            rep.nc(f"{ctx.system} {s.name} acf", str(exc))
            rep.uncomputed.append((f"{ctx.system} {s.name}", s.primary))
            continue
        text, cov = acf_reading(s.criterion, float(lags[0]), s.n)
        if s.criterion == "H2a(ii)" and s.part in ("zero", "one"):
            text += "; C7 borrowed (indicator part)"
        rep.say(
            f"  {s.name:28s} n={s.n:5d} domain={s.domain:5d} "
            f"{'P' if s.primary else '-'} "
            + " ".join(f"{a:+.3f}" for a in lags)
        )
        rep.say(
            f"      reading: {text}; P(|acf1| > {acf_threshold(s.n):g} | no "
            "dependence) "
            f"= {lag_zero_false_trigger(s.n):.4f}"
        )
        rows[s.name] = {
            "n": s.n,
            "domain": s.domain,
            "primary": s.primary,
            "acf": lags.tolist(),
            "reading": text,
            "coverage": cov,
        }
        rep.series_log.append(
            {
                "system": ctx.system,
                "name": s.name,
                "n": s.n,
                "n_rate": s.n_rate,
                "primary": s.primary,
                "acf1": float(lags[0]),
                "within": bool(abs(lags[0]) <= acf_threshold(s.n)),
                "fires": None,
            }
        )
    rep.data.setdefault(ctx.system, {})["D1"] = rows
    primaries = [s for s in series if s.primary and s.name in rows]
    if primaries:
        within = sum(
            abs(rows[s.name]["acf"][0]) <= acf_threshold(s.n) for s in primaries
        )
        rep.say(
            f"  primary series with |acf1| within the phi = 0 threshold: "
            f"{within} of {len(primaries)}"
        )
    return rows, primaries


def _d2_lines(
    ctx: Context, series: list[Series], rows: dict, primaries: list[Series]
) -> tuple[list[Series], int, int]:
    """Print D2 for one system: the variance ratios and beta5 of each series.

    Returns the computed primary series, and the counts of them on which
    the ratio rule and the beta5 reading fired.
    """
    rep = ctx.rep
    rep.say(
        f"D2 block-length diagnostics, {ctx.system} (V*(b) exact; A5 rule: "
        f"V*(10)/V*(5) > {RATIO_RULE[0]} or V*(20)/V*(5) > {RATIO_RULE[1]})"
    )
    d2: dict = {}
    fires = beta_fires = 0
    for s in series:
        if s.name not in rows:
            continue
        try:
            summary = variance_summary(s.values)
        except NotComputable as exc:
            rep.nc(f"{ctx.system} {s.name} V*", str(exc))
            rep.uncomputed.append((f"{ctx.system} {s.name} (D2)", s.primary))
            continue
        lags = np.array(rows[s.name]["acf"])
        beta = beta_reading(lags, s.n)
        n_rate = s.n_rate or s.n
        null_rate = UNION_NULL.get(n_rate)
        rate_text = (
            "not tabulated for this n"
            if null_rate is None
            else f"{null_rate:.3f} under no dependence; "
            f"{UNION_STRESS[n_rate]:.3f} at phi = 0.3"
        )
        rep.say(
            f"  {s.name:28s} {'P' if s.primary else '-'} V5 "
            f"{summary['V5']:.4g}  "
            f"V10/V5 {summary['ratio10']:.3f}  V20/V5 {summary['ratio20']:.3f} "
            " "
            f"A5 rule {'FIRES' if summary['fires'] else 'quiet'} (predicted "
            "trigger rate: "
            f"{rate_text})"
        )
        rep.say(
            f"      beta5 {beta['beta5']:.4f} +- {beta['se']:.4f} (phi "
            f"{beta['phi']:+.3f}; "
            f"geometric acf {'holds' if beta['used'] else 'FAILS'}, max gap "
            f"{beta['gap']:.3f} "
            f"vs {2.5 / math.sqrt(s.n):.3f}): "
            + (
                "DESIGN QUESTION (beta5 + 2 SE < 0.8685)"
                if beta["fires"]
                else ("no" if beta["used"] else "not used")
            )
        )
        d2[s.name] = {
            **summary,
            "beta": beta,
            "null_rate": null_rate,
            "primary": s.primary,
        }
        for entry in rep.series_log:
            if entry["system"] == ctx.system and entry["name"] == s.name:
                entry["fires"] = bool(summary["fires"])
        if s.primary:
            fires += summary["fires"]
            beta_fires += beta["fires"]
    rep.data.setdefault(ctx.system, {})["D2"] = d2
    prim = [s for s in primaries if s.name in d2]
    rates = [UNION_NULL.get(s.n_rate or s.n) for s in prim]
    if prim and all(r is not None for r in rates):
        any_rate = 1.0 - float(np.prod([1.0 - r for r in rates]))
        rep.say(
            f"  A5 rule fires on {fires} of {len(prim)} primary series; "
            "predicted P(at least "
            f"one) under no dependence for these n: {any_rate:.3f}"
        )
    elif prim:
        rep.say(
            f"  A5 rule fires on {fires} of {len(prim)} primary series; "
            "predicted rates are "
            "tabulated for n = 300, 500, 1000 only (not tabulated here)"
        )
    rep.say(
        f"  beta5 reading fires on {beta_fires} of {len(prim)} primary series"
    )
    return prim, fires, beta_fires


def _owner_flag_text(
    ctx: Context,
    prim: list[Series],
    fires: int,
    beta_fires: int,
    perm: dict | None,
) -> str:
    """Return the sentence of the D2 owner flag.

    Only the pooled permutation reading decides the flag. The ratio rule
    and beta5 are information.
    """
    rep = ctx.rep
    governing = None if perm is None else bool(perm["fires"])
    gaps = [
        name
        for name, primary in rep.uncomputed
        if primary and name.startswith(ctx.system + " ")
    ]
    if perm is None:
        gaps.append(f"{ctx.system} permutation null")
    gap_text = f"; not computed: {', '.join(gaps)}" if gaps else ""
    info = (
        f"A5 rule fired on {fires} of {len(prim)} primary series, beta5 on "
        f"{beta_fires} of "
        f"{len(prim)}"
    )
    if governing:
        text = (
            "block length 5 is a design question (the pooled permutation "
            "reading fired; it "
            "governs, OF-3; the A5 rule and beta5 are information, not "
            "governing: " + info + ")" + gap_text
        )
    elif not prim:
        text = "not determined (no D2 reading was computed)" + gap_text
    elif governing is None:
        text = (
            "not determined (the governing pooled permutation reading was not "
            "computed; "
            "information, not governing: " + info + ")" + gap_text
        )
    elif fires or beta_fires:
        text = (
            "no design question on the governing reading (the pooled "
            "permutation did not fire); "
            "information, not governing: " + info + gap_text
        )
    elif gaps:
        text = f"no reading fired among the computed readings{gap_text}"
    else:
        text = "no reading fired"
    return text


def section_d1_d2(ctx: Context) -> list[Series]:
    """Print D1, D2 and the block-sensitive label of one system.

    Returns the influence series of the system. The series of each
    criterion covers all states of its split, in time order, and is 0
    outside its domain. Its form follows the statistic: a rank score for a
    median (H2a(i), H2e), and the influence of a partial correlation
    (H2a(ii)), a least-squares slope (H1b), a ratio of means (H3c, H2d), a
    difference of means (H2c, H2b(ii), H2b(i)) or the Q-N gain. D1 reads
    ``acf(1)`` against the threshold and the case value. D2 reads the ratio
    rule, beta_5 and the pooled permutation test, with a trigger at the
    0.99 quantile of the null. Only the permutation reading decides the
    line "D2 owner flag". The block length stays 5. See DEC-0030 item 8
    (block-length rulings) in docs/agent/records/decisions.md.

    The block-sensitive label is for the report only. For each primary part,
    the interval in ``results.json`` is widened about its point estimate by
    ``sqrt(max(1, V*(10)/V*(5)))`` of the series of that part. If the
    production verdict rule gives a different verdict for the widened
    interval, the part is "BLOCK-SENSITIVE". The label changes no
    criterion, verdict, number or exit code.
    """
    rep = ctx.rep
    series: list[Series] = []
    rep.say(
        f"Reproduction of the results statistics from the dump, {ctx.system}"
    )
    for name, builder in SERIES_BUILDERS:
        got = attempt(rep, f"{ctx.system} {name} series", builder, ctx)
        if got:
            series.extend(got)
        else:
            rep.uncomputed.append(
                (f"{ctx.system} {name}", name in PRIMARY_CRITERIA)
            )
    rows, primaries = _d1_lines(ctx, series)
    prim, fires, beta_fires = _d2_lines(ctx, series, rows, primaries)
    perm = attempt(
        rep,
        f"{ctx.system} D2 permutation null",
        _permutation_reading,
        ctx,
        prim,
    )
    rep.data.setdefault(ctx.system, {})["D2_permutation"] = perm
    any_fire = bool(fires or beta_fires or (perm and perm["fires"]))
    governing = None if perm is None else bool(perm["fires"])
    rep.data.setdefault(ctx.system, {})["D2_any_reading_fired"] = any_fire
    # OF-3 in this output text is the owner ruling, DEC-0030 item 8
    # (block-length rulings) in docs/agent/records/decisions.md.
    rep.data[ctx.system]["D2_governing_reading"] = "pooled permutation (OF-3)"
    rep.data[ctx.system]["D2_design_question"] = governing
    text = _owner_flag_text(ctx, prim, fires, beta_fires, perm)
    rep.data[ctx.system]["D2_owner_flag"] = text
    rep.say(
        "  D2 owner flag, " + ctx.system + ": " + text + ctx.option_flag("d2")
    )
    attempt(
        rep,
        f"{ctx.system} block-sensitive label",
        _block_sensitivity_lines,
        ctx,
        series,
    )
    return series


def _permutation_reading(ctx: Context, primaries: list[Series]) -> dict:
    """Return the pooled permutation reading of D2 for one system.

    This reading decides the D2 owner flag.

    Raises
    ------
    NotComputable
        If no primary series is usable, or a block variance is not positive.
    """
    rep = ctx.rep
    usable = []
    for s in primaries:
        try:
            variance_summary(s.values)
            usable.append(s)
        except NotComputable as exc:
            rep.nc(f"{ctx.system} {s.name} permutation null input", str(exc))
    obs, null = permutation_null(
        [s.values for s in usable], ctx.permutations, ctx.rng("d2-permutation")
    )
    q99 = float(np.quantile(null, 0.99))
    p = (1 + int(np.sum(null >= obs))) / (1 + len(null))
    fires = bool(obs > q99)
    rep.say(
        f"  pooled mean log V*(10)/V*(5) over {len(usable)} primary series: "
        f"{obs:+.4f}; "
        f"permutation null ({len(null)} permutations, seed {ctx.seed}) 0.99 "
        "quantile "
        f"{q99:+.4f}, one-sided p {p:.4f}: "
        f"{'DESIGN QUESTION' if fires else 'no'}" + ctx.option_flag("d2")
    )
    return {
        "observed": obs,
        "q99": q99,
        "p": p,
        "fires": fires,
        "n_series": len(usable),
    }


def verdict_leaves(
    s: Series,
) -> tuple[tuple[str, ...], tuple[str, ...], tuple[str, ...]]:
    """Return the results paths of the point, interval and verdict of a part.

    The part is a primary part with a verdict rule.

    Raises
    ------
    NotComputable
        If the series is not a part with a verdict rule (not one of the six
        primary criteria).
    """
    c, part = s.criterion, s.part
    if c == "H2a(i)":
        return (
            ("H2a", "median_range"),
            ("H2a", "range_ci"),
            ("H2a", "part_i_verdict"),
        )
    if c == "H2a(ii)":
        base = ("H2a", "part_ii", part)
        return base + ("partial_corr",), base + ("ci",), base + ("verdict",)
    if c in ("H2b(i)", "H2b(ii)"):
        base, stat = (
            (("H2b", "noise"), "mean_state_spearman")
            if c == "H2b(i)"
            else (("H2b", "library_change"), "mean_change")
        )
        return base + (stat,), base + ("ci",), base + ("verdict",)
    if c == "H3c":
        return ("H3c", "A5_over_A4_mse"), ("H3c", "ci"), ("H3c", "verdict")
    if c == "H1a" and part.startswith("rho="):
        base = ("H1a", "by_noise", part[len("rho=") :])
        return base + ("ratio",), base + ("ratio_ci",), base + ("verdict",)
    raise NotComputable(f"no verdict rule for {s.name}")


def widen_interval(
    point: float, lower: float, upper: float, factor: float
) -> tuple[float, float]:
    """Scale each side of an interval about its point estimate.

    Returns ``point -+ factor x (side length)``.
    """
    return point - factor * (point - lower), point + factor * (upper - point)


def block_sensitivity(ctx: Context, s: Series) -> dict:
    """Find if a wider half-width changes the verdict of a primary part.

    The factor is ``sqrt(max(1, V*(10)/V*(5)))``. The argument is first
    order: the half-width of a block-bootstrap interval of an
    asymptotically linear statistic goes as ``sqrt(V*(b))`` of its
    influence series. The production rule gives the verdict of the
    recorded interval again, and it must equal the recorded verdict. The
    same rule, with the same ``n_states`` (the domain of the part), then
    reads the widened interval. The result is for the report only.

    Raises
    ------
    NotComputable
        If a leaf is absent or not finite, V*(5) is not positive, the part
        has no verdict rule, the point is outside its interval, the
        recomputed verdict differs from the recorded one, or the widened
        verdict is neither the recorded verdict nor inconclusive.
    """
    rule = VERDICT_RULES.get(s.criterion)
    if rule is None:
        raise NotComputable(f"no verdict rule for {s.name}")
    band, closed = rule
    ratio = variance_summary(s.values)["ratio10"]
    factor = math.sqrt(max(1.0, ratio))
    point_path, interval_path, verdict_path = verdict_leaves(s)
    try:
        point = float(dig(ctx.res, *point_path))
        lower, upper = (float(x) for x in dig(ctx.res, *interval_path))
    except (TypeError, ValueError) as exc:
        raise NotComputable(
            f"point or interval of {s.name} is not a number: {exc}"
        ) from exc
    recorded = str(dig(ctx.res, *verdict_path))
    if (
        not math.isfinite(point)
        or math.isnan(lower)
        or math.isnan(upper)
        or lower > upper
    ):
        raise NotComputable(
            f"point {point!r} or interval [{lower!r}, {upper!r}] of {s.name} "
            "is "
            "not usable"
        )
    if (
        not lower <= point <= upper
    ):  # A percentile interval can exclude the point (skewed bootstrap).
        raise NotComputable(
            f"the point estimate {point!r} lies outside its interval "
            f"[{lower!r}, "
            f"{upper!r}] of {s.name}: widening about the point would move the "
            "interval away, so the widening is undefined here"
        )
    base, _ = criterion_verdict(
        point, lower, upper, band, closed, n_states=s.domain
    )
    if base != recorded:
        raise NotComputable(
            f"the verdict recomputed from the interval ({base}) differs from "
            "the "
            f"recorded one ({recorded})"
        )
    wide_lower, wide_upper = widen_interval(point, lower, upper, factor)
    wide, _ = criterion_verdict(
        point, wide_lower, wide_upper, band, closed, n_states=s.domain
    )
    if wide not in (
        base,
        "inconclusive",
    ):  # More variance cannot improve a verdict or change pass to fail.
        raise NotComputable(
            f"the widened verdict ({wide}) is neither the baseline ({base}) "
            "nor "
            "inconclusive: the first-order widening does not apply to this part"
        )
    return {
        "point": point,
        "interval": [lower, upper],
        "ratio10": ratio,
        "factor": factor,
        "verdict": base,
        "widened_interval": [wide_lower, wide_upper],
        "widened_verdict": wide,
        "sensitive": bool(wide != base),
        "reason": None,
    }


def _block_sensitivity_lines(ctx: Context, series: list[Series]) -> None:
    """Print the block-sensitive label of each primary part of one system.

    The label is for the report only.
    """
    rep = ctx.rep
    rep.say(
        f"Block-sensitive label, {ctx.system} (report-only: each primary "
        "interval widened on each "
        "side by sqrt(max(1, V*(10)/V*(5))) of its own series; a verdict that "
        "changes is "
        "BLOCK-SENSITIVE; no criterion, verdict, number or exit code changes)"
    )
    built = {f"{ctx.system} {s.name}" for s in series}
    unbuilt = [
        name
        for name, primary in rep.uncomputed
        if primary
        and name.startswith(ctx.system + " ")
        and name not in built
        and not name.endswith("(D2)")
    ]
    rows: dict[str, dict] = {}
    for s in series:
        if not s.primary:
            continue
        try:
            row = block_sensitivity(ctx, s)
        except NotComputable as exc:
            row = {"sensitive": None, "reason": str(exc)}
            rep.say(f"  {s.name:24s} block sensitivity not computable: {exc}")
        else:
            rep.say(
                f"  {s.name:24s} verdict {row['verdict']:12s} V10/V5 "
                f"{row['ratio10']:.3f} "
                f"widen x{row['factor']:.3f}: [{row['interval'][0]:+.4f}, "
                f"{row['interval'][1]:+.4f}] -> "
                f"[{row['widened_interval'][0]:+.4f}, "
                f"{row['widened_interval'][1]:+.4f}] "
                f"{row['widened_verdict']:12s} "
                + (
                    "BLOCK-SENSITIVE"
                    if row["sensitive"]
                    else "not block-sensitive"
                )
            )
        rows[s.name] = row
    for name in unbuilt:
        reason = (
            "no influence series for this part (listed as not computable above)"
        )
        rep.say(
            f"  {name[len(ctx.system) + 1:]:24s} block sensitivity not "
            f"computable: {reason}"
        )
        rows[name[len(ctx.system) + 1 :]] = {
            "sensitive": None,
            "reason": reason,
        }
    flagged = [n for n, r in rows.items() if r["sensitive"]]
    computable = [n for n, r in rows.items() if r["sensitive"] is not None]
    missing = [n for n, r in rows.items() if r["sensitive"] is None]
    rep.say(
        f"  block-sensitive parts, {ctx.system}: {len(flagged)} of "
        f"{len(computable)} computable "
        "primary parts"
        + (f" ({', '.join(flagged)})" if flagged else "")
        + f"; not computable: {len(missing)}"
        + (f" ({', '.join(missing)})" if missing else "")
        + "; informational, no effect on the exit code"
    )
    rep.data.setdefault(ctx.system, {})["block_sensitivity"] = {
        "rows": rows,
        "sensitive_parts": flagged,
        "n_computable": len(computable),
        "n_not_computable": len(missing),
        "not_computable_parts": missing,
        "exit_code_effect": "none",
    }


def section_d3(ctx: Context) -> None:
    """Print D3: the log-SD of the per-state evaluation MSE of each rule.

    D3 also gives the log-SD of the state part ``V_i(w)``, with no draw
    noise, from the oracle moments. The value of each rule is projected to
    E = 4 evaluation draws. A log-SD above 1.5 means that the C2h and C4h
    rows apply. These rows are the heavy-tail cases of the coverage study.
    """
    rep, d = ctx.rep, ctx.dump
    n_draws = int(d.scalar("meta/n_eval_draws"))
    rep.say(
        f"D3 log-SD of the per-state evaluation MSE at H_ref, {ctx.system} "
        f"(E = {n_draws} evaluation draws; reading: above {LOGSD_RULE} the "
        "C2h/C4h rows apply)"
    )
    e_c, e_p, cross = (d[f"core/{k}"][:, ctx.ref] for k in ("E_C", "E_P", "C"))
    out: dict = {}
    for rule in RULES_LOGSD:
        got = attempt(
            rep,
            f"{ctx.system} D3 {rule}",
            _d3_rule,
            ctx,
            rule,
            n_draws,
            e_c,
            e_p,
            cross,
        )
        if got is not None:
            out[rule] = got
    rep.data.setdefault(ctx.system, {})["D3"] = {"E": n_draws, "rules": out}


def _d3_rule(ctx: Context, rule: str, n_draws: int, e_c, e_p, cross) -> dict:
    """Print and return D3 for one rule.

    The values are the log-SD, its projection to E = 4, and the log-SD of
    the state part.

    Raises
    ------
    NotComputable
        If fewer than two per-state MSE values are positive.
    """
    rep, d = ctx.rep, ctx.dump
    sigma, n_bad = log_sd(d[f"core/state_mse/{rule}"][:, ctx.ref])
    proj = logsd_at_draws(sigma, n_draws)
    reading = (
        "C2h/C4h rows apply"
        if sigma > LOGSD_RULE
        else "C2h/C4h rows do not apply"
    )
    proj_text = (
        f"{proj:.3f}"
        if proj is not None
        else "not defined (log-SD^2 is below psi'(E/2) - psi'(2))"
    )
    state_sd, state_bad = None, None
    try:
        weight = (
            np.zeros(len(e_c))
            if rule == "A1"
            else d[f"core/weight_href/{rule}"]
        )
        state_sd, state_bad = log_sd(hybrid_state_mse(weight, e_c, e_p, cross))
    except NotComputable as exc:
        rep.nc(f"{ctx.system} D3 {rule} state part", str(exc))
    rep.say(
        f"  {rule}: log-SD {sigma:.3f} ({reading}); at E = 4: {proj_text}; "
        f"draw-free state part {fmt(state_sd, 3)}"
        + (f"; {n_bad} non-positive per-state MSE excluded" if n_bad else "")
        + (
            f"; {state_bad} non-positive state-part values excluded"
            if state_bad
            else ""
        )
    )
    return {
        "log_sd": sigma,
        "above_rule": bool(sigma > LOGSD_RULE),
        "log_sd_E4": proj,
        "state_part_log_sd": state_sd,
        "n_nonpositive": n_bad,
        "state_part_n_nonpositive": state_bad,
    }


def _half_arrays(ctx: Context) -> dict:
    """Return the unclipped best weights and the weights at H_ref.

    The values are for the two halves of the draws and for all 200 draws.
    """
    d, ref = ctx.dump, ctx.ref
    mom = {
        t: tuple(d[f"core/{k}{t}"][:, ref] for k in ("E_C", "E_P", "C"))
        for t in ("_A", "_B", "")
    }
    u = {t: unclipped_optimum(*mom[t])[0] for t in mom}
    return {
        "u_a": u["_A"],
        "u_b": u["_B"],
        "u": u[""],
        "w": d["core/w_star"][:, ref],
        "w_a": d["core/w_star_A"][:, ref],
        "w_b": d["core/w_star_B"][:, ref],
    }


def section_d4(ctx: Context) -> None:
    """Print D4: the split-half reliability of ``u``, and the attenuation.

    The unclipped best weight is ``u = (E_P - C)/c``, from draws 1 to 100
    against draws 101 to 200. The report gives:

    * the delta-method attenuation ``A`` of the H2a(ii) interior part, on
      the delta-valid states, with the excluded count
    * the Spearman-Brown value beside it (both overstate the reliability)
    * the indicator reliability of the zero part
    * Spearman(v, Lambda_tilde | Q).
    """
    rep, d = ctx.rep, ctx.dump
    rep.say(
        f"D4 split-half reliability of the unclipped optimum u = (E_P - C)/c, "
        f"{ctx.system} "
        "(draws 1-100 against 101-200; the interior values overstate "
        "reliability: the "
        "excluded near-clip states are the noisiest)"
    )
    out: dict = {}
    h = attempt(rep, f"{ctx.system} D4 inputs", _half_arrays, ctx)
    if h is None:
        return
    controls = ctx.seed_controls()
    lam = d["core/Lambda_bar"] * ctx.lt
    inter = attempt(
        rep,
        f"{ctx.system} D4 interior",
        interior_attenuation,
        h["u_a"],
        h["u_b"],
        h["w"],
        controls,
        lam,
    )
    if inter:
        sb = inter["spearman_brown"]
        rep.say(
            f"  interior: {inter['n_interior']} interior states, "
            f"{inter['n_undefined_halves']} "
            f"without a defined half optimum, {inter['n_excluded_delta']} "
            "excluded as not "
            f"delta-valid (of {inter['n_domain']}); mean v "
            f"{inter['mean_v']:.4g}, var(y~) "
            f"{inter['var_valid']:.4g} (all interior {inter['var_all']:.4g})"
        )
        rep.say(
            f"      delta-method reliability {fmt(inter['reliability'])}, "
            "attenuation A "
            f"{fmt(inter['A'])} (A with the all-interior variance "
            f"{fmt(inter['A_all'])}); "
            f"bias of a partial correlation at the band edge 0.1 (1 - A) = "
            f"{fmt(inter['bias_at_edge'])}"
        )
        rep.say(
            f"      Spearman-Brown: r_AB {fmt(sb['r_ab'])} on {sb['n_states']} "
            "states, "
            f"reliability {fmt(sb['reliability'])}, A {fmt(sb['A'])} "
            "(overstates reliability)"
        )
        rep.say(
            f"      Spearman(v, Lambda_tilde | Q) = "
            f"{fmt(inter['spearman_v_lambda_given_Q'])} "
            "(nonzero: the draw noise is not classical; sign unknown)"
        )
        out["interior"] = inter
    zero = attempt(
        rep,
        f"{ctx.system} D4 zero",
        zero_reliability,
        h["w_a"],
        h["w_b"],
        h["w"],
    )
    if zero:
        rep.say(
            f"  zero: share of w = 0 {zero['share_zero']:.3f}; r_100 = "
            "Cov/Var(200-draw "
            f"indicator) = {fmt(zero['r100'])}; Spearman-Brown reliability "
            f"{fmt(zero['reliability'])}, attenuation sqrt = {fmt(zero['A'])}; "
            "Pearson form: "
            f"r {fmt(zero['pearson_r'])}, reliability "
            f"{fmt(zero['pearson_reliability'])}"
        )
        out["zero"] = zero
    rep.data.setdefault(ctx.system, {})["D4"] = out


def _v4_flag_line(ctx: Context) -> str:
    """Return a sentence on ``v4/extra_href_equal``.

    The flag is True if the second V4 forecast gave the H_ref column of
    production again, bit for bit.
    """
    d = ctx.dump
    if not d.has("v4/extra_href_equal"):
        return (
            "v4/extra_href_equal is not in the dump (2 and 4 LT columns "
            "unverified)"
        )
    equal = bool(d.scalar("v4/extra_href_equal"))
    diff = (
        int(d.scalar("v4/extra_href_diff"))
        if d.has("v4/extra_href_diff")
        else None
    )
    if equal:
        return (
            "extra_href_equal True (the second V4 forecast reproduces the "
            "H_ref column)"
        )
    return (
        f"WARNING extra_href_equal FALSE ({diff} differing H_ref entries): the "
        "2 and 4 LT "
        "columns come from a call that did not reproduce the production H_ref "
        "column"
    )


def _v4_flag_short(ctx: Context) -> str:
    """Return ``extra_href_equal`` in a few words.

    The report prints these words beside each reading that uses the 2 and 4
    LT columns.
    """
    if not ctx.dump.has("v4/extra_href_equal"):
        return "extra_href_equal not in the dump"
    return (
        "extra_href_equal True"
        if bool(ctx.dump.scalar("v4/extra_href_equal"))
        else "EXTRA_HREF_EQUAL FALSE"
    )


def section_d5(ctx: Context) -> None:
    """Print D5: the finite-M bias of the H2a(i) median range, and the V4 check.

    ``Delta_sh = (med r_A + med r_B)/2 - med r_200`` is over all eligible
    test states, and ``B(200) = Delta_sh/(sqrt 2 - 1)`` (order 1/2). The
    order-1 value is printed beside it. The SE comes from the production
    moving-block bootstrap (blocks of 5). The reading compares the bias
    with ``0.1 hw_full``:

    * "below 10%" if and only if ``|B| + 2 SE < 0.1 hw_full``
    * "not below 10%" if and only if ``|B| - 2 SE >= 0.1 hw_full``
    * otherwise "not determined". Row 1 of the uncertainty budget treats it
      as "not below 10%".

    The report also prints the point reading ``|B| > 0.1 hw_full`` and the
    V4 three-level check: the observed order, ``2 m(200)`` and the signed
    mean deviation at H_ref.
    """
    rep = ctx.rep
    rep.say(
        f"D5 finite-M bias of the H2a(i) median range, {ctx.system} "
        "(split-half Richardson, "
        "order 1/2; order 1 printed beside it)"
    )
    out: dict = {}
    inp = attempt(rep, f"{ctx.system} D5 inputs", h2a_inputs, ctx)
    if inp is not None:
        r_full, eligible, leading = leading_ranges(inp["w"], inp["small"])
        r_a, r_b = segment_ranges(inp["w_a"], leading), segment_ranges(
            inp["w_b"], leading
        )
        if not np.all(np.isfinite(r_a[eligible]) & np.isfinite(r_b[eligible])):
            rep.nc(
                f"{ctx.system} D5",
                "a half-draw range is not finite on an eligible state",
            )
        else:
            out = _d5_primary(ctx, r_full, r_a, r_b, eligible)
    out["v4"] = attempt(rep, f"{ctx.system} D5 V4 check", _d5_v4, ctx)
    rep.data.setdefault(ctx.system, {})["D5"] = out


def failure_threshold(n_boot: int, level: float = PRIMARY_LEVEL) -> int:
    """Return the failed-resample count that makes the interval infinite.

    The count is ``floor((B - 1) a) + 1``, with ``a = (1 - level)/2``, as in
    ``statistics.percentile_interval``. At 1 - 0.05/3, it is 5 of 500 and 17
    of 2000. A failed resample goes to the unfavorable tail. The tool does
    not use a bootstrap SE with that many failures for a reading. Its
    resampling distribution is then not one with an interval that the
    criterion calls usable.
    """
    return int(math.floor((n_boot - 1) * (1.0 - level) / 2.0)) + 1


def block_bootstrap_se(
    ctx: Context, tag: str, statistic: Callable[[np.ndarray], float], n: int
) -> tuple[int | None, float | None, int | None]:
    """Return the block length of the run, the bootstrap SE and the failures.

    ``tag`` is ``"D5"`` or ``"D6"``. It names the "not computable" lines and
    the random stream, for example ``make_rng(seed, system,
    "d5-bootstrap")``. A part that is not computable is None, and
    ``attempt`` has counted it.
    """
    rep = ctx.rep
    block = attempt(
        rep,
        f"{ctx.system} {tag} block length",
        lambda: int(dig(ctx.cfg, "bootstrap_block")),
    )
    boot = (
        attempt(
            rep,
            f"{ctx.system} {tag} bootstrap",
            bootstrap_se,
            statistic,
            n,
            ctx.resamples,
            block,
            ctx.rng(f"{tag.lower()}-bootstrap"),
        )
        if block is not None
        else None
    )
    se, failed = boot if boot is not None else (None, None)
    return block, se, failed


def budget_reading(
    ctx: Context,
    bias: float,
    se: float | None,
    failed: int | None,
    ci_path: tuple[str, ...],
    size_key: str,
    kind: str,
) -> dict:
    """Print and return the reading of a finite-M bias against ``0.1 hw_full``.

    D5 and D6 use this reading. It has three values: "below 10%", "not
    below 10%" and "not determined".

    Raises
    ------
    NotComputable
        If the SE is not available, the failed resamples reach
        ``failure_threshold``, or the interval of the criterion is absent or
        not finite. An interval at ``(-inf, inf)`` from failed resamples
        must never read "below 10%".
    """
    if se is None or failed is None:
        raise NotComputable(
            "the bootstrap SE is not available, so there is no reading"
        )
    limit_failed = failure_threshold(ctx.resamples)
    if failed >= limit_failed:
        raise NotComputable(
            f"{failed} of {ctx.resamples} bootstrap resamples failed (the "
            f"production interval is infinite from {limit_failed}); the SE is "
            "not used for a reading"
        )
    ci = dig(ctx.res, *ci_path)
    lo, hi = float(ci[0]), float(ci[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise NotComputable(
            f"half-width not finite: interval [{lo}, {hi}] of "
            f"{'/'.join(ci_path)}; no reading"
        )
    hw = (hi - lo) / 2.0
    hw_full, how = full_halfwidth(hw, ctx.cfg, size_key)
    limit = 0.1 * hw_full
    reading = three_way_reading(bias, se, limit)
    point = "above" if abs(bias) > limit else "not above"
    row1 = (
        "may be stated below 10%"
        if reading == "below 10%"
        else "stays 'not below 10%' (PF-5: 'not determined' is treated as "
        "not below)"
    )
    ctx.rep.say(
        f"  hw (pilot or run) {hw:.5f}; hw_full {hw_full:.5f} ({how}); "
        f"0.1 hw_full {limit:.5f}"
    )
    ctx.rep.say(
        f"  reading: {reading}; point reading |B| {point} 0.1 hw_full; budget "
        f"row 1 {row1}" + ctx.option_flag(kind)
    )
    return {
        "hw": hw,
        "hw_full": hw_full,
        "hw_full_how": how,
        "limit": limit,
        "reading": reading,
        "point_reading": point,
    }


def _d5_primary(ctx: Context, r_full, r_a, r_b, eligible) -> dict:
    """Print and return D5 for the H2a(i) median range.

    The values are the split-half shift, its bootstrap SE and the reading.
    """
    rep = ctx.rep
    n = len(r_full)
    med = lambda r: float(np.median(r[eligible]))  # noqa: E731
    shift = split_half_shift(med(r_a), med(r_b), med(r_full))
    bias = RICHARDSON * shift
    out: dict = {
        "n_eligible": int(eligible.sum()),
        "delta_sh": shift,
        "bias_order_half": bias,
        "bias_order_one": shift,
    }
    rep.say(
        f"  eligible states {int(eligible.sum())} of {n}; med r_A "
        f"{med(r_a):.5f}, med r_B "
        f"{med(r_b):.5f}, med r_200 {med(r_full):.5f}"
    )

    def stat(idx: np.ndarray) -> float:
        """Return the order-1/2 bias on one resample of the state indices."""
        rows = idx[eligible[idx]]
        if rows.size == 0:
            return float("nan")
        return RICHARDSON * split_half_shift(
            *(float(np.median(r[rows])) for r in (r_a, r_b, r_full))
        )

    check(
        ctx,
        "H2a(i) median range (D5 input)",
        med(r_full),
        ("H2a", "median_range"),
        0.0,
    )
    block, se, failed = block_bootstrap_se(ctx, "D5", stat, n)
    rep.say(
        f"  Delta_sh {shift:+.5f}; B(200) order 1/2 {bias:+.5f}; order 1 "
        f"{shift:+.5f}; "
        f"SE {fmt(se, 4)} ({failed} failed of {ctx.resamples} resamples, block "
        f"{block}, "
        f"seed {ctx.seed})" + ctx.option_flag("d5")
    )
    out.update(se=se, n_failed=failed)
    got = attempt(
        rep,
        f"{ctx.system} D5 reading",
        budget_reading,
        ctx,
        bias,
        se,
        failed,
        ("H2a", "range_ci"),
        "n_test",
        "d5",
    )
    if got is not None:
        out.update(got)
    return out


def _d5_v4(ctx: Context) -> dict:
    """Print and return the V4 three-level check at 1, 2 and 4 LT.

    The check uses the first states of the test split. LT is one Lyapunov
    time (30 steps). The check reports, for each M, the signed mean
    deviation and the median half-width. If three draw counts make a chain
    with ratio 4, it also reports the observed order of the shifts.

    Raises
    ------
    NotComputable
        If a V4 horizon is not among the core horizons or fewer than two V4
        states are eligible.
    """
    rep, d = ctx.rep, ctx.dump
    rep.say(
        "  V4 three-level check (first states of the test split, 1, 2 and 4 LT)"
    )
    rep.say("    " + _v4_flag_line(ctx))
    levels, w_hat, dev, half = (
        d[f"v4/{k}"] for k in ("M", "w_hat", "signed_dev", "half_width")
    )
    horizons = d["v4/horizons"]
    n_v4 = w_hat.shape[1]
    core_h = d["core/horizons"]
    try:
        cols = [int(np.flatnonzero(core_h == h)[0]) for h in horizons]
    except IndexError:
        raise NotComputable(
            "a V4 horizon is not among the core horizons"
        ) from None
    rms = float(dig(ctx.cfg, "linear_regime_rms"))
    small = np.column_stack(
        [
            (np.sqrt(d["core/E_C"][:n_v4, c]) <= rms)
            & (np.sqrt(d["core/E_P"][:n_v4, c]) <= rms)
            for c in cols
        ]
    )
    leading = np.cumprod(small, axis=1).astype(bool)
    eligible = leading.sum(axis=1) >= 2
    if eligible.sum() < 2:
        raise NotComputable(f"{int(eligible.sum())} eligible V4 states")
    order = np.argsort(levels)
    levels = levels[order]
    ranges = [segment_ranges(w_hat[i], leading)[eligible] for i in order]
    med = [float(np.median(r)) for r in ranges]
    out: dict = {
        "M": levels.tolist(),
        "n_v4": n_v4,
        "n_eligible": int(eligible.sum()),
        "extra_href_equal": (
            bool(d.scalar("v4/extra_href_equal"))
            if d.has("v4/extra_href_equal")
            else None
        ),
        "median_half_width": {},
    }
    dev_mean = {
        int(m): float(np.mean(dev[order[i], :, 0]))
        for i, m in enumerate(levels)
    }
    out["signed_mean_dev_href"] = dev_mean
    rep.say(
        "    signed mean of w_M - w_ref at H_ref by M: "
        + ", ".join(f"M={m}: {v:+.5f}" for m, v in dev_mean.items())
    )
    has_40 = n_v4 >= 40
    for i, m in enumerate(levels):
        hw_all = float(np.median(half[order[i], :, 0]))
        hw_first = float(np.median(half[order[i], :40, 0])) if has_40 else None
        out["median_half_width"][int(m)] = {"all": hw_all, "first_40": hw_first}
    rep.say(
        f"    median half-width at H_ref over all {n_v4} V4 states: "
        + ", ".join(
            f"M={m}: {out['median_half_width'][int(m)]['all']:.5f}"
            for m in levels
        )
    )
    if has_40:
        rep.say(
            "    pilot-equivalent V4 (median over the first 40 V4 states; "
            "never pooled with a "
            "pilot V4): "
            + ", ".join(
                f"M={m}: {out['median_half_width'][int(m)]['first_40']:.5f}"
                for m in levels
            )
        )
    else:
        rep.nc(
            f"{ctx.system} D5 pilot-equivalent V4",
            f"only {n_v4} V4 states; the median over the first 40 needs 40",
        )
    if len(levels) < 3:
        rep.nc(
            f"{ctx.system} D5 V4 order",
            f"{len(levels)} draw counts; the check needs three",
        )
        return out
    m_a, m_b, m_c = (int(x) for x in levels[-3:])
    if m_b / m_a != 4 or m_c / m_b != 4:
        rep.nc(
            f"{ctx.system} D5 V4 order",
            f"draw counts {m_a}, {m_b}, {m_c} are not a ratio-4 " "chain",
        )
        return out
    s = {
        k: med[len(levels) - 3 + j] - med[-1] for j, k in enumerate(("a", "b"))
    }
    p, note = v4_order(s["a"], s["b"])
    shift_b = 2.0 * s["b"]
    rep.say(
        f"    m({m_a}) {s['a']:+.5f}, m({m_b}) {s['b']:+.5f} (shifts of the "
        "median range "
        f"against M = {m_c}); observed order {fmt(p)} ({note}); B_V4({m_b}) = "
        f"2 m({m_b}) = "
        f"{shift_b:+.5f} (order 1/2) [uses the 2 and 4 LT columns; "
        f"{_v4_flag_short(ctx)}]"
    )
    out.update(
        shift_a=s["a"],
        shift_b=s["b"],
        order=p,
        order_note=note,
        bias_v4=shift_b,
    )
    return out


def weight_bin_mask(
    w: np.ndarray, lo: float, hi: float, lo_closed: bool, hi_closed: bool
) -> np.ndarray:
    """Return the mask of the states of ``w`` in one bin.

    ``lo_closed`` and ``hi_closed`` say if each edge is in the bin.
    """
    return ((w >= lo) if lo_closed else (w > lo)) & (
        (w <= hi) if hi_closed else (w < hi)
    )


def f_b_by_bin(
    w: np.ndarray, u: np.ndarray, u_a: np.ndarray, u_b: np.ndarray
) -> dict:
    """Return ``f_b`` and the clip-bias bound of one cell.

    The report prints the bound as "WU-0008 bound". ``u`` is the unclipped
    best weight of the 200 draws, ``s_i = |u_A - u_B|/2`` comes from the
    halves, and the clipped weight ``w`` selects one of five bins. A state
    is near a bound if ``min(|u|, |1 - u|) <= 2 s``. There are two forms,
    for each bin and for the cell: with the ``s_i`` of each state, and with
    ``s_bin = sqrt(mean(s_i^2))`` of the bin of the state. The larger
    ``f_b`` governs. The bound is ``|bias| <= 0.40 (1/n) sum_near s``, with
    ``n`` the states with a defined ``u`` and ``s`` (the smaller, so
    stricter, denominator). The result has the larger bound of the two
    forms. States with an undefined (NaN) ``u`` are excluded from each
    fraction and counted (``n_undefined``).

    Raises
    ------
    NotComputable
        If no state has a defined unclipped optimum.
    """
    ok = np.isfinite(u) & np.isfinite(u_a) & np.isfinite(u_b)
    s_i = np.where(ok, np.abs(u_a - u_b) / 2.0, 0.0)
    u_ok = np.where(ok, u, 0.5)
    near_state = ok & near_clip(u_ok, s_i)
    s_pool = np.zeros(len(w))
    out: dict = {
        "n_undefined": int((~ok).sum()),
        "n_defined": int(ok.sum()),
        "bins": {},
    }
    for label, lo, hi, lo_closed, hi_closed in WEIGHT_BINS:
        sel = ok & weight_bin_mask(w, lo, hi, lo_closed, hi_closed)
        row: dict = {
            "n": int(sel.sum()),
            "s_bin": None,
            "f_b_state": None,
            "f_b_pooled": None,
            "f_b": None,
            "governs": None,
        }
        if sel.any():
            s_bin = float(np.sqrt(np.mean(s_i[sel] ** 2)))
            s_pool[sel] = s_bin
            f_state = float(near_state[sel].mean())
            f_pool = float(near_clip(u_ok[sel], s_bin).mean())
            row.update(
                s_bin=s_bin,
                f_b_state=f_state,
                f_b_pooled=f_pool,
                f_b=max(f_state, f_pool),
                governs="s_bin" if f_pool > f_state else "s_i",
            )
        out["bins"][label] = row
    if not ok.any():
        raise NotComputable("no state has a defined unclipped optimum")
    near_pool = ok & near_clip(u_ok, s_pool)
    f_state, f_pool = float(near_state[ok].mean()), float(near_pool[ok].mean())
    n = int(ok.sum())
    bound_state = 0.40 * float(s_i[near_state].sum()) / n
    bound_pool = 0.40 * float(s_pool[near_pool].sum()) / n
    out.update(
        f_b_state=f_state,
        f_b_pooled=f_pool,
        f_b=max(f_state, f_pool),
        governs="s_bin" if f_pool > f_state else "s_i",
        bound_state=bound_state,
        bound_pooled=bound_pool,
        bound=max(bound_state, bound_pool),
    )
    return out


def _d6_cells(ctx: Context, rho: float) -> dict:
    """Return the unclipped best weights and weights of the two H2b(ii) cells.

    The function computes them again from the dumped moments. A rebuilt
    weight that differs from ``w_star_href`` is a defect.
    """
    d, cells = ctx.dump, {}
    for n_lib in H2B_LIBRARY:
        g = ctx.group(rho, n_lib)
        mom = {
            t: tuple(d[f"{g}/{k}{t}"] for k in ("E_C", "E_P", "C"))
            for t in ("_A", "_B", "")
        }
        u = [unclipped_optimum(*mom[t])[0] for t in ("_A", "_B", "")]
        w = {t: weight_from_moments(*mom[t]) for t in mom}
        if not np.array_equal(w[""], d[f"{g}/w_star_href"]):
            ctx.rep.defect(
                f"{ctx.system} D6 {g}: the weight rebuilt from the dumped "
                "moments "
                "differs from w_star_href"
            )
        cells[n_lib] = {
            "u_a": u[0],
            "u_b": u[1],
            "u": u[2],
            "w_a": w["_A"],
            "w_b": w["_B"],
            "w": w[""],
        }
    return cells


def section_d6(ctx: Context) -> None:
    """Print D6: the H2b(ii) bias, and ``f_b`` of the two library cells.

    The bias comes from split-half Richardson extrapolation on the paired
    change. The bound for the paired change is the sum of the bounds of the
    two cells, with no credit for cancellation.
    """
    rep = ctx.rep
    rep.say(
        f"D6 H2b(ii) clip-boundary bias, {ctx.system} (split-half Richardson "
        "on the mean "
        "paired change of the library cells; f_b = share within 2 s of a clip "
        "bound)"
    )
    out: dict = {}
    rep.data.setdefault(ctx.system, {})["D6"] = out
    rho = attempt(
        rep,
        f"{ctx.system} D6 core noise",
        lambda: float(dig(ctx.cfg, "core_noise")),
    )
    cells = (
        attempt(rep, f"{ctx.system} D6 inputs", _d6_cells, ctx, rho)
        if rho is not None
        else None
    )
    if cells is None:
        return
    lo, hi = H2B_LIBRARY
    change = {k: cells[hi][k] - cells[lo][k] for k in ("w_a", "w_b", "w")}
    n = len(change["w"])
    shift = split_half_shift(
        float(change["w_a"].mean()),
        float(change["w_b"].mean()),
        float(change["w"].mean()),
    )
    bias = RICHARDSON * shift
    out.update(
        n_states=n, delta_sh=shift, bias_order_half=bias, bias_order_one=shift
    )
    mean_change = float(change["w"].mean())
    check(
        ctx,
        "H2b(ii) mean change (D6 input)",
        mean_change,
        ("H2b", "library_change", "mean_change"),
        1e-12,
        scale=float(np.mean(np.abs(change["w"]))),
    )
    block, se, failed = block_bootstrap_se(
        ctx,
        "D6",
        lambda idx: RICHARDSON
        * split_half_shift(
            *(float(change[k][idx].mean()) for k in ("w_a", "w_b", "w"))
        ),
        n,
    )
    out.update(se=se, n_failed=failed)
    rep.say(
        f"  {n} sweep states; Delta_sh {shift:+.5f}; B order 1/2 {bias:+.5f}; "
        f"order 1 {shift:+.5f};"
        f" SE {fmt(se, 4)} ({failed} failed of {ctx.resamples}, block {block}, "
        f"seed {ctx.seed})" + ctx.option_flag("d6")
    )
    got = attempt(
        rep,
        f"{ctx.system} D6 reading",
        budget_reading,
        ctx,
        bias,
        se,
        failed,
        ("H2b", "library_change", "ci"),
        "n_test_sweep",
        "d6",
    )
    if got is not None:
        out.update(got)
    fb: dict = {}
    for n_lib in H2B_LIBRARY:
        c = cells[n_lib]
        row = attempt(
            rep,
            f"{ctx.system} D6 f_b n_lib {n_lib}",
            f_b_by_bin,
            c["w"],
            c["u"],
            c["u_a"],
            c["u_b"],
        )
        if row is None:
            continue
        fb[n_lib] = row
        rep.say(
            f"  n_lib {n_lib}: f_b {row['f_b']:.3f} (s_i "
            f"{row['f_b_state']:.3f}, s_bin "
            f"{row['f_b_pooled']:.3f}; {row['governs']} governs; "
            f"{row['n_undefined']} states "
            f"with an undefined half optimum); |bias| <= 0.40 (1/n) sum_near s "
            "= "
            f"{row['bound']:.5f}"
        )
        rep.say(
            "      by w bin (n, s_bin, f_b with s_i, with s_bin): "
            + "; ".join(
                f"[{k}] {v['n']}, {fmt(v['s_bin'], 3)}, "
                f"{fmt(v['f_b_state'], 3)}, "
                f"{fmt(v['f_b_pooled'], 3)}"
                for k, v in row["bins"].items()
            )
        )
    out["f_b"] = fb
    if len(fb) == len(H2B_LIBRARY):
        paired = sum(fb[n_lib]["bound"] for n_lib in H2B_LIBRARY)
        out["bound_paired"] = paired
        rep.say(
            f"  WU-0008 bound for the paired change: {paired:.5f} = the sum of "
            "the two cells' "
            "bounds (no cancellation credited)"
        )
    else:
        rep.nc(
            f"{ctx.system} D6 paired bound", "a cell's f_b is not computable"
        )


# C4: the Levenberg-Marquardt readings (section M6 of the mathematics note).
def _band(above, late, nodec, iters) -> dict:
    """Return one C4 band: the four ranges of a system and noise level."""
    return {"above": above, "late": late, "nodec": nodec, "iters": iters}


LM_BANDS: dict[str, dict[float, dict]] = {
    "lorenz63": {
        0.005: _band((0.0099, 0.041), (0.011, 0.043), 1e-4, (6, 8)),
        0.01: _band((0.011, 0.047), (0.012, 0.049), 1e-4, (6, 8)),
        0.02: _band((0.015, 0.066), (0.017, 0.070), 1e-4, (7, 9)),
        0.05: _band((0.019, 0.092), (0.024, 0.105), 1e-4, (7, 9)),
    },
    "rossler": {
        0.005: _band((0.0004, 0.0023), (0.0005, 0.0034), 1e-4, (6, 8)),
        0.01: _band((0.0005, 0.0021), (0.0009, 0.0045), 1e-4, (7, 9)),
        0.02: _band((0.0006, 0.0027), (0.0014, 0.0065), 6.7e-4, (7, 9)),
        0.05: _band((0.0006, 0.0031), (0.0035, 0.014), 1.3e-3, (7, 9)),
    },
    "chua": {
        0.005: _band((0.0017, 0.016), (0.0042, 0.021), 1e-4, (5, 7)),
        0.01: _band((0.0012, 0.0093), (0.0047, 0.019), 1e-4, (5, 7)),
        0.02: _band((0.0027, 0.013), (0.0097, 0.044), 1e-4, (5, 7)),
        0.05: _band((0.0059, 0.029), (0.026, 0.113), 1e-4, (5, 7)),
    },
}
"""Pilot bands of the oracle kind, by system and noise level rho.

The bands are in section M6 of the mathematics note, "Pilot bands".
``fraction_above_chi2`` and ``fraction_late_progress`` are ``(lo, hi)``.
``fraction_no_decrease`` is an upper end. ``median_iterations`` is
``(lo, hi)``.
"""
CHI2_REFERENCE_TAIL = 0.001
"""Chi-square tail beyond the threshold of ``fraction_above_chi2``.

The tail is that of the reference law (dimensionless).
"""
POISSON_LEVEL = 0.99
"""Level of the Poisson interval for the counts of the eval kind."""


def lm_band_for(system: str, rho: float, preset: str) -> dict:
    """Return the band of a system and rho for a pilot or full-preset run.

    For the full preset, the upper ends are those of the pilot. The lower
    ends are 0.0005 (``fraction_above_chi2``) and 0
    (``fraction_late_progress``). ``median_iterations`` is at most the pilot
    value + 1, with no lower end.

    Raises
    ------
    NotComputable
        For a preset other than ``pilot`` and ``full``, or a system or rho
        without a band.
    """
    if preset not in ("pilot", "full"):
        raise NotComputable(
            f"the C4 bands are defined for the pilot and full presets, not "
            f"{preset!r}"
        )
    row = LM_BANDS.get(system, {}).get(float(rho))
    if row is None:
        raise NotComputable(f"no C4 band for system {system!r} at rho {rho:g}")
    if preset == "pilot":
        return dict(row)
    return {
        "above": (0.0005, row["above"][1]),
        "late": (0.0, row["late"][1]),
        "nodec": row["nodec"],
        "iters": (0.0, row["iters"][1] + 1),
    }


def poisson_count_interval(
    n: int, lo: float, hi: float, level: float = POISSON_LEVEL
) -> tuple[float, float]:
    """Return the 99% Poisson interval of a count out of ``n``.

    The fraction of the count is in ``[lo, hi]``. The interval is
    ``[ppf((1 - level)/2, n lo), ppf((1 + level)/2, n hi)]``. The lower
    end is 0 if ``lo`` is 0.
    """
    # Import here: only this function uses it.
    from scipy.stats import poisson

    low = 0.0 if lo <= 0 else float(poisson.ppf((1.0 - level) / 2.0, n * lo))
    return low, float(poisson.ppf((1.0 + level) / 2.0, n * hi))


def chi2_relation(
    median_over_rho2: float, f_above: float, n: int, dof: int = 4
) -> dict:
    """Check if ``|median c/rho^2 - Q| <= 4 SE_iid``.

    Here ``Q = chi2.ppf(0.5/(1 - (f - 0.001)), dof)`` and ``SE_iid =
    sqrt(0.25/n)/chi2.pdf(Q, dof)``. The fraction ``f - 0.001`` is above the
    law. See section M6 of the mathematics note.

    Raises
    ------
    NotComputable
        If the fraction above the law is not below 1/2.
    """
    # Import here: only this function uses it.
    from scipy.stats import chi2

    pi = f_above - CHI2_REFERENCE_TAIL
    if not pi < 0.5:
        raise NotComputable(
            f"fraction_above_chi2 {f_above} gives a share {pi:.3g} above the "
            "law: "
            "the relation's quantile 0.5/(1 - share) exists only for a share "
            "below 1/2"
        )
    predicted = float(chi2.ppf(0.5 / (1.0 - pi), dof))
    se = math.sqrt(0.25 / n) / float(chi2.pdf(predicted, dof))
    diff = median_over_rho2 - predicted
    return {
        "predicted": predicted,
        "se_iid": se,
        "diff": diff,
        "z": diff / se,
        "ok": bool(abs(diff) <= 4.0 * se),
    }


def _bits(x: object) -> object:
    """Return a float as its IEEE bit pattern, and other values unchanged.

    With bit patterns, 0.0 and -0.0 differ, and NaN equals NaN.
    """
    # Import here: only this function uses it.
    import struct

    return struct.pack(">d", x) if isinstance(x, float) else x


def lm_leaves(node: object, prefix: str = "") -> dict[str, object]:
    """Flatten an ``lm`` summary to ``{path: leaf}``, floats as bit patterns."""
    if isinstance(node, dict):
        out: dict[str, object] = {}
        for key, value in node.items():
            out.update(lm_leaves(value, f"{prefix}/{key}"))
        return out
    return {prefix: _bits(node)}


def nlib_exact_check(cells: dict) -> tuple[list[str], list[str]]:
    """Make sure that the library-sweep cells of one rho have equal summaries.

    The ``lm`` summaries must be bitwise equal across N_lib. The LM fit
    reads the observation, not the library, so these cells
    (``base|rho=<g>|n_lib=<n>|sweep``) must agree exactly. Returns
    ``(checked groups, defects)``. A defect names the rho, the two sizes
    and the first path that differs.
    """
    # Import here: only this function uses it.
    import re

    groups: dict[str, list[tuple[int, dict]]] = {}
    for key, cell in cells.items():
        m = re.fullmatch(r"base\|rho=([^|]+)\|n_lib=(\d+)\|sweep", key)
        if m and isinstance(cell, dict) and "lm" in cell:
            groups.setdefault(m.group(1), []).append(
                (int(m.group(2)), cell["lm"])
            )
    checked, defects = [], []
    for rho, members in sorted(groups.items()):
        if len(members) < 2:
            continue  # One library size has nothing to compare with.
        members.sort(key=lambda item: item[0])
        ref_n, ref = members[0]
        ref_leaves = lm_leaves(ref)
        checked.append(
            f"rho={rho}: n_lib {', '.join(str(n) for n, _ in members)}"
        )
        for n, lm in members[1:]:
            leaves = lm_leaves(lm)
            if leaves.keys() != ref_leaves.keys():
                defects.append(
                    f"rho={rho}: the lm summary of n_lib {n} has other keys "
                    "than n_lib "
                    f"{ref_n}"
                )
                continue
            for path, value in leaves.items():
                if value != ref_leaves[path]:
                    defects.append(
                        f"rho={rho}: lm{path} differs between n_lib {ref_n} "
                        f"and {n}"
                    )
                    break
    return checked, defects


def nlib_expected_cells(cells: dict, cfg: dict) -> tuple[list[str], list[str]]:
    """Return the library-sweep cells that the configuration expects and lacks.

    The expected cells are ``base|rho=<g>|n_lib=<n>|sweep`` for
    ``library_sweep_noises`` x ``library_sizes``. The exception is
    ``(core noise, core library)``, the core cell. It pools three splits
    and the eval draws, so the check does not compare it. Returns
    ``(absent, by_design)``:

    * one sentence for each expected cell that is missing or has no ``lm``
      summary
    * the rho values with fewer than two expected library sizes. These have
      nothing to compare, and the report states them, not skips them.
    """
    core_noise, core_library = float(dig(cfg, "core_noise")), int(
        dig(cfg, "core_library")
    )
    sizes = [int(n) for n in dig(cfg, "library_sizes")]
    absent, by_design = [], []
    for rho in dig(cfg, "library_sweep_noises"):
        rho = float(rho)
        wanted = [
            n for n in sizes if not (rho == core_noise and n == core_library)
        ]
        if len(wanted) < 2:
            by_design.append(f"rho={rho:g}")
        for n in wanted:
            key = f"base|rho={rho:g}|n_lib={n}|sweep"
            if key not in cells:
                absent.append(f"expected cell {key} is absent")
            elif "lm" not in cells[key]:
                absent.append(f"expected cell {key} has no lm summary")
    return absent, by_design


def section_c4(rep: Report, system: str, sysres: dict, cfg: dict) -> None:
    """Print C4: the LM readings of one system.

    The readings are the bands of section M6 of the mathematics note, the
    chi-square relation, and the N_lib check. A *finding* is a value
    outside a band or the relation. The report gives findings, and they are
    never a failure. If the bitwise N_lib check fails, it gives a DEFECT
    line (exit 1).
    """
    rep.say(
        f"C4 Levenberg-Marquardt readings, {system} (bands of note M6; a value "
        "outside is a "
        "FINDING, not a failure)"
    )
    preset = cfg.get("name")
    cells = dig(sysres, "handling", "cells")
    core_noise, library = float(dig(cfg, "core_noise")), int(
        dig(cfg, "core_library")
    )
    targets = [
        (f"base|rho={core_noise:g}|n_lib={library}|core", core_noise)
    ] + [
        (f"base|rho={float(r):g}|n_lib={library}|sweep", float(r))
        for r in dig(cfg, "noise_levels")
        if float(r) != core_noise
    ]
    out: dict = {"cells": {}, "findings": [], "nlib": {}}
    n_find, skipped_eval = 0, 0
    for key, rho in targets:
        if key not in cells or "lm" not in cells[key]:
            rep.nc(f"{system} C4 {key}", "the cell or its lm summary is absent")
            continue
        try:
            band = lm_band_for(system, rho, preset)
        except NotComputable as exc:
            rep.nc(f"{system} C4 {key}", str(exc))
            continue
        for kind in ("oracle", "eval"):
            lm = cells[key]["lm"].get("by_kind", {}).get(kind)
            if lm is None:
                rep.nc(f"{system} C4 {key} {kind}", "no by_kind summary")
                continue
            n = lm.get("n_estimates")
            required = kind == "oracle" or key.endswith("|core")
            if not n:
                if required:
                    rep.nc(
                        f"{system} C4 {key} {kind}",
                        "n_estimates is "
                        + ("absent" if n is None else "0")
                        + ": a required kind has no estimates",
                    )
                else:
                    skipped_eval += 1
                continue
            missing = [
                k
                for k in (
                    "median_residual",
                    "fraction_above_chi2",
                    "fraction_late_progress",
                    "fraction_no_decrease",
                    "median_iterations",
                    "noise",
                    "gof_dof",
                )
                if lm.get(k) is None
            ]
            if missing:
                rep.nc(
                    f"{system} C4 {key} {kind}",
                    f"lm leaves null or absent: {', '.join(missing)}",
                )
                continue
            res = _c4_cell(rep, system, key, kind, lm, band)
            n_find += res["n_findings"]
            out["cells"][f"{key}/{kind}"] = res
    out["n_findings"] = n_find
    if skipped_eval:
        rep.say(
            f"  eval kind of the {skipped_eval} sweep cell(s): not part of the "
            "design "
            "(n_estimates 0), skipped"
        )
    checked, defects = nlib_exact_check(cells)
    absent, by_design = attempt(
        rep, f"{system} C4 N_lib check", nlib_expected_cells, cells, cfg
    ) or ([], [])
    for text in absent:
        rep.nc(f"{system} C4 N_lib check", text)
    for text in by_design:
        rep.say(
            f"  N_lib check ({text}): one library size by design, nothing to "
            "compare"
        )
    out["nlib"] = {"groups": checked, "defects": defects, "absent": absent}
    if not checked and not by_design and not absent:
        rep.nc(
            f"{system} C4 N_lib check",
            "no library-sweep cells with an lm summary",
        )
    for text in checked:
        rep.say(
            f"  N_lib check ({text}): lm summaries bitwise "
            + (
                "equal"
                if not any(d.startswith(text.split(":")[0]) for d in defects)
                else "DIFFER"
            )
        )
    for text in defects:
        rep.defect(
            f"{system} C4 N_lib: {text} (the LM does not read the library)",
            label="DEFECT",
        )
    rep.say(
        f"  {n_find} finding(s) in the bands and the relation (information; "
        "exit code unaffected)"
    )
    rep.data.setdefault(system, {})["C4"] = out


def _c4_cell(
    rep: Report, system: str, key: str, kind: str, lm: dict, band: dict
) -> dict:
    """Print and return C4 for one cell and kind.

    The values are the band readings and the chi-square relation. For the
    eval kind, the fractions other than the iterations are read as counts
    against a 99% Poisson interval.
    """
    n, rho = int(lm["n_estimates"]), float(lm["noise"])
    median_c = float(lm["median_residual"]) / rho**2
    rows = {
        "fraction_above_chi2": ("above", float(lm["fraction_above_chi2"])),
        "fraction_late_progress": ("late", float(lm["fraction_late_progress"])),
        "fraction_no_decrease": ("nodec", float(lm["fraction_no_decrease"])),
        "median_iterations": ("iters", float(lm["median_iterations"])),
    }
    findings, lines = [], []
    for name, (bkey, value) in rows.items():
        b = band[bkey]
        if bkey == "nodec":
            lo, hi = 0.0, float(b)
        else:
            lo, hi = float(b[0]), float(b[1])
        how = f"[{lo:g}, {hi:g}]"
        if kind == "eval" and bkey != "iters":
            c_lo, c_hi = poisson_count_interval(n, lo, hi)
            count = round(value * n)
            ok = c_lo <= count <= c_hi
            how += (
                f" -> count {count} in 99% Poisson [{c_lo:g}, {c_hi:g}] of {n}"
            )
        else:
            ok = lo <= value <= hi
        lines.append(
            f"      {name} {value:.5g} vs {how}: "
            f"{'in band' if ok else 'FINDING (outside)'}"
        )
        if not ok:
            findings.append(
                f"{system} {key} {kind} {name} {value:.5g} outside {how}"
            )
    rel = None
    try:
        rel = chi2_relation(
            median_c, float(lm["fraction_above_chi2"]), n, int(lm["gof_dof"])
        )
    except NotComputable as exc:
        rep.nc(f"{system} C4 {key} {kind} relation", str(exc))
    if rel is not None:
        lines.append(
            f"      relation: median c/rho^2 {median_c:.4f} vs Q "
            f"{rel['predicted']:.4f} "
            f"(SE_iid {rel['se_iid']:.4f}, z {rel['z']:+.2f}): "
            + ("within 4 SE" if rel["ok"] else "FINDING (outside 4 SE)")
        )
        if not rel["ok"]:
            findings.append(
                f"{system} {key} {kind} median c/rho^2 {median_c:.4f} vs "
                f"{rel['predicted']:.4f}"
            )
    rep.say(f"  {key} [{kind}] n={n}, median c/rho^2 {median_c:.4f}")
    for line in lines:
        rep.say(line)
    for text in findings:
        rep.findings.append(text)
    return {
        "n": n,
        "median_c_over_rho2": median_c,
        "relation": rel,
        "findings": findings,
        "n_findings": len(findings),
    }


# The driver.
def run_level_lines(rep: Report) -> None:
    """Print D1 and D2 over the whole run.

    D1 reads ``|acf(1)|`` of each series. D2 reads if the ratio rule fired
    on at least one primary series. With no dependence, the predicted
    probability of at least one trigger is ``1 - prod(1 - r_i)`` over the
    primary series, with the tabulated rates for n = 300, 500 and 1000. It
    is 0.97 for the 18 primary series of the pilot, and 0.83 for the full
    preset. Each sentence is about the computed series only. The report
    names each series that it did not compute. No sentence says "every
    series" or "none fired" about a set with gaps.
    """
    log = rep.series_log
    rep.say("Run level (all systems)")
    gaps = [name for name, _ in rep.uncomputed]
    gaps_primary = [name for name, primary in rep.uncomputed if primary]
    gap_text = (
        ("; not computed, so not read here: " + ", ".join(gaps)) if gaps else ""
    )
    if not log:
        rep.nc(
            "run-level D1 and D2", "no series had an autocorrelation" + gap_text
        )
        rep.data["run_level"] = {"n_series": 0, "uncomputed": gaps}
        return
    within = [e for e in log if e["within"]]
    prim = [e for e in log if e["primary"]]
    prim_within = [e for e in prim if e["within"]]
    outside = [
        f"{e['system']} {e['name']} ({e['acf1']:+.3f})"
        for e in log
        if not e["within"]
    ]
    scope = "computed series" if gaps else "series"
    rep.say(
        f"  D1: |acf(1)| within its threshold for {len(within)} of {len(log)} "
        "computed series "
        f"({len(prim_within)} of {len(prim)} primary): "
        + (
            f"every one of the {len(log)} computed series is within (the phi = "
            "0 rows apply to "
            f"these {scope} only)"
            if not outside
            else "NOT every computed series is within: " + "; ".join(outside)
        )
        + gap_text
    )
    p_any = None
    if prim:
        p_any = 1.0 - float(
            np.prod([1.0 - lag_zero_false_trigger(e["n"]) for e in prim])
        )
        rep.say(
            f"      predicted P(some |acf(1)| of these {len(prim)} primary "
            "series above its "
            f"threshold) under no dependence: {p_any:.3f}"
        )
    fired = [e for e in prim if e["fires"]]
    known = [e for e in prim if e["fires"] is not None]
    rates = [UNION_NULL.get(e.get("n_rate") or e["n"]) for e in known]
    if known and all(r is not None for r in rates):
        predicted = 1.0 - float(np.prod([1.0 - r for r in rates]))
        pred_text = f"{predicted:.3f}"
    else:
        predicted, pred_text = None, "not tabulated for these n"
    if not known:
        rep.nc(
            "run-level D2",
            "0 of 0 primary series were computed; no statement on the A5 rule"
            + gap_text,
        )
        verdict_text = "no statement (no primary series computed)"
    else:
        expected = len(known) + len(gaps_primary)
        verdict_text = (
            f"the A5 rule fired on {len(fired)} of the {len(known)} computed "
            "primary "
            f"series ({len(known)} computed of {expected} expected; at least "
            "one "
            f"fired: {'yes' if fired else 'no'}"
            + (
                f"; primary series not computed: {', '.join(gaps_primary)})"
                if gaps_primary
                else ")"
            )
        )
    rep.say(
        f"  D2: {verdict_text}; predicted P(at least one) under no dependence "
        "for these "
        f"{len(known)} series {pred_text} (18 primaries: 0.97 pilot, 0.83 "
        "full; with H1a, 24 series: "
        "0.993 and 0.91)"
    )
    rep.data["run_level"] = {
        "n_series": len(log),
        "n_within": len(within),
        "n_primary": len(prim),
        "n_primary_within": len(prim_within),
        "n_fired": len(fired),
        "n_primary_known": len(known),
        "predicted_at_least_one": predicted,
        "at_least_one_fired": bool(fired),
        "uncomputed": gaps,
        "predicted_acf_any": p_any,
    }
    governing_line(rep)
    block_sensitive_line(rep)


def governing_line(rep: Report) -> None:
    """Print the run-level line of the D2 reading that decides the flag.

    That reading is the pooled permutation test of each system.
    """
    perms = {
        k: v["D2_permutation"]
        for k, v in rep.data.items()
        if isinstance(v, dict) and "D2_permutation" in v
    }
    done = {k: v for k, v in perms.items() if v}
    fired = [k for k, v in done.items() if v["fires"]]
    missing = [k for k, v in perms.items() if not v]
    smallest = min(
        (v["p"] for v in done.values() if v.get("p") is not None), default=None
    )
    if fired:
        answer = (
            "YES, block length 5 is a design question ("
            + ", ".join(fired)
            + ")"
        )
    elif done:
        answer = "no" + (" among the computed systems" if missing else "")
    else:
        answer = "not determined (no system had a pooled permutation reading)"
    rep.say(
        f"  D2 governing reading (pooled permutation, OF-3; the A5 rule and "
        "beta5 above are "
        f"information): fired on {len(fired)} of {len(done)} computed system(s)"
        + (
            f", smallest one-sided p {smallest:.4f} (trigger: the 0.99 "
            "quantile of the null)"
            if smallest is not None
            else ""
        )
        + f"; block length 5 is a design question: {answer}"
        + (f"; not computed: {', '.join(missing)}" if missing else "")
    )
    rep.data["run_level"]["d2_governing"] = {
        "reading": "pooled permutation (OF-3)",
        "n_systems_computed": len(done),
        "fired_systems": fired,
        "not_computed_systems": missing,
        "smallest_p": smallest,
        "design_question": (True if fired else (False if done else None)),
    }


def block_sensitive_line(rep: Report) -> None:
    """Print the run-level line of the block-sensitive label.

    The label is for the report only, and it has no effect on the exit code.
    """
    log = [
        (system, name, row["sensitive"])
        for system, v in rep.data.items()
        if isinstance(v, dict) and "block_sensitivity" in v
        for name, row in v["block_sensitivity"]["rows"].items()
    ]
    flagged = [f"{system} {name}" for system, name, state in log if state]
    missing = [
        f"{system} {name}" for system, name, state in log if state is None
    ]
    n_computable = sum(state is not None for _, _, state in log)
    rep.say(
        f"  Block-sensitive primary verdicts (report-only; widening by "
        "sqrt(max(1, V*(10)/V*(5))) "
        f"would change them; informational, no effect on the exit code): "
        f"{len(flagged)} of "
        f"{n_computable} computable primary parts"
        + (": " + "; ".join(flagged) if flagged else "")
        + f"; not computable: {len(missing)}"
        + (": " + "; ".join(missing) if missing else "")
    )
    rep.data["run_level"]["block_sensitive"] = {
        "parts": flagged,
        "n_computable": n_computable,
        "n_not_computable": len(missing),
        "not_computable_parts": missing,
        "exit_code_effect": "none",
    }


def check_provenance(ctx: Context, seed_id: str) -> None:
    """Make sure that the dump belongs to this run.

    ``meta/seed_id`` must be present, agree with the id of the run, and be
    ``DEV-n``. Otherwise the tool refuses the run. A ``meta/system`` or
    ``meta/preset`` that differs from the results is a defect (MISMATCH).

    Raises
    ------
    Refused
        If the seed id of the dump is missing, differs from that of the run,
        or is not a development id.
    """
    for key, expected in (
        ("meta/system", ctx.system),
        ("meta/preset", ctx.cfg.get("name")),
    ):
        if not ctx.dump.has(key):
            ctx.rep.nc(
                f"{ctx.system} dump provenance",
                f"array {key!r} is not in {ctx.dump.source}",
            )
        elif str(ctx.dump.scalar(key)) != str(expected):
            ctx.rep.defect(
                f"{ctx.system}: {key} is {ctx.dump.scalar(key)!r} in the dump "
                "but "
                f"{expected!r} in results.json (the dump is not this run's)"
            )
    if not ctx.dump.has("meta/seed_id"):
        raise Refused(
            f"refused: the dump of {ctx.system} records no seed id "
            f"({ctx.dump.source})"
        )
    dump_id = str(ctx.dump.scalar("meta/seed_id"))
    if dump_id != seed_id or not is_dev_id(dump_id):
        raise Refused(
            f"refused: the dump of {ctx.system} records seed id {dump_id!r} "
            "but the run "
            f"records {seed_id!r} (all recorded ids must agree and be DEV-n)"
        )


# Names from the shared module, exported again here. The test file
# test_tools_rehearsal_common.py checks that each one is the shared object.
is_dev_id = common.is_dev_id
run_seed_id = common.run_seed_id
make_label = common.make_label
find_results = common.find_results
load_results = common.load_results


def run(
    results_path: Path,
    states_dir: Path | None = None,
    systems: Sequence[str] | None = None,
    seed: int = TOOL_SEED,
    resamples: int = DEFAULT_RESAMPLES,
    permutations: int = DEFAULT_PERMUTATIONS,
    rep: Report | None = None,
) -> Report:
    """Build the full report of one run.

    If the caller gives ``rep``, the report goes into it, so the caller
    keeps the report also after a crash.

    Raises
    ------
    NotComputable
        If the results file is unreadable.
    Refused
        If a recorded seed id is not a development id or the recorded ids
        disagree.
    """
    path, results, seed_id = load_results(results_path)
    cfg, prov = results["config"], results["provenance"]
    folder = states_dir if states_dir is not None else path.parent / "states"
    rep = rep if rep is not None else Report()
    options = {
        "seed": seed,
        "resamples": resamples,
        "permutations": permutations,
        "default": bool(
            (seed, resamples, permutations)
            == (TOOL_SEED, DEFAULT_RESAMPLES, DEFAULT_PERMUTATIONS)
        ),
    }
    rep.say(make_label(seed_id))
    rep.say(
        "rehearsal_diagnostics (WU-0003.8): D1 to D6; needs owner review "
        "before freeze "
        "(statistics feeding the block-length and M decisions)"
    )
    rep.say(
        f"NOTICE: every reading below is computed with tool seed {seed} "
        "(a literal scratch seed, not a development or confirmatory seed), "
        f"{resamples} bootstrap resamples and {permutations} permutations"
        + ("" if options["default"] else " -- NON-DEFAULT OPTIONS")
        + f" (defaults: seed {TOOL_SEED}, 2000, 1000). Rerunning with other "
        "--seed, --resamples or --permutations to change a reading is not "
        "allowed; the seed and the options are an owner question (review R9)."
    )
    rep.say(
        f"run: {path}; preset {cfg.get('name')}; commit "
        f"{prov.get('commit', 'not recorded')}"
    )
    rep.data["label"] = make_label(seed_id)
    rep.data["options"] = options
    stack = attempt(
        rep, "analysis stack", lambda: compare_stack(prov, stack_record())
    )
    if stack is None:
        stack = {"same": False, "rows": []}
    rep.say(
        "Analysis stack against the run's provenance (a7): "
        + (
            "SAME stack (fit-derived leaves are reproduced bitwise)"
            if stack["same"]
            else "DIFFERENT stack (fit-derived leaves: within 4e-5 s is not "
            "computable, beyond is a MISMATCH)"
        )
    )
    for name, run_value, own_value, status in stack["rows"]:
        rep.say(f"  {name}: run {run_value!r}; here {own_value!r}: {status}")
    rep.data["stack"] = {
        "same": stack["same"],
        "rows": [
            list(r[:1]) + [str(r[1]), str(r[2]), r[3]] for r in stack["rows"]
        ],
    }
    all_systems = list(results.get("systems", {}))
    chosen = [s for s in all_systems if systems is None or s in systems]
    for wanted in systems or ():
        if wanted not in all_systems:
            rep.nc(f"system {wanted}", "not in results.json")
    for system in chosen:
        rep.say("")
        rep.say(f"=== {system} ===")
        attempt(
            rep,
            f"{system} C4",
            section_c4,
            rep,
            system,
            results["systems"][system],
            cfg,
        )
        file = folder / f"{system}.npz"
        if not file.is_file():
            rep.nc(
                f"{system} (D1 to D6)",
                f"{file} not found (run without --states-dump?)",
            )
            continue
        dump = None
        try:
            dump = Dump.load(file)
            schema = dump.scalar("meta/schema")
            if schema not in SCHEMAS:
                rep.nc(
                    f"{system} (D1 to D6)",
                    f"schema {schema!r} is not one of {SCHEMAS}",
                )
                continue
            ctx = Context(
                system,
                dump,
                results["systems"][system],
                cfg,
                rep,
                seed,
                resamples,
                permutations,
                stack,
            )
            check_provenance(ctx, seed_id)
            section_d1_d2(ctx)
            for name, section in (
                ("D3", section_d3),
                ("D4", section_d4),
                ("D5", section_d5),
                ("D6", section_d6),
            ):
                attempt(rep, f"{system} {name}", section, ctx)
        except Refused:
            raise
        except NotComputable as exc:
            rep.nc(f"{system} (D1 to D6)", str(exc))
        except (
            Exception
        ) as exc:  # noqa: BLE001  (for example a corrupt archive: exit 2)
            rep.internal(f"{system} (D1 to D6)", exc)
        finally:
            if dump is not None:
                dump.close()
    rep.say("")
    run_level_lines(rep)
    rep.say("")
    rep.say("Summary")
    if rep.incomplete:
        rep.say(
            f"  not computable: {len(rep.incomplete)} item(s) (listed above); "
            "never skipped"
        )
        named = [
            name
            for name, _ in rep.uncomputed
            if any(
                name.endswith(c) or f" {c} " in f" {name} " or f" {c}" in name
                for c in NAMED_WHEN_MISSING
            )
        ]
        if named:
            rep.say(
                f"  not computable by name: {', '.join(named)}. Without them "
                "the rehearsal "
                "cannot say whether the phi = 0 or the phi = 0.3 coverage "
                "applies to the H1a "
                "interval (nor to H1c's); D1 and D2 say nothing about those "
                "intervals."
            )
    if rep.findings:
        rep.say(
            f"  C4 findings: {len(rep.findings)} reading(s) outside a band or "
            "the relation "
            "(information for the owner; not a failure)"
        )
    if rep.defects:
        rep.say(f"  MISMATCH: {len(rep.defects)} item(s) (listed above)")
    if not options["default"]:
        rep.say(
            f"  NON-DEFAULT OPTION: seed {seed}, resamples {resamples}, "
            "permutations "
            f"{permutations} (defaults {TOOL_SEED}, {DEFAULT_RESAMPLES}, "
            f"{DEFAULT_PERMUTATIONS}); this report is not the rehearsal record "
            "(plan "
            "amendment 5, E8)"
        )
    return rep


_json_ready = common.json_ready


def main(argv: list[str] | None = None) -> int:
    """Run the command-line tool and return the exit code."""
    ap = argparse.ArgumentParser(
        description="Rehearsal diagnostics D1 to D6 from ``results.json`` and "
        "the per-state dump (WU-0003.8)."
    )
    ap.add_argument(
        "run", type=Path, help="results.json, or the directory that holds it"
    )
    ap.add_argument(
        "--states", type=Path, default=None, help="folder of <system>.npz dumps"
    )
    ap.add_argument(
        "--systems", nargs="+", default=None, help="restrict to these systems"
    )
    ap.add_argument(
        "--json", type=Path, default=None, help="write the numbers to this file"
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=TOOL_SEED,
        help=f"seed of the tool's bootstrap and permutations "
        f"(default {TOOL_SEED})",
    )
    ap.add_argument(
        "--resamples",
        type=int,
        default=DEFAULT_RESAMPLES,
        help="D5/D6 bootstrap resamples",
    )
    ap.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help="D2 permutations",
    )
    args = ap.parse_args(argv)
    if args.resamples < 2 or args.permutations < 2:
        print(
            "rehearsal_diagnostics: error: --resamples and --permutations need "
            "at least 2",
            file=sys.stderr,
        )
        return EXIT_INCOMPLETE
    rep = Report()
    try:
        run(
            args.run,
            args.states,
            args.systems,
            args.seed,
            args.resamples,
            args.permutations,
            rep=rep,
        )
    except (
        NotComputable
    ) as exc:  # Unreadable input or a refused run: trust nothing more.
        print(f"rehearsal_diagnostics: error: {exc}", file=sys.stderr)
        return EXIT_INCOMPLETE
    except Exception as exc:  # noqa: BLE001
        # Keep the report and exit 2, never with the MISMATCH code.
        rep.internal("run", exc)
        rep.say("INTERNAL ERROR: the report above is partial; exit 2")
    print("\n".join(rep.lines))
    code = rep.exit_code()
    if args.json is not None:
        try:
            args.json.write_text(json.dumps(_json_ready(rep.data), indent=1))
        except (
            OSError,
            TypeError,
            ValueError,
        ) as exc:  # Exit 2, unless a MISMATCH already gives exit 1.
            print(
                f"rehearsal_diagnostics: error: cannot write {args.json}: "
                f"{type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            code = code if code == EXIT_MISMATCH else EXIT_INCOMPLETE
    return code


if __name__ == "__main__":
    sys.exit(main())
