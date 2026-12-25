#!/usr/bin/env python3
"""Compare two ``results.json`` files under the reproducibility tiers.

The study must be repeatable. A second run of the same experiment, on a
different computer or on a GPU instead of a CPU, must give the same answer.
Bitwise equality across devices is not possible, because a different device
can add the terms of a floating-point sum in a different order. Thus the plan
defines five *reproducibility tiers*, from the strictest to the loosest: T0,
T1, T2, T3 and TD. See section A6 (reproducibility tiers) in
docs/archive/records/work/WU-0003-dev-rehearsal.md. Items 1 to 5 of plan
amendment 2 in the same file refine section A6. The owner's statement of the
rules is DEC-0028 (reproducibility tolerance declaration) in
docs/agent/records/decisions.md.

For a pair of finished runs, the tool selects the tier from the digests and
the platform facts that the runs recorded. Then it compares each number of
the two files with the tolerance of that tier. It computes no statistic of the
study. The report has the label DEVELOPMENT.

Terms and symbols:

* A *leaf* is one value at the bottom of the results tree. A path of keys
  names it.
* A *chain* is the family of computations that a leaf depends on. The chains
  ``cp``, ``oracle``, ``dynamics`` and ``fixture`` use no trained network.
  The chain ``network`` uses one.
* A *digest* is a SHA-256 fingerprint of an array.
* REF is the reference run and NEW is the new run. ``d`` is the difference
  of a leaf between the two runs. ``ref`` is the value of the leaf in REF.
* ``hw`` is the half-width of the reference interval of a leaf.
* LM is the Levenberg-Marquardt refinement of the state estimates.
* A quantity of interest (QoI) is a reported statistic.
* W and U are the whitening and unwhitening matrices of the latent states.
* K is the number of regimes of the fitted allocation rule.

``tools/compare_pilot.py`` supplies the flattening of a results tree into
leaves, and the rule table that gives the chain of each leaf. This module
imports it, and it imports nothing from ``lpcstudy``. The GPU
reproducibility test ``tests/gpu/test_reproducibility.py`` calls
``compare_trees`` and ``render``.

The tolerance and verdict-comparison code has a confirmatory use (CSQ2). The
owner ratified its rules: see DEC-0030 (owner rulings on the rehearsal and the
comparison tools) and DEC-0032 item B9 in docs/agent/records/decisions.md.
Each tolerance below is quoted from the plan, and the tool sets none. Where
the plan is silent, the tool uses the strict reading where possible. The
section "Readings that the plan leaves open" marks the looser owner readings.

Usage::

    python3 -I tools/compare_runs.py REF NEW [--tol-other X] [--show N]
        [--all] [--allow-not-computed] [--td-only] [--tags]

``REF`` and ``NEW`` are ``results.json`` files, or run directories that
contain one. The tool does not change either input. It writes only its report,
to standard output.

Tier selection (section A6 and amendment 2, item 1)
---------------------------------------------------
The selection is mechanical. It uses the ``context`` leaves of each system,
and the ``provenance`` block for the device:

* **TD** if one of these leaves differs: ``state_mean_digest``,
  ``lambda_max``, ``interval``, ``start_state`` (main or estimator),
  ``main_digest`` or ``estimator_digest``. Then the data differ, so the two
  runs are different realizations.
* Else **T2** if ``whiten_digest`` or ``unwhiten_digest`` (W or U) differs.
  A ``cov_digest`` difference together with one of them also counts. A
  ``cov_digest`` difference alone, with W and U equal, matches no tier of
  section A6. Then the tier is undetermined (exit 2). This is an owner
  reading, because the LM bands of T2 are looser than those of T1.
* Else **T3** if a weight digest differs (``estimators/*/weights_digest``,
  ``validation/estimators/*/weights_digest``, ``fitted/allocator_digest``).
* Else **T0** if the host (platform and CPU model), the device (backend,
  kind, count) and ``LPC_THREADS`` are all equal. Else **T1**: one of these
  facts differs. If a run does not record one of these facts, the tier is
  undetermined.
* The pair gets the highest tier of all systems: TD over T2 over T3 over T1
  over T0.
* If a run does not have a selecting leaf, or the two leaf sets differ, the
  tier is undetermined. Then the tool applies no tolerance, and the exit code
  is 2. The tool checks each group of leaves on both runs: each of the six
  triggers (``start_state`` with both parts), the three W and U digests,
  ``allocator_digest``, at least one validation estimator digest, and the
  top-level estimator digests.

Tolerances of a pair (section A6 and amendment 2, items 2 to 5)
---------------------------------------------------------------
* **T0, CPU:** every leaf is bitwise equal (IEEE bytes). Timing (keys
  ``seconds``) and the top-level ``provenance`` are not compared. On a
  non-CPU device of one type (GPU against GPU), a float difference is the
  measurement of the 10x rule below, and every other leaf stays exact. The
  measurement of the plan is the pair R1 against R2: two DEV-1 pilot runs on
  the same GPU.
* **T1:** leaves of the chains ``cp``, ``oracle``, ``dynamics`` and
  ``fixture`` (the chains of the ``compare_pilot`` rule table) allow
  ``|d| <= 1e-12 |ref|``. The validation check V1 (keys
  ``delay_jacobian_rel_err`` and ``gain_rel_err``) allows ``|d| <= 1e-12``
  absolute. The validation check V2 (keys ``crlb_ratio_*``) allows
  ``|d| <= 1e-10 |ref|``. For the LM summaries, ``fraction_no_decrease``
  must be exact, ``median_iterations`` can move by 1, and the other LM
  summaries by ``1e-8 |ref|``. The per-estimate LM check of amendment 2,
  item 2 (``lm_estimate_check``) also applies. QoIs and interval endpoints
  (class (a)) allow ``|d| <= 1e-4 s``, with ``s = max(|lo|, |hi|)`` of the
  reference interval.
* **T2, T3:** as T1, but the LM summaries use the *T2 rules*:
  ``fraction_no_decrease`` within ``3 sqrt(2 pbar (1 - pbar) / n) + 1/n``,
  ``median_iterations`` within 1, and the order-statistic bands for
  ``median_residual`` and ``p95_residual`` (``order_statistic_band``). T2
  applies the T2 rules to every LM summary. T3 ("network chain as T2, other
  chains as T1") applies them to the ``eval`` kind only. The ``oracle`` and
  ``check`` kinds and the pooled summary keep the T1 rules. This is the
  strict default, until the mathematician gives the map from kind to chain.
* **Discrete-count exception, T1 to T3:** a leaf with an interval, in a
  result block where a discrete count of the section A6 list differs, is
  allowed ``|d| <= 0.1 hw`` instead of its tolerance. The tool matches the
  list by name (``licensing_kind``). Amendment 2, item 3 does not change the
  list: K (``chosen_K``, ``realized_K``), ``best_single``, ``n_states`` and
  the state denominators, and the clip, nu-cap and replacement counts
  (``error_clips*``, ``nu_cap_clips``, ``*_replacements``). The tool does not
  match other clip counts and state counts that only their meaning
  identifies (``*_clipped_*``, ``n_clipped_inputs``, the ``n_*_states``
  family, ``evaluation/denominators/test_states``). Their differences fail
  exactly. Which of them belong to the list is an open owner question.
* **Scope of a count:** a count reaches leaves of its own system only. An
  ``n_states`` or ``best_single`` reaches its own block. K reaches
  ``fitted``, ``H3a``, ``H3c`` and ``regime_curve``. A K under
  ``robustness/<s>/<variant>`` reaches that variant only. A clip, nu-cap or
  replacement count under ``systems/<s>/handling`` reaches all of system
  ``s``. This is an owner reading: it is looser than "result block", and it
  is not causal. It does not reach the leaves of the network-independent
  chains (``cp``, ``oracle``, ``dynamics``, ``fixture``). Thus a differing
  clip count never replaces the 1e-12 rule of the ``cp`` chain. These counts
  open no scope: the top-level ``handling`` block (``totals``,
  ``by_system``, ``robustness``), a per-system ``totals`` mirror, and a state
  denominator. The per-system source of a sum carries the scope.
* **Other integers:** each other differing integer is exact (a failure).
  This includes the other ``handling`` counters, the LM ``n_estimates``, and
  the counts of non-finite values, warnings, fallbacks and failed resamples.
  The tool lists as "follows K" only the integers in a K-shaped block of a
  system whose K differs. The *chain-head integers* (``nfev``, ``status``,
  ``a5_leaf_digest``) are printed beside the differences that they can
  explain. They give no license (report label "OF-1", DEC-0030 item 10). A
  leaf on one side only is a failure, except where a K or a count of its own
  block differs (then the length follows the count).
* **Verdicts, T0 to T3:** every verdict must be identical. A flag or verdict
  string that differs prints a ``DEF`` (defect) line. In TD the tool only
  reports the verdicts.
* **TD:** there is no tolerance for each leaf. For each *primary part* (6
  parts per system, 18 over three systems) the tool computes a z statistic
  two times. ``z_sym`` uses the symmetric standard error
  ``se = hw / z_level``. ``z_away`` uses the interval arms that face away
  from the other estimate (DEC-0027, both arms facing away). **A part fails
  if and only if** ``z_away > 3.4``. The owner ruled this on 2026-10-18
  (report label "OF-5", DEC-0030 item 14). Before the ruling, a part failed
  on ``max(z_sym, z_away)``. The tool still computes and prints ``z_sym``,
  as information only. It fails no part, ``n_fail`` counts ``z_away`` only,
  and ``td["governing"]`` is ``"z_away"``. A TD pair between two devices
  prints a pointer to the owner choice of the device (report label "O4",
  DEC-0031 in docs/agent/records/decisions.md).

Scale classes and the 10x rule (amendment 2, item 4)
----------------------------------------------------
The relative difference is ``rel = |d| / s``. The class of the leaf sets the
scale ``s``:

* (a) interval statistics (point estimate and endpoints):
  ``max(|lo|, |hi|)`` of the reference interval.
* (b) weight-scale leaves: ``max(|ref|, 0.01)``.
* (c) fractions and probabilities: ``max(|ref|, 1/n)``.
* (d) correlations without an interval: ``max(|ref|, 1/sqrt n)``.
* (e) p-values: ``max(|ref|, 1e-3)``.
* (f) R2-type leaves: ``max(|ref|, 0.01)``.
* (g) positive scales: ``|ref|``. An exact zero requires ``d = 0``. Each
  float leaf that no rule names goes to class (g) and counts as "default".

Here ``n`` is the number of states or estimates of the leaf. The scale floors
are from section M2 of docs/archive/notes/2026-10-14-math-wu0003.md.

These leaves have their own rules and do not enter the maximum: integer
leaves, digests and strings, V1, V2, the fitted proxy coefficients (chain
heads, reported), ``median_iterations``, leaves in a block with a differing
discrete count, timing and provenance. The *10x rule* declares the tolerance
``10^ceil(log10(10 max rel))`` for each class group, (a) and (b) to (g). If
no leaf differs, the declaration is "bitwise on the same device type".

A declaration above 1e-4 is a finding (report label "O3"). On a T0 pair it
gives exit 1: this is the calibration of R1 against R2. On a T1 to T3 pair
the tool prints the same number as information. Otherwise a pair that passes
at half of its tolerance would always fail. In T1 to T3 the tolerance of
classes (b) to (g) is ``--tol-other``. The default is 1e-4, the ceiling of
the O3 finding, until R1 and R2 declare one. A value above 1e-4 is refused
(exit 2), because section A6 makes it an O3 finding that the tool must not
adopt silently. Each exceedance is a listed finding.

Readings that the plan leaves open (strict where possible)
----------------------------------------------------------
The looser owner readings are marked.

* **Chain tags.** The map from leaf to chain is the ``compare_pilot`` rule
  table, completed by the override table ``TAGS`` of this tool (plan
  amendment 3, item C4). **Each float leaf of the pilot schema has a chain
  tag, and an untagged float leaf is NOT COMPUTABLE.** This gives exit 2 in
  every tier, also when the leaf is equal in both runs or is on one side
  only. ``--allow-not-computed`` does not waive it. A failure elsewhere still
  gives exit 1. The old default, "untagged = network chain, class rules,
  1e-4", never decides a tolerance. The tag is the most-downstream module
  that a leaf depends on, from the production code. Each tag has a one-line
  reason that cites the producing function. ``fixture`` (a constant or an
  echo of the configuration) and ``cp`` are network-independent. ``network``
  is each leaf that reads a trained estimator, the PLP forecast, or a value
  built from them. It is also each leaf whose independence the code cannot
  show (the looser class). For each run, the report prints the number of
  float leaves that the table tags, that a tightening tags, that an override
  tags, and that have no tag. It also prints the reason of each override that
  tagged a differing leaf. ``--tags`` prints the whole override table. A test
  pins the committed path shapes of the pilot presets P1 and P0 and of the
  smoke preset (``tests/unit/fixtures/pilot_schema``).
* **Re-tag of the H1a fit outputs (report label "OF-7", owner ruling of
  2026-10-18, DEC-0030 item 9).** H1a has four outputs of the
  tolerance-stopped ``curve_fit`` (TRF, ftol = xtol = gtol = 1e-8, 2-point
  Jacobian). The section A6 rules for QoIs govern them, not the 1e-12 rule
  of the ``cp`` chain. That rule assumes forward-stable direct arithmetic.
  ``fitted_inverse_dim`` and ``ci_inverse_dim/[0|1]`` are class (a):
  ``|d| <= 1e-4 s``, with ``s = max(|lo|, |hi|)`` of the reference
  ``ci_inverse_dim``. ``floor_rms`` is class (g): the (b) to (g) tolerance
  ``--tol-other``, default ``1e-4 |ref|``, and an exceedance is a FINDING.
  The basis is sections Q1.3 and Q1.4 of
  ``docs/archive/notes/2026-10-14-math-wu0003-9-q1.md``. The a-priori bound is
  4.0e-5 s, so the QoI tolerance has a safety factor of 2.5. A tolerance of
  1e-5 s does not follow from it. The table is ``RETAGS``. It changes only
  the tolerance rule. The dependence chain of these leaves stays ``cp`` (the
  ``compare_pilot`` tag is not changed), so a whole-system clip count still
  does not reach them. If the reference has no interval for a class (a)
  leaf, the class is not known, and the strict 1e-12 rule of ``cp`` stays.
  The note of the row says so. The 1e-12 rule stays for every other leaf. In
  particular, the H1a ``ratio`` and ``ratio_ci`` come from the same fit and
  are ``cp`` by dependence, but the ruling does not name them. They still
  meet the 1e-12 rule of ``cp``, and they carry a pointer to the note when
  they fail. That is 3 pointer leaves for each (system, rho), 18 in each
  pilot. The first report counted 42. One row each in ``RETAGS`` extends the
  ruling to them, and the owner has not ruled so. The 1e-12 rule of ``cp``
  also applies to the H1a ``inverse_dim_reference`` and
  ``median_seed_by_n_lib/*``. These use direct arithmetic, and this is the
  adopted tightening of section Q1.4.
* **Tightenings.** ``TIGHTENINGS`` can replace a ``network`` chain of the
  ``compare_pilot`` table by a network-independent chain where the code
  shows no dependence on an estimator. It never does the reverse
  (``H1d/rows/nhat/spearman``). The ``compare_pilot`` table is not changed.
  The scope of a clip, nu-cap or replacement count follows the chain, so it
  never reaches a network-independent leaf.
* A ``cov_digest`` difference alone is undetermined (see above). A system of
  None never opens a scope.
* **Looser owner readings:** the whole-system scope of a clip, nu-cap or
  replacement count (above). The ``network`` tag of each leaf whose
  independence of the estimator the code cannot show (above). The listing of
  the integers of a K-shaped block when K differs (``follows_k``: listed, no
  license). This is the "list with no license" option of the owner decision
  labeled "OF-1".
* ``fraction_above_chi2`` and ``fraction_late_progress`` have no T2 or T3
  tolerance in section A6. Class (c) applies (in T1: ``1e-8 |ref|``), and
  the report prints the two-proportion band beside them.
* The per-estimate LM check and the order-statistic bands need arrays of the
  per-state dump, whose schema is not final. They are pure functions
  (``lm_estimate_check``, ``order_statistic_band``), and the report gives
  them as NOT COMPUTED. That is exit 2 unless ``--allow-not-computed``.
* A pair is T0 only if the host, the device and the thread count are all
  equal. Each other pair with equal digests is T1.

Exit codes:

* 0: pass.
* 1: a tolerance, verdict or TD failure. A verdict failure prints a ``DEF``
  line.
* 2: the tier is undetermined, an input cannot be read, a usage error, a TD
  part cannot be computed, a float leaf has no chain tag (never waived), or
  a necessary check is NOT COMPUTED (unless ``--allow-not-computed``).

``--td-only`` computes the TD statistic of the two files, with no tier
selection and no leaf comparison. It is for runs older than the selecting
leaves.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import re
import struct
import sys
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from statistics import NormalDist

# Load tools/compare_pilot.py by its path, because tools/ is not a package.
# If a caller already loaded it (it has TABLE), use that module.
cp = sys.modules.get("compare_pilot")
if cp is None or not hasattr(cp, "TABLE"):
    _SPEC = importlib.util.spec_from_file_location(
        "compare_pilot", Path(__file__).with_name("compare_pilot.py")
    )
    assert _SPEC is not None and _SPEC.loader is not None
    cp = importlib.util.module_from_spec(_SPEC)
    sys.modules["compare_pilot"] = cp
    _SPEC.loader.exec_module(cp)

# Note on a failing H1a ratio or ratio_ci: the re-tag of the H1a fit outputs
# does not include them.
OF7_POINTER = (
    "OF-7 (ruled 2026-10-18 for fitted_inverse_dim, ci_inverse_dim and "
    "floor_rms only): ratio and ratio_ci come "
    "from the same tolerance-stopped fit but are not named in the ruling, so "
    "cp 1e-12 is kept; see "
    "docs/agent/notes/2026-10-14-math-wu0003-9-q1.md"
)
# First line of each report.
LABEL = "DEVELOPMENT: comparison of two runs, not a hypothesis test"
# Status note of the comparison rules, printed below the label.
REVIEW = (
    "tolerance and verdict-comparison code, rules ratified by the owner "
    "(DEC-0030 OF-5 and OF-7, DEC-0032 B9); CSQ2 use in WU-0016"
)
# Exit codes: pass, failure, undetermined.
EXIT_OK, EXIT_FAIL, EXIT_UNDETERMINED = 0, 1, 2

# Tolerances quoted from section A6 and plan amendment 2. The tool sets none.
# Relative tolerance of the chains cp, oracle, fixture and dynamics in T1
# (dimensionless).
TOL_CHAIN = 1e-12
# Absolute tolerance of the validation check V1 in T1 (dimensionless).
TOL_V1 = 1e-12
# Relative tolerance of the validation check V2 in T1 (dimensionless).
TOL_V2 = 1e-10
# Tolerance of QoIs and interval endpoints in T1, relative to
# max(|lo|, |hi|) of the reference interval (dimensionless).
TOL_QOI = 1e-4
# Relative tolerance of the LM summaries in T1 (dimensionless).
TOL_LM_SUMMARY = 1e-8
# Largest change of median_iterations, in iterations.
TOL_LM_ITERATIONS = 1.0
# Ceiling of a declared tolerance: a declaration above it is the finding
# labeled O3 (dimensionless).
TOL_O3 = 1e-4
# Discrete-count exception: |d| <= HW_FRACTION hw (dimensionless).
HW_FRACTION = 0.1
# Bound on z_away of each primary part in TD (dimensionless).
TD_BOUND = 3.4
# The TD form that fails a part. z_sym is information only.
TD_GOVERNING = "z_away"
# Confidence level of the primary intervals, 1 - 0.05/3 (dimensionless).
PRIMARY_LEVEL = cp.PRIMARY_LEVEL
# The 0.999 quantile of the chi-square distribution with 4 degrees of
# freedom. An LM estimate with c / rho^2 <= this value has converged. Here c
# is the LM cost and rho the noise level (dimensionless).
CHI2_4_999 = 18.47
# Absolute round-off scale of the LM cost: eta = ETA_ABS max(1, x_inf), with
# x_inf the infinity norm given to lm_estimate_check (dimensionless).
ETA_ABS = 1e-12
# Relative tolerance of the LM cost of each estimate in T1 (dimensionless).
LM_ESTIMATE_REL = 1e-8
# Normal quantile of the 99 % order-statistic band (dimensionless).
BAND_Z = 2.58
# Scale floor of classes (b) and (f) (dimensionless).
FLOOR_WEIGHT = 0.01
# Scale floor of class (e), p-values (dimensionless).
FLOOR_PVALUE = 1e-3

# Context leaves whose difference selects TD.
TD_TRIGGERS = (
    "state_mean_digest",
    "lambda_max",
    "interval",
    "start_state/main",
    "start_state/estimator",
    "main_digest",
    "estimator_digest",
)
# Context leaves whose difference selects T2 (the W and U digests).
WU_TRIGGERS = ("cov_digest", "whiten_digest", "unwhiten_digest")
# Selecting groups of weight digests, whose difference selects T3.
WEIGHT_GROUPS = ("allocator_digest", "validation_weights")
# Provenance facts that tell T0 from T1: device, host and thread count.
FACTS = (
    ("device", "backend"),
    ("device", "kind"),
    ("device", "count"),
    ("platform",),
    ("cpu", "model"),
    ("env", "LPC_THREADS"),
)
# Keys of the LM summaries under handling/**/lm.
LM_SUMMARY = frozenset(
    {
        "fraction_above_chi2",
        "fraction_late_progress",
        "fraction_no_decrease",
        "median_iterations",
        "median_residual",
        "p95_residual",
    }
)
# Digest keys that select the tier. The report lists them as evidence.
EVIDENCE_DIGESTS = frozenset(
    {
        "state_mean_digest",
        "cov_digest",
        "whiten_digest",
        "unwhiten_digest",
        "main_digest",
        "estimator_digest",
        "weights_digest",
        "allocator_digest",
    }
)
# Chain-head integers: listed beside the differences that they can explain.
CHAIN_HEAD_INTEGERS = frozenset({"nfev", "status", "a5_leaf_digest"})
# Blocks of a system that a differing K reaches.
K_BLOCKS = ("fitted", "H3a", "H3c", "regime_curve")
# Names of the clip, nu-cap and replacement counts of the section A6 list.
CLIP_NAME = re.compile(r"error_clips.*|nu_cap_clips|.*_replacements")
# Keys of a two-element interval [lo, hi].
INTERVAL_KEYS = frozenset(
    {
        "ci",
        "interval",
        "ratio_ci",
        "mean_ci",
        "median_ci",
        "range_ci",
        "ci_inverse_dim",
    }
)
# Blocks whose float leaves are positive scales by design. A class (g) leaf
# in one of them does not count as "default".
KNOWN_POSITIVE = frozenset(
    {
        "scores",
        "oracle_recovery",
        "estimators",
        "validation",
        "gain_bound",
        "fitted",
        "verification",
        "V7",
        "H1a",
        "H1b",
        "H1c",
        "H1d",
        "H2a",
        "H2b",
        "H2c",
        "H2d",
        "H2e",
        "H3a",
        "H3b",
        "H3c",
        "Q-N",
    }
)
# Keys of a block whose children are intervals.
INTERVAL_PARENTS = frozenset({"efficiency_ci_by_noise"})
# For each point-estimate key, the keys of its interval in the same block.
POINT_INTERVALS = {
    "slope": ("ci",),
    "median_ratio": ("ci",),
    "median_slope": ("ci",),
    "delta_r2": ("ci",),
    "partial_corr": ("ci",),
    "mean_state_spearman": ("ci",),
    "mean_change": ("ci",),
    "in_distribution_excess": ("ci",),
    "median_change": ("ci",),
    "value": ("ci",),
    "A5_over_A4_mse": ("ci",),
    "importance": ("ci",),
    "spearman": ("interval",),
    "ratio": ("ratio_ci",),
    "fitted_inverse_dim": ("ci_inverse_dim",),
    "mean": ("mean_ci", "ci"),
    "median": ("median_ci",),
    "median_range": ("range_ci",),
}
# Primary parts of the TD statistic: name, path of the estimate and path of
# its interval, inside one system.
TD_PARTS = (
    ("H2a(i)", ("H2a", "median_range"), ("H2a", "range_ci")),
    (
        "H2a(ii) zero",
        ("H2a", "part_ii", "zero", "partial_corr"),
        ("H2a", "part_ii", "zero", "ci"),
    ),
    (
        "H2a(ii) interior",
        ("H2a", "part_ii", "interior", "partial_corr"),
        ("H2a", "part_ii", "interior", "ci"),
    ),
    ("H2b(i)", ("H2b", "noise", "mean_state_spearman"), ("H2b", "noise", "ci")),
    (
        "H2b(ii)",
        ("H2b", "library_change", "mean_change"),
        ("H2b", "library_change", "ci"),
    ),
    ("H3c", ("H3c", "A5_over_A4_mse"), ("H3c", "ci")),
)

# Path of a leaf: the keys from the root of the results tree.
Path_ = tuple[str, ...]


class ToolError(Exception):
    """Report an input that cannot be read, or a usage error.

    ``main`` exits with code 2 for this error.
    """


# Basic helpers.
def is_float(value: object) -> bool:
    """Return True for a float, and False for a bool or an int."""
    return type(value) is float


def is_number(value: object) -> bool:
    """Return True for an int or a float, and False for a bool."""
    return type(value) in (int, float)


def is_verdict_str(name: str) -> bool:
    """Return True if a string leaf with this key carries a verdict or a status.

    Examples of such keys are ``verdict``, ``verdict_2L``, ``part_i_verdict``,
    ``reading`` and ``status`` (the clip-sensitivity strings). A verdict that
    differs between two runs is always a defect in T0 to T3.
    """
    return (
        name.startswith("verdict")
        or name.endswith("_verdict")
        or name in ("reading", "status")
    )


def leaf_key(value: object) -> tuple:
    """Return the identity of a leaf: its type, and its value or bytes.

    The identity of a float is its 8 IEEE-754 bytes. The rule is that of
    ``tools/leafdiff.py``: ``0.0`` and ``-0.0`` differ, a NaN equals a NaN
    with the same bytes, and ``1`` differs from ``1.0``.
    """
    if type(value) is float:
        return ("float", struct.pack("<d", value))
    return (type(value).__name__, value)


def flatten(tree: object) -> dict[Path_, object]:
    """Return the leaves of a results tree as ``{path: value}``.

    The result has no leaf of the top-level ``provenance`` block and no leaf
    under a key ``seconds``. These record the host and the wall-clock time,
    not results.
    """
    out = {}
    for path, value in cp.flatten(tree).items():
        if path[0] == "provenance" or "seconds" in path:
            continue
        out[path] = value
    return out


def excluded_counts(tree: object) -> dict[str, int]:
    """Count the leaves that the comparison omits: provenance and timing."""
    flat = cp.flatten(tree)
    return {
        "provenance": sum(1 for p in flat if p[0] == "provenance"),
        "timing": sum(
            1 for p in flat if p[0] != "provenance" and "seconds" in p
        ),
    }


def loc(path: Path_) -> tuple[str | None, str]:
    """Return ``(system, block)`` for a leaf path.

    ``system`` is None for a leaf that belongs to no single system. Paths
    under ``systems/<s>/<block>``, ``robustness/<s>`` and
    ``handling/by_system/<s>`` give their system. ``block`` is the part of the
    results that holds the leaf.
    """
    if path[0] == "systems" and len(path) >= 3:
        return path[1], path[2]
    if path[0] == "robustness" and len(path) >= 2:
        return path[1], "robustness"
    if path[0] == "handling" and len(path) >= 3 and path[1] == "by_system":
        return path[2], "handling"
    if path[0] == "handling" and len(path) >= 3 and path[1] == "robustness":
        return path[2], "robustness"
    return None, path[0]


def systems_of(flat: dict[Path_, object]) -> set[str]:
    """Return the systems that have a ``context`` block."""
    return {
        p[1]
        for p in flat
        if p[0] == "systems" and len(p) > 2 and p[2] == "context"
    }


def declared_tolerance(max_rel: float) -> float | None:
    """Apply the 10x rule: return ``10^ceil(log10(10 max_rel))``.

    The rule takes the largest relative difference ``max_rel`` between two
    runs on the same type of device. It declares ten times that value,
    rounded up to a power of ten. The result is None if ``max_rel`` is 0,
    and infinity if ``max_rel`` is not finite.

    The ceiling has a slack of 1e-12 in ``log10``. Thus ``max_rel = 1e-5``
    gives exactly 1e-4 (10 x 1e-5 is a power of ten), and round-off does not
    move it to 1e-3.
    """
    if max_rel == 0:
        return None
    if not math.isfinite(max_rel):
        return math.inf
    return 10.0 ** math.ceil(math.log10(10.0 * max_rel) - 1e-12)


def fmt_num(value: object) -> str:
    """Return a compact text of a number for the report."""
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)


# Tier selection.
@dataclass
class Tier:
    """Hold the outcome of the tier selection.

    Attributes
    ----------
    name : str
        ``T0``, ``T1``, ``T2``, ``T3``, ``TD`` or ``undetermined``.
    reasons : list of str
        The reasons for this tier.
    missing : list of str
        Selecting leaves that a run lacks (the reason for ``undetermined``).
    evidence : list of tuple
        ``(system, group, status)`` for each selecting group. The status is
        ``equal``, ``differs`` or ``missing``.
    only_trajectory_digest : bool
        True if TD was selected only by ``main_digest`` or ``estimator_digest``.
    cpu_device : bool
        True if both runs used the CPU.
    devices_differ : bool
        True if the two runs used different devices.
    """

    name: str
    reasons: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    evidence: list[tuple[str, str, str]] = field(default_factory=list)
    only_trajectory_digest: bool = False
    cpu_device: bool = True
    devices_differ: bool = False


def group_leaves(
    flat: dict[Path_, object], system: str | None, group: str
) -> dict[Path_, object]:
    """Return the leaves of one selecting group of one system.

    Parameters
    ----------
    flat : dict
        A flattened run.
    system : str or None
        The system. None selects the top-level estimator weight digests.
    group : str
        A ``context`` leaf name, ``start_state/main`` or
        ``start_state/estimator``, ``allocator_digest``, or
        ``validation_weights`` (the weight digests of
        ``validation/estimators``).

    Returns
    -------
    dict
        The leaves of the group, as ``{path: value}``.
    """
    out = {}
    for path, value in flat.items():
        if system is None:
            if path[0] == "estimators" and path[-1] == "weights_digest":
                out[path] = value
            continue
        if path[:2] != ("systems", system):
            continue
        rest = path[2:]
        if group == "validation_weights":
            ok = (
                len(rest) > 2
                and rest[:2] == ("validation", "estimators")
                and rest[-1] == "weights_digest"
            )
        elif group == "allocator_digest":
            ok = rest == ("fitted", "allocator_digest")
        elif group.startswith("start_state/"):
            ok = len(rest) > 3 and rest[:3] == (
                "context",
                "start_state",
                group.split("/")[1],
            )
        else:
            ok = len(rest) > 1 and rest[:2] == ("context", group)
        if ok:
            out[path] = value
    return out


def group_status(ref: dict[Path_, object], new: dict[Path_, object]) -> str:
    """Compare one selecting group across two runs.

    The result is ``missing`` if a side is empty or the two leaf sets differ.
    Otherwise it is ``equal`` or ``differs``.
    """
    if not ref or not new or set(ref) != set(new):
        return "missing"
    return (
        "equal"
        if all(leaf_key(ref[p]) == leaf_key(new[p]) for p in ref)
        else "differs"
    )


def provenance_facts(tree: object) -> dict[str, object]:
    """Return the host and device facts of a ``provenance`` block.

    The value of an absent fact is None.
    """
    block = tree.get("provenance") if isinstance(tree, dict) else None
    facts: dict[str, object] = {}
    for keys in FACTS:
        node: object = block
        for key in keys:
            node = node.get(key) if isinstance(node, dict) else None
        facts[".".join(keys)] = node
    return facts


def select_tier(ref_tree: dict, new_tree: dict) -> Tier:
    """Select the reproducibility tier of a pair of runs.

    The rules are those of section A6 and amendment 2, item 1.

    Parameters
    ----------
    ref_tree, new_tree : dict
        The two parsed ``results.json`` trees.

    Returns
    -------
    Tier
        ``name`` is ``undetermined`` in these cases: a run does not have a
        selecting leaf, or the leaf sets differ. No system has a context block
        in both runs. A ``cov_digest`` differs alone. The runs do not record
        the host or device facts that tell T0 from T1. ``missing`` lists the
        cause.
    """
    ref, new = flatten(ref_tree), flatten(new_tree)
    common = sorted(systems_of(ref) & systems_of(new))
    tier = Tier("undetermined")
    if not common:
        tier.missing.append("no system with a context block on both runs")
        return tier
    td_hits, wu_hits, weight_hits = [], [], []
    for system in common:
        for group in (*TD_TRIGGERS, *WU_TRIGGERS, *WEIGHT_GROUPS):
            status = group_status(
                group_leaves(ref, system, group),
                group_leaves(new, system, group),
            )
            tier.evidence.append((system, group, status))
            label = f"{system}/{group}"
            if status == "missing":
                tier.missing.append(label)
            elif status == "differs":
                (
                    td_hits
                    if group in TD_TRIGGERS
                    else wu_hits if group in WU_TRIGGERS else weight_hits
                ).append(label)
    status = group_status(
        group_leaves(ref, None, "weights_digest"),
        group_leaves(new, None, "weights_digest"),
    )
    tier.evidence.append(("(top level)", "estimators/*/weights_digest", status))
    if status == "differs":
        weight_hits.append("estimators/*/weights_digest")
    elif status == "missing":
        tier.missing.append("estimators/*/weights_digest")
    facts_ref, facts_new = provenance_facts(ref_tree), provenance_facts(
        new_tree
    )
    tier.cpu_device = (
        facts_new.get("device.backend") == "cpu"
        and facts_ref.get("device.backend") == "cpu"
    )
    if tier.missing:
        return tier
    if td_hits:
        tier.name = "TD"
        tier.reasons = [f"{h} differs" for h in td_hits]
        tier.only_trajectory_digest = all(
            h.rsplit("/", 1)[1] in ("main_digest", "estimator_digest")
            for h in td_hits
        )
    elif any(not h.endswith("/cov_digest") for h in wu_hits):
        tier.name, tier.reasons = "T2", [f"{h} differs" for h in wu_hits]
    elif wu_hits:
        # A cov_digest difference alone, with W and U equal, matches no tier
        # of section A6. T2 has looser LM bands, so the tier stays
        # undetermined (owner reading).
        tier.missing += [
            f"{h}: differs with whiten_digest and unwhiten_digest equal "
            "(matches no A6 tier)"
            for h in wu_hits
        ]
        return tier
    elif weight_hits:
        tier.name, tier.reasons = "T3", [f"{h} differs" for h in weight_hits]
    else:
        absent = [
            k for k in facts_ref if facts_ref[k] is None or facts_new[k] is None
        ]
        if absent:
            tier.name = "undetermined"
            tier.missing += [f"provenance.{k}" for k in absent]
            return tier
        differ = [k for k in facts_ref if facts_ref[k] != facts_new[k]]
        tier.name = "T1" if differ else "T0"
        tier.reasons = [
            f"{k}: {facts_ref[k]!r} against {facts_new[k]!r}" for k in differ
        ]
    tier.devices_differ = any(
        facts_ref[k] != facts_new[k]
        for k in facts_ref
        if facts_ref[k] is not None
        and facts_new[k] is not None
        and k.startswith("device.")
    )
    return tier


# Interval of a leaf and scale class.
def interval_of(
    flat: dict[Path_, object], path: Path_
) -> tuple[float, float] | None:
    """Return the reference interval ``(lo, hi)`` that a leaf belongs to.

    The leaf can be an endpoint of the interval or the point estimate in it.
    The result is None if there is no interval, or if one of its endpoints is
    not a float.
    """
    if (
        path[-1] in ("[0]", "[1]")
        and len(path) >= 2
        and (
            path[-2] in INTERVAL_KEYS
            or (len(path) >= 3 and path[-3] in INTERVAL_PARENTS)
        )
    ):
        lo, hi = flat.get((*path[:-1], "[0]")), flat.get((*path[:-1], "[1]"))
        return (lo, hi) if is_float(lo) and is_float(hi) else None
    for key in POINT_INTERVALS.get(path[-1], ()):
        lo, hi = flat.get((*path[:-1], key, "[0]")), flat.get(
            (*path[:-1], key, "[1]")
        )
        if is_float(lo) and is_float(hi):
            return lo, hi
    return None


def find_n(flat: dict[Path_, object], path: Path_) -> int | None:
    """Return the number of states or estimates of a leaf.

    The function uses the nearest positive ``n_states``, ``n_estimates`` or
    ``n_eligible_states`` up the path, else ``config/n_test``. The result is
    None if there is none.
    """
    for depth in range(len(path) - 1, 0, -1):
        for key in ("n_states", "n_estimates", "n_eligible_states"):
            value = flat.get((*path[:depth], key))
            if type(value) is int and value > 0:
                return value
    value = flat.get(("config", "n_test"))
    return value if type(value) is int and value > 0 else None


def classify_float(
    flat: dict[Path_, object], path: Path_
) -> tuple[str, float | None, bool]:
    """Return the scale class of a float leaf of the reference.

    Parameters
    ----------
    flat : dict
        The flattened reference run.
    path : tuple of str
        The leaf path.

    Returns
    -------
    tuple
        ``(class letter, scale, defaulted)``. For a class with the scale
        ``max(|ref|, floor)``, the returned scale is the floor, and
        ``scale_of`` combines it with ``|ref|``. For class (a) it is
        ``max(|lo|, |hi|)`` of the interval. It is None if the scale is
        ``|ref|``. ``defaulted`` is True if the leaf is in class (g) only
        because no rule names it.
    """
    interval = interval_of(flat, path)
    if interval is not None:
        return "a", max(abs(interval[0]), abs(interval[1])), False
    segs = set(path)
    last = path[-1]
    if segs & {"logrank_p_raw", "logrank_p_holm"}:
        return "e", FLOOR_PVALUE, False
    if last.startswith("fraction") or "km_curves" in segs:
        n = find_n(flat, path)
        return ("c", 1.0 / n, False) if n else ("g", None, True)
    if any(
        ("spearman" in s or "corr" in s) for s in path if not s.startswith("[")
    ):
        n = find_n(flat, path)
        return ("d", 1.0 / math.sqrt(n), False) if n else ("g", None, True)
    if last in ("r2_three", "r2_four", "delta_r2", "noise_sens_r2_from_three"):
        return "f", FLOOR_WEIGHT, False
    if segs & {
        "weight_profile",
        "median_w_by_noise",
        "regime_weights_href",
        "agreement_href",
    }:
        return "b", FLOOR_WEIGHT, False
    return "g", None, not segs & KNOWN_POSITIVE


def scale_of(cls: str, ref: float, floor_or_s: float | None) -> float:
    """Return the scale ``s`` of a leaf.

    Class (a) uses the interval scale. Classes (b) to (f) use
    ``max(|ref|, floor)``. Class (g) uses ``|ref|``. A class (a) leaf with no
    interval scale gets 0.
    """
    if cls == "a":
        return floor_or_s if floor_or_s is not None else 0.0
    if cls == "g" or floor_or_s is None:
        return abs(ref)
    return max(abs(ref), floor_or_s)


def licensing_kind(path: Path_, kind: str) -> str | None:
    """Return the entry of the section A6 exception list for a leaf, or None.

    The list is: K (``chosen_K``, ``realized_K``), ``best_single`` (also
    ``best_single_2L``), ``n_states`` and the state denominators, and the
    clip, nu-cap and replacement counts (``error_clips*``, ``nu_cap_clips``,
    ``*_replacements``). Amendment 2, item 3 does not change it. No other
    leaf allows a looser tolerance: not the other ``handling`` counters, the
    LM ``n_estimates``, or the counts of non-finite values, warnings,
    fallbacks or failed resamples. If the result is None, a differing
    integer is exact.
    """
    name = path[-1]
    if kind == "str":
        return "best_single" if name.startswith("best_single") else None
    if kind != "int":
        return None
    if name in ("chosen_K", "realized_K") or "realized_K" in path:
        return "K"
    if name == "n_states":
        return "states"
    if "denominators" in path and name == "states":
        return "denominator"
    if any(CLIP_NAME.fullmatch(seg) for seg in path):
        return "clip"
    return None


def count_scope(path: Path_, kind: str) -> tuple[str, str] | None:
    """Return the scope ``(system, block)`` opened by a differing count.

    The result is None if the leaf is not a count of the exception list, or
    if it opens no scope.

    ``block`` is the block of the count. ``"*"`` is the whole system (a
    per-system clip, nu-cap or replacement count under
    ``systems/<s>/handling``). ``"K"`` is the blocks of ``K_BLOCKS``. These
    leaves open no scope, because the per-system source of a sum carries it:
    the top-level ``handling`` block (``totals``, ``by_system``,
    ``robustness``), a per-system ``totals`` mirror, and a state denominator.
    A leaf of no system opens no scope, because each scope is in one system.
    """
    lk = licensing_kind(path, kind)
    if lk is None or path[0] == "handling" or lk == "denominator":
        return None
    system, block = loc(path)
    if system is None:
        return None
    if block == "handling":
        if len(path) > 3 and path[3] == "totals":
            return None
        return (system, "*") if lk == "clip" else None
    if lk == "clip":
        return None
    if lk == "K":
        # A K of a robustness variant reaches that variant only, never the K
        # blocks of the main system.
        return (
            (system, "K")
            if path[0] == "systems"
            else (system, scope_block(path))
        )
    return (system, scope_block(path))


def scope_block(path: Path_) -> str:
    """Return the block that a scope refers to.

    This is the block of ``loc``, but each robustness variant is a block of
    its own (``robustness/<variant>``). Thus a count in one variant does not
    reach a different variant or the main system.
    """
    if path[0] == "robustness" and len(path) > 2:
        return f"robustness/{path[2]}"
    return loc(path)[1]


def in_scope(
    scopes: list[tuple[str, str]], path: Path_, star: bool = True
) -> bool:
    """Return True if a path is in the scope of a differing count.

    Only the counts of the system of the path apply. With ``star=False``, the
    whole-system scope of the clip counts does not apply. The callers use
    this for a leaf on one side only: only a shape that follows a count of
    its own block, or K, is excused.
    """
    system, _ = loc(path)
    block = scope_block(path)
    if system is None:
        return False
    for s_sys, s_block in scopes:
        if s_sys != system:
            continue
        if (
            (s_block == "*" and star)
            or s_block == block
            or (s_block == "K" and block in K_BLOCKS)
        ):
            return True
    return False


def follows_k(scopes: list[tuple[str, str]], path: Path_) -> bool:
    """Return True if a path is in a K-shaped block of a system with a new K."""
    system, block = loc(path)
    return system is not None and block in K_BLOCKS and (system, "K") in scopes


# Checks of the LM refinement.
def order_statistic_band(n: int, q: float) -> tuple[int, int]:
    """Return the ranks ``(lo, hi)`` of the 99 % band for a quantile.

    The band is distribution-free: it needs no assumption about the shape of
    the data. The quantile ``q`` of the new run must be between the order
    statistics of the reference at the ranks
    ``n q -/+ 2.58 sqrt(n q (1 - q))``, for ``n`` estimates. The band assumes
    independent estimates. Thus it is conservative under the positive
    correlation of the draws of one state. The ranks start at 1. They are
    rounded outward (floor for the lower, ceiling for the upper) and clipped
    to ``1..n``.

    Raises
    ------
    ValueError
        If ``n < 1`` or ``q`` is not strictly between 0 and 1.
    """
    if n < 1 or not 0.0 < q < 1.0:
        raise ValueError("order_statistic_band needs n >= 1 and 0 < q < 1")
    half = BAND_Z * math.sqrt(n * q * (1.0 - q))
    lo = max(1, math.floor(n * q - half))
    hi = min(n, math.ceil(n * q + half))
    return lo, hi


def two_proportion_bound(p_ref: float, p_new: float, n: int) -> float:
    """Return the two-proportion bound ``3 sqrt(2 pbar (1 - pbar) / n) + 1/n``.

    Here ``pbar`` is the mean of the two fractions. The bound is the largest
    difference by chance of two fractions, each from ``n`` estimates
    (dimensionless).
    """
    pbar = 0.5 * (p_ref + p_new)
    return 3.0 * math.sqrt(2.0 * pbar * (1.0 - pbar) / n) + 1.0 / n


def lm_estimate_check(
    c_ref: list[float],
    c_new: list[float],
    late_ref: list[int],
    late_new: list[int],
    rho: float,
    x_inf: float,
) -> dict[str, object]:
    """Run the per-estimate LM check of amendment 2, item 2.

    The check uses the LM cost ``c`` of each estimate of the core test split.
    For an estimate with ``lm_late_progress`` equal to 0 in both runs,
    ``|dc| <= 1e-8 |c_ref|`` must be true. If also ``c / rho^2 <= 18.47`` in
    both runs, the tighter bound
    ``|dc| <= min(1e-8 |c_ref|, eta (2 sqrt(c_ref) + eta))`` applies, with
    ``eta = 1e-12 max(1, x_inf)``. The check counts and lists the estimates
    with a late flag in either run, with no tolerance.

    Parameters
    ----------
    c_ref, c_new : list of float
        LM costs of the two runs.
    late_ref, late_new : list of int
        ``lm_late_progress`` flags of the two runs.
    rho : float
        Noise level, as a fraction of sigma_x (dimensionless).
    x_inf : float
        Infinity norm of the state scale in ``eta``.

    Returns
    -------
    dict
        ``n``, ``n_late`` (listed, no tolerance), ``n_checked``, ``n_tight``
        (estimates under the min bound), ``violations`` (indices), ``late``
        (indices) and ``max_ratio`` (largest ``|dc| / tolerance``).

    Raises
    ------
    ValueError
        If the arrays differ in length, or ``rho <= 0`` or ``x_inf < 0``.
    """
    if not (len(c_ref) == len(c_new) == len(late_ref) == len(late_new)):
        raise ValueError("lm_estimate_check: arrays of different length")
    if not (rho > 0 and x_inf >= 0):
        raise ValueError("lm_estimate_check needs rho > 0 and x_inf >= 0")
    eta = ETA_ABS * max(1.0, x_inf)
    out = {
        "n": len(c_ref),
        "n_late": 0,
        "n_checked": 0,
        "n_tight": 0,
        "violations": [],
        "late": [],
        "max_ratio": 0.0,
    }
    for i, (a, b, la, lb) in enumerate(zip(c_ref, c_new, late_ref, late_new)):
        if la or lb:
            out["n_late"] += 1
            out["late"].append(i)
            continue
        tol = LM_ESTIMATE_REL * abs(a)
        if a / rho**2 <= CHI2_4_999 and b / rho**2 <= CHI2_4_999:
            tol = min(tol, eta * (2.0 * math.sqrt(abs(a)) + eta))
            out["n_tight"] += 1
        out["n_checked"] += 1
        delta = abs(a - b)
        ratio = (
            math.inf
            if tol == 0 and delta > 0
            else (0.0 if delta == 0 else delta / tol)
        )
        out["max_ratio"] = max(out["max_ratio"], ratio)
        if delta > tol:
            out["violations"].append(i)
    return out


# Comparison of each leaf.
@dataclass
class Row:
    """Hold one differing or one-sided leaf and the decision about it.

    Attributes
    ----------
    path, kind, ref, new : Path_, str, object, object
        The leaf path, the comparison kind (float, int, str, bool, none, type,
        other, only_ref or only_new) and the two values.
    cls : str
        The scale class (a to g) or the name of a rule family.
    rel : float or None
        ``|d| / s`` for the scale class. The 10x rule uses its maximum.
    metric : float or None
        The number that the rule compares with ``tol``. It is ``rel``,
        unless the rule sets a different number.
    tol : float or None
        The tolerance applied.
    rule : str
        The name of the rule applied.
    outcome : str
        pass, FAIL, FINDING, DEF, listed, reported, measured or NOT COMPUTED.
    note : str
        Extra text for the report.
    for_10x : bool
        True if the leaf enters the declaration of the 10x rule.
    defaulted : bool
        True if the leaf is in class (g) by default.
    """

    path: Path_
    kind: str
    ref: object
    new: object
    cls: str = ""
    rel: float | None = None
    metric: float | None = None
    tol: float | None = None
    rule: str = ""
    outcome: str = ""
    note: str = ""
    for_10x: bool = False
    defaulted: bool = False


def kind_of(a: object, b: object) -> str:
    """Return the comparison kind of two leaf values (``type`` if unequal)."""
    if type(a) is not type(b):
        return "type"
    return {
        bool: "bool",
        int: "int",
        float: "float",
        str: "str",
        type(None): "none",
    }.get(type(a), "other")


def _pass_or(row: Row, failure: str) -> None:
    """Set the outcome to "pass" if the metric is within the tolerance.

    Otherwise set it to ``failure``.
    """
    row.outcome = "pass" if row.metric <= row.tol else failure


# Chain tags.
def _tags(chain: str, patterns: str, reason: str) -> list[cp.Rule]:
    """Expand the braces in a group of patterns, and make one override row each.

    ``patterns`` is a text of patterns, separated by white space.
    """
    return [
        cp.Rule(pattern, "unchanged", reason=reason, chain=chain)
        for text in patterns.split()
        for pattern in cp._expand(text)
    ]


# Names of the LM summaries, for a brace group in a pattern.
LM_NAMES = (
    "fraction_above_chi2,fraction_late_progress,fraction_no_decrease,"
    "median_iterations,median_residual,p95_residual"
)
# Start of the reason of a constant leaf.
CONSTANT = "constant, not computed from data: "
# Reason of a leaf that depends on w*: the PLP moments need the trained
# estimator.
NETWORK_W = (
    "w* = weight.py:oracle_weight reads the PLP moments sq_plp and cross "
    "(moments.py:ensemble_moments: the PLP "
    "forecast runs StateEstimator.estimate_counted from the trained psi, "
    "network.py:train_estimator)"
)


def _build_tags() -> list[cp.Rule]:
    """Build the override table of chain tags (plan amendment 3, item C4).

    Each float leaf of the pilot schema without a chain in the
    ``compare_pilot`` table gets a row here. The reason of the row is the
    producing function. The chain is the most-downstream module that the leaf
    depends on, from the production code. ``cp`` and ``fixture`` (a constant
    from the configuration or a module) are network-independent. ``network``
    is each leaf that reads a trained estimator, the PLP forecast or a value
    built from them (w*, the fitted proxies and regimes, the LM refinement).
    It is also each leaf whose independence of them the code cannot show.
    Two patterns must not match one leaf: ``tag_of`` raises at lookup, and a
    test checks each leaf of the fixtures. A leaf with a tag in the
    ``compare_pilot`` table never gets to this table.
    """
    S = "systems/*"
    out: list[cp.Rule] = []
    add = out.extend
    add(
        _tags(
            "fixture",
            "config/**",
            "run configuration echoed from config.py:StudyConfig, not "
            "computed; compare_runs.py:decide compares "
            "it for identity and any difference fails",
        )
    )
    # Constants of the study, not computed from data.
    add(
        _tags(
            "fixture",
            f"{S}/H1a/band/[] {S}/H1a/level",
            CONSTANT
            + "library_scaling.py:h1a_library_scaling writes H1A_BAND and SECONDARY_LEVEL",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H1b/threshold/[] robustness/*/*/H1b/threshold/[]",
            CONSTANT + "seed_amplifier.py:h1b_seed_amplifier writes H1B_BAND",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H1c/threshold/[]",
            CONSTANT + "horizon_law.py:h1c_horizon_law writes H1C_BAND",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H1c/thresholds/[]",
            CONSTANT + "horizon_law.py:h1c_horizon_law writes "
            "config.py:admissible_thresholds, a function of the "
            "configuration and the noise level",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H1d/level {S}/H1d/threshold",
            CONSTANT
            + "estimated_conditions.py:h1d_correlations writes SECONDARY_LEVEL and H1D_BAND[0]",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/V7/threshold/[]",
            CONSTANT
            + "estimator_efficiency.py:v7_efficiency writes the band [0.9, 1.1]",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H2b/library_change/{{level,rho}}",
            CONSTANT
            + "knob_response.py:h2b_knob_response writes PRIMARY_LEVEL and "
            "config.core_noise",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H2b/library_change_reported/*/level "
            f"{S}/H2b/library_change_largest/*/*/level "
            f"{S}/H2b/library_curves/*/*/level",
            CONSTANT
            + "knob_response.py:h2b_knob_response writes the literal level 0.95",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H2c/A4o_minus_A2/level",
            CONSTANT
            + "state_dependence.py:h2c_state_dependence writes the literal level 0.95",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H2e/by_noise/*/level",
            CONSTANT
            + "noise_matching.py:h2e_noise_matching passes the literal level 0.95 to "
            "_paired_change",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H3b/D/level {S}/H3b/weight_lambda/level "
            f"{S}/H3b/weight_lambda/band/[]",
            CONSTANT
            + "importances.py:h3b_importances writes the literal level 0.95 and "
            "the band [0, 0.2]",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/H3c/level {S}/H3c/threshold",
            CONSTANT
            + "regime_cost.py:h3c_ratio writes PRIMARY_LEVEL and H3C_BOUND",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/clip_sensitivity/{{clip_level,perturbed_level}}",
            CONSTANT + "block.py:_block writes config.error_clip and "
            "twice its value",
        )
    )
    add(
        _tags(
            "fixture",
            "robustness/*/*/scale_times_rho",
            CONSTANT + "robustness.py:_perturbation_scale_variant echoes the "
            "configured perturbation scale",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/handling/cells/*/lm/noise "
            f"{S}/handling/cells/*/lm/by_kind/*/noise "
            "handling/robustness/*/cells/*/lm/noise "
            "handling/robustness/*/cells/*/lm/by_kind/*/noise",
            CONSTANT
            + "fit_quality.py:lm_summary echoes the noise level of the cell "
            "(config.py)",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/verification/P2c/cell/noise "
            f"{S}/verification/P2c/tolerances/kappa",
            CONSTANT + "theorems.py:p2c_verification echoes the cell noise; "
            "error_bound.py:p2_bound_summary "
            "writes P2C_KAPPA",
        )
    )
    add(
        _tags(
            "fixture",
            f"{S}/ablation/cell/noise "
            f"{S}/ablation/{{A4_coefficients,profile_conditions,"
            "A5_without_condition}/level",
            CONSTANT + "block.py:ablation_block echoes config.core_noise; "
            "the parts write PRIMARY_LEVEL and SECONDARY_LEVEL",
        )
    )
    # Leaves of the cp chain.
    add(
        _tags(
            "cp",
            f"{S}/H1a/inverse_dim_reference "
            f"{S}/H1a/by_noise/*/median_seed_by_n_lib/*",
            "library_scaling.py:h1a_library_scaling: direct arithmetic (a median, a "
            "mean of log ratios) on the CP seed "
            "errors (draws.py:forecast_draws analog_seed: analog retrieval "
            "against the true states, no estimator) "
            "and on the oracle local dimension "
            "(local_dimension.py:local_dimension_counted); adopted tightening of note "
            "2026-10-14-math-wu0003-9-q1 section Q1.4",
        )
    )
    add(
        _tags(
            "cp",
            f"{S}/H1a/by_noise/*/ratio {S}/H1a/by_noise/*/ratio_ci/[]",
            "library_scaling.py:_median_fit_stats via h1a_library_scaling: depends on "
            "the CP seed errors and the oracle local "
            "dimension only (cp). It is an output of the tolerance-stopped "
            "curve_fit, like the three sibling fit leaves "
            "that the OF-7 ruling of 2026-10-18 re-tags (RETAGS); the ruling "
            "does not name ratio and ratio_ci, so "
            "cp 1e-12 may fail on correct code at a T2 pair and carries the "
            "pointer to note "
            "2026-10-14-math-wu0003-9-q1 (owner to rule whether they follow)",
        )
    )
    add(
        _tags(
            "cp",
            f"{S}/H1d/rows/nhat/interval/[]",
            "estimated_conditions.py:h1d_proxies: the pair (nhat, N) is ev.noise_sens "
            "against moments.noise_sens, both from analog "
            "retrieval on the noisy library (evaluation.py:evaluation_draws, "
            "ensemble_moments, retrieval_spread): no "
            "estimator and no PLP; the bootstrap is "
            "estimated_conditions.py:h1d_correlations. The sibling rows/nhat/spearman is "
            "tagged network in compare_pilot (looser than this leaf)",
        )
    )
    add(
        _tags(
            "cp",
            f"{S}/H2c/calibration_mse/A0",
            "state_dependence.py:h2c_state_dependence: mean of evals.cp_err**2 at "
            "H_ref on the calibration split "
            "(draws.py:forecast_draws cp_err: analog retrieval, no "
            "estimator)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/verification/P1d_prime/{{gain_steps,bound_steps}}/median "
            f"{S}/gain_bound/{{envelope,p1_subset}}/fraction_within_bound",
            "gain_bound.py:gain_horizon_bound and "
            "gain_bound.py:p1d_prime_check on the oracle moments of the core "
            "cell, which include the PLP errors",
        )
    )
    add(
        _tags(
            "cp",
            f"{S}/verification/P2c/{{fraction_switching_draws,"
            "fraction_violations,population/*,"
            "noise_second_moment/*,tightness/*,tightness/N_over_sqrt_B/*,"
            "tolerances/tau_N_max}",
            "error_bound.py:p2_bound_summary on the terms of p2_bound_terms: "
            "the analog library, the clean queries and "
            "the noise draws only (theorems.py:p2c_verification), no "
            "estimator and no PLP",
        )
    )
    # Leaves of the network chain.
    add(
        _tags(
            "network",
            # The compare_pilot table tags the three v3 systems. This row tags
            # each other system (the extension attractors).
            "estimators/re:\\('(?!(?:lorenz63|rossler|chua)')[a-z0-9_]+',"
            "\\s\\d+,\\s\\d+,\\s[\\d.]+\\)/val_loss_by_width/*",
            "network.py:train_estimator: validation loss of the trained psi "
            "per width (the extension systems' estimators; the v3 systems' "
            "rows of compare_pilot give the same chain)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/ablation/A4_coefficients/{{coefficients,full,variants}}/** "
            f"{S}/ablation/profile_conditions/{{deployable,oracle}}/** "
            f"{S}/ablation/A5_without_condition/without/**",
            "block.py:ablation_block (WU-0039b): A4 variants from "
            "profile.py:ProfileProxies (fitted on the estimated nu) scored "
            "by scoring.py:score_rules on the PLP errors; the Q-N targets "
            "and the A5 refits read " + NETWORK_W,
        )
    )
    lm = (
        "fit_quality.py:lm_summary of the Levenberg-Marquardt refinement in "
        "StateEstimator.estimate_counted "
        "(draws.py:forecast_draws), started from the trained psi "
        "(network.py:train_estimator)"
    )
    add(
        _tags(
            "network",
            f"{S}/handling/cells/*/lm/{{{LM_NAMES}}} "
            f"{S}/handling/cells/*/lm/by_kind/*/{{{LM_NAMES}}} "
            f"handling/robustness/*/cells/*/lm/{{{LM_NAMES}}} "
            f"handling/robustness/*/cells/*/lm/by_kind/*/{{{LM_NAMES}}}",
            lm,
        )
    )
    add(
        _tags(
            "network",
            f"{S}/V7/efficiency_ci_by_noise/*/[]",
            "estimator_efficiency.py:v7_efficiency: bootstrap of the median efficiency of "
            "the PLP estimation seed "
            "(moments.est_seed: the psi state estimate)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H1d/rows/{{analog_seed,estimation_seed,growth}}/interval/[]",
            "estimated_conditions.py:h1d_proxies: the proxies come from "
            "profile.py:ProfileProxies.fit on the estimated nu and "
            "the model growth at the estimated state "
            "(evaluation.py:evaluation_draws est_nu, growth_proxy)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/Q-N/{{deployable,oracle}}/{{logit_w_interior,"
            f"w_zero_indicator}}/{{ci/[],delta_r2,r2_four,r2_three}}",
            "noise_redundancy.py:qn_profile_block: the targets are "
            + NETWORK_W
            + ", also for the oracle profile",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H2a/{{ci_mc_se/[],range_ci/[],complete_case/median_range,"
            "complete_case/range_ci/[],"
            "range_by_span/*/median,part_ii/*/ci/[],part_ii/*/ci_mc_se/[],"
            "part_ii/*/partial_corr}",
            "separation.py:h2a_initial_segments and h2a_part_ii: "
            + NETWORK_W
            + ", and the PLP seed est_seed "
            "(ci_mc_se: intervals.py:endpoint_mc_error of the same bootstrap "
            "values)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H2b/noise/ci_mc_se/[] "
            f"{S}/H2b/library_change/{{ci/[],ci_mc_se/[],mean_change}} "
            f"{S}/H2b/library_change_reported/*/{{ci/[],mean_change}} "
            f"{S}/H2b/library_change_largest/*/*/{{change,ci/[]}} "
            f"{S}/H2b/library_curves/*/*/{{mean,median,mean_ci/[],"
            f"median_ci/[]}}",
            "knob_response.py:h2b_knob_response: " + NETWORK_W,
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H2c/A4o_minus_A2/{{ci/[],mean,relative}} "
            f"{S}/H2c/calibration_mse/A1 "
            f"{S}/H2c/re:A4_minus_(?!A1$|A2$)\\w+/{{ci/[],mean,relative}}",
            "state_dependence.py:h2c_state_dependence: per-state MSE at H_ref of A4 "
            "and A4o (closed-form weights from the "
            "fitted proxies and from est_seed) against A2 or a single "
            "forecaster (scoring.py:score_rules); "
            "calibration_mse/A1 is the mean of evals.plp_err**2 (PLP)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H2e/by_noise/*/{{ci/[],median_change}} "
            f"{S}/H2e/corr_curve/*/*",
            "noise_matching.py:h2e_noise_matching: the CP-PLP error correlation over "
            "the oracle draws "
            "(moments.py:draw_correlation of cp_err and plp_err)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H3a/{{iqr_lt/[],logrank_p_raw/[]}}",
            "regime_horizons.py:h3a_logrank: regimes of the deployable profile "
            "(regimes.py:RegimeMap.assign, fitted by "
            "rules.py:fit_rules), realized horizons of A5 and the horizon "
            "target of the oracle hybrid "
            "(regimes.py:state_horizon_target)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H3b/D/{{ci/[],value}} {S}/H3b/stability "
            f"{S}/H3b/weight_lambda/{{ci/[],importance}}",
            "importances.py:h3b_importances: trees fitted on the deployable "
            "profile (proxies from the estimated nu) "
            "with targets w* and the oracle-hybrid horizon",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/H3c/{{ci/[],ci_mc_se/[]}}",
            "regime_cost.py:h3c_ratio: ratio of the per-state MSE of A5 over A4 "
            "(scoring.py:score_rules, PLP errors)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/clip_sensitivity/by_hypothesis/*/parts/*/{{delta,delta_bound,"
            f"ratio}} "
            f"{S}/clip_sensitivity/share_test/* "
            f"{S}/clip_sensitivity/weight_shift/{{A2,A5_max}}",
            "block.py:_compute: the verdict statistics re-evaluated "
            "with every clipped PLP error at H_ref "
            "moved to twice the clip (clipping.py:clip_errors, plp_err)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/fitted/{{regime_weights_href,"
            f"regime_horizons_km_lyapunov}}/*/[]",
            "system.py:fitted_record from rules.py:fit_rules and "
            "regimes.py:calibrate_regimes: regime "
            "weights and Kaplan-Meier horizons from the calibration moments "
            "and draws (PLP)",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/km_curves/A5/[] "
            f"{S}/oracle_recovery/{{A5_vs_Astar,mse_at_href/A5}} "
            f"{S}/scores/A5/{{agreement_href,km_median_lyapunov,mse_href,"
            f"rmst_lyapunov,mse/*,regret/*}}",
            "scoring.py:score_rules for A5: regime weights from fit_rules, "
            "err = w cp_err + (1 - w) plp_err",
        )
    )
    add(
        _tags(
            "network",
            f"{S}/scores/A\\*/regret/*",
            "scoring.py:score_rules: weight.py:excess_mse(moments, w*) with "
            "w* from the PLP moments; it is 0.0 by "
            "construction, which either class meets only with d = 0, so the "
            "network class loosens nothing",
        )
    )
    add(
        _tags(
            "network",
            "robustness/*/*/{H2a_partial_corr_zero,H2a_partial_corr_interior,"
            "H2a_partial_corr_zero_fin,"
            "H2a_partial_corr_interior_fin,ci_zero/[],ci_interior/[]}",
            "robustness.py:_variant_summary and _perturbation_scale_variant: "
            "separation.py:h2a_part_ii on w* and the "
            "PLP seed (" + NETWORK_W + ")",
        )
    )
    return out


# Override table of chain tags.
TAGS = cp.Table(_build_tags())
# Rule name of a float leaf with no chain tag.
UNTAGGED_RULE = "untagged: NOT COMPUTABLE"


def _one_row(table: cp.Table, path: Path_, what: str) -> cp.Rule | None:
    """Return the one row of ``table`` that matches ``path``, or None.

    ``what`` names the table in the error message.

    Raises
    ------
    ToolError
        If more than one row matches. That is a defect of the table.
    """
    found = table.matches(path)
    if len(found) > 1:
        raise ToolError(
            f"{len(found)} {what} rows match {'/'.join(path)}: "
            + "; ".join(t.pattern for t in found)
        )
    return found[0] if found else None


def tag_of(path: Path_) -> cp.Rule | None:
    """Return the override row of a leaf, or None.

    Raises
    ------
    ToolError
        If two rows match. That is a defect of the table.
    """
    return _one_row(TAGS, path, "override")


def _build_tightenings() -> list[cp.Rule]:
    """Build the overrides that only make a chain tag stricter.

    A row replaces a ``network`` chain of the ``compare_pilot`` table by a
    network-independent chain, for leaves where the code shows no dependence
    on an estimator. It never replaces a network-independent chain, and it
    never gives a looser chain. ``chain_source`` applies it only to a table
    chain ``network``, and a test checks that each row names a
    network-independent chain. The ``compare_pilot`` table is not changed,
    because it holds the rules of the v1 regression.
    """
    return _tags(
        "cp",
        "systems/*/H1d/rows/nhat/spearman",
        "estimated_conditions.py:h1d_proxies: the pair (nhat, N) is ev.noise_sens against "
        "moments.noise_sens, both from analog "
        "retrieval on the noisy library (evaluation.py:evaluation_draws, "
        "ensemble_moments, retrieval_spread): no "
        "estimator and no PLP, like its interval rows/nhat/interval (finding "
        "of review R2; compare_pilot's "
        "table says network, which is looser than the code shows)",
    )


# Table of the tightened chain tags.
TIGHTENINGS = cp.Table(_build_tightenings())


@dataclass(frozen=True)
class Retag(cp.Rule):
    """Hold one tolerance re-tag of an H1a fit output.

    A re-tagged leaf keeps its dependence chain. The section A6 rules for
    QoIs govern it, not the 1e-12 rule of the ``cp`` chain for direct
    arithmetic. See DEC-0030 (owner rulings on the rehearsal and the
    comparison tools) in docs/agent/records/decisions.md, item 9.

    Attributes
    ----------
    scale : str
        ``"a"``: class (a), ``|d| <= 1e-4 s`` with ``s = max(|lo|, |hi|)`` of
        the reference interval of the leaf. ``"g"``: class (g), the (b) to (g)
        tolerance (``--tol-other``) relative to ``|ref|``.
    """

    scale: str = "a"


def _build_retags() -> list[Retag]:
    """Build the re-tag table of the H1a fit outputs (owner ruling 2026-10-18).

    The table holds exactly the four H1a leaves that the ruling names:
    ``fitted_inverse_dim`` and ``ci_inverse_dim/[0|1]`` in class (a), and
    ``floor_rms`` in class (g), as section Q1.4 of
    docs/archive/notes/2026-10-14-math-wu0003-9-q1.md says. A row never tags a
    leaf, because ``chain_source`` does not read this table. It only selects
    the tolerance rule of a leaf that already has its chain. The H1a
    ``ratio`` and ``ratio_ci`` are not in the table on purpose, because the
    ruling does not name them.
    """
    common = (
        "OF-7 ruled 2026-10-18: output of the tolerance-stopped curve_fit in "
        "library_scaling.py:_fit_seed_law "
        "(TRF, ftol = xtol = gtol = 1e-8, 2-point Jacobian), for which the "
        "1e-12 premise of N1 (direct arithmetic) "
        "fails; "
    )
    qoi = (
        common
        + "a-priori bound 4.0e-5 s, so the A6 rule for QoIs (class (a), 1e-4 "
        "s) holds with a factor 2.5 "
        "(note 2026-10-14-math-wu0003-9-q1 sections Q1.3 and Q1.4)"
    )
    cls_g = (
        common
        + "no interval, so relative to |ref|: measured flip <= 6.3e-7 and "
        "stopping error <= 6.8e-7 relative, "
        "so the A6 rule of class (g) (1e-4 |ref|) holds with a factor >= 70 "
        "(note 2026-10-14-math-wu0003-9-q1 "
        "sections Q1.3, last row of the table, and Q1.4)"
    )
    return [
        Retag(pattern, "unchanged", reason=reason, chain="cp", scale=scale)
        for pattern, scale, reason in (
            ("systems/*/H1a/by_noise/*/fitted_inverse_dim", "a", qoi),
            ("systems/*/H1a/by_noise/*/ci_inverse_dim/[]", "a", qoi),
            ("systems/*/H1a/by_noise/*/floor_rms", "g", cls_g),
        )
    ]


# Re-tag table of the H1a fit outputs.
RETAGS = cp.Table(_build_retags())


def retag_of(path: Path_) -> Retag | None:
    """Return the re-tag row of an H1a fit output, or None.

    Raises
    ------
    ToolError
        If two rows match. That is a defect of the table.
    """
    return _one_row(RETAGS, path, "re-tag")  # type: ignore[return-value]


def chain_source(path: Path_) -> tuple[str, str, str]:
    """Return ``(chain, source, reason)`` for a leaf.

    The function reads the ``compare_pilot`` table first, then the override
    table. ``source`` is ``"table"``, ``"tightening"`` (a table chain
    ``network`` replaced by a network-independent chain), ``"override"``, or
    ``""`` for an untagged leaf. For an untagged leaf the chain and the reason
    are also empty.

    Raises
    ------
    ToolError
        If two rows of one table match the leaf.
    """
    found = cp.TABLE.matches(path)
    if (
        len(found) > 1
    ):  # Two table rules for one leaf are a defect of the table, not a tag.
        raise ToolError(cp.Table.explain(path, found))
    if found and found[0].chain:
        tight = TIGHTENINGS.matches(path)
        if tight and found[0].chain == "network":
            return tight[0].chain, "tightening", tight[0].reason
        return found[0].chain, "table", found[0].reason
    tag = tag_of(path)
    return (tag.chain, "override", tag.reason) if tag else ("", "", "")


def chain_of(path: Path_) -> str:
    """Return the chain tag of a leaf, or ``''`` if it is untagged."""
    return chain_source(path)[0]


def untagged_leaves(flat: dict[Path_, object]) -> list[Path_]:
    """Return the float leaves of a run that no table tags, sorted.

    Such a leaf is NOT COMPUTABLE: the tool does not guess a tolerance.
    """
    return sorted(
        path
        for path, value in flat.items()
        if is_float(value) and not chain_of(path)
    )


def untagged_census(flat: dict[Path_, object]) -> dict[str, int]:
    """Count the untagged float leaves of a run by block.

    The result is empty if the schema is complete, as plan amendment 3, item
    C4 requires.
    """
    out: dict[str, int] = defaultdict(int)
    for path in untagged_leaves(flat):
        out[loc(path)[1]] += 1
    return dict(sorted(out.items()))


def source_counts(flat: dict[Path_, object]) -> dict[str, int]:
    """Count the float leaves of a run by the source of their chain tag.

    The sources are ``table``, ``tightening``, ``override`` and ``untagged``.
    """
    out = {"table": 0, "tightening": 0, "override": 0, "untagged": 0}
    for path, value in flat.items():
        if is_float(value):
            out[chain_source(path)[1] or "untagged"] += 1
    return out


def tag_lines(flats: dict[str, dict[Path_, object]]) -> list[str]:
    """Return the report lines for ``--tags``.

    The lines give the whole override table, the re-tags and the
    tightenings. For each row they give the number of float leaves that it
    tags in each run, and its reason.
    """
    counts: dict[str, dict[str, int]] = {}
    for name, flat in flats.items():
        counts[name] = defaultdict(int)
        for path, value in flat.items():
            if is_float(value) and chain_source(path)[1] == "override":
                tag = tag_of(path)
                assert tag is not None
                counts[name][tag.pattern] += 1
    out = [
        f"chain tags assigned by override ({len(TAGS.rules)} patterns; the "
        "rest come from compare_pilot's rule table):"
    ]
    for tag in TAGS.rules:
        out.append(
            f"  {tag.pattern}: chain {tag.chain}, float leaves "
            + ", ".join(f"{counts[n][tag.pattern]} {n}" for n in flats)
        )
        out.append(f"      reason: {tag.reason}")
    out.append(
        "tolerance re-tags (OF-7, owner ruling of 2026-10-18; "
        f"{len(RETAGS.rules)} patterns; the chain stays, "
        "the tolerance rule is the A6 rule of the class):"
    )
    retag_counts: dict[str, dict[str, int]] = {
        name: defaultdict(int) for name in flats
    }
    for name, flat in flats.items():
        for path, value in flat.items():
            tag = retag_of(path) if is_float(value) else None
            if tag is not None:
                retag_counts[name][tag.pattern] += 1
    for tag in RETAGS.rules:
        out.append(
            f"  {tag.pattern}: class {tag.scale}, float leaves "
            + ", ".join(f"{retag_counts[n][tag.pattern]} {n}" for n in flats)
        )
        out.append(f"      reason: {tag.reason}")
    out.append(
        "chain tags tightened over compare_pilot's table "
        f"({len(TIGHTENINGS.rules)} patterns; network to a "
        "network-independent chain, never the reverse):"
    )
    for tag in TIGHTENINGS.rules:
        out.append(f"  {tag.pattern}: chain {tag.chain}")
        out.append(f"      reason: {tag.reason}")
    return out


def lm_name(path: Path_) -> str | None:
    """Return the LM summary name of a leaf under ``handling/**/lm``, or None.

    The result is None for a leaf that is not an LM summary.
    """
    return (
        path[-1]
        if "lm" in path
        and path[-1] in LM_SUMMARY
        and "handling" in (path[0], *path[2:3])
        else None
    )


@dataclass
class Comparison:
    """Hold the outcome of a comparison: all that the report prints.

    The fields are the tier, the leaf counts, the decided rows, the counts of
    the omitted leaves, the scopes of the differing counts, the 10x
    declarations, the TD table (None outside TD), the checks that are NOT
    COMPUTED, the exit code and its reasons, the untagged leaves, and the
    two flattened runs.
    """

    tier: Tier
    n_ref: int
    n_new: int
    n_common: int
    n_equal: int
    rows: list[Row]
    one_sided: list[Row]
    excluded: dict[str, dict[str, int]]
    scopes: list[tuple[str | None, str]]
    declared: dict[str, dict]
    td: dict | None
    not_computed: list[str]
    untagged: int
    exit_code: int
    reasons: list[str]
    census: dict[str, int] = field(default_factory=dict)
    untagged_leaves: list[Path_] = field(default_factory=list)
    flats: dict[str, dict[Path_, object]] = field(default_factory=dict)


def compare_leaves(
    ref_tree: dict, new_tree: dict, tier: Tier, tol_other: float = TOL_O3
) -> tuple:
    """Decide every differing and one-sided leaf under the given tier.

    Parameters
    ----------
    ref_tree, new_tree : dict
        The two parsed results trees.
    tier : Tier
        The selected tier.
    tol_other : float
        The tolerance of classes (b) to (g) (dimensionless).

    Returns
    -------
    tuple
        ``(rows, one_sided, n_equal, scopes, untagged)``: the rows for leaves
        present on both sides but different, the rows for leaves on one side
        only, the number of equal leaves, the scopes opened by differing counts,
        and the number of differing leaves with no chain tag.
    """
    ref, new = flatten(ref_tree), flatten(new_tree)
    rows: list[Row] = []
    n_equal = 0
    for path in sorted(set(ref) & set(new)):
        a, b = ref[path], new[path]
        if leaf_key(a) == leaf_key(b):
            n_equal += 1
            continue
        rows.append(Row(path, kind_of(a, b), a, b))
    one_sided = [
        Row(p, "only_ref", ref[p], None) for p in sorted(set(ref) - set(new))
    ]
    one_sided += [
        Row(p, "only_new", None, new[p]) for p in sorted(set(new) - set(ref))
    ]
    scopes: list[tuple[str | None, str]] = []
    for row in rows:
        scope = (
            count_scope(row.path, row.kind)
            if row.kind in ("int", "str")
            else None
        )
        if scope is not None:
            scopes.append(scope)
    untagged = 0
    for row in rows:
        untagged += decide(row, ref, tier, scopes, tol_other)
    for row in one_sided:
        decide_one_sided(row, scopes, tier)
    return rows, one_sided, n_equal, scopes, untagged


def decide_one_sided(row: Row, scopes: list, tier: Tier) -> None:
    """Decide a leaf that is present on one side only.

    Such a leaf is a failure, unless the tier is TD (then it is only
    reported) or the length of a list follows a differing count of its own
    block.
    """
    row.cls, row.rule = "structure", "present on both runs"
    if tier.name == "TD":
        row.outcome, row.note = "reported", "TD: no per-leaf rule"
    elif tier.name != "T0" and in_scope(scopes, row.path, star=False):
        row.outcome, row.note = (
            "listed",
            "shape follows a differing discrete count of its block",
        )
    else:
        row.outcome = "FAIL"


def decide(
    row: Row, ref: dict, tier: Tier, scopes: list, tol_other: float
) -> int:
    """Fill in the rule, tolerance and outcome of one differing leaf.

    The function sets ``row.cls``, ``rel``, ``tol``, ``rule`` and
    ``outcome``. ``ref`` is the flattened reference run, ``scopes`` the scopes
    of the differing counts, and ``tol_other`` the tolerance of classes (b) to
    (g).

    Returns
    -------
    int
        1 if the leaf has no chain tag in the ``compare_pilot`` rule table or
        the override table. Then the leaf is NOT COMPUTED, and the function
        decides nothing for it. The caller counts it. Otherwise 0.
    """
    path, a, b, kind = row.path, row.ref, row.new, row.kind
    name = path[-1]
    verdictlike = (
        kind == "bool"
        or (kind == "str" and is_verdict_str(name))
        or path[0] == "verdicts"
    )
    if kind == "float":
        row.cls, floor, row.defaulted = classify_float(ref, path)
        scale = scale_of(row.cls, a, floor)
        delta = (
            abs(a - b) if math.isfinite(a) and math.isfinite(b) else math.inf
        )
        row.rel = (
            (0.0 if delta == 0 else math.inf) if scale == 0 else delta / scale
        )
        row.metric = row.rel
    if path[0] == "config":
        row.cls, row.rule = "config", "config identical"
        if tier.name == "TD" and name in ("seed", "seed_id"):
            row.outcome, row.note = (
                "listed",
                "TD pairs are different realizations by design",
            )
        else:
            row.outcome, row.note = (
                "FAIL",
                "the two runs are not the same experiment",
            )
        return 0
    if tier.name == "TD":
        row.rule, row.outcome = "TD: no per-leaf tolerance", "reported"
        row.note = "verdict-type leaf" if verdictlike else ""
        return 0
    if tier.name == "T0":
        if kind == "float" and not tier.cpu_device:
            row.rule, row.outcome, row.note = (
                "T0 non-CPU: measured (10x rule)",
                "measured",
                "same device type",
            )
            row.for_10x = True
            return 0
        row.cls = row.cls or ("verdict" if verdictlike else kind)
        row.rule = "T0: bitwise"
        row.outcome = "DEF" if verdictlike else "FAIL"
        return 0
    # Tiers T1, T2 and T3.
    if kind in ("bool", "str", "none", "type", "other"):
        if kind == "str" and name in EVIDENCE_DIGESTS:
            row.cls, row.rule, row.outcome = "digest", "tier evidence", "listed"
            row.note = "selects the tier; printed in the evidence table"
        elif kind == "str" and name == "a5_leaf_digest":
            row.cls, row.rule, row.outcome = (
                "chain head",
                "listed beside H2c, H2d, H3c, oracle_recovery",
                "listed",
            )
            row.note = "OF-1: no license for 0.1 hw"
        elif verdictlike:
            row.cls, row.rule = "verdict", "every verdict identical"
            row.outcome, row.note = "DEF", "a verdict or flag differs"
        elif licensing_kind(path, kind) is not None:
            row.cls, row.rule, row.outcome = (
                "discrete",
                "A6 exception list",
                "listed",
            )
        else:
            row.cls, row.rule, row.outcome = "categorical", "exact", "FAIL"
            row.note = "type changed" if kind == "type" else "text differs"
        return 0
    if kind == "int":
        if name in CHAIN_HEAD_INTEGERS:
            row.cls, row.rule, row.outcome = (
                "chain head",
                "listed beside H2c, H2d, H3c, oracle_recovery",
                "listed",
            )
            row.note = "OF-1: no license for 0.1 hw"
        elif licensing_kind(path, "int") is not None:
            row.cls, row.rule, row.outcome = (
                "discrete",
                "A6 exception list",
                "listed",
            )
            if count_scope(path, "int") is None:
                row.note = (
                    "opens no scope (mirror, denominator or top-level sum)"
                )
        elif follows_k(scopes, path):
            row.cls, row.rule, row.outcome = (
                "discrete",
                "follows a differing K",
                "listed",
            )
        else:
            row.cls, row.rule, row.outcome = "integer", "exact", "FAIL"
        return 0
    # Float leaves.
    interval = interval_of(ref, path)
    if not chain_of(
        path
    ):  # No chain tag, so no tolerance is decided (no default chain).
        row.rule, row.outcome = UNTAGGED_RULE, "NOT COMPUTED"
        row.note = (
            "float leaf with no chain tag in compare_pilot's table or the "
            "override table"
        )
        row.for_10x = True
        return 1
    chain = chain_of(path)
    lm = lm_name(path)
    row.for_10x = True
    if lm == "median_iterations":
        row.cls, row.rule, row.tol, row.for_10x = (
            "lm",
            "median_iterations within 1",
            TOL_LM_ITERATIONS,
            False,
        )
        row.metric = abs(a - b)
        _pass_or(row, "FAIL")
    elif (
        in_scope(scopes, path, star=chain not in cp.NETWORK_INDEPENDENT)
        and interval is not None
    ):
        hw = 0.5 * (interval[1] - interval[0])
        row.rule, row.tol, row.for_10x = (
            "discrete scope: 0.1 hw",
            HW_FRACTION * hw,
            False,
        )
        row.metric = abs(a - b)
        _pass_or(row, "FAIL")
    elif (
        name in ("delay_jacobian_rel_err", "gain_rel_err")
        and "validation" in path
    ):
        row.cls, row.rule, row.tol, row.for_10x = (
            "V1",
            "V1 absolute",
            TOL_V1,
            False,
        )
        row.metric = abs(a - b)
        _pass_or(row, "FAIL")
    elif name.startswith("crlb_ratio_") and "validation" in path:
        row.cls, row.rule, row.tol, row.for_10x = (
            "V2",
            "V2 relative",
            TOL_V2,
            False,
        )
        row.metric = abs(a - b) / abs(a) if a else (0.0 if a == b else math.inf)
        _pass_or(row, "FAIL")
    elif (
        name in ("floor", "slope")
        and "fitted" in path
        and path[-2] in ("analog_proxy", "estimation_proxy")
    ):
        row.cls, row.rule, row.outcome, row.for_10x = (
            "head",
            "chain head: reported",
            "reported",
            False,
        )
        row.note = "fitted proxy coefficient (tolerance-stopped fit)"
    elif lm is not None:
        row.cls = "lm"
        lmrow(row, ref, tier, tol_other)
    elif (retag := retag_of(path)) is not None and (
        retag.scale == "g" or row.cls == "a"
    ):
        # An output of the tolerance-stopped H1a fit meets the section A6
        # rule of its class, not the 1e-12 rule of cp (owner ruling OF-7).
        if retag.scale == "a":
            row.rule, row.tol = "QoI / interval endpoint (OF-7 re-tag)", TOL_QOI
            _pass_or(row, "FAIL")
        else:
            row.rule, row.tol = "class (b) to (g) (OF-7 re-tag)", tol_other
            _pass_or(row, "FINDING")
    elif chain in cp.NETWORK_INDEPENDENT:
        row.rule, row.tol = f"{chain} chain relative", TOL_CHAIN
        row.metric = (
            abs(a - b) / abs(a)
            if a and math.isfinite(a) and math.isfinite(b)
            else (0.0 if a == b else math.inf)
        )
        _pass_or(row, "FAIL")
    elif row.cls == "a":
        row.rule, row.tol = "QoI / interval endpoint", TOL_QOI
        _pass_or(row, "FAIL")
    else:
        row.rule, row.tol = "class (b) to (g)", tol_other
        _pass_or(row, "FINDING")
    if (
        row.rule == "cp chain relative" and retag_of(path) is not None
    ):  # Class (a) needs the reference interval.
        row.note = (row.note + "; " if row.note else "") + (
            "OF-7 re-tag not applied: no reference interval, so the class (a) "
            "scale is undefined; cp 1e-12 kept"
        )
    if (
        row.outcome == "FAIL"
        and row.rule == "cp chain relative"
        and "H1a" in path
        and "by_noise" in path
        and (
            name == "ratio"
            or (path[-2] == "ratio_ci" and name in ("[0]", "[1]"))
        )
    ):
        row.note = (row.note + "; " if row.note else "") + OF7_POINTER
    return 0


def lm_rules(tier: Tier, path: Path_) -> str:
    """Return ``"T1"`` or ``"T2"``: the LM rules of an LM summary leaf.

    In section A6, T2 applies the LM bands (the T2 rules) to every LM
    summary. T3 is "network chain as T2, other chains as T1". Thus the
    ``eval`` kind (the estimates of the evaluation draws, which run the
    trained network) gets the T2 rules. The ``oracle`` and ``check`` kinds and
    the pooled summary keep the T1 rules. This is the strict default, until
    the mathematician gives the map from kind to chain.
    """
    if tier.name == "T2":
        return "T2"
    if tier.name == "T3":
        kind = (
            path[path.index("by_kind") + 1]
            if "by_kind" in path[:-1]
            else "pooled"
        )
        return "T2" if kind == "eval" else "T1"
    return "T1"


def lmrow(row: Row, ref: dict, tier: Tier, tol_other: float) -> None:
    """Decide the rule of an LM summary leaf.

    ``lm_rules`` selects the T1 rules or the T2 rules of section A6.
    ``ref`` is the flattened reference run, and ``tol_other`` the tolerance
    of classes (b) to (g).
    """
    a, b, path = row.ref, row.new, row.path
    rules = lm_rules(tier, path)
    name = path[-1]
    n = ref.get((*path[:-1], "n_estimates"))
    n = n if type(n) is int and n > 0 else None
    row.metric = abs(a - b) / abs(a) if a else (0.0 if a == b else math.inf)
    if name == "fraction_no_decrease":
        if rules == "T1":
            row.rule, row.tol, row.outcome = "T1: exact", 0.0, "FAIL"
            row.metric = abs(a - b)
        elif n is not None:
            row.rule, row.tol, row.metric = (
                "T2 rules: 3 sqrt(2 pbar (1 - pbar) / n) + 1/n",
                two_proportion_bound(a, b, n),
                abs(a - b),
            )
            _pass_or(row, "FAIL")
        else:
            row.rule, row.outcome, row.note = (
                "needs n_estimates",
                "NOT COMPUTED",
                "n_estimates absent",
            )
        return
    if rules == "T1":
        row.rule, row.tol = (
            "T1: LM summary relative 1e-8 (M7(i))",
            TOL_LM_SUMMARY,
        )
        _pass_or(row, "FAIL")
    elif name in ("median_residual", "p95_residual"):
        row.rule, row.outcome, row.for_10x = (
            "T2 rules: order-statistic band",
            "NOT COMPUTED",
            False,
        )
        row.note = (
            "needs the per-estimate dump (WU-0003.7b); relative difference "
            "shown"
        )
    else:
        row.cls = "c"
        scale = max(abs(a), 1.0 / n) if n else abs(a)
        row.metric = (
            abs(a - b) / scale if scale else (0.0 if a == b else math.inf)
        )
        row.rel = row.metric
        row.rule, row.tol = "class (c); no T2 tolerance in A6", tol_other
        if n:
            row.note = (
                f"two-proportion band {two_proportion_bound(a, b, n):.3g} "
                "(information)"
            )
        _pass_or(row, "FINDING")


# TD statistic.
def z_level() -> float:
    """Return the two-sided normal quantile of the primary level ``1 - 0.05/3``.

    The half-width of an interval divided by this factor is a standard error.
    """
    return NormalDist().inv_cdf(1.0 - (1.0 - PRIMARY_LEVEL) / 2.0)


def td_part(est0: float, ci0: list, est1: float, ci1: list) -> dict:
    """Compute the TD statistic of one primary part.

    Two runs with different data can still agree statistically. The function
    changes the interval of each estimate into a standard error. Then it
    gives the distance of the two estimates in standard errors.
    ``z_sym = |d| / sqrt(se0^2 + se1^2)`` uses ``se = hw / z_level`` for both
    runs. ``z_away`` uses the interval arms that face away from the other
    estimate (DEC-0027). If run 1 is above run 0, these are the lower arm of
    run 0 and the upper arm of run 1. Zero divided by zero is 0. A nonzero
    difference over a zero standard error is infinite. Only ``z_away`` fails
    a part (owner ruling OF-5). ``z_sym`` is information.

    Parameters
    ----------
    est0, est1 : float
        Estimates of the reference run and the new run.
    ci0, ci1 : list
        Their intervals ``[lo, hi]``.

    Returns
    -------
    dict
        ``d``, ``z_sym`` (information), ``z_away``, ``z_governing`` (equal to
        ``z_away``, the value the bound applies to), ``hw0`` and ``hw1``; or
        ``{"error": text}`` if an input is missing or not finite, or an arm is
        negative (the estimate lies outside its interval).
    """
    if (
        not isinstance(ci0, list)
        or not isinstance(ci1, list)
        or len(ci0) != 2
        or len(ci1) != 2
    ):
        return {"error": "interval missing"}
    if not all(
        is_number(v) and math.isfinite(v) for v in (est0, est1, *ci0, *ci1)
    ):
        return {"error": "estimate or interval missing or not finite"}
    zl = z_level()
    hw0, hw1 = 0.5 * (ci0[1] - ci0[0]), 0.5 * (ci1[1] - ci1[0])
    d = est1 - est0
    if d > 0:
        arm0, arm1 = est0 - ci0[0], ci1[1] - est1
    else:
        arm0, arm1 = ci0[1] - est0, est1 - ci1[0]
    if min(hw0, hw1, arm0, arm1) < 0:
        return {
            "error": (
                "negative half-width or arm (estimate outside its interval)"
            )
        }

    def ratio(se0: float, se1: float) -> float:
        """Return ``|d|`` over the combined standard error (the TD z value)."""
        den = math.hypot(se0, se1)
        return (0.0 if d == 0 else math.inf) if den == 0 else abs(d) / den

    z_away = ratio(arm0 / zl, arm1 / zl)
    return {
        "d": d,
        "z_sym": ratio(hw0 / zl, hw1 / zl),
        "z_away": z_away,
        "z_governing": z_away,
        "hw0": hw0,
        "hw1": hw1,
    }


def lookup(tree: object, keys: tuple[str, ...]) -> object:
    """Return ``tree[k1][k2]...`` for ``keys = (k1, k2, ...)``, or None.

    The result is None if a key is absent.
    """
    for key in keys:
        if not isinstance(tree, dict) or key not in tree:
            return None
        tree = tree[key]
    return tree


def td_statistic(ref_tree: dict, new_tree: dict) -> dict:
    """Compute the TD table over the primary parts of every system.

    There are 6 parts per system, 18 over three systems. If one run does not
    have a system, its 6 parts cannot be computed. They stay in the table,
    because amendment 2, item 5 fixes the number of parts. A part fails if and
    only if ``z_away > TD_BOUND`` (owner ruling OF-5). ``z_sym`` is computed
    and kept as information.

    Returns
    -------
    dict
        ``parts`` (rows with ``system``, ``part`` and the keys of ``td_part``
        or ``error``. ``fail`` is the away-arm rule), ``governing``
        (``"z_away"``: the form the bound applies to), ``expected`` (6 x
        systems), ``sum_sym`` (information), ``sum_away``, ``max_z`` (the
        largest governing ``z_away``), ``max_sym`` (information), ``max_away``,
        ``k`` (parts computed), ``n_error``, ``n_fail`` (``z_away`` only) and
        ``no_systems`` (True if neither run has a system).
    """
    ref_systems, new_systems = ref_tree.get("systems", {}), new_tree.get(
        "systems", {}
    )
    systems = sorted(set(ref_systems) | set(new_systems))
    parts, errors = [], 0
    for system in systems:
        r, n = ref_systems.get(system), new_systems.get(system)
        for name, point, interval in TD_PARTS:
            if r is None or n is None:
                res = {
                    "error": (
                        "system missing on the "
                        f"{'reference' if r is None else 'new'} run"
                    )
                }
            else:
                res = td_part(
                    lookup(r, point),
                    lookup(r, interval),
                    lookup(n, point),
                    lookup(n, interval),
                )
            res.update(system=system, part=name)
            errors += "error" in res
            res["fail"] = "error" not in res and res["z_away"] > TD_BOUND
            parts.append(res)
    good = [p for p in parts if "error" not in p]
    return {
        "parts": parts,
        "governing": TD_GOVERNING,
        "k": len(good),
        "n_error": errors,
        "n_fail": sum(p["fail"] for p in good),
        "expected": len(TD_PARTS) * len(systems),
        "sum_sym": sum(p["z_sym"] ** 2 for p in good),
        "sum_away": sum(p["z_away"] ** 2 for p in good),
        "max_z": max((p["z_away"] for p in good), default=0.0),
        "max_sym": max((p["z_sym"] for p in good), default=0.0),
        "max_away": max((p["z_away"] for p in good), default=0.0),
        "no_systems": not systems,
    }


# Comparison of two runs.
def declarations(rows: list[Row]) -> dict[str, dict]:
    """Apply the 10x rule to each class group, (a) and (b) to (g).

    The rule uses only the float rows with ``for_10x`` set.

    Returns
    -------
    dict
        For each group: the number of leaves, the largest relative
        difference and its leaf, the declared tolerance, True if it is above
        the O3 ceiling, and the number of leaves in class (g) by default.
    """
    out = {}
    for label, classes in (
        ("(a)", ("a",)),
        ("(b) to (g)", ("b", "c", "d", "e", "f", "g")),
    ):
        pool = [
            r
            for r in rows
            if r.for_10x
            and r.kind == "float"
            and r.cls in classes
            and r.rel is not None
        ]
        worst = max(pool, key=lambda r: r.rel, default=None)
        max_rel = worst.rel if worst else 0.0
        declared = declared_tolerance(max_rel)
        out[label] = {
            "n": len(pool),
            "max_rel": max_rel,
            "argmax": "/".join(worst.path) if worst else "",
            "declared": declared,
            "o3": declared is not None and declared > TOL_O3,
            "defaulted": sum(r.defaulted for r in pool),
        }
    return out


def compare_trees(
    ref_tree: dict,
    new_tree: dict,
    tol_other: float = TOL_O3,
    allow_not_computed: bool = False,
) -> Comparison:
    """Compare two parsed results trees.

    This is the entry point for other code, such as the GPU reproducibility
    test. The function selects the tier and decides each leaf. Then it
    applies the 10x rule, computes the TD statistic for a TD pair, and sets
    the exit code.

    Parameters
    ----------
    ref_tree, new_tree : dict
        The reference and the new results.
    tol_other : float
        The tolerance of classes (b) to (g), in ``(0, TOL_O3]``
        (dimensionless).
    allow_not_computed : bool
        If True, necessary checks that are NOT COMPUTED do not change the exit
        code. An untagged float leaf is never waived.

    Returns
    -------
    Comparison
        The outcome, with the exit code.

    Raises
    ------
    ToolError
        If ``tol_other`` is outside ``(0, TOL_O3]``.
    """
    if not 0 < tol_other <= TOL_O3:
        raise ToolError(
            f"--tol-other {tol_other:g} is outside (0, {TOL_O3:g}]: a class "
            "tolerance above the O3 "
            "ceiling is an O3 finding that A6 does not let the tool adopt "
            "(stricter reading)"
        )
    tier = select_tier(ref_tree, new_tree)
    flat_ref, flat_new = flatten(ref_tree), flatten(new_tree)
    excluded = {
        "ref": excluded_counts(ref_tree),
        "new": excluded_counts(new_tree),
    }
    reasons: list[str] = []
    # A float leaf with no chain tag is NOT COMPUTABLE.
    unc = sorted(
        set(untagged_leaves(flat_ref)) | set(untagged_leaves(flat_new))
    )
    flats = {"REF": flat_ref, "NEW": flat_new}
    if tier.name == "undetermined":
        return Comparison(
            tier,
            len(flat_ref),
            len(flat_new),
            0,
            0,
            [],
            [],
            excluded,
            [],
            {},
            None,
            [],
            0,
            EXIT_UNDETERMINED,
            [
                "tier undetermined: "
                + "; ".join(tier.missing)
                + " (no T0 to T3 tolerance applied)"
            ],
            untagged_census(flat_ref),
            unc,
            flats,
        )
    rows, one_sided, n_equal, scopes, untagged = compare_leaves(
        ref_tree, new_tree, tier, tol_other
    )
    td = td_statistic(ref_tree, new_tree) if tier.name == "TD" else None
    not_computed: list[str] = []
    if tier.name in ("T1", "T2", "T3") and any(lm_name(p) for p in flat_ref):
        if tier.name in ("T1", "T3"):
            not_computed.append(
                "LM per-estimate check (B1 item 2)"
                + (
                    " for the oracle and check kinds and the pooled summary"
                    if tier.name == "T3"
                    else ""
                )
                + ": needs the per-estimate arrays of the WU-0003.7b dump"
            )
        if tier.name in ("T2", "T3"):
            not_computed.append(
                "LM order-statistic bands for median_residual and p95_residual "
                "(M7(ii))"
                + (" of the eval kind" if tier.name == "T3" else "")
                + ": needs the per-estimate arrays of the WU-0003.7b dump"
            )
    if any(
        r.outcome == "NOT COMPUTED" and r.note == "n_estimates absent"
        for r in rows
    ):
        not_computed.append(
            "fraction_no_decrease needs n_estimates, absent from a cell"
        )
    declared = declarations(rows) if tier.name != "TD" else {}
    fails = [
        r
        for r in (*rows, *one_sided)
        if r.outcome in ("FAIL", "FINDING", "DEF")
    ]
    code = EXIT_OK
    if fails:
        code = EXIT_FAIL
        reasons.append(f"{len(fails)} leaf failures or findings")
    if tier.name == "T0" and any(d["o3"] for d in declared.values()):
        code = EXIT_FAIL
        reasons.append("O3: a declared tolerance exceeds 1e-4")
    if td is not None:
        if td["n_fail"]:
            code = EXIT_FAIL
            reasons.append(
                f"TD: {td['n_fail']} of {td['k']} parts exceed {TD_BOUND} "
                f"({TD_GOVERNING})"
            )
        if td["n_error"] or td["no_systems"]:
            code = code if code == EXIT_FAIL else EXIT_UNDETERMINED
            reasons.append(f"TD: {td['n_error']} parts cannot be computed")
    if unc:
        by_block = defaultdict(int)
        for path in unc:
            by_block[loc(path)[1]] += 1
        reasons.append(
            f"{len(unc)} float leaves have no chain tag: NOT COMPUTABLE ("
            + ", ".join(f"{b} {n}" for b, n in sorted(by_block.items()))
            + f"; first {show_path(unc[0])})"
        )
        # --allow-not-computed never waives this.
        code = code if code == EXIT_FAIL else EXIT_UNDETERMINED
    if code == EXIT_OK and not_computed and not allow_not_computed:
        code = EXIT_UNDETERMINED
        reasons.append(f"{len(not_computed)} required checks NOT COMPUTED")
    return Comparison(
        tier,
        len(flat_ref),
        len(flat_new),
        len(set(flat_ref) & set(flat_new)),
        n_equal,
        rows,
        one_sided,
        excluded,
        scopes,
        declared,
        td,
        not_computed,
        untagged,
        code,
        reasons,
        untagged_census(flat_ref),
        unc,
        flats,
    )


def load(path: Path) -> dict:
    """Read a ``results.json`` from a file or a run directory.

    The function does not change the file.

    Raises
    ------
    ToolError
        If the file cannot be read or is not a results file (no ``systems``
        block).
    """
    target = path / "results.json" if path.is_dir() else path
    try:
        tree = json.loads(target.read_text())
    except (OSError, ValueError) as exc:
        raise ToolError(f"cannot read {target}: {exc}") from exc
    if not isinstance(tree, dict) or "systems" not in tree:
        raise ToolError(f"{target} is not a results.json (no 'systems' block)")
    return tree


# Report.
def show_path(path: Path_) -> str:
    """Return the ``/``-joined text of a path."""
    return "/".join(path)


def tag_summary(cmp: Comparison) -> list[str]:
    """Return the report lines on the chain tags.

    The lines give the count for each source and run, the untagged leaves by
    block, and the reason of each override or re-tag of a differing leaf.
    """
    parts = []
    for name, flat in cmp.flats.items():
        c = source_counts(flat)
        parts.append(
            f"{name}: compare_pilot table {c['table']}, tightened "
            f"{c['tightening']}, "
            f"override {c['override']}, untagged {c['untagged']}"
        )
    out = [
        "chain tags of the float leaves (config included; untagged leaves are "
        "NOT COMPUTABLE, exit 2): " + "; ".join(parts)
    ]
    if cmp.untagged_leaves:
        out.append(
            "  untagged by block (REF): "
            + (", ".join(f"{b} {n}" for b, n in cmp.census.items()) or "none")
            + f"; differing untagged leaves not computed: {cmp.untagged}; "
            "first: " + ", ".join(show_path(q) for q in cmp.untagged_leaves[:5])
        )
    used: dict[str, list[Row]] = defaultdict(list)
    for r in cmp.rows:
        if (
            r.kind
            != "float"
            # Only a float leaf needs a chain. An ambiguous tag of a leaf that
            # is not a float must not stop the report.
        ):
            continue
        chain, source, reason = chain_source(r.path)
        if source in ("override", "tightening"):
            used[
                f"{source} "
                f"{(tag_of(r.path) or TIGHTENINGS.matches(r.path)[0]).pattern}"
            ].append(r)
    for key in sorted(used):
        chain, _, reason = chain_source(used[key][0].path)
        out.append(
            f"  {key}: chain {chain}, {len(used[key])} differing leaves; "
            f"reason: {reason}"
        )
    retagged: dict[str, list[Row]] = defaultdict(list)
    for r in cmp.rows:
        tag = retag_of(r.path) if r.kind == "float" else None
        if tag is not None and r.rule.endswith("(OF-7 re-tag)"):
            retagged[tag.pattern].append(r)
    for pattern in sorted(retagged):
        tag = retag_of(retagged[pattern][0].path)
        assert tag is not None
        out.append(
            f"  OF-7 re-tag {pattern}: class {tag.scale}, "
            f"{len(retagged[pattern])} differing leaves; "
            f"reason: {tag.reason}"
        )
    return out


def render(
    cmp: Comparison,
    ref_path: str,
    new_path: str,
    show: int = 20,
    every: bool = False,
    tags: bool = False,
) -> list[str]:
    """Return the text report as a list of lines.

    Parameters
    ----------
    cmp : Comparison
        The result of ``compare_trees``.
    ref_path, new_path : str
        The names printed at the top.
    show : int
        The number of leaves to list in a group that passed.
    every : bool
        If True, list each difference and each evidence row.
    tags : bool
        If True, also print the whole override table with its reasons.
    """
    out = [LABEL, f"NOTE: {REVIEW}", f"REF: {ref_path}", f"NEW: {new_path}"]
    tier = cmp.tier
    out.append(
        f"tier: {tier.name}"
        + (f" ({'; '.join(tier.reasons)})" if tier.reasons else "")
    )
    if tier.name == "undetermined":
        out += [f"  missing selecting leaf: {m}" for m in tier.missing]
        out.append(
            "no T0 to T3 tolerance applied; for runs that predate the "
            "selecting leaves use --td-only"
        )
    else:
        for system, group, status in tier.evidence:
            if status != "equal" or every:
                out.append(f"  evidence {system}/{group}: {status}")
        if tier.name == "TD" and tier.only_trajectory_digest:
            out.append(
                "  TD selected only by main_digest / estimator_digest: "
                "per-leaf differences listed below (report only)"
            )
        if tier.name == "TD" and tier.devices_differ:
            out.append(
                "  TD between two devices triggers O4 (owner choice of "
                "confirmatory device)"
            )
    if tier.name == "undetermined":
        out.append(f"leaves: REF {cmp.n_ref}, NEW {cmp.n_new} (not compared)")
    else:
        out.append(
            f"leaves: REF {cmp.n_ref}, NEW {cmp.n_new}, union "
            f"{cmp.n_ref + cmp.n_new - cmp.n_common}, "
            f"common {cmp.n_common}, equal {cmp.n_equal}, different "
            f"{len(cmp.rows)}, "
            f"one-sided {len(cmp.one_sided)}"
        )
    for side in ("ref", "new"):
        out.append(
            f"excluded ({side}): provenance {cmp.excluded[side]['provenance']} "
            "leaves, "
            f"timing {cmp.excluded[side]['timing']} leaves"
        )
    out += tag_summary(cmp)
    if tags:
        out += tag_lines(cmp.flats)
    if tier.name == "undetermined":
        return out + [
            f"RESULT: UNDETERMINED (exit {cmp.exit_code}): "
            + "; ".join(cmp.reasons)
        ]
    if any(OF7_POINTER in r.note for r in cmp.rows):
        out.append("pointer: " + OF7_POINTER)
    if cmp.scopes:
        out.append(
            "discrete counts that differ (scope of the 0.1 hw exception): "
            + ", ".join(sorted({f"{s or '*'}/{b}" for s, b in cmp.scopes}))
        )
    groups: dict[tuple[str, str, str], list[Row]] = defaultdict(list)
    for row in (*cmp.rows, *cmp.one_sided):
        groups[(row.rule, row.cls, row.outcome)].append(row)
    out.append(
        "differences by rule (every FAIL, FINDING and DEF is listed; a pass "
        "group lists its first "
        f"{show}{'' if not every else ', all with --all'}):"
    )
    for (rule, cls, outcome), members in sorted(
        groups.items(), key=lambda kv: kv[0]
    ):
        shown = [(r.metric if r.metric is not None else r.rel) for r in members]
        rels = [v for v in shown if v is not None]
        worst = max(
            zip(shown, members), key=lambda t: -1.0 if t[0] is None else t[0]
        )[1]
        out.append(
            f"  [{outcome}] {rule} (class {cls or '-'}): {len(members)} leaves"
            + (
                f", max metric {max(rels):.3g} at {show_path(worst.path)}"
                if rels
                else ""
            )
        )
        limit = (
            len(members)
            if (outcome in ("FAIL", "FINDING", "DEF") or every)
            else show
        )
        for r in members[:limit]:
            out.append(
                f"      {show_path(r.path)}: {fmt_num(r.ref)} -> "
                f"{fmt_num(r.new)}"
                + (f" rel {r.rel:.3g}" if r.rel is not None else "")
                + (
                    f" metric {r.metric:.3g}"
                    if r.metric is not None and r.metric != r.rel
                    else ""
                )
                + (f" tol {r.tol:.3g}" if r.tol is not None else "")
                + (f" ({r.note})" if r.note else "")
            )
    defs = [r for r in cmp.rows if r.outcome == "DEF"]
    for r in defs:
        out.append(
            f"DEF: verdict or flag differs at {show_path(r.path)}: {r.ref!r} "
            f"-> {r.new!r}"
        )
    verdict_td = [
        r
        for r in cmp.rows
        if tier.name == "TD" and r.note == "verdict-type leaf"
    ]
    if verdict_td:
        out.append(
            f"TD: {len(verdict_td)} verdict-type leaves differ (reported, no "
            "failure):"
        )
        out += [
            f"      {show_path(r.path)}: {r.ref!r} -> {r.new!r}"
            for r in verdict_td[:show]
        ]
    if cmp.declared:
        out.append("10x rule (ROADMAP; classes per note M2):")
        for label, d in cmp.declared.items():
            tol = (
                "bitwise on the same device type"
                if d["declared"] is None
                else f"{d['declared']:.0e}"
            )
            out.append(
                f"  class {label}: {d['n']} leaves, max rel {d['max_rel']:.3g}"
                + (f" at {d['argmax']}" if d["argmax"] else "")
                + f" -> declared {tol}"
                + (
                    f"; {d['defaulted']} leaves in the default class (g)"
                    if d["defaulted"]
                    else ""
                )
                + (
                    (
                        "; O3 FINDING: above 1e-4"
                        if tier.name == "T0"
                        else "; above 1e-4 (information: this pair is not "
                        "the R1/R2 calibration)"
                    )
                    if d["o3"]
                    else ""
                )
            )
    if cmp.td is not None:
        out += render_td(cmp.td)
    if cmp.not_computed:
        out.append("NOT COMPUTED:")
        out += [f"  {item}" for item in cmp.not_computed]
    out.append(
        f"RESULT: {['PASS', 'FAIL', 'UNDETERMINED'][cmp.exit_code]} (exit "
        f"{cmp.exit_code})"
        + (": " + "; ".join(cmp.reasons) if cmp.reasons else "")
    )
    return out


def render_td(td: dict) -> list[str]:
    """Return the lines of the TD table."""
    out = [
        f"TD statistic: z_level {z_level():.4f}, bound {TD_BOUND} on z_away "
        "per part (the away-arm standard error, "
        "DEC-0027; owner ruling OF-5 of 2026-10-18); z_sym is information "
        "only and fails no part",
        f"  {'system':9s} {'part':17s} {'d':>9s} {'z_sym (information)':>19s} "
        f"{'z_away (governs)':>16s} "
        f"{'hw1/hw0':>8s}  status",
    ]
    for p in td["parts"]:
        if "error" in p:
            out.append(
                f"  {p['system']:9s} {p['part']:17s} NOT COMPUTABLE: "
                f"{p['error']}"
            )
            continue
        ratio = p["hw1"] / p["hw0"] if p["hw0"] else math.inf
        out.append(
            f"  {p['system']:9s} {p['part']:17s} {p['d']:9.4f} "
            f"{p['z_sym']:19.2f} {p['z_away']:16.2f} "
            f"{ratio:8.3f}  {'FAIL' if p['fail'] else 'ok'}"
        )
    out.append(
        f"  parts computed {td['k']} of {td['expected']} expected (cannot be "
        f"computed: {td['n_error']}); sum z^2 away "
        f"{td['sum_away']:.2f}, symmetric (information) {td['sum_sym']:.2f}; "
        f"max z away {td['max_away']:.2f}, "
        f"symmetric (information) {td['max_sym']:.2f}; failing parts (z_away > "
        f"{TD_BOUND}) {td['n_fail']}"
    )
    return out


def run_td_only(
    ref_tree: dict, new_tree: dict, ref_path: str, new_path: str
) -> tuple[list[str], int]:
    """Run ``--td-only``: the TD table, with no tier and no leaf comparison.

    ``ref_path`` and ``new_path`` are the names printed at the top. The
    result is the report lines and the exit code.
    """
    td = td_statistic(ref_tree, new_tree)
    code = (
        EXIT_FAIL
        if td["n_fail"]
        else (
            EXIT_UNDETERMINED if td["n_error"] or td["no_systems"] else EXIT_OK
        )
    )
    out = [
        LABEL,
        f"NOTE: {REVIEW}",
        f"REF: {ref_path}",
        f"NEW: {new_path}",
        "mode: --td-only (no tier selection, no per-leaf comparison)",
        *render_td(td),
        f"RESULT: {['PASS', 'FAIL', 'UNDETERMINED'][code]} (exit {code})",
    ]
    return out, code


def main(argv: list[str] | None = None) -> int:
    """Run the command line and return the exit code."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("ref", type=Path)
    ap.add_argument("new", type=Path)
    ap.add_argument(
        "--tol-other",
        type=float,
        default=TOL_O3,
        help=(
            "class (b) to (g) tolerance of T1 to T3 (default 1e-4, the O3 "
            "ceiling)"
        ),
    )
    ap.add_argument("--show", type=int, default=20)
    ap.add_argument(
        "--all",
        action="store_true",
        help="list every difference and every evidence row",
    )
    ap.add_argument("--allow-not-computed", action="store_true")
    ap.add_argument("--td-only", action="store_true")
    ap.add_argument(
        "--tags",
        action="store_true",
        help=(
            "also print the override table of chain tags with the leaf counts "
            "and the reasons"
        ),
    )
    try:
        args = ap.parse_args(argv)
    except SystemExit as exc:
        return EXIT_UNDETERMINED if exc.code else EXIT_OK
    try:
        if (
            not (args.tol_other > 0 and math.isfinite(args.tol_other))
            or args.show < 0
        ):
            raise ToolError(
                "--tol-other must be positive and finite, --show not negative"
            )
        if args.tol_other > TOL_O3 and not args.td_only:
            raise ToolError(
                f"--tol-other {args.tol_other:g} is above the O3 ceiling "
                f"{TOL_O3:g}: refused "
                "(A6: such a tolerance is a finding, never adopted silently)"
            )
        ref_tree, new_tree = load(args.ref), load(args.new)
        if args.td_only:
            lines, code = run_td_only(
                ref_tree, new_tree, str(args.ref), str(args.new)
            )
        else:
            cmp = compare_trees(
                ref_tree, new_tree, args.tol_other, args.allow_not_computed
            )
            lines, code = (
                render(
                    cmp,
                    str(args.ref),
                    str(args.new),
                    args.show,
                    args.all,
                    args.tags,
                ),
                cmp.exit_code,
            )
    except ToolError as exc:
        print(f"compare_runs: error: {exc}", file=sys.stderr)
        return EXIT_UNDETERMINED
    print("\n".join(lines))
    return code


if __name__ == "__main__":
    sys.exit(main())
