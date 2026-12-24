#!/usr/bin/env python3
"""Measure how the PLP results change when the LM iteration count doubles.

The study compares two forecasters. *CP*, the analog forecaster (context
parroting), copies the future of the nearest past delay vector. *PLP*, the
physics-based forecaster (latent-state propagation), estimates the hidden
state, then integrates the known equations. PLP estimates the state with
the Levenberg-Marquardt (LM) method, which improves a guess in steps. One
step is one *iteration*, and the default is 15 iterations.

The tool checks if 15 iterations are enough. An *arm* is one study run at
one iteration count: 15, 30 or 60. If each doubling changes the results by
less than 10% of the interval half-width, 15 iterations are enough. The
tool uses one development run only (DEV-0, never the sealed seed). Thus
the answer is conditional on one realization of the data, and it is not a
hypothesis test. The study design is docs/study/proposal_and_methods_v3.md
(v3). The plan and the decision rule are in
docs/agent/records/work/WU-0005.6-lm-doubling.md (iteration-doubling plan).

The package ``lpcstudy`` does not import this tool. At module level, the
tool imports only ``lpcstudy.budget`` and the presets. Only ``probe``
imports the estimator and the pipeline code. A *quantity of interest*
(QoI) is one of the five budget quantities of ``lpcstudy.budget``: H2a(i),
H2a(ii), H2b(i), H2b(ii) and H3c (v3, section 2). H2a is "Separation:
once the seeds are fixed, w* does not depend on horizon or instability".
H2b is "w* rises with noise level, and with library size below
saturation". H3c is "A few regimes cost almost nothing against the closed
form". Here ``w*`` is the best weight on CP (Theorem P1 in
docs/study/proposal_and_methods_v3.md). A QoI has one or more *parts*,
each with an interval and a verdict.
H2a(ii) has a zero part and an interior part. The tool has three
subcommands::

    python3 tools/lm_doubling.py compare RUN15 RUN30 [RUN60]
        [--probe PROBE_JSON] [--json OUT]
    python3 tools/lm_doubling.py probe --preset smoke|pilot --seed-id DEV-n
        --out DIR [--steps 15 30 60 120] [--systems S...]
        [--results K=PATH ...] [--per-estimate]
    python3 tools/lm_doubling.py identical RESULTS_A RESULTS_B

``compare`` is the comparison at the level of the QoIs (printed as "Part
B"). It reads the ``results.json`` of the runs made with
``--estimator-refine-steps`` 15, 30 and 60 (a run directory or the file).
For each system and QoI part, it reports at each arm the point estimate,
the interval, the number of states n, the failed resamples and the
verdict. Then it reports these items:

* the signed changes relative to *hw*, the half-width of the interval of
  the 15 arm.
* *d1*, the largest absolute change from 15 to 30 over the point and both
  interval ends, relative to hw, with the component that sets it.
* *d2*, the same quantity from 30 to 60, and the bound ``S = d1 + 2 d2``.
* the class of the decision rule (printed as "Rule R"): N (negligible), X
  (not negligible) or U (not certified). The label "endpoint-limited"
  marks a part where the point estimate alone gives a different class.
* the verdict of each verdict-bearing hypothesis, the LM summaries of
  ``handling.cells[*].lm``, and the membership counts.
* the *pairing check* (printed as "C0"): a leaf of the results that cannot
  read a PLP output is bitwise equal at all arms. A difference halts the
  study.
* the *prefix check* (printed as "P1"): the ``lm`` summaries move
  monotonically across the arms, exactly.
* the transfer scaling to the full study size (reported, never applied).

With ``--probe``, ``compare`` also reads the *tail ratio* ``r_A`` of the
same run (see ``tail_ratio``).

``probe`` is the study for each estimate (printed as "Part A"). It
rebuilds the networks of the study on the development seed. For each
level of ``--steps``, it estimates again every PLP input of the five QoIs.
It uses the estimator that ``derive_estimator`` rebuilds, and it calls
``forecast_draws`` in the chunks of the pipeline. It writes
``probe_<preset>.json`` and an ``.npz`` file of the totals of each state.
The ``.npz`` file has the arrays of each estimate only with
``--per-estimate``. With ``--results``, it does the *reproduction check*
(printed as "P0"): the pooled ``lm_summary`` is exactly equal to the
stored one. It always does the prefix check for each estimate. It refuses
a seed id that is not a development id, any argument that names the
sealed run, and the ``full`` preset. It also refuses to start if a preset
run is active. It takes ``flock -n`` on the GPU lock (exit 75 if the lock
is held, and it never waits). It runs on the CPU with the thread variables
of ``tools/run_preset.sh``.

``identical`` compares two ``results.json`` files leaf by leaf (floats by
bit pattern). It leaves out the ``provenance`` block and every leaf named
``seconds``. It is the *neutrality check*: a run with
``--estimator-refine-steps 15`` is identical to a run without the flag.

Exit codes:

* 0: no finding.
* 1: a halting finding. The pairing, reproduction or prefix check fails,
  no leaf differs between two arms, or ``identical`` finds a difference.
* 2: unreadable input, or a usage error.
* 64: refusal.
* 75: the GPU lock is held.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import math
import os
import re
import struct
import subprocess
import sys
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from lpcstudy import budget  # noqa: E402  (after sys.path, and no jax)
from lpcstudy.config import PRESETS  # noqa: E402


def make_label(seed_id: str | None) -> str:
    """Return the label printed above every output.

    The label uses the seed id that the runs recorded, never a fixed one. A
    development seed id (``DEV-n``) gets the label DEVELOPMENT. Any other
    value gets the label UNVERIFIED, so that nobody reads it as a
    confirmatory result.
    """
    kind = (
        "DEVELOPMENT"
        if isinstance(seed_id, str) and seed_id.startswith("DEV-")
        else "UNVERIFIED"
    )
    return (
        f"{kind} ({seed_id or 'seed id not recorded'}): conditional on one "
        f"realization; "
        "not a hypothesis test"
    )


# Exit code of a refused request.
EXIT_REFUSED = 64
# Exit code when the GPU lock is held.
EXIT_BUSY = 75
# Iteration counts of the arms that ``compare`` reads.
ARMS = (15, 30, 60)
# Iteration counts (levels) that ``probe`` runs by default.
LEVELS = (15, 30, 60, 120)
# Level whose ``nu`` scales the change of each estimate, in iterations.
REFERENCE_LEVEL = 30
TOLERANCE = 0.1
"""Tolerance for one estimate, as a fraction of ``rho * nu`` (1).

The decision rule uses the same value as its limit on ``d1``."""
HALF = 0.5
"""Ratio bound of the decision rule (dimensionless).

If each later change is at most half of the one before, the sum of the
later changes is at most ``d2``, by the geometric series."""
BLOCK = 5
"""Block length of the batch-means standard error, in consecutive states.

It is the dependence model of the study."""
# Components of a part: the point estimate and the two interval ends.
COMPONENTS = ("pt", "lo", "hi")
KINDS = ("oracle", "eval", "check")
"""Kinds of noise draws, as ``handling.KINDS``.

A test makes sure that the two are equal, so this tool does not import the
pipeline here."""
CHUNK_TRAJ = 6000
"""Chunk size of ``ensemble_moments`` and ``evaluation_draws``.

The value is the default of both, in trajectories."""
LM_COUNTS = (
    "lm_nonfinite_cost",
    "lm_nonfinite_jacobian",
    "invariant_mean_replacements",
    "nu_replacements",
)
"""Counters of ``handling.cells[*].by_kind[*].counts``.

The reproduction check compares them."""
# Thread variables that ``tools/run_preset.sh`` sets from LPC_THREADS.
THREAD_VARIABLES = (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "PJRT_NPROC",
    "NPROC",
)

QOI_GROUP = {
    "H2a(i)": "H2a",
    "H2a(ii)": "H2a",
    "H2b(i)": "H2b(i)",
    "H2b(ii)": "H2b(ii)",
    "H3c": "H3c",
}
"""Group of probe segments whose PLP inputs feed each QoI."""
SIZE_KEY = {
    "H2a(i)": "n_test",
    "H2a(ii)": "n_test",
    "H2b(i)": "n_test_sweep",
    "H2b(ii)": "n_test_sweep",
    "H3c": "n_test",
}
"""Configuration key of the sample size of each QoI.

The transfer projection uses it: 500 to 1000 states for ``n_test``, and
300 to 1000 for ``n_test_sweep``."""

# Read one QoI part from a results dictionary (``compare``).
POINT_PATH: dict[str, tuple[str, ...]] = {
    "H2a(i)": ("median_range",),
    "H2b(i)": ("noise", "mean_state_spearman"),
    "H2b(ii)": ("library_change", "mean_change"),
    "H3c": ("A5_over_A4_mse",),
}
VERDICT_PATH: dict[str, tuple[str, ...]] = {
    "H2a(i)": ("part_i_verdict",),
    "H2b(i)": ("noise", "verdict"),
    "H2b(ii)": ("library_change", "verdict"),
    "H3c": ("verdict",),
}
"""Paths of the point estimate and the verdict in the results of a QoI.

They are beside the interval that ``budget._parts_of`` reads. H2a(ii) has
one point (``partial_corr``) and one verdict for each part, under
``part_ii``, so it is not in these tables."""

SINGLE_STATISTICS: dict[str, tuple[tuple[str, ...], ...]] = {
    "H1b": (("PLP", "slope"),),
    "H1c": (("PLP", "median_ratio"),),
    "H2c": (("A4_minus_A2", "mean"), ("A4_minus_A0", "mean")),
    "H2d": (("in_distribution_excess",),),
    "H3b": (("weight_lambda", "importance"), ("D", "value")),
}
"""Verdict-bearing hypotheses with one statistic in natural units.

Each value is the paths of the statistic in the results of a system, one
for each decision. The other hypotheses have more statistics, and the
report gives their verdict only. The v3 titles (section 2) are:

* H1b, "PLP error = seed x amplifier".
* H1c, "Horizon law: horizon grows with log tolerance at rate 1/Lambda".
* H2c, "The closed-form allocator beats a global weight and the better
  single forecaster".
* H2d, "The closed form is within 10% of a learned allocator".
* H3b, "Instability sets the horizon, not the weight"."""


@dataclass(frozen=True)
class Est:
    """Hold one part of one QoI in one system at one arm, as stored.

    Attributes
    ----------
    pt, lo, hi : float or None
        Point estimate and the two interval ends, in the units of the QoI.
        None if not stored. Infinite values stay.
    n, failed : int or None
        Number of states and number of failed resamples.
    verdict : str or None
        Verdict of this part.
    mc_se : tuple or None
        ``ci_mc_se`` (lower, upper): the Monte Carlo standard errors of the
        two interval ends, if stored (units of the QoI).
    """

    pt: float | None = None
    lo: float | None = None
    hi: float | None = None
    n: int | None = None
    failed: int | None = None
    verdict: str | None = None
    mc_se: tuple | None = None

    def value(self, component: str) -> float | None:
        """Return the ``pt``, ``lo`` or ``hi`` value."""
        return getattr(self, component)

    def complete(self, components: Sequence[str] = COMPONENTS) -> bool:
        """Return True if every named component is stored (not None)."""
        return all(self.value(c) is not None for c in components)


def _number(value: object) -> float | None:
    """Return ``float(value)`` for a real number, or None for other values.

    A ``bool`` is not a number here.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _walk(node: object, path: Sequence[str]) -> object:
    """Return the node at a path of keys, or None if a key is absent."""
    for key in path:
        if not isinstance(node, Mapping) or key not in node:
            return None
        node = node[key]
    return node


def extract_parts(system: Mapping, qoi: str) -> dict[str, Est] | None:
    """Return the parts of one QoI in the results of one system, by label.

    The result is None if the QoI is absent. The intervals, ``n`` and the
    failed resamples come from ``budget._parts_of``, the reader of the
    budget. Thus this tool and the budget read the file in the same way. The
    point estimate and the verdict come from ``POINT_PATH`` and
    ``VERDICT_PATH``: one named key for each part, beside the interval.
    """
    parts = budget._parts_of(qoi, system)
    if parts is None:
        return None
    result = system.get(budget.QOI_KEYS[qoi])
    out: dict[str, Est] = {}
    for part in parts:
        if qoi == "H2a(ii)":
            node = _walk(result, ("part_ii", part.label))
            point, verdict = _walk(node, ("partial_corr",)), _walk(
                node, ("verdict",)
            )
        else:
            point = _walk(result, POINT_PATH[qoi])
            verdict = _walk(result, VERDICT_PATH.get(qoi, ("verdict",)))
        ci = (
            part.ci
            if isinstance(part.ci, (list, tuple)) and len(part.ci) == 2
            else None
        )
        se = tuple(part.se) if isinstance(part.se, (list, tuple)) else None
        out[part.label] = Est(
            pt=_number(point),
            lo=_number(ci[0]) if ci else None,
            hi=_number(ci[1]) if ci else None,
            n=part.n_states,
            failed=part.n_failed,
            verdict=verdict if isinstance(verdict, str) else None,
            mc_se=se,
        )
    return out


# The decision rule for one part.
@dataclass(frozen=True)
class Classification:
    """Hold the outcome of the decision rule for one part (see ``classify``).

    *H-geo* is the geometric-tail hypothesis: at every doubling after 60
    iterations, the change of the QoI is at most half of the change before.
    Three arms cannot verify it.

    Attributes
    ----------
    cls : str
        ``"N"`` negligible, ``"X"`` not negligible, ``"U"`` not certified.
    flag : str
        ``"yes"`` if and only if the class is N, or else ``"no"``. It is the
        strict 10% flag of ``budget.below_tenth``.
    hw : float or None
        Half-width of the interval of the 15 arm (units of the QoI).
    d1, d2, s : float or None
        Largest relative change from 15 to 30 and from 30 to 60, and
        ``s = d1 + 2 * d2`` (dimensionless).
    r1, r2 : dict
        Signed relative changes ``(x30 - x15) / hw`` and
        ``(x60 - x30) / hw``, by component (dimensionless).
    sets_d1, sets_d2 : str or None
        Component that sets ``d1`` and ``d2``. On a tie, it is the first of
        ``pt, lo, hi``.
    verdict_same, ratio_ok, tail_ok : bool or None
        The three conditions of class N.
    size_kind : str
        ``"estimate"`` (``size = s * hw`` under H-geo), ``"lower"`` (at least
        ``d1 * hw``, by monotone convergence), ``"unsupported"`` (``d1 * hw``
        and ``d2 * hw``, with no support for the tail) or ``"none"``.
    size : float or None
        Size for ``size_kind`` (``s * hw`` or ``d1 * hw``, units of the QoI).
    reasons : tuple[str, ...]
        Why the class is not N, in words. Never empty for X or U.
    """

    cls: str
    flag: str
    hw: float | None = None
    d1: float | None = None
    d2: float | None = None
    s: float | None = None
    r1: dict = field(default_factory=dict)
    r2: dict = field(default_factory=dict)
    sets_d1: str | None = None
    sets_d2: str | None = None
    verdict_same: bool | None = None
    ratio_ok: bool | None = None
    tail_ok: bool | None = None
    size_kind: str = "none"
    size: float | None = None
    reasons: tuple = ()


def _largest(changes: Mapping[str, float]) -> tuple[float, str]:
    """Return the largest absolute change and the component that has it."""
    top = max(abs(v) for v in changes.values())
    return top, next(name for name, v in changes.items() if abs(v) == top)


def classify(
    ests: Mapping[int, Est | None],
    tail: float | None,
    *,
    components: Sequence[str] = COMPONENTS,
    structural: Sequence[str] = (),
) -> Classification:
    """Apply the decision rule to one part.

    For each component ``x`` in ``pt, lo, hi``, ``D1x = (x30 - x15) / hw``
    and ``D2x = (x60 - x30) / hw``, with ``hw = (hi15 - lo15) / 2``. Then
    ``d1 = max |D1x|``, ``d2 = max |D2x|`` and ``S = d1 + 2 d2``. A
    *structural switch* is a change between arms that the rule cannot
    measure as a size: an entry of ``structural``, or an infinite interval
    end at any arm. The rule checks the classes in this order:

    * U (flag no) for a structural switch, or a part that is absent at an
      arm. The reasons of the X conditions that also apply stay in
      ``reasons``.
    * N (flag yes): the same verdict at 15, 30 and 60, ``d2 <= d1/2``,
      ``r_A <= 1/2`` and ``S < 0.1`` (strict).
    * X (flag no): the verdicts differ, or ``d1 >= 0.1``, or
      (``d2 <= d1/2``, ``r_A <= 1/2`` and ``S >= 0.1``).
    * U (flag no) for each other case. Examples are no 60 arm, no support
      for the tail, a half-width that is not positive, a NaN, or an
      infinite point with finite ends. If the verdicts differ, it is X.

    Parameters
    ----------
    ests : Mapping[int, Est or None]
        Part at each arm that was run. The keys are from 15, 30 and 60, and
        15 and 30 are necessary. None means that the part is absent there.
    tail : float or None
        Tail ratio ``r_A`` (see ``tail_ratio``), or None without a probe.
    components : Sequence[str], optional
        Components of ``d1`` and ``d2``. ``("pt",)`` gives the class of the
        point alone, for the label "endpoint-limited". The infinite-end
        switch uses ``lo`` and ``hi`` for all values of ``components``.
    structural : Sequence[str], optional
        Structural switches found for this part, in words.

    Returns
    -------
    Classification
        Class, flag, sizes and reasons.

    Raises
    ------
    ValueError
        If the 15 or 30 arm is not given.
    """
    if 15 not in ests or 30 not in ests:
        raise ValueError("classify needs the 15 and 30 arms")
    arms = [k for k in ARMS if k in ests]
    reasons: list[str] = []
    absent = [
        k for k in arms if ests[k] is None or not ests[k].complete(components)
    ]
    if absent:
        return Classification(
            "U",
            "no",
            reasons=(
                f"part not estimated at the {', '.join(map(str, absent))} "
                f"arm(s)",
            ),
        )
    verdicts = [ests[k].verdict for k in arms]
    verdict_same = len(set(verdicts)) == 1
    if not verdict_same:
        reasons.append(
            "the verdict differs among the arms: "
            + " / ".join(f"{k}: {ests[k].verdict}" for k in arms)
        )
    reasons.extend(structural)
    # An infinite end (lo or hi) at any arm is a property of the part. The
    # call for the point alone finds it too, so the two calls agree. An
    # infinite point is not an end.
    bounds = [
        f"infinite bound (M7) at the {k} arm: lo = {ests[k].lo}, hi = "
        f"{ests[k].hi}"
        for k in arms
        if any(
            b is not None and math.isinf(b) for b in (ests[k].lo, ests[k].hi)
        )
    ]
    reasons.extend(bounds)
    structural = [*structural, *bounds]
    e15 = ests[15]
    width = (
        None if e15.lo is None or e15.hi is None else (e15.hi - e15.lo) / 2.0
    )
    values = [ests[k].value(c) for k in arms for c in components]
    computable = (
        width is not None
        and math.isfinite(width)
        and width > 0.0
        and all(math.isfinite(v) for v in values)
    )
    if not computable:
        reasons.append(
            "not computable: the half-width is not positive or a value is not "
            "finite"
        )
        return Classification(
            "U" if verdict_same or structural else "X",
            "no",
            hw=width,
            verdict_same=verdict_same,
            reasons=tuple(reasons),
        )
    r1 = {c: (ests[30].value(c) - e15.value(c)) / width for c in components}
    d1, sets1 = _largest(r1)
    r2: dict = {}
    d2 = s = sets2 = None
    ratio_ok = None
    if 60 in ests:
        r2 = {
            c: (ests[60].value(c) - ests[30].value(c)) / width
            for c in components
        }
        d2, sets2 = _largest(r2)
        s = d1 + 2.0 * d2
        ratio_ok = d2 <= d1 / 2.0
    tail_ok = tail is not None and tail <= HALF
    if 60 not in ests:
        reasons.append("no 60 arm: the tail cannot be bounded")
    elif not ratio_ok:
        reasons.append(
            f"the change 30 to 60 is more than half of 15 to 30 (d2 = "
            f"{d2:.4g}, "
            f"d1 = {d1:.4g})"
        )
    if tail is None:
        reasons.append("no Part A tail ratio")
    elif not tail_ok:
        reasons.append(
            f"the per-estimate tail ratio r_A = {tail:.4g} exceeds 1/2"
        )
    common = dict(
        hw=width,
        d1=d1,
        d2=d2,
        s=s,
        r1=r1,
        r2=r2,
        sets_d1=sets1,
        sets_d2=sets2,
        verdict_same=verdict_same,
        ratio_ok=ratio_ok,
        tail_ok=tail_ok,
    )
    supported = bool(ratio_ok) and tail_ok
    small = s is not None and budget.below_tenth(s, 1.0) == "yes"
    if verdict_same and supported and small and not structural:
        return Classification(
            "N",
            "yes",
            size_kind="estimate",
            size=s * width,
            reasons=(),
            **common,
        )
    third = supported and not small
    if d1 >= TOLERANCE:
        reasons.append(f"d1 = {d1:.4g} is at least 0.1")
    if third:
        reasons.append(f"S = {s:.4g} is not below 0.1")
    # A structural switch gives U before any X condition. The reasons above
    # stay as information.
    if structural:
        return Classification(
            "U",
            "no",
            size_kind="unsupported",
            size=d1 * width,
            reasons=tuple(reasons),
            **common,
        )
    if not verdict_same or d1 >= TOLERANCE or third:
        kind, size = (
            ("estimate", s * width) if supported else ("lower", d1 * width)
        )
        return Classification(
            "X",
            "no",
            size_kind=kind,
            size=size,
            reasons=tuple(reasons),
            **common,
        )
    return Classification(
        "U",
        "no",
        size_kind="unsupported",
        size=d1 * width,
        reasons=tuple(reasons),
        **common,
    )


def tail_ratio(
    f_prev: float, f_next: float, t_prev: float, t_next: float
) -> float:
    """Return the tail ratio ``r_A`` of the doublings 30 to 60 and 60 to 120.

    ``F`` is the count of the estimates that move by more than the
    tolerance. ``T`` is the sum of the relative changes of all used
    estimates (see ``doubling_stats``).
    The ratio is ``r_A = max(F_next / F_prev, T_next / T_prev)``. "prev" is
    the doubling 30 to 60, and "next" is the doubling 60 to 120 (all values
    dimensionless). The special cases are:

    * ``r_A = 0`` if ``F_next = 0``, for all ``T``. After convergence, the
      LM loop continues to accept steps of round-off size, so ``T`` does not
      become 0.
    * ``r_A`` is infinity if ``F_prev = 0 < F_next``.
    * ``T_prev = 0`` with ``T_next > 0`` gives infinity. This cannot occur
      when ``F_prev > 0``.
    """
    if f_next == 0:
        return 0.0
    if f_prev == 0:
        return math.inf
    t_ratio = (
        (math.inf if t_next > 0 else 0.0) if t_prev == 0 else t_next / t_prev
    )
    return max(f_next / f_prev, t_ratio)


# Leaf comparison, for the pairing check and the neutrality check.
def flatten(node: object, path: tuple = ()) -> dict[tuple, object]:
    """Return a map from the path of each leaf of a nested dict or list to it.

    A path is a tuple of keys and ``int`` indices. An empty dict or list is
    a leaf too, so that an absent container shows as a difference.
    """
    if isinstance(node, Mapping) and node:
        out: dict[tuple, object] = {}
        for key, child in node.items():
            out.update(flatten(child, (*path, key)))
        return out
    if isinstance(node, (list, tuple)) and node:
        out = {}
        for i, child in enumerate(node):
            out.update(flatten(child, (*path, i)))
        return out
    return {path: node}


def leaf_key(value: object) -> tuple:
    """Return a hashable identity of a leaf.

    The identity is the type and the value. The identity of a float is its
    IEEE bytes, so a NaN is compared by bit pattern.
    """
    if isinstance(value, bool) or value is None or isinstance(value, str):
        return (type(value).__name__, value)
    if isinstance(value, int):
        return ("int", value)
    if isinstance(value, float):
        return ("float", struct.pack("<d", value))
    return (type(value).__name__, repr(value))


def excluded(path: tuple) -> bool:
    """Return True for a leaf that is never compared.

    ``provenance`` (the host and the commit) and each leaf named ``seconds``
    (wall-clock time) change from run to run with no meaning.
    """
    return bool(path) and (path[0] == "provenance" or "seconds" in path)


def differing_leaves(a: Mapping, b: Mapping) -> list[tuple]:
    """Return the paths whose leaves differ bitwise between two results.

    A leaf on one side only is a difference. The function leaves out the
    leaves under ``provenance`` and each path with the key ``seconds``. The
    leaves also compare the key sets and the list lengths.
    """
    left = {p: v for p, v in flatten(a).items() if not excluded(p)}
    right = {p: v for p, v in flatten(b).items() if not excluded(p)}
    paths = sorted(set(left) | set(right), key=lambda p: tuple(map(str, p)))
    return [
        p
        for p in paths
        if p not in left
        or p not in right
        or leaf_key(left[p]) != leaf_key(right[p])
    ]


# Wildcards of a pattern: one key, or one or more trailing keys.
ANY, REST = "*", "**"
# Pattern prefixes: one system, its validation block, and one of its cells.
SYS = ("systems", ANY)
VAL = (*SYS, "validation")
CELLS = (*SYS, "handling", "cells", ANY)
C0_PATTERNS: tuple[tuple[tuple, str], ...] = (
    (
        ("config", REST),
        "provenance.config_record: every key but estimator_refine_steps",
    ),
    (
        ("estimators", ANY, "chosen_width"),
        "Study.setup: train_estimator precedes and ignores the LM loop",
    ),
    (
        ("estimators", ANY, "val_loss_by_width", REST),
        "Study.setup: train_estimator precedes and ignores the LM loop (loss "
        "by width)",
    ),
    (
        (*VAL, "estimators", ANY, "chosen_width"),
        "experiments.run_system: the same estimator_log entries",
    ),
    (
        (*VAL, "estimators", ANY, "val_loss_by_width", REST),
        "experiments.run_system: the same estimator_log entries (loss by "
        "width)",
    ),
    (
        (*SYS, "context", REST),
        "experiments.context_record(ctx): built before any estimator",
    ),
    (
        (*VAL, {"delay_jacobian_rel_err", "gain_rel_err"}),
        "validation.check_jacobians(ctx): V1, no StateEstimator",
    ),
    (
        (*VAL, {"crlb_ratio_median", "crlb_ratio_min", "crlb_ratio_max"}),
        "validation.check_cramer_rao(ctx): V2 runs its own Gauss-Newton",
    ),
    (
        (*VAL, "km_max_abs_dev"),
        "validation.check_kaplan_meier: V5, synthetic samples",
    ),
    (
        (*VAL, "integrator_max_dev_sigma"),
        "validation.check_integrator(ctx): V6, the flow map",
    ),
    (
        (*VAL, "cp_median_vpt_lyapunov"),
        "validation.check_cp_horizon: V3 reads cp_err only",
    ),
    (
        (*VAL, "gate", {"V1", "V2", "V5", "V6"}),
        "validation.gate_status: thresholds of the V1, V2, V5, V6 values above",
    ),
    (
        (*SYS, "verification", "P2c", REST),
        "experiments.p2c_verification: library retrieval and noise_sens, CP "
        "only",
    ),
    (
        (*SYS, "H1a", REST),
        "analysis.h1a_library_scaling: moments.analog_seed only",
    ),
    (
        (*SYS, "H1b", "CP", REST),
        "analysis.h1b_seed_amplifier: CP seed and sq_cp",
    ),
    ((*SYS, "H1c", "CP", REST), "analysis.h1c_horizon_law: sq_cp"),
    (
        (*SYS, "H1d", "rows", "nhat", REST),
        "analysis.h1d_proxies: pair (ev.noise_sens, m.noise_sens), built from "
        "inputs and library",
    ),
    (
        (
            *SYS,
            "scores",
            "A0",
            {"mse", "mse_href", "km_median_lyapunov", "rmst_lyapunov"},
        ),
        "Rule A0 puts weight 1 on CP: 1*c + 0*p = c exactly (PLP errors are "
        "clipped finite)",
    ),
    ((*SYS, "km_curves", "A0", REST), "Rule A0, as above"),
    ((*SYS, "oracle_recovery", "mse_at_href", "A0"), "Rule A0, as above"),
    (
        (*SYS, "handling", "oracles", REST),
        "pipeline.oracle_block: true-state quantities",
    ),
    (
        (*CELLS, "denominators", REST),
        "pipeline.cell_handling: sizes of the computations",
    ),
    (
        (*CELLS, "by_kind", ANY, "denominators", REST),
        "pipeline.cell_handling: sizes",
    ),
    (
        (*CELLS, "counts", {"error_clips_cp", "zero_variance_corr_cp"}),
        "pipeline.cell_handling: CP-only counters",
    ),
    (
        (
            *CELLS,
            "by_kind",
            ANY,
            "counts",
            {"error_clips_cp", "zero_variance_corr_cp"},
        ),
        "pipeline.cell_handling: CP-only counters",
    ),
    (
        (*SYS, "H2a", "part_ii", "zero", "n_states"),
        "analysis.h2a_part_ii: all states",
    ),
    (
        (*SYS, "H2b", "library_change", "n_states"),
        "analysis._paired_change: len(diff)",
    ),
    ((*SYS, "H3c", "n_states"), "analysis.h3c_ratio: len(a5_state_mse)"),
    (
        ("robustness", ANY, ANY, "H1b", "CP", REST),
        "the H1b CP block inside a variant summary",
    ),
    (
        ("robustness", ANY, ANY, "mse_href", "A0"),
        "Rule A0 inside a variant summary",
    ),
    (
        ("handling", "robustness", ANY, "oracles", REST),
        "run_handling: robustness oracles",
    ),
    (
        ("handling", "robustness", ANY, "cells", ANY, "denominators", REST),
        "run_handling: robustness cell sizes",
    ),
    (
        (
            "handling",
            "robustness",
            ANY,
            "cells",
            ANY,
            "by_kind",
            ANY,
            "denominators",
            REST,
        ),
        "run_handling: robustness cell sizes",
    ),
    (
        (
            "handling",
            "robustness",
            ANY,
            "cells",
            ANY,
            "counts",
            {"error_clips_cp", "zero_variance_corr_cp"},
        ),
        "run_handling: CP-only counters",
    ),
    (
        (
            "handling",
            "robustness",
            ANY,
            "cells",
            ANY,
            "by_kind",
            ANY,
            "counts",
            {"error_clips_cp", "zero_variance_corr_cp"},
        ),
        "run_handling: CP-only counters",
    ),
)
"""Patterns of the pairing check: leaves that cannot read a PLP output.

Each pattern has the producer that was read to show this, in one line. If
a pattern is found to read a PLP array, it is removed here as a documented
correction, never after a difference appears. ``ANY`` matches one key,
``REST`` one or more trailing keys, and a set matches one of its names.
Not in the list: ``provenance`` and each leaf named ``seconds`` (left out
everywhere, see ``excluded``), and the leaf
``config.estimator_refine_steps`` (``C0_EXEMPT``)."""
# The one leaf that the iteration count itself changes.
C0_EXEMPT = ("config", "estimator_refine_steps")


def _match(path: tuple, pattern: tuple) -> bool:
    """Return True if a leaf path fits a pattern of the pairing check.

    In a pattern, ``ANY`` matches one key, ``REST`` matches one or more
    trailing keys, and a set matches one of its names. Each other element
    must be equal.
    """
    for i, element in enumerate(pattern):
        if element == REST:
            return len(path) > i
        if i >= len(path):
            return False
        if isinstance(element, (set, frozenset)):
            if path[i] not in element:
                return False
        elif element != ANY and element != path[i]:
            return False
    return len(path) == len(pattern)


def c0_pattern_of(path: tuple) -> str | None:
    """Return the producer line of the first pattern that matches ``path``.

    The result is None if no pattern matches, or if the path is
    ``C0_EXEMPT``.
    """
    if path == C0_EXEMPT:
        return None
    return next(
        (why for pattern, why in C0_PATTERNS if _match(path, pattern)), None
    )


def c0_violations(diffs: Iterable[tuple]) -> list[tuple[tuple, str]]:
    """Return the differing leaves that the pairing check says cannot differ.

    Each path comes with the reason why it must be equal.
    """
    return [(p, why) for p in diffs if (why := c0_pattern_of(p)) is not None]


# Prefix check: the run of 2k iterations starts with the run of k iterations.
LM_MONOTONE: tuple[tuple[str, int], ...] = (
    ("median_residual", -1),
    ("p95_residual", -1),
    ("fraction_above_chi2", -1),
    ("nonfinite_residuals", -1),
    ("fraction_no_decrease", -1),
    ("median_iterations", +1),
)
"""Keys of the ``lm`` summary, with their direction as the iterations increase.

-1 is non-increasing and +1 is non-decreasing. For the residuals, None is
infinity, as ``lm_summary`` stores it."""


def _lm_blocks(results: Mapping) -> Iterable[tuple[str, Mapping]]:
    """Yield ``(label, lm block)`` for each cell of each system.

    The robustness records are included. The ``lm`` block of a cell holds the
    summary of the LM fits, pooled and by kind.
    """
    for system, body in (results.get("systems") or {}).items():
        cells = _walk(body, ("handling", "cells")) or {}
        for cell, record in cells.items():
            yield f"{system}/{cell}", record.get("lm") or {}
    robust = _walk(results, ("handling", "robustness")) or {}
    for system, body in robust.items():
        for cell, record in (body.get("cells") or {}).items():
            yield f"robustness/{system}/{cell}", record.get("lm") or {}


def check_p1_partb(arms: Mapping[int, Mapping]) -> tuple[int, list[str]]:
    """Make sure that the ``lm`` summaries move monotonically across the arms.

    This is the prefix check. For each cell and kind with estimates,
    ``n_estimates`` must be equal at all arms. Each key of ``LM_MONOTONE``
    must move in its direction from each arm to the next, or stay equal.
    The scan of length 2k runs the scan of length k first, and the carried
    cost never increases. Thus each condition is exact, because order
    statistics are monotone under an elementwise order. A violation is a
    finding, never a tolerance.

    Returns
    -------
    tuple[int, list[str]]
        Number of (cell, kind, key) comparisons, and the violations in
        words.
    """
    ordered = sorted(arms)
    blocks = {k: dict(_lm_blocks(arms[k])) for k in ordered}
    checked, bad = 0, []
    for label in sorted(
        set.intersection(*(set(b) for b in blocks.values()))
        if blocks
        else set()
    ):
        for kind in (None, *KINDS):
            nodes = {
                k: (
                    blocks[k][label]
                    if kind is None
                    else (blocks[k][label].get("by_kind") or {}).get(kind)
                )
                for k in ordered
            }
            if any(n is None for n in nodes.values()):
                continue
            counts = {k: n.get("n_estimates") for k, n in nodes.items()}
            if len(set(counts.values())) != 1:
                bad.append(
                    f"{label}/{kind or 'pooled'}: n_estimates differs {counts}"
                )
                continue
            if not counts[ordered[0]]:
                continue
            for key, direction in LM_MONOTONE:
                values = {}
                for k in ordered:
                    value = nodes[k].get(key)
                    values[k] = (
                        math.inf
                        if value is None and key.endswith("residual")
                        else value
                    )
                for lo, hi in zip(ordered, ordered[1:]):
                    a, b = values[lo], values[hi]
                    if a is None or b is None:
                        continue
                    checked += 1
                    if direction * (b - a) < 0:
                        bad.append(
                            f"{label}/{kind or 'pooled'}/{key}: {a!r} at {lo} "
                            f"-> "
                            f"{b!r} at {hi}"
                        )
    return checked, bad


# The comparison of the arms (``compare``).
def find_results(path: str | Path) -> Path:
    """Return the ``results.json`` of a run.

    ``path`` can be the file, a directory with ``results.json`` in it, or a
    directory with exactly one ``*/results.json`` below it.

    Raises
    ------
    FileNotFoundError
        If there is no candidate, or more than one.
    """
    path = Path(path)
    if path.is_file():
        return path
    direct = path / "results.json"
    if direct.is_file():
        return direct
    found = sorted(path.glob("*/results.json"))
    if len(found) != 1:
        raise FileNotFoundError(
            f"no unique results.json under {path} ({len(found)} found)"
        )
    return found[0]


def _structural(
    system: str,
    qoi: str,
    label: str,
    arms: Mapping[int, Mapping],
    parts: Mapping[int, Mapping[str, Est] | None],
) -> list[str]:
    """Return the structural switches of one part, in words.

    A structural switch gives class U before any X condition. This function
    finds two: a part that is present at some arms only (H2a(ii)), and a
    change of the regime count K that rule A5 chose (H3c). Rule A5 is the
    regime lookup of v3, section 5. ``classify`` finds the infinite interval
    end, because it needs only the interval ends of the arms.
    """
    out = []
    if qoi == "H2a(ii)":
        present = {k: (p is not None and label in p) for k, p in parts.items()}
        if len(set(present.values())) > 1:
            out.append(f"the part '{label}' exists at some arms only {present}")
    if qoi == "H3c":
        chosen = {
            k: _walk(arms[k], ("systems", system, "fitted", "chosen_K"))
            for k in arms
        }
        if len(set(map(str, chosen.values()))) > 1:
            out.append(f"the chosen number of regimes K of A5 differs {chosen}")
    return out


def _projection(qoi: str, config: Mapping) -> float | None:
    """Return the factor ``sqrt(n_full / n_pilot)`` for the size of the QoI.

    The report gives the factor next to the class and never applies it to
    the class. The result is None if the run recorded no usable sample size.
    """
    name = SIZE_KEY[qoi]
    n_run, n_full = config.get(name), getattr(PRESETS["full"], name)
    if not isinstance(n_run, int) or n_run < 1:
        return None
    return math.sqrt(n_full / n_run)


def _flip_summary(system: Mapping) -> dict:
    """Return the membership counts from the results of one system at one arm.

    Examples are the number of eligible states and the number of states with
    a weight of exactly 0 or 1. An absent count is None. A comparison of
    these counts between arms shows if a state moved from one group to
    another.
    """
    h2a = system.get("H2a") if isinstance(system.get("H2a"), Mapping) else {}
    part_ii = (
        h2a.get("part_ii") if isinstance(h2a.get("part_ii"), Mapping) else {}
    )
    return {
        "H2a.n_eligible_states": h2a.get("n_eligible_states"),
        "H2a.n_w_zero": h2a.get("n_w_zero"),
        "H2a.n_w_one": h2a.get("n_w_one"),
        **{
            f"H2a.part_ii.{name}.n_states": _walk(body, ("n_states",))
            for name, body in part_ii.items()
        },
        "H2b.noise.n_constant_states": _walk(
            system, ("H2b", "noise", "n_constant_states")
        ),
        "H2b.library_change.n_zero_difference": _walk(
            system, ("H2b", "library_change", "n_zero_difference")
        ),
        "fitted.chosen_K": _walk(system, ("fitted", "chosen_K")),
    }


def _lm_table(results: Mapping) -> dict:
    """Return the subset of the ``lm`` summaries that the report shows.

    Each row is one cell and kind with estimates. The kind is pooled, or one
    of oracle, eval and check. The report also gives the median residual
    divided by the squared noise level (``median_c_over_rho2``,
    dimensionless). It is about 1 when the fit is as good as the noise lets
    it be.
    """
    rows = {}
    for label, block in _lm_blocks(results):
        for kind, node in (
            ("pooled", block),
            *((k, (block.get("by_kind") or {}).get(k)) for k in KINDS),
        ):
            if not isinstance(node, Mapping) or not node.get("n_estimates"):
                continue
            noise, median = node.get("noise"), node.get("median_residual")
            rows[f"{label}/{kind}"] = {
                "n_estimates": node["n_estimates"],
                "fraction_above_chi2": node.get("fraction_above_chi2"),
                "fraction_late_progress": node.get("fraction_late_progress"),
                "median_c_over_rho2": (
                    median / noise**2 if median is not None and noise else None
                ),
                "fraction_no_decrease": node.get("fraction_no_decrease"),
                "nonfinite_residuals": node.get("nonfinite_residuals"),
                "median_iterations": node.get("median_iterations"),
            }
    return rows


def _verdict_table(arms: Mapping[int, Mapping]) -> dict:
    """Return the verdicts of every verdict-bearing hypothesis at each arm.

    For a hypothesis with one statistic in natural units for each decision
    (see ``SINGLE_STATISTICS``), the table also has the statistic and its
    changes between arms.
    """
    keys = sorted({k for r in arms.values() for k in (r.get("verdicts") or {})})
    out = {}
    for key in keys:
        by_arm = {k: (arms[k].get("verdicts") or {}).get(key) for k in arms}
        entry = {
            "overall": {k: (v or {}).get("verdict") for k, v in by_arm.items()},
            "by_system": {
                k: (v or {}).get("by_system") for k, v in by_arm.items()
            },
        }
        entry["changed"] = (
            len({str(x) for x in entry["overall"].values()}) > 1
            or len(
                {
                    json.dumps(x, sort_keys=True)
                    for x in entry["by_system"].values()
                }
            )
            > 1
        )
        stats = {}
        for system in sorted(
            {s for r in arms.values() for s in (r.get("systems") or {})}
        ):
            for path in SINGLE_STATISTICS.get(key, ()):
                values = {
                    k: _number(_walk(arms[k], ("systems", system, key, *path)))
                    for k in arms
                }
                stats[f"{system}/{'.'.join(path)}"] = {
                    "values": values,
                    **_deltas(values),
                }
        entry["single_statistics"] = stats
        out[key] = entry
    return out


def _deltas(values: Mapping[int, float | None]) -> dict:
    """Return the changes from 15 to 30 and from 30 to 60, in natural units.

    A change is None if one of its two values is absent.
    """

    def diff(a: int, b: int) -> float | None:
        """Return ``values[b] - values[a]``, or None if one is absent."""
        return (
            None
            if values.get(a) is None or values.get(b) is None
            else values[b] - values[a]
        )

    return {"delta_15_30": diff(15, 30), "delta_30_60": diff(30, 60)}


def _robustness_table(arms: Mapping[int, Mapping]) -> dict:
    """Return the changes of the scalar leaves of the robustness summaries.

    The table has only the leaves that are numbers at every arm. The changes
    are in natural units.
    """
    flat = {
        k: {
            p: v
            for p, v in flatten(arms[k].get("robustness") or {}).items()
            if _number(v) is not None
        }
        for k in arms
    }
    paths = (
        sorted(set.intersection(*(set(f) for f in flat.values())), key=str)
        if flat
        else []
    )
    return {
        "/".join(map(str, p)): {
            "values": (vals := {k: flat[k][p] for k in arms}),
            **_deltas(vals),
        }
        for p in paths
    }


def build_comparison(
    arms: Mapping[int, Mapping], probe: Mapping | None = None
) -> dict:
    """Return the full comparison of the arms (see the module docstring).

    Parameters
    ----------
    arms : Mapping[int, Mapping]
        Content of ``results.json`` by iteration count. 15 and 30 are
        necessary, and 60 is optional.
    probe : Mapping, optional
        Content of a probe file (``probe_<preset>.json``). It gives ``r_A``
        for each system and QoI group. If it is not from these arms, the
        function does not use it and reports the reasons.

    Returns
    -------
    dict
        Report that JSON can serialize, with these entries:

        * ``qoi``: for each system and part, the values at each arm, the
          classification, the "endpoint-limited" label and the projection.
        * ``verdicts``, ``robustness``, ``lm`` and ``membership``.
        * ``c0``: the pairing check, with the violations and the count of
          differing leaves for each pair of arms.
        * ``p1``: the prefix check, with the checks made and the violations.
        * ``halt``: the reasons to stop, empty if there are none.

    Raises
    ------
    ValueError
        If the 15 or 30 arm is missing.
    """
    if 15 not in arms or 30 not in arms:
        raise ValueError("compare needs the 15 and 30 arms")
    ordered = sorted(arms)
    report: dict = {
        "label": make_label(arm_facts(arms[15])["seed_id"]),
        "arms": ordered,
        "qoi": {},
        "membership": {},
        "lm": {},
    }
    report["pairing_problems"] = pairing_problems(arms)
    report["probe_given"] = probe is not None
    report["probe_problems"] = (
        [] if probe is None else probe_problems(probe, arms)
    )
    if report["probe_problems"]:
        probe = (
            None  # not a probe of these arms: r_A is unknown, so no class N
        )
    blockers = [f"arms not paired: {m}" for m in report["pairing_problems"]]
    config = arms[15].get("config") or {}
    resamples = config.get("bootstrap_resamples")
    systems = sorted(
        {s for r in arms.values() for s in (r.get("systems") or {})}
    )
    for system in systems:
        report["qoi"][system] = {}
        report["membership"][system] = {
            k: _flip_summary((arms[k].get("systems") or {}).get(system) or {})
            for k in ordered
        }
        for qoi in budget.QOI_IDS:
            per_arm = {
                k: extract_parts(
                    (arms[k].get("systems") or {}).get(system) or {}, qoi
                )
                for k in ordered
            }
            labels = sorted({lab for p in per_arm.values() if p for lab in p})
            if not labels:
                continue
            report["qoi"][system][qoi] = {}
            for label in labels:
                ests = {k: (per_arm[k] or {}).get(label) for k in ordered}
                tail = None
                if probe is not None:
                    group = _walk(
                        probe, ("systems", system, "groups", QOI_GROUP[qoi])
                    )
                    tail = _walk(group, ("tail_ratio",))
                structural = [
                    *blockers,
                    *_structural(system, qoi, label, arms, per_arm),
                ]
                full = classify(ests, tail, structural=structural)
                point_only = classify(
                    ests, tail, components=("pt",), structural=structural
                )
                limited = point_only.cls != full.cls
                factor = _projection(qoi, config)
                projected = (
                    None
                    if full.s is None or factor is None
                    else full.s * factor
                )
                report["qoi"][system][qoi][label or "all"] = {
                    "arms": {
                        k: asdict(e) if e is not None else None
                        for k, e in ests.items()
                    },
                    "classification": asdict(full),
                    "class_point_only": point_only.cls,
                    "endpoint_limited": (
                        f"endpoint-limited at B = {resamples}"
                        if limited
                        else None
                    ),
                    "se_over_hw": {
                        k: _se_over_hw(e, ests[15]) for k, e in ests.items()
                    },
                    "transfer_factor": factor,
                    "projected_s": projected,
                    "projected_flag": (
                        None
                        if projected is None
                        else budget.below_tenth(projected, 1.0)
                    ),
                    "tail_ratio": tail,
                }
    for k in ordered:
        report["lm"][k] = _lm_table(arms[k])
    report["verdicts"] = _verdict_table(arms)
    report["robustness"] = _robustness_table(arms)
    report["c0"], halt = _c0_report(arms)
    halt += [f"pairing: {m}" for m in report["pairing_problems"]]
    halt += [f"probe: {m}" for m in report["probe_problems"]]
    checked, bad = check_p1_partb(arms)
    report["p1"] = {"checked": checked, "violations": bad}
    report["halt"] = halt + [f"P1: {line}" for line in bad]
    report["halt"] += [
        f"C0: {'/'.join(map(str, p))} ({why})"
        for p, why in report["c0"]["violations_list"]
    ]
    return report


def _se_over_hw(est: Est | None, design: Est | None) -> float | None:
    """Return the larger standard error of an end divided by hw.

    ``design`` is the part at the 15 arm, whose half-width is hw. The value
    is context for the reader (dimensionless). It shows the size of the
    Monte Carlo noise of an interval end, compared with the interval. The
    result is None if the function cannot compute it.
    """
    if (
        est is None
        or design is None
        or not est.mc_se
        or design.lo is None
        or design.hi is None
    ):
        return None
    se = [x for x in est.mc_se if isinstance(x, (int, float))]
    width = (design.hi - design.lo) / 2.0
    return (
        max(se) / width if se and math.isfinite(width) and width > 0 else None
    )


def c0_coverage(arm: Mapping) -> dict:
    """Count the leaves of one arm that each pairing-check pattern matches.

    A *gap* is a pattern that matches no leaf while its root block has
    content in the arm. The roots are ``systems``, ``robustness``,
    ``handling.robustness``, ``config`` and ``estimators``. An empty block,
    such as the robustness sweep that the smoke preset skips, is not a gap.
    A gap means that the block does not have that leaf, or that the pattern
    has the wrong shape. Then the check covers less than its list. The
    report gives each gap, and a gap does not halt the study.

    Returns
    -------
    dict
        ``matched`` (leaf count of each pattern, by index) and ``gaps`` (the
        index and the producer line of each gap).
    """
    paths = list(flatten(arm))
    matched = [
        sum(1 for p in paths if _match(p, pattern))
        for pattern, _ in C0_PATTERNS
    ]
    gaps = []
    for i, (pattern, why) in enumerate(C0_PATTERNS):
        root = pattern[:2] if pattern[0] == "handling" else pattern[:1]
        if matched[i] == 0 and any(
            p[: len(root)] == root and len(p) > len(root) for p in paths
        ):
            gaps.append({"pattern": i + 1, "root": "/".join(root), "why": why})
    return {"matched": matched, "gaps": gaps}


def _c0_report(arms: Mapping[int, Mapping]) -> tuple[dict, list[str]]:
    """Do the pairing check on each pair of arms.

    Returns
    -------
    tuple[dict, list[str]]
        The report (differing leaves, violations and coverage of each pair)
        and the halt reasons. A pair that differs only in ``C0_EXEMPT``
        halts, because then the iteration count has no effect.
    """
    pairs, violations, halt = {}, [], []
    ordered = sorted(arms)
    coverage = c0_coverage(arms[ordered[0]])
    for i, lo in enumerate(ordered):
        for hi in ordered[i + 1 :]:
            diffs = differing_leaves(arms[lo], arms[hi])
            effect = [
                p for p in diffs if p != C0_EXEMPT
            ]  # the leaf of the iteration count is not an effect
            bad = c0_violations(diffs)
            pairs[f"{lo}-{hi}"] = {
                "n_differing": len(diffs),
                "n_effect": len(effect),
                "n_c0_violations": len(bad),
            }
            violations += bad
            if not effect:
                halt.append(
                    f"no leaf differs between the {lo} and {hi} arms apart "
                    f"from the budget "
                    "itself: the knob has no effect (K4)"
                )
    return {
        "pairs": pairs,
        "violations_list": violations,
        "n_patterns": len(C0_PATTERNS),
        "coverage": coverage["matched"],
        "coverage_gaps": coverage["gaps"],
    }, halt


# Text of the report.
def _fmt(value: object, digits: int = 4) -> str:
    """Return a value as text: ``-`` for None, ``digits`` digits for a float."""
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}g}"
    return str(value)


def render(report: Mapping) -> list[str]:
    """Return the comparison as text lines.

    The order is: the table of classes, the values by arm, the verdicts,
    the status of the pairing and of the probe file, the pairing check, the
    prefix check, the membership counts, the LM summaries and the halt
    reasons.
    """
    lines = [
        report["label"],
        "",
        f"Arms: {report['arms']}. Rule R: N negligible (flag yes), X not "
        f"negligible, "
        "U not certified. hw = half-width of the 15-iteration arm.",
        "",
        "system | QoI part | class | flag | d1 (sets) | d2 (sets) | S | size | "
        "r_A | "
        "S x sqrt(n_full/n) | notes",
    ]
    for system, qois in report["qoi"].items():
        for qoi, parts in qois.items():
            for label, row in parts.items():
                c = row["classification"]
                size = {
                    "estimate": f"{_fmt(c['size'])} (estimate under H-geo)",
                    "lower": f">= {_fmt(c['size'])} (monotone convergence)",
                    "unsupported": f"{_fmt(c['size'])}; tail not supported",
                    "none": "-",
                }[c["size_kind"]]
                notes = "; ".join(
                    filter(None, [row["endpoint_limited"], *c["reasons"]])
                )
                lines.append(
                    " | ".join(
                        [
                            system,
                            f"{qoi}{'' if label == 'all' else ' ' + label}",
                            c["cls"],
                            c["flag"],
                            f"{_fmt(c['d1'])} ({c['sets_d1'] or '-'})",
                            f"{_fmt(c['d2'])} ({c['sets_d2'] or '-'})",
                            _fmt(c["s"]),
                            size,
                            _fmt(row["tail_ratio"]),
                            _fmt(row["projected_s"]),
                            notes,
                        ]
                    )
                )
    lines += [
        "",
        "Values by arm (point [lo, hi], n, failed resamples, verdict, "
        "ci_mc_se/hw):",
    ]
    for system, qois in report["qoi"].items():
        for qoi, parts in qois.items():
            for label, row in parts.items():
                for arm, e in row["arms"].items():
                    text = (
                        "absent"
                        if e is None
                        else (
                            f"{_fmt(e['pt'], 6)} [{_fmt(e['lo'], 6)}, "
                            f"{_fmt(e['hi'], 6)}] n={e['n']} "
                            f"failed={e['failed']} {e['verdict']} "
                            f"se/hw={_fmt(row['se_over_hw'][arm])}"
                        )
                    )
                    lines.append(f"  {system} {qoi} {label} @{arm}: {text}")
                r1 = row["classification"]["r1"]
                if r1:
                    lines.append(
                        f"  {system} {qoi} {label} signed 15->30: "
                        + ", ".join(
                            f"r_{k} = {_fmt(v, 6)}" for k, v in r1.items()
                        )
                    )
    lines += [
        "",
        "Verdict-bearing hypotheses (overall verdict by arm; * marks a "
        "change):",
    ]
    for key, entry in report["verdicts"].items():
        lines.append(
            f"  {key}{'*' if entry['changed'] else ''}: {entry['overall']}"
        )
        for name, stat in entry["single_statistics"].items():
            lines.append(
                f"    {name}: {stat['values']} "
                f"d15_30={_fmt(stat['delta_15_30'], 6)} "
                f"d30_60={_fmt(stat['delta_30_60'], 6)}"
            )
    lines += [
        "",
        "Pairing (seed id, preset, commit, clean tree, CPU, LPC_THREADS, "
        "XLA_FLAGS, jax, "
        "jaxlib): "
        + (
            "the same in every arm"
            if not report["pairing_problems"]
            else "NOT PAIRED: " + "; ".join(report["pairing_problems"])
        ),
        "Part A file: "
        + (
            "none given, r_A unknown"
            if not report["probe_given"]
            else (
                "accepted (same run, exact P0 at every arm)"
                if not report["probe_problems"]
                else "NOT USED, r_A unknown: "
                + "; ".join(report["probe_problems"])
            )
        ),
        f"C0: {report['c0']['n_patterns']} patterns; pairs "
        f"{report['c0']['pairs']}",
        "C0 coverage (leaves matched per pattern on the 15 arm): "
        + " ".join(
            f"p{i + 1}:{n}" for i, n in enumerate(report["c0"]["coverage"])
        ),
        "C0 coverage gaps (a pattern matching no leaf while its block is "
        "present): "
        + (
            "none"
            if not report["c0"]["coverage_gaps"]
            else "; ".join(
                f"p{g['pattern']} under {g['root']} ({g['why']})"
                for g in report["c0"]["coverage_gaps"]
            )
        ),
        f"P1: {report['p1']['checked']} comparisons, "
        f"{len(report['p1']['violations'])} "
        "violations",
        "Membership (M7):",
    ]
    for system, by_arm in report["membership"].items():
        for arm, counts in by_arm.items():
            lines.append(f"  {system} @{arm}: {counts}")
    lines += ["Levenberg-Marquardt summaries (handling.cells[*].lm):"]
    for arm, rows in report["lm"].items():
        for name, row in rows.items():
            lines.append(
                f"  @{arm} {name}: "
                + ", ".join(f"{k}={_fmt(v)}" for k, v in row.items())
            )
    lines += [
        "Transfer: the scaling sqrt(n_full/n_pilot) is reported in the table "
        "and not applied "
        "to any class; a pilot class N transfers only if its projected S < 0.1."
    ]
    if report["halt"]:
        lines += [
            "",
            "HALT (a finding, /refer):",
            *[f"  {h}" for h in report["halt"]],
        ]
    return lines


def render_probe(probe: Mapping) -> list[str]:
    """Return the summary of a probe file as text lines.

    There is one block for each system and QoI group, with one line for
    each doubling. The line gives the fraction of the estimates that move by
    more than ``0.1 rho nu_30``, with its standard error. The standard error
    is the larger of the clustered and the batch-means value. The line also
    gives the count ``F``, the sum ``T``, quantiles of the ratio, the
    fraction above ``0.1 ||s_30 - s_true||``, and the replaced estimates
    that were left out. Then come the chi-square crossings, the prefix
    check, the tail ratio ``r_A`` and the result of the reproduction check.
    """
    lines = [
        f"Part A (per estimate), levels {probe.get('levels')}, horizons "
        f"{probe.get('horizons')} "
        f"({probe.get('preset')}, {probe.get('seed_id')}); "
        f"{make_label(probe.get('seed_id'))}"
    ]
    for system, body in (probe.get("systems") or {}).items():
        for group, row in (body.get("groups") or {}).items():
            lines.append(
                f"  {system} {group}: {row.get('n_states')} states, "
                f"{row.get('n_estimates')} estimates, r_A = "
                f"{_fmt(row.get('tail_ratio'))}"
            )
            for label, d in (row.get("doublings") or {}).items():
                lines.append(
                    f"    {label}: fraction {_fmt(d.get('fraction'))} (SE "
                    f"{_fmt(d.get('se'))}), "
                    f"F={d.get('F')}, T={_fmt(d.get('T'))}, q50/q90/q99 = "
                    f"{_fmt(d.get('q50'))}/"
                    f"{_fmt(d.get('q90'))}/{_fmt(d.get('q99'))}, max "
                    f"{_fmt(d.get('max'))}, "
                    f"fraction above 0.1*err {_fmt(d.get('fraction_true'))}, "
                    f"replaced left out {d.get('n_excluded')}"
                )
            chi = row.get("chi2") or {}
            lines.append(
                f"    chi2: above {chi.get('above')}, above->below "
                f"{chi.get('above_to_below')}, "
                f"below->above {chi.get('below_to_above')}, share of T "
                f"{chi.get('share_T')}, "
                f"still above at the last level {chi.get('still_above_last')}"
            )
            lines.append(
                f"    P1: {row.get('p1')}; MSE at H_ref change: "
                f"{row.get('mse_href')}"
            )
            lines.append(
                f"    w* transitions {row.get('w_star')}; eligibility "
                f"{row.get('eligibility')}"
            )
        for entry in body.get("p0") or []:
            lines.append(
                f"  {system} P0 @{entry.get('arm')}: "
                + (
                    "exact"
                    if not entry.get("mismatches")
                    else f"MISMATCH {entry['mismatches']}"
                )
            )
    for line in probe.get("halt") or []:
        lines.append(f"HALT (a finding, /refer): {line}")
    return lines


# Statistics of the probe (NumPy only).
@dataclass
class Segment:
    """Hold the whitened PLP estimates of one (cell, kind, split) at each level.

    *Whitened* means rescaled so that the state variables have unit spread.
    A *level* is one iteration count (15, 30, 60 or 120). In the shapes,
    ``n`` is the state count, ``M`` the draw count, ``m`` the state
    dimension and ``nH`` the count of probe horizons.

    Attributes
    ----------
    name : str
        ``<cell id>/<kind>/<split>``.
    rho : float
        Noise level (fraction of sigma_x).
    dof : int
        ``D - m`` of the cell, the degrees of freedom of the chi-square
        reference. ``D`` is the delay-embedding dimension.
    s : dict[int, np.ndarray]
        Whitened estimates, shape ``(n, M, m)``, by level.
    nu, c, accepted, late : dict[int, np.ndarray]
        ``nu``, the final cost, the accepted iterations and the
        late-progress flag, shape ``(n, M)``, by level.
    replaced : dict[int, np.ndarray]
        Boolean ``(n, M)``: True if the estimate had a state or ``nu``
        replaced at that level.
    serr : dict[int, np.ndarray]
        ``||s_hat - s_true||`` (whitened units), shape ``(n, M)``, by level.
    cp_sq : np.ndarray
        ``E[e_C^2]`` of each state at the probe horizons, shape ``(n, nH)``
        (squared error units). It does not depend on the level.
    sq_plp, cross : dict[int, np.ndarray]
        ``E[e_P^2]`` and ``E[e_C e_P]`` of each state, shape ``(n, nH)``
        (squared error units), by level.
    counts : dict[int, dict[str, int]]
        Sums of the ``LM_COUNTS`` counters, by level.
    """

    name: str
    rho: float
    dof: int
    s: dict
    nu: dict
    c: dict
    accepted: dict
    late: dict
    replaced: dict
    serr: dict
    cp_sq: np.ndarray
    sq_plp: dict
    cross: dict
    counts: dict

    def rows(self, rows: slice) -> "Segment":
        """Return the segment cut to a slice of states, as views (no copy)."""

        def cut(d: dict) -> dict:
            """Return each array of a dictionary by level, cut to the rows."""
            return {k: v[rows] for k, v in d.items()}

        return Segment(
            self.name,
            self.rho,
            self.dof,
            cut(self.s),
            cut(self.nu),
            cut(self.c),
            cut(self.accepted),
            cut(self.late),
            cut(self.replaced),
            cut(self.serr),
            self.cp_sq[rows],
            cut(self.sq_plp),
            cut(self.cross),
            self.counts,
        )


def block_means(values: np.ndarray, size: int = BLOCK) -> np.ndarray:
    """Return the means of consecutive blocks of ``size`` states.

    The function drops a remainder shorter than ``size``. Inside a block, it
    ignores NaN values.
    """
    values = np.asarray(values, dtype=np.float64)
    n_blocks = len(values) // size
    if n_blocks == 0:
        return np.zeros(0)
    with np.errstate(all="ignore"):
        return np.nanmean(
            values[: n_blocks * size].reshape(n_blocks, size), axis=1
        )


def sd_over_root(values: np.ndarray) -> float:
    """Return ``SD(values, ddof=1) / sqrt(n)`` over the finite values.

    This is the standard error of a mean. The result is NaN if there are
    fewer than two finite values.
    """
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if values.size < 2:
        return math.nan
    return float(np.std(values, ddof=1) / math.sqrt(values.size))


def clustered_se(per_state: Sequence[np.ndarray]) -> tuple[float, float, float]:
    """Return the clustered SE, the batch-means SE and the larger of the two.

    The input is one array of fractions of each state for each segment. The
    first standard error (SE) is ``SD(p_i, ddof=1) / sqrt(n_states)``. It is
    cluster-robust for equal cluster sizes and independent states. The
    second applies the same formula to the means of blocks of 5 consecutive
    states. It allows a dependence between neighboring states, which is the
    dependence model of the study. The blocks are inside each segment. The
    study uses the larger SE.
    """
    pooled = np.concatenate(
        [np.asarray(p, dtype=np.float64) for p in per_state]
    )
    blocks = np.concatenate([block_means(p) for p in per_state])
    cluster, batch = sd_over_root(pooled), sd_over_root(blocks)
    both = [x for x in (cluster, batch) if math.isfinite(x)]
    return cluster, batch, (max(both) if both else math.nan)


def _clean(value: object) -> object:
    """Make a value JSON-ready.

    NumPy scalars and arrays become Python numbers and lists. NaN becomes
    None. Infinity stays.
    """
    if isinstance(value, dict):
        return {k: _clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def doubling_stats(
    segments: Sequence[Segment], lo: int, hi: int, ref: int = REFERENCE_LEVEL
) -> dict:
    """Return the statistics of the change of each estimate, ``lo`` to ``hi``.

    The function uses only the estimates with no replacement at any level
    of the probe, and it reports their count. The change ``||s_hi - s_lo||``
    is divided by ``rho * nu_ref``. ``nu`` is from the ``ref`` estimate (30
    iterations) for all doublings. The ratio is dimensionless.

    Returns
    -------
    dict
        The entries are:

        * ``n``: the estimates used.
        * ``n_excluded``: replaced at some level.
        * ``n_excluded_other``: a ``rho * nu`` that is not finite or not
          positive, or a ratio that is not finite.
        * ``n_states_no_valid_draw`` and ``n_states_dropped_from_blocks``:
          states left out of the standard errors (no valid draw, or the
          remainder of the blocks of 5).
        * ``F``: the count above the tolerance, and ``fraction``.
        * ``se_cluster``, ``se_block5`` and ``se`` (the larger).
        * ``T``: the sum of the ratios.
        * ``q50``, ``q90``, ``q99``, ``max`` and ``mean`` of the ratio.
        * ``F_true``, ``n_true`` and ``fraction_true``: the change above the
          tolerance times ``||s_ref - s_true||``, for comparison with the
          earlier convergence study of the LM estimator.
    """
    ratios, per_state, true_above, true_valid, excluded_n, other_n = (
        [],
        [],
        0,
        0,
        0,
        0,
    )
    f_total, valid_total = 0, 0
    for seg in segments:
        keep = ~np.any(np.stack(list(seg.replaced.values())), axis=0)
        excluded_n += int((~keep).sum())
        change = np.linalg.norm(seg.s[hi] - seg.s[lo], axis=-1)
        scale = seg.rho * seg.nu[ref]
        with np.errstate(all="ignore"):
            ratio = change / scale
        good = keep & np.isfinite(ratio) & (scale > 0)
        other_n += int((keep & ~good).sum())
        above = good & (ratio > TOLERANCE)
        n_valid = good.sum(axis=1)
        with np.errstate(all="ignore"):
            per_state.append(
                np.where(
                    n_valid > 0,
                    above.sum(axis=1) / np.maximum(n_valid, 1),
                    np.nan,
                )
            )
        ratios.append(ratio[good])
        f_total += int(above.sum())
        valid_total += int(good.sum())
        cmp_ok = good & np.isfinite(seg.serr[ref])
        true_above += int((cmp_ok & (change > TOLERANCE * seg.serr[ref])).sum())
        true_valid += int(cmp_ok.sum())
    pooled = np.concatenate(ratios) if ratios else np.zeros(0)
    cluster, batch, se = (
        clustered_se(per_state) if per_state else (math.nan,) * 3
    )
    n_empty = int(
        sum(np.isnan(p).sum() for p in per_state)
    )  # no valid draw: left out of the SEs
    n_dropped = int(
        sum(len(p) % BLOCK for p in per_state)
    )  # remainder of the blocks of 5
    quant = (
        np.quantile(pooled, [0.5, 0.9, 0.99]) if pooled.size else [math.nan] * 3
    )
    return _clean(
        {
            "n": valid_total,
            "n_excluded": excluded_n,
            "n_excluded_other": other_n,
            "n_states_no_valid_draw": n_empty,
            "n_states_dropped_from_blocks": n_dropped,
            "F": f_total,
            "fraction": f_total / valid_total if valid_total else math.nan,
            "se_cluster": cluster,
            "se_block5": batch,
            "se": se,
            "T": float(pooled.sum()),
            "q50": quant[0],
            "q90": quant[1],
            "q99": quant[2],
            "max": float(pooled.max()) if pooled.size else math.nan,
            "mean": float(pooled.mean()) if pooled.size else math.nan,
            "F_true": true_above,
            "n_true": true_valid,
            "fraction_true": (
                true_above / true_valid if true_valid else math.nan
            ),
        }
    )


def chi2_stats(
    segments: Sequence[Segment],
    levels: Sequence[int],
    threshold: Callable[[int], float],
    ref: int = REFERENCE_LEVEL,
) -> dict:
    """Count the estimates above the chi-square threshold, and the crossings.

    An estimate is "above" when ``c / rho^2 > chi2_{dof}(0.999)``. Then its
    final cost is larger than the cost that noise alone gives 99.9% of the
    time. ``threshold(dof)`` is ``gof_threshold``. The function reports:

    * the count above at each level.
    * the transitions above to below and below to above at each doubling.
      The prefix check makes the count below to above exactly 0.
    * the share of ``T`` and of ``F`` (the estimates that move by more than
      the tolerance) that the estimates from above to below have.
    * the count still above at the last level.
    """
    out: dict = {
        "above": {str(k): 0 for k in levels},
        "n": 0,
        "above_to_below": {},
        "below_to_above": {},
        "share_T": {},
        "share_F": {},
        "still_above_last": 0,
    }
    pairs = [(a, b) for a, b in zip(levels, levels[1:]) if b == 2 * a]
    sums = {
        f"{a}->{b}": {
            "T": 0.0,
            "T_cross": 0.0,
            "F": 0,
            "F_cross": 0,
            "ab": 0,
            "ba": 0,
        }
        for a, b in pairs
    }
    for seg in segments:
        thr = threshold(seg.dof) * seg.rho**2
        out["n"] += int(seg.c[levels[0]].size)
        above = {k: seg.c[k] > thr for k in levels}
        for k in levels:
            out["above"][str(k)] += int(above[k].sum())
        out["still_above_last"] += int(above[levels[-1]].sum())
        keep = ~np.any(np.stack(list(seg.replaced.values())), axis=0)
        scale = seg.rho * seg.nu[ref]
        for a, b in pairs:
            row = sums[f"{a}->{b}"]
            cross = above[a] & ~above[b]
            row["ab"] += int(cross.sum())
            row["ba"] += int((~above[a] & above[b]).sum())
            with np.errstate(all="ignore"):
                ratio = np.linalg.norm(seg.s[b] - seg.s[a], axis=-1) / scale
            good = keep & np.isfinite(ratio) & (scale > 0)
            moving = good & (ratio > TOLERANCE)
            row["T"] += float(ratio[good].sum())
            row["T_cross"] += float(ratio[good & cross].sum())
            row["F"] += int(moving.sum())
            row["F_cross"] += int((moving & cross).sum())
    for label, row in sums.items():
        out["above_to_below"][label] = row["ab"]
        out["below_to_above"][label] = row["ba"]
        out["share_T"][label] = (
            row["T_cross"] / row["T"] if row["T"] > 0 else math.nan
        )
        out["share_F"][label] = (
            row["F_cross"] / row["F"] if row["F"] > 0 else math.nan
        )
    return _clean(out)


def p1_stats(segments: Sequence[Segment], levels: Sequence[int]) -> dict:
    """Return the counts of the prefix check for each estimate.

    The cost must never increase, and the accepted count must never
    decrease. For each doubling, the function counts the estimates with
    ``c_2k > c_k`` and those with ``accepted_2k < accepted_k``. Both counts
    must be 0. A violation is a finding, not a tolerance.
    """
    out = {}
    for a, b in zip(levels, levels[1:]):
        out[f"{a}->{b}"] = {
            "c_increase": sum(
                int((seg.c[b] > seg.c[a]).sum()) for seg in segments
            ),
            "accepted_decrease": sum(
                int((seg.accepted[b] < seg.accepted[a]).sum())
                for seg in segments
            ),
        }
    return out


def weight_star(
    sq_cp: np.ndarray, sq_plp: np.ndarray, cross: np.ndarray
) -> np.ndarray:
    """Return the best weight ``w*`` on CP.

    The weight is from Theorem P1, proposal_and_methods_v3.md.
    ``E_C``, ``E_P`` and ``C`` are ``E[e_C^2]``, ``E[e_P^2]`` and
    ``E[e_C e_P]``, the means over the noise draws of a state (squared
    error units). ``e_C`` and ``e_P`` are the CP and PLP forecast errors
    against the noise-free truth. The weight is
    ``clip((E_P - C) / max(E_C + E_P - 2C, 1e-300), 0, 1)`` (dimensionless),
    the formula of ``oracle_weight`` in the package. The clip to [0, 1] is
    part of that definition. ``weight_class`` and ``transitions`` count the
    moves of ``w*`` to 0 or 1.
    """
    curvature = sq_cp + sq_plp - 2.0 * cross
    return np.clip((sq_plp - cross) / np.maximum(curvature, 1e-300), 0.0, 1.0)


def weight_class(w: np.ndarray) -> np.ndarray:
    """Return 0 where ``w = 0``, 2 where ``w = 1``, and 1 otherwise."""
    return np.where(w == 0.0, 0, np.where(w == 1.0, 2, 1))


def eligible(sq_cp: np.ndarray, sq_plp: np.ndarray, limit: float) -> np.ndarray:
    """Return which states are eligible for H2a(i).

    A state is eligible if it starts with a run of at least two small
    horizons. At a small horizon, both root-mean-square errors are at most
    ``limit`` (error units). The arrays have the shape ``(n, nH_long)``
    for ``n`` states and the long horizons in order (1, 2 and 4 Lyapunov
    times).
    """
    small = (np.sqrt(sq_cp) <= limit) & (np.sqrt(sq_plp) <= limit)
    return np.cumprod(small, axis=1).sum(axis=1) >= 2


def transitions(
    before: np.ndarray, after: np.ndarray, n_classes: int
) -> np.ndarray:
    """Count the states by (class before, class after).

    Returns
    -------
    np.ndarray
        Integer matrix, shape ``(n_classes, n_classes)``.
    """
    out = np.zeros((n_classes, n_classes), dtype=int)
    np.add.at(out, (np.asarray(before), np.asarray(after)), 1)
    return out


def mse_change(sq_lo: np.ndarray, sq_hi: np.ndarray) -> dict:
    """Return statistics of the relative change of the PLP MSE of each state.

    MSE is the mean squared error at the reference horizon H_ref. The change
    between two levels is ``|mse_hi - mse_lo| / mse_lo`` (dimensionless),
    where ``mse_lo > 0``. The function counts the states with
    ``mse_lo = 0`` and leaves them out. It reports the median, the mean, the
    0.9 and 0.99 quantiles, and the counts.
    """
    defined = sq_lo > 0
    with np.errstate(all="ignore"):
        rel = np.abs(sq_hi - sq_lo)[defined] / sq_lo[defined]
    q = np.quantile(rel, [0.5, 0.9, 0.99]) if rel.size else [math.nan] * 3
    return _clean(
        {
            "n_states": int(len(sq_lo)),
            "n_zero_denominator": int((~defined).sum()),
            "median": q[0],
            "q90": q[1],
            "q99": q[2],
            "mean": float(rel.mean()) if rel.size else math.nan,
            "n_changed": int((sq_hi != sq_lo).sum()),
        }
    )


def group_report(
    segments: Sequence[Segment],
    levels: Sequence[int],
    threshold: Callable[[int], float],
    *,
    ref_column: int,
    long_columns: Sequence[int],
    limit: float,
    ref: int = REFERENCE_LEVEL,
) -> dict:
    """Return the probe report of one group of segments.

    A group is the set of segments that supply the PLP inputs of one QoI.
    The result has these entries:

    * ``doublings``: ``doubling_stats`` for each ``k -> 2k``.
    * ``chi2`` and ``p1`` (the prefix check).
    * ``mse_href``: ``mse_change`` for each doubling, over the joined states.
    * ``w_star`` and ``eligibility``: transition matrices for each doubling,
      over the states of the group.
    * the sizes.
    * ``tail_ratio``: ``r_A``, or None if one of the levels 30, 60 and 120
      is absent.
    """
    pairs = [(a, b) for a, b in zip(levels, levels[1:]) if b == 2 * a]
    out: dict = {
        "n_segments": len(segments),
        "n_states": int(sum(len(s.cp_sq) for s in segments)),
        "n_estimates": int(sum(s.c[levels[0]].size for s in segments)),
        "doublings": {
            f"{a}->{b}": doubling_stats(segments, a, b, ref) for a, b in pairs
        },
        "chi2": chi2_stats(segments, levels, threshold, ref),
        "p1": p1_stats(segments, levels),
        "mse_href": {},
        "w_star": {},
        "eligibility": {},
    }
    cp = np.concatenate([s.cp_sq for s in segments])
    for a, b in pairs:
        label = f"{a}->{b}"
        sq = {
            k: np.concatenate([s.sq_plp[k] for s in segments]) for k in (a, b)
        }
        cr = {k: np.concatenate([s.cross[k] for s in segments]) for k in (a, b)}
        out["mse_href"][label] = mse_change(
            sq[a][:, ref_column], sq[b][:, ref_column]
        )
        w = {
            k: weight_class(
                weight_star(
                    cp[:, ref_column],
                    sq[k][:, ref_column],
                    cr[k][:, ref_column],
                )
            )
            for k in (a, b)
        }
        out["w_star"][label] = transitions(w[a], w[b], 3).tolist()
        el = {
            k: eligible(
                cp[:, long_columns], sq[k][:, long_columns], limit
            ).astype(int)
            for k in (a, b)
        }
        out["eligibility"][label] = transitions(el[a], el[b], 2).tolist()
    d = out["doublings"]
    out["tail_ratio"] = None
    if all(f"{a}->{2 * a}" in d for a in (30, 60)):
        out["tail_ratio"] = tail_ratio(
            d["30->60"]["F"],
            d["60->120"]["F"],
            d["30->60"]["T"],
            d["60->120"]["T"],
        )
    return _clean(out)


def pooled_summary(
    segments: Sequence[Segment], level: int, lm_summary: Callable
) -> tuple[dict, dict]:
    """Return the pooled ``lm_summary`` and the ``LM_COUNTS`` sums at one level.

    ``lm_summary`` is ``lpcstudy.estimation.lm_summary``. It is an argument,
    so that this tool imports no jax at module level. The function flattens
    the residual, accepted and late arrays and joins them in the given order,
    as ``handling._lm_arrays`` does.
    """
    first = segments[0]
    joined = [
        np.concatenate([getattr(s, name)[level].ravel() for s in segments])
        for name in ("c", "accepted", "late")
    ]
    summary = lm_summary(*joined, first.rho, first.dof)
    counts = {
        name: sum(int(s.counts[level][name]) for s in segments)
        for name in LM_COUNTS
    }
    return summary, counts


def compare_p0(
    stored_lm: Mapping,
    stored_counts: Mapping,
    summary: Mapping,
    counts: Mapping,
) -> list[str]:
    """Return the mismatches of the reproduction check.

    The pooled summary and the counts of the probe must equal the stored
    ones. The comparison is exact. None equals None. Floats are compared
    with ``==``, because the same arrays go through the same code, so they
    must agree bit for bit. The function ignores keys of the stored ``lm``
    block that the summary does not have (``by_kind``). Each key of the
    summary must match.

    Returns
    -------
    list[str]
        One message for each mismatch, empty if the check passes.
    """
    bad = [
        f"lm.{k}: stored {stored_lm.get(k)!r}, probe {v!r}"
        for k, v in summary.items()
        if stored_lm.get(k, object()) != v
    ]
    bad += [
        f"counts.{k}: stored {stored_counts.get(k)!r}, probe {counts[k]!r}"
        for k in LM_COUNTS
        if stored_counts.get(k) != counts[k]
    ]
    return bad


# The probe run. Its functions import lpcstudy and jax only when called.
def thread_environment(env: Mapping[str, str]) -> dict[str, str]:
    """Return the environment of a probe run.

    It is the same as in ``tools/run_preset.sh`` for ``LPC_THREADS``.
    ``LPC_THREADS`` (1 to 99, default 4) sets the OpenMP, MKL and OpenBLAS
    thread counts and the XLA CPU pools (``PJRT_NPROC`` and ``NPROC``). The
    device is the CPU, and memory preallocation is off. The reproduction
    check needs the thread count of the arm (8 at pilot size). A different
    count can change the result by round-off, so the probe must not use a
    different default.

    Raises
    ------
    ValueError
        If ``LPC_THREADS`` is set and is not an integer from 1 to 99.
    """
    threads = env.get("LPC_THREADS", "") or "4"
    if re.fullmatch(r"[1-9][0-9]?", threads) is None:
        raise ValueError(
            f"LPC_THREADS must be an integer from 1 to 99, got {threads!r}"
        )
    out = {name: threads for name in THREAD_VARIABLES}
    out.update(
        LPC_THREADS=threads,
        JAX_PLATFORMS="cpu",
        XLA_PYTHON_CLIENT_PREALLOCATE="false",
    )
    return out


def running_presets(run: Callable = subprocess.run) -> list[str]:
    """Return the command lines of active ``lpcstudy --preset`` runs.

    The function uses ``pgrep -fa``. It fails closed: if ``pgrep`` fails,
    the function raises an error. It does not assume that no run is active.

    Raises
    ------
    RuntimeError
        If ``pgrep`` exits with a code other than 0 or 1.
    """
    done = run(
        ["pgrep", "-fa", "[l]pcstudy --preset"],
        capture_output=True,
        text=True,
        check=False,
    )
    if done.returncode == 1:
        return []
    if done.returncode != 0:
        raise RuntimeError(f"pgrep failed with exit code {done.returncode}")
    return [line for line in done.stdout.splitlines() if line.strip()]


def refuse_reason(
    preset: str, seed_id: str, steps: Sequence[int], argv: Sequence[str]
) -> str | None:
    """Return why a probe request is refused, or ``None`` if it is allowed.

    The reasons are:

    * an argument that names the sealed run.
    * a seed id that is not a registered ``DEV-n`` id.
    * a preset other than smoke and pilot.
    * ``--steps`` that are not 15 and its doublings, with 30 among them.
    """
    if any("confirmatory" in a.lower() for a in argv):
        return (
            "an argument names the confirmatory path, "
            "which is owner-only (LPC.PC.7)"
        )
    if re.fullmatch(r"DEV-(0|[1-9][0-9]*)", seed_id) is None:
        return "the seed id must be a registered DEV-n id (LPC.PC.7)"
    if preset not in ("smoke", "pilot"):
        return "the probe runs the smoke and pilot presets only (never full)"
    if (
        len(steps) < 2
        or steps[0] != 15
        or any(b != 2 * a for a, b in zip(steps, steps[1:]))
        or REFERENCE_LEVEL not in steps
    ):
        return (
            "--steps must be 15 and its doublings (15 30 60 120), including 30"
        )
    return None


# Environment variables that must be equal in the probe and in the arms.
PRECONDITION_ENV = (
    "LPC_THREADS",
    *THREAD_VARIABLES,
    "XLA_FLAGS",
    "JAX_PLATFORMS",
)
# Packages whose versions must be equal in the probe and in the arms.
PRECONDITION_PACKAGES = ("jax", "jaxlib")


def current_commit() -> str | None:
    """Return the git commit hash of this tool's repository, or ``None``.

    None means that git failed. The value comes from
    ``lpcstudy.provenance.git_state``, the reader that fills the ``commit``
    and ``dirty`` fields of the arms. Thus the probe and the arms use one
    definition.
    """
    # Import here, as the other lpcstudy imports of this tool that need jax.
    from lpcstudy.provenance import git_state

    return git_state(ROOT)[0]


def git_dirty() -> bool | None:
    """Return True if this repository is dirty, or None if git fails.

    ``provenance.git_state`` defines "dirty". Its docstring gives the ways
    to hide a change that it detects, and its one accepted limit. It counts
    modified, staged and untracked files, and tracked files that the
    skip-worktree or assume-unchanged bit hides. The ``.gitignore`` of the
    tree ignores ``runs/``. In an ordinary checkout, the value is equal to
    ``bool(git status --porcelain)``.
    """
    # Import here, as the other lpcstudy imports of this tool that need jax.
    from lpcstudy.provenance import git_state

    return git_state(ROOT)[1]


def precondition_mismatches(
    provenance: Mapping,
    env: Mapping[str, str | None],
    versions: Mapping[str, str | None],
    commit: str | None,
) -> list[str]:
    """Return the differences between the recorded run of an arm and this one.

    The reproduction check is exact only for the same commit, host,
    ``LPC_THREADS``, ``XLA_FLAGS``, and jax and jaxlib versions. A different
    batch shape or thread pool changes the result by round-off. Thus the
    probe refuses to spend hours on an arm that it cannot reproduce. The
    function compares:

    * ``provenance.commit`` with ``commit``, and ``dirty`` must be False.
    * ``provenance.env`` for the names in ``PRECONDITION_ENV``. A name that
      was not recorded is a mismatch.
    * the versions of ``PRECONDITION_PACKAGES``.

    It does not compare the host. ``compare`` checks the CPU model of each
    arm in ``pairing_problems``.
    """
    stored = provenance.get("env")
    if not isinstance(stored, Mapping):
        return ["no env block in the recorded provenance"]
    out = (
        []
        if provenance.get("commit") == commit
        else [f"commit: recorded {provenance.get('commit')!r}, here {commit!r}"]
    )
    if provenance.get("dirty") is not False:
        out.append(
            f"dirty: the arm was run from a tree recorded as "
            f"{provenance.get('dirty')!r} "
            "(only a clean tree is reproducible from a commit)"
        )
    out += [
        f"{name}: recorded {stored.get(name, 'not recorded')!r}, here "
        f"{env.get(name)!r}"
        for name in PRECONDITION_ENV
        if name not in stored or stored[name] != env.get(name)
    ]
    packages = provenance.get("packages") or {}
    out += [
        f"{name}: recorded {packages.get(name)!r}, here {versions.get(name)!r}"
        for name in PRECONDITION_PACKAGES
        if packages.get(name) != versions.get(name)
    ]
    return out


def arm_facts(arm: Mapping) -> dict:
    """Return what an arm recorded about its run.

    The facts are the seed id, the preset, the commit, the dirty flag of the
    tree, the CPU model, ``LPC_THREADS``, ``XLA_FLAGS``, and the jax and
    jaxlib versions.
    """
    prov = arm.get("provenance") or {}
    env = prov.get("env") or {}
    return {
        "seed_id": prov.get("seed_id"),
        "preset": prov.get("preset"),
        "commit": prov.get("commit"),
        "dirty": prov.get("dirty"),
        "cpu": (prov.get("cpu") or {}).get("model"),
        "LPC_THREADS": env.get("LPC_THREADS"),
        "XLA_FLAGS": env.get("XLA_FLAGS"),
        **{
            n: (prov.get("packages") or {}).get(n)
            for n in PRECONDITION_PACKAGES
        },
    }


def pairing_problems(arms: Mapping[int, Mapping]) -> list[str]:
    """Return the reasons why the arms are not a paired set.

    If the list is not empty, the comparison halts and no part can be class
    N. The seed id, the preset, the commit, the CPU model, ``LPC_THREADS``,
    ``XLA_FLAGS``, and the jax and jaxlib versions must be the same in each
    arm. Each arm must come from a clean tree (``dirty`` False) and must
    have recorded its provenance. The pairing check sees only the leaves
    that cannot read a PLP output. Thus it cannot see a change of the PLP
    code path between arms, but this function can.
    """
    facts = {k: arm_facts(a) for k, a in arms.items()}
    out = [
        f"the {k} arm records no provenance"
        for k, f in facts.items()
        if f["commit"] is None or f["dirty"] is None
    ]
    out += [
        f"the {k} arm was run from a dirty tree"
        for k, f in facts.items()
        if f["dirty"] is True
    ]
    first = min(facts)
    out += [
        f"{name}: {facts[first][name]!r} at {first}, {facts[k][name]!r} at {k}"
        for k in sorted(facts)
        if k != first
        for name in (
            "seed_id",
            "preset",
            "commit",
            "cpu",
            "LPC_THREADS",
            "XLA_FLAGS",
            *PRECONDITION_PACKAGES,
        )
        if facts[k][name] != facts[first][name]
    ]
    return out


def arm_identity(arm: Mapping) -> dict:
    """Return the start and end time recorded in an arm's results.

    They identify the run of the arm that a reproduction check used.
    """
    prov = arm.get("provenance") or {}
    return {"start_utc": prov.get("start_utc"), "end_utc": prov.get("end_utc")}


def probe_provenance(
    commit: str | None,
    dirty: bool | None,
    argv: Sequence[str],
    versions: Mapping[str, str | None],
    environ: Mapping[str, str | None],
    cpu: str | None,
) -> dict:
    """Return the provenance block of a probe file.

    It records the facts that ``probe_problems`` later compares with the
    arms.
    """
    return {
        "commit": commit,
        "dirty": dirty,
        "argv": list(argv),
        "packages": dict(versions),
        "cpu": cpu,
        "env": {name: environ.get(name) for name in PRECONDITION_ENV},
    }


def cpu_model() -> str | None:
    """Return the CPU model from ``provenance.cpu_record``, or None."""
    # Import here, as the other lpcstudy imports of this tool that need jax.
    from lpcstudy.provenance import cpu_record

    return cpu_record().get("model")


def probe_header(
    preset: str,
    seed_id: str,
    steps: Sequence[int],
    horizons: Sequence[int],
    env: Mapping[str, str],
    provenance: Mapping,
) -> dict:
    """Return the top of a probe file.

    It holds the schema, label, preset, seed id, levels, horizons,
    environment and provenance. It also has empty ``systems`` and ``halt``
    entries, which the probe fills.
    """
    return {
        "schema": "lpcstudy.lm-probe/1",
        "label": make_label(seed_id),
        "preset": preset,
        "seed_id": seed_id,
        "levels": list(steps),
        "horizons": list(horizons),
        "environment": dict(env),
        "systems": {},
        "halt": [],
        "provenance": dict(provenance),
    }


def probe_problems(probe: Mapping, arms: Mapping[int, Mapping]) -> list[str]:
    """Return the reasons why a probe file cannot give ``r_A`` for these arms.

    The list is empty if the file can. The file must have the same preset,
    seed id, commit, clean tree, CPU model, ``LPC_THREADS``, ``XLA_FLAGS``,
    and jax and jaxlib versions as the arms. It must cover the levels 30,
    60 and 120. For each arm and each system in it, it must have a passed
    reproduction check (an entry with no mismatch). A probe without
    ``--results`` has no such entry, so the function does not accept it.
    The entry of an arm records the start and end time of the results file
    that it used (``arm_identity``). These must be the times of this arm.
    Thus a probe that passes against other directories at the same commit
    is not accepted.
    """
    out: list[str] = []
    facts = {k: arm_facts(a) for k, a in arms.items()}
    seen = {
        name: {f[name] for f in facts.values()}
        for name in ("seed_id", "preset")
    }
    prov = probe.get("provenance") or {}
    mine = {
        "seed_id": probe.get("seed_id"),
        "preset": probe.get("preset"),
        "commit": prov.get("commit"),
        "dirty": prov.get("dirty"),
        "cpu": prov.get("cpu"),
        "LPC_THREADS": (prov.get("env") or {}).get("LPC_THREADS"),
        "XLA_FLAGS": (prov.get("env") or {}).get("XLA_FLAGS"),
        **{
            n: (prov.get("packages") or {}).get(n)
            for n in PRECONDITION_PACKAGES
        },
    }
    for name in ("seed_id", "preset"):
        if seen[name] != {mine[name]}:
            out.append(
                f"the probe's {name} is {mine[name]!r}, the arms' is "
                f"{sorted(map(str, seen[name]))}"
            )
    for name in (
        "commit",
        "cpu",
        "LPC_THREADS",
        "XLA_FLAGS",
        *PRECONDITION_PACKAGES,
    ):
        if {f[name] for f in facts.values()} != {mine[name]}:
            out.append(
                f"the probe's {name} is {mine[name]!r}, the arms' is "
                f"{sorted({str(f[name]) for f in facts.values()})}"
            )
    if mine["dirty"] is not False:
        out.append(
            f"the probe was run from a tree recorded as dirty = "
            f"{mine['dirty']!r}"
        )
    if not {30, 60, 120} <= set(probe.get("levels") or []):
        out.append("the probe did not cover the levels 30, 60 and 120")
    identity = {k: arm_identity(a) for k, a in arms.items()}
    for system, body in (probe.get("systems") or {}).items():
        entries = {e.get("arm"): e for e in body.get("p0") or []}
        exact = {k for k, e in entries.items() if not e.get("mismatches")}
        missing = sorted(set(arms) - exact)
        if missing:
            out.append(
                f"the probe has no exact P0 for {system} at the arm(s) "
                f"{missing}"
            )
        for k in sorted(set(arms) & exact):
            wanted, found = identity[k], entries[k].get("arm_identity")
            if None in wanted.values() or found != wanted:
                out.append(
                    f"the P0 of {system} at the {k} arm was made against "
                    f"another run of "
                    f"that arm (recorded {found!r}, this arm {wanted!r})"
                )
    return out


def derive_estimator(estimator, steps: int):
    """Return the estimator with ``steps`` Levenberg-Marquardt iterations.

    The copy has no cached compiled program. ``StateEstimator._fn`` is an
    init field, and ``dataclasses.replace`` copies it. After a call of the
    source estimator, a plain ``replace(estimator, refine_steps=k)`` thus
    continues to run the cached program of the source iteration count.
    Then the change of the doubling is zero. ``_fn=None`` rebuilds the
    program for ``steps``, and the copy shares the network object. A change
    of the library to ``field(init=False)`` would remove this hazard. This
    tool does not change the library.
    """
    # Import the module here. The import at the top takes only asdict,
    # dataclass and field from it.
    import dataclasses

    return dataclasses.replace(estimator, refine_steps=steps, _fn=None)


def chunk_rows(
    n_states: int, n_draws: int, chunk_traj: int = CHUNK_TRAJ
) -> list[np.ndarray]:
    """Return the row chunks of ``ensemble_moments`` and ``evaluation_draws``.

    Each chunk has ``max(1, chunk_traj // n_draws)`` states. At pilot size
    (200 draws), that is 30 states: 600 = 20 x 30, 300 = 10 x 30 and
    500 = 16 x 30 + 20. The reproduction check needs these exact shapes,
    because a different batch shape changes the result by up to 3e-9.
    """
    per_chunk = max(1, chunk_traj // n_draws)
    return [
        np.arange(start, min(n_states, start + per_chunk))
        for start in range(0, n_states, per_chunk)
    ]


class Recorder:
    """Wrap an estimator to keep the replacement flags of each call.

    ``forecast_draws`` calls only ``estimate_counted``, and it reduces the
    flags to counts for each state. The probe leaves out each replaced
    estimate, so it needs the flag of each estimate. This class records
    them.
    """

    def __init__(self, inner) -> None:
        """Store the estimator to wrap and start an empty list of flags."""
        self.inner = inner
        self.flags: list[np.ndarray] = []

    def estimate_counted(self, inputs):
        """Return the inner estimator output, and keep the OR of its flags.

        The two flags are the third and fourth outputs.
        """
        out = self.inner.estimate_counted(inputs)
        self.flags.append(np.asarray(out[2]) | np.asarray(out[3]))
        return out


@dataclass(frozen=True)
class Spec:
    """Hold the source of the inputs of one segment to probe.

    Attributes
    ----------
    cell, kind, split : str
        Cell id, kind of noise draws, and data split.
    rho : float
        Noise level (fraction of sigma_x).
    rows : slice
        States of the split that the segment uses.
    n_draws : int
        Number of noise draws of each state.
    core : bool
        True for the core cell.
    """

    cell: str
    kind: str
    split: str
    rho: float
    rows: slice
    n_draws: int
    core: bool

    @property
    def name(self) -> str:
        """Return ``<cell id>/<kind>/<split>``, the key of the segment."""
        return f"{self.cell}/{self.kind}/{self.split}"


def segment_specs(cfg) -> list[Spec]:
    """Return the segments of one system.

    The segments are the core cell (all splits, oracle and eval draws), and
    the test rows 0 to ``n_test_sweep - 1`` of each noise-sweep cell at a
    noise level other than that of the core cell.
    """
    # Import here, as the other lpcstudy imports of this tool that need jax.
    from lpcstudy.data import SPLITS
    from lpcstudy.handling import cell_id

    core_id = cell_id("base", cfg.core_noise, cfg.core_library, True)
    specs = [
        Spec(
            core_id,
            "oracle",
            s,
            cfg.core_noise,
            slice(None),
            cfg.n_oracle_draws,
            True,
        )
        for s in SPLITS
    ]
    specs += [
        Spec(
            core_id,
            "eval",
            s,
            cfg.core_noise,
            slice(None),
            cfg.n_eval_draws,
            True,
        )
        for s in SPLITS
    ]
    for rho in cfg.noise_levels:
        if rho != cfg.core_noise:
            specs.append(
                Spec(
                    cell_id("base", rho, cfg.core_library, False),
                    "oracle",
                    "test",
                    rho,
                    slice(0, cfg.n_test_sweep),
                    cfg.n_oracle_draws,
                    False,
                )
            )
    return specs


def groups_of(specs: Sequence[Spec], cfg) -> dict[str, list[tuple[str, slice]]]:
    """Return the segments that feed each QoI.

    For each group, the value is a list of ``(segment name, row slice)``
    pairs. The group "all" has every segment.
    """
    core_test = next(
        s for s in specs if s.core and s.kind == "oracle" and s.split == "test"
    )
    sweep = slice(0, cfg.n_test_sweep)
    core_oracle = [s for s in specs if s.core and s.kind == "oracle"]
    return {
        "H2a": [(core_test.name, slice(None))],
        "H2b(i)": [
            (core_test.name, sweep),
            *[(s.name, slice(None)) for s in specs if not s.core],
        ],
        "H2b(ii)": [(core_test.name, sweep)],
        "H3c": [
            (s.name, slice(None))
            for s in [*core_oracle, *[s for s in specs if s.kind == "eval"]]
        ],
        "all": [(s.name, slice(None)) for s in specs],
    }


def capture_segment(
    study,
    setup,
    library,
    spec: Spec,
    estimators: Mapping[int, object],
    horizons: np.ndarray,
    ref_horizon: int,
    chunk_traj: int = CHUNK_TRAJ,
) -> Segment:
    """Return one segment estimated at each level, as the pipeline does.

    The estimates go through ``forecast_draws`` in the chunks of the
    pipeline. ``estimators`` maps each level to the estimator of ``setup``
    rebuilt for it (``derive_estimator``). The compiled programs stay for
    all segments of one noise level. The segment shares the path and
    amplification caches of ``setup``, because they do not depend on the
    estimator.

    Raises
    ------
    RuntimeError
        If the CP errors change with the iteration count. CP does not use
        the PLP estimator, so a change is a defect.
    """
    # Import here, as the other lpcstudy imports of this tool that need jax.
    # The import at the top takes only asdict, dataclass and field.
    import dataclasses
    from lpcstudy.ensemble import DRAW_COLUMN, forecast_draws

    levels = tuple(estimators)
    ctx = setup.ctx
    purpose = "oracle" if spec.kind == "oracle" else "eval"
    noise = study.unit_noise(
        ctx, spec.split, purpose, spec.n_draws, ctx.embed_dim
    )[spec.rows]
    n_states = noise.shape[0]
    times = ctx.split_indices[spec.split][np.arange(n_states)]
    truth_w = ctx.whiten_states(ctx.eval_states[times])
    seg = dict(
        s={},
        nu={},
        c={},
        accepted={},
        late={},
        replaced={},
        serr={},
        sq_plp={},
        cross={},
        counts={},
    )
    cp_sq = None
    for level in levels:
        recorder = Recorder(estimators[level])
        level_setup = dataclasses.replace(setup, estimator=recorder)
        parts: dict[str, list] = {
            k: []
            for k in (
                "s",
                "nu",
                "c",
                "acc",
                "late",
                "sq_plp",
                "cross",
                "cp_sq",
                "handled",
            )
        }
        for rows in chunk_rows(n_states, spec.n_draws, chunk_traj):
            batch = forecast_draws(
                level_setup,
                library,
                spec.split,
                rows,
                noise[rows],
                horizons,
                ref_horizon,
            )
            flat = batch.est_states.reshape(-1, batch.est_states.shape[-1])
            parts["s"].append(
                ctx.whiten_states(flat).reshape(batch.est_states.shape)
            )
            parts["nu"].append(batch.est_nu)
            parts["c"].append(batch.lm_residual)
            parts["acc"].append(batch.lm_accepted)
            parts["late"].append(batch.lm_late)
            parts["sq_plp"].append((batch.plp_err**2).mean(axis=1))
            parts["cross"].append((batch.cp_err * batch.plp_err).mean(axis=1))
            parts["cp_sq"].append((batch.cp_err**2).mean(axis=1))
            parts["handled"].append(batch.handled)
        join = {k: np.concatenate(v) for k, v in parts.items()}
        seg["s"][level], seg["nu"][level] = join["s"], join["nu"]
        seg["c"][level], seg["accepted"][level] = join["c"], join["acc"]
        seg["late"][level] = join["late"]
        seg["replaced"][level] = np.concatenate(
            [
                f.reshape(len(r), spec.n_draws)
                for f, r in zip(
                    recorder.flags,
                    chunk_rows(n_states, spec.n_draws, chunk_traj),
                )
            ]
        )
        seg["serr"][level] = np.linalg.norm(
            join["s"] - truth_w[:, None, :], axis=-1
        )
        seg["sq_plp"][level], seg["cross"][level] = (
            join["sq_plp"],
            join["cross"],
        )
        seg["counts"][level] = {
            name: int(join["handled"][:, DRAW_COLUMN[name]].sum())
            for name in LM_COUNTS
        }
        if cp_sq is None:
            cp_sq = join["cp_sq"]
        elif not np.array_equal(cp_sq, join["cp_sq"]):
            raise RuntimeError(
                f"{spec.cell}/{spec.kind}/{spec.split}: the CP errors changed "
                f"with "
                "the iteration count (they must not): a defect"
            )
    return Segment(
        f"{spec.cell}/{spec.kind}/{spec.split}",
        spec.rho,
        ctx.embed_dim - ctx.spec.dim,
        cp_sq=cp_sq,
        **seg,
    )


def p0_report(
    system: Mapping,
    specs: Sequence[Spec],
    segments: Mapping[str, Segment],
    arm: int,
    lm_summary: Callable,
    identity: Mapping | None = None,
) -> dict:
    """Return the entry of the reproduction check at one arm.

    For each cell and kind, the function compares the pooled summary of the
    probe with the stored one. The entry records ``identity``
    (``arm_identity`` of the stored results). Thus ``compare`` can identify
    the run of the arm that the check used.
    """
    out: dict = {
        "arm": arm,
        "mismatches": [],
        "arm_identity": dict(identity or {}),
    }
    cells = (system.get("handling") or {}).get("cells") or {}
    done = set()
    for spec in specs:
        if (spec.cell, spec.kind) in done:
            continue
        done.add((spec.cell, spec.kind))
        mine = [
            segments[s.name]
            for s in specs
            if (s.cell, s.kind) == (spec.cell, spec.kind)
        ]
        record = cells.get(spec.cell)
        stored = _walk(record, ("lm", "by_kind", spec.kind))
        stored_counts = _walk(record, ("by_kind", spec.kind, "counts"))
        if not isinstance(stored, Mapping) or not isinstance(
            stored_counts, Mapping
        ):
            out["mismatches"].append(
                f"{spec.cell}/{spec.kind}: no stored lm summary"
            )
            continue
        summary, counts = pooled_summary(mine, arm, lm_summary)
        out["mismatches"] += [
            f"{spec.cell}/{spec.kind}: {m}"
            for m in compare_p0(stored, stored_counts, summary, counts)
        ]
    return out


def run_probe(args: argparse.Namespace) -> int:
    """Run the ``probe`` subcommand and return its exit code.

    See the module docstring. The exit code is 0 for no finding, 1 for a
    halting finding, 64 for a refusal, and 75 if the GPU lock is held.
    """
    reason = refuse_reason(args.preset, args.seed_id, args.steps, args.argv)
    if reason is not None:
        print(f"lm_doubling.py: refused: {reason}", file=sys.stderr)
        return EXIT_REFUSED
    try:
        env = thread_environment(os.environ)
        active = running_presets()
    except (ValueError, RuntimeError) as error:
        print(f"lm_doubling.py: refused: {error}", file=sys.stderr)
        return EXIT_REFUSED
    if active:
        print(
            "lm_doubling.py: refused: a preset run is active: "
            + "; ".join(active)[:200],
            file=sys.stderr,
        )
        return EXIT_REFUSED
    lock_path = Path(os.environ.get("LPC_GPU_LOCK", "/tmp/lpcstudy-gpu.lock"))
    handle = open(lock_path, "a")  # the lock stays until the process ends
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        print(
            f"lm_doubling.py: GPU busy (lock {lock_path} is held): do other "
            f"work",
            file=sys.stderr,
        )
        return EXIT_BUSY
    if any(
        os.environ.get(k) != v for k, v in env.items()
    ):  # BLAS reads its thread count at import, so start the process again
        os.environ.update(env)
        os.execv(sys.executable, [sys.executable, *sys.argv])
    # Import here: jax starts with these imports, after the thread setup.
    from lpcstudy.estimation import gof_threshold, lm_summary
    from lpcstudy.ensemble import AnalogLibrary
    from lpcstudy.pipeline import Study
    from lpcstudy.seeds import (
        REGISTRY_PATH,
        load_registry,
        resolve_dev_seed,
        with_seed,
    )

    start = time.time()
    seed = resolve_dev_seed(args.seed_id, load_registry(REGISTRY_PATH))
    cfg = with_seed(PRESETS[args.preset], args.seed_id, seed)
    systems = args.systems or list(cfg.core_systems)
    out_dir = Path(args.out) / args.preset
    stored = {
        int(k): json.loads(find_results(p).read_text())
        for k, p in (item.split("=", 1) for item in args.results)
    }
    from importlib import metadata

    versions = {name: metadata.version(name) for name in PRECONDITION_PACKAGES}
    commit, dirty = current_commit(), git_dirty()
    if dirty is not False:
        print(
            "lm_doubling.py: refused: the working tree is not clean (or git "
            "failed): run the "
            "probe from a clean worktree at the commit of the arms",
            file=sys.stderr,
        )
        return EXIT_REFUSED
    for arm, results in stored.items():
        wrong = precondition_mismatches(
            results.get("provenance") or {}, dict(os.environ), versions, commit
        )
        if wrong:
            print(
                f"lm_doubling.py: refused: the {arm} arm was run in another "
                f"environment, so P0 "
                "cannot hold: " + "; ".join(wrong),
                file=sys.stderr,
            )
            return EXIT_REFUSED
    out_dir.mkdir(parents=True, exist_ok=True)
    study = Study(cfg, out_dir)
    horizons = np.array(
        [h for h in cfg.eval_horizons if h >= cfg.steps_per_lyapunov], dtype=int
    )
    ref_column = int(np.nonzero(horizons == cfg.reference_horizon)[0][0])
    long_columns = list(range(len(horizons)))
    report = probe_header(
        args.preset,
        args.seed_id,
        args.steps,
        horizons.tolist(),
        env,
        probe_provenance(
            commit, dirty, args.argv, versions, os.environ, cpu_model()
        ),
    )
    arrays: dict[str, np.ndarray] = {}
    for system in systems:
        t0 = time.time()
        ctx = study.context(system)
        specs = segment_specs(cfg)
        segments: dict[str, Segment] = {}
        libraries, estimators = {}, {}
        for spec in specs:
            setup = study.setup(ctx, spec.rho)
            if spec.rho not in libraries:
                libraries[spec.rho] = AnalogLibrary.build(
                    ctx, spec.rho, cfg.core_library, cfg.horizon_max
                )
                estimators[spec.rho] = {
                    level: derive_estimator(setup.estimator, level)
                    for level in args.steps
                }
            segment = capture_segment(
                study,
                setup,
                libraries[spec.rho],
                spec,
                estimators[spec.rho],
                horizons,
                cfg.reference_horizon,
            )
            segments[segment.name] = segment
            print(
                f"{system}: {segment.name} captured at {list(args.steps)} "
                f"({time.time() - t0:.0f}s into the system)",
                flush=True,
            )
        groups = {}
        for group, members in groups_of(specs, cfg).items():
            parts = [segments[name].rows(rows) for name, rows in members]
            groups[group] = group_report(
                parts,
                args.steps,
                gof_threshold,
                ref_column=ref_column,
                long_columns=long_columns,
                limit=cfg.linear_regime_rms,
            )
        p0 = [
            p0_report(
                stored[arm].get("systems", {}).get(system) or {},
                specs,
                segments,
                arm,
                lm_summary,
                arm_identity(stored[arm]),
            )
            for arm in args.steps
            if arm in stored
        ]
        print(
            f"{system}: groups and P0 done ({time.time() - t0:.0f}s)",
            flush=True,
        )
        report["systems"][system] = {
            "groups": groups,
            "p0": p0,
            "seconds": time.time() - t0,
            "segments": [s.name for s in specs],
        }
        for entry in p0:
            report["halt"] += [
                f"P0 {system} @{entry['arm']}: {m}" for m in entry["mismatches"]
            ]
        for label, row in groups["all"]["p1"].items():
            if row["c_increase"] or row["accepted_decrease"]:
                report["halt"].append(f"P1 {system} {label}: {row}")
        for name, seg in segments.items():
            for level in args.steps:
                key = f"{system}/{name}/{level}"
                arrays[f"{key}/sq_plp"], arrays[f"{key}/cross"] = (
                    seg.sq_plp[level],
                    seg.cross[level],
                )
                if args.per_estimate:
                    arrays[f"{key}/c"], arrays[f"{key}/nu"] = (
                        seg.c[level],
                        seg.nu[level],
                    )
                    arrays[f"{key}/s"] = seg.s[level]
                    arrays[f"{key}/serr"] = seg.serr[level]
            arrays[f"{system}/{name}/cp_sq"] = seg.cp_sq
    report["seconds"] = time.time() - start
    path = out_dir / f"probe_{args.preset}.json"
    path.write_text(json.dumps(_clean(report), indent=1) + "\n")
    np.savez_compressed(out_dir / f"probe_{args.preset}.npz", **arrays)
    print(f"probe written: {path} ({report['seconds']:.0f}s)")
    for line in report["halt"]:
        print(f"HALT (a finding, /refer): {line}")
    return 1 if report["halt"] else 0


# Command line.
def build_parser() -> argparse.ArgumentParser:
    """Return the command-line parser, with abbreviations switched off."""
    parser = argparse.ArgumentParser(
        description=(
            "Levenberg-Marquardt iteration-doubling study of the PLP "
            "estimator (WU-0005.6, DEV-0 only)."
        ),
        allow_abbrev=False,
    )
    sub = parser.add_subparsers(dest="command", required=True)
    cmp_ = sub.add_parser("compare", allow_abbrev=False)
    cmp_.add_argument(
        "runs",
        nargs="+",
        help="the 15, 30 and optional 60 run (dir or results.json)",
    )
    cmp_.add_argument(
        "--probe", default=None, help="probe_<preset>.json of Part A"
    )
    cmp_.add_argument("--json", default=None, help="write the report as JSON")
    probe = sub.add_parser("probe", allow_abbrev=False)
    probe.add_argument("--preset", required=True)
    probe.add_argument("--seed-id", required=True)
    probe.add_argument("--out", required=True)
    probe.add_argument("--steps", type=int, nargs="+", default=list(LEVELS))
    probe.add_argument("--systems", nargs="*", default=None)
    probe.add_argument(
        "--results",
        nargs="*",
        default=[],
        metavar="K=PATH",
        help="Part B runs for P0, as 15=DIR 30=DIR ...",
    )
    probe.add_argument(
        "--per-estimate",
        action="store_true",
        help="also write per-estimate s, nu, c and the errors (large)",
    )
    same = sub.add_parser("identical", allow_abbrev=False)
    same.add_argument("a")
    same.add_argument("b")
    return parser


def run_compare(args: argparse.Namespace) -> int:
    """Run the ``compare`` subcommand and return its exit code.

    The exit code is 0 for no finding, 1 for a halting finding, and 2 for a
    usage error or an input that is not readable.
    """
    if not 2 <= len(args.runs) <= 3:
        print("compare needs RUN15 RUN30 [RUN60]", file=sys.stderr)
        return 2
    try:
        arms = {
            k: json.loads(find_results(p).read_text())
            for k, p in zip(ARMS, args.runs)
        }
        probe = json.loads(Path(args.probe).read_text()) if args.probe else None
    except (OSError, ValueError) as error:
        print(f"compare: {error}", file=sys.stderr)
        return 2
    report = build_comparison(arms, probe)
    print("\n".join(render(report)))
    if probe is not None:
        print("\n".join(["", *render_probe(probe)]))
        report["halt"] = [*report["halt"], *(probe.get("halt") or [])]
    if args.json:
        Path(args.json).write_text(json.dumps(_clean(report), indent=1) + "\n")
    return 1 if report["halt"] else 0


def run_identical(args: argparse.Namespace) -> int:
    """Run the ``identical`` subcommand and return its exit code.

    This is the neutrality check. The exit code is 0 if the two files
    differ in no compared leaf, 1 if they differ, and 2 if a file is not
    readable.
    """
    try:
        a = json.loads(find_results(args.a).read_text())
        b = json.loads(find_results(args.b).read_text())
    except (OSError, ValueError) as error:
        print(f"identical: {error}", file=sys.stderr)
        return 2
    diffs = differing_leaves(a, b)
    n_leaves = len({p for p in flatten(a) if not excluded(p)})
    print(
        f"{n_leaves} leaves compared (provenance and 'seconds' excluded); "
        f"{len(diffs)} differ"
    )
    for path in diffs[:20]:
        print("  differs: " + "/".join(map(str, path)))
    return 1 if diffs else 0


def main(argv: Sequence[str] | None = None) -> int:
    """Parse the command line and run the chosen subcommand."""
    args = build_parser().parse_args(argv)
    args.argv = list(sys.argv[1:] if argv is None else argv)
    return {
        "compare": run_compare,
        "probe": run_probe,
        "identical": run_identical,
    }[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
