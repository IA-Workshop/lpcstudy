"""Define the variations of the robustness sweep and read their results.

The study design is docs/study/proposal_and_methods_v3.md (v3). The
*robustness sweep* repeats four tests of the study with one setting
changed at a time. The tests are ``t5a`` (the hybrid of the analog
forecaster CP and the physics-based forecaster PLP against a reservoir
forecaster), ``t5b`` (failure diagnosis), ``t5c`` (shift test) and ``t5e``
(corrective decision utility). See test T5f in
docs/agent/notes/rq5/plan-t5cf.md, section 5.

* A *variation* is one changed setting: an axis, a value and a base value.
* A *cell* is one ``(system, noise, library size)`` run of the driver.
  The *manifest* of a seed lists every cell that the sweep needs.
* The *primary contrast* of a test is its main estimate, with an interval
  and a null value. A *persistence reading* compares the primary contrast
  of a variation with that of the base condition on the same seed.

See AM-39 (variation table) and AM-40 (persistence readings) in
docs/agent/notes/rq5/plan-master.md. Nothing here draws random numbers.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.spec import CellSpec, Manifest, RQ5Spec

# The three core systems of the study.
CORE_SYSTEMS: tuple[str, ...] = ("lorenz63", "rossler", "chua")
# The higher-dimensional system: the hyperchaotic Rossler system.
HYPER_SYSTEM = "rossler_hyper"
HYPER_D10 = "rossler_hyper_D10"
"""Name of the sensitivity row of rossler_hyper at embedding dimension 10.

The cells of this row are the variant ``D10``.
"""
# Variant name of the cells at embedding dimension 10.
D10_VARIANT = "D10"
D10_CELLS: tuple[tuple[float, int], ...] = ((0.01, 10_000), (0.01, 100_000), (0.02, 10_000))
"""Conditions of rossler_hyper at embedding dimension 10.

Each condition is (noise as a fraction of sigma_x, library size). They are
the core cell of t5a and the cells of the base condition pairs of t5c.
"""
# Base noise level, as a fraction of sigma_x (dimensionless).
BASE_NOISE = 0.01
# Base library size of CP (points).
BASE_SIZE = 10_000
# Number of states of the new condition for the recalibration row.
RECALIBRATION_BUDGET = 200
PLP_INTERVENTION = "G2, not validated"
"""The PLP intervention that each manifest cell stores for condition 2.

G2 starts the state fit of PLP from the latent states of the 8 nearest
library neighbors. It did not pass its validation. The manifest does not
hold the F2 candidates (more iterations of the fit): the driver runs G2
only. See AM-42 (PLP intervention not validated) in
docs/agent/notes/rq5/plan-master.md.
"""
# Names of the tests that the sweep repeats.
TESTS: tuple[str, ...] = ("t5a", "t5b", "t5c", "t5e")
ENHANCED_SIZE: dict[int, int | None] = {
    1_000: 10_000,
    3_162: 31_623,
    10_000: 100_000,
    31_623: 100_000,
    100_000: None,
}
"""Enhanced CP library of t5b and t5e for each nominal library size.

The enhanced library is 10 times the nominal size, at most 1e5 points.
None is "n/a": no larger library exists.
"""
CHANGED_PAIRS: tuple[tuple[tuple[float, int], tuple[float, int]], ...] = (
    ((0.01, 1_000), (0.01, 3_162)),
    ((0.01, 3_162), (0.01, 10_000)),
    ((0.01, 10_000), (0.01, 31_623)),
    ((0.01, 31_623), (0.01, 100_000)),
    ((0.005, 10_000), (0.01, 10_000)),
    ((0.01, 10_000), (0.02, 10_000)),
    ((0.02, 10_000), (0.05, 10_000)),
    ((0.02, 10_000), (0.02, 100_000)),
)
"""Condition pairs (base, modified) of t5c.

The pairs are the adjacent library pairs at 1 % noise, the noise pairs at
library 1e4, and the library pair at 2 % noise.
"""
# Key of the override file for each variation axis.
OVERRIDE_KEYS: dict[str, str] = {
    "noise": "noise",
    "library": "library_size",
    "horizon": "horizons_lt",
    "labeled": "train_fraction",
    "changed": "recalibration",
    "cross_system": "cross_system",
    "higher_dim": "systems",
}


@dataclass(frozen=True)
class Variation:
    """Hold one row of the variation table.

    Attributes
    ----------
    axis : str
        A key of ``OVERRIDE_KEYS``.
    value : float or str
        The changed value: a noise level (fraction of sigma_x), a library
        size (points), a horizon (Lyapunov times), a labeled fraction
        (dimensionless), a recalibration budget (states), or a system or
        scheme name.
    base : float or str
        The base value of the axis, in the same units.
    tests : tuple[str, ...]
        The tests that the row applies to.
    """

    axis: str
    value: float | str
    base: float | str
    tests: tuple[str, ...]

    @property
    def name(self) -> str:
        """Return a unique row name."""
        if isinstance(self.value, str):
            return f"{self.axis}={self.value}"
        return f"{self.axis}={self.value:g}"


def _rows(
    axis: str,
    base: float | str,
    values: Sequence[float | str],
    tests: tuple[str, ...],
) -> tuple[Variation, ...]:
    """Return one variation for each of ``values`` on one axis."""
    return tuple(Variation(axis, value, base, tests) for value in values)


VARIATIONS: tuple[Variation, ...] = (
    *_rows("noise", BASE_NOISE, (0.005, 0.02, 0.05), TESTS),
    *_rows("library", BASE_SIZE, (1_000, 3_162, 31_623, 100_000), TESTS),
    *_rows("horizon", 1.0, (2.0, 4.0), ("t5a", "t5c")),
    *_rows("labeled", 1.0, (0.3, 0.1), ("t5b", "t5c", "t5e")),
    *_rows("changed", 0, (RECALIBRATION_BUDGET,), ("t5b", "t5c", "t5e")),
    *_rows("cross_system", "none", ("loso", "to_hyper"), ("t5b", "t5c")),
    *_rows("higher_dim", "none", (HYPER_SYSTEM, HYPER_D10), ("t5a", "t5c")),
)
"""The frozen variation table.

t5e has no cross-system row, because its costs and budgets are per system.
The rows of rossler_hyper apply to t5a and t5c only.
"""


def applicable(variation: Variation, test: str) -> bool:
    """Return True if ``variation`` applies to ``test``.

    The sweep does not run the 5 % noise row for t5c, because no condition
    pair of t5c starts at 5 %.
    """
    if test == "t5c" and variation.axis == "noise" and float(variation.value) >= 0.05 - 1e-12:
        return False
    return test in variation.tests


def library_for_test(test: str, size: int) -> int | None:
    """Return the CP library size of a test at a nominal library size.

    t5b and t5e use the enhanced library. Other tests use ``size``. None
    means "n/a", and the result reports it.
    """
    return ENHANCED_SIZE[size] if test in ("t5b", "t5e") else size


def _conditions(test: str, variation: Variation | None) -> set[tuple[float, int]]:
    """Return the (noise, size) conditions of a test under a variation.

    A variation of None is the base condition. The set holds the nominal
    condition and, if it exists, the condition with the enhanced library.
    """
    noise, size = BASE_NOISE, BASE_SIZE
    if variation is not None and variation.axis == "noise":
        noise = float(variation.value)
    if variation is not None and variation.axis == "library":
        size = int(variation.value)
    cells = {(noise, size)}
    enhanced = library_for_test(test, size)
    if enhanced is not None:
        cells.add((noise, enhanced))
    return cells


def _systems(variation: Variation | None) -> tuple[str, ...]:
    """Return the systems of a variation. None is the base condition."""
    if variation is None:
        return CORE_SYSTEMS
    if variation.axis == "higher_dim":
        return (HYPER_SYSTEM,)
    if variation.value == "to_hyper":
        return CORE_SYSTEMS + (HYPER_SYSTEM,)
    return CORE_SYSTEMS


def build_manifest(seed_id: str) -> Manifest:
    """Return the manifest of every cell that the sweep needs for one seed.

    The manifest lists the base cells, the cells of each applicable
    variation and the cells of the t5c condition pairs. Each cell occurs
    once for each system, sorted by system, noise and size. The cells of
    rossler_hyper at embedding dimension 10 follow. Every cell runs the PLP
    intervention ``PLP_INTERVENTION``.

    Raises
    ------
    lpcstudy.rq5.guard.RQ5Refusal
        For a sealed id, DEV-5 to DEV-9, or DEV-10 to DEV-14 before the
        freeze.
    lpcstudy.seeds.SeedRefusal
        If the id is malformed or unregistered.
    """
    resolve_seed(seed_id)
    keys: set[tuple[str, float, int]] = set()
    for test in TESTS:
        for variation in (None, *VARIATIONS):
            if variation is not None and not applicable(variation, test):
                continue
            for system in _systems(variation):
                keys.update((system, n, s) for n, s in _conditions(test, variation))
    for system in CORE_SYSTEMS + (HYPER_SYSTEM,):
        for pair in CHANGED_PAIRS:
            keys.update((system, noise, size) for noise, size in pair)
    cells = tuple(CellSpec(*key) for key in sorted(keys))
    d10 = tuple(CellSpec(HYPER_SYSTEM, n, s, D10_VARIANT) for n, s in D10_CELLS)
    return Manifest(seed_id, cells + d10)


def labeled_subset(n_states: int, fraction: float) -> range:
    """Return the earliest ``round(fraction * n_states)`` states in time order.

    The subset of a smaller fraction is a prefix of the subset of a larger
    fraction. The subset holds at least one state.

    Raises
    ------
    ValueError
        If ``fraction`` is not in (0, 1].
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return range(max(1, round(fraction * n_states)))


def recalibration_states(calibration: Sequence[int], budget: int) -> tuple[int, ...]:
    """Return the first ``budget`` states of ``calibration`` in time order.

    The LPC predictor and the empirical predictor use the same states. A
    budget of 0 gives the empty tuple.

    Raises
    ------
    ValueError
        If ``budget`` is negative.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative")
    return tuple(sorted(calibration)[:budget])


@dataclass(frozen=True)
class Primary:
    """Hold the primary contrast of one test in one condition.

    Attributes
    ----------
    estimate, lower, upper : float
        Point estimate and interval limits, in the units of the contrast.
    null : float
        The null value: 1 for a ratio, 0 for a difference.
    guard : str
        Empty, or the name of the test guard that fired.
    """

    estimate: float
    lower: float
    upper: float
    null: float
    guard: str = ""

    @property
    def excludes(self) -> bool:
        """Return True if the interval excludes the null value."""
        return self.lower > self.null or self.upper < self.null

    @property
    def sign(self) -> int:
        """Return the sign (-1, 0 or 1) of the estimate minus the null."""
        return (self.estimate > self.null) - (self.estimate < self.null)


@dataclass(frozen=True)
class Reading:
    """Hold a persistence reading and its paired difference.

    Attributes
    ----------
    label : str
        The reading word of ``persistence_reading``, or "undetermined".
    difference : float
        Paired difference, variation minus base.
    lower, upper : float
        Interval limits of the paired difference.
    """

    label: str
    difference: float
    lower: float
    upper: float


def persistence_reading(
    base: Primary, variation: Primary, difference: tuple[float, float, float]
) -> Reading:
    """Compare a variation with the base condition of the same seed.

    The reading is "undetermined" if a guard fired in either condition. If
    the base interval excludes the null, the reading is "persists" or
    "attenuated" for the same sign of the variation, and "reversed" or
    "attenuated (sign change)" for the opposite sign. The first word of
    each pair applies if the variation interval excludes the null. If the
    base interval includes the null, the reading is "appears" or "none in
    either". An estimate equal to the null counts as the same sign.

    Parameters
    ----------
    base, variation : Primary
        Primary contrasts of the base condition and the variation.
    difference : tuple of float
        Paired (variation - base) estimate, lower and upper limits.

    Returns
    -------
    Reading
        The reading word and the paired difference.
    """
    estimate, lower, upper = difference
    if base.guard or variation.guard:
        label = "undetermined"
    elif base.excludes:
        same = variation.sign in (0, base.sign)
        if variation.excludes:
            label = "persists" if same else "reversed"
        else:
            label = "attenuated" if same else "attenuated (sign change)"
    else:
        label = "appears" if variation.excludes else "none in either"
    return Reading(label, estimate, lower, upper)


def count_readings(readings: Sequence[Reading]) -> dict[str, int]:
    """Return the number of seeds with each reading word, with no pooling."""
    counts: dict[str, int] = {}
    for reading in readings:
        counts[reading.label] = counts.get(reading.label, 0) + 1
    return counts


def primary_from_summary(summary: Mapping[str, object]) -> Primary:
    """Return the primary contrast in the ``primary`` record of a summary.

    The record holds ``estimate``, ``lower``, ``upper``, ``null`` and,
    optionally, ``guard``.
    """
    record: Mapping[str, object] = summary["primary"]  # type: ignore[assignment]
    return Primary(
        float(record["estimate"]),  # type: ignore[arg-type]
        float(record["lower"]),  # type: ignore[arg-type]
        float(record["upper"]),  # type: ignore[arg-type]
        float(record["null"]),  # type: ignore[arg-type]
        str(record.get("guard") or ""),
    )


def adapt_run(
    run: Callable[[RQ5Spec, str, str, Path], Mapping[str, object]],
) -> Callable[[RQ5Spec, Variation, str, str, Path], Primary]:
    """Wrap the ``run`` function of a test so that it runs one variation.

    The wrapper writes ``overrides.json`` in the directory of the
    variation. It keeps only the systems of the test that the variation
    uses. Then it calls ``run(spec, seed_id, stage, directory)`` and
    returns the primary contrast.
    """

    def run_variation(
        spec: RQ5Spec, variation: Variation, seed_id: str, stage: str, out_dir: Path
    ) -> Primary:
        """Run one variation and return its primary contrast.

        Raises
        ------
        ValueError
            If the variation does not apply to the test, or if no system of
            the test is a system of the variation.
        """
        if not applicable(variation, spec.name):
            raise ValueError(f"{variation.name} does not apply to {spec.name}")
        cell_dir = out_dir / variation.name
        cell_dir.mkdir(parents=True, exist_ok=True)
        overrides = {OVERRIDE_KEYS[variation.axis]: variation.value}
        (cell_dir / "overrides.json").write_text(json.dumps(overrides))
        wanted = _systems(variation)
        kept = tuple(s for s in wanted if s in spec.systems)
        if not kept:
            raise ValueError(f"{variation.name}: no system of {spec.name} applies")
        return primary_from_summary(
            run(replace(spec, systems=kept), seed_id, stage, cell_dir)
        )

    return run_variation
