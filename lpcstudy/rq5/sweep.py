"""The RQ5 robustness sweep layer (T5f): variation table, manifest, readings.

The table of variations follows plan-master AM-39. ``build_manifest`` lists
every ``(system, noise, size)`` cell the shared driver must run for one seed.
``persistence_reading`` is the descriptive comparison of a variation with the
same seed's base condition (AM-40). Nothing here draws random numbers.
"""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path

from lpcstudy.rq5.guard import resolve_seed
from lpcstudy.rq5.spec import CellSpec, Manifest, RQ5Spec

CORE_SYSTEMS: tuple[str, ...] = ("lorenz63", "rossler", "chua")
HYPER_SYSTEM = "rossler_hyper"
HYPER_D10 = "rossler_hyper_D10"
"""Name of the D = 10 sensitivity row; its cells are the variant ``D10`` (AM-43)."""
D10_VARIANT = "D10"
D10_CELLS: tuple[tuple[float, int], ...] = ((0.01, 10_000), (0.01, 100_000), (0.02, 10_000))
"""Cells of rossler_hyper at D = 10: the T5a core and the base T5c pairs."""
BASE_NOISE = 0.01
BASE_SIZE = 10_000
RECALIBRATION_BUDGET = 200
PLP_INTERVENTION = "G2, not validated"
"""The PLP intervention every manifest cell stores for condition 2 (AM-42).

The F2 candidates are not in the manifest: the driver runs G2 only."""
TESTS: tuple[str, ...] = ("t5a", "t5b", "t5c", "t5e")
ENHANCED_SIZE: dict[int, int | None] = {
    1_000: 10_000,
    3_162: 31_623,
    10_000: 100_000,
    31_623: 100_000,
    100_000: None,
}
"""CP enhancement of T5b and T5e: x10 capped at 1e5; ``None`` is "n/a"."""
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
"""T5c condition pairs: library pairs at 1 %, noise pairs, library at 2 %."""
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
    """One row of the variation table.

    Attributes
    ----------
    axis : str
        A key of ``OVERRIDE_KEYS``.
    value : float or str
        The varied value: noise, library size, horizon in LT, labeled
        fraction, recalibration budget, or a system or scheme name.
    base : float or str
        The base value of the axis.
    tests : tuple[str, ...]
        The tests the row applies to.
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
"""The frozen table (AM-39): T5e has no cross-system row; hyper is T5a, T5c."""


def applicable(variation: Variation, test: str) -> bool:
    """Return whether ``variation`` applies to ``test``.

    The 5 % noise row is not run for T5c: no T5c pair starts at 5 % (AM-43).
    """
    if test == "t5c" and variation.axis == "noise" and float(variation.value) >= 0.05 - 1e-12:
        return False
    return test in variation.tests


def library_for_test(test: str, size: int) -> int | None:
    """Return the CP library a test uses at a nominal library size.

    T5b and T5e use the enhanced library (AM-39); other tests use ``size``.
    ``None`` means "n/a, reported".
    """
    return ENHANCED_SIZE[size] if test in ("t5b", "t5e") else size


def _conditions(test: str, variation: Variation | None) -> set[tuple[float, int]]:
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
    if variation is None:
        return CORE_SYSTEMS
    if variation.axis == "higher_dim":
        return (HYPER_SYSTEM,)
    if variation.value == "to_hyper":
        return CORE_SYSTEMS + (HYPER_SYSTEM,)
    return CORE_SYSTEMS


def build_manifest(seed_id: str) -> Manifest:
    """Return the manifest of every cell the sweep needs for one seed.

    The base cell, each applicable variation's cells, and the T5c condition
    pairs are listed once per system, sorted by system, noise and size. Every
    cell runs the PLP intervention ``PLP_INTERVENTION`` (AM-42).

    Raises
    ------
    lpcstudy.rq5.guard.RQ5Refusal
        For a sealed id, DEV-5 to DEV-9, or a confirmatory argument.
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

    Subsets of smaller fractions are prefixes of larger ones (nested).
    """
    if not 0 < fraction <= 1:
        raise ValueError("fraction must be in (0, 1]")
    return range(max(1, round(fraction * n_states)))


def recalibration_states(calibration: Sequence[int], budget: int) -> tuple[int, ...]:
    """Return the first ``budget`` calibration states in time order.

    The same states serve LPC and the empirical predictor; ``budget = 0``
    gives the empty tuple.
    """
    if budget < 0:
        raise ValueError("budget must be non-negative")
    return tuple(sorted(calibration)[:budget])


@dataclass(frozen=True)
class Primary:
    """The primary contrast of one test in one condition.

    Attributes
    ----------
    estimate, lower, upper : float
        Point estimate and interval limits.
    null : float
        The null value (1 for a ratio, 0 for a difference).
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
        """Return whether the interval excludes the null."""
        return self.lower > self.null or self.upper < self.null

    @property
    def sign(self) -> int:
        """Return the sign of the estimate relative to the null."""
        return (self.estimate > self.null) - (self.estimate < self.null)


@dataclass(frozen=True)
class Reading:
    """A descriptive persistence reading with its paired difference.

    Attributes
    ----------
    label : str
        A reading of AM-40, or ``"undetermined"``.
    difference : float
        Paired difference, variation minus base.
    lower, upper : float
        Interval of the paired difference.
    """

    label: str
    difference: float
    lower: float
    upper: float


def persistence_reading(
    base: Primary, variation: Primary, difference: tuple[float, float, float]
) -> Reading:
    """Read a variation against the same seed's base (AM-40, descriptive).

    Parameters
    ----------
    base, variation : Primary
        Primary contrasts of the base condition and the variation.
    difference : tuple of float
        Paired (variation - base) estimate, lower and upper limits.

    Returns
    -------
    Reading
        ``undetermined`` if either guard fired; otherwise the table row.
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
    """Count seeds per reading label, with no pooling."""
    counts: dict[str, int] = {}
    for reading in readings:
        counts[reading.label] = counts.get(reading.label, 0) + 1
    return counts


def primary_from_summary(summary: Mapping[str, object]) -> Primary:
    """Build a ``Primary`` from a summary holding ``primary = {estimate, ...}``."""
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
    """Wrap a test's ``run`` so it executes one variation of the base spec.

    The wrapper writes ``overrides.json`` in the variation's directory,
    restricts the systems to the variation's, calls
    ``run(spec, seed_id, stage, directory)`` and returns the primary contrast.
    """

    def run_variation(
        spec: RQ5Spec, variation: Variation, seed_id: str, stage: str, out_dir: Path
    ) -> Primary:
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
